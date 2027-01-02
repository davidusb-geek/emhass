"""Battery power limits apply to the power ``P_batt`` carries (#1496).

That is the AC side of an AC-coupled battery and the DC bus of a hybrid. The
battery efficiencies move the state of charge and never scale a power limit.
The efficiencies here are asymmetric (charge 0.8, discharge 0.9) so that using
the wrong one, or applying one twice, gives a different number.
"""

import unittest
from unittest import mock

import numpy as np
import pandas as pd
from scipy import optimize

from emhass import utils
from emhass.coordinator.backend import _battery
from tests.test_federated import _plan, _site
from tests.test_multi_battery_optimization import build_optimization

N = 10  # 5 h at 30 min
HOURS = 0.5
EFF_CHG = 0.8
EFF_DIS = 0.9
CAP = 100000.0
P_CHG = 2000.0
P_DIS = 2400.0

PLANT = {
    "battery_nominal_energy_capacity": CAP,
    "battery_charge_power_max": P_CHG,
    "battery_discharge_power_max": P_DIS,
    "battery_charge_efficiency": EFF_CHG,
    "battery_discharge_efficiency": EFF_DIS,
    "battery_minimum_state_of_charge": 0.1,
    "battery_maximum_state_of_charge": 0.9,
    "battery_target_state_of_charge": 0.5,
}
CHEAP_THEN_DEAR = [0.05] * 5 + [1.0] * 5


def inputs(load=5000.0, pv=0.0, cost=CHEAP_THEN_DEAR):
    index = pd.date_range("2026-11-01", periods=N, freq="30min", tz="Europe/Brussels")
    data = pd.DataFrame(index=index)
    data["unit_load_cost"] = cost
    data["unit_prod_price"] = [price * 0.5 for price in cost]
    return data, pd.Series(pv, index=index), pd.Series(load, index=index)


def solve(opt, load=5000.0, pv=0.0, cost=CHEAP_THEN_DEAR, soc_init=0.5, soc_final=0.5, **kwargs):
    data, p_pv, p_load = inputs(load, pv, cost)
    res = opt.perform_naive_mpc_optim(
        data,
        p_pv,
        p_load,
        N,
        soc_init=soc_init,
        soc_final=soc_final,
        def_total_hours=[],
        def_total_timestep=[],
        def_start_timestep=[],
        def_end_timestep=[],
        **kwargs,
    )
    assert opt.optim_status == "Optimal", opt.optim_status
    return res


def stored_energy_path(res, soc_init=0.5):
    """SoC implied by the published power: the stored-energy balance."""
    power = res["P_batt"].to_numpy()
    drain = np.where(power > 0, power / EFF_DIS, power * EFF_CHG)
    return soc_init - np.cumsum(drain * HOURS) / CAP


class TestSolvedPowerLimits(unittest.TestCase):
    def assert_limits(self, res, charge, discharge):
        power = res["P_batt"].to_numpy()
        self.assertAlmostEqual(power.min(), -charge, places=3)
        self.assertAlmostEqual(power.max(), discharge, places=3)
        np.testing.assert_allclose(res["SOC_opt"], stored_energy_path(res), atol=1e-7)

    def test_both_rated_limits_are_reached_and_energy_is_conserved(self):
        opt = build_optimization(plant_overrides=PLANT)
        res = solve(opt, soc_final=0.49)
        self.assert_limits(res, P_CHG, P_DIS)

    def test_hybrid_limits_are_dc_bus_and_inverter_losses_stay_separate(self):
        opt = build_optimization(
            plant_overrides={
                **PLANT,
                "inverter_is_hybrid": True,
                "inverter_ac_output_max": 20000,
                "inverter_ac_input_max": 20000,
                "inverter_efficiency_dc_ac": 0.95,
                "inverter_efficiency_ac_dc": 0.95,
            }
        )
        res = solve(opt, soc_final=0.49)
        self.assert_limits(res, P_CHG, P_DIS)
        dis = res["P_batt"] > 1.0
        np.testing.assert_allclose(res["P_hybrid_inverter"][dis], res["P_batt"][dis] * 0.95)

    def test_availability_scales_both_terminal_limits(self):
        opt = build_optimization(plant_overrides=PLANT)
        res = solve(opt, soc_final=0.495, battery_availability=0.5)
        self.assert_limits(res, 0.5 * P_CHG, 0.5 * P_DIS)

    def test_discharge_availability_scales_discharge_only(self):
        opt = build_optimization(plant_overrides=PLANT)
        # A final SoC that needs every cheap step at the full charge limit.
        stored = 5 * P_CHG * EFF_CHG * HOURS - 5 * 0.25 * P_DIS / EFF_DIS * HOURS
        res = solve(opt, soc_final=0.5 + stored / CAP, battery_discharge_availability=0.25)
        self.assert_limits(res, P_CHG, 0.25 * P_DIS)

    def test_derating_limits_the_terminal_charge_power(self):
        opt = build_optimization(
            plant_overrides={**PLANT, "battery_charge_power_derating": [[0.3, 0.6]]}
        )
        res = solve(opt, soc_final=0.49)
        self.assert_limits(res, 0.6 * P_CHG, P_DIS)

    def test_rated_limits_follow_a_changed_parameter_on_a_warm_problem(self):
        opt = build_optimization(plant_overrides=PLANT)
        solve(opt, soc_final=0.49)
        first_problem = opt.prob
        opt.plant_conf["battery_discharge_power_max"] = 1200
        res = solve(opt, soc_final=0.49)
        self.assertIs(opt.prob, first_problem)
        self.assertTrue(opt.prob.is_dcp(dpp=True))
        self.assertAlmostEqual(res["P_batt"].max(), 1200.0, places=3)


class TestDayAhead(unittest.TestCase):
    def test_reported_case_reaches_both_ratings(self):
        """#1496: 24 kWh, 2400 W each way, 90 % each way, day-ahead."""
        opt = build_optimization(
            plant_overrides={
                "battery_nominal_energy_capacity": 24000,
                "battery_charge_power_max": 2400,
                "battery_discharge_power_max": 2400,
                "battery_charge_efficiency": 0.9,
                "battery_discharge_efficiency": 0.9,
            }
        )
        data, p_pv, p_load = inputs()
        res = opt.perform_dayahead_forecast_optim(data, p_pv, p_load, soc_init=0.6, soc_final=0.6)
        self.assertEqual(opt.optim_status, "Optimal")
        self.assertAlmostEqual(res["P_batt"].max(), 2400.0, places=3)
        self.assertAlmostEqual(res["P_batt"].min(), -2400.0, places=3)


class TestDirectionConstraints(unittest.TestCase):
    def test_charge_and_discharge_shares_cannot_exceed_one_rating(self):
        """With the direction flag between 0 and 1, as inside the solver's
        relaxation, the two power bounds still add up to one rating."""
        opt = build_optimization(plant_overrides=PLANT)
        solve(opt, soc_final=0.49)
        flag, discharge, charge = (opt.vars[k][0] for k in ("E", "p_sto_pos", "p_sto_neg"))
        rows = []
        for power in (discharge, charge):
            ids = {flag.id, power.id}
            found = [c for c in opt.prob.constraints if ids <= {v.id for v in c.variables()}]
            self.assertTrue(found)
            rows += found
        flag.save_value(np.full(N, 0.5))  # .value rejects a fraction on a boolean
        for d_share, c_share, allowed in ((0.5, 0.5, True), (0.55, 0.5, False), (0.5, 0.55, False)):
            with self.subTest(discharge=d_share, charge=c_share):
                discharge.value = np.full(N, d_share * P_DIS)
                charge.value = np.full(N, -c_share * P_CHG)
                worst = max(np.max(c.violation()) for c in rows)
                self.assertEqual(bool(worst < 1e-6), allowed, worst)


class TestDischargeEnergyBudget(unittest.TestCase):
    """The budget is stored (battery-side) energy: P / efficiency_discharge."""

    def full_discharge(self, **kwargs):
        opt = build_optimization(plant_overrides=PLANT)
        return solve(opt, cost=[1.0] * N, soc_init=0.8, soc_final=0.1, **kwargs)

    def test_default_budget_never_binds_at_full_power(self):
        res = self.full_discharge()
        np.testing.assert_allclose(res["P_batt"], P_DIS, atol=1e-3)

    def test_budget_above_the_delivered_energy_is_not_clipped_to_it(self):
        # Full power for 5 h delivers 12000 Wh and takes 13333 Wh of storage.
        res = self.full_discharge(battery_discharge_energy_max=12600.0)
        taken = res["P_batt"].sum() * HOURS / EFF_DIS
        self.assertAlmostEqual(taken, 12600.0, delta=0.1)

    def test_shortened_first_step_budget_is_stored_energy(self):
        opt = build_optimization(plant_overrides=PLANT)
        data, p_pv, p_load = inputs(cost=[1.0] + [0.05] * (N - 1))
        now = data.index[0] + pd.Timedelta(seconds=30)
        with mock.patch.object(utils, "_get_now", return_value=now):
            res = opt.perform_naive_mpc_optim(
                data,
                p_pv,
                p_load,
                N,
                soc_init=0.5,
                soc_final=0.5,
                battery_discharge_energy_max=100.0,
                first_time_step_effective_time=(
                    data.index[0] + pd.Timedelta(minutes=26)
                ).isoformat(),
            )
        # 100 Wh of storage delivers 90 Wh, in the dear 240 s step: 1350 W.
        self.assertAlmostEqual(res["P_batt"].iloc[0], 100.0 * EFF_DIS / (240 / 3600), places=2)


class TestEnergyReach(unittest.TestCase):
    def setUp(self):
        self.opt = build_optimization(plant_overrides=PLANT)
        self.batt = self.opt._battery_conf_as_lists()

    def test_charge_reach_applies_availability_and_efficiency_once_each(self):
        for availability in (1.0, 0.9, 0.5):
            with self.subTest(availability=availability):
                reach = self.opt._max_charge_reach_wh(
                    0, self.batt, np.full(N, availability), 4, 1000.0
                )
                self.assertAlmostEqual(reach, 1000.0 + 4 * availability * P_CHG * EFF_CHG * HOURS)

    def test_charge_reach_from_pv_stores_the_efficiency_share_of_it(self):
        # 90 % availability caps the second step at 1800 W before the efficiency.
        reach = self.opt._max_charge_reach_wh(
            0, self.batt, np.full(N, 0.9), 2, 0.0, solar_power=np.array([1000.0, 9000.0])
        )
        self.assertAlmostEqual(reach, (1000.0 + 0.9 * P_CHG) * EFF_CHG * HOURS)

    def test_charge_reach_with_derating_limits_terminal_power(self):
        batt = dict(self.batt, charge_derating=[[[0.0, 0.5]]])
        reach = self.opt._max_charge_reach_wh(0, batt, np.ones(N), 3, 1000.0)
        self.assertAlmostEqual(reach, 1000.0 + 3 * 0.5 * P_CHG * EFF_CHG * HOURS)

    def test_charge_reach_dips_below_a_derating_threshold_at_the_stored_drain(self):
        # One full discharge step takes P_DIS / EFF_DIS * HOURS = 1333 Wh of
        # storage, not P_DIS * HOURS = 1200 Wh. From 21250 Wh only the former
        # gets under the 20000 Wh threshold, where the second step may charge
        # at full power again.
        batt = dict(self.batt, charge_power_max=[10000.0], charge_derating=[[[0.2, 0.1]]])
        reach = self.opt._max_charge_reach_wh(0, batt, np.ones(N), 2, 21250.0)
        self.assertAlmostEqual(reach, 20000.0 + 10000.0 * EFF_CHG * HOURS)

    def test_charge_reach_below_a_second_threshold_uses_its_derated_power(self):
        # From 51000 Wh, one discharge step gets under the 50000 Wh threshold,
        # where half of the 10000 W limit applies: 50000 + 5000 * 0.8 * 0.5.
        batt = dict(
            self.batt, charge_power_max=[10000.0], charge_derating=[[[0.2, 0.5], [0.5, 0.1]]]
        )
        reach = self.opt._max_charge_reach_wh(0, batt, np.ones(N), 2, 51000.0)
        self.assertAlmostEqual(reach, 52000.0)

    def test_budget_default_before_any_solve_is_stored_energy(self):
        steps = self.opt.num_timesteps
        self.assertAlmostEqual(
            self.opt.param_batt_discharge_energy_max[0].value,
            P_DIS * HOURS * steps / EFF_DIS + 1.0,
        )

    def test_soc_floor_is_lowered_to_the_reachable_level(self):
        floor = [None, None, 0.5] + [None] * (N - 3)
        floors = self.opt._soc_floor_energy(floor, N, self.batt, [0.2], [np.full(N, 1.0)])
        # Two steps of charging from 20 %: 20000 + 2 * 2000 * 0.8 * 0.5 Wh.
        self.assertAlmostEqual(floors[0][1], 21600.0)

    def test_soc_floor_reach_scales_the_availability_ceiling_by_efficiency(self):
        self.opt.param_batt_charge_ceiling[0].value = np.full(N, 0.5 * P_CHG)
        floor = [None, None, 0.5] + [None] * (N - 3)
        floors = self.opt._soc_floor_energy(floor, N, self.batt, [0.2], [np.full(N, 0.5)])
        self.assertAlmostEqual(floors[0][1], 20800.0)


class TestHighSocRecovery(unittest.TestCase):
    """Above soc_max, a discharge window empties the store faster than P_batt."""

    def required(self, excess_wh):
        opt = build_optimization(plant_overrides=PLANT)
        soc_init = 0.9 + excess_wh / CAP
        # Two connected steps deliver 2400 Wh and remove 2667 Wh of storage.
        solve(
            opt,
            soc_init=soc_init,
            soc_final=0.9,
            battery_availability=[1.0, 1.0] + [0.0] * (N - 2),
        )
        return opt.param_soc_high_required[0].value

    def test_a_gap_within_the_stored_drain_stays_required(self):
        self.assertEqual(self.required(2600.0), 1.0)

    def test_a_gap_beyond_the_stored_drain_is_relaxed(self):
        self.assertEqual(self.required(2700.0), 0.0)


class TestBatteryFirstFloor(unittest.TestCase):
    def test_import_floor_uses_the_full_discharge_limit(self):
        opt = build_optimization(
            optim_overrides={"set_battery_first_priority": True}, plant_overrides=PLANT
        )
        solve(opt, soc_final=0.49)
        np.testing.assert_allclose(opt.param_battery_first_import_floor.value, 5000.0 - P_DIS)


class TestRecoveryAllocation(unittest.TestCase):
    """The PV recovery MILP used before a no-grid-charge solve."""

    def shortfall(self, gap_wh, availability=1.0, derating=None):
        plant = dict(PLANT)
        if derating:
            plant["battery_charge_power_derating"] = derating
        opt = build_optimization(plant_overrides=plant)
        n = opt.num_timesteps
        opt.param_load_forecast.value = np.zeros(n)
        opt.param_batt_charge_ceiling[0].value = np.full(n, availability * P_CHG)
        pv = np.zeros(n)
        pv[0] = 20000.0
        with mock.patch.object(opt.logger, "warning"):
            result = opt._joint_pv_recovery_shortfalls(
                [0], {0: gap_wh}, opt._battery_conf_as_lists(), [0.1 - gap_wh / CAP], pv
            )
        return float(result[0])

    def test_one_step_stores_efficiency_times_the_terminal_limit(self):
        for availability, derating in ((1.0, None), (0.5, None), (1.0, [[0.0, 0.5]])):
            with self.subTest(availability=availability, derating=derating):
                share = availability * (derating[0][1] if derating else 1.0)
                stored = share * P_CHG * EFF_CHG * HOURS
                self.assertAlmostEqual(self.shortfall(stored, availability, derating), 0.0, 2)
                self.assertAlmostEqual(
                    self.shortfall(stored + 100.0, availability, derating), 100.0, 2
                )

    def test_every_recovery_bound_is_the_terminal_limit(self):
        """Battery 0 is recovering, battery 1 can support the load."""
        opt = build_optimization(plant_overrides={**PLANT, "number_of_batteries": 2})
        n = opt.num_timesteps
        opt.param_load_forecast.value = np.zeros(n)
        for k in range(2):
            opt.param_batt_charge_ceiling[k].value = np.full(n, 0.5 * P_CHG)
            opt.param_batt_discharge_ceiling[k].value = np.full(n, 0.5 * P_DIS)
        upper = []
        solve_milp = optimize.milp

        def record(*args, **kwargs):
            upper.append(np.asarray(kwargs["bounds"].ub))
            return solve_milp(*args, **kwargs)

        with mock.patch.object(optimize, "milp", side_effect=record):
            opt._joint_pv_recovery_shortfalls(
                [0], {0: 100.0}, opt._battery_conf_as_lists(), [0.099, 0.5], np.zeros(n)
            )
        charge, discharge = 0.5 * P_CHG * HOURS, 0.5 * P_DIS * HOURS
        # Columns: low charge, one slack, low discharge, support discharge, support charge.
        for label, start, expected in (
            ("low charge", 0, charge),
            ("low discharge", n + 1, discharge),
            ("support discharge", 2 * n + 1, discharge),
            ("support charge", 3 * n + 1, charge),
        ):
            with self.subTest(label):
                np.testing.assert_allclose(upper[0][start : start + n], expected)

    def test_budgets_in_the_recovery_model_are_stored_energy(self):
        """A 1300 Wh stored budget can deliver 1170 Wh."""
        for label, low in (("battery 0 low", [0]), ("battery 1 low", [1])):
            with self.subTest(label):
                opt = build_optimization(plant_overrides={**PLANT, "number_of_batteries": 2})
                n = opt.num_timesteps
                opt.param_load_forecast.value = np.zeros(n)
                for k in range(2):
                    opt.param_batt_discharge_energy_max[k].value = 1300.0
                rows = []
                solve_milp = optimize.milp

                def record(*args, _rows=rows, _solve=solve_milp, **kwargs):
                    constraint = kwargs["constraints"]
                    _rows.append(np.asarray(constraint.ub))
                    return _solve(*args, **kwargs)

                soc = [0.099 if k in low else 0.5 for k in range(2)]
                with mock.patch.object(optimize, "milp", side_effect=record):
                    opt._joint_pv_recovery_shortfalls(
                        low, {low[0]: 100.0}, opt._battery_conf_as_lists(), soc, np.zeros(n)
                    )
                # Delivered energy is capped at efficiency times the stored budget.
                self.assertTrue(np.any(np.isclose(rows[0], 1300.0 * EFF_DIS)))
                self.assertFalse(np.any(np.isclose(rows[0], 1300.0)))


class TestBothBackends(unittest.TestCase):
    def test_cvxpy_and_dantzig_wolfe_discharge_at_the_same_limit(self):
        rh, oc, pc, data, pv, load, buy, sell = _site()
        pc = {
            **pc,
            "battery_discharge_power_max": 800,
            "battery_charge_efficiency": EFF_CHG,
            "battery_discharge_efficiency": EFF_DIS,
        }
        buy = np.where(np.arange(len(buy)) < len(buy) // 2, 0.05, 1.0)
        data = data.assign(unit_load_cost=buy, unit_prod_price=buy * 0.5)
        sell = buy * 0.5
        load = np.full(len(buy), 3000.0)
        for backend_name in ("cvxpy", "dantzig_wolfe"):
            with self.subTest(backend_name):
                _, res = _plan(
                    rh, oc, pc, data, pv * 0, load, buy, sell, optimization_backend=backend_name
                )
                if backend_name == "dantzig_wolfe":
                    self.assertTrue((res["backend_used"] == "dantzig_wolfe").all())
                self.assertAlmostEqual(res["P_batt"].max(), 800.0, places=3)


class TestCoordinatorBattery(unittest.TestCase):
    def test_master_lp_limits_match_the_solver(self):
        cfg = _battery(PLANT, 0.5, np.full(N, 0.2))
        self.assertEqual(cfg.p_charge_max_kw, P_CHG / 1000.0)
        self.assertEqual(cfg.p_discharge_max_kw, P_DIS / 1000.0)
        self.assertEqual((cfg.eta_charge, cfg.eta_discharge), (EFF_CHG, EFF_DIS))


if __name__ == "__main__":
    unittest.main()
