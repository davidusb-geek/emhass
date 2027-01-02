#!/usr/bin/env python
"""Tests for per-battery availability windows (EV / V2G battery that is not
always connected): ``battery_availability``, per-battery ``soc_target`` at
departure and ``battery_discharge_energy_max``.

Synthetic and self-contained, built on the multi-battery test helper.
"""

import inspect
import unittest
from unittest import mock

import cvxpy as cp
import numpy as np
import pandas as pd
from scipy import optimize

import emhass.optimization as optimization_module
from tests.test_multi_battery_optimization import (
    VALID_OPTIMAL_STATUSES,
    build_optimization,
)

N = 12  # 6 h at 30 min

HOUSE_AND_EV = {
    "number_of_batteries": 2,
    # battery 0 = stationary house battery, battery 1 = EV on a DC charger
    "battery_nominal_energy_capacity": [10000, 60000],
    "battery_discharge_power_max": [5000, 7000],
    "battery_charge_power_max": [5000, 11000],
    "battery_discharge_efficiency": [0.95, 0.95],
    "battery_charge_efficiency": [0.95, 0.95],
    "battery_minimum_state_of_charge": [0.1, 0.2],
    "battery_maximum_state_of_charge": [1.0, 0.9],
    "battery_target_state_of_charge": [0.5, 0.5],
}


def scenario():
    """Cheap first half, expensive second half: an available EV is worth
    charging early and discharging late."""
    index = pd.date_range("2026-11-01", periods=N, freq="30min", tz="Europe/Brussels")
    p_pv = pd.Series([0.0] * N, index=index)
    p_load = pd.Series([1500.0] * N, index=index)
    df_input = pd.DataFrame(index=index)
    df_input["unit_load_cost"] = [0.05] * 6 + [0.45] * 6
    df_input["unit_prod_price"] = [0.01] * 6 + [0.40] * 6
    return p_pv, p_load, df_input


def capped_recovery_case(load_start=1, load_steps=6):
    """Seven-battery fixture that reaches later SOC recovery subsets."""
    load_end = load_start + load_steps
    optim = {
        "set_nocharge_from_grid": True,
        "number_of_deferrable_loads": 1,
        "nominal_power_of_deferrable_loads": [1000],
        "treat_deferrable_load_as_semi_cont": [False],
        "set_deferrable_load_single_constant": [False],
        "set_deferrable_startup_penalty": [1.0],
        "operating_hours_of_each_deferrable_load": [0],
        "start_timesteps_of_each_deferrable_load": [0],
        "end_timesteps_of_each_deferrable_load": [load_end],
        "lp_solver_timeout": 45,
    }
    plant = {
        "number_of_batteries": 7,
        "battery_nominal_energy_capacity": [2000] * 7,
        "battery_charge_power_max": [1000] * 7,
        "battery_discharge_power_max": [1000] * 7,
        "battery_charge_efficiency": [1.0] * 7,
        "battery_discharge_efficiency": [1.0] * 7,
        "battery_minimum_state_of_charge": [0.3] * 7,
        "battery_maximum_state_of_charge": [0.9] * 7,
        "battery_target_state_of_charge": [0.5] * 7,
        "maximum_power_from_grid": 0,
    }
    opt = build_optimization(optim_overrides=optim, plant_overrides=plant)
    index = pd.date_range("2026-11-01", periods=N, freq="30min", tz="Europe/Brussels")
    p_pv = pd.Series([1000.0] * 7 + [0.0] * (N - 7), index=index)
    p_load = pd.Series([0.0] * N, index=index)
    df_input = pd.DataFrame(index=index)
    df_input["unit_load_cost"] = [0.05] * N
    df_input["unit_prod_price"] = [0.01] * N
    return opt, df_input, p_pv, p_load


def solver_time_limit(options):
    """Read the time limit from the active CVXPY solver's option spelling."""
    if "time_limit" in options:
        return options["time_limit"]
    if "TimeLimit" in options:
        return options["TimeLimit"]
    return options["cplex_params"]["timelimit"]


def run(opt, **kwargs):
    # Older sources do not take battery_discharge_availability; drop it there so
    # the behavioural assertions, not a TypeError, are what fails.
    if (
        "battery_discharge_availability"
        not in inspect.signature(opt.perform_naive_mpc_optim).parameters
    ):
        kwargs.pop("battery_discharge_availability", None)
    p_pv, p_load, df_input = scenario()
    kwargs.setdefault("soc_init", [0.5, 0.5])
    kwargs.setdefault("soc_final", [0.5, 0.5])
    res = opt.perform_naive_mpc_optim(
        df_input,
        p_pv,
        p_load,
        N,
        def_total_hours=[],
        def_total_timestep=[],
        def_start_timestep=[],
        def_end_timestep=[],
        **kwargs,
    )
    return res


def run_pv_scenario(
    opt,
    pv_power,
    load_power,
    soc_init,
    soc_final,
    battery_availability=None,
    soc_target=None,
    soc_target_timestep=None,
):
    """Run the no-grid recovery path with caller-supplied PV/load profiles."""
    index = pd.date_range("2026-11-01", periods=N, freq="30min", tz="Europe/Brussels")
    p_pv = pd.Series(pv_power, index=index)
    p_load = pd.Series(load_power, index=index)
    df_input = pd.DataFrame(index=index)
    df_input["unit_load_cost"] = [0.05] * N
    df_input["unit_prod_price"] = [0.01] * N
    return opt.perform_naive_mpc_optim(
        df_input,
        p_pv,
        p_load,
        N,
        soc_init=soc_init,
        soc_final=soc_final,
        soc_target=soc_target,
        soc_target_timestep=soc_target_timestep,
        battery_availability=battery_availability,
        def_total_hours=[],
        def_total_timestep=[],
        def_start_timestep=[],
        def_end_timestep=[],
    )


def _warned(warning, text):
    """True if a mocked logger.warning call contained text."""
    return any(text in str(call.args[0]) for call in warning.call_args_list if call.args)


class TestBatteryAvailability(unittest.TestCase):
    def test_default_is_unchanged(self):
        """No availability input = identical objective and schedule."""
        a = build_optimization(plant_overrides=HOUSE_AND_EV)
        res_a = run(a)
        b = build_optimization(plant_overrides=HOUSE_AND_EV)
        res_b = run(b, battery_availability=[1, [1.0] * N], battery_discharge_energy_max=None)
        self.assertIn(a.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertAlmostEqual(a.prob.value, b.prob.value, places=6)
        np.testing.assert_allclose(res_a["P_batt_1"], res_b["P_batt_1"], atol=1e-6)

    def test_unavailable_steps_carry_no_power_and_freeze_soc(self):
        opt = build_optimization(plant_overrides=HOUSE_AND_EV)
        mask = [1] * 4 + [0] * (N - 4)
        res = run(opt, battery_availability=[None, mask])
        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        np.testing.assert_allclose(res["P_batt_1"].to_numpy()[4:], 0.0, atol=1e-6)
        soc = res["SOC_opt_1"].to_numpy()
        np.testing.assert_allclose(soc[4:], soc[3], atol=1e-6)
        # the house battery is not affected by the EV mask
        self.assertGreater(np.abs(res["P_batt_0"].to_numpy()).max(), 1.0)

    def test_partial_availability_scales_power(self):
        dis_cap = 0.5 * 7000
        chg_cap = 0.5 * 11000
        # Without the mask the schedule goes beyond half power, so the bounds
        # below can only hold because the ceilings are applied.
        free = build_optimization(plant_overrides=HOUSE_AND_EV)
        p_free = run(free, soc_final=[0.5, 0.4])["P_batt_1"].to_numpy()
        self.assertTrue(p_free.max() > dis_cap + 1.0 or p_free.min() < -chg_cap - 1.0)
        opt = build_optimization(plant_overrides=HOUSE_AND_EV)
        res = run(opt, battery_availability=[1, 0.5], soc_final=[0.5, 0.4])
        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        p1 = res["P_batt_1"].to_numpy()
        self.assertTrue((p1 <= dis_cap + 1e-3).all())
        self.assertTrue((p1 >= -chg_cap - 1e-3).all())

    def test_departure_target_defaults_to_last_connected_step(self):
        """soc_target[1] without a timestep is required at the last connected
        step; the house battery keeps its own (absent) target."""
        opt = build_optimization(plant_overrides=HOUSE_AND_EV)
        mask = [1] * 8 + [0] * (N - 8)
        res = run(
            opt,
            soc_init=[0.5, 0.3],
            soc_final=[0.5, 0.8],
            battery_availability=[None, mask],
            soc_target=[None, 0.8],
        )
        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        soc1 = res["SOC_opt_1"].to_numpy()
        self.assertGreaterEqual(soc1[7], 0.8 - 1e-4)
        np.testing.assert_allclose(soc1[8:], soc1[7], atol=1e-6)
        np.testing.assert_allclose(opt.param_soc_target_floor[0].value, 0.0)
        # the floor sits at the departure step, not at the horizon end
        floor1 = opt.param_soc_target_floor[1].value
        self.assertAlmostEqual(floor1[7], 0.8 * 60000)
        self.assertEqual(int(np.count_nonzero(floor1)), 1)

    def test_departure_target_with_explicit_timestep_list(self):
        opt = build_optimization(plant_overrides=HOUSE_AND_EV)
        res = run(
            opt,
            soc_init=[0.5, 0.3],
            soc_final=[0.5, 0.6],
            soc_target=[None, 0.6],
            soc_target_timestep=[None, 4],
        )
        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertGreaterEqual(res["SOC_opt_1"].to_numpy()[4], 0.6 - 1e-4)
        self.assertAlmostEqual(opt.param_soc_target_floor[1].value[4], 0.6 * 60000)
        self.assertEqual(int(np.count_nonzero(opt.param_soc_target_floor[1].value)), 1)

    def test_discharge_energy_budget_is_respected(self):
        """Expensive second half makes V2G attractive; the budget caps it."""
        free = build_optimization(plant_overrides=HOUSE_AND_EV)
        res_free = run(free, soc_init=[0.5, 0.8], soc_final=[0.5, 0.3])
        dis_free = np.clip(res_free["P_batt_1"].to_numpy(), 0, None).sum() * 0.5 / 0.95
        budget = 4000.0
        self.assertGreater(dis_free, budget)
        capped = build_optimization(plant_overrides=HOUSE_AND_EV)
        res = run(
            capped,
            soc_init=[0.5, 0.8],
            soc_final=[0.5, 0.75],
            battery_discharge_energy_max=[None, budget],
        )
        self.assertIn(capped.optim_status, VALID_OPTIMAL_STATUSES)
        dis = np.clip(res["P_batt_1"].to_numpy(), 0, None).sum() * 0.5 / 0.95
        self.assertLessEqual(dis, budget + 1e-3)
        # the cap binds: V2G is worth more than the budget allows
        self.assertAlmostEqual(dis, budget, delta=1.0)

    def test_high_soc_with_budget_alone_stays_feasible(self):
        """A fully available battery above soc_max whose discharge budget is
        too small to come down must not make the LP infeasible."""
        opt = build_optimization(plant_overrides=HOUSE_AND_EV)
        run(
            opt,
            soc_init=[0.5, 0.95],
            soc_final=[0.5, 0.9],
            battery_discharge_energy_max=[None, 1000],
        )
        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertEqual(opt.param_soc_high_required[1].value, 0.0)

    def test_recovery_stays_required_when_the_window_allows_it(self):
        """A partly available EV below soc_min that CAN recover while plugged
        in keeps the minimum SOC enforced."""
        opt = build_optimization(plant_overrides=HOUSE_AND_EV)
        res = run(
            opt,
            soc_init=[0.5, 0.15],
            soc_final=[0.5, 0.3],
            battery_availability=[None, [1] * 6 + [0] * (N - 6)],
        )
        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertEqual(opt.param_soc_low_required[1].value, 1.0)
        self.assertGreaterEqual(res["SOC_opt_1"].to_numpy()[5], 0.2 - 1e-4)

    def test_recovery_check_counts_charge_efficiency(self):
        """The EV is plugged in for one 30 min step. It charges at 11000 W on the
        grid side with 0.95 efficiency, so it can store at most
        11000 * 0.95 * 0.5 = 5225 Wh (not 5500). A 5400 Wh gap to soc_min cannot
        be closed, so the minimum is dropped with a warning instead of the
        problem going infeasible. Gaps inside the real reach keep it enforced,
        including at half availability, which halves the terminal limit before
        the efficiency (0.5 * 11000 * 0.95 * 0.5 = 2612.5 Wh).
        """
        one_step = [1] + [0] * (N - 1)
        half_step = [0.5] + [0] * (N - 1)
        # (soc_init, EV availability, low_gap Wh, recoverable)
        cases = (
            (0.11, one_step, 5400, False),
            (0.115, one_step, 5100, True),
            (0.157, half_step, 2580, True),
            (0.155, half_step, 2700, False),
        )
        for soc_init, availability, gap, recoverable in cases:
            with self.subTest(soc_init=soc_init, gap=gap):
                opt = build_optimization(plant_overrides=HOUSE_AND_EV)
                with mock.patch.object(opt.logger, "warning", wraps=opt.logger.warning) as warning:
                    res = run(
                        opt,
                        soc_init=[0.5, soc_init],
                        soc_final=[0.5, 0.2],
                        battery_availability=[None, availability],
                    )
                self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
                self.assertAlmostEqual(opt.param_soc_low_gap[1].value, gap, places=3)
                warned = _warned(warning, "cannot recover")
                if recoverable:
                    self.assertEqual(opt.param_soc_low_required[1].value, 1.0)
                    self.assertFalse(warned)
                    self.assertGreaterEqual(res["SOC_opt_1"].to_numpy()[0], 0.2 - 1e-4)
                else:
                    self.assertEqual(opt.param_soc_low_required[1].value, 0.0)
                    self.assertTrue(warned)

    def test_recovery_check_with_derating_below_soc_min(self):
        """Below soc_min the SoC may not fall before it recovers, so the EV
        cannot dip under a derating threshold to charge faster. From 0.11 with
        [[0.1, 0.2]] and three connected steps it stores at most
        3 * 11000 * 0.2 * 0.5 = 3300 Wh, short of the 5400 Wh gap, so the
        minimum is dropped with a warning instead of the run going infeasible.
        From 0.17 the 1800 Wh gap fits and the minimum stays enforced.
        """
        plant = dict(HOUSE_AND_EV, battery_charge_power_derating=[[0.1, 0.2]])
        three_steps = [1, 1, 1] + [0] * (N - 3)
        for soc_init, recoverable in ((0.11, False), (0.17, True)):
            with self.subTest(soc_init=soc_init):
                opt = build_optimization(plant_overrides=plant)
                with mock.patch.object(opt.logger, "warning", wraps=opt.logger.warning) as warning:
                    run(
                        opt,
                        soc_init=[0.5, soc_init],
                        soc_final=[0.5, 0.2],
                        battery_availability=[None, three_steps],
                    )
                self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
                warned = _warned(warning, "cannot recover")
                self.assertEqual(warned, not recoverable)
                self.assertEqual(opt.param_soc_low_required[1].value, float(recoverable))

    def test_no_grid_recovery_uses_derating_at_step_start_soc(self):
        """Use full rate below the threshold and derated rate above it."""
        for soc_init, soc_min, recoverable in ((0.05, 0.1, True), (0.11, 0.15, False)):
            with self.subTest(soc_init=soc_init, soc_min=soc_min):
                plant = {
                    "battery_nominal_energy_capacity": 1000,
                    "battery_charge_power_max": 200,
                    "battery_discharge_power_max": 200,
                    "battery_charge_efficiency": 1.0,
                    "battery_discharge_efficiency": 1.0,
                    "battery_minimum_state_of_charge": soc_min,
                    "battery_maximum_state_of_charge": 0.9,
                    "battery_target_state_of_charge": 0.5,
                    "battery_charge_power_derating": [[0.1, 0.1]],
                }
                opt = build_optimization(
                    optim_overrides={"set_nocharge_from_grid": True}, plant_overrides=plant
                )

                with mock.patch.object(opt.logger, "warning", wraps=opt.logger.warning) as warning:
                    res = run_pv_scenario(
                        opt,
                        [200.0] + [0.0] * (N - 1),
                        [0.0] * N,
                        soc_init=soc_init,
                        soc_final=soc_min,
                    )

                self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
                self.assertEqual(opt.param_soc_low_required[0].value, float(recoverable))
                self.assertEqual(_warned(warning, "cannot recover"), not recoverable)
                if recoverable:
                    self.assertGreaterEqual(res["SOC_opt"].iloc[0], soc_min - 1e-4)

    def test_recovery_milp_is_sparse_and_uses_one_timeout_budget(self):
        """SOC state recurrences keep threshold rows linear and both MILPs share time."""
        nnz_by_horizon = {}
        for steps in (48, 96):
            with self.subTest(steps=steps):
                opt = build_optimization(
                    optim_overrides={
                        "delta_forecast_daily": pd.Timedelta(hours=steps / 2),
                        "lp_solver_timeout": 10,
                    },
                    plant_overrides={
                        "battery_nominal_energy_capacity": 1000,
                        "battery_charge_power_max": 200,
                        "battery_discharge_power_max": 200,
                        "battery_charge_efficiency": 1.0,
                        "battery_discharge_efficiency": 1.0,
                        "battery_minimum_state_of_charge": 0.1,
                        "battery_maximum_state_of_charge": 0.9,
                        "battery_charge_power_derating": [[0.1, 0.5], [0.5, 0.2]],
                    },
                )
                opt.param_load_forecast.value = np.zeros(steps)
                calls = []
                solve_milp = optimize.milp

                def record_milp(*args, _calls=calls, _solve_milp=solve_milp, **kwargs):
                    constraints = kwargs["constraints"]
                    _calls.append((constraints.A.nnz, kwargs["options"]["time_limit"]))
                    return _solve_milp(*args, **kwargs)

                with mock.patch.object(optimize, "milp", side_effect=record_milp):
                    shortfalls = opt._joint_pv_recovery_shortfalls(
                        [0],
                        {0: 50.0},
                        opt._battery_conf_as_lists(),
                        [0.05],
                        np.asarray([200.0] + [0.0] * (steps - 1)),
                    )

                np.testing.assert_allclose(shortfalls, [0.0], rtol=0.0, atol=1e-6)
                self.assertEqual(len(calls), 2)
                self.assertTrue(all(0 < time_limit <= 10 for _, time_limit in calls))
                self.assertLessEqual(calls[1][1], calls[0][1])
                nnz_by_horizon[steps] = calls[0][0]

        self.assertLess(nnz_by_horizon[96], nnz_by_horizon[48] * 3)

    def test_recovery_deadline_skips_refinement_and_keeps_first_stage_shortfalls(self):
        """A first-stage optimum at the shared deadline needs no refinement call."""
        opt = build_optimization(
            optim_overrides={"lp_solver_timeout": 10},
            plant_overrides={
                "battery_nominal_energy_capacity": 1000,
                "battery_charge_power_max": 200,
                "battery_discharge_power_max": 200,
                "battery_charge_efficiency": 1.0,
                "battery_discharge_efficiency": 1.0,
                "battery_minimum_state_of_charge": 0.1,
                "battery_maximum_state_of_charge": 0.9,
                "battery_charge_power_derating": [[0.1, 0.5], [0.5, 0.2]],
            },
        )
        n_steps = opt.num_timesteps
        opt.param_load_forecast.value = np.zeros(n_steps)
        fake_clock = [0.0]
        time_limits = []
        solve_milp = optimize.milp

        def finish_at_deadline(*args, **kwargs):
            time_limits.append(kwargs["options"]["time_limit"])
            if len(time_limits) == 1:
                result = solve_milp(*args, **kwargs)
                fake_clock[0] = 10.0
                return result
            raise AssertionError("refinement must not start after the shared deadline")

        with (
            mock.patch.object(
                optimization_module.time, "perf_counter", side_effect=lambda: fake_clock[0]
            ),
            mock.patch.object(optimize, "milp", side_effect=finish_at_deadline),
        ):
            shortfalls = opt._joint_pv_recovery_shortfalls(
                [0],
                {0: 50.0},
                opt._battery_conf_as_lists(),
                [0.05],
                np.asarray([20.0] + [0.0] * (n_steps - 1)),
            )

        self.assertEqual(len(time_limits), 1)
        self.assertEqual(time_limits[0], 10.0)
        np.testing.assert_allclose(shortfalls, [40.0], atol=1e-6)

    def test_refinement_timeout_keeps_proven_first_stage_shortfalls(self):
        """An unfinished charge-minimization stage keeps the proven slack optimum."""
        opt = build_optimization(
            optim_overrides={"lp_solver_timeout": 10},
            plant_overrides={
                "battery_nominal_energy_capacity": 1000,
                "battery_charge_power_max": 200,
                "battery_discharge_power_max": 200,
                "battery_charge_efficiency": 1.0,
                "battery_discharge_efficiency": 1.0,
                "battery_minimum_state_of_charge": 0.1,
                "battery_maximum_state_of_charge": 0.9,
                "battery_charge_power_derating": [[0.1, 0.5], [0.5, 0.2]],
            },
        )
        n_steps = opt.num_timesteps
        opt.param_load_forecast.value = np.zeros(n_steps)
        fake_clock = [0.0]
        time_limits = []
        solve_milp = optimize.milp

        def time_out_refinement(*args, **kwargs):
            time_limits.append(kwargs["options"]["time_limit"])
            if len(time_limits) == 1:
                result = solve_milp(*args, **kwargs)
                fake_clock[0] = 8.0
                return result
            return optimize.OptimizeResult(success=False, x=None, status=1)

        with (
            mock.patch.object(
                optimization_module.time, "perf_counter", side_effect=lambda: fake_clock[0]
            ),
            mock.patch.object(optimize, "milp", side_effect=time_out_refinement),
        ):
            shortfalls = opt._joint_pv_recovery_shortfalls(
                [0],
                {0: 50.0},
                opt._battery_conf_as_lists(),
                [0.05],
                np.asarray([20.0] + [0.0] * (n_steps - 1)),
            )

        self.assertEqual(len(time_limits), 2)
        self.assertEqual(time_limits, [10.0, 2.0])
        np.testing.assert_allclose(shortfalls, [40.0], atol=1e-6)

    def test_unproven_recovery_milp_keeps_floor_for_dispatch(self):
        """An auxiliary incumbent without an optimality proof cannot relax SOC."""
        for has_incumbent in (False, True):
            with self.subTest(has_incumbent=has_incumbent):
                opt = build_optimization(
                    optim_overrides={"lp_solver_timeout": 10},
                    plant_overrides={
                        "battery_nominal_energy_capacity": 1000,
                        "battery_charge_power_max": 1000,
                        "battery_discharge_power_max": 1000,
                        "battery_charge_efficiency": 1.0,
                        "battery_discharge_efficiency": 1.0,
                        "battery_minimum_state_of_charge": 0.1,
                        "battery_maximum_state_of_charge": 0.9,
                    },
                )
                solve_milp = optimize.milp

                def timed_out(
                    *args,
                    _solve_milp=solve_milp,
                    _has_incumbent=has_incumbent,
                    **kwargs,
                ):
                    incumbent = _solve_milp(*args, **kwargs).x if _has_incumbent else None
                    return optimize.OptimizeResult(success=False, x=incumbent, status=1)

                with mock.patch.object(optimize, "milp", side_effect=timed_out):
                    res = run_pv_scenario(
                        opt,
                        [1000.0] + [0.0] * (N - 1),
                        [0.0] * N,
                        soc_init=0.05,
                        soc_final=0.1,
                    )

                self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
                self.assertEqual(opt.param_soc_low_required[0].value, 1.0)
                self.assertGreaterEqual(res["SOC_opt"].iloc[0], 0.1 - 1e-4)

    def test_absent_ev_below_min_soc_stays_feasible(self):
        """An EV that is not connected at all, with soc_init below soc_min,
        must not make the LP infeasible (no recovery is possible)."""
        opt = build_optimization(plant_overrides=HOUSE_AND_EV)
        res = run(
            opt,
            soc_init=[0.5, 0.1],
            soc_final=[0.5, 0.1],
            battery_availability=[1, 0],
        )
        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        np.testing.assert_allclose(res["P_batt_1"].to_numpy(), 0.0, atol=1e-6)
        np.testing.assert_allclose(res["SOC_opt_1"].to_numpy(), 0.1, atol=1e-6)

    def test_no_grid_charge_shares_insufficient_pv_between_low_soc_batteries(self):
        """No PV leaves both below-minimum batteries outside the enforced range."""
        opt = build_optimization(
            optim_overrides={"set_nocharge_from_grid": True},
            plant_overrides=HOUSE_AND_EV,
        )
        with mock.patch.object(opt.logger, "warning", wraps=opt.logger.warning) as warning:
            res = run(opt, soc_init=[0.05, 0.15], soc_final=[0.05, 0.15])

        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertEqual(len(res), N)
        self.assertEqual(opt.param_soc_low_required[0].value, 0.0)
        self.assertEqual(opt.param_soc_low_required[1].value, 0.0)
        np.testing.assert_allclose(res["P_batt_0"].to_numpy(), 0.0, atol=1e-6)
        np.testing.assert_allclose(res["P_batt_1"].to_numpy(), 0.0, atol=1e-6)
        np.testing.assert_allclose(res["SOC_opt_0"].to_numpy(), 0.05, atol=1e-6)
        np.testing.assert_allclose(res["SOC_opt_1"].to_numpy(), 0.15, atol=1e-6)
        self.assertTrue(_warned(warning, "available PV forecast"))

    def test_shared_pv_is_not_overcounted_across_recovery_gaps(self):
        """The higher-efficiency battery recovers while the other gets a shortfall."""
        plant = dict(HOUSE_AND_EV, battery_charge_efficiency=[1.0, 0.5])
        opt = build_optimization(
            optim_overrides={"set_nocharge_from_grid": True}, plant_overrides=plant
        )
        index = pd.date_range("2026-11-01", periods=N, freq="30min", tz="Europe/Brussels")
        p_pv = pd.Series([100.0] + [0.0] * (N - 1), index=index)
        p_load = pd.Series([0.0] * N, index=index)
        df_input = pd.DataFrame(index=index)
        df_input["unit_load_cost"] = [0.05] * N
        df_input["unit_prod_price"] = [0.01] * N
        soc_init = [0.098, 0.199666666667]
        gaps_wh = [
            (plant["battery_minimum_state_of_charge"][k] - soc_init[k])
            * plant["battery_nominal_energy_capacity"][k]
            for k in range(2)
        ]
        pv_input_wh = float(p_pv.iloc[0]) * opt.time_step
        efficiencies = plant["battery_charge_efficiency"]
        # Either battery alone can recover from this 50 Wh PV input, but their
        # combined input requirement is 20 Wh / 1.0 + 20 Wh / 0.5 = 60 Wh.
        self.assertGreaterEqual(pv_input_wh * efficiencies[0], gaps_wh[0] - 1e-6)
        self.assertGreaterEqual(pv_input_wh * efficiencies[1], gaps_wh[1] - 1e-6)
        self.assertGreater(
            sum(gap / efficiency for gap, efficiency in zip(gaps_wh, efficiencies, strict=True)),
            pv_input_wh,
        )

        with mock.patch.object(opt.logger, "warning", wraps=opt.logger.warning) as warning:
            res = opt.perform_naive_mpc_optim(
                df_input,
                p_pv,
                p_load,
                N,
                soc_init=soc_init,
                soc_final=soc_init,
                def_total_hours=[],
                def_total_timestep=[],
                def_start_timestep=[],
                def_end_timestep=[],
            )

        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertEqual(opt.param_soc_low_required[0].value, 1.0)
        self.assertEqual(opt.param_soc_low_required[1].value, 0.0)
        self.assertGreaterEqual(
            res["SOC_opt_0"].iloc[0], plant["battery_minimum_state_of_charge"][0]
        )
        self.assertGreaterEqual(res["SOC_opt_1"].min(), soc_init[1] - 1e-6)
        self.assertTrue(_warned(warning, "recover jointly"))

    def test_pv_recovery_respects_input_charge_power_and_efficiency(self):
        """The no-grid estimates use the same input-side cap and efficiency as the solver."""
        plant = {
            "number_of_batteries": 2,
            "battery_nominal_energy_capacity": [10000, 10000],
            "battery_charge_power_max": [5000, 5000],
            "battery_discharge_power_max": [5000, 5000],
            "battery_charge_efficiency": [0.5, 0.5],
            "battery_discharge_efficiency": [1.0, 1.0],
            "battery_minimum_state_of_charge": [0.3, 0.3],
            "battery_maximum_state_of_charge": [0.9, 0.9],
            "battery_target_state_of_charge": [0.5, 0.5],
        }
        opt = build_optimization(
            optim_overrides={"set_nocharge_from_grid": True}, plant_overrides=plant
        )
        reach_wh = opt._max_charge_reach_wh(
            0,
            opt._battery_conf_as_lists(),
            np.ones(2),
            2,
            1300.0,
            solar_power=np.array([20000.0, 2000.0]),
        )
        self.assertAlmostEqual(reach_wh - 1300.0, 1750.0, places=6)

        with mock.patch.object(opt.logger, "warning", wraps=opt.logger.warning) as warning:
            res = run_pv_scenario(
                opt,
                [20000.0, 2000.0] + [0.0] * (N - 2),
                [0.0] * N,
                soc_init=[0.13, 0.13],
                soc_final=[0.13, 0.13],
            )

        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        requirements = [p.value for p in opt.param_soc_low_required]
        self.assertEqual(len(res), N)
        self.assertLess(sum(requirements), 2.0)
        self.assertTrue(_warned(warning, "recover jointly"))

    def test_no_grid_recovery_respects_deferrable_group_charge_cap(self):
        """A battery group's shared power limit also bounds recovery charge."""
        optim = {
            "set_nocharge_from_grid": True,
            "number_of_deferrable_loads": 1,
            "nominal_power_of_deferrable_loads": [1000],
            "treat_deferrable_load_as_semi_cont": [False],
            "set_deferrable_load_single_constant": [False],
            "set_deferrable_startup_penalty": [False],
            "operating_hours_of_each_deferrable_load": [0],
            "start_timesteps_of_each_deferrable_load": [0],
            "end_timesteps_of_each_deferrable_load": [0],
            "deferrable_load_groups": [{"names": ["deferrable0", "battery0"], "max_power": 200}],
        }
        plant = {
            "battery_nominal_energy_capacity": 10000,
            "battery_charge_power_max": 5000,
            "battery_discharge_power_max": 5000,
            "battery_charge_efficiency": 1.0,
            "battery_discharge_efficiency": 1.0,
            "battery_minimum_state_of_charge": 0.1,
            "battery_maximum_state_of_charge": 0.9,
            "battery_target_state_of_charge": 0.5,
            "maximum_power_from_grid": 0,
        }
        opt = build_optimization(optim_overrides=optim, plant_overrides=plant)

        run_pv_scenario(
            opt,
            [5000.0] + [0.0] * (N - 1),
            [0.0] * N,
            soc_init=0.05,
            soc_final=0.1,
        )

        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertEqual(opt.param_soc_low_required[0].value, 0.0)

    def test_no_grid_recovery_counts_mandatory_scalar_load_in_group_cap(self):
        for group_cap, expected_shortfall in ((1000.0, 500.0), (2000.0, 0.0)):
            with self.subTest(group_cap=group_cap):
                opt = build_optimization(
                    optim_overrides={
                        "set_nocharge_from_grid": True,
                        "number_of_deferrable_loads": 1,
                        "nominal_power_of_deferrable_loads": [1000],
                        "treat_deferrable_load_as_semi_cont": [False],
                        "set_deferrable_load_single_constant": [False],
                        "set_deferrable_startup_penalty": [0.0],
                        "operating_hours_of_each_deferrable_load": [0],
                        "start_timesteps_of_each_deferrable_load": [0],
                        "end_timesteps_of_each_deferrable_load": [0],
                        "deferrable_load_groups": [
                            {
                                "names": ["deferrable0", "battery0"],
                                "max_power": group_cap,
                            }
                        ],
                    },
                    plant_overrides={
                        "battery_nominal_energy_capacity": 10000,
                        "battery_charge_power_max": 1000,
                        "battery_discharge_power_max": 1000,
                        "battery_charge_efficiency": 1.0,
                        "battery_discharge_efficiency": 1.0,
                        "battery_minimum_state_of_charge": 0.1,
                        "battery_maximum_state_of_charge": 0.9,
                        "maximum_power_from_grid": 0,
                    },
                )
                n_steps = opt.num_timesteps
                opt.param_load_forecast.value = np.zeros(n_steps)
                scalar_load_requirements = [
                    (0, 500.0, np.asarray([1000.0] + [0.0] * (n_steps - 1)), False, None)
                ]
                shortfalls = opt._joint_pv_recovery_shortfalls(
                    [0],
                    {0: 500.0},
                    opt._battery_conf_as_lists(),
                    [0.05],
                    np.asarray([2000.0] + [0.0] * (n_steps - 1)),
                    scalar_load_requirements=scalar_load_requirements,
                )

                self.assertIsNotNone(shortfalls)
                self.assertAlmostEqual(float(shortfalls[0]), expected_shortfall, delta=1e-6)

    def test_no_grid_recovery_respects_support_battery_maximum_soc(self):
        for support_max_soc, expected_shortfall in ((0.2, None), (0.6, 0.0)):
            with self.subTest(support_max_soc=support_max_soc):
                opt = build_optimization(
                    optim_overrides={"set_nocharge_from_grid": True},
                    plant_overrides={
                        "number_of_batteries": 2,
                        "battery_nominal_energy_capacity": [10000, 1000],
                        "battery_charge_power_max": [1000, 1000],
                        "battery_discharge_power_max": [1000, 1000],
                        "battery_charge_efficiency": [1.0, 1.0],
                        "battery_discharge_efficiency": [1.0, 1.0],
                        "battery_minimum_state_of_charge": [0.1, 0.1],
                        "battery_maximum_state_of_charge": [0.9, support_max_soc],
                        "maximum_power_from_grid": 0,
                    },
                )
                n_steps = opt.num_timesteps
                opt.param_load_forecast.value = np.asarray([0.0, 1000.0] + [0.0] * (n_steps - 2))

                shortfalls = opt._joint_pv_recovery_shortfalls(
                    [0],
                    {0: 500.0},
                    opt._battery_conf_as_lists(),
                    [0.05, 0.2],
                    np.asarray([1800.0, 0.0] + [0.0] * (n_steps - 2)),
                )

                if expected_shortfall is None:
                    self.assertIsNone(shortfalls)
                else:
                    self.assertIsNotNone(shortfalls)
                    self.assertAlmostEqual(float(shortfalls[0]), expected_shortfall, delta=1e-6)

    def test_above_max_support_battery_does_not_recharge_after_recovery(self):
        opt = build_optimization(
            optim_overrides={"set_nocharge_from_grid": True},
            plant_overrides={
                "number_of_batteries": 2,
                "battery_nominal_energy_capacity": [10000, 1000],
                "battery_charge_power_max": [1000, 1000],
                "battery_discharge_power_max": [1000, 1000],
                "battery_charge_efficiency": [1.0, 1.0],
                "battery_discharge_efficiency": [1.0, 1.0],
                "battery_minimum_state_of_charge": [0.1, 0.1],
                "battery_maximum_state_of_charge": [0.9, 0.2],
                "maximum_power_from_grid": 0,
            },
        )

        res = run_pv_scenario(
            opt,
            [0.0, 1400.0] + [0.0] * (N - 2),
            [400.0, 0.0, 600.0] + [0.0] * (N - 3),
            soc_init=[0.05, 0.4],
            soc_final=[0.05, 0.2],
        )

        self.assertEqual(opt.optim_status, "Optimal")
        self.assertEqual(opt.param_soc_low_required[0].value, 0.0)
        self.assertEqual(opt.param_soc_high_required[1].value, 1.0)
        self.assertLessEqual(float(res["SOC_opt_1"].max()), 0.2 + 1e-4)
        self.assertLessEqual(float(res["P_grid"].clip(lower=0.0).max()), 1e-3)

    def test_no_grid_recovery_leaves_electric_thermal_demand_to_dispatch(self):
        opt = build_optimization(
            optim_overrides={
                "set_nocharge_from_grid": True,
                "number_of_deferrable_loads": 1,
                "nominal_power_of_deferrable_loads": [1000],
                "treat_deferrable_load_as_semi_cont": [False],
                "set_deferrable_load_single_constant": [False],
                "set_deferrable_startup_penalty": [0.0],
                "operating_hours_of_each_deferrable_load": [0],
                "start_timesteps_of_each_deferrable_load": [0],
                "end_timesteps_of_each_deferrable_load": [0],
                "def_load_config": [
                    {
                        "thermal_config": {
                            "heating_rate": 2.0,
                            "cooling_constant": 0.0,
                            "start_temperature": 20.0,
                            "min_temperatures": [21.0] * N,
                            "max_temperatures": [26.0] * N,
                            "desired_temperatures": [21.0] * N,
                        }
                    }
                ],
            },
            plant_overrides={
                "battery_nominal_energy_capacity": 10000,
                "battery_charge_power_max": 1000,
                "battery_discharge_power_max": 1000,
                "battery_charge_efficiency": 1.0,
                "battery_discharge_efficiency": 1.0,
                "battery_minimum_state_of_charge": 0.1,
                "battery_maximum_state_of_charge": 0.9,
                "maximum_power_from_grid": 0,
            },
        )
        index = pd.date_range("2026-11-01", periods=N, freq="30min", tz="Europe/Brussels")
        df_input = pd.DataFrame(
            {
                "unit_load_cost": [0.05] * N,
                "unit_prod_price": [0.01] * N,
                "outdoor_temperature_forecast": [15.0] * N,
            },
            index=index,
        )
        res = opt.perform_naive_mpc_optim(
            df_input,
            pd.Series([1000.0] + [0.0] * (N - 1), index=index),
            pd.Series([0.0] * N, index=index),
            N,
            soc_init=0.05,
            soc_final=0.05,
            def_total_hours=[0],
            def_total_timestep=[0],
            def_start_timestep=[0],
            def_end_timestep=[0],
        )

        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertEqual(opt.param_soc_low_required[0].value, 0.0)
        self.assertAlmostEqual(float(res["P_deferrable0"].iloc[0]), 1000.0, delta=1e-3)

    def test_no_grid_recovery_does_not_reserve_pv_for_optional_running_load(self):
        opt = build_optimization(
            optim_overrides={
                "set_nocharge_from_grid": True,
                "number_of_deferrable_loads": 1,
                "nominal_power_of_deferrable_loads": [1000],
                "treat_deferrable_load_as_semi_cont": [True],
                "set_deferrable_load_single_constant": [False],
                "set_deferrable_startup_penalty": [0.0],
                "deferrable_load_max_cost": [0.001],
                "def_current_state": [True],
                "operating_hours_of_each_deferrable_load": [0],
                "start_timesteps_of_each_deferrable_load": [0],
                "end_timesteps_of_each_deferrable_load": [0],
            },
            plant_overrides={
                "battery_nominal_energy_capacity": 10000,
                "battery_charge_power_max": 1000,
                "battery_discharge_power_max": 1000,
                "battery_charge_efficiency": 1.0,
                "battery_discharge_efficiency": 1.0,
                "battery_minimum_state_of_charge": 0.1,
                "battery_maximum_state_of_charge": 0.9,
                "maximum_power_from_grid": 0,
            },
        )
        index = pd.date_range("2026-11-01", periods=N, freq="30min", tz="Europe/Brussels")
        df_input = pd.DataFrame(
            {"unit_load_cost": [0.05] * N, "unit_prod_price": [0.01] * N},
            index=index,
        )
        res = opt.perform_naive_mpc_optim(
            df_input,
            pd.Series([1000.0] + [0.0] * (N - 1), index=index),
            pd.Series([0.0] * N, index=index),
            N,
            soc_init=0.05,
            soc_final=0.1,
            def_total_hours=[0],
            def_total_timestep=[1],
            def_start_timestep=[0],
            def_end_timestep=[0],
        )

        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertEqual(opt.param_soc_low_required[0].value, 1.0)
        self.assertGreaterEqual(float(res["SOC_opt"].iloc[0]), 0.1 - 1e-4)

    def test_no_grid_recovery_keeps_full_target_for_pinned_max_cost_load(self):
        opt = build_optimization(
            optim_overrides={
                "set_nocharge_from_grid": True,
                "number_of_deferrable_loads": 1,
                "nominal_power_of_deferrable_loads": [1000],
                "treat_deferrable_load_as_semi_cont": [True],
                "set_deferrable_load_single_constant": [False],
                "set_deferrable_startup_penalty": [0.0],
                "deferrable_load_max_cost": [0.001],
                "def_current_state": [True],
                "def_current_power": [1000],
                "operating_hours_of_each_deferrable_load": [0],
                "start_timesteps_of_each_deferrable_load": [0],
                "end_timesteps_of_each_deferrable_load": [0],
            },
            plant_overrides={
                "battery_nominal_energy_capacity": 10000,
                "battery_charge_power_max": 1000,
                "battery_discharge_power_max": 1000,
                "battery_charge_efficiency": 1.0,
                "battery_discharge_efficiency": 1.0,
                "battery_minimum_state_of_charge": 0.1,
                "battery_maximum_state_of_charge": 0.9,
                "maximum_power_from_grid": 0,
            },
        )
        index = pd.date_range("2026-11-01", periods=N, freq="30min", tz="Europe/Brussels")
        df_input = pd.DataFrame(
            {"unit_load_cost": [0.05] * N, "unit_prod_price": [0.01] * N},
            index=index,
        )
        res = opt.perform_naive_mpc_optim(
            df_input,
            pd.Series([1000.0, 1000.0] + [0.0] * (N - 2), index=index),
            pd.Series([0.0] * N, index=index),
            N,
            soc_init=0.05,
            soc_final=0.05,
            def_total_hours=[0],
            def_total_timestep=[2],
            def_start_timestep=[0],
            def_end_timestep=[0],
        )

        self.assertEqual(opt.optim_status, "Optimal")
        self.assertEqual(opt.param_soc_low_required[0].value, 0.0)
        np.testing.assert_allclose(res["P_deferrable0"].to_numpy()[:2], [1000.0, 1000.0], atol=1e-3)

    def test_individually_unreachable_battery_does_not_consume_shared_pv(self):
        """A gap that cannot fit the PV budget is excluded before allocation."""
        plant = {
            "number_of_batteries": 2,
            "battery_nominal_energy_capacity": [1000, 1000],
            "battery_charge_power_max": [200, 200],
            "battery_discharge_power_max": [200, 200],
            "battery_charge_efficiency": [1.0, 0.5],
            "battery_discharge_efficiency": [1.0, 1.0],
            "battery_minimum_state_of_charge": [0.1, 0.1],
            "battery_maximum_state_of_charge": [0.9, 0.9],
            "battery_target_state_of_charge": [0.5, 0.5],
        }
        opt = build_optimization(
            optim_overrides={"set_nocharge_from_grid": True}, plant_overrides=plant
        )

        run_pv_scenario(
            opt,
            [100.0] + [0.0] * (N - 1),
            [0.0] * N,
            soc_init=[0.04, 0.08],
            soc_final=[0.1, 0.1],
        )

        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertEqual(opt.param_soc_low_required[0].value, 0.0)
        self.assertEqual(opt.param_soc_low_required[1].value, 1.0)

    def test_no_grid_recovery_respects_charge_ramp_to_zero_pv_step(self):
        """A zero-PV following step constrains the previous charge ramp."""
        plant = {
            "battery_nominal_energy_capacity": 10000,
            "battery_charge_power_max": 1000,
            "battery_discharge_power_max": 1000,
            "battery_charge_efficiency": 1.0,
            "battery_discharge_efficiency": 1.0,
            "battery_minimum_state_of_charge": 0.1,
            "battery_maximum_state_of_charge": 0.9,
            "battery_target_state_of_charge": 0.5,
        }
        opt = build_optimization(
            optim_overrides={
                "set_nocharge_from_grid": True,
                "set_battery_dynamic": True,
                "battery_dynamic_max": 0.2,
                "battery_dynamic_min": -0.2,
            },
            plant_overrides=plant,
        )

        run_pv_scenario(
            opt,
            [1000.0] + [0.0] * (N - 1),
            [0.0] * N,
            soc_init=0.08,
            soc_final=0.1,
        )

        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertEqual(opt.param_soc_low_required[0].value, 0.0)

    def test_no_grid_recovery_counts_pinned_sequence_load(self):
        """PV committed to the only valid sequence placement cannot charge."""
        optim = {
            "set_nocharge_from_grid": True,
            "number_of_deferrable_loads": 1,
            "nominal_power_of_deferrable_loads": [[1000]],
            "treat_deferrable_load_as_semi_cont": [False],
            "set_deferrable_load_single_constant": [False],
            "set_deferrable_startup_penalty": [False],
            "operating_hours_of_each_deferrable_load": [0],
            "start_timesteps_of_each_deferrable_load": [0],
            "end_timesteps_of_each_deferrable_load": [1],
        }
        plant = {
            "battery_nominal_energy_capacity": 10000,
            "battery_charge_power_max": 2000,
            "battery_discharge_power_max": 2000,
            "battery_charge_efficiency": 1.0,
            "battery_discharge_efficiency": 1.0,
            "battery_minimum_state_of_charge": 0.1,
            "battery_maximum_state_of_charge": 0.9,
            "battery_target_state_of_charge": 0.5,
            "maximum_power_from_grid": 0,
        }
        opt = build_optimization(optim_overrides=optim, plant_overrides=plant)
        index = pd.date_range("2026-11-01", periods=N, freq="30min", tz="Europe/Brussels")
        p_pv = pd.Series([1000.0] + [0.0] * (N - 1), index=index)
        p_load = pd.Series([0.0] * N, index=index)
        df_input = pd.DataFrame(index=index)
        df_input["unit_load_cost"] = [0.05] * N
        df_input["unit_prod_price"] = [0.01] * N

        res = opt.perform_naive_mpc_optim(
            df_input,
            p_pv,
            p_load,
            N,
            soc_init=0.05,
            soc_final=0.1,
            def_total_hours=[0],
            def_total_timestep=[],
            def_start_timestep=[0],
            def_end_timestep=[1],
        )

        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertEqual(opt.param_soc_low_required[0].value, 0.0)
        self.assertGreaterEqual(res["P_deferrable0"].iloc[0], 999.0)

    def test_no_grid_recovery_ignores_non_electric_scalar_and_sequence_loads(self):
        for load_type in ("scalar", "sequence"):
            with self.subTest(load_type=load_type):
                is_sequence = load_type == "sequence"
                opt = build_optimization(
                    optim_overrides={
                        "set_nocharge_from_grid": True,
                        "number_of_deferrable_loads": 1,
                        "nominal_power_of_deferrable_loads": [[1000] if is_sequence else 1000],
                        "treat_deferrable_load_as_semi_cont": [False],
                        "set_deferrable_load_single_constant": [False],
                        "set_deferrable_startup_penalty": [False],
                        "operating_hours_of_each_deferrable_load": [0],
                        "start_timesteps_of_each_deferrable_load": [0],
                        "end_timesteps_of_each_deferrable_load": [1],
                        "is_electric_load": [False],
                    },
                    plant_overrides={
                        "battery_nominal_energy_capacity": 10000,
                        "battery_charge_power_max": 2000,
                        "battery_discharge_power_max": 2000,
                        "battery_charge_efficiency": 1.0,
                        "battery_discharge_efficiency": 1.0,
                        "battery_minimum_state_of_charge": 0.1,
                        "battery_maximum_state_of_charge": 0.9,
                        "maximum_power_from_grid": 0,
                    },
                )
                index = pd.date_range("2026-11-01", periods=N, freq="30min", tz="Europe/Brussels")
                df_input = pd.DataFrame(index=index)
                df_input["unit_load_cost"] = [0.05] * N
                df_input["unit_prod_price"] = [0.01] * N
                res = opt.perform_naive_mpc_optim(
                    df_input,
                    pd.Series([1000.0] + [0.0] * (N - 1), index=index),
                    pd.Series([0.0] * N, index=index),
                    N,
                    soc_init=0.05,
                    soc_final=0.1,
                    def_total_hours=[0],
                    def_total_timestep=[] if is_sequence else [1],
                    def_start_timestep=[0],
                    def_end_timestep=[1],
                )

                self.assertEqual(opt.optim_status, "Optimal")
                self.assertEqual(opt.param_soc_low_required[0].value, 1.0)
                self.assertGreaterEqual(float(res["SOC_opt"].iloc[0]), 0.1 - 1e-4)
                self.assertGreaterEqual(float(res["P_deferrable0"].iloc[0]), 999.0)

    def test_no_grid_recovery_accounts_for_non_electric_group_members(self):
        """A non-electric load can occupy the cap and shift an electric load."""
        opt = build_optimization(
            optim_overrides={
                "set_nocharge_from_grid": True,
                "number_of_deferrable_loads": 2,
                "nominal_power_of_deferrable_loads": [1000, 1000],
                "treat_deferrable_load_as_semi_cont": [False, False],
                "set_deferrable_load_single_constant": [False, False],
                "set_deferrable_startup_penalty": [0.0, 0.0],
                "operating_hours_of_each_deferrable_load": [0, 0],
                "is_electric_load": [True, False],
                "deferrable_load_groups": [
                    {"names": ["deferrable0", "deferrable1"], "max_power": 1000}
                ],
            },
            plant_overrides={
                "battery_nominal_energy_capacity": 2000,
                "battery_charge_power_max": 1000,
                "battery_discharge_power_max": 1000,
                "battery_charge_efficiency": 1.0,
                "battery_discharge_efficiency": 1.0,
                "battery_minimum_state_of_charge": 0.3,
                "battery_maximum_state_of_charge": 0.9,
                "maximum_power_from_grid": 0,
            },
        )
        index = pd.date_range("2026-11-01", periods=N, freq="30min", tz="Europe/Brussels")
        df_input = pd.DataFrame(
            {"unit_load_cost": [0.05] * N, "unit_prod_price": [0.01] * N},
            index=index,
        )
        res = opt.perform_naive_mpc_optim(
            df_input,
            pd.Series([1000.0, 1000.0] + [0.0] * (N - 2), index=index),
            pd.Series([0.0] * N, index=index),
            N,
            soc_init=0.05,
            soc_final=0.05,
            battery_availability=[[0.0, 1.0] + [0.0] * (N - 2)],
            def_total_hours=[0, 0],
            def_total_timestep=[1, 1],
            def_start_timestep=[0, 0],
            def_end_timestep=[2, 1],
        )
        self.assertEqual(opt.optim_status, "Optimal")
        self.assertEqual(opt.param_soc_low_required[0].value, 0.0)
        self.assertGreaterEqual(res["P_deferrable0"].iloc[1], 999.0)
        self.assertGreaterEqual(res["P_deferrable1"].iloc[0], 999.0)

    def test_no_grid_recovery_defers_mutually_exclusive_loads_to_dispatch(self):
        """Mutually exclusive schedules remain subject to dispatch feasibility."""
        opt = build_optimization(
            optim_overrides={
                "set_nocharge_from_grid": True,
                "number_of_deferrable_loads": 2,
                "nominal_power_of_deferrable_loads": [1000, 1000],
                "treat_deferrable_load_as_semi_cont": [False, False],
                "set_deferrable_load_single_constant": [False, False],
                "set_deferrable_startup_penalty": [0.0, 0.0],
                "operating_hours_of_each_deferrable_load": [0, 0],
                "is_electric_load": [True, False],
                "deferrable_load_groups": [
                    {
                        "names": ["deferrable0", "deferrable1"],
                        "mutual_exclusion": True,
                    }
                ],
            },
            plant_overrides={
                "battery_nominal_energy_capacity": 2000,
                "battery_charge_power_max": 1000,
                "battery_discharge_power_max": 1000,
                "battery_charge_efficiency": 1.0,
                "battery_discharge_efficiency": 1.0,
                "battery_minimum_state_of_charge": 0.3,
                "battery_maximum_state_of_charge": 0.9,
                "maximum_power_from_grid": 0,
            },
        )
        index = pd.date_range("2026-11-01", periods=N, freq="30min", tz="Europe/Brussels")
        df_input = pd.DataFrame(
            {"unit_load_cost": [0.05] * N, "unit_prod_price": [0.01] * N},
            index=index,
        )
        res = opt.perform_naive_mpc_optim(
            df_input,
            pd.Series([1000.0, 1000.0] + [0.0] * (N - 2), index=index),
            pd.Series([0.0] * N, index=index),
            N,
            soc_init=0.05,
            soc_final=0.05,
            battery_availability=[[0.0, 1.0] + [0.0] * (N - 2)],
            def_total_hours=[0, 0],
            def_total_timestep=[1, 1],
            def_start_timestep=[0, 0],
            def_end_timestep=[2, 1],
        )
        self.assertEqual(opt.optim_status, "Optimal")
        self.assertEqual(opt.param_soc_low_required[0].value, 0.0)
        self.assertGreaterEqual(res["P_deferrable0"].iloc[1], 999.0)
        self.assertGreaterEqual(res["P_deferrable1"].iloc[0], 999.0)

    def test_no_grid_recovery_defers_pinned_continuous_max_cost_load_to_dispatch(self):
        """A current-power pin does not force a max-cost continuous target."""
        opt = build_optimization(
            optim_overrides={
                "set_nocharge_from_grid": True,
                "number_of_deferrable_loads": 1,
                "nominal_power_of_deferrable_loads": [1000],
                "treat_deferrable_load_as_semi_cont": [False],
                "set_deferrable_load_single_constant": [False],
                "set_deferrable_startup_penalty": [0.0],
                "deferrable_load_max_cost": [0.001],
                "def_current_state": [True],
                "def_current_power": [1000],
                "operating_hours_of_each_deferrable_load": [0],
                "start_timesteps_of_each_deferrable_load": [0],
                "end_timesteps_of_each_deferrable_load": [0],
            },
            plant_overrides={
                "battery_nominal_energy_capacity": 10000,
                "battery_charge_power_max": 1000,
                "battery_discharge_power_max": 1000,
                "battery_charge_efficiency": 1.0,
                "battery_discharge_efficiency": 1.0,
                "battery_minimum_state_of_charge": 0.1,
                "battery_maximum_state_of_charge": 0.9,
                "maximum_power_from_grid": 0,
            },
        )
        index = pd.date_range("2026-11-01", periods=N, freq="30min", tz="Europe/Brussels")
        df_input = pd.DataFrame(
            {"unit_load_cost": [0.05] * N, "unit_prod_price": [0.01] * N},
            index=index,
        )
        res = opt.perform_naive_mpc_optim(
            df_input,
            pd.Series([1000.0, 1000.0] + [0.0] * (N - 2), index=index),
            pd.Series([0.0] * N, index=index),
            N,
            soc_init=0.05,
            soc_final=0.05,
            def_total_hours=[0],
            def_total_timestep=[2],
            def_start_timestep=[0],
            def_end_timestep=[0],
        )
        self.assertEqual(opt.optim_status, "Optimal")
        self.assertEqual(opt.param_soc_low_required[0].value, 1.0)
        self.assertGreaterEqual(res["SOC_opt"].iloc[1], 0.1 - 1e-4)
        self.assertGreaterEqual(res["P_deferrable0"].iloc[0], 999.0)

    def test_no_grid_recovery_respects_soc_max_for_low_battery(self):
        """Recovery cannot count stored energy above the configured SOC maximum."""
        opt = build_optimization(
            optim_overrides={"set_nocharge_from_grid": True},
            plant_overrides={
                "battery_nominal_energy_capacity": 2000,
                "battery_charge_power_max": 2000,
                "battery_discharge_power_max": 2000,
                "battery_charge_efficiency": 1.0,
                "battery_discharge_efficiency": 1.0,
                "battery_minimum_state_of_charge": 0.3,
                "battery_maximum_state_of_charge": 0.4,
                "maximum_power_from_grid": 0,
            },
        )
        res = run_pv_scenario(
            opt,
            [2000.0, 0.0] + [0.0] * (N - 2),
            [0.0, 1000.0] + [0.0] * (N - 2),
            soc_init=0.05,
            soc_final=0.05,
        )
        self.assertEqual(opt.optim_status, "Optimal")
        self.assertEqual(opt.param_soc_low_required[0].value, 0.0)
        self.assertLessEqual(res["SOC_opt"].max(), 0.4 + 1e-4)

    def test_no_grid_recovery_counts_pinned_scalar_deferrable_load(self):
        for semi_cont in (False, True):
            with self.subTest(semi_cont=semi_cont):
                self._assert_pinned_scalar_deferrable_load_recovery(semi_cont)

    def _assert_pinned_scalar_deferrable_load_recovery(self, semi_cont):
        """A mandatory scalar load also consumes PV in the pinned first slot."""
        optim = {
            "set_nocharge_from_grid": True,
            "number_of_deferrable_loads": 1,
            "nominal_power_of_deferrable_loads": [1000],
            "treat_deferrable_load_as_semi_cont": [semi_cont],
            "set_deferrable_load_single_constant": [False],
            "set_deferrable_startup_penalty": [False],
            "operating_hours_of_each_deferrable_load": [0],
            "start_timesteps_of_each_deferrable_load": [0],
            "end_timesteps_of_each_deferrable_load": [1],
        }
        plant = {
            "battery_nominal_energy_capacity": 10000,
            "battery_charge_power_max": 2000,
            "battery_discharge_power_max": 2000,
            "battery_charge_efficiency": 1.0,
            "battery_discharge_efficiency": 1.0,
            "battery_minimum_state_of_charge": 0.1,
            "battery_maximum_state_of_charge": 0.9,
            "battery_target_state_of_charge": 0.5,
            "maximum_power_from_grid": 0,
        }
        opt = build_optimization(optim_overrides=optim, plant_overrides=plant)
        index = pd.date_range("2026-11-01", periods=N, freq="30min", tz="Europe/Brussels")
        p_pv = pd.Series([1000.0] + [0.0] * (N - 1), index=index)
        p_load = pd.Series([0.0] * N, index=index)
        df_input = pd.DataFrame(index=index)
        df_input["unit_load_cost"] = [0.05] * N
        df_input["unit_prod_price"] = [0.01] * N

        res = opt.perform_naive_mpc_optim(
            df_input,
            p_pv,
            p_load,
            N,
            soc_init=0.05,
            soc_final=0.1,
            def_total_hours=[0],
            def_total_timestep=[1],
            def_start_timestep=[0],
            def_end_timestep=[1],
        )

        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertEqual(opt.param_soc_low_required[0].value, 0.0)
        self.assertGreaterEqual(res["P_deferrable0"].iloc[0], 999.0)

    def test_no_grid_recovery_accounts_for_current_power_pin(self):
        optim = {
            "set_nocharge_from_grid": True,
            "number_of_deferrable_loads": 1,
            "nominal_power_of_deferrable_loads": [1000],
            "treat_deferrable_load_as_semi_cont": [False],
            "set_deferrable_load_single_constant": [False],
            "set_deferrable_startup_penalty": [False],
            "def_current_power": [1000],
            "operating_hours_of_each_deferrable_load": [0],
            "start_timesteps_of_each_deferrable_load": [0],
            "end_timesteps_of_each_deferrable_load": [0],
            "delta_forecast_daily": pd.Timedelta(hours=6),
        }
        plant = {
            "battery_nominal_energy_capacity": 10000,
            "battery_charge_power_max": 2000,
            "battery_discharge_power_max": 2000,
            "battery_charge_efficiency": 1.0,
            "battery_discharge_efficiency": 1.0,
            "battery_minimum_state_of_charge": 0.1,
            "battery_maximum_state_of_charge": 0.9,
            "battery_target_state_of_charge": 0.5,
            "maximum_power_from_grid": [0.0, 1000.0] + [0.0] * (N - 2),
        }
        opt = build_optimization(optim_overrides=optim, plant_overrides=plant)
        index = pd.date_range("2026-11-01", periods=N, freq="30min", tz="Europe/Brussels")
        p_pv = pd.Series([1000.0, 0.0] + [0.0] * (N - 2), index=index)
        p_load = pd.Series([0.0] * N, index=index)
        df_input = pd.DataFrame(index=index)
        df_input["unit_load_cost"] = [0.05] * N
        df_input["unit_prod_price"] = [0.01] * N

        res = opt.perform_naive_mpc_optim(
            df_input,
            p_pv,
            p_load,
            N,
            soc_init=0.05,
            soc_final=0.1,
            def_total_hours=[0],
            def_total_timestep=[1],
            def_start_timestep=[1],
            def_end_timestep=[2],
        )

        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertEqual(opt.param_soc_low_required[0].value, 0.0)
        self.assertGreaterEqual(res["P_deferrable0"].iloc[0], 999.0)

    def test_no_grid_recovery_counts_current_power_pin_without_energy_target(self):
        optim = {
            "set_nocharge_from_grid": True,
            "number_of_deferrable_loads": 1,
            "nominal_power_of_deferrable_loads": [1000],
            "treat_deferrable_load_as_semi_cont": [False],
            "set_deferrable_load_single_constant": [False],
            "set_deferrable_startup_penalty": [False],
            "def_current_power": [1000],
            "operating_hours_of_each_deferrable_load": [0],
            "start_timesteps_of_each_deferrable_load": [1],
            "end_timesteps_of_each_deferrable_load": [2],
            "delta_forecast_daily": pd.Timedelta(hours=6),
        }
        plant = {
            "battery_nominal_energy_capacity": 10000,
            "battery_charge_power_max": 2000,
            "battery_discharge_power_max": 2000,
            "battery_charge_efficiency": 1.0,
            "battery_discharge_efficiency": 1.0,
            "battery_minimum_state_of_charge": 0.1,
            "battery_maximum_state_of_charge": 0.9,
            "battery_target_state_of_charge": 0.5,
            "maximum_power_from_grid": [0.0, 1000.0] + [0.0] * (N - 2),
        }
        opt = build_optimization(optim_overrides=optim, plant_overrides=plant)
        index = pd.date_range("2026-11-01", periods=N, freq="30min", tz="Europe/Brussels")
        p_pv = pd.Series([1000.0, 0.0] + [0.0] * (N - 2), index=index)
        p_load = pd.Series([0.0] * N, index=index)
        df_input = pd.DataFrame(index=index)
        df_input["unit_load_cost"] = [0.05, -0.05] + [0.05] * (N - 2)
        df_input["unit_prod_price"] = [0.01] * N

        res = opt.perform_naive_mpc_optim(
            df_input,
            p_pv,
            p_load,
            N,
            soc_init=0.05,
            soc_final=0.05,
        )

        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertTrue(np.allclose(res["P_deferrable0"].iloc[1:].to_numpy(), 0.0, atol=1e-4))
        self.assertEqual(opt.param_soc_low_required[0].value, 0.0)
        self.assertGreaterEqual(res["P_deferrable0"].iloc[0], 999.0)

    def test_no_grid_recovery_keeps_ordinary_scalar_load_continuous(self):
        """A 500 Wh target may be split across two 750 W availability caps."""
        optim = {
            "set_nocharge_from_grid": True,
            "number_of_deferrable_loads": 1,
            "nominal_power_of_deferrable_loads": [1000],
            "treat_deferrable_load_as_semi_cont": [False],
            "set_deferrable_load_single_constant": [False],
            "set_deferrable_startup_penalty": [False],
            "operating_hours_of_each_deferrable_load": [0],
            "start_timesteps_of_each_deferrable_load": [0],
            "end_timesteps_of_each_deferrable_load": [2],
        }
        plant = {
            "battery_nominal_energy_capacity": 10000,
            "battery_charge_power_max": 2000,
            "battery_discharge_power_max": 2000,
            "battery_charge_efficiency": 1.0,
            "battery_discharge_efficiency": 1.0,
            "battery_minimum_state_of_charge": 0.1,
            "battery_maximum_state_of_charge": 0.9,
            "battery_target_state_of_charge": 0.5,
            "maximum_power_from_grid": 0,
        }
        opt = build_optimization(optim_overrides=optim, plant_overrides=plant)
        index = pd.date_range("2026-11-01", periods=N, freq="30min", tz="Europe/Brussels")
        p_pv = pd.Series([1500.0, 1500.0] + [0.0] * (N - 2), index=index)
        p_load = pd.Series([0.0] * N, index=index)
        df_input = pd.DataFrame(index=index)
        df_input["unit_load_cost"] = [0.05] * N
        df_input["unit_prod_price"] = [0.01] * N

        res = opt.perform_naive_mpc_optim(
            df_input,
            p_pv,
            p_load,
            N,
            soc_init=0.05,
            soc_final=0.1,
            def_total_hours=[0],
            def_total_timestep=[1],
            def_start_timestep=[0],
            def_end_timestep=[2],
            def_availability=[[0.75, 0.75] + [1.0] * (N - 2)],
        )

        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertEqual(opt.param_soc_low_required[0].value, 1.0)
        self.assertGreaterEqual(res["SOC_opt"].iloc[-1], 0.1 - 1e-4)
        self.assertAlmostEqual(float(res["P_deferrable0"].iloc[:2].sum()) * 0.5, 500.0, delta=1.0)

    def test_no_grid_recovery_relaxes_for_fractional_semicont_load(self):
        optim = {
            "set_nocharge_from_grid": True,
            "number_of_deferrable_loads": 1,
            "nominal_power_of_deferrable_loads": [1000],
            "treat_deferrable_load_as_semi_cont": [True],
            "set_deferrable_load_single_constant": [False],
            "set_deferrable_startup_penalty": [False],
            "operating_hours_of_each_deferrable_load": [0],
            "start_timesteps_of_each_deferrable_load": [0],
            "end_timesteps_of_each_deferrable_load": [2],
        }
        plant = {
            "battery_nominal_energy_capacity": 5000,
            "battery_charge_power_max": 250,
            "battery_discharge_power_max": 250,
            "battery_charge_efficiency": 1.0,
            "battery_discharge_efficiency": 1.0,
            "battery_minimum_state_of_charge": 0.1,
            "battery_maximum_state_of_charge": 0.9,
            "battery_target_state_of_charge": 0.5,
            "maximum_power_from_grid": 0,
        }
        opt = build_optimization(optim_overrides=optim, plant_overrides=plant)
        index = pd.date_range("2026-11-01", periods=N, freq="30min", tz="Europe/Brussels")
        p_pv = pd.Series([1000.0, 1000.0] + [0.0] * (N - 2), index=index)
        p_load = pd.Series([0.0] * N, index=index)
        df_input = pd.DataFrame(index=index)
        df_input["unit_load_cost"] = [0.05] * N
        df_input["unit_prod_price"] = [0.01] * N

        res = opt.perform_naive_mpc_optim(
            df_input,
            p_pv,
            p_load,
            N,
            soc_init=0.05,
            soc_final=0.1,
            def_total_hours=[0.75],
            def_start_timestep=[0],
            def_end_timestep=[2],
        )

        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertEqual(opt.param_soc_low_required[0].value, 0.0)
        self.assertLess(res["SOC_opt"].iloc[-1], 0.1 - 1e-4)
        first_steps = res["P_deferrable0"].iloc[:2].to_numpy()
        self.assertAlmostEqual(float(np.sum(first_steps)) * 0.5, 750.0, delta=1.0)
        self.assertEqual(sorted(np.round(first_steps).astype(int).tolist()), [500, 1000])

    def test_no_grid_recovery_preserves_feasible_scalar_binary_loads(self):
        unsupported = [
            ("single-constant", {"set_deferrable_load_single_constant": [True]}),
            ("minimum-power", {"minimum_power_of_deferrable_loads": [100]}),
            ("startup-penalty", {"set_deferrable_startup_penalty": [1.0]}),
            ("startup-limit", {"set_deferrable_max_startups": [1]}),
            ("minimum-on-time", {"def_minimum_on_time": [2]}),
            ("minimum-off-time", {"def_minimum_off_time": [1]}),
        ]
        for name, extra_optim in unsupported:
            with self.subTest(constraint=name):
                optim = {
                    "set_nocharge_from_grid": True,
                    "number_of_deferrable_loads": 1,
                    "nominal_power_of_deferrable_loads": [1000],
                    "treat_deferrable_load_as_semi_cont": [False],
                    "set_deferrable_load_single_constant": [False],
                    "set_deferrable_startup_penalty": [False],
                    "operating_hours_of_each_deferrable_load": [0],
                    "start_timesteps_of_each_deferrable_load": [0],
                    "end_timesteps_of_each_deferrable_load": [N],
                    **extra_optim,
                }
                plant = {
                    "battery_nominal_energy_capacity": 10000,
                    "battery_charge_power_max": 2000,
                    "battery_discharge_power_max": 2000,
                    "battery_charge_efficiency": 1.0,
                    "battery_discharge_efficiency": 1.0,
                    "battery_minimum_state_of_charge": 0.1,
                    "battery_maximum_state_of_charge": 0.9,
                    "battery_target_state_of_charge": 0.5,
                    "maximum_power_from_grid": 0,
                }
                opt = build_optimization(optim_overrides=optim, plant_overrides=plant)
                index = pd.date_range("2026-11-01", periods=N, freq="30min", tz="Europe/Brussels")
                p_pv = pd.Series([2000.0] * N, index=index)
                p_load = pd.Series([0.0] * N, index=index)
                df_input = pd.DataFrame(index=index)
                df_input["unit_load_cost"] = [0.05] * N
                df_input["unit_prod_price"] = [0.01] * N

                res = opt.perform_naive_mpc_optim(
                    df_input,
                    p_pv,
                    p_load,
                    N,
                    soc_init=0.05,
                    soc_final=0.1,
                    def_total_hours=[0],
                    def_total_timestep=[1],
                    def_start_timestep=[0],
                    def_end_timestep=[N],
                )

                self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
                self.assertEqual(opt.param_soc_low_required[0].value, 1.0)
                self.assertGreaterEqual(res["SOC_opt"].iloc[-1], 0.1 - 1e-4)

    def test_unverified_retry_preserves_recoverable_battery_floors(self):
        """Relax only the battery whose PV window is consumed by the required load."""
        optim = {
            "set_nocharge_from_grid": True,
            "number_of_deferrable_loads": 1,
            "nominal_power_of_deferrable_loads": [1000],
            "treat_deferrable_load_as_semi_cont": [False],
            "set_deferrable_load_single_constant": [False],
            "set_deferrable_startup_penalty": [1.0],
            "operating_hours_of_each_deferrable_load": [0],
            "start_timesteps_of_each_deferrable_load": [0],
            "end_timesteps_of_each_deferrable_load": [1],
        }
        plant = {
            "number_of_batteries": 2,
            "battery_nominal_energy_capacity": [2000, 2000],
            "battery_charge_power_max": [1000, 1000],
            "battery_discharge_power_max": [1000, 1000],
            "battery_charge_efficiency": [1.0, 1.0],
            "battery_discharge_efficiency": [1.0, 1.0],
            "battery_minimum_state_of_charge": [0.3, 0.3],
            "battery_maximum_state_of_charge": [0.9, 0.9],
            "battery_target_state_of_charge": [0.5, 0.5],
            "maximum_power_from_grid": 0,
        }
        opt = build_optimization(optim_overrides=optim, plant_overrides=plant)
        index = pd.date_range("2026-11-01", periods=N, freq="30min", tz="Europe/Brussels")
        p_pv = pd.Series([1000.0, 1000.0] + [0.0] * (N - 2), index=index)
        p_load = pd.Series([0.0] * N, index=index)
        df_input = pd.DataFrame(index=index)
        df_input["unit_load_cost"] = [0.05] * N
        df_input["unit_prod_price"] = [0.01] * N

        res = opt.perform_naive_mpc_optim(
            df_input,
            p_pv,
            p_load,
            N,
            soc_init=[0.05, 0.05],
            soc_final=[0.05, 0.05],
            def_total_hours=[0],
            def_total_timestep=[1],
            def_start_timestep=[0],
            def_end_timestep=[1],
            battery_availability=[
                [1.0] + [0.0] * (N - 1),
                [0.0, 1.0] + [0.0] * (N - 2),
            ],
            def_availability=[[1.0] + [0.0] * (N - 1)],
        )

        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertEqual([p.value for p in opt.param_soc_low_required], [0.0, 1.0])
        self.assertAlmostEqual(float(res["P_deferrable0"].iloc[0]), 1000.0, delta=1.0)
        self.assertAlmostEqual(float(res["SOC_opt_0"].iloc[-1]), 0.05, delta=1e-4)
        self.assertGreaterEqual(float(res["SOC_opt_1"].iloc[-1]), 0.3 - 1e-4)

    def test_cumulative_unverified_retry_restores_every_feasible_floor(self):
        """Cumulative fallback is shrunk to preserve all independently recoverable floors."""
        optim = {
            "set_nocharge_from_grid": True,
            "number_of_deferrable_loads": 1,
            "nominal_power_of_deferrable_loads": [1000],
            "treat_deferrable_load_as_semi_cont": [False],
            "set_deferrable_load_single_constant": [False],
            "set_deferrable_startup_penalty": [1.0],
            "operating_hours_of_each_deferrable_load": [0],
            "start_timesteps_of_each_deferrable_load": [0],
            "end_timesteps_of_each_deferrable_load": [3],
        }
        plant = {
            "number_of_batteries": 3,
            "battery_nominal_energy_capacity": [2000, 2000, 2000],
            "battery_charge_power_max": [1000, 1000, 1000],
            "battery_discharge_power_max": [1000, 1000, 1000],
            "battery_charge_efficiency": [1.0, 1.0, 1.0],
            "battery_discharge_efficiency": [1.0, 1.0, 1.0],
            "battery_minimum_state_of_charge": [0.3, 0.3, 0.3],
            "battery_maximum_state_of_charge": [0.9, 0.9, 0.9],
            "battery_target_state_of_charge": [0.5, 0.5, 0.5],
            "maximum_power_from_grid": 0,
        }
        opt = build_optimization(optim_overrides=optim, plant_overrides=plant)
        index = pd.date_range("2026-11-01", periods=N, freq="30min", tz="Europe/Brussels")
        p_pv = pd.Series([1000.0, 1000.0, 1000.0] + [0.0] * (N - 3), index=index)
        p_load = pd.Series([0.0] * N, index=index)
        df_input = pd.DataFrame(index=index)
        df_input["unit_load_cost"] = [0.05] * N
        df_input["unit_prod_price"] = [0.01] * N

        res = opt.perform_naive_mpc_optim(
            df_input,
            p_pv,
            p_load,
            N,
            soc_init=[0.05, 0.05, 0.05],
            soc_final=[0.05, 0.05, 0.05],
            def_total_hours=[0],
            def_total_timestep=[2],
            def_start_timestep=[1],
            def_end_timestep=[3],
            battery_availability=[
                [1.0, 0.0, 0.0] + [0.0] * (N - 3),
                [0.0, 1.0, 0.0] + [0.0] * (N - 3),
                [0.0, 0.0, 1.0] + [0.0] * (N - 3),
            ],
            def_availability=[[0.0, 1.0, 1.0] + [0.0] * (N - 3)],
        )

        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertEqual([p.value for p in opt.param_soc_low_required], [1.0, 0.0, 0.0])
        self.assertAlmostEqual(float(res["SOC_opt_0"].iloc[-1]), 0.3, delta=1e-4)
        self.assertAlmostEqual(float(res["SOC_opt_1"].iloc[-1]), 0.05, delta=1e-4)
        self.assertAlmostEqual(float(res["SOC_opt_2"].iloc[-1]), 0.05, delta=1e-4)
        np.testing.assert_allclose(res["P_deferrable0"].iloc[1:3], 1000.0, atol=1.0)

    def test_unverified_retry_finds_minimum_relaxation_subset(self):
        """Search by subset size so battery ordering cannot reduce retained floors."""
        optim = {
            "set_nocharge_from_grid": True,
            "number_of_deferrable_loads": 1,
            "nominal_power_of_deferrable_loads": [1000],
            "treat_deferrable_load_as_semi_cont": [False],
            "set_deferrable_load_single_constant": [False],
            "set_deferrable_startup_penalty": [1.0],
            "operating_hours_of_each_deferrable_load": [0],
            "start_timesteps_of_each_deferrable_load": [0],
            "end_timesteps_of_each_deferrable_load": [1],
        }
        plant = {
            "number_of_batteries": 4,
            "battery_nominal_energy_capacity": [2000, 2000, 2000, 2000],
            "battery_charge_power_max": [1000, 1000, 1000, 1000],
            "battery_discharge_power_max": [1000, 1000, 1000, 1000],
            "battery_charge_efficiency": [1.0, 1.0, 1.0, 1.0],
            "battery_discharge_efficiency": [1.0, 1.0, 1.0, 1.0],
            "battery_minimum_state_of_charge": [0.3, 0.3, 0.3, 0.3],
            "battery_maximum_state_of_charge": [0.9, 0.9, 0.9, 0.9],
            "battery_target_state_of_charge": [0.5, 0.5, 0.5, 0.5],
            "maximum_power_from_grid": 0,
        }
        opt = build_optimization(optim_overrides=optim, plant_overrides=plant)
        index = pd.date_range("2026-11-01", periods=N, freq="30min", tz="Europe/Brussels")
        p_pv = pd.Series([2000.0] + [0.0] * (N - 1), index=index)
        p_load = pd.Series([0.0] * N, index=index)
        df_input = pd.DataFrame(index=index)
        df_input["unit_load_cost"] = [0.05] * N
        df_input["unit_prod_price"] = [0.01] * N

        res = opt.perform_naive_mpc_optim(
            df_input,
            p_pv,
            p_load,
            N,
            soc_init=[0.175, 0.175, 0.175, 0.05],
            soc_final=[0.175, 0.175, 0.175, 0.05],
            def_total_hours=[0],
            def_total_timestep=[1],
            def_start_timestep=[0],
            def_end_timestep=[1],
            battery_availability=[[1.0] + [0.0] * (N - 1) for _ in range(4)],
            def_availability=[[1.0] + [0.0] * (N - 1)],
        )

        recovery_flags = [int(p.value) for p in opt.param_soc_low_required]
        final_soc = [float(res[f"SOC_opt_{k}"].iloc[-1]) for k in range(4)]
        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertEqual(sum(recovery_flags), 2)
        self.assertEqual(recovery_flags[3], 0)
        self.assertEqual(sum(recovery_flags[:3]), 2)
        for k in range(3):
            if recovery_flags[k]:
                self.assertAlmostEqual(final_soc[k], 0.3, delta=1e-4)
            else:
                self.assertAlmostEqual(final_soc[k], 0.175, delta=1e-4)
        self.assertAlmostEqual(final_soc[3], 0.05, delta=1e-4)
        self.assertAlmostEqual(float(res["P_deferrable0"].iloc[0]), 1000.0, delta=1.0)

    def test_unverified_retry_complete_search_retains_reachable_floor(self):
        """Complete seven-battery search retains the individually reachable floor."""
        opt, df_input, p_pv, p_load = capped_recovery_case()

        original_solve = cp.Problem.solve
        solve_calls = []

        def capture_solve(problem, *args, **kwargs):
            solve_calls.append(kwargs.copy())
            return original_solve(problem, *args, **kwargs)

        with mock.patch.object(cp.Problem, "solve", new=capture_solve):
            res = opt.perform_naive_mpc_optim(
                df_input,
                p_pv,
                p_load,
                N,
                soc_init=[0.05] * 7,
                soc_final=[0.05] * 7,
                def_total_hours=[0],
                def_total_timestep=[6],
                def_start_timestep=[1],
                def_end_timestep=[7],
                battery_availability=np.eye(7, N).tolist(),
                def_availability=[[0.0] + [1.0] * 6 + [0.0] * (N - 7)],
            )

        recovery_flags = [int(p.value) for p in opt.param_soc_low_required]
        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertEqual(recovery_flags, [1, 0, 0, 0, 0, 0, 0])
        self.assertAlmostEqual(float(res["SOC_opt_0"].iloc[-1]), 0.3, delta=1e-4)
        self.assertTrue(
            all(abs(float(res[f"SOC_opt_{k}"].iloc[-1]) - 0.05) <= 1e-4 for k in range(1, 7))
        )

        time_limits = [solver_time_limit(call) for call in solve_calls]
        # Initial solve, seven singleton trials, and 119 multi-floor subsets.
        self.assertEqual(len(time_limits), 127)
        self.assertEqual(time_limits[0], 45)
        self.assertTrue(all(0 < limit <= 45 for limit in time_limits[1:]))
        self.assertTrue(
            all(a >= b for a, b in zip(time_limits[1:-1], time_limits[2:], strict=True))
        )
        self.assertLess(time_limits[-1], time_limits[1])

    def test_unverified_retry_covers_all_seven_battery_subsets(self):
        """The exact search retains both reachable floors when load frees two PV steps."""
        opt, df_input, p_pv, p_load = capped_recovery_case(load_start=2, load_steps=5)
        solve_calls = []
        original_solve = cp.Problem.solve

        def capture_solve(problem, *args, **kwargs):
            solve_calls.append(kwargs.copy())
            return original_solve(problem, *args, **kwargs)

        with mock.patch.object(cp.Problem, "solve", new=capture_solve):
            res = opt.perform_naive_mpc_optim(
                df_input,
                p_pv,
                p_load,
                N,
                soc_init=[0.05] * 7,
                soc_final=[0.05] * 7,
                def_total_hours=[0],
                def_total_timestep=[5],
                def_start_timestep=[2],
                def_end_timestep=[7],
                battery_availability=np.eye(7, N).tolist(),
                def_availability=[[0.0, 0.0] + [1.0] * 5 + [0.0] * (N - 7)],
            )

        recovery_flags = [int(p.value) for p in opt.param_soc_low_required]
        final_soc = [float(res[f"SOC_opt_{k}"].iloc[-1]) for k in range(7)]
        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertEqual(recovery_flags, [1, 1, 0, 0, 0, 0, 0])
        self.assertAlmostEqual(final_soc[0], 0.3, delta=1e-4)
        self.assertAlmostEqual(final_soc[1], 0.3, delta=1e-4)
        for soc in final_soc[2:]:
            self.assertAlmostEqual(soc, 0.05, delta=1e-4)
        # Initial solve, seven single-floor trials, then 112 subsets through the
        # first feasible five-floor relaxation.
        self.assertEqual(len(solve_calls), 120)

    def test_unverified_retry_deadline_allows_one_bounded_relaxed_fallback(self):
        """Expiry stops subset retries, then one all-floor solve can preserve a feasible plan."""
        opt, df_input, p_pv, p_load = capped_recovery_case()
        original_solve = cp.Problem.solve
        solve_calls = []
        fake_clock = [0.0]

        def capture_solve(problem, *args, **kwargs):
            solve_calls.append((problem, kwargs.copy()))
            result = original_solve(problem, *args, **kwargs)
            # Let the initial solve finish normally, then make each retry consume
            # 30 seconds of the simulated 45-second shared retry budget.
            if len(solve_calls) > 1 and problem is solve_calls[0][0]:
                fake_clock[0] += 30.0
            return result

        with (
            mock.patch.object(
                optimization_module.time, "perf_counter", side_effect=lambda: fake_clock[0]
            ),
            mock.patch.object(cp.Problem, "solve", new=capture_solve),
        ):
            res = opt.perform_naive_mpc_optim(
                df_input,
                p_pv,
                p_load,
                N,
                soc_init=[0.05] * 7,
                soc_final=[0.05] * 7,
                def_total_hours=[0],
                def_total_timestep=[6],
                def_start_timestep=[1],
                def_end_timestep=[7],
                battery_availability=np.eye(7, N).tolist(),
                def_availability=[[0.0] + [1.0] * 6 + [0.0] * (N - 7)],
            )

        main_problem = solve_calls[0][0]
        retry_time_limits = [
            solver_time_limit(options)
            for problem, options in solve_calls
            if problem is main_problem
        ]
        recovery_flags = [int(p.value) for p in opt.param_soc_low_required]
        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertEqual(recovery_flags, [0] * 7)
        self.assertAlmostEqual(float(res["SOC_opt_0"].iloc[-1]), 0.05, delta=1e-4)
        # Initial solve, two deadline-bound subset trials, and one all-floor
        # fallback using the ordinary per-solve timeout.
        self.assertEqual(retry_time_limits, [45, 45.0, 15.0, 45])

    def test_joint_pv_recovery_respects_battery_availability_windows(self):
        """Recovery flags are relaxed only when their shared PV window is short."""
        plant = {
            "number_of_batteries": 3,
            "battery_nominal_energy_capacity": [1000, 1000, 1000],
            "battery_charge_power_max": [200, 200, 200],
            "battery_discharge_power_max": [200, 200, 200],
            "battery_charge_efficiency": [1.0, 1.0, 1.0],
            "battery_discharge_efficiency": [1.0, 1.0, 1.0],
            "battery_minimum_state_of_charge": [0.1, 0.1, 0.1],
            "battery_maximum_state_of_charge": [0.9, 0.9, 0.9],
            "battery_target_state_of_charge": [0.5, 0.5, 0.5],
        }
        availability = [
            [1.0] + [0.0] * (N - 1),
            [1.0] + [0.0] * (N - 1),
            [0.0, 1.0] + [0.0] * (N - 2),
        ]

        for first_slot_pv, expected_joint_recovery in ((100.0, False), (160.0, True)):
            with self.subTest(first_slot_pv=first_slot_pv):
                opt = build_optimization(
                    optim_overrides={"set_nocharge_from_grid": True}, plant_overrides=plant
                )
                with mock.patch.object(opt.logger, "warning", wraps=opt.logger.warning) as warning:
                    run_pv_scenario(
                        opt,
                        [first_slot_pv, 200.0] + [0.0] * (N - 2),
                        [0.0] * N,
                        soc_init=[0.06, 0.06, 0.09],
                        soc_final=[0.1, 0.1, 0.1],
                        battery_availability=availability,
                    )

                self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
                requirements = [p.value for p in opt.param_soc_low_required]
                if expected_joint_recovery:
                    self.assertEqual(requirements, [1.0, 1.0, 1.0])
                    self.assertFalse(_warned(warning, "recover jointly"))
                else:
                    self.assertEqual(requirements[2], 1.0)
                    self.assertLess(sum(requirements[:2]), 2.0)
                    self.assertTrue(_warned(warning, "recover jointly"))

    def test_no_grid_recovery_uses_grid_import_limit_when_accounting_for_load(self):
        """PV used by load is chargeable only when the grid can serve that load."""
        plant = {
            "battery_nominal_energy_capacity": 10000,
            "battery_charge_power_max": 5000,
            "battery_discharge_power_max": 5000,
            "battery_charge_efficiency": 1.0,
            "battery_discharge_efficiency": 1.0,
            "battery_minimum_state_of_charge": 0.1,
            "battery_maximum_state_of_charge": 0.9,
            "battery_target_state_of_charge": 0.5,
        }
        for max_grid_import, expected_recovery in ((0, False), (50000, True)):
            with self.subTest(max_grid_import=max_grid_import):
                opt = build_optimization(
                    optim_overrides={"set_nocharge_from_grid": True},
                    plant_overrides={**plant, "maximum_power_from_grid": max_grid_import},
                )
                res = run_pv_scenario(
                    opt,
                    [1000.0] + [0.0] * (N - 1),
                    [1000.0] + [0.0] * (N - 1),
                    soc_init=0.05,
                    soc_final=0.1,
                )

                self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
                self.assertEqual(opt.param_soc_low_required[0].value, float(expected_recovery))
                if expected_recovery:
                    self.assertGreaterEqual(res["SOC_opt"].iloc[0], 0.1 - 1e-4)
                else:
                    self.assertAlmostEqual(res["SOC_opt"].iloc[0], 0.05, places=4)

    def test_hybrid_recovery_accounts_for_inverter_efficiency(self):
        """Hybrid PV must cover AC load after DC-to-AC conversion before charging."""
        plant = {
            "battery_nominal_energy_capacity": 1000,
            "battery_charge_power_max": 1000,
            "battery_discharge_power_max": 1000,
            "battery_charge_efficiency": 1.0,
            "battery_discharge_efficiency": 1.0,
            "battery_minimum_state_of_charge": 0.1,
            "battery_maximum_state_of_charge": 0.9,
            "battery_target_state_of_charge": 0.5,
            "inverter_is_hybrid": True,
            "inverter_ac_output_max": 5000,
            "inverter_ac_input_max": 5000,
            "maximum_power_from_grid": 0,
        }

        for inverter_efficiency, expected_recovery in ((0.9, False), (1.0, True)):
            with self.subTest(inverter_efficiency=inverter_efficiency):
                opt = build_optimization(
                    optim_overrides={"set_nocharge_from_grid": True},
                    plant_overrides={
                        **plant,
                        "inverter_efficiency_dc_ac": inverter_efficiency,
                    },
                )
                res = run_pv_scenario(
                    opt,
                    [1000.0] + [0.0] * (N - 1),
                    [900.0] + [0.0] * (N - 1),
                    soc_init=0.05,
                    soc_final=0.1,
                )

                self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
                self.assertEqual(opt.param_soc_low_required[0].value, float(expected_recovery))
                if expected_recovery:
                    self.assertGreaterEqual(res["SOC_opt"].iloc[0], 0.1 - 1e-4)
                else:
                    self.assertAlmostEqual(res["SOC_opt"].iloc[0], 0.05, places=4)

    def test_no_grid_recovery_can_use_another_battery_to_supply_load(self):
        """A healthy battery can serve load while PV recovers the low battery."""
        plant = {
            "number_of_batteries": 2,
            "battery_nominal_energy_capacity": [10000, 10000],
            "battery_charge_power_max": [1000, 1000],
            "battery_discharge_power_max": [1000, 1000],
            "battery_charge_efficiency": [1.0, 1.0],
            "battery_discharge_efficiency": [1.0, 1.0],
            "battery_minimum_state_of_charge": [0.1, 0.1],
            "battery_maximum_state_of_charge": [0.9, 0.9],
            "battery_target_state_of_charge": [0.5, 0.5],
            "maximum_power_from_grid": 0,
        }
        opt = build_optimization(
            optim_overrides={"set_nocharge_from_grid": True}, plant_overrides=plant
        )

        res = run_pv_scenario(
            opt,
            [1000.0] + [0.0] * (N - 1),
            [1000.0] + [0.0] * (N - 1),
            soc_init=[0.05, 0.5],
            soc_final=[0.1, 0.5],
        )

        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertEqual(opt.param_soc_low_required[0].value, 1.0)
        self.assertGreaterEqual(res["SOC_opt_0"].iloc[0], 0.1 - 1e-4)
        self.assertGreater(res["P_batt_1"].iloc[0], 0.0)

    def test_support_battery_can_charge_before_serving_later_load(self):
        """PV stored by a battery at its minimum can serve a later household load."""
        plant = {
            "number_of_batteries": 2,
            "battery_nominal_energy_capacity": [1000, 1000],
            "battery_charge_power_max": [1000, 1000],
            "battery_discharge_power_max": [1000, 1000],
            "battery_charge_efficiency": [1.0, 1.0],
            "battery_discharge_efficiency": [1.0, 1.0],
            "battery_minimum_state_of_charge": [0.3, 0.1],
            "battery_maximum_state_of_charge": [0.9, 0.9],
            "battery_target_state_of_charge": [0.5, 0.5],
            "maximum_power_from_grid": 0,
        }
        opt = build_optimization(
            optim_overrides={"set_nocharge_from_grid": True}, plant_overrides=plant
        )

        res = run_pv_scenario(
            opt,
            [1500.0, 0.0] + [0.0] * (N - 2),
            [0.0, 1000.0] + [0.0] * (N - 2),
            soc_init=[0.05, 0.1],
            soc_final=[0.3, 0.1],
        )

        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertEqual(opt.param_soc_low_required[0].value, 1.0)
        self.assertGreaterEqual(res["SOC_opt_0"].iloc[0], 0.3 - 1e-4)
        self.assertGreaterEqual(res["SOC_opt_1"].iloc[0], 0.1 - 1e-4)
        self.assertGreater(res["P_batt_1"].iloc[1], 0.0)

    def test_recovering_battery_can_charge_then_serve_a_later_load(self):
        """A low battery may discharge after charging above its minimum."""
        plant = {
            "battery_nominal_energy_capacity": 2000,
            "battery_charge_power_max": 2000,
            "battery_discharge_power_max": 2000,
            "battery_charge_efficiency": 1.0,
            "battery_discharge_efficiency": 1.0,
            "battery_minimum_state_of_charge": 0.3,
            "battery_maximum_state_of_charge": 0.9,
            "battery_target_state_of_charge": 0.5,
            "maximum_power_from_grid": 0,
        }
        opt = build_optimization(
            optim_overrides={"set_nocharge_from_grid": True}, plant_overrides=plant
        )

        res = run_pv_scenario(
            opt,
            [2000.0, 0.0] + [0.0] * (N - 2),
            [0.0, 1000.0] + [0.0] * (N - 2),
            soc_init=0.05,
            soc_final=0.05,
        )

        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertEqual(opt.param_soc_low_required[0].value, 1.0)
        self.assertGreaterEqual(res["SOC_opt"].iloc[1], 0.3 - 1e-4)

    def test_low_battery_recovery_can_begin_after_the_first_timestep(self):
        """Recovery may transition from false to true after later PV arrives."""
        plant = {
            "battery_nominal_energy_capacity": 2000,
            "battery_charge_power_max": 2000,
            "battery_discharge_power_max": 2000,
            "battery_charge_efficiency": 1.0,
            "battery_discharge_efficiency": 1.0,
            "battery_minimum_state_of_charge": 0.3,
            "battery_maximum_state_of_charge": 0.9,
            "battery_target_state_of_charge": 0.5,
            "maximum_power_from_grid": 0,
        }
        opt = build_optimization(
            optim_overrides={"set_nocharge_from_grid": True}, plant_overrides=plant
        )

        res = run_pv_scenario(
            opt,
            [0.0, 2000.0, 0.0] + [0.0] * (N - 3),
            [0.0, 0.0, 1000.0] + [0.0] * (N - 3),
            soc_init=0.05,
            soc_final=0.05,
        )

        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertEqual(opt.param_soc_low_required[0].value, 1.0)
        self.assertGreaterEqual(res["SOC_opt"].iloc[2], 0.3 - 1e-4)

    def test_recovery_allocation_respects_support_battery_hard_soc_target(self):
        """A support battery at a hard target cannot be counted as load supply."""
        plant = {
            "number_of_batteries": 2,
            "battery_nominal_energy_capacity": [2000, 2000],
            "battery_charge_power_max": [1000, 1000],
            "battery_discharge_power_max": [1000, 1000],
            "battery_charge_efficiency": [1.0, 1.0],
            "battery_discharge_efficiency": [1.0, 1.0],
            "battery_minimum_state_of_charge": [0.3, 0.1],
            "battery_maximum_state_of_charge": [0.9, 0.9],
            "battery_target_state_of_charge": [0.5, 0.5],
            "maximum_power_from_grid": 0,
        }
        opt = build_optimization(
            optim_overrides={"set_nocharge_from_grid": True}, plant_overrides=plant
        )

        res = run_pv_scenario(
            opt,
            [1000.0] + [0.0] * (N - 1),
            [1000.0] + [0.0] * (N - 1),
            soc_init=[0.05, 0.5],
            soc_final=[0.05, 0.5],
            soc_target=[None, 0.5],
            soc_target_timestep=[None, 0],
        )

        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertEqual(opt.param_soc_low_required[0].value, 0.0)
        self.assertAlmostEqual(res["SOC_opt_1"].iloc[0], 0.5, places=4)

    def test_hybrid_recovery_uses_the_configured_efficiency_curve(self):
        """High-power curve efficiency must allow a recovery the low segment rejects."""
        plant = {
            "battery_nominal_energy_capacity": 1000,
            "battery_charge_power_max": 1000,
            "battery_discharge_power_max": 1000,
            "battery_charge_efficiency": 1.0,
            "battery_discharge_efficiency": 1.0,
            "battery_minimum_state_of_charge": 0.1,
            "battery_maximum_state_of_charge": 0.9,
            "battery_target_state_of_charge": 0.5,
            "inverter_is_hybrid": True,
            "inverter_ac_output_max": 5000,
            "inverter_ac_input_max": 5000,
            "inverter_power_curve_dc_ac": [[1000, 0.7], [3000, 0.95]],
            "maximum_power_from_grid": 0,
        }
        opt = build_optimization(
            optim_overrides={"set_nocharge_from_grid": True}, plant_overrides=plant
        )

        res = run_pv_scenario(
            opt,
            [3100.0] + [0.0] * (N - 1),
            [2700.0] + [0.0] * (N - 1),
            soc_init=0.05,
            soc_final=0.1,
        )

        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertEqual(opt.param_soc_low_required[0].value, 1.0)
        self.assertGreaterEqual(res["SOC_opt"].iloc[0], 0.1 - 1e-4)

    def test_missing_no_grid_policy_defaults_to_grid_charging_allowed(self):
        """Direct battery callers may omit set_nocharge_from_grid."""
        opt = build_optimization()
        opt.optim_conf.pop("set_nocharge_from_grid")
        res = run(opt, soc_init=0.5, soc_final=0.5)

        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertEqual(len(res), N)

    def test_mask_change_on_the_same_problem_is_honoured(self):
        """The ceilings are Parameters: a new mask on a reused (cached)
        problem must apply without a rebuild."""
        opt = build_optimization(plant_overrides=HOUSE_AND_EV)
        run(opt, battery_availability=[1, 1], soc_init=[0.5, 0.8], soc_final=[0.5, 0.3])
        res = run(opt, battery_availability=[1, 0], soc_init=[0.5, 0.8], soc_final=[0.5, 0.8])
        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        np.testing.assert_allclose(res["P_batt_1"].to_numpy(), 0.0, atol=1e-6)

    def test_car_returns_after_a_masked_run(self):
        """[1, 0] followed by no availability input restores full ceilings."""
        opt = build_optimization(plant_overrides=HOUSE_AND_EV)
        run(opt, battery_availability=[1, 0])
        run(opt)
        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        np.testing.assert_allclose(opt.param_batt_charge_ceiling[1].value, 11000)
        np.testing.assert_allclose(opt.param_batt_discharge_ceiling[1].value, 7000)

    def test_wrong_length_raises(self):
        opt = build_optimization(plant_overrides=HOUSE_AND_EV)
        with self.assertRaises(ValueError):
            run(opt, battery_availability=[1, 1, 1])

    def test_invalid_values_raise(self):
        """A percentage, a negative value, text or a negative budget are
        rejected instead of silently clipped."""
        cases = (
            {"battery_availability": [None, 50]},
            {"battery_availability": [None, [1] * 6 + [-1] * 6]},
            {"battery_availability": [None, "plugged"]},
            {"battery_discharge_energy_max": [None, -5]},
            {"battery_discharge_energy_max": [None, "lots"]},
        )
        for kwargs in cases:
            with self.subTest(kwargs=kwargs):
                opt = build_optimization(plant_overrides=HOUSE_AND_EV)
                with self.assertRaises(ValueError):
                    run(opt, **kwargs)

    def test_single_battery_flat_series(self):
        opt = build_optimization()
        p_pv, p_load, df_input = scenario()
        res = opt.perform_naive_mpc_optim(
            df_input,
            p_pv,
            p_load,
            N,
            soc_init=0.5,
            soc_final=0.3,
            def_total_hours=[],
            def_total_timestep=[],
            def_start_timestep=[],
            def_end_timestep=[],
            battery_availability=[0] * 6 + [1] * 6,
        )
        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        np.testing.assert_allclose(res["P_batt"].to_numpy()[:6], 0.0, atol=1e-6)
        # read as a time series, not as "unavailable": it works in the second half
        self.assertGreater(np.abs(res["P_batt"].to_numpy()[6:]).max(), 1.0)


class TestBatteryDischargeAvailability(unittest.TestCase):
    """battery_discharge_availability (#1348) caps the discharge only."""

    def test_zero_blocks_discharge_but_not_charge(self):
        # Counterfactual: free, the EV charges cheap and sells back in the dear half.
        free = build_optimization(plant_overrides=HOUSE_AND_EV)
        p_free = run(free, soc_init=[0.5, 0.3], soc_final=[0.5, 0.5])["P_batt_1"].to_numpy()
        self.assertGreater(p_free.max(), 1.0)
        opt = build_optimization(plant_overrides=HOUSE_AND_EV)
        res = run(
            opt,
            soc_init=[0.5, 0.3],
            soc_final=[0.5, 0.5],
            battery_discharge_availability=[None, 0],
        )
        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        p1 = res["P_batt_1"].to_numpy()
        self.assertLessEqual(p1.max(), 1e-6)
        # still charges: battery_availability 0 would freeze it at 0.3
        self.assertLess(p1.min(), -1.0)
        self.assertAlmostEqual(res["SOC_opt_1"].to_numpy()[-1], 0.5, delta=1e-4)
        # the house battery is not affected
        self.assertGreater(res["P_batt_0"].to_numpy().max(), 1.0)

    def test_fraction_caps_the_discharge_power(self):
        dis_cap = 0.5 * 7000
        free = build_optimization(plant_overrides=HOUSE_AND_EV)
        p_free = run(free, soc_final=[0.5, 0.4])["P_batt_1"].to_numpy()
        self.assertGreater(p_free.max(), dis_cap + 1.0)
        opt = build_optimization(plant_overrides=HOUSE_AND_EV)
        res = run(opt, soc_final=[0.5, 0.4], battery_discharge_availability=[1, 0.5])
        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertLessEqual(res["P_batt_1"].to_numpy().max(), dis_cap + 1e-3)
        np.testing.assert_allclose(opt.param_batt_discharge_ceiling[1].value, 0.5 * 7000)
        np.testing.assert_allclose(opt.param_batt_charge_ceiling[1].value, 11000)

    def test_multiplies_with_battery_availability(self):
        opt = build_optimization(plant_overrides=HOUSE_AND_EV)
        run(
            opt,
            battery_availability=[1, [1] * 6 + [0.5] * 6],
            battery_discharge_availability=[None, [0.5] * 3 + [1] * 9],
        )
        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        np.testing.assert_allclose(
            opt.param_batt_discharge_ceiling[1].value,
            np.array([0.5] * 3 + [1] * 3 + [0.5] * 6) * 7000,
        )
        np.testing.assert_allclose(
            opt.param_batt_charge_ceiling[1].value, np.array([1] * 6 + [0.5] * 6) * 11000
        )
        np.testing.assert_allclose(opt.param_batt_discharge_ceiling[0].value, 5000)

    def test_default_and_all_ones_are_a_no_op(self):
        a = build_optimization(plant_overrides=HOUSE_AND_EV)
        res_a = run(a)
        for value in (None, 1, [1, [1.0] * N], [None, None]):
            with self.subTest(battery_discharge_availability=value):
                b = build_optimization(plant_overrides=HOUSE_AND_EV)
                res_b = run(b, battery_discharge_availability=value)
                self.assertEqual(len(a.prob.constraints), len(b.prob.constraints))
                self.assertEqual(a.prob.value, b.prob.value)
                for k in range(2):
                    np.testing.assert_array_equal(
                        a.param_batt_discharge_ceiling[k].value,
                        b.param_batt_discharge_ceiling[k].value,
                    )
                    np.testing.assert_array_equal(
                        a.param_soc_high_required[k].value, b.param_soc_high_required[k].value
                    )
                    np.testing.assert_array_equal(
                        res_a[f"P_batt_{k}"].to_numpy(), res_b[f"P_batt_{k}"].to_numpy()
                    )

    def test_above_soc_max_with_discharge_blocked_stays_feasible(self):
        """The EV is above its maximum SoC and may not discharge: the maximum is
        not enforced for it in this run, as with battery_availability 0."""
        opt = build_optimization(plant_overrides=HOUSE_AND_EV)
        res = run(
            opt,
            soc_init=[0.5, 0.95],
            soc_final=[0.5, 0.9],
            battery_discharge_availability=[None, 0],
        )
        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertEqual(opt.param_soc_high_required[1].value, 0.0)
        self.assertLessEqual(res["P_batt_1"].to_numpy().max(), 1e-6)

    def test_departure_target_ignores_a_discharge_only_zero(self):
        """A battery that may not discharge is still connected for charging, so a
        soc_target without timestep stays at the last connected step."""
        opt = build_optimization(plant_overrides=HOUSE_AND_EV)
        res = run(
            opt,
            soc_init=[0.5, 0.3],
            soc_final=[0.5, 0.8],
            battery_availability=[None, [1] * 8 + [0] * (N - 8)],
            battery_discharge_availability=[None, 0],
            soc_target=[None, 0.8],
        )
        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        floor1 = opt.param_soc_target_floor[1].value
        self.assertEqual(int(np.flatnonzero(floor1)[0]), 7)
        self.assertGreaterEqual(res["SOC_opt_1"].to_numpy()[7], 0.8 - 1e-4)

    def test_short_list_repeats_its_last_value(self):
        """Like battery_availability, a short list repeats its last value (with a
        warning), so a hold for the next steps ends with a 1."""
        opt = build_optimization(plant_overrides=HOUSE_AND_EV)
        with self.assertLogs(opt.logger, level="WARNING") as logs:
            run(opt, battery_discharge_availability=[None, [0, 0, 0]])
        self.assertTrue(any("battery_discharge_availability" in m for m in logs.output))
        np.testing.assert_allclose(opt.param_batt_discharge_ceiling[1].value, np.zeros(N))
        ended = build_optimization(plant_overrides=HOUSE_AND_EV)
        with self.assertLogs(ended.logger, level="WARNING") as logs:
            run(ended, battery_discharge_availability=[None, [0, 0, 0] + [1] * (N - 3)])
            ended.logger.warning("end of run")  # so assertLogs never sees an empty log
        self.assertFalse(any("battery_discharge_availability" in m for m in logs.output))
        np.testing.assert_allclose(
            ended.param_batt_discharge_ceiling[1].value, np.array([0] * 3 + [1] * (N - 3)) * 7000
        )

    def test_invalid_values_raise(self):
        for value in ([None, 50], [None, [1] * 6 + [-1] * 6], [None, "closed"], [1, 1, 1]):
            with self.subTest(value=value):
                opt = build_optimization(plant_overrides=HOUSE_AND_EV)
                with self.assertRaises(ValueError):
                    run(opt, battery_discharge_availability=value)


class TestBackwardCompatibility(unittest.TestCase):
    """Callers that never pass the new runtime keys must see no change."""

    def test_n1_without_new_keys_matches_explicit_defaults(self):
        a = build_optimization()
        p_pv, p_load, df_input = scenario()
        common = {
            "soc_init": 0.5,
            "soc_final": 0.5,
            "def_total_hours": [],
            "def_total_timestep": [],
            "def_start_timestep": [],
            "def_end_timestep": [],
        }
        res_a = a.perform_naive_mpc_optim(df_input, p_pv, p_load, N, **common)
        b = build_optimization()
        res_b = b.perform_naive_mpc_optim(
            df_input,
            p_pv,
            p_load,
            N,
            battery_availability=None,
            battery_discharge_energy_max=None,
            **common,
        )
        self.assertAlmostEqual(a.prob.value, b.prob.value, places=6)
        np.testing.assert_allclose(res_a["P_batt"], res_b["P_batt"], atol=1e-6)

    def test_scalar_soc_target_still_applies_to_every_battery_at_horizon_end(self):
        """#553 semantics: a bare soc_target without timestep is required at the
        last timestep of every battery."""
        opt = build_optimization(plant_overrides=HOUSE_AND_EV)
        run(opt, soc_init=[0.3, 0.3], soc_final=[0.3, 0.3], soc_target=0.6)
        for k, cap in enumerate([10000, 60000]):
            floor = opt.param_soc_target_floor[k].value
            self.assertAlmostEqual(floor[-1], 0.6 * cap)
            self.assertEqual(int(np.count_nonzero(floor)), 1)

    def test_dayahead_ignores_the_new_keys(self):
        opt = build_optimization(plant_overrides=HOUSE_AND_EV)
        p_pv, p_load, df_input = scenario()
        opt.perform_dayahead_forecast_optim(
            df_input, p_pv, p_load, soc_init=[0.5, 0.5], soc_final=[0.5, 0.5]
        )
        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        for k in range(2):
            self.assertTrue(np.all(opt.param_batt_charge_ceiling[k].value > 0))

    def test_dayahead_after_masked_mpc_resets_the_ceilings(self):
        """Same object (the cached production case): a dayahead run after an
        MPC run with the car absent must not inherit the zero ceilings."""
        opt = build_optimization(plant_overrides=HOUSE_AND_EV)
        run(opt, battery_availability=[1, 0])
        p_pv, p_load, df_input = scenario()
        opt.perform_dayahead_forecast_optim(
            df_input, p_pv, p_load, soc_init=[0.5, 0.5], soc_final=[0.5, 0.5]
        )
        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        np.testing.assert_allclose(opt.param_batt_charge_ceiling[1].value, 11000)


if __name__ == "__main__":
    unittest.main()
