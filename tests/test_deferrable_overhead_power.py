#!/usr/bin/env python
"""Tests for the on-state overhead of a deferrable load (issue #1254).

``overhead_power_of_deferrable_loads`` is the power a load draws whenever it is ON
that does not reach its energy target, for example an EV charger's own electronics.
``P_deferrable`` stays the metered power; only ``P_deferrable - overhead`` per ON step
counts toward the target. It applies only to a plain continuous electric load whose
minimum power is above the overhead, and is ignored with a warning otherwise.

All scenarios are synthetic and solve in well under a second each.
"""

import copy
import logging
import pathlib
import unittest

import numpy as np
import pandas as pd

from emhass.optimization import Optimization

TEST_ROOT = pathlib.Path(__file__).resolve().parents[1]

N = 24  # 12 h at 30 min
DT = 0.5
NOMINAL = 11300.0
OVERHEAD = 300.0
MIN_POWER = 690.0  # the issue's charger: 1 A on 3 phases at 230 V
HOURS = 2.0
USEFUL_WH = (NOMINAL - OVERHEAD) * HOURS  # 22 kWh into the car
IGNORED = "overhead_power_of_deferrable_loads is ignored"


def build(plant_overrides=None, **optim_overrides) -> Optimization:
    """One continuous deferrable load, no battery, a grid that never binds."""
    logger = logging.getLogger("test_deferrable_overhead_power")
    logger.handlers = []
    logger.addHandler(logging.NullHandler())
    logger.propagate = True
    retrieve_hass_conf = {
        "optimization_time_step": pd.to_timedelta(30, "minutes"),
        "time_zone": "Europe/Brussels",
        "sensor_power_photovoltaics": "pv",
        "sensor_power_load_no_var_loads": "load",
    }
    optim_conf = {
        "delta_forecast_daily": pd.Timedelta(hours=12),
        "num_threads": 0,
        "set_use_battery": False,
        "set_use_pv": True,
        "set_total_pv_sell": False,
        "set_nocharge_from_grid": False,
        "set_nodischarge_to_grid": False,
        "set_battery_dynamic": False,
        "set_battery_first_priority": False,
        "battery_dynamic_max": 0.9,
        "battery_dynamic_min": -0.9,
        "weight_battery_discharge": 0.0,
        "weight_battery_charge": 0.0,
        "number_of_deferrable_loads": 1,
        "nominal_power_of_deferrable_loads": [NOMINAL],
        "minimum_power_of_deferrable_loads": [MIN_POWER],
        "treat_deferrable_load_as_semi_cont": [False],
        "set_deferrable_load_single_constant": [False],
        "set_deferrable_startup_penalty": [0.0],
        "operating_hours_of_each_deferrable_load": [HOURS],
        "start_timesteps_of_each_deferrable_load": [0],
        "end_timesteps_of_each_deferrable_load": [0],
        "lp_solver_timeout": 45,
        "lp_solver_mip_rel_gap": 0,
    }
    optim_conf.update(optim_overrides)
    plant_conf = {
        "inverter_is_hybrid": False,
        "compute_curtailment": False,
        "maximum_power_from_grid": 50000,
        "maximum_power_to_grid": 50000,
    }
    plant_conf.update(plant_overrides or {})
    emhass_conf = {
        "root_path": TEST_ROOT / "src" / "emhass",
        "data_path": TEST_ROOT / "data",
    }
    return Optimization(
        retrieve_hass_conf,
        optim_conf,
        plant_conf,
        "unit_load_cost",
        "unit_prod_price",
        "profit",
        emhass_conf,
        logger,
        opt_time_delta=12,
    )


def scenario(load_cost=None, prod_price=None, pv=None):
    index = pd.date_range("2026-12-01", periods=N, freq="30min", tz="Europe/Brussels")
    p_pv = pd.Series(pv if pv is not None else [0.0] * N, index=index)
    p_load = pd.Series([300.0] * N, index=index)
    df = pd.DataFrame(index=index)
    df["unit_load_cost"] = load_cost if load_cost is not None else [0.30] * N
    df["unit_prod_price"] = prod_price if prod_price is not None else [0.05] * N
    return p_pv, p_load, df


def run(opt, sc=None, hours=HOURS, timesteps=None, end=0, loads=1, **kwargs):
    """Solve over the scenario with the same hours (or timesteps) and end step for
    every load."""
    p_pv, p_load, df = sc if sc is not None else scenario()
    return opt.perform_naive_mpc_optim(
        df,
        p_pv,
        p_load,
        N,
        def_total_hours=[0 if timesteps else hours] * loads,
        def_total_timestep=[timesteps] * loads if timesteps else None,
        def_start_timestep=[0] * loads,
        def_end_timestep=[end] * loads,
        **kwargs,
    )


def two_loads(overhead):
    """Load 0 is a plain 3 kW load, load 1 the issue's charger."""
    return build(
        number_of_deferrable_loads=2,
        nominal_power_of_deferrable_loads=[3000.0, NOMINAL],
        minimum_power_of_deferrable_loads=[0.0, MIN_POWER],
        treat_deferrable_load_as_semi_cont=[False, False],
        set_deferrable_load_single_constant=[False, False],
        set_deferrable_startup_penalty=[0.0, 0.0],
        operating_hours_of_each_deferrable_load=[HOURS, HOURS],
        start_timesteps_of_each_deferrable_load=[0, 0],
        end_timesteps_of_each_deferrable_load=[0, 0],
        overhead_power_of_deferrable_loads=overhead,
    )


def metered_wh(res):
    return float(res["P_deferrable0"].sum()) * DT


def on_steps(res):
    return res["P_deferrable0"].to_numpy() > 1e-6


def useful_wh(res, overhead=OVERHEAD):
    p = res["P_deferrable0"].to_numpy()
    return float((p - overhead * (p > 1e-6)).sum()) * DT


def constraint_count(opt):
    return len(opt.prob.constraints)


class TestDeferrableOverheadNoOp(unittest.TestCase):
    """The default (key absent or 0) leaves the problem exactly as it was."""

    def _solve(self, **over):
        opt = build(**over)
        res = run(opt)
        return opt, res

    def test_absent_zero_and_ignored_give_the_same_problem(self):
        _, base = self._solve()
        # Without the key the load meters nominal x hours, as before #1254.
        self.assertAlmostEqual(metered_wh(base), NOMINAL * HOURS, places=3)
        no_min = {"minimum_power_of_deferrable_loads": [0.0]}
        for label, over, base_over in (
            ("zero", {"overhead_power_of_deferrable_loads": [0.0]}, {}),
            ("null entry", {"overhead_power_of_deferrable_loads": [None]}, {}),
            ("empty list", {"overhead_power_of_deferrable_loads": []}, {}),
            (
                "ignored, min power not above it",
                {**no_min, "overhead_power_of_deferrable_loads": [OVERHEAD]},
                no_min,
            ),
        ):
            with self.subTest(label):
                base_opt, base = self._solve(**base_over)
                opt, res = self._solve(**over)
                self.assertEqual(opt._deferrable_overhead, [0.0])
                self.assertEqual(opt.optim_status, base_opt.optim_status)
                self.assertEqual(constraint_count(opt), constraint_count(base_opt))
                self.assertEqual(len(opt.prob.variables()), len(base_opt.prob.variables()))
                self.assertAlmostEqual(opt.prob.value, base_opt.prob.value, places=9)
                np.testing.assert_allclose(
                    res["P_deferrable0"].to_numpy(), base["P_deferrable0"].to_numpy(), atol=1e-6
                )

    def test_active_overhead_adds_no_rows_or_variables(self):
        base_opt, _ = self._solve()
        opt, _ = self._solve(overhead_power_of_deferrable_loads=[OVERHEAD])
        self.assertEqual(opt._deferrable_overhead, [OVERHEAD])
        self.assertEqual(constraint_count(opt), constraint_count(base_opt))
        self.assertEqual(len(opt.prob.variables()), len(base_opt.prob.variables()))
        bools = [v for v in opt.prob.variables() if v.attributes.get("boolean")]
        base_bools = [v for v in base_opt.prob.variables() if v.attributes.get("boolean")]
        self.assertEqual(
            sum(int(np.prod(v.shape)) for v in bools),
            sum(int(np.prod(v.shape)) for v in base_bools),
        )


class TestDeferrableOverheadAccounting(unittest.TestCase):
    """Only the useful part of each ON step counts toward the energy target."""

    def assert_useful_target(self, res, target_wh=USEFUL_WH):
        on = on_steps(res)
        self.assertAlmostEqual(useful_wh(res), target_wh, delta=1e-3)
        self.assertAlmostEqual(metered_wh(res), target_wh + OVERHEAD * DT * on.sum(), delta=1e-3)
        # Every ON step is a real charging step: at least the minimum power.
        self.assertTrue((res["P_deferrable0"].to_numpy()[on] >= MIN_POWER - 1e-6).all())

    def test_issue_example_690_min_300_overhead(self):
        opt = build(overhead_power_of_deferrable_loads=[OVERHEAD])
        res = run(opt)
        self.assertEqual(opt.optim_status, "Optimal")
        self.assert_useful_target(res)
        # Flat price: four full-power steps, the overhead paid on top of 22 kWh.
        self.assertEqual(int(on_steps(res).sum()), 4)
        self.assertAlmostEqual(metered_wh(res), USEFUL_WH + 4 * OVERHEAD * DT, delta=1e-3)

    def test_small_surplus_is_exported_and_a_large_one_is_used(self):
        # PV surplus in steps 4 to 19, import 0.30, export 0.05. Without the overhead
        # the charge spreads over the surplus at any size (16 steps, so only 20.2 of
        # the 22.6 kWh metered would reach the car). A 300 W surplus is under the
        # break-even of overhead x import / (import - export) = 360 W, so it is
        # exported and the car charges in four full steps. A 1 kW surplus is still
        # used, and the overhead of every extra step is metered on top.
        for surplus, steps, metered in ((300.0, 4, 22600.0), (1000.0, 16, 24400.0)):
            with self.subTest(surplus=surplus):
                pv = [0.0] * 4 + [300.0 + surplus] * 16 + [0.0] * 4
                sc = scenario(load_cost=[0.30] * N, prod_price=[0.05] * N, pv=pv)
                opt = build(overhead_power_of_deferrable_loads=[OVERHEAD])
                res = run(opt, sc=sc)
                self.assertEqual(opt.optim_status, "Optimal")
                self.assert_useful_target(res)
                self.assertEqual(int(on_steps(res).sum()), steps)
                self.assertAlmostEqual(metered_wh(res), metered, delta=1e-3)

    def test_power_capped_below_nominal_meters_the_overhead_each_step(self):
        # A quarter of nominal per step: the plan spreads, and every extra step pays
        # the overhead again. Without the overhead 16 steps meter 22.6 kWh but only
        # 20.2 kWh would reach the car.
        cap = [0.25] * N
        base = build()
        base_res = run(base, def_availability=cap)
        self.assertEqual(int(on_steps(base_res).sum()), 16)
        opt = build(overhead_power_of_deferrable_loads=[OVERHEAD])
        res = run(opt, def_availability=cap)
        self.assertEqual(opt.optim_status, "Optimal")
        self.assert_useful_target(res)
        self.assertGreater(int(on_steps(res).sum()), 16)

    def test_two_loads_only_the_second_has_an_overhead(self):
        opt = two_loads([0, OVERHEAD])
        res = run(opt, loads=2)
        self.assertEqual(opt._deferrable_overhead, [0.0, OVERHEAD])
        self.assertAlmostEqual(float(res["P_deferrable0"].sum()) * DT, 3000.0 * HOURS, delta=1e-3)
        p1 = res["P_deferrable1"].to_numpy()
        self.assertAlmostEqual(
            float((p1 - OVERHEAD * (p1 > 1e-6)).sum()) * DT, USEFUL_WH, delta=1e-3
        )

    def test_timesteps_target_and_fractional_hours(self):
        opt = build(overhead_power_of_deferrable_loads=[OVERHEAD])
        res = run(opt, timesteps=3)
        self.assert_useful_target(res, (NOMINAL - OVERHEAD) * 3 * DT)
        opt = build(overhead_power_of_deferrable_loads=[OVERHEAD])
        res = run(opt, hours=1.75)
        self.assert_useful_target(res, (NOMINAL - OVERHEAD) * 1.75)

    def test_completed_operating_timesteps_decrement(self):
        # Two full steps already run today delivered 2 x (nominal - overhead) x dt.
        # The rest runs under a cap, so it takes more, smaller steps.
        opt = build(
            overhead_power_of_deferrable_loads=[OVERHEAD],
            def_current_operating_timesteps=[2],
        )
        res = run(opt, def_availability=[0.25] * N)
        self.assert_useful_target(res, USEFUL_WH - 2 * (NOMINAL - OVERHEAD) * DT)

    def test_max_cost_load(self):
        # Too expensive: not scheduled, nothing drawn, no overhead burned.
        opt = build(overhead_power_of_deferrable_loads=[OVERHEAD], deferrable_load_max_cost=[0.01])
        res = run(opt)
        self.assertAlmostEqual(metered_wh(res), 0.0, delta=1e-6)
        # Affordable: delivered like a must-run load, here under a cap.
        opt = build(overhead_power_of_deferrable_loads=[OVERHEAD], deferrable_load_max_cost=[100.0])
        res = run(opt, def_availability=[0.25] * N)
        self.assert_useful_target(res)


class TestDeferrableOverheadEdgeBehaviours(unittest.TestCase):
    """The two behaviours docs/config.md describes."""

    def test_free_energy_can_add_on_steps(self):
        # Import is paid for in steps 4 to 19: burning the overhead there is a gain,
        # so the plan uses more, slower steps. Each still delivers min - overhead.
        load_cost = [0.30] * 4 + [-0.05] * 16 + [0.30] * 4
        sc = scenario(load_cost=load_cost)
        base = build()
        base_res = run(base, sc=sc)
        opt = build(overhead_power_of_deferrable_loads=[OVERHEAD])
        res = run(opt, sc=sc)
        self.assertEqual(opt.optim_status, "Optimal")
        self.assertGreater(int(on_steps(res).sum()), int(on_steps(base_res).sum()))
        self.assertAlmostEqual(useful_wh(res), USEFUL_WH, delta=1e-3)
        p = res["P_deferrable0"].to_numpy()
        self.assertTrue((p[on_steps(res)] >= MIN_POWER - 1e-6).all())

    def test_curtailed_pv_is_used_up_as_overhead(self):
        # Export blocked and curtailment on: PV the plan does not use is curtailed.
        # Each extra ON step uses some of it as overhead, and the curtailment
        # tie-break picks the plan that curtails least, so the plan stretches. The
        # extra metered energy is exactly the PV that is no longer curtailed: none of
        # it comes from the grid.
        pv = [0.0] * 4 + [300.0 + 12000.0] * 16 + [0.0] * 4
        sc = scenario(load_cost=[0.30] * N, prod_price=[0.05] * N, pv=pv)
        plant = {"compute_curtailment": True, "maximum_power_to_grid": 0}
        base = build(plant_overrides=plant)
        base_res = run(base, sc=sc)
        opt = build(plant_overrides=plant, overhead_power_of_deferrable_loads=[OVERHEAD])
        res = run(opt, sc=sc)
        self.assertEqual(opt.optim_status, "Optimal")
        self.assertAlmostEqual(useful_wh(res), USEFUL_WH, delta=1e-3)
        self.assertGreater(int(on_steps(res).sum()), int(on_steps(base_res).sum()))
        p = res["P_deferrable0"].to_numpy()
        self.assertTrue((p[on_steps(res)] >= MIN_POWER - 1e-6).all())
        extra_metered = metered_wh(res) - metered_wh(base_res)
        less_curtailed = (
            float(base_res["P_PV_curtailment"].sum()) - float(res["P_PV_curtailment"].sum())
        ) * DT
        self.assertAlmostEqual(extra_metered, less_curtailed, delta=1e-3)
        np.testing.assert_allclose(
            res["P_grid_pos"].to_numpy(), base_res["P_grid_pos"].to_numpy(), atol=1e-6
        )

    def test_capped_load_can_need_more_steps(self):
        # Capped at a quarter of nominal and given exactly the 16 steps the target
        # needs without the overhead: it no longer fits, and two more steps do.
        cap = [0.25] * N
        for overhead, end, fits in ((0.0, 16, True), (OVERHEAD, 16, False), (OVERHEAD, 18, True)):
            with self.subTest(overhead=overhead, end=end):
                opt = build(overhead_power_of_deferrable_loads=[overhead])
                res = run(opt, end=end, def_availability=cap)
                if fits:
                    self.assertEqual(opt.optim_status, "Optimal")
                    self.assertAlmostEqual(
                        useful_wh(res, overhead), (NOMINAL - overhead) * HOURS, delta=1e-3
                    )
                else:
                    self.assertEqual(opt.optim_status, "Infeasible")


class TestDeferrableOverheadIgnored(unittest.TestCase):
    """Every load the overhead does not apply to logs once and plans as with 0."""

    # (case, settings, the reason the warning must give)
    CASES = (
        (
            "min power at or below it",
            {"minimum_power_of_deferrable_loads": [OVERHEAD]},
            "minimum power of this load (300 W) is not above it",
        ),
        (
            "min power not a number",
            {"minimum_power_of_deferrable_loads": [float("nan")]},
            "minimum power of this load (nan W) is not above it",
        ),
        ("semi-continuous", {"treat_deferrable_load_as_semi_cont": [True]}, "semi-continuous"),
        (
            "single constant",
            {"set_deferrable_load_single_constant": [True]},
            "set as single constant",
        ),
        (
            "sequence load",
            {"nominal_power_of_deferrable_loads": [[NOMINAL, NOMINAL, NOMINAL, NOMINAL]]},
            "sequence load",
        ),
        ("not electric", {"is_electric_load": [False]}, "not an electric load"),
        (
            "not below nominal",
            {"overhead_power_of_deferrable_loads": [NOMINAL]},
            "not below the nominal power",
        ),
        ("negative", {"overhead_power_of_deferrable_loads": [-OVERHEAD]}, "not a power above 0 W"),
        ("not a number", {"overhead_power_of_deferrable_loads": ["abc"]}, "not a power above 0 W"),
        ("boolean", {"overhead_power_of_deferrable_loads": [True]}, "not a power above 0 W"),
        (
            "infinite",
            {"overhead_power_of_deferrable_loads": [float("inf")]},
            "not a power above 0 W",
        ),
        ("nan", {"overhead_power_of_deferrable_loads": [float("nan")]}, "not a power above 0 W"),
        ("not a list", {"overhead_power_of_deferrable_loads": OVERHEAD}, "must be a list"),
    )

    def test_each_ignored_case_logs_and_matches_zero(self):
        for label, over, reason in self.CASES:
            with self.subTest(label):
                conf = {"overhead_power_of_deferrable_loads": [OVERHEAD], **over}
                base_conf = {**conf, "overhead_power_of_deferrable_loads": [0.0]}
                base = build(**base_conf)
                base_res = run(base)
                opt = build(**conf)
                with self.assertLogs(opt.logger, level="WARNING") as logs:
                    res = run(opt)
                self.assertTrue(
                    any(IGNORED in line and reason in line for line in logs.output),
                    msg=f"{label}: {logs.output}",
                )
                self.assertEqual(opt._deferrable_overhead, [0.0])
                self.assertEqual(opt.optim_status, base.optim_status)
                self.assertEqual(constraint_count(opt), constraint_count(base))
                np.testing.assert_allclose(
                    res["P_deferrable0"].to_numpy(),
                    base_res["P_deferrable0"].to_numpy(),
                    atol=1e-6,
                )

    def test_warns_once_per_load_and_reason(self):
        opt = build(
            overhead_power_of_deferrable_loads=[OVERHEAD],
            minimum_power_of_deferrable_loads=[0.0],
        )
        with self.assertLogs(opt.logger, level="WARNING"):
            run(opt)
        with self.assertNoLogs(opt.logger, level="WARNING"):
            run(opt)
        # A minimum power that changes per call (it is runtime-safe) but stays at or
        # below the overhead does not log again.
        for min_power in (100.0, 200.0, OVERHEAD):
            conf = copy.deepcopy(opt.optim_conf)
            conf["minimum_power_of_deferrable_loads"] = [min_power]
            opt.optim_conf = conf
            with self.assertNoLogs(opt.logger, level="WARNING"):
                run(opt)
        self.assertEqual(len(opt._overhead_warned), 1)

    def test_list_length_and_numeric_text(self):
        # A short list leaves the other loads at 0, extra entries are not read, and
        # a numeric text is read as its number. None of these warns.
        for overhead, expected in (
            ([0], [0.0, 0.0]),
            ([0, OVERHEAD, OVERHEAD], [0.0, OVERHEAD]),
            ([0, str(OVERHEAD)], [0.0, OVERHEAD]),
        ):
            with self.subTest(overhead=overhead):
                opt = two_loads(overhead)
                with self.assertNoLogs(opt.logger, level="WARNING"):
                    run(opt, loads=2)
                self.assertEqual(opt._deferrable_overhead, expected)

    def test_no_warning_for_the_default(self):
        opt = build(minimum_power_of_deferrable_loads=[0.0])
        with self.assertNoLogs(opt.logger, level="WARNING"):
            run(opt)

    def test_relaxed_retry_does_not_revive_an_ignored_overhead(self):
        # A semi-continuous 11.3 kW load behind a 6 kW grid limit cannot run whole
        # steps, so the strict solve fails and the retry treats it as continuous.
        # The overhead was ignored for the semi-continuous load and must stay so.
        plant_limit = 6000
        results = {}
        for overhead in (0.0, OVERHEAD):
            opt = build(
                treat_deferrable_load_as_semi_cont=[True],
                overhead_power_of_deferrable_loads=[overhead],
            )
            opt.plant_conf["maximum_power_from_grid"] = plant_limit
            results[overhead] = (opt, run(opt))
        opt0, res0 = results[0.0]
        opt1, res1 = results[OVERHEAD]
        self.assertEqual(opt1._deferrable_overhead, [0.0])
        self.assertEqual(opt1.optim_status, opt0.optim_status)
        self.assertIn("Relaxed", opt1.optim_status)
        np.testing.assert_allclose(
            res1["P_deferrable0"].to_numpy(), res0["P_deferrable0"].to_numpy(), atol=1e-6
        )


class TestDeferrableOverheadCachedProblem(unittest.TestCase):
    """A cached problem is rebuilt when this call's minimum power moves the gate."""

    def test_min_power_crossing_the_gate_rebuilds(self):
        opt = build(overhead_power_of_deferrable_loads=[OVERHEAD])
        res = run(opt)
        self.assertAlmostEqual(useful_wh(res), USEFUL_WH, delta=1e-3)
        built = opt.prob
        # Same structure, same values: the cached problem is reused.
        run(opt)
        self.assertIs(opt.prob, built)
        # A cache hit swaps in the request's optim_conf; min power is runtime-safe.
        conf = copy.deepcopy(opt.optim_conf)
        conf["minimum_power_of_deferrable_loads"] = [0.0]
        opt.optim_conf = conf
        res = run(opt)
        self.assertIsNot(opt.prob, built)
        self.assertEqual(opt._deferrable_overhead, [0.0])
        self.assertAlmostEqual(metered_wh(res), NOMINAL * HOURS, delta=1e-3)
        # And back: the overhead applies again.
        conf = copy.deepcopy(opt.optim_conf)
        conf["minimum_power_of_deferrable_loads"] = [MIN_POWER]
        opt.optim_conf = conf
        res = run(opt)
        self.assertEqual(opt._deferrable_overhead, [OVERHEAD])
        self.assertAlmostEqual(useful_wh(res), USEFUL_WH, delta=1e-3)

    def test_min_power_change_above_the_overhead_rebuilds(self):
        # With an overhead the minimum power is the floor of every ON step's useful
        # energy, so a new minimum power on a cached problem has to reach the row.
        opt = build(
            overhead_power_of_deferrable_loads=[OVERHEAD],
            minimum_power_of_deferrable_loads=[310.0],
        )
        load_cost = [0.30] * 4 + [-0.05] * 16 + [0.30] * 4
        sc = scenario(load_cost=load_cost)
        run(opt, sc=sc)
        built = opt.prob
        conf = copy.deepcopy(opt.optim_conf)
        conf["minimum_power_of_deferrable_loads"] = [2000.0]
        opt.optim_conf = conf
        res = run(opt, sc=sc)
        self.assertIsNot(opt.prob, built)
        p = res["P_deferrable0"].to_numpy()
        self.assertTrue((p[on_steps(res)] >= 2000.0 - 1e-6).all())
        self.assertAlmostEqual(useful_wh(res), USEFUL_WH, delta=1e-3)

    def test_rebuild_keeps_the_thermal_refresh(self):
        # A rebuild for a new minimum power still takes this call's thermal start
        # temperature, as a plain cache hit does, without def_init_temp.
        thermal = {
            "heating_rate": 0.25,
            "cooling_constant": 0.01,
            "start_temperature": 20.0,
            "min_temperatures": [18.0] * N,
            "max_temperatures": [26.0] * N,
        }
        opt = build(
            number_of_deferrable_loads=2,
            nominal_power_of_deferrable_loads=[NOMINAL, 3000.0],
            minimum_power_of_deferrable_loads=[MIN_POWER, 0.0],
            treat_deferrable_load_as_semi_cont=[False, False],
            set_deferrable_load_single_constant=[False, False],
            set_deferrable_startup_penalty=[0.0, 0.0],
            operating_hours_of_each_deferrable_load=[HOURS, 0],
            start_timesteps_of_each_deferrable_load=[0, 0],
            end_timesteps_of_each_deferrable_load=[0, 0],
            overhead_power_of_deferrable_loads=[OVERHEAD, 0],
            def_load_config=[{}, {"thermal_config": thermal}],
        )
        p_pv, p_load, df = scenario()
        df["outdoor_temperature_forecast"] = 5.0
        sc = (p_pv, p_load, df)
        run(opt, sc=sc, loads=2)
        built = opt.prob
        conf = copy.deepcopy(opt.optim_conf)
        conf["minimum_power_of_deferrable_loads"] = [2000.0, 0.0]
        conf["def_load_config"][1]["thermal_config"]["start_temperature"] = 25.0
        opt.optim_conf = conf
        res = run(opt, sc=sc, loads=2)
        self.assertIsNot(opt.prob, built)
        self.assertEqual(opt.param_thermal[1]["start_temp"].value, 25.0)
        self.assertAlmostEqual(float(res["predicted_temp_heater1"].iloc[0]), 25.0, places=6)

    def test_default_never_rebuilds_a_cached_problem(self):
        opt = build(minimum_power_of_deferrable_loads=[0.0])
        run(opt)
        built = opt.prob
        for min_power in (MIN_POWER, 0.0):
            conf = copy.deepcopy(opt.optim_conf)
            conf["minimum_power_of_deferrable_loads"] = [min_power]
            opt.optim_conf = conf
            run(opt)
            self.assertIs(opt.prob, built)

    def test_overhead_is_a_structural_cache_key(self):
        # A new overhead misses the problem cache; a new minimum power (runtime-safe)
        # does not, and the rebuild guard above handles it instead.
        from emhass.command_line import OptimizationCache

        opt = build(overhead_power_of_deferrable_loads=[OVERHEAD])

        def key(**over):
            conf = {**copy.deepcopy(opt.optim_conf), **over}
            return OptimizationCache._compute_cache_key(
                conf, opt.plant_conf, "profit", opt.retrieve_hass_conf, num_timesteps=N
            )

        self.assertNotEqual(key(), key(overhead_power_of_deferrable_loads=[0.0]))
        self.assertEqual(key(), key(minimum_power_of_deferrable_loads=[2000.0]))


class TestDeferrableOverheadCoordinator(unittest.TestCase):
    def test_overhead_is_cut_to_each_participants_loads(self):
        # The dantzig_wolfe backend gives each load its own participant and cuts
        # every per-load list to that participant's loads: the overhead must follow
        # its load, not stay at index 0.
        from emhass.coordinator.backend import EmhassParticipant
        from emhass.utils import DEF_LOAD_ARRAY_PARAMS

        opt = two_loads([0, OVERHEAD])
        # A real configuration has every per-load list padded (utils.build_params)
        for name, default in DEF_LOAD_ARRAY_PARAMS.items():
            opt.optim_conf.setdefault(name, [default, default])
        _, _, df = scenario()
        buy = df["unit_load_cost"].to_numpy()
        for load, expected in ((0, [0]), (1, [OVERHEAD])):
            with self.subTest(load=load):
                part = EmhassParticipant(
                    opt, f"deferrable{load}", False, [load], df, None, None, {}, buy
                )
                self.assertEqual(
                    part.opt.optim_conf["overhead_power_of_deferrable_loads"], expected
                )


if __name__ == "__main__":
    unittest.main()
