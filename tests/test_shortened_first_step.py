"""Analytical shortened-step tests: power is unchanged, energy is time-weighted."""

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from emhass import utils
from tests.test_capacity_charge_multi_component import build_optimization, make_scenario


@pytest.fixture
def first_step(monkeypatch):
    start = pd.Timestamp("2026-02-01", tz="Europe/Tallinn")
    monkeypatch.setattr(utils, "_get_now", lambda: start + pd.Timedelta(seconds=30))
    return (start + pd.Timedelta(minutes=1)).isoformat()


def solve(opt, effective=None, elapsed=None, load=None, **kwargs):
    pv, load, data = make_scenario(load if load is not None else [6000, 0, 0, 0, 0, 0], 0.30, 0.05)
    return opt.perform_naive_mpc_optim(
        data,
        pv,
        load,
        len(data),
        first_time_step_effective_time=effective,
        first_time_step_elapsed_import=elapsed,
        **kwargs,
    )


def test_energy_cost_and_ordinary_parity(first_step):
    opt = build_optimization()
    normal = solve(opt)
    shortened = solve(opt, first_step)
    assert shortened["optim_status"].iloc[0] == "Optimal"
    assert shortened["P_grid_pos"].iloc[0] == pytest.approx(6000)
    assert shortened["cost_profit"].iloc[0] == pytest.approx(-0.12)
    assert shortened["step_duration_seconds"].tolist() == pytest.approx(
        [240, 300, 300, 300, 300, 300]
    )
    assert pd.Timestamp(shortened["step_effective_start"].iloc[0]) == pd.Timestamp(first_step)
    assert shortened.index.equals(normal.index)
    assert normal["cost_profit"].iloc[0] == pytest.approx(-0.15)
    pd.testing.assert_frame_equal(normal, solve(opt))


@pytest.mark.parametrize(
    "rate,interval,history,expected",
    [
        (2.0, 1, None, 5200),
        (2.0, 2, [4000], 4600),
        ([2.0, 3.0], [1, 2], [None, [4000]], [5200, 4600]),
    ],
)
def test_capacity_elapsed_import(first_step, rate, interval, history, expected):
    opt = build_optimization(
        {"capacity_cost_per_kw": rate, "capacity_charge_interval_timesteps": interval}
    )
    res = solve(opt, first_step, 2000, capacity_charge_current_interval_history=history)
    assert res["optim_status"].iloc[0] == "Optimal"
    if isinstance(rate, list):
        assert [v.value for v in opt.vars["peak_import_k"]] == pytest.approx(expected)
    else:
        assert opt.vars["peak_import"].value == pytest.approx(expected)


@pytest.mark.parametrize("semi", [False, True])
def test_deferrable_remaining_energy(first_step, semi):
    opt = build_optimization(
        {
            "number_of_deferrable_loads": 1,
            "nominal_power_of_deferrable_loads": [3000],
            "treat_deferrable_load_as_semi_cont": [semi],
            "set_deferrable_load_single_constant": [False],
            "set_deferrable_startup_penalty": [0],
            "operating_hours_of_each_deferrable_load": [4 / 60],
            "start_timesteps_of_each_deferrable_load": [0],
            "end_timesteps_of_each_deferrable_load": [1],
        }
    )
    res = solve(opt, first_step, load=[0] * 6)
    assert res["optim_status"].iloc[0] == "Optimal"
    assert res["P_deferrable0"].iloc[0] == pytest.approx(3000)
    assert np.dot(res["P_deferrable0"], res["step_duration_seconds"]) / 3600 == pytest.approx(200)


def test_battery_soc(first_step):
    opt = build_optimization(
        {"set_use_battery": True, "set_nodischarge_to_grid": False},
        {"battery_discharge_power_max": 6000, "battery_charge_power_max": 6000},
    )
    res = solve(opt, first_step, soc_init=0.6, soc_final=0.6)
    assert res["optim_status"].iloc[0] == "Optimal"
    np.testing.assert_allclose(
        res["SOC_opt"],
        0.6 - np.cumsum(res["P_batt"] * res["step_duration_seconds"] / 3600) / 10000,
        atol=1e-8,
    )
    assert np.max(np.abs(res["P_batt"])) <= 6000 + 1e-4


def test_invalid_timestamp(first_step):
    opt = build_optimization()
    with pytest.raises(utils.RuntimeParamError):
        solve(opt, "2026-02-01T00:01:00")
    with pytest.raises(utils.RuntimeParamError):
        solve(opt, elapsed=0)


def test_unsupported_feature(first_step):
    opt = build_optimization({"set_use_battery": True, "set_battery_dynamic": True})
    with pytest.raises(utils.RuntimeParamError, match="set_battery_dynamic"):
        solve(opt, first_step)


def test_objective_weights_the_shortened_step(first_step):
    """Step 0 is cheaper per kWh. Weighting its power by the full step would price it
    at 0.25 * 5 / 4 = 0.3125 and move the load to step 1."""
    opt = build_optimization(
        {
            "number_of_deferrable_loads": 1,
            "nominal_power_of_deferrable_loads": [3000],
            "treat_deferrable_load_as_semi_cont": [False],
            "set_deferrable_load_single_constant": [False],
            "set_deferrable_startup_penalty": [0],
            "operating_hours_of_each_deferrable_load": [4 / 60],
            "start_timesteps_of_each_deferrable_load": [0],
            "end_timesteps_of_each_deferrable_load": [0],
        }
    )
    pv, load, data = make_scenario([0] * 6, 0.5, 0.0)
    data.loc[data.index[:2], "unit_load_cost"] = [0.25, 0.28]
    res = opt.perform_naive_mpc_optim(
        data, pv, load, len(data), first_time_step_effective_time=first_step
    )
    assert res["P_deferrable0"].tolist() == pytest.approx([3000, 0, 0, 0, 0, 0])


def battery_optimization():
    return build_optimization(
        {"set_use_battery": True, "set_nodischarge_to_grid": False},
        {"battery_discharge_power_max": 6000, "battery_charge_power_max": 6000},
    )


def test_soc_target_uses_remaining_duration(first_step):
    res = solve(battery_optimization(), first_step, soc_init=0.6, soc_final=0.5)
    energy = np.dot(res["P_batt"], res["step_duration_seconds"]) / 3600
    assert energy == pytest.approx(1000)
    assert res["SOC_opt"].iloc[-1] == pytest.approx(0.5)


def test_discharge_energy_budget_uses_remaining_duration(first_step):
    pv, load, data = make_scenario([6000, 0, 0, 0, 0, 0], 0.05, 0.0)
    data.loc[data.index[0], "unit_load_cost"] = 1.0
    res = battery_optimization().perform_naive_mpc_optim(
        data,
        pv,
        load,
        len(data),
        soc_init=0.6,
        soc_final=0.6,
        battery_discharge_energy_max=100,
        first_time_step_effective_time=first_step,
    )
    # The whole budget goes to the dear step: 100 Wh over 240 s.
    assert res["P_batt"].iloc[0] == pytest.approx(1500)


@pytest.mark.parametrize("hours,expected", [(0, 3000), (2 / 60, 1500)])
def test_running_semi_cont_load_keeps_its_level(first_step, hours, expected):
    """Forced ON with no target runs at nominal; a 2 minute remainder is 100 Wh
    spread over the 240 s step."""
    opt = build_optimization(
        {
            "number_of_deferrable_loads": 1,
            "nominal_power_of_deferrable_loads": [3000],
            "treat_deferrable_load_as_semi_cont": [True],
            "set_deferrable_load_single_constant": [False],
            "set_deferrable_startup_penalty": [0],
            "operating_hours_of_each_deferrable_load": [hours],
            "start_timesteps_of_each_deferrable_load": [0],
            "end_timesteps_of_each_deferrable_load": [0],
            "def_current_power": [3000],
        }
    )
    res = solve(opt, first_step, load=[0] * 6)
    assert res["P_deferrable0"].iloc[0] == pytest.approx(expected)


@pytest.mark.parametrize(
    "optim,plant,kwargs,match",
    [
        ({}, {}, {"soc_floor": [0.1] * 6}, "soc_floor"),
        ({"optimization_backend": "coordinate"}, {}, {}, "coordinated backend"),
        (
            {"set_use_battery": True, "set_battery_first_priority": True},
            {},
            {},
            "set_battery_first_priority",
        ),
        ({"set_use_battery": True}, {"battery_stress_cost": 0.1}, {}, "battery_stress_cost"),
        ({"capacity_cost_per_kw": 2.0}, {}, {}, "first_time_step_elapsed_import is required"),
        (
            {"capacity_cost_per_kw": 2.0},
            {},
            {"first_time_step_elapsed_import": True},
            "finite non-negative",
        ),
        (
            {"capacity_cost_per_kw": 2.0, "capacity_charge_interval_timesteps": 2},
            {},
            {
                "first_time_step_elapsed_import": 0,
                "capacity_charge_current_interval_history": [-1],
            },
            "capacity_charge_current_interval_history",
        ),
    ],
)
def test_refusals(first_step, optim, plant, kwargs, match):
    pv, load, data = make_scenario([500] * 6)
    with pytest.raises(utils.RuntimeParamError, match=match):
        build_optimization(optim, plant).perform_naive_mpc_optim(
            data, pv, load, len(data), first_time_step_effective_time=first_step, **kwargs
        )


def recovery_optimization(optim=None, plant=None):
    return build_optimization(
        {"set_use_battery": True, "set_nodischarge_to_grid": False, **(optim or {})},
        {
            "battery_discharge_power_max": 6000,
            "battery_charge_power_max": 6000,
            "battery_minimum_state_of_charge": 0.3,
            "battery_maximum_state_of_charge": 0.8,
            **(plant or {}),
        },
    )


@pytest.mark.parametrize("soc_init,soc_final", [(0.2, 0.4), (0.9, 0.7)])
def test_out_of_band_soc_recovers_over_the_remaining_duration(first_step, soc_init, soc_final):
    res = solve(recovery_optimization(), first_step, soc_init=soc_init, soc_final=soc_final)
    assert res["optim_status"].iloc[0] == "Optimal"
    soc = res["SOC_opt"].to_numpy()
    energy = res["P_batt"] * res["step_duration_seconds"] / 3600
    np.testing.assert_allclose(soc, soc_init - np.cumsum(energy) / 10000, atol=1e-8)
    assert soc[-1] == pytest.approx(soc_final)
    # Never further out of band than it started.
    assert np.all(soc >= soc_init - 1e-8) if soc_init < 0.3 else np.all(soc <= soc_init + 1e-8)


def test_pv_only_recovery_that_no_longer_fits_relaxes_the_floor(first_step, monkeypatch):
    """100 Wh below the floor, PV only in step 0: a full step could store 125 Wh,
    the remaining 180 s only 75 Wh."""
    start = pd.Timestamp("2026-02-01", tz="Europe/Tallinn")
    pv, load, data = make_scenario([0] * 6, 0.3, 0.05)
    pv.iloc[0] = 1500.0
    opt = recovery_optimization({"set_nocharge_from_grid": True})
    res = opt.perform_naive_mpc_optim(
        data,
        pv,
        load,
        len(data),
        soc_init=0.29,
        soc_final=0.29,
        first_time_step_effective_time=(start + pd.Timedelta(minutes=2)).isoformat(),
    )
    assert res["optim_status"].iloc[0] == "Optimal"
    assert res["SOC_opt"].iloc[-1] < 0.3


def test_pv_recovery_shared_with_a_load_is_left_to_the_solver(first_step):
    """With no grid supply the load takes 1800 W of the 3000 W PV: the 1200 W left
    could store 100 Wh in a full step, over the 80 Wh gap, but only 60 Wh in 180 s."""
    start = pd.Timestamp("2026-02-01", tz="Europe/Tallinn")
    pv, load, data = make_scenario([1800, 0, 0, 0, 0, 0], 0.3, 0.05)
    pv.iloc[0] = 3000.0
    opt = recovery_optimization({"set_nocharge_from_grid": True}, {"maximum_power_from_grid": 0})
    res = opt.perform_naive_mpc_optim(
        data,
        pv,
        load,
        len(data),
        soc_init=0.292,
        soc_final=0.292,
        first_time_step_effective_time=(start + pd.Timedelta(minutes=2)).isoformat(),
    )
    assert res["optim_status"].iloc[0] == "Optimal"
    assert res["SOC_opt"].iloc[-1] < 0.3


def test_charge_reach_uses_the_remaining_duration(first_step):
    opt = recovery_optimization()
    batt = {"charge_power_max": [6000], "eff_chg": [1.0], "charge_derating": [None]}
    solve(opt, first_step, soc_init=0.5, soc_final=0.5)
    assert opt._max_charge_reach_wh(0, batt, np.ones(6), 6, 0.0) == pytest.approx(400 + 5 * 500)


def test_discharge_reach_uses_the_remaining_duration(first_step):
    """100 Wh above the ceiling; 200 W can shed 100 Wh in six full steps but not
    with 60 s of the first one gone, so the ceiling is relaxed."""
    opt = recovery_optimization(plant={"battery_discharge_power_max": 200})
    res = solve(opt, first_step, soc_init=0.81, soc_final=0.81, battery_discharge_energy_max=1000)
    assert res["optim_status"].iloc[0] == "Optimal"


@pytest.mark.parametrize("semi,hours", [(False, 4 / 60), (True, 8 / 60)])
def test_minimum_power_is_a_power_limit(first_step, semi, hours):
    opt = build_optimization(
        {
            "number_of_deferrable_loads": 1,
            "nominal_power_of_deferrable_loads": [3000],
            "minimum_power_of_deferrable_loads": [2000],
            "treat_deferrable_load_as_semi_cont": [semi],
            "set_deferrable_load_single_constant": [False],
            "set_deferrable_startup_penalty": [0],
            "operating_hours_of_each_deferrable_load": [hours],
            "start_timesteps_of_each_deferrable_load": [0],
            "end_timesteps_of_each_deferrable_load": [0],
        }
    )
    res = solve(opt, first_step, load=[0] * 6)
    assert res["optim_status"].iloc[0] == "Optimal"
    power = res["P_deferrable0"].to_numpy()
    assert np.dot(power, res["step_duration_seconds"]) / 3600 == pytest.approx(3000 * hours)
    on = power[power > 1e-6]
    # A semi-continuous remainder step may average below the minimum.
    assert np.sum(on < 2000 - 1e-6) <= (1 if semi else 0)


ONE_LOAD = {
    "number_of_deferrable_loads": 1,
    "nominal_power_of_deferrable_loads": [3000],
    "treat_deferrable_load_as_semi_cont": [False],
    "set_deferrable_load_single_constant": [False],
    "set_deferrable_startup_penalty": [0],
    "operating_hours_of_each_deferrable_load": [1 / 12],
    "start_timesteps_of_each_deferrable_load": [0],
    "end_timesteps_of_each_deferrable_load": [0],
}


@pytest.mark.parametrize(
    "key,value",
    [
        ("set_battery_dynamic", True),
        ("set_battery_first_priority", True),
        ("battery_stress_cost", 0.1),
        ("battery_soc_deficit_cost", 0.1),
        ("battery_soc_surplus_cost", 0.1),
        ("inverter_stress_cost", 0.1),
        ("set_deferrable_load_single_constant", [True]),
        ("def_minimum_on_time", [2]),
        ("def_minimum_off_time", [2]),
        ("set_deferrable_startup_penalty", [1]),
        ("deferrable_load_groups", [{"loads": [0]}]),
        ("def_current_operating_timesteps", [1]),
        ("def_current_on_timesteps", [1]),
        ("set_deferrable_max_startups", [1]),
    ],
)
def test_every_configured_restriction_is_refused(first_step, key, value):
    opt = build_optimization({**ONE_LOAD, "set_use_battery": True, key: value})
    with pytest.raises(utils.RuntimeParamError, match=key):
        solve(opt, first_step, load=[0] * 6)


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"soc_target": 0.5}, "soc_target"),
        ({"def_availability": [[1] * 6]}, "def_availability"),
        ({"battery_availability": [1] * 6}, "battery_availability"),
        ({"battery_discharge_availability": [1] * 6}, "battery_discharge_availability"),
    ],
)
def test_every_runtime_restriction_is_refused(first_step, kwargs, match):
    opt = build_optimization({**ONE_LOAD, "set_use_battery": True})
    with pytest.raises(utils.RuntimeParamError, match=match):
        solve(opt, first_step, load=[0] * 6, **kwargs)


def test_structural_restrictions_are_refused(first_step):
    with pytest.raises(utils.RuntimeParamError, match="multiple batteries"):
        solve(
            build_optimization({"set_use_battery": True}, {"number_of_batteries": 2}),
            first_step,
        )
    with pytest.raises(utils.RuntimeParamError, match="sequence loads"):
        solve(
            build_optimization({**ONE_LOAD, "nominal_power_of_deferrable_loads": [[1000, 2000]]}),
            first_step,
        )
    with pytest.raises(utils.RuntimeParamError, match="thermal loads"):
        solve(
            build_optimization({**ONE_LOAD, "def_load_config": [{"thermal_config": {}}]}),
            first_step,
        )


def test_battery_restrictions_do_not_apply_without_a_battery(first_step):
    opt = build_optimization(
        {**ONE_LOAD, "set_battery_first_priority": True, "battery_stress_cost": 0.1}
    )
    assert solve(opt, first_step, load=[0] * 6)["optim_status"].iloc[0] == "Optimal"


def test_infeasible_shortened_plan_is_not_retried(first_step, caplog):
    # 5 minutes of a 3 kW load cannot fit the 4 minutes left in a one-step window.
    opt = build_optimization({**ONE_LOAD, "end_timesteps_of_each_deferrable_load": [1]})
    with caplog.at_level("DEBUG"):
        res = solve(opt, first_step, load=[0] * 6)
    assert res["optim_status"].iloc[0] == "Infeasible"
    assert "Retrying with the on/off constraints relaxed" not in caplog.text
    assert "Retrying" not in caplog.text


def test_energy_analytics_weight_each_row_by_its_duration():
    idx = pd.date_range("2026-02-01", periods=3, freq="5min", tz="UTC")
    df = pd.DataFrame({"P_grid": [6000.0, 6000.0, 6000.0]}, index=idx)
    ordinary = utils._step_hours_weights(df)
    assert ordinary == pytest.approx(5 / 60)
    assert utils._weighted_kwh(df["P_grid"], ordinary) == pytest.approx(1.5)
    df["step_duration_seconds"] = [240.0, 300.0, 300.0]
    weights = utils._step_hours_weights(df)
    assert isinstance(weights, pd.Series)
    assert utils._weighted_kwh(df["P_grid"], weights) == pytest.approx(1.4)
    df["P_PV"] = 0.0
    df["P_Load"] = 6000.0
    labels, values, _, _, _, _ = utils._collect_energy_supply_and_demand(df, weights, None)
    assert values[labels.index("Grid Import")] == pytest.approx(1.4)
    df.loc[idx[0], "step_duration_seconds"] = float("nan")
    assert utils._step_hours_weights(df) == pytest.approx(5 / 60)


def test_report_keeps_the_exact_duration_of_a_very_short_first_step():
    # 0.1 ms of a 600 W load: rounding the duration to 3 decimals would make it 0, and
    # the analytics would then fall back to the native step for every row.
    idx = pd.date_range("2026-02-01 12:04:59.9999", periods=2, freq="5min", tz="UTC")
    df = pd.DataFrame(
        {
            "P_PV": [0.0, 0.0],
            "P_Load": [600.0, 600.0],
            "P_grid": [600.0, 600.0],
            "step_duration_seconds": [0.0001, 300.0],
        },
        index=idx,
    )
    seen = []
    original = utils._step_hours_weights

    def spy(frame, ui_meta=None):
        seen.append(original(frame, ui_meta))
        return seen[-1]

    with patch.object(utils, "_step_hours_weights", spy):
        utils.get_injection_dict(df)
    assert seen
    for weights in seen:
        assert isinstance(weights, pd.Series)
        assert weights.tolist() == pytest.approx([0.0001 / 3600, 300 / 3600])


def test_self_discharge_drains_each_step_for_its_own_duration(first_step):
    opt = build_optimization(
        {"set_use_battery": True, "set_nodischarge_to_grid": False},
        {
            "battery_discharge_power_max": 0,
            "battery_charge_power_max": 0,
            "battery_self_discharge_power": 600,
        },
    )
    # An empty battery that cannot charge cannot serve any drain, so the unserved
    # drain equals the requested drain: power times each step's own duration.
    res = solve(opt, first_step, load=[0] * 6, soc_init=0.0, soc_final=0.0)
    assert res["optim_status"].iloc[0] == "Optimal"
    unserved = opt.vars["battery_self_discharge_unserved"][0].value
    expected = 600 * res["step_duration_seconds"].to_numpy() / 3600
    np.testing.assert_allclose(unserved, expected, atol=1e-4)
    # Nothing was served, so the reported SOC stays at zero: the reconstruction weights
    # the requested drain by the same step durations as the model.
    np.testing.assert_allclose(res["SOC_opt"], 0.0, atol=1e-8)


def test_on_state_overhead_is_metered_but_not_counted_toward_the_target(first_step):
    def run(overhead):
        opt = build_optimization(
            {
                "number_of_deferrable_loads": 1,
                "nominal_power_of_deferrable_loads": [3000],
                "minimum_power_of_deferrable_loads": [1000],
                "overhead_power_of_deferrable_loads": [overhead],
                "treat_deferrable_load_as_semi_cont": [False],
                "set_deferrable_load_single_constant": [False],
                "set_deferrable_startup_penalty": [0],
                "operating_hours_of_each_deferrable_load": [3 / 60],
                "start_timesteps_of_each_deferrable_load": [0],
                "end_timesteps_of_each_deferrable_load": [1],
            }
        )
        res = solve(opt, first_step, load=[0] * 6)
        assert res["optim_status"].iloc[0] == "Optimal"
        hours = res["step_duration_seconds"].to_numpy() / 3600
        power = res["P_deferrable0"].to_numpy()
        return np.dot(power, hours), np.dot(power - overhead * (power > 1e-6), hours)

    # The target is the useful energy: (nominal - overhead) for the requested time.
    metered, useful = run(300)
    assert useful == pytest.approx((3000 - 300) * 3 / 60, abs=1e-3)
    assert metered == pytest.approx(useful + 300 * 4 / 60, abs=1e-3)


def test_time_out_without_incumbent_is_not_a_plan(first_step):
    """A shortened solve is kept out of the relaxed retry, but a time-out without a
    feasible incumbent (HiGHS: user_limit, value 0.0, every variable 0) must not be
    promoted to 'Optimal (Incumbent)' and published as an all-zero plan."""
    opt = build_optimization(
        {
            "number_of_deferrable_loads": 1,
            "nominal_power_of_deferrable_loads": [3000],
            "treat_deferrable_load_as_semi_cont": [True],
            "set_deferrable_load_single_constant": [False],
            "set_deferrable_startup_penalty": [0],
            "operating_hours_of_each_deferrable_load": [4 / 60],
            "start_timesteps_of_each_deferrable_load": [0],
            "end_timesteps_of_each_deferrable_load": [0],
            "lp_solver_timeout": 1e-6,
        }
    )
    res = solve(opt, first_step, elapsed=0)
    assert opt.optim_status == "User_Limit"
    assert "P_grid" not in res.columns
