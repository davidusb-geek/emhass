#!/usr/bin/env python
"""Tests for battery_active_power_loss: a fixed loss while a battery charges or discharges.

A hybrid inverter's battery stage (DC/DC converter, BMS) draws a roughly constant
power whenever the battery charges or discharges, independent of the power. On a
net-DC inverter curve that step cannot be told apart from PV-only operation, so it
is modelled on its own binary per battery and timestep instead. Default 0 = off,
with the problem graph unchanged.

Reuses the self-contained builder of test_inverter_power_curves.py.
"""

import numpy as np
import pandas as pd
import pytest

from emhass.command_line import OptimizationCache
from emhass.coordinator.backend import unsupported
from tests.test_inverter_power_curves import (
    AC_DC,
    CHEAP_THEN_DEAR,
    DC_AC,
    _build_params,
    _frame,
    _solve,
    _structure,
    build_optimization,
    dc_of_ac,
)

LOSS = "battery_active_power_loss"
COLUMNS = ["P_hybrid_inverter", "P_batt", "P_grid", "SOC_opt"]


# ---- default off ------------------------------------------------------------ #


def test_default_is_zero_in_build_params():
    assert _build_params({})["plant_conf"][LOSS] == 0


@pytest.mark.parametrize("off", [{}, {LOSS: 0}, {LOSS: 0.0}, {LOSS: None}])
def test_off_leaves_the_problem_unchanged(off):
    base_opt, base_res = _solve({})
    opt, res = _solve(off)
    assert "batt_active" not in opt.vars
    assert _structure(opt) == _structure(base_opt)
    np.testing.assert_array_equal(res[COLUMNS].to_numpy(), base_res[COLUMNS].to_numpy())


# ---- structure ---------------------------------------------------------------- #


def test_one_binary_per_battery_and_timestep():
    opt, _ = _solve({LOSS: 140})
    (active,) = opt.vars["batt_active"]
    assert active.attributes["boolean"]
    assert active.size == opt.num_timesteps


def test_a_battery_without_loss_gets_no_binary():
    opt, _ = _solve({LOSS: [140, 0]}, n_batt=2)
    first, second = opt.vars["batt_active"]
    assert first is not None
    assert first.name() == "batt_active_0"
    assert second is None


# ---- physics -------------------------------------------------------------------- #


def test_loss_is_paid_on_the_dc_bus_exactly_while_the_battery_moves():
    """No PV and lossless conversion: the inverter's AC power is the battery power
    minus the loss in every step the battery moves, and exactly the battery power
    (zero) when it idles."""
    loss = 140.0
    opt, res = _solve({LOSS: loss})
    batt = res["P_batt"].to_numpy()
    hybrid = res["P_hybrid_inverter"].to_numpy()
    active = np.round(opt.vars["batt_active"][0].value)
    moving = np.abs(batt) > 1.0
    assert moving.any(), "scenario must use the battery"
    assert (~moving).any(), "scenario must also idle"
    # moving implies active (big-M); idle never pays (positive prices)
    assert np.all(active[moving] == 1)
    assert np.all(active[~moving] == 0)
    np.testing.assert_allclose(hybrid, batt - loss * active, atol=1.0)


def test_curves_apply_to_the_dc_power_after_the_loss():
    """No PV: the curves convert the battery power less the loss, in both directions."""
    loss = 140.0
    curve = [[1000, 0.9], [5000, 0.95]]
    _, res = _solve({LOSS: loss, AC_DC: curve, DC_AC: curve})
    batt = res["P_batt"].to_numpy()
    hybrid = res["P_hybrid_inverter"].to_numpy()
    charging, discharging = batt < -1.0, batt > 1.0
    assert charging.any()
    assert discharging.any()
    np.testing.assert_allclose(
        -batt[charging] + loss, dc_of_ac(curve, -hybrid[charging], "ac_dc"), atol=2.0
    )
    np.testing.assert_allclose(
        batt[discharging] - loss, dc_of_ac(curve, hybrid[discharging], "dc_ac"), atol=2.0
    )


@pytest.mark.parametrize("hybrid", [True, False])
@pytest.mark.parametrize("price", [-0.05, 0.0])
@pytest.mark.parametrize("discharge_max", [5000, 0])
def test_an_idle_battery_does_not_pay_the_loss(hybrid, price, discharge_max):
    """Paid (or free) to consume, with a battery too small to be busy all day: the
    loss may not be used as a load while the battery idles."""
    plant = {
        LOSS: 140,
        "inverter_is_hybrid": hybrid,
        "battery_discharge_power_max": discharge_max,
        "battery_minimum_state_of_charge": 0.59,
        "battery_maximum_state_of_charge": 0.61,
    }
    frame = _frame([price] * 8, export_price=price)
    opt, res = _solve(plant, frame=frame, soc_init=0.6, soc_final=0.6)
    active = np.round(opt.vars["batt_active"][0].value)
    np.testing.assert_array_equal(active == 1, np.abs(res["P_batt"].to_numpy()) > 0.5)


@pytest.mark.parametrize("scalar", [True, False])
def test_an_inefficient_inverter_does_not_make_the_loss_pay_off(scalar):
    """The loss takes more power from the AC side than it is itself. At 40% that is
    350 W for 140 W, which a negative price may not reward on an unavailable battery."""
    plant = {LOSS: 140}
    if scalar:
        plant["inverter_efficiency_ac_dc"] = 0.4
    else:
        plant[AC_DC] = [[350, 0.4], [5000, 0.95]]
    opt = build_optimization(plant)
    df_input, p_pv, p_load = _frame([-0.05] * 8, pv=0.0, load=0.0, export_price=-0.05)
    opt.perform_naive_mpc_optim(
        df_input, p_pv, p_load, len(df_input), soc_init=0.5, soc_final=0.5, battery_availability=0
    )
    assert opt.optim_status == "Optimal"
    np.testing.assert_allclose(opt.vars["batt_active"][0].value, 0.0, atol=1e-6)


def test_trickle_use_is_avoided_when_the_loss_outweighs_the_spread():
    """Covering a 300 W load from the battery for one dear step saves less than a
    large fixed loss costs: the battery stays idle with the loss and moves without."""
    frame = _frame([0.20] * 4 + [0.22] * 4, export_price=0.0)
    _, res_off = _solve({}, frame=frame)
    _, res_on = _solve({LOSS: 2000}, frame=frame)
    assert (np.abs(res_off["P_batt"].to_numpy()) > 1.0).any()
    np.testing.assert_allclose(res_on["P_batt"].to_numpy(), 0.0, atol=1.0)


def test_power_limit_parameters_still_bound_the_battery():
    _, res = _solve({LOSS: 140, "battery_charge_power_max": 1200})
    assert res["P_batt"].min() >= -1200 - 1.0


# ---- validation and topology ------------------------------------------------------ #


@pytest.mark.parametrize("bad", [-1, float("nan"), "140"])
def test_invalid_values_are_rejected(bad):
    opt = build_optimization({LOSS: bad})
    with pytest.raises(ValueError, match=LOSS):
        opt._battery_conf_as_lists()


def test_wrong_length_list_is_rejected():
    opt = build_optimization({LOSS: [140, 140, 140]}, n_batt=2)
    with pytest.raises(ValueError, match=LOSS):
        opt._battery_conf_as_lists()


def test_non_hybrid_inverter_pays_the_loss_on_the_ac_balance():
    """A non-hybrid battery's power is AC, so its loss comes out of the AC balance."""
    loss = 140.0
    opt, res = _solve({LOSS: loss, "inverter_is_hybrid": False})
    active = np.round(opt.vars["batt_active"][0].value)
    moving = np.abs(res["P_batt"].to_numpy()) > 1.0
    assert moving.any()
    assert (~moving).any()
    np.testing.assert_array_equal(active, moving)
    supply = res["P_PV"] + res["P_batt"] + res["P_grid"] - res["P_Load"]
    np.testing.assert_allclose(supply.to_numpy(), loss * active, atol=1.0)


def test_loss_invalidates_the_optimization_cache_key():
    rh = {"optimization_time_step": pd.to_timedelta(5, "minutes")}

    def key(**conf):
        params = _build_params({"inverter_is_hybrid": True, **conf})
        return OptimizationCache._compute_cache_key(
            params["optim_conf"], params["plant_conf"], "profit", rh
        )

    assert key() == key(**{LOSS: 0})
    assert key(**{LOSS: 140}) != key()
    assert key(**{LOSS: 140}) != key(**{LOSS: 150})


def test_cheap_then_dear_still_solves_with_two_batteries():
    opt, res = _solve({LOSS: 140}, n_batt=2, frame=_frame(CHEAP_THEN_DEAR))
    assert len(opt.vars["batt_active"]) == 2


@pytest.mark.parametrize("hybrid", [True, False])
def test_unreachable_soc_recovery_is_relaxed(hybrid):
    """Below soc_min, with less PV and grid power together than the loss, the battery cannot
    recover. The plan leaves it idle instead of being infeasible."""
    plant = {
        LOSS: 140,
        "inverter_is_hybrid": hybrid,
        "compute_curtailment": True,
        "maximum_power_from_grid": 60,
        "battery_nominal_energy_capacity": 1000,
        "battery_minimum_state_of_charge": 0.3,
    }
    frame = _frame([0.2] * 8, pv=50.0, load=0.0)
    _, res = _solve(
        plant, {"set_nocharge_from_grid": True}, frame=frame, soc_init=0.2, soc_final=0.3
    )
    np.testing.assert_allclose(res["P_batt"].to_numpy(), 0.0, atol=1.0)


@pytest.mark.parametrize("hybrid", [True, False])
@pytest.mark.parametrize("soc_init", [0.1, 0.98])
@pytest.mark.parametrize("limit", ["flat", "availability", "derating"])
def test_soc_recovers_when_the_power_limits_are_below_the_loss(hybrid, soc_init, limit):
    """A battery limited to 100 W still pays its 140 W loss, but it can run at that
    limit, so a start outside the SOC band is recovered instead of infeasible."""
    power = 100 if limit == "flat" else 500
    plant = {
        LOSS: 140,
        "inverter_is_hybrid": hybrid,
        "battery_charge_power_max": power,
        "battery_discharge_power_max": 100 if limit == "derating" else power,
        "battery_nominal_energy_capacity": 1000,
        "battery_minimum_state_of_charge": 0.2,
        "battery_maximum_state_of_charge": 0.9,
    }
    if limit == "derating":
        plant["battery_charge_power_derating"] = [[0.05, 0.2]]
    opt = build_optimization(plant)
    df_input, p_pv, p_load = _frame(CHEAP_THEN_DEAR)
    res = opt.perform_naive_mpc_optim(
        df_input,
        p_pv,
        p_load,
        len(df_input),
        soc_init=soc_init,
        soc_final=0.5,
        battery_availability=0.2 if limit == "availability" else None,
    )
    assert opt.optim_status == "Optimal"
    assert 0.2 - 1e-6 <= res["SOC_opt"].iloc[-1] <= 0.9 + 1e-6
    batt = np.abs(res["P_batt"].to_numpy())
    assert batt.max() > 50


def test_soc_recovers_with_a_ramp_smaller_than_the_loss():
    """A battery that may only change by 25 W per step still starts and recovers."""
    plant = {
        LOSS: 140,
        "battery_charge_power_max": 500,
        "battery_discharge_power_max": 500,
        "battery_nominal_energy_capacity": 1000,
        "battery_minimum_state_of_charge": 0.2,
        "battery_charge_efficiency": 1.0,
        "battery_discharge_efficiency": 1.0,
    }
    optim = {"set_battery_dynamic": True, "battery_dynamic_max": 0.1, "battery_dynamic_min": -0.1}
    opt = build_optimization(plant, optim)
    df_input, p_pv, p_load = _frame(CHEAP_THEN_DEAR)
    res = opt.perform_naive_mpc_optim(
        df_input,
        p_pv,
        p_load,
        len(df_input),
        soc_init=0.1,
        soc_final=0.2,
        battery_availability=[0] + [1] * (len(df_input) - 1),
    )
    assert opt.optim_status == "Optimal"
    assert res["SOC_opt"].iloc[-1] >= 0.2 - 1e-6


@pytest.mark.parametrize("hybrid", [True, False])
def test_battery_first_import_floor_counts_the_loss(hybrid):
    """The import that battery-first priority cannot avoid includes the active loss."""
    plant = {
        LOSS: 140,
        "inverter_is_hybrid": hybrid,
        "battery_discharge_power_max": 1000,
        "battery_discharge_efficiency": 1.0,
    }
    frame = _frame([0.2] * 8, pv=0.0, load=2000.0)
    opt, _ = _solve(
        plant, {"set_battery_first_priority": True}, frame=frame, soc_init=0.8, soc_final=0.5
    )
    np.testing.assert_allclose(opt.param_battery_first_import_floor.value, 1140.0)


@pytest.mark.parametrize(
    "loss, use_battery, declined",
    [
        (None, True, False),
        (0, True, False),
        ([0], True, False),
        (140, True, True),
        ([140], True, True),
        (140, False, False),
    ],
)
def test_the_coordinator_declines_a_loss(loss, use_battery, declined):
    """The coordinated backend does not model the loss, so the default solver plans.
    Without a battery the loss has no effect and the coordinator can plan."""
    reason = unsupported({"set_use_battery": use_battery}, {LOSS: loss}, "profit", {})
    assert (LOSS in reason) if declined else (reason is None)


# ---- several inverters ---------------------------------------------------------- #

MULTI_COST = [0.1, 0.1, 0.4, 0.4, 0.1, 0.1, 0.4, 0.4]


@pytest.mark.parametrize("losses", [[140, 0], [0, 300], [140, 300]])
def test_each_loss_hits_the_dc_balance_of_its_own_inverter(losses):
    """Two hybrid inverters with a battery each, lossless conversion: on inverter i,
    AC = PV_i + battery_i - loss_i in every step battery i moves."""
    from tests.test_multi_inverter_optimization import build_multi, col, solve

    opt = build_multi(battery_inverter_index=(0, 1), plant_overrides={LOSS: losses})
    res = solve(opt, pv=(200.0, 200.0), load=6000.0, cost=MULTI_COST, soc=0.5)
    binaries = opt.vars["batt_active"]
    assert [b is not None for b in binaries] == [loss > 0 for loss in losses]
    for i, loss in enumerate(losses):
        batt = col(res, f"P_batt_{i}")
        assert (np.abs(batt) > 1.0).any(), f"battery {i} must move"
        active = np.zeros_like(batt) if binaries[i] is None else np.round(binaries[i].value)
        if binaries[i] is not None:
            assert binaries[i].name() == f"batt_active_{i}"
            assert np.all(active[np.abs(batt) > 1.0] == 1)
        expected = col(res, f"P_PV_{i}") - col(res, f"P_PV_spill_{i}") + batt - loss * active
        np.testing.assert_allclose(col(res, f"P_hybrid_inverter_{i}"), expected, atol=1.0)


def test_a_battery_alone_on_its_inverter_can_discharge_less_than_its_loss():
    """Its 100 W does not cover the 140 W loss, so the inverter draws the rest from the
    AC side while the battery discharges into its SOC band."""
    from tests.test_multi_inverter_optimization import build_multi, col, solve

    plant = {
        LOSS: 140,
        "battery_charge_power_max": 100,
        "battery_discharge_power_max": 100,
        "battery_nominal_energy_capacity": 1000,
        "battery_maximum_state_of_charge": 0.9,
    }
    opt = build_multi(
        battery_inverter_index=(0,), pv_plant_inverter_index=(1,), plant_overrides=plant
    )
    res = solve(opt, pv=(200.0,), soc=0.98, final=0.9)
    assert res["SOC_opt"].iloc[-1] <= 0.9 + 1e-6
    moving = col(res, "P_batt") > 1.0
    assert moving.any()
    np.testing.assert_allclose(
        col(res, "P_hybrid_inverter_0")[moving], col(res, "P_batt")[moving] - 140, atol=1.0
    )


def test_multi_inverter_off_leaves_the_problem_unchanged():
    from tests.test_multi_inverter_optimization import build_multi, economic_objective, solve

    base = build_multi(battery_inverter_index=(0, 1))
    solve(base, pv=(200.0, 200.0), load=6000.0, cost=MULTI_COST, soc=0.5)
    off = build_multi(battery_inverter_index=(0, 1), plant_overrides={LOSS: [0, 0]})
    solve(off, pv=(200.0, 200.0), load=6000.0, cost=MULTI_COST, soc=0.5)
    assert "batt_active" not in off.vars
    assert len(off.prob.constraints) == len(base.prob.constraints)
    assert len(off.prob.variables()) == len(base.prob.variables())
    assert economic_objective(off) == pytest.approx(economic_objective(base), abs=1e-6)
