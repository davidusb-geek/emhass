"""Optional battery energy tax correction for forecast optimization."""

import math

import cvxpy as cp
import numpy as np
import pandas as pd

from emhass.utils import RuntimeParamError


def windows(config, index, time_zone, step):
    """Return slices with measured opening balances for each settlement window."""
    if not isinstance(config, dict):
        raise RuntimeParamError("energy_tax_correction must be an object or null")
    period = config.get("period")
    if period not in ("day", "month") or config.get("quality") != "complete":
        raise RuntimeParamError(
            "energy_tax_correction requires day/month and complete measurements"
        )

    def number(key, minimum):
        value = config.get(key)
        if type(value) not in (int, float) or not minimum <= value < math.inf:
            raise RuntimeParamError(f"energy_tax_correction: invalid {key}")
        return value

    rate = number("rate_eur_per_kwh", 0)
    factor = number("loss_factor", 1)
    opening_charge = number("measured_charge_kwh", 0)
    opening_export = number("measured_export_kwh", 0)
    if rate == 0:
        raise RuntimeParamError("energy_tax_correction requires a positive rate")

    if (
        step <= pd.Timedelta(0)
        or index.tz is None
        or not len(index)
        or not ((index[1:] - index[:-1]) == step).all()
    ):
        raise RuntimeParamError("energy_tax_correction requires contiguous, complete steps")

    frequency = "D" if period == "day" else "M"
    periods = index.tz_convert(time_zone).tz_localize(None).to_period(frequency)
    last_instants = index + step - pd.Timedelta(nanoseconds=1)
    end_periods = last_instants.tz_convert(time_zone).tz_localize(None).to_period(frequency)
    if not (periods == end_periods).all():
        raise RuntimeParamError("energy_tax_correction steps cannot cross settlement boundaries")
    _validate_opening_balance(
        config, index[0], periods[0].start_time, time_zone, step, opening_charge, opening_export
    )

    edges = [0, *(np.flatnonzero(periods[1:] != periods[:-1]) + 1), len(index)]
    groups = [
        (
            slice(start, end),
            opening_charge if start == 0 else 0,
            opening_export if start == 0 else 0,
        )
        for start, end in zip(edges[:-1], edges[1:], strict=True)
    ]
    return rate, factor, step.total_seconds() / 3_600_000, groups


def _validate_opening_balance(
    config, forecast_start, period_start, time_zone, step, opening_charge, opening_export
):
    """Check that the measured balance covers complete steps up to the forecast."""
    try:
        as_of = pd.Timestamp(config.get("measured_through"))
        window_start = pd.Timestamp(config.get("window_start"))
    except (TypeError, ValueError):
        raise RuntimeParamError("energy_tax_correction requires valid timestamps") from None
    if (
        as_of != forecast_start
        or window_start.tzinfo is None
        or window_start.tz_convert(time_zone).tz_localize(None) != period_start
    ):
        raise RuntimeParamError(
            "energy_tax_correction opening balance must match the forecast start"
        )
    if (as_of - window_start) % step:
        raise RuntimeParamError("energy_tax_correction requires complete opening balance steps")
    if window_start == as_of and (opening_charge or opening_export):
        raise RuntimeParamError("energy_tax_correction requires zero balances at a new window")


def objective(settlement, grid_import, grid_export, charge, discharge, constraints):
    """Add the hypograph of the nested minima using only continuous variables."""
    rate, factor, watts_to_kwh, groups = settlement
    linked_charge = cp.Variable(grid_import.shape, nonneg=True, name="tax_linked_charge")
    linked_export = cp.Variable(grid_import.shape, nonneg=True, name="tax_linked_export")
    constraints.extend(
        [
            linked_charge <= watts_to_kwh * grid_import,
            linked_charge <= watts_to_kwh * charge,
            linked_export <= watts_to_kwh * grid_export,
            linked_export <= watts_to_kwh * discharge,
        ]
    )
    extra = cp.Variable(len(groups), nonneg=True, name="tax_extra_kwh")
    for k, (steps, opening_charge, opening_export) in enumerate(groups):
        baseline = min(opening_charge, factor * opening_export)
        constraints += [
            extra[k] <= opening_charge - baseline + cp.sum(linked_charge[steps]),
            extra[k] <= factor * opening_export - baseline + factor * cp.sum(linked_export[steps]),
        ]
    return rate * cp.sum(extra)


def results(settlement, grid_import, grid_export, charge, discharge):
    """Report forecast increments from physical flows, even if LP auxiliaries tie."""
    rate, factor, watts_to_kwh, groups = settlement
    linked_charge = np.maximum(0, np.minimum(grid_import, charge)) * watts_to_kwh
    linked_export = np.maximum(0, np.minimum(grid_export, discharge)) * watts_to_kwh
    refund = np.zeros(len(linked_charge))
    for steps, opening_charge, opening_export in groups:
        cumulative = np.minimum(
            opening_charge + np.cumsum(linked_charge[steps]),
            factor * (opening_export + np.cumsum(linked_export[steps])),
        )
        baseline = min(opening_charge, factor * opening_export)
        refund[steps] = rate * np.diff(cumulative, prepend=baseline)
    return {
        "energy_tax_linked_charge_kwh": linked_charge,
        "energy_tax_linked_export_kwh": linked_export,
        "energy_tax_refund_eur": refund,
    }
