"""Quarter-hour battery tax correction for the experimental replay."""

import math

import cvxpy as cp
import numpy as np
import pandas as pd

from emhass.utils import RuntimeParamError

QUARTER_HOURS = 0.25
W_TO_QUARTER_KWH = QUARTER_HOURS / 1000


def windows(config, index, time_zone, step_hours):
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

    quarter = pd.Timedelta(minutes=15)
    if (
        step_hours != QUARTER_HOURS
        or index.tz is None
        or not len(index)
        or not (index == index.tz_convert("UTC").floor("15min")).all()
        or not ((index[1:] - index[:-1]) == quarter).all()
    ):
        raise RuntimeParamError("energy_tax_correction requires contiguous, complete quarters")

    local = index.tz_convert(time_zone).tz_localize(None)
    periods = local.to_period("D" if period == "day" else "M")
    try:
        as_of = pd.Timestamp(config.get("measured_through"))
        window_start = pd.Timestamp(config.get("window_start"))
    except (TypeError, ValueError):
        raise RuntimeParamError("energy_tax_correction requires valid timestamps") from None
    if (
        as_of != index[0]
        or window_start.tzinfo is None
        or window_start.tz_convert(time_zone).tz_localize(None) != periods[0].start_time
    ):
        raise RuntimeParamError(
            "energy_tax_correction opening balance must match the forecast start"
        )
    if window_start == as_of and (opening_charge or opening_export):
        raise RuntimeParamError("energy_tax_correction requires zero balances at a new window")

    edges = [0, *(np.flatnonzero(periods[1:] != periods[:-1]) + 1), len(index)]
    groups = [
        (
            slice(start, end),
            opening_charge if start == 0 else 0,
            opening_export if start == 0 else 0,
        )
        for start, end in zip(edges[:-1], edges[1:], strict=True)
    ]
    return rate, factor, groups


def objective(settlement, grid_import, grid_export, charge, discharge, constraints):
    """Add the hypograph of the nested minima using only continuous variables."""
    rate, factor, groups = settlement
    linked_charge = cp.Variable(grid_import.shape, nonneg=True, name="tax_linked_charge")
    linked_export = cp.Variable(grid_import.shape, nonneg=True, name="tax_linked_export")
    constraints.extend(
        [
            linked_charge <= W_TO_QUARTER_KWH * grid_import,
            linked_charge <= W_TO_QUARTER_KWH * charge,
            linked_export <= W_TO_QUARTER_KWH * grid_export,
            linked_export <= W_TO_QUARTER_KWH * discharge,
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
    rate, factor, groups = settlement
    linked_charge = np.maximum(0, np.minimum(grid_import, charge)) * W_TO_QUARTER_KWH
    linked_export = np.maximum(0, np.minimum(grid_export, discharge)) * W_TO_QUARTER_KWH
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
