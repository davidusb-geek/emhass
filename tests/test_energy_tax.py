import cvxpy as cp
import numpy as np
import pandas as pd
import pytest

from emhass import energy_tax
from emhass.utils import RuntimeParamError


def test_measured_baseline_and_daily_reset():
    index = pd.date_range("2027-01-05 23:30", periods=4, freq="15min", tz="Europe/Amsterdam")
    config = {
        "period": "day",
        "rate_eur_per_kwh": 0.1,
        "loss_factor": 1.1,
        "window_start": "2027-01-05T00:00:00+01:00",
        "measured_through": index[0].isoformat(),
        "measured_charge_kwh": 2,
        "measured_export_kwh": 1,
        "quality": "complete",
    }
    settlement = energy_tax.windows(config, index, "Europe/Amsterdam", pd.Timedelta(minutes=15))
    # First day: discharge while exporting, then direct PV export.
    # Next day: discharge while exporting, then PV charging. No import to match.
    flows = tuple(
        map(np.array, ([0, 0, 0, 0], [4000, 4000, 4000, 0], [0, 0, 0, 4000], [4000, 0, 4000, 0]))
    )
    constraints = []
    objective = energy_tax.objective(settlement, *flows, constraints)
    problem = cp.Problem(cp.Maximize(objective), constraints)
    assert not problem.is_mixed_integer()
    assert problem.solve(solver=cp.HIGHS) == pytest.approx(0.09)
    results = energy_tax.results(settlement, *flows)
    assert results["energy_tax_linked_export_kwh"] == pytest.approx([1, 0, 1, 0])
    assert results["energy_tax_refund_eur"] == pytest.approx([0.09, 0, 0, 0])
    step = pd.Timedelta(minutes=15)
    later_start = index[1:]
    with pytest.raises(RuntimeParamError, match="forecast start"):
        energy_tax.windows(config, later_start, "Europe/Amsterdam", step)
    index_with_gap = index.delete(1)
    with pytest.raises(RuntimeParamError, match="complete steps"):
        energy_tax.windows(config, index_with_gap, "Europe/Amsterdam", step)


@pytest.mark.parametrize(
    ("start", "steps", "expected"),
    [
        ("2027-01-31 23:30", 4, [2, 2]),
        ("2027-10-31 00:00", 104, [100, 4]),
    ],
)
def test_month_window_uses_local_midnight(start, steps, expected):
    index = pd.date_range(start, periods=steps, freq="15min", tz="Europe/Amsterdam")
    config = {
        "period": "month",
        "rate_eur_per_kwh": 0.1,
        "loss_factor": 1,
        "window_start": index[0].normalize().replace(day=1).isoformat(),
        "measured_through": index[0].isoformat(),
        "measured_charge_kwh": 0,
        "measured_export_kwh": 0,
        "quality": "complete",
    }
    _, _, _, groups = energy_tax.windows(
        config, index, "Europe/Amsterdam", pd.Timedelta(minutes=15)
    )
    assert [group.stop - group.start for group, *_ in groups] == expected


@pytest.mark.parametrize(("factor", "expected"), [(1.0, 0.075), (1.1, 0.0825)])
def test_quarter_overlap_excludes_unmatched_flows(factor, expected):
    # Grid to home, PV to grid, PV to battery, battery to home, mixed grid charge,
    # then mixed PV and battery export. Exactly 1 kWh charge and 0.75 kWh export match.
    flows = tuple(
        map(
            np.array,
            (
                [2400, 0, 0, 0, 4800, 0],
                [0, 3600, 0, 0, 0, 4400],
                [0, 0, 3200, 0, 4000, 0],
                [0, 0, 0, 2400, 0, 3000],
            ),
        )
    )
    settlement = (0.1, factor, 0.25 / 1000, [(slice(0, 6), 0.0, 0.0)])
    constraints = []
    objective = energy_tax.objective(settlement, *flows, constraints)
    problem = cp.Problem(cp.Maximize(objective), constraints)
    assert problem.solve(solver=cp.HIGHS) == pytest.approx(expected)
    results = energy_tax.results(settlement, *flows)
    assert results["energy_tax_linked_charge_kwh"] == pytest.approx([0, 0, 0, 0, 1, 0])
    assert results["energy_tax_linked_export_kwh"] == pytest.approx([0, 0, 0, 0, 0, 0.75])
    assert results["energy_tax_refund_eur"] == pytest.approx([0, 0, 0, 0, 0, expected])


def test_hourly_charge_carries_across_days_within_a_month():
    index = pd.date_range("2027-01-05 23:00", periods=2, freq="h", tz="UTC")
    config = {
        "rate_eur_per_kwh": 0.12,
        "loss_factor": 1.0,
        "measured_through": index[0].isoformat(),
        "measured_charge_kwh": 0.0,
        "measured_export_kwh": 0.0,
        "quality": "complete",
    }
    charge = np.array([1000, 0])
    discharge = np.array([0, 1000])
    for period, window_start, expected in [
        ("day", "2027-01-05T00:00:00Z", 0.0),
        ("month", "2027-01-01T00:00:00Z", 0.12),
    ]:
        tax = {**config, "period": period, "window_start": window_start}
        settlement = energy_tax.windows(tax, index, "UTC", pd.Timedelta(hours=1))
        result = energy_tax.results(settlement, charge, discharge, charge, discharge)
        assert result["energy_tax_linked_charge_kwh"] == pytest.approx([1.0, 0.0])
        assert result["energy_tax_refund_eur"] == pytest.approx([0.0, expected])


@pytest.mark.parametrize(
    ("start", "error"),
    [
        ("2027-01-31 22:30", "complete opening balance steps"),
        ("2027-01-31 23:30", "cross settlement boundaries"),
    ],
)
def test_hourly_grid_rejects_partial_settlement_steps(start, error):
    index = pd.date_range(start, periods=1, freq="h", tz="UTC")
    config = {
        "period": "month",
        "rate_eur_per_kwh": 0.12,
        "loss_factor": 1.0,
        "window_start": "2027-01-01T00:00:00Z",
        "measured_through": index[0].isoformat(),
        "measured_charge_kwh": 0.0,
        "measured_export_kwh": 0.0,
        "quality": "complete",
    }
    with pytest.raises(RuntimeParamError, match=error):
        energy_tax.windows(config, index, "UTC", pd.Timedelta(hours=1))
