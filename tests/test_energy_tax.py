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
    settlement = energy_tax.windows(config, index, "Europe/Amsterdam", 0.25)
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
    with pytest.raises(RuntimeParamError, match="forecast start"):
        energy_tax.windows(config, index[1:], "Europe/Amsterdam", 0.25)
    with pytest.raises(RuntimeParamError, match="complete quarters"):
        energy_tax.windows(config, index.delete(1), "Europe/Amsterdam", 0.25)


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
    _, _, groups = energy_tax.windows(config, index, "Europe/Amsterdam", 0.25)
    assert [group.stop - group.start for group, *_ in groups] == expected
