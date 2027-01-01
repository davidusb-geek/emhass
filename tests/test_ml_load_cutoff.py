"""Hybrid load forecast for the optimizer, including DST and partial horizons."""

import asyncio
import logging
from unittest.mock import AsyncMock, Mock

import pandas as pd
import pytest

from emhass.forecast import Forecast


def forecast(tmp_path, start, step, count, cutoff):
    fc = Forecast.__new__(Forecast)
    fc.emhass_conf = {"data_path": tmp_path}
    fc.logger = logging.getLogger(__name__)
    fc.optim_conf = {} if cutoff is None else {"mlforecaster_cutoff_hours": cutoff}
    fc.freq = pd.Timedelta(minutes=step)
    fc.forecast_dates = pd.date_range(start, periods=count, freq=fc.freq, tz="Europe/Warsaw")
    history = pd.DataFrame(
        {"load": range(1, 289)},
        index=pd.date_range(end=fc.forecast_dates[0] - fc.freq, periods=288, freq=fc.freq),
    )
    fc._prepare_hass_load_data = AsyncMock(return_value=history)
    fc._load_mlf_model = AsyncMock(return_value=object())
    fc._mlf_required_history_days = Mock(return_value=3)
    ml = pd.DataFrame({"yhat": 500.0}, index=fc.forecast_dates)
    fc._get_load_forecast_ml = AsyncMock(return_value=ml)
    return fc, history


@pytest.mark.parametrize(
    ("start", "step", "count", "cutoff", "split"),
    [
        ("2026-01-10", 15, 192, 24, 96),
        ("2026-03-28 12:00", 30, 94, 24, 48),
        ("2026-10-24 12:00", 30, 98, 24, 48),
        ("2026-01-10", 45, 16, 2, 3),
    ],
)
def test_elapsed_cutoff(tmp_path, start, step, count, cutoff, split):
    fc, history = forecast(tmp_path, start, step, count, cutoff)
    naive = fc._get_load_forecast_naive(history)["yhat"]
    result = asyncio.run(fc.get_load_forecast(method="mlforecaster"))
    assert result.attrs["ml_steps"] == split
    assert result.index.equals(fc.forecast_dates)
    assert (result.iloc[:split] == 500).all()
    pd.testing.assert_series_equal(result.iloc[split:], naive.iloc[split:], check_names=False)
    fc._prepare_hass_load_data.assert_awaited_once()


@pytest.mark.parametrize("cutoff", [None, 0, 24, 48])
def test_no_naive_when_disabled_or_outside_horizon(tmp_path, cutoff):
    fc, _ = forecast(tmp_path, "2026-01-10", 15, 96, cutoff)
    fc._get_load_forecast_naive = Mock(side_effect=AssertionError)
    result = asyncio.run(fc.get_load_forecast(method="mlforecaster"))
    assert "ml_steps" not in result.attrs
    assert (result == 500).all()


@pytest.mark.parametrize("cutoff", [-1, True, 2.5, "24", 138241])
def test_invalid_cutoff(tmp_path, cutoff):
    fc, _ = forecast(tmp_path, "2026-01-10", 15, 192, cutoff)
    assert asyncio.run(fc.get_load_forecast(method="mlforecaster")) is False
