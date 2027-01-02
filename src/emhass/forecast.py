import asyncio
import bz2
import copy

# Exclusive advisory lock for the Solcast quota counter file, so concurrent
# EMHASS processes reserve provider-call budget atomically. POSIX uses
# fcntl.flock; Windows uses msvcrt.locking on a single deterministic byte at
# offset 0 (seek there before both lock and unlock). If neither primitive is
# available the acquire raises, so the caller fails the reservation closed
# rather than proceeding without atomicity.
try:
    import fcntl as _fcntl

    def _flock_acquire(f):
        _fcntl.flock(f, _fcntl.LOCK_EX)

    def _flock_release(f):
        _fcntl.flock(f, _fcntl.LOCK_UN)
except ImportError:
    try:
        import msvcrt as _msvcrt

        def _flock_acquire(f):
            f.seek(0)
            _msvcrt.locking(f.fileno(), _msvcrt.LK_LOCK, 1)

        def _flock_release(f):
            f.seek(0)
            _msvcrt.locking(f.fileno(), _msvcrt.LK_UNLCK, 1)
    except ImportError:  # no supported locking primitive: fail closed

        def _flock_acquire(f):
            raise OSError(
                "No file-locking primitive available (neither fcntl nor msvcrt); "
                "refusing a non-atomic Solcast quota reservation."
            )

        def _flock_release(f):
            pass


import logging
import math
import numbers
import os
import pickle as cPickle
import re
from datetime import datetime, timedelta
from typing import Literal
from urllib.parse import quote

import aiofiles
import aiohttp
import meteorjson as orjson
import numpy as np
import pandas as pd
import pytz
from pvlib.irradiance import disc
from pvlib.location import Location
from pvlib.modelchain import ModelChain
from pvlib.pvsystem import PVSystem
from pvlib.solarposition import get_solarposition
from pvlib.temperature import TEMPERATURE_MODEL_PARAMETERS
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

from emhass import state_files
from emhass.atomic_file import atomic_write
from emhass.machine_learning_forecaster import MLForecaster
from emhass.machine_learning_regressor import MLRegressor
from emhass.retrieve_hass import RetrieveHass
from emhass.utils import (
    LITERAL_SHORT_LIST_MAX_CHARS,
    RuntimeParamError,
    add_date_features,
    add_local_calendar_days,
    data_file_path,
    describe_invalid_forecast_value,
    get_days_list,
    get_forecast_start,
    literal_eval_bounded,
    private_temp_dir,
    pv_carrying_inverters,
    replace_file,
    set_df_index_freq,
    validate_num_inverters,
)

header_accept = "application/json"
# A run the default typical load forecast cannot be made for
TYPICAL_FORECAST_REFUSED = (
    "The typical load forecast has no value at every time step of this "
    "optimization_time_step; send load_power_forecast as a list, or use a step "
    "such as 20, 30 or 60 minutes"
)
# A cost or price forecast read from a list or a file over a grid of one time step
ONE_STEP_FORECAST_REFUSED = (
    "load_cost_forecast and prod_price_forecast, from a list or a file, need at least "
    "two time steps: delta_forecast_daily x 1440 / optimization_time_step must be 2 or more"
)
error_msg_list_not_long_enough = "Passed data from passed list is not long enough"
error_msg_method_not_valid = "Passed method is not valid"
error_msg_tariff_schedule_time_zone = (
    "tariff_schedule_time_zone is not a valid time zone identifier: %r"
)

# Per-request timeout (seconds) for the Open-Meteo HTTP fetch. Without an
# explicit timeout aiohttp's default is long, so a slow/hanging Open-Meteo
# response could stall the whole EMHASS optimisation cycle.
open_meteo_request_timeout = 12
# Retry policy for the Open-Meteo fetch. Retries are ONLY attempted on a cold
# start (no usable cache exists yet); when a cache is present a single attempt
# is made and any failure falls back to the cache immediately (no added delay).
open_meteo_max_attempts = 3
open_meteo_backoff_seconds = (1, 2, 4)

# A dry run calls no forecast service, so it never spends a provider's quota
# (Solcast's daily calls, solar.forecast's hourly ones), and it saves nothing, so
# a dry run that fetched would fetch again every time. It plans with what live
# runs saved, however old; with nothing saved it plans as if the service were down.
dry_run_no_saved_forecast = (
    "Dry run: no usable %s forecast has been saved, and a dry run calls no forecast "
    "service. Pass pv_power_forecast in the body, or let a live run save one first."
)

# Transport failures are retried. Solcast is only fetched after a cache miss
# (or an explicit refresh). HTTP status errors stay terminal: 402/429 is a
# quota response, and retrying it would spend more of the daily cap. Each
# retry reserves one extra call and is skipped when that reservation does not fit.
solcast_request_timeout = 12
solcast_max_attempts = 3
solcast_backoff_seconds = (1, 2, 4)

# Same timeout and backoff. A failed array is not published as a zero-PV plan.
forecast_solar_request_timeout = 12
forecast_solar_max_attempts = 3
forecast_solar_backoff_seconds = (1, 2, 4)
# Readings further apart than this are not interpolated (the free tier's resolution is 1 h).
forecast_solar_max_source_gap = pd.Timedelta(hours=1)

# Python 3.10 keeps asyncio.TimeoutError distinct from the builtin TimeoutError.
# aiohttp's total timeout raises the asyncio one, which is not a ClientError,
# so both have to be named or a timed-out request escapes the retry loop.
# 3.11+ aliases them; listing both is the same handler there.
forecast_transport_errors = (TimeoutError, asyncio.TimeoutError, aiohttp.ClientError)

# ``DataFrame.attrs`` key under which ``_get_weather_open_meteo`` keeps the native 15-minute
# weather beside the step-grid weather frame (see ``Forecast._build_pv_native_weather``).
PV_NATIVE_WEATHER_ATTR = "pv_native_weather"
# Marks a cached Open-Meteo weather frame interpolated by elapsed time (#1353). A frame cached by an
# earlier version lacks it and may hold values from the positional interpolation, so it is refetched.
OPEN_METEO_TIME_ALIGNED_ATTR = "open_meteo_time_aligned"

# Per-plant PV power (#1150). Solcast and solar.forecast store one extra column per plant
# next to the summed ``yhat`` of the cached frame (``yhat_plant0``, ``yhat_plant1``, ...), so
# the plants ride the shared weather cache. Only a frame with two or more plants carries them.
PV_PLANT_COLUMN_PREFIX = "yhat_plant"
_PV_PLANT_COLUMN = re.compile(re.escape(PV_PLANT_COLUMN_PREFIX) + r"\d+")

# A Solcast rooftop ID goes into the request URL path: letters, digits and dashes only.
_SOLCAST_ROOFTOP_ID_RE = re.compile(r"[A-Za-z0-9-]+")


def _is_pv_plant_column(name) -> bool:
    """Whether a weather-frame column is a per-plant PV column (``yhat_plant{j}``)."""
    return isinstance(name, str) and _PV_PLANT_COLUMN.fullmatch(name) is not None


def _describe_invalid_solar_forecast_kwp(kwp: list, n_planes: int) -> str | None:
    """Return why a per-plane ``solar_forecast_kwp`` list is unusable, or ``None`` if it is fine.

    The list needs exactly one finite, positive number per plane (``bool`` is not a number
    here). The message names the bad positions and what is wrong with them but never echoes
    a value, and lists at most the first five positions, so it stays short whatever was
    passed.
    """
    if len(kwp) != n_planes:
        return (
            f"solar_forecast_kwp has {len(kwp)} entries but pv_module_model has {n_planes}: "
            "give one kWp value per plane, or a single number for all planes"
        )
    problems = []
    for position, value in enumerate(kwp):
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            problems.append(f"entry {position} is a {type(value).__name__}")
            continue
        try:
            usable = math.isfinite(value) and value > 0
        except OverflowError:  # an integer too large for a float
            usable = False
        if not usable:
            problems.append(f"entry {position} is zero, negative or not finite")
    if not problems:
        return None
    shown = "; ".join(problems[:5])
    more = f" (and {len(problems) - 5} more)" if len(problems) > 5 else ""
    return f"solar_forecast_kwp needs a finite number above zero for every plane: {shown}{more}"


def _solcast_overlap_average(
    period_starts: pd.DatetimeIndex,
    period_ends: pd.DatetimeIndex,
    period_power: np.ndarray,
    target_starts: pd.DatetimeIndex,
    target_step: pd.Timedelta,
) -> np.ndarray:
    """Overlap-weighted resampling of Solcast period-average power.

    A Solcast row is the *average* power ``period_power[i]`` over the source
    interval ``[period_starts[i], period_ends[i])`` -- not an instantaneous
    sample at ``period_end``. Each optimisation interval is
    ``[t, t + target_step)`` for ``t`` in ``target_starts``. The value
    returned for that interval is::

        sum_i(period_power[i] * overlap_seconds(source_i, target)) / target_step_seconds

    i.e. the energy delivered by every overlapping *real* source interval,
    divided by the full target duration. Consequences:

    * a target wholly inside one source interval takes that interval's
      average exactly (finer or equal grid);
    * a target spanning several source intervals takes their
      duration-weighted mean, so no source interval is ever dropped (coarser
      or non-divisor grid, or a target that straddles a source boundary);
    * any portion of a target with no delivered source data contributes
      zero -- matching the "zero outside genuine provider coverage" contract
      -- and an internal missing period is never held across.

    Timestamps are compared as absolute instants, so a tz-aware UTC source
    and a tz-aware local target grid line up correctly.
    """
    src_start = period_starts.to_numpy("datetime64[ns]")
    src_end = period_ends.to_numpy("datetime64[ns]")
    tgt_start = target_starts.to_numpy("datetime64[ns]")
    step = np.timedelta64(target_step).astype("timedelta64[ns]")
    tgt_end = tgt_start + step
    lo = np.maximum(src_start[:, None], tgt_start[None, :])
    hi = np.minimum(src_end[:, None], tgt_end[None, :])
    overlap = (hi - lo).astype("timedelta64[ns]").astype("float64")
    np.clip(overlap, 0.0, None, out=overlap)
    energy = period_power[:, None] * overlap
    return energy.sum(axis=0) / step.astype("float64")


class Forecast:
    r"""
    Generate weather, load and costs forecasts needed as inputs to the optimization.

    In EMHASS we have basically 4 forecasts to deal with:

    - PV power production forecast (internally based on the weather forecast and the
      characteristics of your PV plant). This is given in Watts.

    - Load power forecast: how much power your house will demand on the next 24h. This
      is given in Watts.

    - PV production selling price forecast: at what price are you selling your excess
      PV production on the next 24h. This is given in EUR/kWh.

    - Load cost forecast: the price of the energy from the grid on the next 24h. This
      is given in EUR/kWh.

    There are methods that are generalized to the 4 forecast needed. For all there
    forecasts it is possible to pass the data either as a passed list of values or by
    reading from a CSV file. With these methods it is then possible to use data from
    external forecast providers.

    Then there are the methods that are specific to each type of forecast and that
    proposed forecast treated and generated internally by this EMHASS forecast class.
    For the weather forecast a first method (`open-meteo`) uses a open-meteos API
    proposing detailed forecasts based on Lat/Lon locations.
    This method seems stable but as with any scrape method it will fail if any changes
    are made to the webpage API. Another method (`solcast`) is using the SolCast PV
    production forecast service. A final method (`solar.forecast`) is using another
    external service: Solar.Forecast, for which just the nominal PV peak installed
    power should be provided. Search the forecast section on the documentation for examples
    on how to implement these different methods.

    The `get_power_from_weather` method is proposed here to convert from irradiance
    data to electrical power. The PVLib module is used to model the PV plant.

    The specific methods for the load forecast are a first method (`naive`) that uses
    a naive approach, also called persistance. It simply assumes that the load at each
    time of day will be equal to the load observed at the same time of day on the most
    recent day where it is known (see `get_naive_load_forecast`). The `week_mean` method is the
    same with the mean of the last 7 days. Another method (`mlforecaster`)
    uses an internal custom forecasting model using machine learning. There is a section
    in the documentation explaining how to use this method.

    .. note:: This custom machine learning model is introduced from v0.4.0. EMHASS \
        proposed this new `mlforecaster` class with `fit`, `predict` and `tune` methods. \
        Only the `predict` method is used here to generate new forecasts, but it is \
        necessary to previously fit a forecaster model and it is a good idea to \
        optimize the model hyperparameters using the `tune` method. See the dedicated \
        section in the documentation for more help.

    For the PV production selling price and Load cost forecasts the privileged method
    is a direct read from a user provided list of values. The list should be passed
    as a runtime parameter during the `curl` to the EMHASS API.

    I reading from a CSV file, it should contain no header and the timestamped data
    should have the following format:
    2021-04-29 00:00:00+00:00,287.07
    2021-04-29 00:30:00+00:00,274.27
    2021-04-29 01:00:00+00:00,243.38
    ...

    The data columns in these files will correspond to the data in the units expected
    for each forecasting method.

    """

    # The PV power of each plant from the last ``get_power_from_weather`` call, before the mix
    # and the adjustment: one ``yhat_plant{j}`` column per plant, or None when the run has
    # fewer than two plant series. Reset at the start of every call. Solcast and solar.forecast
    # store each plant clipped at zero and the other methods as computed (a pvlib plant can be
    # a little below zero at night); ``split_pv_plants`` clips again, so the result is the same.
    pv_plant_raw: pd.DataFrame | None = None

    # Days averaged by the ``week_mean`` load forecast method: a whole week, so every day
    # of the week counts the same in the mean.
    WEEK_MEAN_DAYS = 7

    # Weather covariate columns that ``get_weather_covariates`` can supply to the mlforecaster
    # (via the ``mlforecaster_weather_features`` option). The keys are the Open-Meteo
    # ``minutely_15`` variable names; the values are the friendlier column names exposed to the
    # model. ``heating_degree``/``cooling_degree`` are derived from the temperature, see below.
    OPEN_METEO_COVARIATE_VARS = {
        "temperature_2m": "temp_air",
        "relative_humidity_2m": "relative_humidity",
        "cloud_cover": "cloud_cover",
        "wind_speed_10m": "wind_speed",
        "shortwave_radiation": "ghi",
        "direct_radiation": "direct_radiation",
        "diffuse_radiation": "diffuse_radiation",
        "precipitation": "precipitation",
    }
    # Covariates derived locally from the retrieved temperature (no extra API field needed).
    DERIVED_COVARIATES = ("heating_degree", "cooling_degree")
    # Comfort set-point (deg C) for the heating/cooling-degree transform. A lightweight,
    # forecastable thermal-demand signal that lets the model lift the forecast on cold/hot days.
    WEATHER_COVARIATE_COMFORT_TEMP_C = 18.0
    # Names accepted in ``mlforecaster_weather_features`` (friendly weather names + derived).
    SUPPORTED_WEATHER_COVARIATES = tuple(OPEN_METEO_COVARIATE_VARS.values()) + DERIVED_COVARIATES
    # Furthest the Open-Meteo forecast API reaches back (``past_days`` is accepted up to 93).
    # Older training history comes from its Historical Forecast API, which archives the same
    # forecast models, so the model is trained on the same kind of data it is later fed.
    OPEN_METEO_MAX_PAST_DAYS = 93

    def __init__(
        self,
        retrieve_hass_conf: dict,
        optim_conf: dict,
        plant_conf: dict,
        params: str,
        emhass_conf: dict,
        logger: logging.Logger,
        opt_time_delta: int | None = 24,
        get_data_from_file: bool | None = False,
    ) -> None:
        """
        Define constructor for the forecast class.

        :param retrieve_hass_conf: Dictionary containing the needed configuration
            data from the configuration file, specific to retrieve data from HASS
        :type retrieve_hass_conf: dict
        :param optim_conf: Dictionary containing the needed configuration
            data from the configuration file, specific for the optimization task
        :type optim_conf: dict
        :param plant_conf: Dictionary containing the needed configuration
            data from the configuration file, specific for the modeling of the PV plant
        :type plant_conf: dict
        :param params: Configuration parameters passed from data/options.json
        :type params: str
        :param emhass_conf: Dictionary containing the needed emhass paths
        :type emhass_conf: dict
        :param logger: The passed logger object
        :type logger: logging object
        :param opt_time_delta: The time delta in hours used to generate forecasts,
            a value of 24 will generate 24 hours of forecast data, defaults to 24
        :type opt_time_delta: int, optional
        :param get_data_from_file: Select if data should be retrieved from a
            previously saved pickle useful for testing or directly from connection to
            hass database
        :type get_data_from_file: bool, optional

        """
        self.retrieve_hass_conf = retrieve_hass_conf
        self.optim_conf = optim_conf
        self.plant_conf = plant_conf
        self.freq = self.retrieve_hass_conf["optimization_time_step"]
        # True once the PV forecast is the mean over each step (native 15-minute weather used)
        self._pv_forecast_is_step_mean = False
        # Optional PV quantile series (P10/P50/P90 + blend bias) captured for UI plots
        self.last_pv_quantiles: dict[str, object] = {}
        self.time_zone = self.retrieve_hass_conf["time_zone"]
        self.method_ts_round = self.retrieve_hass_conf["method_ts_round"]
        self.time_delta = pd.to_timedelta(opt_time_delta, "hours")
        self.var_pv = self.retrieve_hass_conf["sensor_power_photovoltaics"]
        self.var_pv_forecast = self.retrieve_hass_conf["sensor_power_photovoltaics_forecast"]
        self.var_load = self.retrieve_hass_conf["sensor_power_load_no_var_loads"]
        self.var_load_new = self.var_load + "_positive"
        self.lat = self.retrieve_hass_conf["Latitude"]
        self.lon = self.retrieve_hass_conf["Longitude"]
        self.emhass_conf = emhass_conf
        self.logger = logger
        self.get_data_from_file = get_data_from_file
        self.var_load_cost = "unit_load_cost"
        self.var_prod_price = "unit_prod_price"
        if (params is None) or (params == "null"):
            self.params = {}
        elif type(params) is dict:
            # Work on a copy of passed_data: the captured forecast_start is consumed below, and a
            # second Forecast built from the same dict must still see it (the runtime forecasts
            # are aligned to that grid), not silently recompute another one.
            self.params = {**params, "passed_data": dict(params.get("passed_data") or {})}
        else:
            self.params = orjson.loads(params)

        # The start is rounded once, on the UTC clock (see get_forecast_start). A range built
        # from an aligned start at a fixed freq is aligned by construction; rounding the
        # built index stamp-by-stamp instead lets round-half-to-even collapse neighbouring
        # stamps into duplicates whenever now() falls exactly on a half-interval boundary
        # (HH:15:00 / HH:45:00 at 30 min).
        now = pd.Timestamp.now(tz=self.time_zone)
        # A request that went through treat_runtimeparams carries the start it captured
        # ("forecast_start", ISO 8601 with offset); reuse it so the runtime forecasts and this
        # object share one grid. It is consumed here (single use), so a params dict that is
        # reused for another request cannot pin an old grid. A malformed value is ignored with a
        # warning. A well-formed one more than one step plus ten minutes from now is refused: the
        # runtime forecasts were aligned to that grid, so building another one would silently
        # shift them (fail closed instead of rebasing).
        if self.method_ts_round not in ("nearest", "first", "last"):
            self.logger.error("Wrong method_ts_round passed parameter")
            raise ValueError(
                f"method_ts_round must be 'nearest', 'first' or 'last', got {self.method_ts_round!r}"
            )
        captured_start = None
        frozen_start = (self.params.get("passed_data") or {}).pop("forecast_start", None)
        if frozen_start:
            try:
                parsed_start = pd.Timestamp(frozen_start).tz_convert(self.time_zone)
                if pd.isna(parsed_start):  # "NaT" parses without raising
                    raise ValueError("NaT")
                captured_start = parsed_start
            except (ValueError, TypeError):
                self.logger.warning("Ignoring malformed forecast_start %r", frozen_start)
            else:
                if abs(captured_start - now) > self.freq + pd.Timedelta(minutes=10):
                    raise ValueError(
                        f"forecast_start {frozen_start} is not from the current request (more than "
                        f"one step plus ten minutes from now, {now}); the runtime forecasts were "
                        "aligned to it, so the grid is not rebuilt"
                    )
        if captured_start is not None:
            self.start_forecast = captured_start
        else:
            self.start_forecast = get_forecast_start(
                now, self.freq, self.time_zone, self.method_ts_round
            )
        # check if weather_forecast_cache, if so get 2x the amount of forecast
        _delta_days = self.optim_conf["delta_forecast_daily"].days
        if self.optim_conf["delta_forecast_daily"] != pd.Timedelta(days=_delta_days):
            self.logger.warning(
                "delta_forecast_daily has sub-day components which are ignored; "
                "only the day component (%d) is used for the forecast horizon.",
                _delta_days,
            )
        if self.params["passed_data"].get("weather_forecast_cache", False):
            self.end_forecast = add_local_calendar_days(
                self.start_forecast, _delta_days * 2, self.time_zone
            )
        else:
            self.end_forecast = add_local_calendar_days(
                self.start_forecast, _delta_days, self.time_zone
            )
        self.forecast_dates = pd.date_range(
            start=self.start_forecast,
            end=self.end_forecast - self.freq,
            freq=self.freq,
            tz=self.time_zone,
        )
        if (
            params is not None
            and "prediction_horizon" in list(self.params["passed_data"].keys())
            and self.params["passed_data"]["prediction_horizon"] is not None
        ):
            self.forecast_dates = self.forecast_dates[
                0 : self.params["passed_data"]["prediction_horizon"]
            ]
        self.forecast_dates_tz = (
            self.forecast_dates.tz_localize(self.time_zone)
            if self.forecast_dates.tz is None
            else self.forecast_dates.tz_convert(self.time_zone)
        )

    @property
    def dry_run(self) -> bool:
        """Whether this is a dry run: it reads the weather caches and the
        adjusted-PV model as a live run does, and saves, refreshes or deletes
        none of them, so the next live run finds them as they were."""
        return (self.params.get("passed_data") or {}).get("dry_run", False) is True

    async def get_cached_open_meteo_forecast_json(
        self, max_age: int | None = 30, forecast_days: int = 3
    ) -> dict:
        r"""
        Get weather forecast json from Open-Meteo and cache it for re-use.
        The response json is cached in the local file system and returned
        on subsequent calls until it is older than max_age, at which point
        attempts will be made to replace it with a new version.
        The cached version will not be overwritten until a new version has
        been successfully fetched from Open-Meteo.
        In the event of connectivity issues, the cached version will continue
        to be returned until such time as a new version can be successfully
        fetched from Open-Meteo.
        If you want to force reload, pass max_age value of zero.

        :param max_age: The maximum age of the cached json file, in minutes,
            before it is discarded and a new version fetched from Open-Meteo.
            Defaults to 30 minutes.
        :type max_age: int, optional
        :param forecast_days: The number of days of forecast data required from Open-Meteo.
            One additional day is always fetched from Open-Meteo so there is an extra data in the cache.
            Defaults to 2 days (3 days fetched) to match the prior default.
        :type forecast_days: int, optional
        :return: The json containing the Open-Meteo forecast data
        :rtype: dict

        """

        # Ensure at least 3 weather forecast days (and 1 more than requested)
        if forecast_days is None:
            self.logger.debug("Open-Meteo forecast_days is missing so defaulting to 3 days")
            forecast_days = 3
        elif forecast_days < 3:
            self.logger.debug(
                "Open-Meteo forecast_days is low (%s) so defaulting to 3 days",
                forecast_days,
            )
            forecast_days = 3
        else:
            forecast_days = forecast_days + 1

        # The addition of -b.json file name suffix is because the time format
        # has changed, and it avoids any attempt to use the old format file.
        json_path = os.path.abspath(
            self.emhass_conf["data_path"] / "cached-open-meteo-forecast-b.json"
        )
        # The cached JSON file is always loaded, if it exists, as it is also a fallback
        # in case the REST API call to Open-Meteo fails - the cached JSON will continue to
        # be used until it can successfully fetch a new version from Open-Meteo.
        data = None
        use_cache = False
        if os.path.exists(json_path):
            delta = datetime.now() - datetime.fromtimestamp(os.path.getmtime(json_path))
            json_age = int(delta / timedelta(seconds=60))
            use_cache = json_age < max_age
            self.logger.info("Loading existing cached Open-Meteo JSON file: %s", json_path)
            async with aiofiles.open(json_path) as json_file:
                content = await json_file.read()
                data = orjson.loads(content)
            if use_cache:
                self.logger.info(
                    "The cached Open-Meteo JSON file is recent (age=%.0fm, max_age=%sm)",
                    json_age,
                    max_age,
                )
            else:
                self.logger.info(
                    "The cached Open-Meteo JSON file is old (age=%.0fm, max_age=%sm)",
                    json_age,
                    max_age,
                )

        if not use_cache and self.dry_run:
            if data is not None:
                self.logger.warning(
                    "Dry run: planning with the saved Open-Meteo forecast, %s minutes old, "
                    "where a live run would fetch a fresh one",
                    json_age,
                )
        elif not use_cache:
            self.logger.info("Fetching a new weather forecast from Open-Meteo")
            headers = {"User-Agent": "EMHASS", "Accept": header_accept}
            # Open-Meteo has returned non-existent time over DST transitions,
            # so we now return unix timestamps and convert to date/times locally
            # instead.
            url = (
                "https://api.open-meteo.com/v1/forecast?"
                + "latitude="
                + str(round(self.lat, 2))
                + "&longitude="
                + str(round(self.lon, 2))
                + "&minutely_15="
                + "temperature_2m,"
                + "relative_humidity_2m,"
                + "rain,"
                + "cloud_cover,"
                + "wind_speed_10m,"
                + "shortwave_radiation_instant,"
                + "diffuse_radiation_instant,"
                + "direct_normal_irradiance_instant"
                + "&forecast_days="
                + str(forecast_days)
                + "&timezone="
                + quote(str(self.time_zone), safe="")
                + "&timeformat=unixtime"
            )
            # Retry only on a cold start (no usable cache to fall back on). When a
            # cache already exists we keep a single attempt and fall back to it
            # immediately on failure, so the steady-state path adds no delay.
            has_cache = data is not None
            max_attempts = 1 if has_cache else open_meteo_max_attempts
            # A bounded per-request timeout so a slow/hanging Open-Meteo response
            # cannot stall the EMHASS optimisation cycle.
            timeout = aiohttp.ClientTimeout(total=open_meteo_request_timeout)
            for attempt in range(1, max_attempts + 1):
                try:
                    self.logger.debug("Fetching data from Open-Meteo using URL: %s", url)
                    async with aiohttp.ClientSession(timeout=timeout) as session:
                        async with session.get(url, headers=headers) as response:
                            self.logger.debug("Returned HTTP status code: %s", response.status)
                            response.raise_for_status()
                            data = await response.json()
                            self.logger.info(
                                "Saving response in Open-Meteo JSON cache file: %s",
                                json_path,
                            )
                            await replace_file(
                                json_path, orjson.dumps(data, option=orjson.OPT_INDENT_2).decode()
                            )
                    # Successful fetch; stop retrying.
                    break
                except (TimeoutError, aiohttp.ClientError):
                    self.logger.error(
                        "Failed to fetch weather forecast from Open-Meteo (attempt %s/%s)",
                        attempt,
                        max_attempts,
                        exc_info=True,
                    )
                    if attempt < max_attempts:
                        # Cold-start retry path only: back off, then try again.
                        backoff = open_meteo_backoff_seconds[
                            min(attempt - 1, len(open_meteo_backoff_seconds) - 1)
                        ]
                        self.logger.info(
                            "Retrying Open-Meteo fetch in %ss (no usable cache yet)",
                            backoff,
                        )
                        await asyncio.sleep(backoff)
                    elif has_cache:
                        self.logger.warning(
                            "Returning old cached data until next Open-Meteo attempt"
                        )

        return data

    async def _get_weather_open_meteo(
        self, w_forecast_cache_path: str, use_legacy_pvlib: bool, skip_cache: bool = False
    ) -> pd.DataFrame:
        """Helper to retrieve weather data from Open-Meteo or cache.

        ``skip_cache`` fetches without reading the weather cache. An unmarked
        cache remains on disk until a successful refresh replaces it atomically,
        so a concurrent request cannot lose a newer, valid cache.
        """
        if skip_cache or not os.path.isfile(w_forecast_cache_path):
            data_raw = await self.get_cached_open_meteo_forecast_json(
                self.optim_conf["open_meteo_cache_max_age"],
                self.optim_conf["delta_forecast_daily"].days,
            )
            if data_raw is None:
                if self.dry_run:
                    self.logger.warning(dry_run_no_saved_forecast, "Open-Meteo")
                    return None
                # Cold start: the request failed and there is no JSON cache to fall back to.
                raise ValueError("Open-Meteo returned no forecast data and no cache is available")
            data_15min = pd.DataFrame.from_dict(data_raw["minutely_15"])
            # Date/times in the Open-Meteo JSON are unix timestamps
            data_15min["time"] = pd.to_datetime(data_15min["time"], unit="s", utc=True)
            data_15min["time"] = data_15min["time"].dt.tz_convert(self.time_zone)
            data_15min.set_index("time", inplace=True)
            data_15min = data_15min.rename(
                columns={
                    "temperature_2m": "temp_air",
                    "relative_humidity_2m": "relative_humidity",
                    "rain": "precipitable_water",
                    "cloud_cover": "cloud_cover",
                    "wind_speed_10m": "wind_speed",
                    "shortwave_radiation_instant": "ghi",
                    "diffuse_radiation_instant": "dhi",
                    "direct_normal_irradiance_instant": "dni",
                }
            )
            if self.logger.isEnabledFor(logging.DEBUG) and not self.dry_run:
                self._debug_csv(data_15min, "debug-weather-forecast-open-meteo.csv")
            # Preserve native samples until interpolation is complete; direct reindexing
            # onto the optimisation grid would silently discard off-grid observations.
            combined_index = data_15min.index.union(self.forecast_dates)
            data = (
                data_15min.reindex(combined_index)
                .interpolate(method="time", axis=0, limit_direction="both")
                .reindex(self.forecast_dates)
            )
            # The index is already self.forecast_dates (aligned by construction);
            # re-rounding it in UTC would collapse grids that are not UTC-aligned.
            data = set_df_index_freq(data)
            # Convert mm to cm and clip minimum to 0.1 cm
            data["precipitable_water"] = (data["precipitable_water"] / 10).clip(lower=0.1)
            # The cache is shared by modern and legacy requests: it always holds the Open-Meteo
            # weather, whoever fetched it. The legacy irradiance is applied below, on the frame
            # that a legacy request gets back.
            native = self._build_pv_native_weather(data_15min)
            if native is not None:
                data.attrs[PV_NATIVE_WEATHER_ATTR] = native
            data.attrs[OPEN_METEO_TIME_ALIGNED_ATTR] = True
            if self._save_weather_cache():
                data = await self.set_cached_forecast_data(w_forecast_cache_path, data)
        else:
            data = await self.get_cached_forecast_data(w_forecast_cache_path)
            if data is not None and not data.attrs.get(OPEN_METEO_TIME_ALIGNED_ATTR):
                self.logger.warning(
                    "Open-Meteo weather cache was written before time-based interpolation; "
                    "rebuilding it from the Open-Meteo forecast."
                )
                # Preserve the file until a successful atomic replacement. Another request
                # could have installed a valid cache since this request read the old one.
                data = None
            if data is None:
                self.logger.info(
                    "Open-Meteo weather cache unavailable or outdated; fetching fresh forecast."
                )
                return await self._get_weather_open_meteo(
                    w_forecast_cache_path, use_legacy_pvlib, skip_cache=True
                )
        if use_legacy_pvlib:
            # The weather of a legacy request is the cloud-cover irradiance, evaluated at the step
            # start: no native weather (the cache carries it) and no Open-Meteo irradiance.
            data = data.drop(columns=["ghi", "dhi", "dni"])
            ghi_est = self.cloud_cover_to_irradiance(data["cloud_cover"])
            data["ghi"] = ghi_est["ghi"]
            data["dni"] = ghi_est["dni"]
            data["dhi"] = ghi_est["dhi"]
            data.attrs.pop(PV_NATIVE_WEATHER_ATTR, None)
        return data

    def _build_pv_native_weather(self, data_15min: pd.DataFrame) -> dict | None:
        """Open-Meteo weather on every 15-minute instant from the first step start to the end of
        the last step, for the step-average PV power of ``get_power_from_weather``.

        The result travels with the weather frame in ``DataFrame.attrs``, so it is pickled with
        the weather cache and a cached frame gives the same PV power as a freshly fetched one.
        It is plain lists (Unix seconds and floats): ``attrs`` values are compared by pandas
        when frames are concatenated, which a nested DataFrame would break, and an older
        EMHASS can still unpickle the cache.

        Returns None when the step is not a multiple of 15 minutes longer than 15, or when the
        frame lacks a 15-minute row, or has a null in a row, anywhere on the grid except a
        trailing run in the last step (the final endpoint), which leaves the PV power at the
        step-start values.
        """
        native_step = pd.Timedelta(minutes=15)
        step = pd.Timedelta(self.freq)
        if step <= native_step or step % native_step != pd.Timedelta(0):
            return None
        n_nodes = len(self.forecast_dates) * (step // native_step) + 1
        # Built on the UTC clock: a step that spans a DST change is still ``step`` of real time.
        nodes = pd.date_range(
            self.forecast_dates[0].tz_convert("UTC"), periods=n_nodes, freq=native_step
        ).tz_convert(self.time_zone)
        # Data may stop at the last step start (or anywhere inside the last step): the trailing
        # nodes of that step hold the last weather. A node missing anywhere else would be
        # invented by the interpolation below.
        present = nodes.isin(data_15min.index)
        last_step_start = len(nodes) - 1 - step // native_step
        if not present[: last_step_start + 1].all() or (
            not present.all() and present[np.argmin(present) :].any()
        ):
            return None
        native = data_15min.reindex(nodes)
        # A null cell in a row that exists is a missing sample like a missing row: only a
        # trailing run in the last step is held, a null anywhere else would be invented.
        tail = native.iloc[last_step_start + 1 :]
        if (
            native.iloc[: last_step_start + 1].isna().any().any()
            or (tail.isna().cummax() & tail.notna()).any().any()
        ):
            return None
        native = native.interpolate(method="linear", axis=0, limit=None, limit_direction="both")
        native["precipitable_water"] = (native["precipitable_water"] / 10).clip(lower=0.1)
        if native.isna().any().any():
            return None
        out = native.to_dict("list")
        out["time"] = [int(t.timestamp()) for t in native.index]
        return out

    def _pv_native_nodes(self, df_weather: pd.DataFrame, step: pd.Timedelta) -> pd.DataFrame | None:
        """The native 15-minute weather carried by ``df_weather`` on the instants that span its
        steps (one more node than ``len(df_weather) * step / 15 min``), or None when it is
        missing, the step is not a multiple of 15 minutes longer than 15, the frame index is
        timezone-naive, the frame is not an evenly spaced step grid, or the native weather is
        malformed, lacks a column of the frame or does not cover it."""
        stored = df_weather.attrs.get(PV_NATIVE_WEATHER_ATTR)
        native_step = pd.Timedelta(minutes=15)
        if not stored or step <= native_step or step % native_step != pd.Timedelta(0):
            return None
        starts = pd.DatetimeIndex(df_weather.index)
        if starts.tz is None:
            return None  # no instant to place the native nodes on: use the step-start values
        starts = starts.tz_convert("UTC")
        if len(starts) == 0 or not (starts[1:] - starts[:-1] == step).all():
            return None
        nodes = pd.date_range(
            starts[0], periods=len(starts) * (step // native_step) + 1, freq=native_step
        )
        # The attrs come out of a pickle that a caller or an older version may have written: a
        # schema that cannot be read is no native weather. Only the reading is guarded.
        try:
            frame = pd.DataFrame(stored)
            frame.index = pd.DatetimeIndex(pd.to_datetime(frame.pop("time"), unit="s", utc=True))
            frame = frame.astype(float).reindex(nodes)
        except (KeyError, TypeError, ValueError, OverflowError):
            return None
        if not set(df_weather.columns) <= set(frame.columns):
            return None
        return None if frame.isna().any().any() else frame

    def _pv_power_from_weather_frame(self, df_weather: pd.DataFrame) -> pd.Series:
        """pvlib AC power for ``df_weather``: the average over each optimisation step.

        The optimiser reads each value of the PV forecast as the mean power of its step, but
        the weather frame holds the irradiance at the step start. With a step longer than 15
        minutes that is a point sample, up to the whole sunrise or sunset ramp away from the
        step mean. When the native 15-minute weather is available, pvlib runs on every native
        instant and the power is averaged over each step with the trapezoidal rule. Otherwise
        (15-minute step, other weather source, a cache saved by an earlier version, or a frame
        that does not match the native grid) the power is evaluated on ``df_weather`` itself.

        The native weather is read from ``df_weather.attrs``, not from its columns. A caller
        that edits the columns of a frame carrying it (for example ``ghi`` or ``temp_air``)
        must clear the attribute with ``df_weather.attrs.clear()`` to have the edit used.
        """
        step = pd.Timedelta(self.freq)
        native = self._pv_native_nodes(df_weather, step)
        self._pv_forecast_is_step_mean = native is not None
        if native is None:
            if df_weather.attrs.get(PV_NATIVE_WEATHER_ATTR):
                self.logger.debug(
                    "The native Open-Meteo weather does not match the weather frame "
                    "(step, spacing or coverage); using the PV power at the step start."
                )
            return self._calculate_pvlib_power(df_weather)
        per_step = int(step // pd.Timedelta(minutes=15))
        weights = np.ones(per_step + 1)
        weights[[0, -1]] = 0.5

        def step_mean(values) -> np.ndarray:
            # A node below zero is the inverter's night consumption, not production: clip it
            # before averaging, as the step-start value was clipped before.
            windows = np.lib.stride_tricks.sliding_window_view(
                np.clip(np.asarray(values, dtype=float), 0.0, None), per_step + 1
            )[::per_step]
            return windows @ weights / per_step

        node_power = self._calculate_pvlib_power(native)
        p_pv_forecast = pd.Series(step_mean(node_power), index=df_weather.index)
        if self.pv_plant_raw is not None:
            self.pv_plant_raw = self._pv_plant_frame(
                [
                    pd.Series(step_mean(self.pv_plant_raw[col]), index=df_weather.index)
                    for col in self.pv_plant_raw.columns
                ]
            )
        return p_pv_forecast

    def _solcast_rate_limit_ok(self, required_calls: int = 1, max_calls: int = 8) -> bool:
        """Atomically reserve `required_calls` of Solcast provider-call budget.

        This is a reservation, not a count of calls actually transmitted: it
        may exceed the real number sent if a later roof in the same refresh
        fails first -- intentionally conservative to avoid a partial
        aggregate. Keyed by UTC date, since Solcast's quota is UTC-day based.
        Returns True (and reserves) if it fits under max_calls, else False.
        """
        today = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d")
        temp_dir = private_temp_dir(self.emhass_conf["data_path"])
        counter_path = os.path.join(temp_dir, f"emhass_solcast_calls_{today}.count")

        try:
            # We use a+ mode to read and write without truncating on open.
            with open(counter_path, "a+") as f:
                # Acquire exclusive lock
                _flock_acquire(f)
                f.seek(0)

                content = f.read().strip()
                count = int(content) if content else 0

                if count + required_calls > max_calls:
                    _flock_release(f)
                    return False

                # Write incremented count back
                f.seek(0)
                f.truncate()
                f.write(str(count + required_calls))
                f.flush()
                # Explicit close/unlock occurs via context manager exit, but we unlock explicitly
                _flock_release(f)
            return True
        except (OSError, ValueError) as e:
            self.logger.error(f"Failed to check or increment Solcast rate limit: {e}")
            return False

    async def _get_cached_forecast_or_none(self, w_forecast_cache_path: str) -> pd.DataFrame | None:
        """Return a usable cached forecast, or None when there is no cache file
        or it was discarded as stale/schema-incompatible (issue #932).

        Lets the rate-limited fetchers (solcast, solar.forecast) share one
        cache-recovery path: a non-None result is served directly, None means
        fall through to a fresh API fetch.
        """
        if not os.path.isfile(w_forecast_cache_path):
            return None
        return await self.get_cached_forecast_data(w_forecast_cache_path)

    def _parse_pv_quantile_bias(self) -> float:
        """Return the validated weather_forecast_pv_quantile_bias as a float in [0, 1].

        Coerce-then-validate so a quoted/templated value like "0.5" still works,
        while a bad type (bool, None, list) or NaN falls back to 0.0 with a visible
        warning rather than silently changing or disabling the forecast. Out-of-range
        numerics are clamped to [0, 1]. The default 0.0 keeps the central P50 forecast.
        """
        raw_bias = self.optim_conf.get("weather_forecast_pv_quantile_bias", 0.0)
        try:
            if isinstance(raw_bias, bool):
                raise TypeError
            bias = float(raw_bias)
            if np.isnan(bias):
                raise ValueError
        except (TypeError, ValueError):
            self.logger.warning(
                "weather_forecast_pv_quantile_bias=%r is not a valid number; using 0.0 (P50).",
                raw_bias,
            )
            bias = 0.0
        if bias < 0.0 or bias > 1.0:
            self.logger.warning(
                "weather_forecast_pv_quantile_bias=%s is outside [0, 1]; clamping to that range.",
                bias,
            )
            bias = max(0.0, min(1.0, bias))
        return bias

    @staticmethod
    def _parse_solcast_roof_ids(raw_rooftop_ids: str) -> list[str]:
        """Split ``solcast_rooftop_id`` into its rooftop IDs, in the order given.

        Separators are commas and whitespace; empty tokens are dropped. Plant ``j`` of a
        Solcast run is rooftop ``j`` of this list.
        """
        return [rid for rid in re.split(r"[,\s]+", raw_rooftop_ids.strip()) if rid]

    @staticmethod
    def _with_pv_plant_columns(total: pd.DataFrame, plant_series: list[pd.Series]) -> pd.DataFrame:
        """Add one ``yhat_plant{j}`` column per plant next to the summed ``yhat``.

        Only done for two or more plants, so a single-plant frame (and its cache) is exactly
        what it was before. Each plant is stored clipped at zero; ``yhat`` is not touched.
        """
        if len(plant_series) < 2:
            return total
        for j, series in enumerate(plant_series):
            total[f"{PV_PLANT_COLUMN_PREFIX}{j}"] = series.clip(lower=0).to_numpy()
        return total

    def _solcast_plant_count_agrees(self) -> bool:
        """With more than one inverter, check the Solcast plants against the plant settings.

        The rooftop count must equal the PV plant count (the length of ``pv_module_model``),
        and ``pv_plant_inverter_index`` needs one inverter number per plant. Always True with
        one inverter, and the rooftop count is skipped when there is no rooftop id to count
        (the fetch path reports that one). Logs one error when a check fails.
        """
        if validate_num_inverters(self.plant_conf) <= 1:
            return True
        models = self.plant_conf.get("pv_module_model")
        n_plants = len(models) if isinstance(models, list) else 1
        try:
            self._check_pv_plant_inverter_index(n_plants)
        except ValueError as exc:
            self.logger.error("%s", exc)
            return False
        raw_rooftop_ids = self.retrieve_hass_conf.get("solcast_rooftop_id")
        if not isinstance(raw_rooftop_ids, str):
            return True
        roof_ids = self._parse_solcast_roof_ids(raw_rooftop_ids)
        if not roof_ids or len(roof_ids) == n_plants:
            return True
        self.logger.error(
            "solcast_rooftop_id lists %d rooftops but pv_module_model has %d PV "
            "plants: with number_of_inverters above 1 each rooftop is one PV plant, "
            "matched by position, so the counts have to be equal",
            len(roof_ids),
            n_plants,
        )
        return False

    async def _get_weather_solcast(
        self, w_forecast_cache_path: str
    ) -> pd.DataFrame | Literal[False]:
        """Helper to retrieve weather data from Solcast or cache.

        Returns ``False`` for an HTTP error, when the daily cap is already full, or (above
        one inverter) when the rooftop count or ``pv_plant_inverter_index`` does not fit
        ``pv_module_model``. A timeout or connection error is raised after its retries.
        """
        # Above one inverter the rooftops are the PV plants, matched by position, so the
        # plant settings have to agree with them. Checked first, so a cached forecast cannot
        # skip it, and before any request or quota use.
        if not self._solcast_plant_count_agrees():
            return False
        # The explicit `weather-forecast-cache` action sets weather_forecast_cache
        # and is meant to refresh the cache from the Solcast API. Reading the cache
        # first here would return a stale-but-present cache early (for Solcast,
        # get_cached_forecast_data serves reindexed/zero-filled stale data instead
        # of returning None), so the refresh action would never fetch and the cache
        # would freeze permanently once it aged past its coverage window. Bypass the
        # cache read for that action so it always fetches fresh; normal cache_only
        # MPC runs still read the cache. The fetch stays quota-guarded by
        # _solcast_rate_limit_ok.
        force_refresh = self.params["passed_data"].get("weather_forecast_cache", False)
        cached_data = (
            None
            if force_refresh
            else await self._get_cached_forecast_or_none(w_forecast_cache_path)
        )
        if cached_data is not None:
            cached_provider = cached_data.attrs.get("emhass_weather_provider")
            if cached_provider is not None and cached_provider != "solcast":
                cached_data = None
        if cached_data is not None:
            cached_q = cached_data.attrs.get("emhass_pv_quantiles")
            if (
                isinstance(cached_q, dict)
                and cached_q.get("p50") is not None
                and cached_q.get("source", "solcast") == "solcast"
            ):
                q_timestamps = cached_q.get("timestamps")
                if q_timestamps:
                    q_index = pd.DatetimeIndex(pd.to_datetime(q_timestamps, utc=True))
                    if self.forecast_dates.tz is not None:
                        q_index = q_index.tz_convert(self.forecast_dates.tz)
                    else:
                        q_index = q_index.tz_localize(None)
                else:
                    q_index = self.forecast_dates
                stored_bias = cached_q.get("bias")
                reconstructed: dict[str, object] = {
                    "bias": stored_bias
                    if stored_bias is not None
                    else self._parse_pv_quantile_bias(),
                    "source": cached_q.get("source") or "solcast",
                }
                for q_key in ("p50", "p10", "p90"):
                    raw_vals = cached_q.get(q_key)
                    if raw_vals is not None and len(raw_vals) == len(q_index):
                        reconstructed[q_key] = pd.Series(
                            np.asarray(raw_vals, dtype=float), index=q_index
                        ).reindex(cached_data.index)
                    else:
                        reconstructed[q_key] = None
                self.last_pv_quantiles = reconstructed
            return cached_data
        if self.dry_run:
            self.logger.warning(dry_run_no_saved_forecast, "Solcast")
            return False
        # Incompatible/stale cache was discarded (issue #932); fall through
        # to fetch fresh data from the Solcast API (quota-guarded below).
        if self.params["passed_data"].get("weather_forecast_cache_only", False):
            self.logger.warning("Solcast cache file missing or deleted due to being out of date.")
            self.logger.warning(
                "Bypassing 'weather_forecast_cache_only' flag to fetch and cache a fresh forecast."
            )
            # Do NOT return False. We'll let execution continue below to fetch normally.
        if "solcast_api_key" not in self.retrieve_hass_conf:
            self.logger.error("The solcast_api_key parameter was not defined")
            return False
        if "solcast_rooftop_id" not in self.retrieve_hass_conf:
            self.logger.error("The solcast_rooftop_id parameter was not defined")
            return False
        # Determine the configured rooftop request count before any quota
        # reservation. Drop empty tokens so an empty / whitespace / separator-
        # only value does not reserve a bogus one-call budget or issue a
        # request against an empty rooftop ID.
        roof_ids = self._parse_solcast_roof_ids(self.retrieve_hass_conf["solcast_rooftop_id"])
        if not roof_ids:
            self.logger.error(
                "The solcast_rooftop_id parameter has no usable rooftop IDs "
                "(empty or separators only)"
            )
            return False
        # Each rooftop ID becomes part of the request URL path. Checked before
        # the quota is reserved, so a bad value never counts against the daily limit.
        if not all(_SOLCAST_ROOFTOP_ID_RE.fullmatch(rid) for rid in roof_ids):
            self.logger.error(
                "The solcast_rooftop_id parameter must list rooftop IDs of letters, "
                "digits and dashes only"
            )
            return False
        # Reserve budget for all configured roofs before any HTTP request, so
        # a reservation that doesn't fit never yields a partial aggregate.
        if not self._solcast_rate_limit_ok(required_calls=len(roof_ids)):
            self.logger.warning(
                "Solcast daily API call limit reached (safety cap). "
                "Skipping live API call to preserve quota."
            )
            return False
        headers = {
            "User-Agent": "EMHASS",
            "Authorization": "Bearer " + self.retrieve_hass_conf["solcast_api_key"],
            "Accept": header_accept,
        }
        days_solcast = int(len(self.forecast_dates) * self.freq.total_seconds() / 3600)
        total_data = pd.DataFrame()
        # Each rooftop's own series, in rooftop order, before the sum.
        roof_series = []
        p50_total: pd.Series | None = None
        p10_total: pd.Series | None = None
        p90_total: pd.Series | None = None
        any_roof_has_p10 = False
        any_roof_has_p90 = False

        # Conservative-bias blend factor, read once before the roof loop.
        # Default 0.0 = pure P50 (no-op). See _parse_pv_quantile_bias for the
        # coerce/validate/clamp policy.
        bias = self._parse_pv_quantile_bias()

        timeout = aiohttp.ClientTimeout(total=solcast_request_timeout)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            for roof_id in roof_ids:
                url = (
                    "https://api.solcast.com.au/rooftop_sites/"
                    f"{roof_id}/forecasts?hours={days_solcast}"
                )
                for attempt in range(1, solcast_max_attempts + 1):
                    try:
                        async with session.get(url, headers=headers) as response:
                            if int(response.status) == 200:
                                data = await response.json()
                            elif int(response.status) in [402, 429]:
                                self.logger.error(
                                    "Solcast error: May have exceeded your subscription limit."
                                )
                                return False
                            elif int(response.status) >= 400 or (
                                202 <= int(response.status) <= 299
                            ):
                                self.logger.error(
                                    "Solcast error: Issue with request, check API key and rooftop ID."
                                )
                                return False
                            if len(data["forecasts"]) == 0:
                                self.logger.error("No data retrieved from Solcast service.")
                                return False
                            # Each Solcast row is an *average* power over the interval
                            # [period_end - period, period_end); it is not an
                            # instantaneous sample at period_end. Map those source
                            # intervals onto the optimisation grid by overlap-weighted
                            # averaging (see _solcast_overlap_average) so source-period
                            # energy is preserved for any optimization_time_step -- finer,
                            # equal or coarser than the source period, and grids that are
                            # not an exact divisor of it -- without inventing
                            # interpolation ramps or holding a value across a gap.
                            solcast_period_ends = pd.DatetimeIndex(
                                [pd.Timestamp(elm["period_end"]) for elm in data["forecasts"]]
                            )
                            if solcast_period_ends.tz is None:
                                solcast_period_ends = solcast_period_ends.tz_localize("UTC")
                            solcast_period_ends = solcast_period_ends.tz_convert(
                                self.forecast_dates.tz
                            )
                            # Respect each row's own `period`; fall back to PT30M only for
                            # rows that omit it (the pre-existing compatibility default).
                            solcast_periods = pd.to_timedelta(
                                [elm.get("period") or "PT30M" for elm in data["forecasts"]]
                            )
                            solcast_period_starts = solcast_period_ends - solcast_periods
                            # Blend P50 with P10 according to weather_forecast_pv_quantile_bias.
                            # bias=0 (default) => pure P50 (no-op, identical to previous behaviour).
                            # bias=1 => pure P10 (conservative / low estimate).
                            # If pv_estimate10 is absent for an element, fall back to pv_estimate.
                            source_power = []
                            source_p50 = []
                            source_p10 = []
                            source_p90 = []
                            has_p10 = any(
                                elm.get("pv_estimate10") is not None for elm in data["forecasts"]
                            )
                            has_p90 = any(
                                elm.get("pv_estimate90") is not None for elm in data["forecasts"]
                            )
                            any_roof_has_p10 = any_roof_has_p10 or has_p10
                            any_roof_has_p90 = any_roof_has_p90 or has_p90
                            for elm in data["forecasts"]:
                                p50 = elm["pv_estimate"]
                                p10 = elm.get("pv_estimate10")
                                p90 = elm.get("pv_estimate90")
                                if bias > 0.0 and p10 is not None:
                                    est = bias * p10 + (1.0 - bias) * p50
                                else:
                                    est = p50
                                source_power.append(est * 1000)
                                source_p50.append(p50 * 1000)
                                source_p10.append((p50 if p10 is None else p10) * 1000)
                                source_p90.append((p50 if p90 is None else p90) * 1000)
                            yhat = _solcast_overlap_average(
                                solcast_period_starts,
                                solcast_period_ends,
                                np.asarray(source_power, dtype="float64"),
                                self.forecast_dates,
                                self.freq,
                            )
                            p50_yhat = pd.Series(
                                _solcast_overlap_average(
                                    solcast_period_starts,
                                    solcast_period_ends,
                                    np.asarray(source_p50, dtype="float64"),
                                    self.forecast_dates,
                                    self.freq,
                                ),
                                index=self.forecast_dates,
                            )
                            p50_total = p50_yhat if p50_total is None else (p50_total + p50_yhat)
                            p10_yhat = pd.Series(
                                _solcast_overlap_average(
                                    solcast_period_starts,
                                    solcast_period_ends,
                                    np.asarray(source_p10, dtype="float64"),
                                    self.forecast_dates,
                                    self.freq,
                                ),
                                index=self.forecast_dates,
                            )
                            p10_total = p10_yhat if p10_total is None else (p10_total + p10_yhat)
                            p90_yhat = pd.Series(
                                _solcast_overlap_average(
                                    solcast_period_starts,
                                    solcast_period_ends,
                                    np.asarray(source_p90, dtype="float64"),
                                    self.forecast_dates,
                                    self.freq,
                                ),
                                index=self.forecast_dates,
                            )
                            p90_total = p90_yhat if p90_total is None else (p90_total + p90_yhat)
                            data_tmp = pd.DataFrame({"yhat": yhat}, index=self.forecast_dates)
                        if len(total_data) == 0:
                            total_data = data_tmp.copy()
                        else:
                            total_data = total_data + data_tmp
                        roof_series.append(data_tmp["yhat"])
                        break
                    except aiohttp.ClientResponseError as exc:  # ContentTypeError is one
                        self.logger.error(
                            "Solcast returned a non-retryable response (HTTP %s)",
                            getattr(exc, "status", "?"),
                        )
                        return False
                    except forecast_transport_errors:
                        self.logger.error(
                            "Failed to fetch weather forecast from Solcast (attempt %s/%s)",
                            attempt,
                            solcast_max_attempts,
                            exc_info=True,
                        )
                        if attempt >= solcast_max_attempts:
                            return False
                        # The first attempt for every roof was reserved up front.
                        # A retry is another provider call and must fit under the cap.
                        # The failed attempt still propagates: a timeout is not a
                        # Solcast HTTP rejection.
                        if not self._solcast_rate_limit_ok(required_calls=1):
                            self.logger.warning(
                                "Solcast daily API call limit reached (safety cap). "
                                "Skipping retry to preserve quota."
                            )
                            return False
                        backoff = solcast_backoff_seconds[
                            min(attempt - 1, len(solcast_backoff_seconds) - 1)
                        ]
                        self.logger.info("Retrying Solcast fetch in %ss", backoff)
                        await asyncio.sleep(backoff)

        resolved_p10 = p10_total if any_roof_has_p10 else None
        resolved_p90 = p90_total if any_roof_has_p90 else None
        if p50_total is not None:
            self.last_pv_quantiles = {
                "p50": p50_total,
                "p10": resolved_p10,
                "p90": resolved_p90,
                "bias": bias,
                "source": "solcast",
            }
        data = self._with_pv_plant_columns(total_data, roof_series)
        data.attrs["emhass_weather_provider"] = "solcast"
        if p50_total is not None:
            data.attrs["emhass_pv_quantiles"] = {
                "timestamps": [str(ts) for ts in p50_total.index],
                "p50": p50_total.tolist(),
                "p10": resolved_p10.tolist() if resolved_p10 is not None else None,
                "p90": resolved_p90.tolist() if resolved_p90 is not None else None,
                "bias": bias,
                "source": "solcast",
            }
        if self._save_weather_cache() or self.params["passed_data"].get(
            "weather_forecast_cache_only", False
        ):
            data = await self.set_cached_forecast_data(w_forecast_cache_path, data)
        return data

    def _resample_solar_forecast(self, data: pd.DataFrame) -> pd.DataFrame:
        """Resample one forecast.solar array onto ``self.forecast_dates``.

        The provider's own timestamps are kept while interpolating. Reindexing straight
        onto the grid drops the off-grid 0 W sunrise/sunset readings that bracket each
        night, and interpolation then joins the evening and morning daylight values.
        Readings more than one hour apart (the free tier's resolution) are not bridged:
        the slots between them are 0 W, and a warning names them when a neighbouring
        reading is above zero, since that is a hole in the daytime data and not a night.
        """
        shared_instant = data.index.duplicated(keep="last")
        if shared_instant.any():
            self.logger.warning(
                "forecast.solar returned %d reading(s) at a local time that does not exist "
                "(daylight saving change) and shares an instant with another reading; "
                "keeping the last reading of each instant",
                int(shared_instant.sum()),
            )
        data = data[~shared_instant]
        combined = data.reindex(data.index.union(self.forecast_dates))
        source_times = combined.index.to_series().where(combined["yhat"].notna())
        source_gap = source_times.bfill() - source_times.ffill()
        bridged = source_gap <= forecast_solar_max_source_gap  # False outside the readings (NaT)
        long_gap = source_gap > forecast_solar_max_source_gap
        daytime_hole = long_gap & (
            (combined["yhat"].ffill() != 0) | (combined["yhat"].bfill() != 0)
        )
        hole_slots = daytime_hole.reindex(self.forecast_dates)
        if hole_slots.any():
            hole_dates = self.forecast_dates[hole_slots.to_numpy()]
            self.logger.warning(
                "forecast.solar has no reading for %d forecast step(s) (first: %s, last: %s) "
                "in a gap of more than one hour next to a non-zero reading; using 0 W PV for them",
                len(hole_dates),
                hole_dates[0],
                hole_dates[-1],
            )
        combined["yhat"] = combined["yhat"].interpolate(method="time").where(bridged, 0.0)
        return combined.reindex(self.forecast_dates)

    def _solar_forecast_kwp_per_plane(self) -> tuple[list | None, str | None]:
        """Read ``solar_forecast_kwp`` as one kWp value per plane, if it is a list.

        A scalar (or a missing setting) is not a list: it keeps its old meaning, the same kWp
        for every plane, and ``(None, None)`` comes back. A list may also arrive as text, as a
        rest_command template renders it; any other string goes into the URL unchanged, as
        before.

        :return: ``(per_plane_values, None)``, ``(None, None)`` for a scalar, or
            ``(None, fault)`` with a short diagnostic that never echoes the setting
        """
        setting = self.retrieve_hass_conf.get("solar_forecast_kwp")
        if isinstance(setting, str) and setting.strip().startswith("["):
            try:
                # Length first: a few hundred KiB of text is a structure of a hundred MB
                setting = literal_eval_bounded(setting.strip(), LITERAL_SHORT_LIST_MAX_CHARS)
            except ValueError:
                setting = None
            if not isinstance(setting, list):
                return None, (
                    "solar_forecast_kwp starts with [ but is not a list of numbers: "
                    "give one kWp value per plane, such as [3.5, 4], or a single number"
                )
        if not isinstance(setting, list):
            return None, None
        fault = _describe_invalid_solar_forecast_kwp(
            setting, len(self.plant_conf["pv_module_model"])
        )
        return (None, fault) if fault is not None else (setting, None)

    async def _get_weather_solar_forecast(
        self, w_forecast_cache_path: str
    ) -> pd.DataFrame | Literal[False]:
        """Helper to retrieve weather data from solar.forecast or cache.

        Returns ``False`` for a ``solar_forecast_kwp`` list that does not fit the planes (also
        when a cache file exists), in a dry run with no saved forecast, and for an HTTP error.
        """
        kwp_per_plane, kwp_fault = self._solar_forecast_kwp_per_plane()
        if kwp_fault is not None:
            self.logger.error(kwp_fault)
            return False
        cached_data = await self._get_cached_forecast_or_none(w_forecast_cache_path)
        if cached_data is not None:
            cached_provider = cached_data.attrs.get("emhass_weather_provider")
            if cached_provider is not None and cached_provider != "solar.forecast":
                cached_data = None
        if cached_data is not None:
            return cached_data
        if self.dry_run:
            self.logger.warning(dry_run_no_saved_forecast, "solar.forecast")
            return False
        # Incompatible/stale cache was discarded (issue #932); fall through
        # to fetch fresh data from the forecast.solar API.
        # Validation and Default Setup
        if "solar_forecast_kwp" not in self.retrieve_hass_conf:
            self.logger.warning(
                "The solar_forecast_kwp parameter was not defined, using dummy values for testing"
            )
            self.retrieve_hass_conf["solar_forecast_kwp"] = 5
        if self.retrieve_hass_conf["solar_forecast_kwp"] == 0:
            self.logger.warning(
                "The solar_forecast_kwp parameter is set to zero, setting to default 5"
            )
            self.retrieve_hass_conf["solar_forecast_kwp"] = 5
        if self.optim_conf["delta_forecast_daily"].days > 1:
            self.logger.warning(
                "The free public tier for solar.forecast only provides one day forecasts"
            )
        headers = {"Accept": header_accept}
        data = pd.DataFrame()
        self._check_pv_plant_lists(self._PV_PLANT_LIST_KEYS_SOLAR_FORECAST)
        # Each plane's own series, in plane order, before the sum.
        plane_series = []

        timeout = aiohttp.ClientTimeout(total=forecast_solar_request_timeout)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            for i in range(len(self.plant_conf["pv_module_model"])):
                kwp_for_plane = (
                    kwp_per_plane[i]
                    if kwp_per_plane is not None
                    else self.retrieve_hass_conf["solar_forecast_kwp"]
                )
                url = (
                    "https://api.forecast.solar/estimate/"
                    + str(round(self.lat, 2))
                    + "/"
                    + str(round(self.lon, 2))
                    + "/"
                    + str(self.plant_conf["surface_tilt"][i])
                    + "/"
                    + str(self.plant_conf["surface_azimuth"][i] - 180)
                    + "/"
                    + str(kwp_for_plane)
                )
                array_data = None
                for attempt in range(1, forecast_solar_max_attempts + 1):
                    try:
                        async with session.get(url, headers=headers) as response:
                            response.raise_for_status()
                            data_raw = await response.json()
                            data_dict = {
                                "ts": list(data_raw["result"]["watts"].keys()),
                                "yhat": list(data_raw["result"]["watts"].values()),
                            }
                            data_tmp = pd.DataFrame.from_dict(data_dict)
                            data_tmp.set_index("ts", inplace=True)
                            data_tmp.index = pd.to_datetime(data_tmp.index)
                            data_tmp = data_tmp.tz_localize(
                                self.forecast_dates.tz,
                                ambiguous="infer",
                                nonexistent="shift_forward",
                            )
                            data_tmp = self._resample_solar_forecast(data_tmp)
                        array_data = data_tmp
                        break
                    except aiohttp.ClientResponseError as exc:  # ContentTypeError is one
                        self.logger.error(
                            "forecast.solar returned a non-retryable response (HTTP %s)",
                            getattr(exc, "status", "?"),
                        )
                        return False
                    except forecast_transport_errors:
                        self.logger.error(
                            "Failed to fetch solar weather forecast (attempt %s/%s)",
                            attempt,
                            forecast_solar_max_attempts,
                            exc_info=True,
                        )
                        if attempt >= forecast_solar_max_attempts:
                            return False
                        backoff = forecast_solar_backoff_seconds[
                            min(attempt - 1, len(forecast_solar_backoff_seconds) - 1)
                        ]
                        self.logger.info("Retrying forecast.solar fetch in %ss", backoff)
                        await asyncio.sleep(backoff)
                plane_series.append(array_data["yhat"])
                if len(data) == 0:
                    data = copy.deepcopy(array_data)
                else:
                    data = data + array_data

        data = self._with_pv_plant_columns(data, plane_series)
        data.attrs["emhass_weather_provider"] = "solar.forecast"
        if self._save_weather_cache():
            data = await self.set_cached_forecast_data(w_forecast_cache_path, data)
        return data

    def _get_weather_csv(self, csv_path: str) -> pd.DataFrame | None:
        """Helper to retrieve weather data from CSV, or None if it is shorter than the grid.

        With one inverter the file is a timestamp column and one ``yhat`` column. Above one
        inverter it has one ``yhat`` column per PV-carrying inverter, in ascending inverter
        order; with two or more of them the frame gets a ``yhat_plant{j}`` column for each
        and ``yhat`` is their sum.
        """
        pv_inverters = self._pv_inverters_above_one()
        if pv_inverters is not None and not pv_inverters:
            return None
        plant_columns = (
            [f"{PV_PLANT_COLUMN_PREFIX}{j}" for j in range(len(pv_inverters))]
            if pv_inverters is not None and len(pv_inverters) >= 2
            else []
        )
        if pv_inverters is None:
            data = pd.read_csv(
                state_files.input_source(self.emhass_conf, csv_path),
                header=None,
                names=["ts", "yhat"],
            )
        else:
            # Above one inverter the column count is the point, so it is checked: with
            # `names` a short file would be padded with NaN and a wide one would shift
            # its first column into the index.
            data = pd.read_csv(state_files.input_source(self.emhass_conf, csv_path), header=None)
            expected = 1 + len(pv_inverters)
            if data.shape[1] != expected:
                self.logger.error(
                    "The per-inverter PV forecast CSV has %d columns but %d are expected: "
                    "a timestamp column and one value column for each of the %d PV "
                    "inverters in pv_plant_inverter_index",
                    data.shape[1],
                    expected,
                    len(pv_inverters),
                )
                return None
            data.columns = ["ts", *(plant_columns or ["yhat"])]
        if len(data) < len(self.forecast_dates):
            self.logger.error(
                "Passed data from CSV is not long enough: %d rows for %d forecast steps",
                len(data),
                len(self.forecast_dates),
            )
            return None
        else:
            data = data.loc[data.index[0 : len(self.forecast_dates)], :]
            data.index = self.forecast_dates
            data.drop("ts", axis=1, inplace=True)
            data = data.copy().loc[self.forecast_dates]
            if plant_columns:
                data["yhat"] = self._sum_in_order([data[name] for name in plant_columns])
        return data

    @staticmethod
    def _sum_in_order(series: list[pd.Series]) -> pd.Series:
        """Add the series up one after the other, so a NaN stays a NaN in the total."""
        total = series[0].copy()
        for other in series[1:]:
            total = total + other
        return total

    def _pv_inverters_above_one(self) -> list[int] | None:
        """The PV-carrying inverters (distinct ``pv_plant_inverter_index`` values), or None.

        None with one inverter, where the index is not read. An unusable index, or an index
        with no inverter in it, is logged here and comes back as an empty list, which the
        callers take as "no forecast".
        """
        if validate_num_inverters(self.plant_conf) <= 1:
            return None
        try:
            pv_inverters = pv_carrying_inverters(self.plant_conf)
        except ValueError as exc:
            self.logger.error("Cannot use the PV forecast per inverter: %s", exc)
            return []
        if not pv_inverters:
            self.logger.error("No inverter has a PV plant, so there is no PV forecast to use")
        return pv_inverters

    def _get_weather_list(self) -> pd.DataFrame | None:
        """Helper to retrieve weather data from a passed external PV forecast."""
        pv_inverters = self._pv_inverters_above_one()
        if pv_inverters is not None:
            return self._get_weather_list_per_inverter(pv_inverters) if pv_inverters else None
        data_list = self.params["passed_data"]["pv_power_forecast"]
        p10_list = self.params["passed_data"].get("pv_power_forecast_p10")
        forecast_dates = self.forecast_dates_tz
        if data_list is not None and p10_list is not None and len(data_list) != len(p10_list):
            self.logger.error(
                "Passed pv_power_forecast/pv_power_forecast_p10 length mismatch: %d/%d",
                len(data_list),
                len(p10_list),
            )
            return None
        if data_list is None or (
            len(data_list) < len(forecast_dates)
            and self.params["passed_data"]["prediction_horizon"] is None
        ):
            self.logger.error(error_msg_list_not_long_enough)
            return None

        p50_raw = list(data_list[: len(forecast_dates)])
        data_list = self._blend_external_pv_p10(p50_raw, p10_list, len(forecast_dates))
        if data_list is None:
            return None

        if p10_list is not None:
            self.last_pv_quantiles = {
                "p50": pd.Series(np.asarray(p50_raw, dtype=float), index=forecast_dates),
                "p10": pd.Series(
                    np.asarray(p10_list[: len(forecast_dates)], dtype=float), index=forecast_dates
                ),
                "p90": None,
                "bias": self._parse_pv_quantile_bias(),
                "source": "external",
            }

        data_dict = {"ts": forecast_dates, "yhat": data_list}
        data = pd.DataFrame.from_dict(data_dict)
        data.set_index("ts", inplace=True)
        return data

    def _blend_external_pv_p10(
        self, data_list: list, p10_list: list | None, n_steps: int
    ) -> list | None:
        """Apply the external P10 companion to one passed P50 series, or return it as it is.

        Returns None (after logging) when the companion cannot be used. Without a companion
        the P50 series comes back unchanged.
        """
        # #1128: an explicitly supplied external P10 companion must already
        # have passed the strict pair validation/alignment in treat_runtimeparams.
        # Still guard the Forecast boundary so a malformed direct caller cannot
        # silently ignore or truncate P10. Validate even at bias=0: providing an
        # invalid companion is an input error, while omitting the companion keeps
        # the historical P50-only behavior unchanged.
        if p10_list is None:
            return data_list
        if len(p10_list) < n_steps:
            self.logger.error(
                "Passed pv_power_forecast_p10 is not long enough for the forecast horizon"
            )
            return None
        p10_list = p10_list[:n_steps]
        try:
            p50_values = np.asarray(data_list, dtype=float)
            p10_values = np.asarray(p10_list, dtype=float)
        except (TypeError, ValueError):
            self.logger.error(
                "Passed pv_power_forecast/pv_power_forecast_p10 contain non-numeric values"
            )
            return None
        if not np.isfinite(p50_values).all() or not np.isfinite(p10_values).all():
            self.logger.error(
                "Passed pv_power_forecast/pv_power_forecast_p10 contain non-finite values"
            )
            return None
        bias = self._parse_pv_quantile_bias()
        if bias > 0.0:
            return (bias * p10_values + (1.0 - bias) * p50_values).tolist()
        return data_list

    def _get_weather_list_per_inverter(self, pv_inverters: list[int]) -> pd.DataFrame | None:
        """Weather frame from a PV forecast passed as one series per inverter.

        The payload is the nested list ``treat_runtimeparams`` aligned: one entry per
        inverter, empty for an inverter with no PV plant. Only the PV-carrying inverters are
        read, in ascending order, so ``yhat`` is the sum of their series and, with two or
        more, plant ``j`` is the ``j``-th of them (``yhat_plant{j}``). The P10 companion, when
        there is one, is blended into each series on its own, as it is for one inverter.
        """
        passed_data = self.params["passed_data"]
        nested = passed_data["pv_power_forecast"]
        nested_p10 = passed_data.get("pv_power_forecast_p10")
        n_inverters = validate_num_inverters(self.plant_conf)
        n_steps = len(self.forecast_dates_tz)
        payloads = {"pv_power_forecast": nested}
        if nested_p10 is not None:
            payloads["pv_power_forecast_p10"] = nested_p10
        for key, payload in payloads.items():
            if not isinstance(payload, list) or len(payload) != n_inverters:
                self.logger.error(
                    "Passed %s needs one entry per inverter (number_of_inverters is %d)",
                    key,
                    n_inverters,
                )
                return None
        series = []
        p50_raw_series = []
        p10_raw_series = []
        any_inverter_p10 = False
        for inverter in pv_inverters:
            p50 = nested[inverter]
            p10 = None if nested_p10 is None else nested_p10[inverter]
            if not isinstance(p50, list) or len(p50) < n_steps:
                self.logger.error(
                    "Passed pv_power_forecast for inverter %d is not long enough for the "
                    "forecast horizon",
                    inverter,
                )
                return None
            if p10 is not None and len(p10) != len(p50):
                self.logger.error(
                    "Passed pv_power_forecast/pv_power_forecast_p10 length mismatch for "
                    "inverter %d: %d/%d",
                    inverter,
                    len(p50),
                    len(p10),
                )
                return None
            values = self._blend_external_pv_p10(p50[:n_steps], p10, n_steps)
            if values is None:
                return None
            try:
                array = np.asarray(values, dtype=float)
            except (TypeError, ValueError):
                self.logger.error(
                    "Passed pv_power_forecast for inverter %d contains non-numeric values",
                    inverter,
                )
                return None
            if array.ndim != 1 or not np.isfinite(array).all():
                self.logger.error(
                    "Passed pv_power_forecast for inverter %d is not a series of finite numbers",
                    inverter,
                )
                return None
            series.append(pd.Series(array))
            p50_raw_arr = np.asarray(p50[:n_steps], dtype=float)
            p50_raw_series.append(pd.Series(p50_raw_arr))
            if p10 is not None:
                any_inverter_p10 = True
                p10_raw_series.append(pd.Series(np.asarray(p10[:n_steps], dtype=float)))
            else:
                p10_raw_series.append(pd.Series(p50_raw_arr))
        if any_inverter_p10:
            self.last_pv_quantiles = {
                "p50": pd.Series(
                    self._sum_in_order(p50_raw_series).to_numpy(),
                    index=self.forecast_dates_tz,
                ),
                "p10": pd.Series(
                    self._sum_in_order(p10_raw_series).to_numpy(),
                    index=self.forecast_dates_tz,
                ),
                "p90": None,
                "bias": self._parse_pv_quantile_bias(),
                "source": "external",
            }
        data = pd.DataFrame(
            {"yhat": self._sum_in_order(series).to_numpy()},
            index=pd.Index(self.forecast_dates_tz, name="ts"),
        )
        if len(series) >= 2:
            for plant, plant_series in enumerate(series):
                data[f"{PV_PLANT_COLUMN_PREFIX}{plant}"] = plant_series.to_numpy()
        return data

    def _list_method_needs_weather(self) -> bool:
        """Whether a configured deferrable load consumes weather-derived data.

        The ``list`` weather path only carries the passed PV power (``yhat``). A
        thermal load's physics demand additionally needs ``ghi`` (solar gains) and
        ``temp_air`` (the outdoor-temperature fallback), so when one is configured
        we still fetch open-meteo to supply those columns (issue #997). Pure
        PV/battery setups never trigger the extra fetch, keeping the list path a
        no-op for them.
        """
        return any(
            isinstance(cfg, dict)
            and (
                isinstance(cfg.get("thermal_config"), dict)
                or isinstance(cfg.get("thermal_battery"), dict)
                # heat_topology-compiled loads carry a thermal_source block;
                # their heating/cooling-curve COP and solar-gain physics need
                # ghi/temp_air just the same.
                or isinstance(cfg.get("thermal_source"), dict)
            )
            for cfg in self.optim_conf.get("def_load_config", []) or []
        )

    async def _augment_list_with_open_meteo(
        self, data: pd.DataFrame, w_forecast_cache_path: str, use_legacy_pvlib: bool
    ) -> pd.DataFrame:
        """Graft open-meteo weather columns onto a list-method PV frame (issue #997).

        The passed PV power (``yhat``) is preserved untouched; every weather-derived
        column (``ghi``, ``temp_air`` and the rest) is copied over, reindexed onto the
        list frame's index. Fail-soft: if the open-meteo fetch is unavailable the plain
        list frame is returned unchanged, so an offline/air-gapped setup keeps
        working exactly as before (just without solar gains).
        """
        # Only swallow the external failure modes the open-meteo path can raise
        # (network, file/cache IO, malformed or incomplete response data). A
        # programming error should still surface rather than be downgraded to a
        # warning. This keeps the augmentation fail-soft for an offline setup
        # without hiding real bugs.
        try:
            weather = await self._get_weather_open_meteo(w_forecast_cache_path, use_legacy_pvlib)
        except (aiohttp.ClientError, OSError, ValueError, KeyError):
            self.logger.warning(
                "Could not fetch open-meteo weather to accompany the passed "
                "pv_power_forecast; thermal solar gains and the outdoor-temperature "
                "fallback are unavailable for this run (issue #997).",
                exc_info=True,
            )
            return data
        if weather is None:
            self.logger.warning(
                "open-meteo weather fetch returned no data while accompanying the "
                "passed pv_power_forecast; thermal solar gains are unavailable this run."
            )
            return data
        for col in weather.columns:
            # The cache file is shared across methods, so the frame may carry the per-plant
            # PV columns of another method; the list method's PV is the passed list alone.
            if col == "yhat" or _is_pv_plant_column(col):
                continue
            # Both frames are built on the same forecast horizon; "nearest"
            # only absorbs sub-second index rounding between the list index
            # (forecast_dates_tz) and the open-meteo index.
            data[col] = weather[col].reindex(data.index, method="nearest")
        return data

    async def get_weather_forecast(
        self,
        method: str | None = "open-meteo",
        csv_path: str | None = "data_weather_forecast.csv",
        use_legacy_pvlib: bool | None = False,
    ) -> pd.DataFrame | Literal[False] | None:
        r"""
        Get and generate weather forecast data.

        :param method: The desired method, options are 'open-meteo', 'csv', 'list', 'solcast' and \
            'solar.forecast'. Defaults to 'open-meteo'.
        :type method: str, optional
        :return: The forecast frame. Solcast returns ``False`` for an HTTP error or when \
            the daily cap is already full. Solcast and solar.forecast also return ``False`` \
            for a plant setting that does not fit the forecast. ``None`` when the method is \
            invalid or a runtime list is rejected. A transport failure is raised after its \
            retries.
        :rtype: pd.DataFrame | Literal[False] | None
        """
        csv_path = state_files.input_dir(self.emhass_conf) / csv_path
        w_forecast_cache_path = os.path.abspath(
            self.emhass_conf["data_path"] / "weather_forecast_data.pkl"
        )
        self.last_pv_quantiles = {}
        self.logger.info("Retrieving weather forecast data using method = " + method)
        if method == "scrapper":
            self.logger.warning(
                "The scrapper method has been deprecated and the keyword is accepted just for backward compatibility, please change the PV forecast method to open-meteo"
            )
        self.weather_forecast_method = method
        # The quantile-bias blend is supported by native Solcast and by the
        # caller-supplied list path when a P10 companion is present (#1128).
        # Other methods, including a P50-only list, retain a visible warning
        # rather than silently accepting a bias that cannot be applied.
        list_has_external_p10 = (
            method == "list"
            and self.params.get("passed_data", {}).get("pv_power_forecast_p10") is not None
        )
        if (
            method != "solcast"
            and not list_has_external_p10
            and self._parse_pv_quantile_bias() > 0.0
        ):
            self.logger.warning(
                "weather_forecast_pv_quantile_bias is set but only applies to the "
                "'solcast' weather_forecast_method or to 'list' when "
                "pv_power_forecast_p10 is supplied; ignoring it for "
                "weather_forecast_method=%r.",
                method,
            )
        if method in ["open-meteo", "scrapper"]:
            data = await self._get_weather_open_meteo(w_forecast_cache_path, use_legacy_pvlib)
        elif method == "solcast":
            data = await self._get_weather_solcast(w_forecast_cache_path)
        elif method == "solar.forecast":
            data = await self._get_weather_solar_forecast(w_forecast_cache_path)
        elif method == "csv":
            data = self._get_weather_csv(csv_path)
        elif method == "list":
            data = self._get_weather_list()
            # When PV is supplied as a runtime list, weather_forecast_method is
            # forced to "list" and only the PV power survives. If a thermal load
            # needs weather-derived GHI/temperature, still fetch open-meteo for
            # those columns so solar gains are not silently dropped (issue #997).
            if data is not None and self._list_method_needs_weather():
                data = await self._augment_list_with_open_meteo(
                    data, w_forecast_cache_path, use_legacy_pvlib
                )
        else:
            self.logger.error("Method %r is not valid", method)
            data = None
        self.logger.debug("get_weather_forecast returning:\n%s", data)
        return data

    @staticmethod
    def _covariate_cache_covers(data: dict, past_days: int, forecast_days: int) -> bool:
        """Return True when a cached Open-Meteo response covers the requested span.

        Open-Meteo truncates ``past_days``/``forecast_days`` windows to local midnight, so
        the bounds derived from the requested span are given ±1 day of tolerance at each
        boundary: the goal is to catch serving a future-only MPC cache (≈1 past day) to a
        fit that requested 58 past days, not to enforce exact window boundaries.
        """
        times = (data.get("minutely_15") or {}).get("time")
        if not times:
            return False
        now = datetime.now().timestamp()
        day = 86400
        req_start = now - max(past_days - 1, 0) * day
        req_end = now + max(forecast_days - 1, 0) * day
        return times[0] <= req_start + day and times[-1] >= req_end - day

    @staticmethod
    def _covariate_cache_matches_location(data: dict, lat: float, lon: float) -> bool:
        """Return True when a cached Open-Meteo response matches the configured site.

        Responses carry the coordinates Open-Meteo resolved for the request, which differ
        from the requested ones by up to the model-grid resolution, so the comparison
        allows a small tolerance. A cache without coordinates cannot be validated and is
        accepted.
        """
        cached_lat = data.get("latitude")
        cached_lon = data.get("longitude")
        if cached_lat is None or cached_lon is None:
            return True
        tolerance = 0.1  # ~11 km: absorbs grid resolution, still catches a real site change
        return abs(cached_lat - lat) <= tolerance and abs(cached_lon - lon) <= tolerance

    async def _fetch_open_meteo_covariates_json(self, past_days: int, forecast_days: int) -> dict:
        """Fetch (and cache) an Open-Meteo ``minutely_15`` response spanning past + future days.

        This is kept separate from :meth:`get_cached_open_meteo_forecast_json` (which serves the PV
        path and is future-only) so the weather-covariate feature is fully self-contained and the
        existing weather/PV behaviour is untouched. The cache is reused until it is older than the
        configured ``open_meteo_cache_max_age`` and, as with the PV cache, a stale cache that
        still covers the requested span is returned as a fallback if a fresh fetch fails.
        """
        cache_path = os.path.abspath(
            self.emhass_conf["data_path"] / "cached-open-meteo-covariates.json"
        )
        max_age = self.optim_conf.get("open_meteo_cache_max_age", 30)
        data = None
        use_cache = False
        if os.path.exists(cache_path):
            delta = datetime.now() - datetime.fromtimestamp(os.path.getmtime(cache_path))
            json_age = int(delta / timedelta(seconds=60))
            use_cache = json_age < max_age
            try:
                async with aiofiles.open(cache_path) as json_file:
                    data = orjson.loads(await json_file.read())
            except (orjson.JSONDecodeError, OSError):
                # A corrupted/truncated cache must not block the fallback fetch: treat it as a miss.
                self.logger.warning("Open-Meteo covariate cache is unreadable; refetching")
                data = None
                use_cache = False
            if data is not None and not self._covariate_cache_covers(
                data, past_days, forecast_days
            ):
                self.logger.warning(
                    "Cached covariate data does not cover the requested span (past_days=%s, "
                    "forecast_days=%s); refetching a fresh response",
                    past_days,
                    forecast_days,
                )
                # Drop it as the fetch-failure fallback too: gap-filled near-constant covariates
                # are worse for callers that train models on them than failing the request.
                data = None
                use_cache = False
            if data is not None and not self._covariate_cache_matches_location(
                data, self.lat, self.lon
            ):
                self.logger.warning(
                    "Cached covariate data is for a different location than the configured "
                    "site; refetching a fresh response"
                )
                data = None
                use_cache = False
        if not use_cache and self.dry_run:
            if data is not None:
                self.logger.warning(
                    "Dry run: using the saved Open-Meteo weather covariates, %s minutes old, "
                    "where a live run would fetch fresh ones",
                    json_age,
                )
            else:
                self.logger.warning(dry_run_no_saved_forecast, "Open-Meteo covariate")
        elif not use_cache:
            self.logger.info("Fetching Open-Meteo weather covariates (past_days=%s)", past_days)
            headers = {"User-Agent": "EMHASS", "Accept": header_accept}
            url = (
                "https://api.open-meteo.com/v1/forecast?"
                + "latitude="
                + str(round(self.lat, 2))
                + "&longitude="
                + str(round(self.lon, 2))
                + "&minutely_15="
                + ",".join(self.OPEN_METEO_COVARIATE_VARS.keys())
                + "&past_days="
                + str(int(past_days))
                + "&forecast_days="
                + str(int(forecast_days))
                + "&timezone="
                + quote(str(self.time_zone), safe="")
                + "&timeformat=unixtime"
            )
            # Same rule as the PV fetch (#950). A cache that is present, including
            # a stale one kept as the fallback, gets one attempt. Retrying it would
            # add the backoff delay to every steady-state cycle. Only a cold start
            # (nothing to fall back to) uses open_meteo_max_attempts.
            has_cache = data is not None
            max_attempts = 1 if has_cache else open_meteo_max_attempts
            # A bounded per-request timeout so a slow covariate fetch cannot
            # stall the cycle.
            timeout = aiohttp.ClientTimeout(total=open_meteo_request_timeout)
            for attempt in range(1, max_attempts + 1):
                try:
                    async with aiohttp.ClientSession(timeout=timeout) as session:
                        async with session.get(url, headers=headers) as response:
                            response.raise_for_status()
                            data = await response.json()
                            await replace_file(
                                cache_path, orjson.dumps(data, option=orjson.OPT_INDENT_2).decode()
                            )
                    # Successful fetch; stop retrying.
                    break
                except aiohttp.ClientResponseError as exc:
                    # HTTP status errors are not transport failures. A 400 or 429
                    # will not succeed on a second try, so do not spend the attempts.
                    self.logger.error(
                        "Open-Meteo covariate fetch returned HTTP %s; not retrying",
                        exc.status,
                    )
                    if has_cache:
                        self.logger.warning("Returning old cached covariate data as a fallback")
                    break
                except forecast_transport_errors:
                    self.logger.error(
                        "Failed to fetch weather covariates from Open-Meteo (attempt %s/%s)",
                        attempt,
                        max_attempts,
                        exc_info=True,
                    )
                    if attempt < max_attempts:
                        # Cold-start retry path only: back off, then try again.
                        backoff = open_meteo_backoff_seconds[
                            min(attempt - 1, len(open_meteo_backoff_seconds) - 1)
                        ]
                        self.logger.info(
                            "Retrying Open-Meteo fetch in %ss (no usable cache yet)",
                            backoff,
                        )
                        await asyncio.sleep(backoff)
                    elif has_cache:
                        self.logger.warning("Returning old cached covariate data as a fallback")
        return data

    async def _fetch_open_meteo_historical_covariates_json(
        self, start_date: str, end_date: str
    ) -> dict | None:
        """Fetch (and cache) Open-Meteo Historical Forecast ``minutely_15`` covariates for a span.

        Serves the part of a training window older than the forecast API reaches. Archived
        forecasts do not change, so the cache is reused at any age while it covers the requested
        dates for the configured site. A dry run only reads the cache. A failed fetch returns None
        rather than a cache that does not cover the span.

        :param start_date: First local date to return, as ``YYYY-MM-DD``.
        :param end_date: Last local date to return, as ``YYYY-MM-DD``.
        """
        cache_path = os.path.abspath(
            self.emhass_conf["data_path"] / "cached-open-meteo-historical-covariates.json"
        )
        span_start = pd.Timestamp(start_date, tz=self.time_zone).timestamp()
        span_end = (pd.Timestamp(end_date, tz=self.time_zone) + pd.Timedelta(days=1)).timestamp()
        data = None
        if os.path.exists(cache_path):
            try:
                async with aiofiles.open(cache_path) as json_file:
                    data = orjson.loads(await json_file.read())
            except (orjson.JSONDecodeError, OSError):
                self.logger.warning("Open-Meteo historical covariate cache is unreadable")
                data = None
            times = ((data or {}).get("minutely_15") or {}).get("time")
            # Open-Meteo bounds the span with the UTC offset in force at its start, so across a
            # DST change it can end an hour early. Only the end is given slack: the forecast-API
            # rows overlap the last day.
            if data is not None and not (
                times
                and times[0] <= span_start
                and times[-1] >= span_end - 86400
                and self._covariate_cache_matches_location(data, self.lat, self.lon)
            ):
                data = None
        if data is not None:
            return data
        if self.dry_run:
            self.logger.warning(dry_run_no_saved_forecast, "Open-Meteo historical covariate")
            return None
        self.logger.info(
            "Fetching Open-Meteo historical weather covariates (%s to %s)", start_date, end_date
        )
        headers = {"User-Agent": "EMHASS", "Accept": header_accept}
        url = (
            "https://historical-forecast-api.open-meteo.com/v1/forecast?"
            + "latitude="
            + str(round(self.lat, 2))
            + "&longitude="
            + str(round(self.lon, 2))
            + "&minutely_15="
            + ",".join(self.OPEN_METEO_COVARIATE_VARS.keys())
            + "&start_date="
            + start_date
            + "&end_date="
            + end_date
            + "&timezone="
            + quote(str(self.time_zone), safe="")
            + "&timeformat=unixtime"
        )
        timeout = aiohttp.ClientTimeout(total=open_meteo_request_timeout)
        try:
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.get(url, headers=headers) as response:
                    response.raise_for_status()
                    data = await response.json()
        except (TimeoutError, aiohttp.ClientError, ValueError):
            self.logger.error(
                "Failed to fetch historical weather covariates from Open-Meteo", exc_info=True
            )
            return None
        try:
            await replace_file(cache_path, orjson.dumps(data, option=orjson.OPT_INDENT_2).decode())
        except OSError:
            self.logger.warning(
                "Could not save the Open-Meteo historical covariate cache", exc_info=True
            )
        return data

    async def get_weather_covariates(
        self, index: pd.DatetimeIndex, weather_features: list[str]
    ) -> pd.DataFrame:
        """Build the configured weather covariate columns aligned onto an arbitrary time index.

        The covariates are sourced from Open-Meteo over a window that spans the requested ``index``
        (both past, for the training history, and future, for the forecast horizon) and reindexed
        onto ``index``. ``heating_degree``/``cooling_degree`` are derived from the temperature using
        :attr:`WEATHER_COVARIATE_COMFORT_TEMP_C`. The returned frame carries exactly the columns in
        ``weather_features`` (in order) and is indexed by ``index``.

        :param index: The target time index to align the covariates onto (tz-aware).
        :type index: pd.DatetimeIndex
        :param weather_features: The covariate column names to return. Must be a subset of \
            :attr:`SUPPORTED_WEATHER_COVARIATES`.
        :type weather_features: list[str]
        :return: A DataFrame indexed by ``index`` with one column per requested covariate.
        :rtype: pd.DataFrame
        """
        unsupported = [c for c in weather_features if c not in self.SUPPORTED_WEATHER_COVARIATES]
        if unsupported:
            raise ValueError(
                f"Unsupported mlforecaster_weather_features {unsupported}. Supported values are: "
                f"{list(self.SUPPORTED_WEATHER_COVARIATES)}"
            )
        # Size the fetch window from the requested index. The forecast API covers the recent past
        # and the future; history older than it reaches comes from the Historical Forecast API.
        now = pd.Timestamp.now(tz=self.time_zone)
        span_past_days = max(0, (now.normalize() - index.min()).days + 1)
        past_days = int(min(self.OPEN_METEO_MAX_PAST_DAYS, span_past_days))
        forecast_days = max(1, (index.max().normalize() - now.normalize()).days + 1)
        data_raw = await self._fetch_open_meteo_covariates_json(past_days, forecast_days)
        if not data_raw or "minutely_15" not in data_raw:
            raise ValueError("Open-Meteo returned no minutely_15 weather covariate data")
        # Open-Meteo returns null where it has no data: the forecast API does so for the oldest
        # weeks of a long past_days window. Null rows are dropped so they never shadow real ones.
        frames = [
            pd.DataFrame.from_dict(data_raw["minutely_15"]).set_index("time").dropna(how="all")
        ]
        # Request history up to the day the forecast-API values actually start, so the two join
        # without a gap whatever span the (possibly cached) forecast response covers.
        first = (
            now
            if frames[0].empty
            else pd.Timestamp(frames[0].index.min(), unit="s", tz="UTC").tz_convert(self.time_zone)
        )
        if index.min() < first:
            start_date = index.min().tz_convert(self.time_zone).strftime("%Y-%m-%d")
            end_date = first.strftime("%Y-%m-%d")
            historical = await self._fetch_open_meteo_historical_covariates_json(
                start_date, end_date
            )
            if historical and "minutely_15" in historical:
                # Listed after the forecast-API rows, so those win where the two overlap.
                frames.append(
                    pd.DataFrame.from_dict(historical["minutely_15"])
                    .set_index("time")
                    .dropna(how="all")
                )
        weather = pd.concat(frames)
        weather.index = pd.to_datetime(weather.index, unit="s", utc=True).tz_convert(self.time_zone)
        weather = weather.rename(columns=self.OPEN_METEO_COVARIATE_VARS)
        # Drop any duplicate timestamps (e.g. DST edges) and sort, so the reindex below is safe.
        weather = weather[~weather.index.duplicated(keep="first")].sort_index()
        observed = weather.index
        # Derived thermal-demand covariates (computed even if temp itself was not requested).
        if "temp_air" in weather.columns:
            comfort = self.WEATHER_COVARIATE_COMFORT_TEMP_C
            weather["heating_degree"] = np.maximum(0.0, comfort - weather["temp_air"])
            weather["cooling_degree"] = np.maximum(0.0, weather["temp_air"] - comfort)
        # Align onto the requested index, filling residual gaps the same way the date features are
        # always fully populated, then return only the requested columns in order. The combined
        # index lets the interpolation use the surrounding weather rows when the target instants
        # do not coincide exactly with the 15-min Open-Meteo grid.
        combined_index = weather.index.union(index)
        aligned = weather.reindex(combined_index)
        aligned = aligned.interpolate(method="time", axis=0, limit_direction="both")
        aligned = aligned.reindex(index).ffill().bfill()
        # Rows more than an hour from any real value (outside the retrieved span, or in a gap or
        # null stretch of it) are interpolated or repeat the nearest value: a model fitted on them
        # learns from made-up weather, so report how many there are.
        if len(observed):
            local = index.tz_convert(self.time_zone)
            pos = observed.searchsorted(local)
            before = observed[np.clip(pos - 1, 0, len(observed) - 1)]
            after = observed[np.clip(pos, 0, len(observed) - 1)]
            distance = np.minimum(
                np.abs((local - before).to_numpy()), np.abs((after - local).to_numpy())
            )
            uncovered = int((distance > np.timedelta64(1, "h")).sum())
        else:
            uncovered = len(index)
        if uncovered:
            self.logger.warning(
                "%s of %s weather covariate rows are more than an hour from any Open-Meteo value "
                "and are interpolated or repeat the nearest one",
                uncovered,
                len(index),
            )
        return aligned[list(weather_features)]

    def cloud_cover_to_irradiance(
        self, cloud_cover: pd.Series, offset: int | None = 35
    ) -> pd.DataFrame:
        """
        Estimates irradiance from cloud cover in the following steps.

        1. Determine clear sky GHI using Ineichen model and
           climatological turbidity.

        2. Estimate cloudy sky GHI using a function of cloud_cover

        3. Estimate cloudy sky DNI using the DISC model.

        4. Calculate DHI from DNI and GHI.

        (This function was copied and modified from PVLib)

        :param cloud_cover: Cloud cover in %.
        :type cloud_cover: pd.Series
        :param offset: Determines the minimum GHI., defaults to 35
        :type offset: Optional[int], optional
        :return: Estimated GHI, DNI, and DHI.
        :rtype: pd.DataFrame
        """
        location = Location(latitude=self.lat, longitude=self.lon)
        solpos = location.get_solarposition(cloud_cover.index)
        cs = location.get_clearsky(cloud_cover.index, model="ineichen", solar_position=solpos)
        # Using only the linear method
        offset = offset / 100.0
        cloud_cover_unit = copy.deepcopy(cloud_cover) / 100.0
        ghi = (offset + (1 - offset) * (1 - cloud_cover_unit)) * cs["ghi"]
        # Using disc model
        dni = disc(ghi, solpos["zenith"], cloud_cover.index)["dni"]
        dhi = ghi - dni * np.cos(np.radians(solpos["zenith"]))
        irrads = pd.DataFrame({"ghi": ghi, "dni": dni, "dhi": dhi}).fillna(0)
        return irrads

    @staticmethod
    def get_mix_forecast(
        df_now: pd.DataFrame,
        df_forecast: pd.DataFrame,
        alpha: float,
        beta: float,
        col: str,
        ignore_pv_feedback: bool = False,
        logger: logging.Logger | None = None,
        configured_col: str | None = None,
    ) -> pd.DataFrame:
        """A simple correction method for forecasted data using the current real values of a variable.

        If either blend operand (the first forecast value or the latest live
        value) is NaN, the correction is skipped and the forecast is returned
        unchanged (issue #1084).

        :param df_now: The DataFrame containing the current/real values
        :type df_now: pd.DataFrame
        :param df_forecast: The DataFrame containing the forecast data
        :type df_forecast: pd.DataFrame
        :param alpha: A weight for the forecast data side
        :type alpha: float
        :param beta: A weight for the current/real values sied
        :type beta: float
        :param col: The column variable name
        :type col: str
        :param ignore_pv_feedback: If True, bypass mixing and return original forecast (used during curtailment)
        :type ignore_pv_feedback: bool
        :param logger: Optional logger used to warn when a blend operand is NaN. \
            If either the first forecast value or the latest live/current value \
            for ``col`` is NaN, the blend is skipped and ``df_forecast`` is \
            returned unchanged; a warning naming the NaN operand(s) and ``col`` \
            is only emitted when a logger is supplied, defaults to None
        :type logger: logging.Logger, optional
        :param configured_col: The user-configured sensor name behind ``col`` \
            when the two differ (the load column is renamed internally to \
            ``var_load + "_positive"``). Only used to label the NaN warning \
            with the name the user would recognize, defaults to None
        :type configured_col: str, optional
        :return: The output DataFrame with the corrected values, or unchanged \
            when the correction was skipped
        :rtype: pd.DataFrame
        """
        # If ignoring PV feedback (e.g., during curtailment), return original forecast
        if ignore_pv_feedback:
            return df_forecast

        # The mix correction blends the latest real sensor value into the first
        # forecast step. When the forecast was supplied as a runtime list rather
        # than read from the sensor, df_now holds no column for that sensor, so
        # there is no live value to blend. Skip the correction and return the
        # forecast unchanged instead of raising a KeyError (issue #764).
        if df_now is None or col not in df_now.columns or df_now.empty:
            return df_forecast

        forecast_operand = df_forecast.iloc[0]
        live_operand = df_now[col].iloc[-1]
        forecast_is_nan = pd.isna(forecast_operand)
        live_is_nan = pd.isna(live_operand)
        # Issue #1084: either blend operand can be NaN (e.g. a forecast provider
        # gap, or no fresh live sensor reading yet). Blending a NaN eventually
        # hits `int(round(nan))`, which raises `ValueError: cannot convert float
        # NaN to integer` and crashes the whole optimization call. Skip the
        # blend and return the forecast unchanged instead. Note: a NaN live
        # operand (the case diagnosed in #1084) is fully recovered from; a NaN
        # in the forecast series itself is still fatal further down the
        # pipeline (nothing repairs it), but this warning names the cause at
        # its source.
        if forecast_is_nan or live_is_nan:
            if logger:
                nan_operands = []
                if forecast_is_nan:
                    nan_operands.append("the first forecast value")
                if live_is_nan:
                    nan_operands.append("the latest live sensor value")
                # The load column is renamed internally to var_load + "_positive";
                # the caller passes the configured name alongside so users can
                # find the sensor. Columns passed under their configured name
                # (e.g. PV) are shown as-is, even if the name ends in "_positive".
                col_label = (
                    f"{col} (configured as '{configured_col}')"
                    if configured_col and configured_col != col
                    else col
                )
                verb = "are" if len(nan_operands) == 2 else "is"
                logger.warning(
                    f"get_mix_forecast: {' and '.join(nan_operands)} for column "
                    f"'{col_label}' {verb} NaN; skipping the mix-forecast blend and "
                    "returning the forecast unchanged. Check the input data for "
                    "gaps or unrepaired values."
                )
            return df_forecast

        first_fcst = alpha * forecast_operand + beta * live_operand
        df_forecast.iloc[0] = int(round(first_fcst))
        return df_forecast

    def _get_model_power(self, params, device_type):
        """
        Helper to extract power rating based on device type and available parameters.
        """
        if device_type == "module":
            if "STC" in params:
                return params["STC"]
            if "I_mp_ref" in params and "V_mp_ref" in params:
                return params["I_mp_ref"] * params["V_mp_ref"]
        elif device_type == "inverter":
            if "Paco" in params:
                return params["Paco"]
            if "Pdco" in params:
                return params["Pdco"]
        return None

    def _find_closest_model(self, target_power, database, device_type):
        """
        Find the model in the database that has a power rating closest to the target_power.
        """
        closest_model = None
        min_diff = float("inf")
        # Handle DataFrame (columns are models) or Dict (keys are models)
        iterator = database.items() if hasattr(database, "items") else database.iteritems()
        for _, params in iterator:
            power = self._get_model_power(params, device_type)
            if power is not None:
                diff = abs(power - target_power)
                if diff < min_diff:
                    min_diff = diff
                    closest_model = params
        if closest_model is not None:
            # Safely get name if it exists (DataFrame Series usually have a .name attribute)
            model_name = getattr(closest_model, "name", "unknown")
            self.logger.info(f"Closest {device_type} model to {target_power}W found: {model_name}")
        else:
            self.logger.warning(f"No suitable {device_type} model found close to {target_power}W")
        return closest_model

    def _get_model(self, model_spec, database, device_type):
        """
        Retrieve a model from the database by name or by power rating.
        """
        # If it's a string, try to find it by name
        if isinstance(model_spec, str):
            if model_spec in database:
                return database[model_spec]
            # If not found by name, check if it is a number string (e.g., "300")
            try:
                target_power = float(model_spec)
                return self._find_closest_model(target_power, database, device_type)
            except ValueError:
                # Not a number, fallback to original behavior (will likely raise KeyError later)
                self.logger.warning(f"{device_type} model '{model_spec}' not found in database.")
                return database[model_spec]
        # If it's a number (int or float), find closest by power
        elif isinstance(model_spec, int | float):
            return self._find_closest_model(model_spec, database, device_type)
        else:
            self.logger.error(f"Invalid type for {device_type} model: {type(model_spec)}")
            return None

    # The plant_conf lists each forecast path reads per PV plant (indexed by the
    # position of the plant in pv_module_model) when pv_module_model is a list.
    _PV_PLANT_LIST_KEYS_PVLIB = (
        "pv_inverter_model",
        "surface_tilt",
        "surface_azimuth",
        "modules_per_string",
        "strings_per_inverter",
    )
    _PV_PLANT_LIST_KEYS_SOLAR_FORECAST = ("surface_tilt", "surface_azimuth")

    def _check_pv_plant_lists(self, keys: tuple[str, ...]) -> None:
        """
        Check the sibling PV plant lists against ``pv_module_model``.

        Each entry of ``pv_module_model`` is one PV plant and every key in ``keys`` is read
        per plant by position, so each of them has to be a list with at least one entry per
        plant. A shorter list, or a single value where a list is expected, raises a
        ValueError naming the parameter and the expected count. A longer list is accepted
        with a warning, since only the first entries are read. Nothing is checked when
        ``pv_module_model`` is not a list, except for ``pv_plant_inverter_index`` below.

        With ``number_of_inverters`` above 1 (#1150) the entries are matched to inverters by
        position, so a longer list is an error as well, and ``pv_plant_inverter_index``
        must be a list with exactly one inverter number per plant (one when
        ``pv_module_model`` is not a list).

        :param keys: The plant_conf keys the calling forecast path reads per plant
        :type keys: tuple[str, ...]
        """
        models = self.plant_conf.get("pv_module_model")
        if not isinstance(models, list):
            # One plant: the siblings are plain values, but above one inverter the plant
            # still has to say which inverter it is on.
            if validate_num_inverters(self.plant_conf) > 1:
                self._check_pv_plant_inverter_index(1)
            return
        n_plants = len(models)
        multiple_inverters = validate_num_inverters(self.plant_conf) > 1
        for key in keys:
            value = self.plant_conf.get(key)
            if not isinstance(value, list):
                raise ValueError(
                    f"{key} must be a list with one entry per PV plant when pv_module_model "
                    f"is a list ({n_plants} plants), got {type(value).__name__}"
                )
            if len(value) < n_plants:
                raise ValueError(
                    f"{key} has {len(value)} entries but pv_module_model has {n_plants}: "
                    "each PV plant needs its own value"
                )
            if len(value) > n_plants and multiple_inverters:
                raise ValueError(
                    f"{key} has {len(value)} entries but pv_module_model has {n_plants}: "
                    "with more than one inverter each PV plant needs exactly one value"
                )
            if len(value) > n_plants:
                self.logger.warning(
                    f"{key} has {len(value)} entries but pv_module_model has {n_plants}; "
                    "the extra entries are ignored"
                )
        if multiple_inverters:
            self._check_pv_plant_inverter_index(n_plants)

    def _check_pv_plant_inverter_index(self, n_plants: int) -> None:
        """Require one inverter number per PV plant in ``pv_plant_inverter_index`` (#1150)."""
        index = self.plant_conf.get("pv_plant_inverter_index")
        if not isinstance(index, list):
            raise ValueError(
                "pv_plant_inverter_index must be a list with one inverter number per PV "
                f"plant when number_of_inverters is above 1 ({n_plants} plants), got "
                f"{type(index).__name__}"
            )
        if len(index) != n_plants:
            raise ValueError(
                f"pv_plant_inverter_index has {len(index)} entries but pv_module_model "
                f"has {n_plants}: each PV plant needs the number of its inverter"
            )

    def _calculate_pvlib_power(self, df_weather: pd.DataFrame) -> pd.Series:
        """
        Helper to simulate PV power generation using PVLib when no direct forecast is available.
        """
        self._check_pv_plant_lists(self._PV_PLANT_LIST_KEYS_PVLIB)
        # Setting the main parameters of the PV plant
        location = Location(latitude=self.lat, longitude=self.lon)
        temp_params = TEMPERATURE_MODEL_PARAMETERS["sapm"]["close_mount_glass_glass"]
        # Load CEC databases
        cec_modules_path = self.emhass_conf["root_path"] / "data" / "cec_modules.pbz2"
        cec_inverters_path = self.emhass_conf["root_path"] / "data" / "cec_inverters.pbz2"
        with bz2.BZ2File(cec_modules_path, "rb") as f:
            cec_modules = cPickle.load(f)
        with bz2.BZ2File(cec_inverters_path, "rb") as f:
            cec_inverters = cPickle.load(f)

        # Inner helper to run a single simulation configuration
        def run_single_config(mod_spec, inv_spec, tilt, azimuth, mod_per_str, str_per_inv):
            module = self._get_model(mod_spec, cec_modules, "module")
            inverter = self._get_model(inv_spec, cec_inverters, "inverter")
            system = PVSystem(
                surface_tilt=tilt,
                surface_azimuth=azimuth,
                module_parameters=module,
                inverter_parameters=inverter,
                temperature_model_parameters=temp_params,
                modules_per_string=mod_per_str,
                strings_per_inverter=str_per_inv,
            )
            mc = ModelChain(system, location, aoi_model="physical")
            mc.run_model(df_weather)
            return mc.results.ac

        # Handle list (mixed orientation) vs single configuration
        if isinstance(self.plant_conf["pv_module_model"], list):
            p_pv_forecast = pd.Series(0, index=df_weather.index)
            plant_results = []
            for i in range(len(self.plant_conf["pv_module_model"])):
                result = run_single_config(
                    self.plant_conf["pv_module_model"][i],
                    self.plant_conf["pv_inverter_model"][i],
                    self.plant_conf["surface_tilt"][i],
                    self.plant_conf["surface_azimuth"][i],
                    self.plant_conf["modules_per_string"][i],
                    self.plant_conf["strings_per_inverter"][i],
                )
                p_pv_forecast = p_pv_forecast + result
                plant_results.append(result)
            # Keep each plant's own AC series. The sum above is untouched; the frame is
            # built from the per-plant results, not from the aggregate.
            self.pv_plant_raw = self._pv_plant_frame(plant_results)
        else:
            self.pv_plant_raw = None
            p_pv_forecast = run_single_config(
                self.plant_conf["pv_module_model"],
                self.plant_conf["pv_inverter_model"],
                self.plant_conf["surface_tilt"],
                self.plant_conf["surface_azimuth"],
                self.plant_conf["modules_per_string"],
                self.plant_conf["strings_per_inverter"],
            )
        return p_pv_forecast

    def get_power_from_weather(
        self,
        df_weather: pd.DataFrame,
        set_mix_forecast: bool | None = False,
        df_now: pd.DataFrame | None = pd.DataFrame(),
    ) -> pd.Series:
        r"""
        Convert weather forecast data into electrical power.

        :param df_weather: The DataFrame containing the weather forecasted data. \
            This DF should be generated by the 'get_weather_forecast' method or at \
            least contain the same columns names filled with proper data.
        :type df_weather: pd.DataFrame
        :param set_mix_forecast: Use a mixed forecast strategy to integrate now/current values.
        :type set_mix_forecast: Bool, optional
        :param df_now: The DataFrame containing the now/current data.
        :type df_now: pd.DataFrame
        :return: The DataFrame containing the electrical power in Watts
        :rtype: pd.DataFrame
        """
        # The per-plant carrier belongs to this call only; it is filled below when the run
        # has two or more plant series.
        self.pv_plant_raw = None
        self._pv_forecast_is_step_mean = False  # set again if the native weather is used
        # If using csv method we consider that yhat is the PV power in W
        if (
            "solar_forecast_kwp" in self.retrieve_hass_conf.keys()
            and self.retrieve_hass_conf["solar_forecast_kwp"] == 0
        ):
            p_pv_forecast = pd.Series(0, index=df_weather.index)
            n_plants = self._expected_pv_plant_count()
            if n_plants is not None and n_plants >= 2:
                self.pv_plant_raw = self._pv_plant_frame(
                    [pd.Series(0.0, index=df_weather.index)] * n_plants
                )
        elif self.weather_forecast_method in [
            "solcast",
            "solar.forecast",
            "csv",
            "list",
        ]:
            p_pv_forecast = df_weather["yhat"]
            p_pv_forecast.name = None
            # Copies, never views: the mix and the clip below write into ``yhat`` in place.
            self.pv_plant_raw = self._pv_plant_columns_from_weather(df_weather)
        else:
            # We will transform the weather data into electrical power
            p_pv_forecast = self._pv_power_from_weather_frame(df_weather)
        if set_mix_forecast:
            ignore_pv_feedback = self.params["passed_data"].get(
                "ignore_pv_feedback_during_curtailment", False
            )
            p_pv_forecast = Forecast.get_mix_forecast(
                df_now,
                p_pv_forecast,
                self.params["passed_data"]["alpha"],
                self.params["passed_data"]["beta"],
                self.var_pv,
                ignore_pv_feedback,
                logger=self.logger,
            )
        p_pv_forecast[p_pv_forecast < 0] = 0  # replace any negative PV values with zero
        self.logger.debug("get_power_from_weather returning:\n%s", p_pv_forecast)
        return p_pv_forecast

    @staticmethod
    def _pv_plant_frame(plant_series: list[pd.Series]) -> pd.DataFrame | None:
        """Raw per-plant frame (``yhat_plant{j}`` columns) from the plants' series.

        Returns None for fewer than two plants. The values are copied, so nothing that later
        changes the aggregate (the mix, the clip, the adjustment) can reach them.
        """
        if len(plant_series) < 2:
            return None
        return pd.DataFrame(
            {
                f"{PV_PLANT_COLUMN_PREFIX}{j}": np.array(series, dtype=float)
                for j, series in enumerate(plant_series)
            },
            index=plant_series[0].index,
        )

    def _expected_pv_plant_count(self) -> int | None:
        """Number of PV plant series the active method produces, None when it cannot be told.

        pvlib and solar.forecast: one plant per ``pv_module_model`` entry (one for a plain
        value). Solcast: one plant per rooftop ID, in ``solcast_rooftop_id`` order. csv and
        list: the one series that was passed, or above one inverter one per PV-carrying
        inverter. ``weather_forecast_method`` is only set by ``get_weather_forecast``, so a
        caller that never ran it (a script calling ``get_power_from_weather`` on its own) is
        treated like pvlib.
        """
        method = getattr(self, "weather_forecast_method", None)
        if method == "solcast":
            rooftop_ids = self.retrieve_hass_conf.get("solcast_rooftop_id")
            if not isinstance(rooftop_ids, str):
                return None
            return len(self._parse_solcast_roof_ids(rooftop_ids))
        if method in ("csv", "list"):
            pv_inverters = self._pv_inverters_above_one()
            return 1 if pv_inverters is None else len(pv_inverters)
        models = self.plant_conf.get("pv_module_model")
        return len(models) if isinstance(models, list) else 1

    def _pv_plant_columns_from_weather(self, df_weather: pd.DataFrame) -> pd.DataFrame | None:
        """Per-plant series stored in a Solcast, solar.forecast, csv or list frame, or None.

        The frame may be an older cache. When its ``yhat_plant{j}`` columns are not the ones
        the method expects now, the frame is used for ``yhat`` only and the log says how to
        refresh the cache.
        """
        expected = self._expected_pv_plant_count()
        if expected is None or expected < 2:
            return None
        wanted = [f"{PV_PLANT_COLUMN_PREFIX}{j}" for j in range(expected)]
        if self.weather_forecast_method in ("csv", "list"):
            # More than one series only above one inverter, and only the ones this class
            # built from the passed data; never a cache, so nothing to refresh.
            if not set(wanted) <= set(df_weather.columns):
                return None
            return df_weather[wanted].copy()
        present = {col for col in df_weather.columns if _is_pv_plant_column(col)}
        if present != set(wanted):
            # solar.forecast serves an existing cache file on the weather-forecast-cache
            # action too, so only removing the file brings in a fresh one there.
            refresh = (
                "Run the weather-forecast-cache action to save one with them."
                if self.weather_forecast_method == "solcast"
                else "Delete weather_forecast_data.pkl in the data folder so the next "
                "run saves one with them."
            )
            self.logger.info(
                "The %s forecast in use has no per-plant PV series for the %d plants now "
                "configured (it was saved by an earlier version or for a different number of "
                "plants). The PV forecast is used as before, without the P_PV_plant columns. %s",
                self.weather_forecast_method,
                expected,
                refresh,
            )
            return None
        return df_weather[wanted].copy()

    @staticmethod
    def split_pv_plants(
        p_pv_forecast: pd.Series, plants_raw: pd.DataFrame | None
    ) -> pd.DataFrame | None:
        """Split a final PV aggregate into per-plant series that add up to it (#1150).

        ``plants_raw`` holds each plant's raw power, one column per plant in plant order. It
        is only used for the proportions, so the aggregate may have been changed since (the
        step 0 mix, the negative clip, the PV forecast adjustment). Each plant is clipped at
        zero first, because a pvlib inverter reports a small negative AC power at night.

        - Where the clipped plants add up to more than zero, plant ``j`` gets
          ``aggregate * clipped_j / sum(clipped)``.
        - Where they add up to zero but the aggregate is positive (the adjustment can lift a
          zero raw step), each plant gets its share of the clipped horizon total, or an equal
          share if that is zero as well.
        - A step where the aggregate is zero (or below zero) is zero for every plant.
        - A step where the aggregate is NaN or infinite is passed on unchanged to every plant,
          so no value is invented. A NaN or infinite raw plant value counts as zero for the
          proportions, which keeps every share finite.

        So at every finite step with a non-negative aggregate the plants are all >= 0 and add
        up to the aggregate, up to float rounding.

        :param p_pv_forecast: The final aggregate PV power
        :param plants_raw: The raw plant series, same length as the aggregate
        :return: Frame with columns ``P_PV_plant0`` .. ``P_PV_plant{k-1}`` on the aggregate's
            index, or None when there are fewer than two plants
        """
        if plants_raw is None or plants_raw.shape[1] < 2:
            return None
        n_plants = plants_raw.shape[1]
        aggregate = p_pv_forecast.to_numpy(dtype=float)
        raw = plants_raw.to_numpy(dtype=float)
        clipped = np.where(np.isfinite(raw), np.clip(raw, 0.0, None), 0.0)
        total = clipped.sum(axis=1)
        producing = total > 0
        share = np.divide(
            clipped, total[:, None], out=np.zeros_like(clipped), where=producing[:, None]
        )
        finite = np.isfinite(aggregate)
        target = np.where(finite & (aggregate > 0), aggregate, 0.0)
        # Steps with nothing from any plant but a positive aggregate: horizon share, else equal.
        needs_fallback = ~producing & (target > 0)
        if needs_fallback.any():
            horizon = clipped.sum(axis=0)
            horizon_total = horizon.sum()
            if np.isfinite(horizon_total) and horizon_total > 0:
                share[needs_fallback] = horizon / horizon_total
            else:
                share[needs_fallback] = 1.0 / n_plants
        plants = share * target[:, None]
        plants[~finite] = aggregate[~finite][:, None]
        return pd.DataFrame(
            plants,
            index=p_pv_forecast.index,
            columns=[f"P_PV_plant{j}" for j in range(n_plants)],
        )

    def get_pv_plant_split(self, p_pv_forecast: pd.Series) -> pd.DataFrame | None:
        """Split the final PV aggregate into the per-plant series of the last forecast (#1150).

        Call it with the aggregate as it is used by the optimization, after
        ``get_power_from_weather`` and after the PV forecast adjustment, so the plants add up
        to what the optimization sees. Returns None when the last forecast has fewer than two
        plant series. See ``split_pv_plants`` for the rules.

        :param p_pv_forecast: The final aggregate PV power, as returned by
            ``get_power_from_weather`` or by the adjustment
        :return: The ``P_PV_plant{j}`` frame, or None
        """
        if self.pv_plant_raw is None:
            return None
        if len(self.pv_plant_raw) != len(p_pv_forecast):
            self.logger.warning(
                "The per-plant PV series have %d steps but the PV forecast has %d; "
                "the P_PV_plant columns are left out.",
                len(self.pv_plant_raw),
                len(p_pv_forecast),
            )
            return None
        return Forecast.split_pv_plants(p_pv_forecast, self.pv_plant_raw)

    def get_pv_plant_inverters(self) -> list[int] | None:
        """The inverter of each column of the last per-plant PV series (#1150).

        The optimizer sums the columns of each inverter to get that inverter's PV. The
        mapping depends on the method: ``csv`` and ``list`` have one column per
        PV-carrying inverter (ascending), every other method has one column per plant, on the
        inverter that ``pv_plant_inverter_index`` gives it. Returns None with one inverter,
        without per-plant series, with an unusable index, or when the number of columns
        does not match the mapping (logged), so a caller never gets a wrong map.
        """
        if self.pv_plant_raw is None:
            return None
        # None at one inverter; an unusable index is logged there and comes back empty.
        inverters = self._pv_inverters_above_one()
        if not inverters:
            return None
        # weather_forecast_method is only set by get_weather_forecast (see
        # _expected_pv_plant_count), so keep the default for a caller that never ran it.
        if getattr(self, "weather_forecast_method", None) not in ("csv", "list"):
            inverters = [int(v) for v in self.plant_conf["pv_plant_inverter_index"]]
        if len(inverters) != self.pv_plant_raw.shape[1]:
            self.logger.warning(
                "The PV forecast has %d plant series but the inverter mapping has %d entries; "
                "a site with two or more PV inverters cannot be planned without it.",
                self.pv_plant_raw.shape[1],
                len(inverters),
            )
            return None
        return inverters

    @staticmethod
    def compute_solar_angles(df: pd.DataFrame, latitude: float, longitude: float) -> pd.DataFrame:
        """
        Compute solar angles (elevation, azimuth) based on timestamps and location.

        :param df: DataFrame with a DateTime index.
        :param latitude: Latitude of the PV system.
        :param longitude: Longitude of the PV system.
        :return: DataFrame with added solar elevation and azimuth.
        """
        df = df.copy()
        solpos = get_solarposition(df.index, latitude, longitude)
        df["solar_elevation"] = solpos["elevation"]
        df["solar_azimuth"] = solpos["azimuth"]
        return df

    @staticmethod
    def add_cyclic_hour_features(df: pd.DataFrame) -> pd.DataFrame:
        """
        Encode the time of day as a continuous sin/cos pair.

        A raw integer hour feature is piecewise constant: with sub-hourly
        optimization time steps a (linear) regression model then produces a
        discontinuity at every hour boundary, which shows up as a sawtooth in
        the adjusted PV forecast. The cyclic encoding is computed from the
        fractional hour (hour + minute/60) so it evolves smoothly within the
        hour and stays continuous across midnight.

        :param df: DataFrame with a DateTime index.
        :type df: pd.DataFrame
        :return: DataFrame with added hour_sin and hour_cos columns.
        :rtype: pd.DataFrame
        """
        if not isinstance(df.index, pd.DatetimeIndex):
            raise ValueError("DataFrame must have a DatetimeIndex to compute cyclic hour features.")
        df = df.copy()
        fractional_hour = df.index.hour + df.index.minute / 60.0
        df["hour_sin"] = np.sin(2 * np.pi * fractional_hour / 24.0)
        df["hour_cos"] = np.cos(2 * np.pi * fractional_hour / 24.0)
        return df

    def adjust_pv_forecast_data_prep(
        self, data: pd.DataFrame, curtailment_series: pd.Series | None = None
    ) -> pd.DataFrame:
        """
        Prepare data for adjusting the photovoltaic (PV) forecast.

        This method aligns the actual PV production data with the forecasted data,
        adds additional features for analysis, and separates the predictors (X)
        from the target variable (y). It utilizes all available valid data
        to maximize production accuracy.

        :param data: A DataFrame containing the actual PV production data and the
            forecasted PV production data.
        :type data: pd.DataFrame
        :param curtailment_series: Optional history of the PV curtailment entity.
            Timesteps where curtailment was active (> 0), plus a one-timestep
            margin on either side, are excluded from the training set: during
            curtailment the measured production is deliberately below the
            achievable PV power, so those samples would teach the model a
            downward bias.
        :type curtailment_series: pd.Series, optional
        :return: DataFrame with data for adjusted PV model train.
        """
        # Extract target and predictor
        self.logger.debug("adjust_pv_forecast_data_prep using data:\n%s", data)
        if self.logger.isEnabledFor(logging.DEBUG) and not self.dry_run:
            self._debug_csv(data, "debug-adjust-pv-forecast-data-prep-input-data.csv")

        P_PV = data[self.var_pv]  # Actual PV production
        p_pv_forecast = data[self.var_pv_forecast]  # Forecasted PV production

        # Ensure data is aligned using the full dataset
        self.data_adjust_pv = pd.concat(
            [P_PV.rename("actual"), p_pv_forecast.rename("forecast")], axis=1
        ).dropna()

        # Exclude curtailed timesteps (issue #1026): measured production during
        # curtailment is deliberately below the achievable PV power. A one-step
        # margin on either side absorbs execution lag between plan and inverter.
        if curtailment_series is not None:
            curtailed = curtailment_series.reindex(self.data_adjust_pv.index).fillna(0.0) > 0.0
            curtailed = (
                curtailed
                | curtailed.shift(1, fill_value=False)
                | curtailed.shift(-1, fill_value=False)
            )
            n_curtailed = int(curtailed.sum())
            if n_curtailed > 0:
                self.logger.info(
                    f"Excluding {n_curtailed} curtailed timesteps (incl. one-step margin) "
                    f"from {len(self.data_adjust_pv)} PV adjustment training samples."
                )
                self.data_adjust_pv = self.data_adjust_pv[~curtailed]

        # Add more features. The raw integer "hour" date feature is deliberately
        # excluded: it is piecewise constant, so at sub-hourly resolution a linear
        # regression model turns it into a jump at every hour boundary (sawtooth).
        # Time of day is encoded by the cyclic hour features and the solar angles.
        self.data_adjust_pv = add_date_features(
            self.data_adjust_pv,
            date_features=["year", "month", "day_of_week", "day_of_year", "day"],
        )
        self.data_adjust_pv = Forecast.add_cyclic_hour_features(self.data_adjust_pv)

        self.data_adjust_pv = Forecast.compute_solar_angles(self.data_adjust_pv, self.lat, self.lon)

        # Features (X) and target (y)
        self.x_adjust_pv = self.data_adjust_pv.drop(columns=["actual"])  # Predictors
        self.y_adjust_pv = self.data_adjust_pv["actual"]  # Target: actual PV production

        self.logger.debug("adjust_pv_forecast_data_prep output data:\n%s", self.data_adjust_pv)
        if self.logger.isEnabledFor(logging.DEBUG) and not self.dry_run:
            self._debug_csv(
                self.data_adjust_pv, "debug-adjust-pv-forecast-data-prep-output-data.csv"
            )

        return self.data_adjust_pv

    async def adjust_pv_forecast_fit(
        self,
        n_splits: int = 5,
        regression_model: str = "LassoRegression",
        debug: bool | None = False,
    ) -> pd.DataFrame:
        """
        Fit a regression model to adjust the photovoltaic (PV) forecast.

        This method uses historical actual and forecasted PV production data, along with
        additional solar and date features, to train a regression model. The model is
        optimized using a grid search with time-series cross-validation.

        :param n_splits: The number of splits for time-series cross-validation, defaults to 5.
        :type n_splits: int, optional
        :param regression_model: The type of regression model to use. See REGRESSION_METHODS \
            in machine_learning_regressor.py for the authoritative list of supported models. \
            Currently: 'LinearRegression', 'RidgeRegression', 'LassoRegression', 'ElasticNet', \
            'KNeighborsRegressor', 'DecisionTreeRegressor', 'SVR', 'RandomForestRegressor', \
            'ExtraTreesRegressor', 'GradientBoostingRegressor', 'AdaBoostRegressor', \
            'MLPRegressor'. Defaults to "LassoRegression".
        :type regression_model: str, optional
        :param debug: If True, the model is not saved to disk, useful for debugging, defaults to False.
        :type debug: bool, optional
        :return: A DataFrame containing the adjusted PV forecast.
        :rtype: pd.DataFrame
        """
        # Get regression model and hyperparameter grid
        mlr = MLRegressor(
            self.data_adjust_pv,
            "adjusted_pv_forecast",
            regression_model,
            list(self.x_adjust_pv.columns),
            list(self.y_adjust_pv.name),
            None,
            self.logger,
        )
        pipeline, param_grid = mlr._get_model_and_params()

        # Time-series split
        tscv = TimeSeriesSplit(n_splits=n_splits)
        grid_search = GridSearchCV(
            pipeline, param_grid, cv=tscv, scoring="neg_mean_squared_error", verbose=0
        )

        # Train model
        await asyncio.to_thread(grid_search.fit, self.x_adjust_pv, self.y_adjust_pv)
        self.model_adjust_pv = grid_search.best_estimator_

        # Calculate and log Time-Series Cross-Validation metrics
        if hasattr(grid_search, "best_score_"):
            cv_rmse = np.sqrt(-grid_search.best_score_)
            self.logger.info(f"PV adjust Time-Series CV RMSE: {cv_rmse:.2f}")

        # Calculate in-sample training metrics for legacy monitoring
        y_pred_train = self.model_adjust_pv.predict(self.x_adjust_pv)
        self.rmse = np.sqrt(mean_squared_error(self.y_adjust_pv, y_pred_train))
        self.r2 = r2_score(self.y_adjust_pv, y_pred_train)

        # Log the in-sample metrics
        self.logger.info(
            f"PV adjust Training metrics (in-sample): RMSE = {self.rmse}, R2 = {self.r2}"
        )

        # Save model. A dry run keeps the model it fitted in memory only: the
        # next live run finds the saved one as it was, and refits it as it would have.
        if not debug and not self.dry_run:
            filename = "adjust_pv_regressor.pkl"
            filename_path = self.emhass_conf["data_path"] / filename
            # Whole, so a run loading the model at the same moment never reads half of it.
            await state_files.save_signed(
                self.model_adjust_pv,
                state_files.KIND_ADJUST_PV,
                self.emhass_conf,
                filename_path,
                self.logger,
            )

    def adjust_pv_forecast_predict(self, forecasted_pv: pd.DataFrame) -> pd.DataFrame:
        """
        Predict the adjusted photovoltaic (PV) forecast.

        This method uses the trained regression model to predict the adjusted PV forecast
        based on new forecasted PV data passed as input. It applies additional features
        such as date and solar angles to the forecasted PV production data before making
        predictions. The solar elevation is used to avoid negative values and to fix
        values at the beginning and end of the day.

        :param forecasted_pv: A DataFrame containing the forecasted PV production data.
                            It must have a DateTime index and a column named "forecast".
        :type forecasted_pv: pd.DataFrame
        :return: A DataFrame containing the adjusted PV forecast with additional features.
        :rtype: pd.DataFrame
        """
        # Ensure the input DataFrame has the required structure
        if "forecast" not in forecasted_pv.columns:
            raise ValueError("The input DataFrame must contain a 'forecast' column.")

        forecast_data = forecasted_pv.copy()

        # Prepare the forecasted PV data (same feature set as the fit side:
        # calendar features without the raw hour, plus the cyclic hour encoding)
        forecast_data = add_date_features(
            forecast_data,
            date_features=["year", "month", "day_of_week", "day_of_year", "day"],
        )
        forecast_data = Forecast.add_cyclic_hour_features(forecast_data)
        forecast_data = Forecast.compute_solar_angles(forecast_data, self.lat, self.lon)

        # Predict the adjusted forecast
        forecast_data["adjusted_forecast"] = self.model_adjust_pv.predict(forecast_data)

        # The model, as in the fit, sees the solar angles at the step start. The weighting below
        # uses the highest elevation of the step when the forecast is the mean over each step: a
        # step that starts before the sunrise has a positive mean. Otherwise it is the step start.
        weighting_elevation = forecast_data["solar_elevation"]
        if self._pv_forecast_is_step_mean:
            step_end = get_solarposition(
                forecast_data.index + pd.Timedelta(self.freq), self.lat, self.lon
            )["elevation"]
            weighting_elevation = np.maximum(weighting_elevation.to_numpy(), step_end.to_numpy())
        forecast_data["weighting_elevation"] = weighting_elevation

        # Apply solar elevation weighting only for specific cases
        def apply_weighting(row):
            if row["weighting_elevation"] <= 0:  # Nighttime or negative solar elevation
                return 0
            elif (
                row["weighting_elevation"]
                < self.optim_conf["adjusted_pv_solar_elevation_threshold"]
            ):  # Early morning or late evening
                return max(
                    row["adjusted_forecast"]
                    * (
                        row["weighting_elevation"]
                        / self.optim_conf["adjusted_pv_solar_elevation_threshold"]
                    ),
                    0,
                )
            else:  # Daytime with sufficient solar elevation
                return row["adjusted_forecast"]

        forecast_data["adjusted_forecast"] = forecast_data.apply(apply_weighting, axis=1)

        # Clamp to non-negative: PV power is physically >= 0, but the daytime branch
        # above returns the raw regression output (e.g. Lasso is unconstrained and can
        # extrapolate below zero on cloudy days after sunny training history). See #521.
        forecast_data["adjusted_forecast"] = forecast_data["adjusted_forecast"].clip(lower=0)

        self.logger.debug("adjust_pv_forecast_predict forecast data:\n%s", forecast_data)
        if self.logger.isEnabledFor(logging.DEBUG) and not self.dry_run:
            self._debug_csv(forecast_data, "debug-adjust-pv-forecast-predict-forecast-data.csv")

        # Return the DataFrame with the adjusted forecast
        return forecast_data

    def get_forecast_days_csv(self, timedelta_days: int | None = 1) -> pd.date_range:
        r"""
        Get the date range vector of forecast dates that will be used when loading a CSV file.

        The configured forecast horizon and any CSV extension are local calendar-day
        counts resolved once from the frozen forecast start.

        :return: The forecast dates vector
        :rtype: pd.date_range

        """
        # Reuse the start stamp frozen in __init__ rather than reading the clock
        # again. Data prep between the two calls takes seconds, so a re-read that
        # lands the other side of a rounding boundary builds a grid one step off
        # from the one df_final is indexed on, and the strict lookup in
        # _extract_daily_forecast then raises KeyError (issue #1076). The
        # start itself is rounded once per request (get_forecast_start), by
        # treat_runtimeparams or, without it, in __init__.
        start_forecast_csv = self.start_forecast
        total_days = self.optim_conf["delta_forecast_daily"].days + int(timedelta_days or 0)
        end_forecast_csv = add_local_calendar_days(
            start_forecast_csv,
            total_days,
            self.time_zone,
        )
        forecast_dates_csv = pd.date_range(
            start=start_forecast_csv,
            end=end_forecast_csv - self.freq,
            freq=self.freq,
            tz=self.time_zone,
        )
        if (
            self.params is not None
            and "prediction_horizon" in list(self.params["passed_data"].keys())
            and self.params["passed_data"]["prediction_horizon"] is not None
        ):
            forecast_dates_csv = forecast_dates_csv[
                0 : self.params["passed_data"]["prediction_horizon"]
            ]
        return forecast_dates_csv

    def _load_forecast_data(
        self,
        csv_path: str,
        data_list: list | None,
        forecast_dates_csv: pd.date_range,
    ) -> pd.DataFrame:
        """
        Helper to load and format forecast data from a CSV file or a list.
        """
        if csv_path is None:
            data_dict = {"ts": forecast_dates_csv, "yhat": data_list}
            df_csv = pd.DataFrame.from_dict(data_dict)
            df_csv.index = forecast_dates_csv
            df_csv = df_csv.drop(["ts"], axis=1)
        else:
            if not os.path.exists(csv_path):
                csv_path = state_files.input_dir(self.emhass_conf) / csv_path
            df_csv = pd.read_csv(
                state_files.input_source(self.emhass_conf, csv_path),
                header=None,
                names=["ts", "yhat"],
            )
            # Check if first column is a valid datetime
            first_col = df_csv.iloc[:, 0]
            # utc=True so local ISO timestamps spanning a DST change (two UTC offsets) are
            # recognised, consistent with the parse below.
            if pd.to_datetime(first_col, errors="coerce", utc=True).notna().all():
                df_csv["ts"] = pd.to_datetime(df_csv["ts"], utc=True)
                df_csv.set_index("ts", inplace=True)
                df_csv.index = df_csv.index.tz_convert(self.time_zone)
            else:
                df_csv.index = forecast_dates_csv
                df_csv = df_csv.drop(["ts"], axis=1)
        if df_csv.index.nunique() < 2:
            # No time step to read from one row: the grid has a single step
            raise RuntimeParamError(ONE_STEP_FORECAST_REFUSED)
        df_csv = set_df_index_freq(df_csv)
        return df_csv

    def _extract_daily_forecast(
        self,
        day: int,
        df_timing: pd.DataFrame,
        df_csv: pd.DataFrame,
        csv_path: str,
        list_and_perfect: bool,
    ) -> pd.DataFrame:
        """
        Helper to extract a specific day's forecast data based on timing configuration.
        """
        # Find the start and end indices for the specific day in the timing DataFrame
        day_mask = df_timing.index.day == day
        day_indices = [i for i, x in enumerate(day_mask) if x]
        first_elm_index = day_indices[0]
        last_elm_index = day_indices[-1]
        # Define the target forecast index based on the timing DataFrame
        fcst_index = pd.date_range(
            start=df_timing.index[first_elm_index],
            end=df_timing.index[last_elm_index],
            freq=df_timing.index.freq,
        )
        # Extract data
        if csv_path is None and list_and_perfect:
            # Perfect optimization applies one daily profile to every historical day by
            # time of day, so selection by wall-clock time is intentional here. Each target
            # step takes the profile value of its own wall time (both passes of a repeated
            # hour share it, a skipped hour has no step); steps the profile does not cover
            # are left out and filled from the nearest step by the merge below.
            minute_of_day = df_csv.index.hour * 60 + df_csv.index.minute
            profile = df_csv[~minute_of_day.duplicated()]
            profile = profile.set_axis(minute_of_day[~minute_of_day.duplicated()])
            wall_times = fcst_index.hour * 60 + fcst_index.minute
            covered = wall_times.isin(profile.index)
            if not covered.all():
                self.logger.debug(
                    "%d step(s) have no profile value at their wall time; the nearest one is used",
                    int((~covered).sum()),
                )
            return pd.DataFrame(profile.loc[wall_times[covered]].values, index=fcst_index[covered])
        # Otherwise every target instant is looked up exactly, by UTC instant. A wall-clock
        # filter (between_time) would drop or double the repeated hour of a fall-back day.
        return pd.DataFrame(self._values_at_instants(df_csv, fcst_index), index=fcst_index)

    @staticmethod
    def _values_at_instants(df: pd.DataFrame, instants: pd.DatetimeIndex) -> np.ndarray:
        """Return ``df`` values at ``instants``, matching on the absolute UTC instant.

        The lookup is strict: a missing instant raises ``KeyError``. Matching on UTC keeps
        both occurrences of a repeated local time distinct and does not depend on whether the
        two indexes carry pytz or zoneinfo time zones.
        """
        if df.index.tz is None or instants.tz is None:
            return df.loc[instants, :].values
        by_utc = df.set_axis(df.index.tz_convert("UTC"), axis="index")
        return by_utc.loc[instants.tz_convert("UTC"), :].values

    def get_forecast_out_from_csv_or_list(
        self,
        df_final: pd.DataFrame,
        forecast_dates_csv: pd.date_range,
        csv_path: str,
        data_list: list | None = None,
        list_and_perfect: bool | None = False,
    ) -> pd.DataFrame:
        r"""
        Get the forecast data as a DataFrame from a CSV file or a list.

        The CSV file has no header. If every first-column value parses as a timestamp (a value
        without a UTC offset is read as UTC), the rows are matched to the grid by UTC instant;
        otherwise the values are assigned positionally to ``forecast_dates_csv``. A step more
        than one source step beyond the span of the source takes the closest row and logs a
        warning.

        :param df_final: The DataFrame containing the input data.
        :type df_final: pd.DataFrame
        :param forecast_dates_csv: The forecast dates vector
        :type forecast_dates_csv: pd.date_range
        :param csv_path: The path to the CSV file
        :type csv_path: str
        :return: The data from the CSV file
        :rtype: pd.DataFrame

        """
        # Load the source data (df_csv)
        df_csv = self._load_forecast_data(csv_path, data_list, forecast_dates_csv)
        # Configure timing source (df_timing) and iteration list
        if csv_path is None or list_and_perfect:
            df_final = set_df_index_freq(df_final)
            df_timing = copy.deepcopy(df_final)
            days_list = df_final.index.day.unique().tolist()
        else:
            df_timing = copy.deepcopy(df_csv)
            days_list = df_csv.index.day.unique().tolist()
        # Iterate over days and collect forecast parts
        forecast_parts = []
        for day in days_list:
            daily_df = self._extract_daily_forecast(
                day, df_timing, df_csv, csv_path, list_and_perfect
            )
            forecast_parts.append(daily_df)
        if forecast_parts:
            forecast_out = pd.concat(forecast_parts, axis=0)
        else:
            forecast_out = pd.DataFrame()
        if not forecast_out.empty and forecast_out.index.dtype != df_final.index.dtype:
            if forecast_out.index.tz is not None and df_final.index.tz is not None:
                # Same instants, expressed in df_final's zone. astype() with a zone name can
                # swap a pytz index for a zoneinfo one (pandas 3) and break label lookups.
                forecast_out.index = forecast_out.index.tz_convert(df_final.index.tz).as_unit(
                    df_final.index.unit
                )
            else:
                forecast_out.index = forecast_out.index.astype(df_final.index.dtype)
        if len(forecast_out) > 1 and len(df_final):
            # A source coarser than the step, or a few minutes off the grid, is held/matched
            # by merge_asof(nearest) as intended. Only steps beyond the source's span (plus
            # one source step) are a coverage gap worth a warning.
            source_step = forecast_out.index.to_series().diff().median()
            uncovered = (df_final.index < forecast_out.index.min() - source_step) | (
                df_final.index > forecast_out.index.max() + source_step
            )
            if uncovered.any():
                # merge_asof(nearest) below still fills these steps from the closest source
                # row (the established hold behaviour); make that visible instead of silent.
                self.logger.warning(
                    "The forecast source does not cover %d of %d time steps (%s to %s); "
                    "the nearest available value is used for them.",
                    int(uncovered.sum()),
                    len(df_final),
                    df_final.index[uncovered][0],
                    df_final.index[uncovered][-1],
                )
        # Merge with final DataFrame to align indices
        merged = pd.merge_asof(
            df_final.sort_index(),
            forecast_out.sort_index(),
            left_index=True,
            right_index=True,
            direction="nearest",
        )
        # Keep only forecast_out columns
        forecast_out = merged[forecast_out.columns]
        return forecast_out

    @staticmethod
    def resample_data(data, freq, current_freq):
        r"""
        Resample a DataFrame with a custom frequency.

        :param data: Original time series data with a DateTimeIndex.
        :type data: pd.DataFrame
        :param freq: Desired frequency for resampling (e.g., pd.Timedelta("10min")).
        :type freq: pd.Timedelta
        :return: Resampled data at the specified frequency.
        :rtype: pd.DataFrame
        """
        if freq > current_freq:
            # Downsampling
            # Use 'mean' to aggregate or choose other options ('sum', 'max', etc.)
            resampled_data = data.resample(freq).mean()
        elif freq < current_freq:
            # Upsampling
            # Use 'asfreq' to create empty slots, then interpolate
            resampled_data = data.resample(freq).asfreq()
            resampled_data = resampled_data.interpolate(method="time")
        else:
            # No resampling needed
            resampled_data = data.copy()
        return resampled_data

    @staticmethod
    def get_typical_load_forecast(data, forecast_date):
        r"""
        Forecast the load profile for the next day based on historic data.

        :param data: A DataFrame with a DateTimeIndex containing the historic load data.
                    Must include a 'load' column.
        :type data: pd.DataFrame
        :param forecast_date: The date for which the forecast will be generated.
        :type forecast_date: pd.Timestamp
        :return: A Series with the forecasted load profile for the next day and a list of days used
                to calculate the forecast.
        :rtype: tuple (pd.Series, list)
        """
        # Ensure the 'load' column exists
        if "load" not in data.columns:
            raise ValueError("Data must have a 'load' column.")
        # Filter historic data for the same month and day of the week
        month = forecast_date.month
        day_of_week = forecast_date.dayofweek
        historic_data = data[(data.index.month == month) & (data.index.dayofweek == day_of_week)]
        used_days = np.unique(historic_data.index.date)
        # Align all historic data to the forecast day
        aligned_data = []
        for day in used_days:
            daily_data = data[data.index.date == pd.Timestamp(day).date()]
            aligned_daily_data = daily_data.copy()
            aligned_daily_data.index = aligned_daily_data.index.map(
                lambda x: x.replace(
                    year=forecast_date.year,
                    month=forecast_date.month,
                    day=forecast_date.day,
                )
            )
            aligned_data.append(aligned_daily_data)
        # Combine all aligned historic data into a single DataFrame
        combined_data = pd.concat(aligned_data)
        # Compute the mean load for each timestamp
        forecast = combined_data.groupby(combined_data.index).mean()
        return forecast, used_days

    @staticmethod
    def get_naive_load_forecast(
        history: pd.Series,
        forecast_dates: pd.DatetimeIndex,
        tolerance: pd.Timedelta = pd.Timedelta(0),
        logger: logging.Logger | None = None,
        n_days: int = 1,
    ) -> pd.Series:
        r"""
        Naive 1-day persistence: forecast each step with the load seen at the same time of day.

        With ``n_days`` above 1 (the ``week_mean`` method uses 7) the forecast is the mean
        of that time of day over the ``n_days`` most recent days that have it, which evens
        out what was particular to yesterday. Days are picked with the rules below, so a
        gap or a DST change takes one day further back, and a history with fewer days gives
        the mean of the days there are.

        The value for a forecast timestamp ``t`` is the observation at the same local
        wall-clock time ``n`` calendar days earlier, ``n >= 1`` being the smallest
        number of days for which that time is already in the history. Any horizon
        (shorter or longer than one day) thus repeats the most recent day of history
        aligned on the time of day. When the forecast starts right after the last
        observation and spans one day, this is the plain "last 24 h carried forward".

        Calendar days are used, like ``delta_forecast_daily``, so across a DST change
        07:00 is still forecast from 07:00. A wall-clock time that is missing on that
        day (a gap in the history, or a time that did not exist or occurred twice
        because of a DST change) is taken from the day before instead. If no earlier
        day has it either (history too short), the observation nearest to
        ``t - n * 24h`` is used and a warning is logged, so no NaN is returned.

        :param history: Observed load with a tz-aware DatetimeIndex, oldest first.
        :type history: pd.Series
        :param forecast_dates: The tz-aware timestamps to forecast.
        :type forecast_dates: pd.DatetimeIndex
        :param tolerance: Maximum distance between a wanted past timestamp and the \
            history sample used for it, defaults to 0 (exact match only).
        :type tolerance: pd.Timedelta, optional
        :param logger: Optional logger for the history-too-short warning.
        :type logger: logging.Logger, optional
        :param n_days: Number of past days to average at each time of day, defaults to 1 \
            (the load of the most recent day).
        :type n_days: int, optional
        :return: The forecast values indexed by ``forecast_dates``.
        :rtype: pd.Series
        """
        history = history.dropna()
        one_day = pd.Timedelta(days=1)
        tz = forecast_dates.tz
        wall_clock = forecast_dates.tz_localize(None)
        last_wall_clock = history.index[-1].tz_convert(tz).tz_localize(None)
        days_back = np.maximum(1, np.ceil((wall_clock - last_wall_clock) / one_day))
        first_wall_clock = history.index[0].tz_convert(tz).tz_localize(None)
        # Calendar days covered, not 24 h spans: a spring-forward day lasts 23 h.
        history_days = (last_wall_clock.normalize() - first_wall_clock.normalize()).days + 1
        total = np.zeros(len(forecast_dates))
        found = np.zeros(len(forecast_dates), dtype=int)
        for extra_days in range(history_days + 1):
            source = (wall_clock - pd.to_timedelta(days_back + extra_days, unit="D")).tz_localize(
                tz, ambiguous="NaT", nonexistent="NaT"
            )
            values = history.reindex(source, method="nearest", tolerance=tolerance).to_numpy()
            take = ~np.isnan(values) & (found < n_days)
            total[take] += values[take]
            found[take] += 1
            if (found == n_days).all():
                break
        yhat = np.full(len(forecast_dates), np.nan)
        yhat[found > 0] = total[found > 0] / found[found > 0]
        missing = np.isnan(yhat)
        if missing.any():
            if logger:
                logger.warning(
                    f"Naive load forecast: no same-time-of-day history for {missing.sum()} of "
                    f"{len(yhat)} forecast steps, using the nearest available observation."
                )
            nearest = history.reindex(
                forecast_dates - pd.to_timedelta(days_back, unit="D"), method="nearest"
            )
            yhat[missing] = nearest.to_numpy()[missing]
        return pd.Series(yhat, index=forecast_dates)

    async def _prepare_hass_load_data(
        self, days_min_load_forecast: int, method: str
    ) -> pd.DataFrame | bool:
        """Helper to retrieve and prepare load data from Home Assistant."""
        self.logger.info(f"Retrieving data from hass for load forecast using method = {method}")
        var_list = [self.var_load]
        var_replace_zero = None
        var_interp = [self.var_load]
        # Pass the configured time zone so the retrieved index stays tz-aware: with None,
        # the websocket statistics path runs the index through tz_convert(None), which
        # strips the tz entirely and later crashes the weather covariate horizon build.
        time_zone_load_forecast = self.time_zone
        rh = RetrieveHass(
            self.retrieve_hass_conf["hass_url"],
            self.retrieve_hass_conf["long_lived_token"],
            self.freq,
            time_zone_load_forecast,
            self.params,
            self.emhass_conf,
            self.logger,
        )
        # Buckets ending after this instant were still running when the history was read,
        # however long the retrieval or the following steps take.
        self._load_observed_until = pd.Timestamp.now(tz="UTC")
        if self.get_data_from_file:
            loaded = await state_files.load_history(self.emhass_conf, "test_df_final.pkl")
            rh.df_final, days_list, var_list, rh.ha_config = loaded
            self.var_load = var_list[0]
            self.retrieve_hass_conf["sensor_power_load_no_var_loads"] = self.var_load
            var_interp = [var_list[0]]
            self.var_list = [var_list[0]]
            rh.var_list = self.var_list
            self.var_load_new = self.var_load + "_positive"
        else:
            days_list = get_days_list(days_min_load_forecast)
            if not await rh.get_data(
                days_list, var_list, hold_unchanged_tail=(method == "mlforecaster")
            ):
                return False
        # Interpolation below fills unavailable intervals; remember them so the ML path
        # does not take them for observed history.
        self._load_unavailable = getattr(rh, "unavailable_buckets", {}).get(self.var_load)
        if not rh.prepare_data(
            self.retrieve_hass_conf["sensor_power_load_no_var_loads"],
            load_negative=self.retrieve_hass_conf["load_negative"],
            set_zero_min=self.retrieve_hass_conf["set_zero_min"],
            var_replace_zero=var_replace_zero,
            var_interp=var_interp,
        ):
            return False
        # Handle Stale CSV Headers / Default Name Mismatch
        df = rh.df_final.copy()
        # Check if the expected new variable name exists
        if self.var_load_new not in df.columns:
            self.logger.warning(
                f"Target variable {self.var_load_new} not found in prepared data columns: {df.columns}"
            )
            # Check for default name with positive suffix (Most common case)
            default_name_pos = "sensor.power_load_no_var_loads_positive"
            if default_name_pos in df.columns:
                self.logger.warning(
                    f"Found default '{default_name_pos}'. Renaming to '{self.var_load_new}' to fix mismatch."
                )
                df = df.rename(columns={default_name_pos: self.var_load_new})
            # Check for default name without suffix
            elif "sensor.power_load_no_var_loads" in df.columns:
                self.logger.warning(
                    f"Found default 'sensor.power_load_no_var_loads'. Renaming to '{self.var_load_new}'."
                )
                df = df.rename(columns={"sensor.power_load_no_var_loads": self.var_load_new})
            # Fallback: If dataframe has only 1 column, assume it is the load
            elif len(df.columns) == 1:
                found_col = df.columns[0]
                self.logger.warning(
                    f"Data has single column '{found_col}'. Assuming it is the load and renaming."
                )
                df = df.rename(columns={found_col: self.var_load_new})
        return df[[self.var_load_new]]

    async def _get_load_forecast_typical(self) -> pd.DataFrame | Literal[False]:
        """Helper to generate typical load forecast. False when its data file is refused."""
        model_type = "long_train_data"
        try:
            data, _, _, _ = await state_files.load_history(self.emhass_conf, model_type + ".pkl")
        except state_files.UntrustedPickle as exc:
            self.logger.error(
                "%s. Copy the long_train_data.pkl that ships with EMHASS into the data folder",
                exc,
            )
            return False
        # Handle Stale Headers in PKL file
        if self.var_load not in data.columns:
            self.logger.warning(f"Variable {self.var_load} not found in {model_type}.pkl")
            # Check for the old default name
            default_load = "sensor.power_load_no_var_loads"
            if default_load in data.columns:
                self.logger.warning(
                    f"Found legacy column '{default_load}' in pickle. Renaming to '{self.var_load}'"
                )
                data = data.rename(columns={default_load: self.var_load})
        # Ensure the data index is timezone-aware
        data.index = (
            data.index.tz_localize(
                self.forecast_dates.tz,
                ambiguous="infer",
                nonexistent="shift_forward",
            )
            if data.index.tz is None
            else data.index.tz_convert(self.forecast_dates.tz)
        )
        data = data[[self.var_load]]
        current_freq = pd.Timedelta("30min")
        if self.freq != current_freq:
            data = Forecast.resample_data(data, self.freq, current_freq)
        dates_list = np.unique(self.forecast_dates.date).tolist()
        forecast = pd.DataFrame()
        for date in dates_list:
            forecast_date = pd.Timestamp(date)
            data.columns = ["load"]
            forecast_tmp, used_days = Forecast.get_typical_load_forecast(data, forecast_date)
            self.logger.debug(f"Using {len(used_days)} days of data to generate the forecast.")
            if len(forecast) == 0:
                forecast = forecast_tmp
            else:
                forecast = pd.concat([forecast, forecast_tmp], axis=0)
        forecast_out = forecast.loc[forecast.index.intersection(self.forecast_dates)]
        if len(forecast_out) != len(self.forecast_dates):
            # The 30-minute typical profile, resampled to the step, has no value at some
            # of the run's forecast times
            raise RuntimeParamError(TYPICAL_FORECAST_REFUSED)
        forecast_out.index = self.forecast_dates
        forecast_out.index.name = "ts"
        max_power = self.plant_conf["maximum_power_from_grid"]
        # Normalize list/array inputs to a Series aligned with forecast index
        if isinstance(max_power, list | tuple | np.ndarray):
            # Validate length to prevent confusing errors later
            if len(max_power) != len(forecast_out):
                raise ValueError(
                    f"The length of 'maximum_power_from_grid' ({len(max_power)}) "
                    f"does not match the forecast horizon length ({len(forecast_out)})."
                )
            # Create Series for explicit temporal alignment
            scaling_factor = pd.Series(max_power, index=forecast_out.index)
        else:
            # Assume scalar (int/float)
            scaling_factor = max_power
        # Apply scaling
        # The '9000' divisor appears to be a normalization constant specific to the 'typical' model data
        forecast_out["load"] = forecast_out["load"] * scaling_factor / 9000
        return forecast_out.rename(columns={"load": "yhat"})

    def _get_load_forecast_naive(self, df: pd.DataFrame, n_days: int = 1) -> pd.DataFrame:
        """Helper for naive and week_mean forecast, see ``get_naive_load_forecast``."""
        yhat = Forecast.get_naive_load_forecast(
            df.iloc[:, 0],
            self.forecast_dates,
            tolerance=self.freq / 2,
            logger=self.logger,
            n_days=n_days,
        )
        return yhat.to_frame(name="yhat")

    async def _build_weather_future(
        self, data_last_window: pd.DataFrame, mlf, steps: int | None = None
    ) -> pd.DataFrame | None:
        """Build the future-weather DataFrame required by a weather-trained MLForecaster.

        Returns a DataFrame covering ``steps`` future intervals when supplied;
        otherwise uses the model's existing lag-based horizon. The default preserves
        standalone ``forecast-model-predict`` behaviour. Returns None when weather
        covariates are not configured or there is no last window.

        Factoring out this block avoids identical horizon-construction code in both
        ``_get_load_forecast_ml`` and ``command_line.forecast_model_predict``.

        :param data_last_window: The last observed window; its tail index + ``freq`` anchors the \
            future date range.
        :type data_last_window: pd.DataFrame
        :param mlf: A fitted (and optionally tuned) ``MLForecaster`` instance.
        :param steps: Optional optimization-grid horizon in timesteps.
        :return: Future weather DataFrame, or None.
        :rtype: pd.DataFrame | None
        """
        if data_last_window is None:
            return None
        weather_features = list(getattr(mlf, "weather_features", []) or [])
        if not weather_features:
            return None
        # Resolve the index frequency — DatetimeIndex.freq can be None when the index was
        # constructed without an explicit freq (e.g. after a reindex or iloc slice).
        window_freq = data_last_window.index.freq
        if window_freq is None:
            window_freq = pd.tseries.frequencies.to_offset(pd.infer_freq(data_last_window.index))
        if window_freq is None:
            raise ValueError(
                "_build_weather_future: could not infer a regular frequency from "
                "data_last_window.index — ensure the index has a uniform step size."
            )
        if steps is None:
            steps = mlf.lags_opt if getattr(mlf, "is_tuned", False) else mlf.num_lags
        future_index = pd.date_range(
            start=data_last_window.index[-1] + window_freq,
            periods=steps,
            freq=window_freq,
        )
        # get_weather_covariates subtracts a tz-aware "now" from this index, so it must be
        # tz-aware; date_range inherits tz-naivety from data_last_window's index.
        future_index = (
            future_index.tz_localize(
                self.time_zone,
                ambiguous="infer",
                nonexistent="shift_forward",
            )
            if future_index.tz is None
            else future_index.tz_convert(self.time_zone)
        )
        return await self.get_weather_covariates(future_index, weather_features)

    async def _load_mlf_model(self, mlf, debug: bool) -> MLForecaster | bool:
        """Resolve the MLForecaster instance to use for the load forecast.

        In production (``debug=False``) the model is read from the saved pickle
        file; in debug/unit-test mode the passed ``mlf`` object is used as-is.
        Returns False when the pickle file is missing.
        """
        if debug:
            return mlf
        model_type = self.params["passed_data"]["model_type"]
        filename = model_type + "_mlf.pkl"
        filename_path = data_file_path(self.emhass_conf["data_path"], filename)
        if not filename_path.is_file():
            self.logger.error(
                "The ML forecaster file was not found, please run a model fit method before this predict method"
            )
            return False
        try:
            return await state_files.load_trusted_file(
                filename_path, state_files.KIND_MLFORECASTER, self.emhass_conf
            )
        except state_files.UntrustedPickle as exc:
            self.logger.error("%s. Run forecast-model-fit to fit it again", exc)
            return False
        except (ImportError, AttributeError) as exc:
            self.logger.error(MLForecaster.OTHER_VERSION_TEXT, filename, exc)
            return False

    @staticmethod
    def _mlf_window_size(mlf) -> int:
        """Return the number of observed samples the fitted model needs as its last window.

        skforecast's ``forecaster.window_size`` is authoritative: it equals the
        largest lag, which can exceed ``len(lags)`` when the lags are not
        contiguous. Fall back to ``lags_opt``/``num_lags`` for model objects
        without a fitted forecaster attached.
        """
        window_size = getattr(getattr(mlf, "forecaster", None), "window_size", None)
        if window_size is None and getattr(mlf, "is_tuned", False):
            window_size = getattr(mlf, "lags_opt", None)
        if window_size is None:
            window_size = mlf.num_lags
        return int(window_size)

    def _mlf_required_history_days(self, mlf, days_min_load_forecast: int) -> int:
        """Days of history to retrieve so the model's last window can be filled.

        Sized from the model's real lag requirement at the optimization time
        step, never below ``days_min_load_forecast``. One extra day covers
        DST-short days and minor recorder gaps.
        """
        window_size = self._mlf_window_size(mlf)
        samples_per_day = max(1, int(pd.Timedelta(days=1) / self.freq))
        needed_days = math.ceil(window_size / samples_per_day) + 1
        return max(days_min_load_forecast, needed_days)

    def _prepare_ml_last_window(self, df: pd.DataFrame, mlf):
        """Validate the observed history and cut the ML last window from it.

        Returns ``(last_window, first_needed, warm_up, phase_shift)`` or None when the
        history cannot be placed reliably on the optimization grid (the reason is logged).
        """
        data_last_window = copy.deepcopy(df)
        data_last_window = data_last_window.rename(columns={self.var_load_new: self.var_load})
        if (
            not isinstance(data_last_window.index, pd.DatetimeIndex)
            or data_last_window.index.tz is None
            or not data_last_window.index.is_monotonic_increasing
            or not data_last_window.index.is_unique
        ):
            self.logger.error("ML load history requires an ordered, unique, timezone-aware index")
            return None

        forecast_start = self.forecast_dates[0]
        if forecast_start.tzinfo is None:
            self.logger.error("ML optimization forecast grid must be timezone-aware")
            return None
        # Only completed buckets before the forecast start are observations. The
        # start can be rounded up past now (method_ts_round), leaving the bucket
        # just before it still running; the model then predicts that many extra
        # steps from the last completed bucket and they are dropped below.
        now = getattr(self, "_load_observed_until", None) or pd.Timestamp.now(tz="UTC")
        warm_up = 0 if forecast_start <= now else math.ceil((forecast_start - now) / self.freq)
        first_needed = forecast_start - warm_up * self.freq
        history_utc = data_last_window.index.tz_convert("UTC")
        data_last_window = data_last_window.loc[
            history_utc + self.freq <= first_needed.tz_convert("UTC")
        ]
        window_size = self._mlf_window_size(mlf)
        if len(data_last_window) < window_size:
            self.logger.error(
                "Not enough load history to fill the ML forecaster's last window: "
                f"the model needs {window_size} samples at {self.freq} "
                f"but only {len(data_last_window)} were retrieved. Check that the "
                "Home Assistant recorder (or database) retains at least "
                f"{self._mlf_required_history_days(mlf, 0)} days of history for "
                f"{self.retrieve_hass_conf['sensor_power_load_no_var_loads']}."
            )
            return None

        # The last window must be a regular run of whole steps ending less than
        # one step before the last completed grid step. A sub-step difference is
        # only the bucket phase of the retrieval backend (REST buckets sit on UTC
        # multiples, websocket ones on local multiples, which differ in zones with
        # a non-whole-hour UTC offset); it is a constant that is applied to the
        # predictions, and only when the samples sit on a backend bucket lattice
        # (UTC multiples for REST/InfluxDB/VictoriaMetrics, local wall-clock
        # multiples for WebSocket statistics). Anything else, or a full step or
        # more, is missing or stale history.
        actual_window = data_last_window.index[-window_size:].tz_convert("UTC")
        phase_shift = (first_needed - self.freq).tz_convert("UTC") - actual_window[-1]
        last_sample = actual_window[-1]
        on_known_lattice = (
            last_sample.value % self.freq.value == 0
            or last_sample.tz_convert(self.time_zone).tz_localize(None).value % self.freq.value == 0
        )
        if not (
            (actual_window[1:] - actual_window[:-1] == self.freq).all()
            and pd.Timedelta(0) <= phase_shift < self.freq
            and (not phase_shift or on_known_lattice)
        ):
            self.logger.error(
                "ML load history is missing, stale or irregular: the last %d "
                "samples must be consecutive and end within one step of %s, "
                "immediately before the optimization start %s; "
                "last retrieved sample is %s. Refusing to shift predictions.",
                window_size,
                first_needed - self.freq,
                first_needed,
                data_last_window.index[-1],
            )
            return None
        unavailable = getattr(self, "_load_unavailable", None)
        if unavailable is not None and actual_window.isin(unavailable).any():
            self.logger.error(
                "ML load history is missing, stale or irregular: %s was unavailable or "
                "unknown during %d of the last %d samples, which would be interpolated "
                "into the model's input. Refusing to forecast from invented observations.",
                self.var_load,
                actual_window.isin(unavailable).sum(),
                window_size,
            )
            return None
        if phase_shift:
            self.logger.info(
                "ML load history buckets sit %s before the optimization grid; "
                "each grid step is the time-weighted mean of the two predicted buckets it overlaps.",
                phase_shift,
            )
        # Restore the verified regular frequency for skforecast's recursive
        # exogenous date grid; recorder-prepared indexes may have freq=None.
        data_last_window = data_last_window.iloc[-window_size:].asfreq(self.freq)
        return data_last_window, first_needed, warm_up, phase_shift

    async def _get_load_forecast_ml(
        self, df: pd.DataFrame, use_last_window: bool, mlf, debug: bool
    ) -> pd.DataFrame | bool:
        """Predict on the real optimization grid, never by relabelling ML timestamps.

        The optimization path uses the forecast's actual local-calendar-day grid;
        saved-model lags size the *history* window, not the number of predictions.
        Standalone/model-test behaviour without a live last window stays unchanged.
        """
        data_last_window = None
        steps = None
        phase_shift = pd.Timedelta(0)
        warm_up = 0
        if use_last_window:
            prepared = self._prepare_ml_last_window(df, mlf)
            if prepared is None:
                return False
            data_last_window, first_needed, warm_up, phase_shift = prepared
            # Predictions sit on the history's own bucket lattice, ``phase_shift`` before the
            # grid; with a phase one more step is predicted to blend onto the grid below.
            steps = len(self.forecast_dates) + warm_up + (1 if phase_shift else 0)
            expected_index = pd.date_range(
                start=first_needed - phase_shift, periods=steps, freq=self.freq
            )

        # Exogenous weather must cover exactly the same future grid as the
        # predictor, including the repeated hour of an autumn DST change.
        weather_future = await self._build_weather_future(data_last_window, mlf, steps=steps)
        if use_last_window:
            forecast_out = await mlf.predict(
                data_last_window, weather_future=weather_future, steps=steps
            )
        else:
            # Preserve the existing explicit model-training/debug prediction mode.
            forecast_out = await mlf.predict(data_last_window, weather_future=weather_future)

        if use_last_window:
            if (
                not isinstance(forecast_out, pd.Series)
                or not isinstance(forecast_out.index, pd.DatetimeIndex)
                or forecast_out.index.tz is None
                or len(forecast_out) != steps
                or not forecast_out.index.is_unique
                or not forecast_out.index.tz_convert("UTC").equals(expected_index.tz_convert("UTC"))
            ):
                self.logger.error(
                    "ML prediction timestamps/count do not match the optimization grid: "
                    "expected %d steps from %s to %s; got %s steps. "
                    "Refusing positional timestamp reassignment.",
                    steps,
                    expected_index[0],
                    expected_index[-1],
                    len(forecast_out) if forecast_out is not None else 0,
                )
                return False
            if phase_shift:
                # A grid step overlaps two buckets of the history lattice: the one starting
                # ``phase_shift`` before it and the next. Each prediction is the mean over its
                # own bucket (with its own covariates), so the grid step is their time-weighted
                # mean; nothing is relabelled.
                weight = phase_shift / self.freq
                forecast_out = pd.Series(
                    (1 - weight) * forecast_out.to_numpy()[:-1]
                    + weight * forecast_out.to_numpy()[1:],
                    index=forecast_out.index[:-1] + phase_shift,
                )
            # Match by actual UTC instant, retaining the optimization site's
            # timezone for downstream PV/load dataframe joins.
            forecast_out = forecast_out.tz_convert(self.forecast_dates.tz)
            return forecast_out.iloc[warm_up:].loc[self.forecast_dates].rename("yhat").to_frame()

        # Legacy explicit non-live/debug mode predicts from the trained model's
        # test data and maps values onto the caller's requested forecast grid.
        if len(self.forecast_dates) < len(forecast_out.index):
            forecast_out = forecast_out.iloc[: len(self.forecast_dates)]
        elif len(self.forecast_dates) > len(forecast_out.index):
            self.logger.error(
                "ML model test prediction is shorter than the requested grid: "
                "%d values available, %d required",
                len(forecast_out.index),
                len(self.forecast_dates),
            )
            return False
        return pd.DataFrame({"yhat": forecast_out.to_numpy()}, index=self.forecast_dates)

    def _get_load_forecast_csv(self, csv_path: str) -> pd.DataFrame:
        """Helper to retrieve load data from CSV."""
        df_csv = pd.read_csv(
            state_files.input_source(self.emhass_conf, csv_path), header=None, names=["ts", "yhat"]
        )
        if len(df_csv) < len(self.forecast_dates):
            self.logger.error("Passed data from CSV is not long enough")
            return None
        df_csv = df_csv.loc[df_csv.index[0 : len(self.forecast_dates)], :]
        df_csv.index = self.forecast_dates
        df_csv = df_csv.drop(["ts"], axis=1)
        return df_csv.copy().loc[self.forecast_dates]

    def _get_load_forecast_list(self) -> pd.DataFrame:
        """Helper to retrieve load data from a passed list."""
        data_list = self.params["passed_data"]["load_power_forecast"]
        if data_list is None or (
            len(data_list) < len(self.forecast_dates)
            and self.params["passed_data"]["prediction_horizon"] is None
        ):
            self.logger.error(error_msg_list_not_long_enough)
            return False
        data_list = data_list[0 : len(self.forecast_dates)]
        data_dict = {"ts": self.forecast_dates, "yhat": data_list}
        data = pd.DataFrame.from_dict(data_dict)
        data.set_index("ts", inplace=True)
        return data.copy().loc[self.forecast_dates]

    async def get_load_forecast(
        self,
        days_min_load_forecast: int | None = 3,
        method: str | None = "typical",
        csv_path: str | None = "data_load_forecast.csv",
        set_mix_forecast: bool | None = False,
        df_now: pd.DataFrame | None = pd.DataFrame(),
        use_last_window: bool | None = True,
        mlf: MLForecaster | None = None,
        debug: bool | None = False,
    ) -> pd.Series:
        """
        Get and generate the load forecast data.

        :param days_min_load_forecast: The number of last days to retrieve that \
            will be used to generate a naive forecast, defaults to 3. For the \
            'mlforecaster' method this is a lower bound: the retrieval window is \
            automatically enlarged to cover the trained model's last-window \
            requirement (its lags) when needed. For the 'week_mean' method at least \
            8 days are retrieved.
        :type days_min_load_forecast: int, optional
        :param method: The method to be used to generate load forecast, the options \
            are 'typical' for a typical household load consumption curve, \
            are 'naive' for a persistence model, 'week_mean' for the mean of the last \
            7 days at the same time of day, 'mlforecaster' for using a custom \
            previously fitted machine learning model, 'csv' to read the forecast from \
            a CSV file and 'list' to use data directly passed at runtime as a list of \
            values. Defaults to 'typical'.
        :type method: str, optional
        :param csv_path: The path to the CSV file used when method = 'csv', \
            defaults to "/data/data_load_forecast.csv"
        :type csv_path: str, optional
        :param set_mix_forecast: Use a mixed forecast strategy to integrate now/current values.
        :type set_mix_forecast: Bool, optional
        :param df_now: The DataFrame containing the now/current data.
        :type df_now: pd.DataFrame, optional
        :param use_last_window: True if the 'last_window' option should be used for the \
            custom machine learning forecast model. The 'last_window=True' means that the data \
            that will be used to generate the new forecast will be freshly retrieved from \
            Home Assistant. This data is needed because the forecast model is an auto-regressive \
            model with lags. If 'False' then the data using during the model train is used.
        :type use_last_window: Bool, optional
        :param mlf: The 'mlforecaster' object previously trained. This is mainly used for debug \
            and unit testing. In production the actual model will be read from a saved pickle file.
        :type mlf: mlforecaster, optional
        :param debug: The DataFrame containing the now/current data.
        :type debug: Bool, optional
        :return: The DataFrame containing the electrical load power in Watts
        :rtype: pd.DataFrame

        """
        csv_path = state_files.input_dir(self.emhass_conf) / csv_path
        # Retrieve Data from Home Assistant if needed
        df = None
        if method == "mlforecaster":
            # Load the trained model BEFORE the history retrieval so the retrieval
            # window can be sized from the model's real lag requirement (#1067):
            # the optimization callers size days_min_load_forecast from
            # delta_forecast_daily, which says nothing about how many past samples
            # the (possibly tuned) auto-regressive model needs as its last window.
            mlf = await self._load_mlf_model(mlf, debug)
            if mlf is False:
                return False
            if use_last_window:
                days_min_load_forecast = self._mlf_required_history_days(
                    mlf, days_min_load_forecast
                )
        if method == "week_mean":
            # One day more than the mean uses: the day in progress is not complete.
            days_min_load_forecast = max(days_min_load_forecast, Forecast.WEEK_MEAN_DAYS + 1)
        if method in ["naive", "week_mean", "mlforecaster"]:
            df = await self._prepare_hass_load_data(days_min_load_forecast, method)
            if df is False:
                return False
        # Generate Forecast based on Method
        ml_steps = None
        if method == "typical":
            forecast_out = await self._get_load_forecast_typical()
            if forecast_out is False:
                return False
        elif method == "naive":
            forecast_out = self._get_load_forecast_naive(df)
        elif method == "week_mean":
            forecast_out = self._get_load_forecast_naive(df, n_days=Forecast.WEEK_MEAN_DAYS)
        elif method == "mlforecaster":
            forecast_out = await self._get_load_forecast_ml(df, use_last_window, mlf, debug)
            if forecast_out is False:
                return False
            cutoff = self.optim_conf.get("mlforecaster_cutoff_hours", 0)
            if type(cutoff) is not int or not 0 <= cutoff <= 138240:
                self.logger.error("mlforecaster_cutoff_hours must be an integer from 0 to 138240")
                return False
            if cutoff:
                # Both methods see only the history available at the same forecast origin.
                # Compare elapsed time so a repeated local hour stays unambiguous.
                elapsed = self.forecast_dates - self.forecast_dates[0]
                tail = elapsed >= pd.Timedelta(hours=cutoff)
                if tail.any():
                    ml_steps = int(tail.argmax())
                    naive = self._get_load_forecast_naive(df)
                    forecast_out = forecast_out.where(~tail[:, None], naive)
                    self.logger.info("Load forecast switches from ML to naive after %d h", cutoff)
        elif method == "csv":
            forecast_out = self._get_load_forecast_csv(csv_path)
            if forecast_out is None:
                return False
        elif method == "list":
            forecast_out = self._get_load_forecast_list()
            if forecast_out is False:
                return False
        else:
            self.logger.error(error_msg_method_not_valid)
            return False
        # Post-processing (Mix Forecast)
        p_load_forecast = copy.deepcopy(forecast_out["yhat"])
        if set_mix_forecast:
            # +/-Inf or a non-numeric first value would crash the blend's
            # round() before the final load check below can report it (#1135).
            if self._reject_invalid_load(p_load_forecast):
                return False
            # Load forecasts don't need curtailment protection - always use feedback
            p_load_forecast = Forecast.get_mix_forecast(
                df_now,
                p_load_forecast,
                self.params["passed_data"]["alpha"],
                self.params["passed_data"]["beta"],
                self.var_load_new,
                False,  # Never ignore feedback for load forecasts
                logger=self.logger,
                configured_col=self.var_load,
            )
        # Optimizer-facing load contract (#1135), enforced once for every method
        # and after mixing: P_Load must be finite and >= 0 W. Household
        # consumption cannot be negative, so a finite negative value (e.g. an
        # unconstrained regression excursion) is clipped like negative PV;
        # a non-finite value cannot be repaired and fails the cycle.
        if self._reject_invalid_load(p_load_forecast):
            return False
        negative = p_load_forecast < 0
        if negative.any():
            self.logger.warning(
                "Load forecast contained %d negative value(s); minimum=%g W, first at %s. "
                "Values were clipped to 0 W before optimization.",
                int(negative.sum()),
                p_load_forecast.min(),
                negative.idxmax(),
            )
            p_load_forecast = p_load_forecast.clip(lower=0)
        if ml_steps is not None:
            p_load_forecast.attrs["ml_steps"] = ml_steps
        self.logger.debug("get_load_forecast returning:\n%s", p_load_forecast)
        return p_load_forecast

    def _reject_invalid_load(self, p_load_forecast: pd.Series) -> bool:
        """Log and return True if the load forecast holds a value that is not a finite real number."""
        invalid = describe_invalid_forecast_value("P_Load", p_load_forecast.items())
        if invalid is None:
            return False
        self.logger.error("Load forecast rejected before optimization: %s", invalid)
        return True

    def get_load_cost_forecast(
        self,
        df_final: pd.DataFrame,
        method: str | None = "hp_hc_periods",
        csv_path: str | None = "data_load_cost_forecast.csv",
        list_and_perfect: bool | None = False,
    ) -> pd.DataFrame:
        r"""
        Get the unit cost for the load consumption based on multiple tariff \
        periods. This is the cost of the energy from the utility in a vector \
        sampled at the fixed freq value.

        :param df_final: The DataFrame containing the input data.
        :type df_final: pd.DataFrame
        :param method: The method to be used to generate load cost forecast, \
            the options are 'hp_hc_periods' for peak and non-peak hours contracts\
            and 'csv' to load a CSV file, defaults to 'hp_hc_periods'
        :type method: str, optional
        :param csv_path: The path to the CSV file used when method = 'csv', \
            defaults to "data_load_cost_forecast.csv"
        :type csv_path: str, optional
        :return: The input DataFrame with one additionnal column appended containing
            the load cost for each time observation.
        :rtype: pd.DataFrame

        """
        if df_final.index.dtype != "datetime64[ns, " + str(self.time_zone) + "]":
            df_final.index = df_final.index.astype("datetime64[ns, " + str(self.time_zone) + "]")
        csv_path = state_files.input_dir(self.emhass_conf) / csv_path
        if method == "hp_hc_periods":
            # The peak periods are wall-clock times on the tariff schedule clock:
            # the site time zone unless tariff_schedule_time_zone says otherwise.
            schedule_tz_name = str(self.optim_conf.get("tariff_schedule_time_zone") or "").strip()
            try:
                schedule_tz = pytz.timezone(schedule_tz_name) if schedule_tz_name else None
            except pytz.UnknownTimeZoneError:
                self.logger.error(error_msg_tariff_schedule_time_zone, schedule_tz_name)
                return False
            df_final[self.var_load_cost] = self.optim_conf["load_offpeak_hours_cost"]
            # Same instants re-expressed on the schedule clock. This is only a view
            # for the wall-clock membership test; df_final keeps its site-time index.
            schedule_index = df_final.index.tz_convert(schedule_tz or self.time_zone)
            is_peak = np.zeros(len(df_final), dtype=bool)
            for _key, period_hp in self.optim_conf["load_peak_hour_periods"].items():
                is_peak[
                    schedule_index.indexer_between_time(period_hp[0]["start"], period_hp[1]["end"])
                ] = True
            df_final.loc[is_peak, self.var_load_cost] = self.optim_conf["load_peak_hours_cost"]
        elif method == "csv":
            forecast_dates_csv = self.get_forecast_days_csv(timedelta_days=0)
            forecast_out = self.get_forecast_out_from_csv_or_list(
                df_final, forecast_dates_csv, csv_path
            )
            # Ensure correct length
            if not list_and_perfect:
                forecast_out = forecast_out[0 : len(self.forecast_dates)]
                df_final = df_final[0 : len(self.forecast_dates)].copy()
            # Convert to Series if needed and align index
            if not isinstance(forecast_out, pd.Series):
                forecast_out = pd.Series(np.ravel(forecast_out), index=df_final.index)
            df_final.loc[:, self.var_load_cost] = forecast_out
        elif method == "list":  # reading a list of values
            # Loading data from passed list
            data_list = self.params["passed_data"]["load_cost_forecast"]
            # Check if the passed data has the correct length. None means the
            # runtime value was rejected (#1135): fail rather than crash.
            if data_list is None or (
                len(data_list) < len(self.forecast_dates)
                and self.params["passed_data"]["prediction_horizon"] is None
            ):
                self.logger.error(error_msg_list_not_long_enough)
                return False
            else:
                # Ensure correct length
                data_list = data_list[0 : len(self.forecast_dates)]
                if not list_and_perfect:
                    df_final = df_final.iloc[0 : len(self.forecast_dates)]
                # Define the correct dates
                forecast_dates_csv = self.get_forecast_days_csv(timedelta_days=0)
                forecast_out = self.get_forecast_out_from_csv_or_list(
                    df_final,
                    forecast_dates_csv,
                    None,
                    data_list=data_list,
                    list_and_perfect=list_and_perfect,
                )
                df_final = df_final.copy()
                df_final[self.var_load_cost] = forecast_out
        else:
            self.logger.error(error_msg_method_not_valid)
            return False
        self.logger.debug("get_load_cost_forecast returning:\n%s", df_final)
        return df_final

    def get_prod_price_forecast(
        self,
        df_final: pd.DataFrame,
        method: str | None = "constant",
        csv_path: str | None = "data_prod_price_forecast.csv",
        list_and_perfect: bool | None = False,
    ) -> pd.DataFrame:
        r"""
        Get the unit power production price for the energy injected to the grid.\
        This is the price of the energy injected to the utility in a vector \
        sampled at the fixed freq value.

        :param df_input_data: The DataFrame containing all the input data retrieved
            from hass
        :type df_input_data: pd.DataFrame
        :param method: The method to be used to generate the production price forecast, \
            the options are 'constant' for a fixed constant value and 'csv'\
            to load a CSV file, defaults to 'constant'
        :type method: str, optional
        :param csv_path: The path to the CSV file used when method = 'csv', \
            defaults to "/data/data_load_cost_forecast.csv"
        :type csv_path: str, optional
        :return: The input DataFrame with one additionnal column appended containing
            the power production price for each time observation.
        :rtype: pd.DataFrame

        """
        if df_final.index.dtype != "datetime64[ns, " + str(self.time_zone) + "]":
            df_final.index = df_final.index.astype("datetime64[ns, " + str(self.time_zone) + "]")
        csv_path = state_files.input_dir(self.emhass_conf) / csv_path
        if method == "constant":
            df_final[self.var_prod_price] = self.optim_conf["photovoltaic_production_sell_price"]
        elif method == "csv":
            forecast_dates_csv = self.get_forecast_days_csv(timedelta_days=0)
            forecast_out = self.get_forecast_out_from_csv_or_list(
                df_final, forecast_dates_csv, csv_path
            )
            # Ensure correct length
            if not list_and_perfect:
                forecast_out = forecast_out[0 : len(self.forecast_dates)]
                df_final = df_final[0 : len(self.forecast_dates)].copy()
            # Convert to Series if needed and align index
            if not isinstance(forecast_out, pd.Series):
                forecast_out = pd.Series(np.ravel(forecast_out), index=df_final.index)
            df_final.loc[:, self.var_prod_price] = forecast_out
        elif method == "list":  # reading a list of values
            # Loading data from passed list
            data_list = self.params["passed_data"]["prod_price_forecast"]
            # Check if the passed data has the correct length. None means the
            # runtime value was rejected (#1135): fail rather than crash.
            if data_list is None or (
                len(data_list) < len(self.forecast_dates)
                and self.params["passed_data"]["prediction_horizon"] is None
            ):
                self.logger.error(error_msg_list_not_long_enough)
                return False
            else:
                # Ensure correct length
                data_list = data_list[0 : len(self.forecast_dates)]
                if not list_and_perfect:
                    df_final = df_final.iloc[0 : len(self.forecast_dates)]
                # Define the correct dates
                forecast_dates_csv = self.get_forecast_days_csv(timedelta_days=0)
                forecast_out = self.get_forecast_out_from_csv_or_list(
                    df_final,
                    forecast_dates_csv,
                    None,
                    data_list=data_list,
                    list_and_perfect=list_and_perfect,
                )
                df_final = df_final.copy()
                df_final[self.var_prod_price] = forecast_out
        else:
            self.logger.error(error_msg_method_not_valid)
            return False
        self.logger.debug("get_prod_price_forecast returning:\n%s", df_final)
        return df_final

    async def get_cached_forecast_data(self, w_forecast_cache_path) -> pd.DataFrame | None:
        r"""
        Get cached weather forecast data from file.

        :param w_forecast_cache_path: the path to file.
        :type method: Any
        :return: The DataFrame containing the forecasted data, or ``None`` when
            the cache is corrupt/missing or was intentionally deleted (e.g. stale
            Open-Meteo cache).  Callers must handle the ``None`` case.
        :rtype: pd.DataFrame | None

        """
        # Read then close the file BEFORE any _drop_cache below: on Windows a file
        # cannot be unlinked while a handle is still open (PermissionError WinError 32).
        try:
            data = await state_files.load_trusted_file(
                w_forecast_cache_path, state_files.KIND_WEATHER_CACHE, self.emhass_conf
            )
        except FileNotFoundError:
            # Removed since the caller saw it, by a run dropping a stale cache: no cache.
            return None
        except state_files.UntrustedPickle as exc:
            # A cache EMHASS did not sign (an older version's, in a shared data folder):
            # fetched again and, as the file was there, saved signed for the next run
            if self.dry_run:
                self.logger.warning("%s; a dry run does not fetch or save it", exc)
            else:
                self.logger.warning("%s; the forecast is fetched again and saved", exc)
            self._weather_cache_refused = True
            self._drop_cache(w_forecast_cache_path)
            return None
        if not isinstance(data, pd.DataFrame) or data.empty:
            self.logger.error("Cache file is corrupt or empty.")
            self.logger.error(
                "Try running action `weather-forecast-cache` to pull new data from forecast API."
            )
            self._drop_cache(w_forecast_cache_path)
            return None
        # Filter cached forecast data to match current forecast_dates start-end range
        if self.forecast_dates[0] in data.index and self.forecast_dates[-1] in data.index:
            data = data.loc[self.forecast_dates[0] : self.forecast_dates[-1]]
            self.logger.info("Retrieved forecast data from the previously saved cache.")
        else:
            if self.weather_forecast_method in ("open-meteo", "list"):
                # Open-Meteo has no rate limits: delete the stale cache so
                # the next call fetches fresh data directly from the API. The
                # "list" method only reaches this cache via the open-meteo
                # weather augmentation (issue #997), which is open-meteo-sourced
                # too, so it gets the same refetch-fresh treatment rather than
                # being served stale, zero-filled irradiance.
                self.logger.warning(
                    "Cache does not fully cover the requested timeframe. "
                    "Removing stale Open-Meteo cache; fresh data will be fetched from the API."
                )
                self._drop_cache(w_forecast_cache_path)
                return None
            else:
                # Solcast and other rate-limited APIs: serve best-effort
                # stale data to avoid burning daily API quota.
                self.logger.warning(
                    "Cache does not fully cover the requested timeframe. "
                    "Serving best-effort stale data (reindexed + zero-filled). "
                    "Cache preserved to protect API rate limits."
                )
                combined_index = data.index.union(self.forecast_dates).sort_values()
                data = data.reindex(combined_index)
                data.interpolate(method="time", inplace=True)
                data = data.reindex(self.forecast_dates)

                irradiance_cols = [c for c in ["ghi", "dni", "dhi"] if c in data.columns]
                other_cols = [c for c in data.columns if c not in irradiance_cols]

                if other_cols:
                    data[other_cols] = data[other_cols].ffill().bfill()
                if irradiance_cols:
                    data[irradiance_cols] = data[irradiance_cols].fillna(0.0)

                data = data.fillna(0.0)

        # The weather cache file is shared across every weather_forecast_method,
        # so a cache written by a different method can lack the column the active
        # method needs. Serving it would crash later in get_power_from_weather
        # with an opaque KeyError: 'yhat' (issue #932). Treat a schema-incompatible
        # cache as a recoverable miss: drop it and return None so the rate-limited
        # fetchers fall through to a fresh fetch (the open-meteo path already does
        # this for its own stale cache). 'yhat' (PV power) is required by both
        # solcast and solar.forecast regardless of solar_forecast_kwp, so the
        # check does not depend on that key.
        if (
            self.weather_forecast_method in ("solcast", "solar.forecast")
            and "yhat" not in data.columns
        ):
            self.logger.warning(
                "Cached forecast is missing the 'yhat' column required by "
                "weather_forecast_method='%s' (cache likely written by a "
                "different method). Discarding the incompatible cache and "
                "fetching fresh data.",
                self.weather_forecast_method,
            )
            self._drop_cache(w_forecast_cache_path)
            return None
        return data

    def _save_weather_cache(self) -> bool:
        """Whether a fetched forecast is saved to the weather cache: when asked to, or when
        this run refused a cache it did not sign, so later runs read the new one instead
        of fetching again. In a shared layout also while the data folder still holds an
        older version's cache (by name; it is never read): that install used the cache,
        which is now kept, signed, in the private folder, so the first fetch is saved there
        and the runs after it read it, as they read the old one before."""
        if bool(self.params["passed_data"].get("weather_forecast_cache", False)) or bool(
            getattr(self, "_weather_cache_refused", False)
        ):
            return True
        return state_files.leftover_in_data_folder(self.emhass_conf, "weather_forecast_data.pkl")

    def _debug_csv(self, frame: pd.DataFrame, name: str) -> None:
        """Write a DEBUG-level CSV file into the folder EMHASS keeps its files in, whole
        (in a shared layout the private folder, never through a link)."""
        atomic_write(self.emhass_conf["data_path"] / name, lambda stream: frame.to_csv(stream))

    def _drop_cache(self, w_forecast_cache_path) -> None:
        """Delete an unusable weather cache, so the next run fetches afresh.

        A dry run deletes nothing: it treats the cache as missing, and the next
        live run finds the file as it was and decides for itself.
        """
        if self.dry_run:
            return
        try:
            os.remove(w_forecast_cache_path)
        except FileNotFoundError:
            pass

    async def set_cached_forecast_data(self, w_forecast_cache_path, data) -> pd.DataFrame:
        r"""
        Set generated weather forecast data to file.
        Trim data to match the original requested forecast dates

        :param w_forecast_cache_path: the path to file.
        :type method: Any
        :param: The DataFrame containing the forecasted data
        :type: pd.DataFrame
        :return: The DataFrame containing the forecasted data
        :rtype: pd.DataFrame

        """
        if self.dry_run:
            self.logger.info("Dry run: the forecast is not saved to the cache.")
        else:
            await state_files.save_signed(
                data,
                state_files.KIND_WEATHER_CACHE,
                self.emhass_conf,
                w_forecast_cache_path,
                self.logger,
            )
            if not os.path.isfile(w_forecast_cache_path):
                self.logger.warning("forecast data could not be saved to file.")
            else:
                self.logger.info("Saved the forecast results to cache, for later reference.")

        # Trim cached data to match requested dates
        end_forecast = add_local_calendar_days(
            self.start_forecast,
            self.optim_conf["delta_forecast_daily"].days,
            self.time_zone,
        )
        forecast_dates = pd.date_range(
            start=self.start_forecast,
            end=end_forecast - self.freq,
            freq=self.freq,
            tz=self.time_zone,
        )
        data = data.loc[forecast_dates[0] : forecast_dates[-1]]
        return data
