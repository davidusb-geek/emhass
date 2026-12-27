# The machine learning forecaster

Starting with v0.4.0, a new forecast framework is proposed within EMHASS. It provides a more efficient way to forecast the power load consumption. It is based on the `skforecast` module that uses `scikit-learn` regression models considering auto-regression lags as features. The hyperparameter optimization is proposed using Bayesian optimization from the `optuna` module.

This API provides three main methods:

- fit: to train a model with the passed data. This method is exposed with the `forecast-model-fit` endpoint.

- predict: to obtain a forecast from a pre-trained model. This method is exposed with the `forecast-model-predict` endpoint.

- tune: to optimize the model's hyperparameters using Bayesian optimization. This method is exposed with the `forecast-model-tune` endpoint.

To measure how this machine learning forecaster compares against the `naive` and `typical` load forecast methods on your own history, see the [load forecast calibration](forecasts.md) report.

## A basic model fit

To train a model use the `forecast-model-fit` end point. 

Some parameters can be optionally defined at runtime:

- `historic_days_to_retrieve`: the total days to retrieve from Home Assistant for model training. Define this to retrieve as much history data as possible.

```{note}
The minimum number of `historic_days_to_retrieve` is hard coded to 9 by default. However, it is advised to provide more data for better accuracy by modifying your Home Assistant recorder settings. 
```

- `model_type`: define the type of model forecast that this will be used for. For example: `load_forecast`. This should be a unique name if you are using multiple custom forecast models.

- `var_model`: the name of the sensor to retrieve data from Home Assistant. Example: `sensor.power_load_no_var_loads`.

- `sklearn_model`: the `scikit-learn` model that will be used. These options are possible: `LinearRegression`, `RidgeRegression`, `LassoRegression`, `ElasticNet`, `KNeighborsRegressor`, `DecisionTreeRegressor`, `SVR`, `RandomForestRegressor`, `ExtraTreesRegressor`, `GradientBoostingRegressor`, `AdaBoostRegressor`, `MLPRegressor`.

```{note}
`LinearRegression` is a good first choice. In a day-ahead test on the year of load data that ships with EMHASS (`data/long_train_data.pkl`, 60 days of history) none of these models was more accurate, it fits in a fraction of a second and it has nothing to tune.
```

- `num_lags`: the number of auto-regression lags to consider. A good starting point is to fix this at one day. For example, if your time step is 30 minutes, then fix this to 48, if the time step is 1 hour fix this to 24 and so on.

```{note}
With 30 days of training data or more, the model also gets the load at the same time of the day on each of the 7 previous days as lags. The training data is the retrieved history without the test period, so this needs a `historic_days_to_retrieve` of 32 or more with the default `split_date_delta` of 48 h. These lags give the model the recent level of the load: with one day of lags alone, the forecast stays too low when the load grows along the season. On `data/long_train_data.pkl` with 60 days of history they bring the mean bias of `LinearRegression` from -109 W to -20 W, the MAE from 682 W to 672 W and the RMSE from 946 W to 918 W. With a shorter history these lags can make the forecast worse (with 14 days, the MAE of `LinearRegression` goes from 719 W to 859 W), so they are not used. The `forecast-model-tune` action searches the number of consecutive lags, and a tuned model does not have the daily lags.
```

- `split_date_delta`: the delta from now to `split_date_delta` that will be used as the test period to evaluate the model.

- `perform_backtest`: if `True` then a backtesting routine is performed to evaluate the performance of the model on the complete train set.

- `mlforecaster_weather_features`: an optional list of weather covariate columns to feed the model as exogenous inputs, in addition to the always-present calendar features. See [Adding weather covariates](#adding-weather-covariates) below. Leave empty (the default) to keep the historical date-features-only behaviour.

The default values for these parameters are:
```python
runtimeparams = {
    "historic_days_to_retrieve": 9,
    "model_type": "long_train_data",
    "var_model": "sensor.power_load_no_var_loads",
    "sklearn_model": "KNeighborsRegressor",
    "num_lags": 48,
    "split_date_delta": "48h",
    "perform_backtest": False,
    "mlforecaster_weather_features": [],
}
```

A correct `curl` call to launch a model fit can look like this:
```bash
curl -H "Authorization: Bearer $EMHASS_API_TOKEN" -i -H "Content-Type:application/json" -X POST -d '{}' http://localhost:5000/action/forecast-model-fit
```

As an example, the following figure shows 240 days of load power data retrieved from EMHASS that will be used for a model fit:

![](./images/inputs_power_load_forecast.svg)

After applying the `curl` command to fit the model the following information is logged by EMHASS:

    2023-02-20 22:05:22,658 - __main__ - INFO - Training a KNN regressor
    2023-02-20 22:05:23,882 - __main__ - INFO - Elapsed time: 1.2236599922180176
    2023-02-20 22:05:24,612 - __main__ - INFO - Prediction R2 score: 0.2654560762747957

As we can see the $R^2$ score for the fitted model on the 2-day test period is $0.27$.
A quick prediction graph using the fitted model should be available in the web UI:

![](./images/load_forecast_knn_bare.svg)

Visually the prediction looks quite acceptable but we need to evaluate this further. For this, we can use the `"perform_backtest": True` option to perform a backtest evaluation using this syntax:
```
curl -H "Authorization: Bearer $EMHASS_API_TOKEN" -i -H "Content-Type:application/json" -X POST -d '{"perform_backtest": "True"}' http://localhost:5000/action/forecast-model-fit
```

The results of the backtest will be shown in the logs:

    2023-02-20 22:05:36,825 - __main__ - INFO - Simple backtesting
    2023-02-20 22:06:32,162 - __main__ - INFO - Backtest R2 score: 0.5851552394233677
    2023-02-20 22:06:32,163 - __main__ - INFO - Backtest metrics — MAE: 142.3456, RMSE: 198.2345, MBE: -21.5678, R2: 0.5852, MAPE: 12.34%

So the mean backtest metric of our model is $R^2=0.59$. 

Here is the graphic result of the backtesting routine:

![](./images/load_forecast_knn_bare_backtest.svg)

### Backtest goodness-of-fit metrics

When `perform_backtest=True` the fitted `MLForecaster` object exposes a `backtest_metrics_` attribute — a dict with the following keys computed over the out-of-sample backtest folds:

| Key | Metric |
| --- | --- |
| `mae` | Mean Absolute Error (same unit as the target sensor, e.g. W) |
| `rmse` | Root Mean Squared Error (same unit) |
| `mbe` | Mean Bias Error: the mean of forecast minus actual (same unit). A negative value means that the model forecasts too low on average |
| `r2` | Coefficient of determination $R^2$ (dimensionless, higher is better) |
| `mape` | Mean Absolute Percentage Error (%; rows where the actual value is zero are excluded) |
| `n_samples` | Number of backtest steps used to compute the metrics |

All five metrics are also printed to the log at INFO level after the backtest completes, making it easy to compare model variants or assess the effect of adding weather covariates.

`backtest_metrics_` is `None` before `fit()` is called and when `perform_backtest=False` (the default).

## Adding weather covariates

By default the forecaster only uses calendar features derived from the timestamps (time of the day and day of the week). For loads that are weather-dependent — a heat pump being the canonical example — you can additionally feed the model selected weather columns as *exogenous* inputs. Because the weather forecast is known over the optimization horizon, these are valid "future known covariates" for the recursive model, exactly like the calendar features.

This is opt-in and backward-compatible: leave `mlforecaster_weather_features` empty (the default) and the model behaves exactly as before.

Enable it by listing the columns you want, for example the outside temperature plus a heating/cooling-degree thermal-demand signal:
```bash
curl -H "Authorization: Bearer $EMHASS_API_TOKEN" -i -H "Content-Type:application/json" -X POST \
  -d '{"mlforecaster_weather_features": ["temp_air", "heating_degree", "cooling_degree"]}' \
  http://localhost:5000/action/forecast-model-fit
```

The same `mlforecaster_weather_features` value should be set for the fit, tune and predict actions (most easily by configuring it once in the EMHASS config rather than per-call), so that the model is trained and used with a consistent feature set.

The supported values are sourced from the Open-Meteo weather forecast:

| Feature | Meaning |
| --- | --- |
| `temp_air` | Air temperature at 2 m (°C) |
| `relative_humidity` | Relative humidity (%) |
| `cloud_cover` | Total cloud cover (%) |
| `wind_speed` | Wind speed at 10 m |
| `ghi` | Global horizontal irradiance (shortwave radiation) |
| `direct_radiation` | Direct radiation |
| `diffuse_radiation` | Diffuse radiation |
| `precipitation` | Precipitation |
| `heating_degree` | `max(0, comfort − temp_air)` — a forecastable heating-demand signal |
| `cooling_degree` | `max(0, temp_air − comfort)` — a forecastable cooling-demand signal |

`heating_degree`/`cooling_degree` are derived locally from the retrieved temperature using an 18 °C comfort set-point, so they are available even if you do not request `temp_air` itself.

```{note}
**Weather covariates always come from Open-Meteo, regardless of your `weather_forecast_method`.**

EMHASS supports several methods for the PV *production* forecast (Solcast, Forecast.Solar, the built-in clear-sky model, etc.), but none of those services expose raw meteorological variables such as outside temperature, humidity, cloud cover or precipitation — they only publish a predicted power or irradiance curve. The weather covariates needed here are those raw atmospheric quantities, and Open-Meteo is the only source already integrated into EMHASS that provides them at the required resolution.

For this reason, when `mlforecaster_weather_features` is non-empty, EMHASS will *always* make a separate Open-Meteo request to fetch the covariate data, irrespective of how you have configured `weather_forecast_method`. Your PV forecast method is not affected and does not need to change.

No extra API key or configuration is required: Open-Meteo is free and open access, and EMHASS reuses its existing Open-Meteo cache file so the additional network overhead is minimal. The historical weather needed to train the model is fetched from Open-Meteo's recent past window and, for any older part of the training window, from Open-Meteo's [Historical Forecast API](https://open-meteo.com/en/docs/historical-forecast-api) (archived forecasts), so this works without you having to record a weather sensor in Home Assistant. The recent past window accepts up to 93 days but only holds values for roughly the last two months; the Historical Forecast API covers the rest. If some training rows still have no weather value within an hour (for example when the historical request fails), they are filled from the nearest values and a warning in the log gives their number. The model is trained on the same kind of data, forecasts, that it is fed when predicting. The historical response is cached in `cached-open-meteo-historical-covariates.json` and reused while it covers the training window.
```

```{note}
A weather covariate only helps if the load actually responds to it. On a heat-pump-dominated home, adding `temp_air` + `heating_degree`/`cooling_degree` measurably reduces the load forecast error; on a weather-insensitive load it will add little. Use `perform_backtest` to verify the gain on your own data before committing to it.
```

### Benchmark results

The table below summarises a **paired 20-fold rolling-origin backtest** (24 h / 288-step horizon, 5-minute resolution) on a heat-pump-influenced home load, comparing each model's load MAE with and without the `temp_air` + `heating_degree`/`cooling_degree` covariate set:

| Model | AR lags | Covariates | Load MAE (W) | Change vs. baseline | Folds improved |
| --- | ---: | --- | ---: | ---: | ---: |
| Lasso | 864 | ✓ | ~380 | −10.5% | 15/20 |
| Lasso | 864 | ✗ (baseline) | ~425 | — | — |
| skforecast-LightGBM | 288 | ✓ | ~490 | −7.9% | 12/20 |
| skforecast-LightGBM | 288 | ✗ (baseline) | ~535 | — | — |
| KNN | 288 | ✓ | ~620 | ~0% | — |
| KNN | 288 | ✗ (baseline) | ~620 | — | — |
| RandomForest | 288 | not benched (recursive-288 cost prohibitive) | — | — | — |

Key takeaways:

- **Lasso wins the most**: a linear model generalises the 3 scalar temperature signals well over 864 autoregressive lags; the weather gain is clear and consistent (15/20 folds).
- **KNN is unaffected**: with 288 AR lags already in the feature space, 3 extra temperature scalars are drowned out — no measurable gain.
- **Architecture matters more than covariates**: a Darts-based direct multi-output forecaster (not recursive) achieves ~410 W MAE on the same dataset vs. ~536 W for the best recursive skforecast model, showing that the recursion error accumulation over a 24 h horizon dominates the covariate benefit. Weather covariates are still a worthwhile addition to the recursive models available in the `mlforecaster`, but further error reduction at longer horizons may require a direct-output architecture.

These results are load-dependent; gains will vary with how weather-sensitive your load is. Use `perform_backtest` to measure the improvement on your own data before committing to a covariate set.

## The predict method

To obtain a prediction using a previously trained model use the `forecast-model-predict` endpoint. 
```
curl -H "Authorization: Bearer $EMHASS_API_TOKEN" -i -H "Content-Type:application/json" -X POST -d '{}' http://localhost:5000/action/forecast-model-predict
```
If needed pass the correct `model_type` like this:
```bash
curl -H "Authorization: Bearer $EMHASS_API_TOKEN" -i -H "Content-Type:application/json" -X POST -d '{"model_type": "long_train_data"}' http://localhost:5000/action/forecast-model-predict
```
The resulting forecast DataFrame is shown in the web UI.

It is possible to publish the predict method results to a Home Assistant sensor. By default, this is deactivated but it can be activated by using runtime parameters.

The list of parameters needed to set the data publish task is:

- `model_predict_publish`: set to `True` to activate the publish action when calling the `forecast-model-predict` endpoint.

- `model_predict_entity_id`: the unique `entity_id` to be used.

- `model_predict_unit_of_measurement`: the `unit_of_measurement` to be used.

- `model_predict_friendly_name`: the `friendly_name` to be used.

The default values for these parameters are:
```python
runtimeparams = {
    "model_predict_publish": False,
    "model_predict_entity_id": "sensor.p_load_forecast_custom_model",
    "model_predict_unit_of_measurement": "W",
    "model_predict_friendly_name": "Load Power Forecast custom ML model",
}
```

### Raw prediction versus optimizer-facing load

`forecast-model-predict`, and the sensor it can publish, return the raw estimator prediction. A regression model is unconstrained, so that prediction can occasionally dip below 0 W. It is left unchanged so model evaluation sees what the model actually predicted.

When the same model is used for optimization (`load_forecast_method: mlforecaster`), its prediction goes through the common optimizer-facing load check described in the [Forecast input contract](passing_data.md#forecast-input-contract): a finite negative value is clipped to 0 W with a warning, and a `NaN` or infinite value fails the optimization cycle. The clipping is a physical-domain correction for the optimizer only. It does not improve the raw forecast, so evaluate model accuracy on the raw prediction, not on the clipped load.

### Using the model for optimization (`load_forecast_method: mlforecaster`)

During `dayahead-optim` and `naive-mpc-optim` the model predicts exactly the optimization time grid, whatever the model's `num_lags` or tuned `lags_opt`. A local calendar-day window can therefore contain more or fewer steps than a fixed number (for example 71, 72 or 73 hourly steps for a three-local-day optimization horizon spanning a daylight saving time change), and the predictions are matched to the grid by their actual timestamps. The model lags only determine how much recent history is needed.

The history must be consecutive optimization steps of completed buckets, ending just before the forecast start. A bucket that is still running is never used as an observation: when the forecast start is rounded up past the current time (`method_ts_round: nearest` after the half step, or `last`), the model predicts one extra step from the last completed bucket and it is dropped. A sub-step offset between the history buckets and the optimization grid is only accepted when the samples sit on a retrieval backend's own bucket lattice (UTC multiples for the REST API, InfluxDB and VictoriaMetrics, local wall-clock multiples for WebSocket statistics), which matters in time zones with a non-whole-hour UTC offset. The model then predicts one more bucket on the history's own lattice (with its own weather covariates), and each optimization step is the time-weighted mean of the two predicted buckets it overlaps: nothing is relabelled, so a step change in load or weather keeps its physical time. Home Assistant's REST history only returns a row per recorded state change, plus one stamped at the start of the requested day, so for the model's own load retrieval (and only there) the last numeric state is held up to the bucket containing now (which the model does not use), as the InfluxDB and VictoriaMetrics retrievals already do. This treats a sensor with no recorded change as unchanged, so the model's own REST load retrieval also reads the sensor's live state from `/api/states` and refuses the optimization, with an error in the log, unless that state is a finite number whose `last_reported` lies within the last completed bucket or later (`last_changed` and `last_updated` do not move for a constant reading, so they are not used; `last_reported` needs Home Assistant 2024.3 or newer, and older versions are refused). A stopped sensor, or missing or invalid freshness data, is rejected. The sensor must therefore write its state at least once per optimization step even when the value is unchanged: a constant reading from an integration that reports it regularly is accepted, but a template or other derived sensor that only writes on change (for example a load that is clamped to `0` or rounded) can stay flat for longer and is refused until it changes. The live state also reveals a recorder that missed a change: if the sensor last changed before the running bucket, the newest recorded row (including the one stamped at the start of the last requested day) must hold the same value and the sensor's change must not be newer than that row, otherwise the history is rejected. Limits remain. Home Assistant's history API does not expose `last_reported`, so a recorder that is down while the sensor keeps its value cannot be told apart from a healthy one (nothing recorded is lost in that case, but the outage is not reported); a change that returned to the recorded value before the newest recorded row is not detected either. A change within 10 seconds of the running bucket is tolerated as not yet committed; with a recorder `commit_interval` much longer than that, a sensor that changed just before a step boundary can be refused until the recorder has committed it. The check applies to the REST retrieval only, not to InfluxDB, VictoriaMetrics or WebSocket statistics. With the REST API, a bucket of the model's last window in which the sensor was `unavailable` or `unknown` and had no numeric reading is not interpolated into its input: the optimization is refused with an error in the log (an outage that has not ended shows up as stale history). Other backends do not report these states. When the time-weighted blending described above applies, it is logged once per run at info level. If the latest completed bucket is missing, for example because the Home Assistant statistics have not been compiled yet, the optimization is refused with an error in the log instead of producing a load forecast shifted in time. Gaps inside the history are filled by the normal history preparation before this check. `forecast-model-predict` is unchanged.

### Where the model is saved

A fit saves the model as `<model_type>_mlf.pkl` in the folder where EMHASS keeps its files (the data folder, or the private folder `/data` when the data folder is somewhere else, such as `/share/emhass`). `model_type` is a plain name: up to 128 characters (and 200 bytes in UTF-8), starting with a letter (any script), a digit or `_`, without `..`, without a space at the end, and without control, format or separator characters or any of these: `<`, `>`, `&`, `"`, `'`, a backtick, `/`, `\`, `:`, `*`, `?`, `|`. A value sent at run time, or a new value saved on the configuration page, is refused otherwise; a value already in `config.json` keeps working, with a warning in the log (saving it back unchanged is accepted). In every layout, a model fitted by this version is signed with the install's key (`data_signing.key`, in the private folder: the data folder itself when `data_path` is `/data` or not moved): it loads only on the install that made it, and only while that key is kept. After the key is lost (a container re-created without its volume) or on another install, fit the model again. A model saved by an older EMHASS has no signature: in the default layout it still loads; with the data folder somewhere else it is no longer used: fit it again once after upgrading; the start-up log lists it. See [Change data_path](mlregressor.md#change-data-path).

A saved model may not load after an EMHASS update that brings a newer `skforecast`, because `skforecast` changes the internals of its forecasters between versions. The actions that need the model (`forecast-model-predict`, `forecast-model-tune` and an optimization with `load_forecast_method: mlforecaster`) then log `<model_type>_mlf.pkl was saved with another version of skforecast and cannot be loaded` and end without a forecast. Run `forecast-model-fit` again, and `forecast-model-tune` if the model was tuned.

## The tuning method with Bayesian hyperparameter optimization

With a previously fitted model, you can use the `forecast-model-tune` endpoint to tune its hyperparameters. This will be using Bayesian optimization with a wrapper of `optuna` in the `skforecast` module.

You can pass the same parameter you defined during the fit step, but `var_model` has to be defined at least. According to the example, the syntax will be:
```bash
curl -H "Authorization: Bearer $EMHASS_API_TOKEN" -i -H "Content-Type:application/json" -X POST -d '{"var_model": "sensor.power_load_no_var_loads"}' http://localhost:5000/action/forecast-model-tune
```
It is possible to pass the `n_trials` parameter to define the number of trials to perform during the optimization.
The default value for this parameter is:
```python
runtimeparams = {"n_trials": 10}
```
This will launch the optimization routine and optimize the internal hyperparameters of the `scikit-learn` regressor and it will find the optimal number of lags.
The following are the logs with the results obtained after the optimization for a KNN regressor:

    2023-02-20 22:06:43,112 - __main__ - INFO - Backtesting and bayesian hyperparameter optimization
    2023-02-20 22:25:29,987 - __main__ - INFO - Elapsed time: 1126.868682384491
    2023-02-20 22:25:50,264 - __main__ - INFO - ### Train/Test R2 score comparison ###
    2023-02-20 22:25:50,282 - __main__ - INFO - R2 score for naive prediction in train period (backtest): 0.22525145245617462
    2023-02-20 22:25:50,284 - __main__ - INFO - R2 score for optimized prediction in train period: 0.7485208725102304
    2023-02-20 22:25:50,312 - __main__ - INFO - R2 score for non-optimized prediction in test period: 0.7098996657492629
    2023-02-20 22:25:50,337 - __main__ - INFO - R2 score for naive persistence forecast in test period: 0.8714987509894714
    2023-02-20 22:25:50,352 - __main__ - INFO - R2 score for optimized prediction in test period: 0.7572325833767719

This is a graph comparing these results:

![](./images/load_forecast_knn_optimized.svg)

The naive persistence load forecast model performs very well on the 2-day test period with a $R^2=0.87$, however is well out-performed by the KNN regressor when back-testing on the complete training set (10 months of 30-minute time step data) with a score $R^2=0.23$.

The hyperparameter tuning using Bayesian optimization improves the bare KNN regressor from $R^2=0.59$ to $R^2=0.75$. The optimized number of lags is $48$.

```{warning} 

The tuning routine can be computing intense. If you have problems with computation times, try to reduce the `historic_days_to_retrieve` parameter. In the example shown, for a 240-day train period, the optimization routine took almost 20 min to finish on an amd64 Linux architecture machine with an i5 processor and 8 GB of RAM. This is a task that should be performed once in a while, for example, every week.
```

```{note}

When the model is used inside an optimization run (`load_forecast_method: mlforecaster` with `dayahead-optim` or `naive-mpc-optim`), EMHASS automatically retrieves enough recent load history to fill the model's last window: as many past samples as the oldest lag of the model. For example, a tuned model with 144 lags at a 30 min time step needs 3 days of history, and a model with the daily lags needs 7 days. Make sure your Home Assistant recorder (`purge_keep_days`) retains at least that much history for the load sensor, otherwise the forecast will abort with an explicit error.
```

## How does this work? 
This machine learning forecast class is based on the `skforecast` module. 
We use the recursive autoregressive forecaster with added features. 

I will borrow this image from the `skforecast` [documentation](https://skforecast.org/latest/user_guides/autoregressive-forecaster.html) that helps us understand the working principles of this type of model. 

![](https://raw.githubusercontent.com/skforecast/skforecast/v0.19.1/docs/img/diagram-recursive-mutistep-forecasting.png) 

With this type of model what we do in EMHASS is to create new features based on the timestamps of the data retrieved from Home Assistant. We create the time of the day and the day of the week as sine and cosine pairs, so that 23:30 and 00:00 (or Sunday and Monday) are neighbours for the model, plus a weekend flag. For `KNeighborsRegressor`, `SVR` and `MLPRegressor` the load, its lags and these features are also standardized, because these models need all their inputs on the same scale.

A model saved by an earlier version, fitted with the integer date features (year, month, day, hour...), keeps working as it is. Fit it again to get the new features.

What is interesting is that these added features are based on the timestamps, they are always known in advance and useful for generating forecasts. These are the so-called future known covariates.

This can be extended with other known future covariates. As described in [Adding weather covariates](#adding-weather-covariates), you can feed forecasted weather columns (e.g. the outside temperature) to the model — these are also future known covariates because the weather forecast spans the optimization horizon. Other signals known in advance, such as a scheduled presence sensor, could be added in the same way.

## Going further?
This class can be generalized to forecast any given sensor variable present in Home Assistant. It has been tested and the main initial motivation for this development was for better load power consumption forecasting. But in reality, it has been coded flexibly so that you can control what variable is used, how many lags, the amount of data used to train the model, etc.

So you can go further and try to forecast other types of variables and possibly use the results for some interesting automations in Home Assistant. If doing this, what is important is to evaluate the pertinence of the obtained forecasts. The hope is that the tools proposed here can be used for that purpose.

## Future directions

### Probabilistic forecasting and confidence intervals

The `backtest_metrics_` attribute described above gives a useful point estimate of model quality, but it does not tell you *how much to trust a specific prediction*. Propagating forecast uncertainty through the MILP optimisation — so the solver can trade off the risk of over- and under-forecasting — would require a probabilistic model that outputs a distribution (or at least a credible interval) for each step, not a scalar.

A natural candidate is **Gaussian Process Regression** (GPR), which is the only `scikit-learn` regressor that is natively stochastic: it returns a mean prediction together with a variance estimate whose shape adapts to the local density of the training data. Wiring GPR into the `mlforecaster` as an optional `sklearn_model` choice, and plumbing its per-step standard deviation through to the MILP as a second tensor, would be the foundation for **stochastic MPC** — optimising expected cost under forecast uncertainty rather than optimising a single deterministic trajectory.

This is a non-trivial architecture change (the MILP formulation, the objective function, and the EMHASS optimisation layer would all need updating), and it is intentionally left as a future direction rather than implemented here.
