# Usage guide

## Method 1) Add-on and Docker

If using the add-on or the Docker installation, it exposes a simple webserver on port 5000. You can access it directly using your browser. (E.g.: http://localhost:5000)

With this web server, you can perform RESTful POST commands on multiple ENDPOINTS with the prefix `action/*`:

- A POST call to `action/perfect-optim` to perform a perfect optimization task on the historical data.
- A POST call to `action/dayahead-optim` to perform a day-ahead optimization task of your home energy.
- A POST call to `action/naive-mpc-optim` to perform a naive Model Predictive Controller optimization task. If using this option you will need to define the correct `runtimeparams` (see "Passing data to EMHASS" section).
- A POST call to `action/publish-data` to publish the optimization results data for the current timestamp.
- A POST call to `action/forecast-model-fit` to train a machine learning forecaster model with the passed data (see the [ML Forecaster](mlforecaster) section for more help).
- A POST call to `action/forecast-model-predict` to obtain a forecast from a pre-trained machine learning forecaster model (see the [ML Forecaster](mlforecaster) section for more help).
- A POST call to `action/forecast-model-tune` to optimize the machine learning forecaster models hyperparameters using Bayesian optimization (see the [ML Forecaster](mlforecaster) section for more help).
- A POST call to `action/forecast-calibration` to compare the accuracy of the load forecast methods on your own history and help you pick the best one (see the [Load forecast calibration](forecasts.md) section for more help).
- A POST call to `action/pv-bias-calibration` to run the side-effect-free PV P10/P50 bias recommendation engine on caller-supplied history (see the [Conservative PV bias](forecasts.md#conservative-pv-bias-p10-blend) section).
- A POST call to `action/thermal-model-calibration` to validate predicted vs. measured indoor temperatures and auto-tune `heating_rate`, `cooling_constant`, and `thermal_inertia`.
- A POST call to `action/battery-techno-economic` to run a chained historical battery sizing and techno-economic ROI study across candidate battery packs (see [Battery Sizing & Techno-Economic ROI Analysis](battery_techno_economic.md)).

A `curl` command can then be used to launch an optimization task like this: `curl -H "Authorization: Bearer $EMHASS_API_TOKEN" -i -H 'Content-Type:application/json' -X POST -d '{}' http://localhost:5000/action/dayahead-optim`.

> **⚠️ Breaking change — HTTP status codes.** On success, the JSON API endpoints
> (`action/*`, `get-config`, `get-config/defaults`, `set-config`, `get-json`) now return
> **`200 OK`**. Earlier releases incorrectly returned **`201 Created`** for *every* response,
> including read-only reads. If you have automations or integrations (Node-RED, Home Assistant
> REST commands, custom scripts) that check for HTTP `201`, update them to accept `200`.

## Method 2) Legacy method using a Python virtual environment

To run a command simply use the `emhass` CLI command followed by the needed arguments.
The available arguments are:
- `--action`: This is used to set the desired action, options are: `perfect-optim`, `dayahead-optim`, `naive-mpc-optim`, `publish-data`, `forecast-model-fit`, `forecast-model-predict`, `forecast-model-tune`, `forecast-calibration` and `pv-bias-calibration`.
- `--config`: Define the path to the config.json file (including the yaml file itself)
- `--secrets`: Define secret parameter file (secrets_emhass.yaml) path, read as given. Without it, the `secrets_emhass.yaml` next to the configuration file. With `DATA_PATH` set and the configuration file outside the `DATA_PATH` folder and outside the emhass installation itself (`--config /share/config.json`), a file there is not read, since whatever can write that folder could name another Home Assistant server and receive the token from the environment: EMHASS reads the file `SECRETS_PATH` names, else `secrets_emhass.yaml` in the installation (`/app/secrets_emhass.yaml` in the image), else none, and the secrets then come from the environment (`EMHASS_URL`, `EMHASS_KEY`, `SUPERVISOR_TOKEN`). One line at start says so, and a warning when a `secrets_emhass.yaml` is there and is not read (its settings are then not used); pass `--secrets <path>` to read a file of your choice. Only the installation folder itself is trusted, not a subfolder of it (`/app/sub/config.json`).
- `--costfun`: Define the type of cost function, this is optional and the options are: `profit` (default), `cost`, `self-consumption`
- `--log2file`: Define if we should log to a file or not, this is optional and the options are: `True` or `False` (default)
- `--params`: Configuration as JSON. 
- `--runtimeparams`: Data passed at runtime. This can be used to pass your own forecast data to EMHASS.
- `--debug`: Use `True` for testing purposes.
- `--version`: Show the current version of EMHASS.
- `--root`: Define path emhass root (E.g. ~/emhass )
- `--data`: Define path to the data folder, the input .csv and .pkl files (E.g. ~/emhass/data/ ); without it, the `data` folder next to the configuration file. Without the `DATA_PATH` environment variable it is also where EMHASS keeps its own files (models, results, the log, the signing key), as before. With `DATA_PATH` set (the Docker image built from this version sets `DATA_PATH=/data/`; set it yourself in an image that does not) the signing key is in the `DATA_PATH` folder, and a data folder outside it is read for input files only: EMHASS keeps its own files in the `DATA_PATH` folder. That holds for `--data` and for the folder next to the configuration file alike. A path inside the `DATA_PATH` folder with a link or a junction below it, or with a `..` component that leads into it, is refused with an error and exit status 2, before anything is read or written: name the real folder, without links and without `..`. `DATA_PATH` must be an absolute path without `..`, and not a file system's root. Only the `data` folder of the emhass installation itself (the folder that holds `src/emhass`: `/app` in the image, the checkout for an editable install; a wheel install has none), reached without `--data` from a configuration file in that folder (no `--config`, or `--config /app/config.json`), keeps all its files, as before. See [Change data_path](mlregressor.md#change-data-path).

For example, the following line command can be used to perform a day-ahead optimization task:
```bash
emhass --action 'dayahead-optim' --config ~/emhass/config.json --costfun 'profit'
```
Before running any valuable command you need to modify the `config.json` and `secrets_emhass.yaml` files. These files should contain the information adapted to your own system. To do this take a look at the special section for this in the [Configuration](config) section.
