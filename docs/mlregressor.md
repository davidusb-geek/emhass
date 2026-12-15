# The machine learning regressor

Starting with v0.9.0, a new framework is proposed within EMHASS. It provides a machine learning module to predict values from a CSV file using different regression models.

This API provides two main methods:

- **fit**: To train a model with the passed data. This method is exposed with the `regressor-model-fit` endpoint.

- **predict**: To obtain a prediction from a pre-trained model. This method is exposed with the `regressor-model-predict` endpoint.

## A basic model fit

To train a model use the `regressor-model-fit` end point.

Some parameters can be optionally defined at runtime:

- `csv_file`: The name of the csv file containing your data.

- `features`: A list of features, you can provide new values for this.

- `target`: The target, the value that has to be predicted.

- `model_type`: Define the name of the model regressor that this will be used for. For example: `heating_hours_degreeday`. This should be a unique name if you are using multiple custom regressor models.

- `regression_model`: The regression model that will be used. These options are possible: `LinearRegression`, `RidgeRegression`, `LassoRegression`, `ElasticNet`, `KNeighborsRegressor`, `DecisionTreeRegressor`, `SVR`, `RandomForestRegressor`, `ExtraTreesRegressor`, `GradientBoostingRegressor`, `AdaBoostRegressor`, `MLPRegressor`.

- `timestamp`: If defined, the column key that has to be used for timestamp.

- `date_features`: A list of 'date_features' to take into account when fitting the model. Possibilities are `year`, `month`, `day_of_week` (monday=0, sunday=6), `day_of_year`, `day`(day_of_month) and `hour`

### Examples: 
```python
runtimeparams = {
    "csv_file": "heating_prediction.csv",
    "features": ["degreeday", "solar"],
    "target": "heating_hours",
    "regression_model": "RandomForestRegression",
    "model_type": "heating_hours_degreeday",
    "timestamp": "timestamp",
    "date_features": ["month", "day_of_week"],
}
```

A correct `curl` call to launch a model fit can look like this:

```bash
curl -H "Authorization: Bearer $EMHASS_API_TOKEN" -i -H "Content-Type:application/json" -X POST -d  '{"csv_file": "heating_prediction.csv", "features": ["degreeday", "solar"], "target": "hour", "regression_model": "RandomForestRegression", "model_type": "heating_hours_degreeday", "timestamp": "timestamp", "date_features": ["month", "day_of_week"], "new_values": [12.79, 4.766, 1, 2] }' http://localhost:5000/action/regressor-model-fit
```

A Home Assistant `rest_command` can look like this:

```yaml
fit_heating_hours:
  url: http://127.0.0.1:5000/action/regressor-model-fit
  method: POST
  headers:
    authorization: !secret emhass_bearer
    content-type: application/json
  payload: >-
    {
    "csv_file": "heating_prediction.csv",
    "features": ["degreeday", "solar"],
    "target": "hours",
    "regression_model": "RandomForestRegression",
    "model_type": "heating_hours_degreeday",
    "timestamp": "timestamp",
    "date_features": ["month", "day_of_week"]
    }
```
After fitting the model the following information is logged by EMHASS:

    2024-04-17 12:41:50,019 - web_server - INFO - Passed runtime parameters: {"csv_file": "heating_prediction.csv", "features": ["degreeday", "solar"], "target": "heating_hours", "regression_model": "RandomForestRegression", "model_type": "heating_hours_degreeday", "timestamp": "timestamp", "date_features": ["month", "day_of_week"]}
    2024-04-17 12:41:50,020 - web_server - INFO -  >> Setting input data dict
    2024-04-17 12:41:50,021 - web_server - INFO - Setting up needed data
    2024-04-17 12:41:50,048 - web_server - INFO -  >> Performing a machine learning regressor fit...
    2024-04-17 12:41:50,049 - web_server - INFO - Performing a MLRegressor fit for heating_hours_degreeday
    2024-04-17 12:41:50,064 - web_server - INFO - Training a RandomForestRegression model
    2024-04-17 12:41:57,852 - web_server - INFO - Elapsed time for model fit: 7.78800106048584
    2024-04-17 12:41:57,862 - web_server - INFO - Prediction R2 score of fitted model on test data: -0.5667567505914477

## The predict method

To obtain a prediction using a previously trained model use the `regressor-model-predict` endpoint.

The list of parameters needed to set the data publish task is:

- `mlr_predict_entity_id`: The unique `entity_id` to be used.

- `mlr_predict_unit_of_measurement`: The `unit_of_measurement` to be used. (Defaults to `W`)

- `mlr_predict_device_class`: The `device_class` for the sensor to be used. (Defaults to `power`). See the Home Assistant documentation [here](https://www.home-assistant.io/integrations/sensor#device-class) for a list of available device_classes.

- `mlr_predict_friendly_name`: The `friendly_name` to be used.

- `new_values`: The new values for the features (in the same order as the features list). Also when using date_features, add these to the new values.

- `model_type`: The model type that has to be predicted

### Examples: 
```python
runtimeparams = {
    "mlr_predict_entity_id": "sensor.mlr_predict",
    "mlr_predict_unit_of_measurement": None,
    "mlr_predict_friendly_name": "mlr predictor",
    "new_values": [8.2, 7.23, 2, 6],
    "model_type": "heating_hours_degreeday",
}
```

Pass the correct `model_type` like this:
```bash
curl -H "Authorization: Bearer $EMHASS_API_TOKEN" -i -H "Content-Type:application/json" -X POST -d '{"new_values": [8.2, 7.23, 2, 6], "model_type": "heating_hours_degreeday" }' http://localhost:5000/action/regressor-model-predict
```
or
```bash
curl -H "Authorization: Bearer $EMHASS_API_TOKEN" -i -H "Content-Type:application/json" -X POST -d  '{"mlr_predict_entity_id": "sensor.mlr_predict", "mlr_predict_unit_of_measurement": "h", "mlr_predict_device_class": "duration","mlr_predict_friendly_name": "mlr predictor", "new_values": [8.2, 7.23, 2, 6], "model_type": "heating_hours_degreeday" }' http://localhost:5000/action/regressor-model-predict
```

A Home Assistant `rest_command` can look like this:

```yaml
predict_heating_hours:
  url: http://localhost:5001/action/regressor-model-predict
  method: POST
  headers:
    authorization: !secret emhass_bearer
    content-type: application/json
  payload: >-
   {
    "mlr_predict_entity_id": "sensor.predicted_hours",
    "mlr_predict_unit_of_measurement": "h",
    "mlr_predict_device_class": "duration",
    "mlr_predict_friendly_name": "Predicted hours",
    "new_values": [8.2, 7.23, 2, 6],
    "model_type": "heating_hours_degreeday"
    }
```
After predicting the model the following information is logged by EMHASS:

```
2024-04-17 14:25:40,695 - web_server - INFO - Passed runtime parameters: {"mlr_predict_entity_id": "sensor.predicted_hours", "mlr_predict_unit_of_measurement": "h", "mlr_predict_friendly_name": "Predicted hours", "new_values": [8.2, 7.23, 2, 6], "model_type": "heating_hours_degreeday"}
2024-04-17 14:25:40,696 - web_server - INFO -  >> Setting input data dict
2024-04-17 14:25:40,696 - web_server - INFO - Setting up needed data
2024-04-17 14:25:40,700 - web_server - INFO -  >> Performing a machine learning regressor predict...
2024-04-17 14:25:40,715 - web_server - INFO - Performing a prediction for heating_hours_degreeday
2024-04-17 14:25:40,750 - web_server - INFO - Successfully posted to sensor.predicted_hours = 3.716600000000001
```
The predict method will publish the result to a Home Assistant sensor.


## Storing CSV files  

### Docker container - how to mount a .csv files in data_path folder
If running EMHASS with the Docker method, you will need to volume mount a folder to be the `data_path`, or mount a single .csv file inside `data_path`

Example of mounting a folder as data_path *(.csv files stored inside)*. With `-v ./data:/data` the folder is also EMHASS's private folder (`DATA_PATH`, `/data` by default): it keeps `params.json` (with the Home Assistant token), the API token and its signing key there, so keep that folder private. To share CSV files with other tools, mount a second folder and set `data_path` to it (see [Change data_path](#change-data-path)).
```bash
docker run -it --restart always -p 5000:5000 -e LOCAL_COSTFUN="profit" -v ./data:/data -v ./config_emhass.yaml:/app/config_emhass.yaml -v ./secrets_emhass.yaml:/app/secrets_emhass.yaml --name DockerEMHASS <REPOSITORY:TAG>
```
Example of mounting a single CSV file
```bash
docker run -it --restart always -p 5000:5000 -e LOCAL_COSTFUN="profit" -v ./data/heating_prediction.csv:/app/heating_prediction.csv -v ./config_emhass.yaml:/app/config_emhass.yaml -v ./secrets_emhass.yaml:/app/secrets_emhass.yaml --name DockerEMHASS <REPOSITORY:TAG>
```

### Add-on - How to store data in a CSV file from Home Assistant

#### Change data_path
If running EMHASS-Add-On, Home Assistant cannot write into the add-on's own `/data` folder, so a CSV file written by Home Assistant has to go to a folder both can reach, such as `/share`.
To do this, set the `data_path` to a folder of its own under `/share`, for example `/share/emhass/`, in the addon *Configuration* page.

Every add-on that maps `/share` read-write can change that folder, so EMHASS uses a `data_path` other than its private folder for input only: it reads the CSV files you put there and writes nothing there. One file is not covered by this: `config.json` stays where `CONFIG_PATH` names (`/share/config.json` by default in the image), is read at every start and is written by the configuration page, so whatever can write `/share` can change the configuration EMHASS starts with, as before. In the add-on it cannot send a stored login or token somewhere new on its own: after the first start of this version, a database or remote solver server that changes there, and a login or token first stored while `config.json` is there, is held until a Home Assistant administrator confirms it (see [the configuration page](config.md)), and the start-up log warns about it while a login or token is stored. An add-on whose `config_path` option points under `/share` trusts the servers that file names at the first start of this version, for the logins and tokens stored then, with that warning; a `config.json` that is a link, or reaches `/share` through one, is never trusted. An add-on without a `/addon_configs` folder for EMHASS reads `/share/config.json` where it is, at every start; at its first start with this version every login stored then is held until it is confirmed, whether or not the file was there before. An add-on that has that folder moves an older `/share/config.json` that is a file of its own (not a link or a folder) into it only while no login or token is stored, or at the first start of this version (every login then held until confirmed); otherwise it logs a warning, leaves the file where it is and starts with the default configuration. Once the add-on has taken up `/share/config.json`, moved or read in place, every login or token first stored at a later start is held until it is confirmed too, and so is one first stored after `server_pins.json` was rebuilt. A `config_path` option naming a folder that does not exist makes EMHASS fall back to `/share/config.json`, which is then trusted no more than a file taken up there.

- Everything else EMHASS writes or reads back stays in the add-on's private `/data` folder (the folder `DATA_PATH` names), readable by EMHASS only: the saved configuration (`params.json`, which holds the Home Assistant token), the results page (`injection_dict.json`), the signing key (`data_signing.key`), trained models (`*_mlr.pkl`, `*_mlf.pkl`, `adjust_pv_regressor.pkl`), the weather and Open-Meteo caches, the results CSV files (`opt_res_latest.csv` and the others), the saved entities (`entities/`), `last_run.json`, `plan_latest.json`, the battery identification, the coordinator's and participant's records, the debug CSV files, `action_logs.txt` and `logger_emhass.log`. A CSV file made by `export-influxdb-to-csv` is kept there too; `regressor-model-fit` finds it by its name when `data_path` has no file of that name.
- What EMHASS reads from `data_path`: the CSV inputs (`data_weather_forecast.csv`, `data_load_forecast.csv`, `data_load_cost_forecast.csv`, `data_prod_price_forecast.csv`, the `csv_file` of the regressor) and, when `/data` has none, `long_train_data.pkl` and `test_df_final.pkl`. Each is opened by its name in that folder, never through a link and never when it is not a regular file; a CSV file is read up to 128 MiB. The history pickles are only used when they are the files that ship with EMHASS (recognised by their content); a `long_train_data.pkl` you made yourself (for example with `scripts/load_clustering.py`) has to be in `/data`. In Docker, copy it into the volume mounted on `/data`; the add-on has at present no way to place a file of your own in `/data`, so a `long_train_data.pkl` of your own cannot be used there. The image copies the `long_train_data.pkl` that ships with EMHASS into the folder `DATA_PATH` names when that folder has none, as it does the example results file (a copy that fails is logged and the container starts anyway).
- The first start of a shared layout: at the first start with `data_path` outside `/data` whose `/data` has no mark yet (see below), EMHASS takes over the latest results once, so `publish-data`, `/api/v1/plan`, `/api/v1/last-run` and `/healthz` answer as before until the next optimization. That is the first start after upgrading from an older version, but also the first start of a new install set up that way, and the first start after `data_path` is later moved out of `/data`: `opt_res_latest.csv`, `plan_latest.json` and `last_run.json` are read from `data_path` (by name, never through a link, a regular file of at most 8 MiB for the CSV file, 32 MiB for the plan and 1 MiB for the run record, parsed as CSV or JSON and checked for the shape EMHASS writes) and saved in `/data`, owner only. The CSV file must start with a `timestamp` column, have at most 1000 other columns, each named once and none in quotes (EMHASS never quotes a column name), and hold `P_Load` or `optim_status`; a run record or a plan stamped more than 5 minutes after the clock of the machine EMHASS runs on is refused. A `/data/opt_res_latest.csv` that is the example file EMHASS ships (the image copies it into the folder `DATA_PATH` names, `/data` by default, when that folder has none, and makes the folder, owner only, when it is not there; it is recognised by its SHA-256 digest, built into EMHASS) counts as absent here, so the results from `data_path` replace it. When `data_path` has none, or the one there is refused, the example stays, and `publish-data` answers as it did before with no results file in `data_path`: "run an optimization task first" (HTTP 400), nothing posted, until the first optimization. This is done once per private folder: a mark file in `/data` (`data_folder_import.json`) is made before anything is read, so a start that stops part way through does not try again, and the take-over runs again only after `/data` is emptied (a reset of the add-on's data, say). The mark belongs to the private folder, not to `data_path`: if the first start in a shared layout is a command run with another `--data` folder, the web server started later with the folder you meant does not take anything over. One that is refused is named in the start-up warning; when that is `opt_res_latest.csv`, run an optimization before the next `publish-data`. These three files are trusted as data at that one start: whoever could write `data_path` before that start chose what `publish-data` posts (battery setpoints included), what `/api/v1/plan` and `/api/v1/last-run` answer and what `/healthz` reports until the next optimization, as they could on every call before this version. On a new install the example file in `/data` counts as absent, so a results file already in `data_path` is taken over there too. If you are not sure what is in them, delete them from `data_path` before that first start, or run an optimization right after it. Nothing else is moved: models, caches, entities, logs, `battery_identification.json` and the coordinator's and participant's records (`coordinator_remote_commits.json`, `participant_commits.json`, `participant_plans/`) it kept in `data_path` before stay there and are no longer read or written, so a participant commit that was running at the upgrade is not resumed after it; the web server's start-up log lists them once per start. Fit each ML model again once (`forecast-model-fit`, `regressor-model-fit`); the rest is made again on its own. The web UI's results page is empty until the next optimization. The weather cache is fetched once and kept in `/data` from then on. The two old pickles (`params.pkl`, which held the token, and `injection_dict.pkl`) are deleted from `data_path` at start, except when `data_path` is itself a link: they are then left there, with a start-up warning, and you delete them by hand. See [Where your files are](#where-your-files-are) for files you read from `/share` before.
- The key must outlive the container: it lives in `/data`, which the add-on keeps. In Docker, mount a volume on the folder `DATA_PATH` names (`/data` by default); a container re-created without it gets a new key, and every model then has to be fitted again. When `DATA_PATH` names a folder that does not exist, the web server makes it (owner only); the command line stops with an error (see below for the one case where it does not use that folder).
- A `data_path` inside `/data` (for example `/data/emhass`) counts as private: nothing changes there. Whether `data_path` is private is decided from the two settings as written, never from the disk: a `data_path` that is a link to `/data` (or to a folder inside it) counts as shared, and its CSV files are not read through the link. The reverse is not checked: a `data_path` written as a folder inside `/data` that is in fact a link out to `/share` counts as private, and EMHASS then trusts what it finds there; only someone who can write `/data` can make such a link, so do not. (The command line checks this on the disk too, see below.) Keep `data_path` a real folder of its own, one level below `/share`.

The CSV files in `data_path` are data, and anything that can write `/share` can change them. Never point `DATA_PATH` itself at a shared folder: that is the folder EMHASS keeps private.

On Windows this layout is weaker, though EMHASS runs it the same way. The folder checks are made on the paths, so a link or junction put in place between a check and the use of the path is not caught: they can be raced. Mode `0600` (owner only) is POSIX only: on Windows the API token file (`emhass_api_token`) and the files EMHASS keeps in its private folder (`params.json`, `injection_dict.json`, `data_signing.key` and the others) get the permissions of the folder they are in. So on Windows keep both folders, `DATA_PATH` and `data_path`, writable and readable by your own account only.

The command line (`emhass --action ...`) without `DATA_PATH` (a checkout, a pip install) keeps its files in its data folder, as before: the `--data` folder, or without `--data` the `data` folder next to the configuration file, whatever the host has in `/data`. With `DATA_PATH` set (the Docker image built from this version sets `DATA_PATH=/data/`), the web server's rule applies to its data folder, whether that comes from `--data` or, without `--data`, from `--config`. A data folder outside the folder `DATA_PATH` names (`--data /share/emhass`, or `--config /share/config.json` without `--data`, which makes it `/share/data`) is a shared layout: the command line keeps its files (models, results, the log, the key) in the `DATA_PATH` folder, shared with the web server, reads only input from the data folder, takes over the latest results once as above, and says so in one line at start; it stops with an error when the folder `DATA_PATH` names does not exist. A data folder inside the `DATA_PATH` folder (`--data /data/emhass`) keeps its files where it is and uses the key in the `DATA_PATH` folder, the web server's, so a model either of them fits loads in the other. A command run with the configuration file in a shared folder is such a shared layout too: it uses up the one-time take-over of the `DATA_PATH` folder (writes its mark), and when that folder has no results of its own (or only the example) it takes over the `opt_res_latest.csv` found in the shared folder, so the web server started later takes nothing over. One case keeps the commands run inside the image as they were: without `--data`, the `data` folder of the emhass installation itself is the command line's own folder. The installation is the folder that holds `src/emhass` (`/app` in the image, the checkout for an editable install); a wheel installed with pip has none, so with `DATA_PATH` set even its default data folder is read for input only. Only that one folder counts, reached from a configuration file in the installation (no `--config`, or `--config /app/config.json`, gives `/app/data`); a configuration elsewhere in it (`/app/sub/config.json`, `/app/data/config.json`) does not. So `docker exec ... emhass --action dayahead-optim ...` reads and writes `/app/data` as before and does not touch the web server's files in `/data` (its results, entities and run record are not the ones the web server publishes, and it makes no import mark). Whether a folder is inside the `DATA_PATH` folder is decided from the path as written and from the disk; whether it is the installation's data folder, from the path as written only (the disk is not asked). A data folder (`--data`, or the one next to the configuration file) or a configuration folder that is inside the `DATA_PATH` folder as written, with a link or a junction anywhere below that folder, is not accepted, whether the link leads out of the folder or to another place inside it (`--data /data/sub` with `/data/sub` a link to `/share/x`): the command stops with one error line and exit status 2, before it reads or writes anything, so name the real folder, without links (a link can be pointed elsewhere between the check and the use, so it is not looked through). The same stop for a path written with a `..` component that leads into the `DATA_PATH` folder once the `..` is applied (`--data /data/sub/../sub2`), or a `--config` written with `..` that names the installation's configuration (`--config /app/sub/../config.json`): write the path without `..`. A path outside the `DATA_PATH` folder as written is read for input only, as any outside folder, whatever a `..` in it leads to: a link in it that leads out of the folder has its input read, and one that leads into the `DATA_PATH` folder is input only too, but what it leads to is not read as input. `DATA_PATH` itself must be the absolute path of a folder, written without `..`, and not the root of a file system (`/`, or `C:\` on Windows); the command line stops with one error line and a non-zero exit otherwise (the web server does not check it and uses the value as given). A link inside the installation (`/app/data` itself a link elsewhere) is trusted as written: only the owner of that folder (root in the image) can make one, so keep the installation writable by its owner only. More generally, nothing inside the `DATA_PATH` folder or the installation should be a link to, a mount of, or owned by a place that other users can write: a link to a file there (a linked `secrets_emhass.yaml`, say), `/app/data` as a link, a folder in `/data` owned by another user, and a hard link are followed, as before, except where the reads of the pickles EMHASS keeps (models, caches, a `long_train_data.pkl` of your own) refuse a link in a shared layout. A `DATA_PATH` whose parent folder others can write is trusted (it is your configuration), and a `DATA_PATH` set to an empty string counts as not set by the command line only: the web server reads it as an empty path, which is its working directory, so never set it empty. The secrets file follows the same rule: without `--secrets`, a `secrets_emhass.yaml` next to a configuration file that is not in the `DATA_PATH` folder (or inside it) and not in the installation folder itself is not read, since whatever can write that folder could name another server and receive the Home Assistant token from the environment. The command line then reads the file `SECRETS_PATH` names, else `/app/secrets_emhass.yaml` (the installation's), else none (the secrets come from `EMHASS_URL`, `EMHASS_KEY` or `SUPERVISOR_TOKEN`), and says so in one line at start; when a `secrets_emhass.yaml` is there beside the configuration and is not read, that is a warning (on the console too), since its settings (Home Assistant URL and token, time zone, location) are then not used: pass `--secrets <path>` if you trust the file. An explicit `--secrets` is read as given. The installation is trusted for secrets only as the folder itself: a configuration in a subfolder of it (`/app/sub/config.json`) is not. Scripts and library callers that set only `data_path` get the same as before: their data folder is the private folder. So inside a container this protection needs `DATA_PATH`: in an image that does not set it (one built from an older Dockerfile, or an add-on image built without that line) set it yourself, or a command run with `--data /share/emhass` or `--config /share/config.json` keeps its files in that folder on `/share` and follows links there, as before. The web server uses `/data/` without `DATA_PATH` too.

A `config.json` bind-mounted on its own (`docker run -v ./config.json:/share/config.json ...`) cannot be replaced whole, so the configuration page writes it in place; that write is refused, with "config.json was not saved" and the reason, when `config.json` is a link, not a regular file, has a second (hard) link, is mounted read-only, was replaced on the host (the file the container holds has no name left there: restart the container to mount the new one), or is in the private folder. While it is written in place, `config.json` begins with a NUL byte and does not parse, for at least 50 ms on every save; the first byte is written last. So if EMHASS is stopped part way through, or a step of the write fails after the first byte was overwritten (a full disk, an I/O error, the file system turned read-only), `config.json` is left unparsable and its old content is gone; the save answers an error, and EMHASS starts as it does with a broken `config.json` (as an empty one did before) until `config.json` is restored, so keep a copy. A program that reads `config.json` meanwhile gets the old file, the new one or one that does not parse, never a mix of the two that parses, as long as it reads the file in one go and that read lasts less than the 50 ms the write waits after its first byte. This rests on timing, not on a lock: a program that reads part of the file, waits 100 ms or more and then reads the rest can get the start of the old file and the end of the new one, which may parse. EMHASS reads `config.json` in one call. So a `config.json` bind-mounted inside `/data` (`-v ./config.json:/data/config.json`) is read but no longer saved from the configuration page: mount it elsewhere (the default `CONFIG_PATH` is `/share/config.json`), or mount its folder instead of the file.

#### Where your files are

With `data_path` outside `/data` (for example `/share/emhass` in the add-on), EMHASS no longer writes anything there. What you may have read from `/share` before, and how to get it now:

- The results of the last optimization (`opt_res_latest.csv`, and with `save_data_to_file` the dated `opt_res_dayahead_<date>.csv` and `opt_res_naive_mpc_<date>.csv` and `opt_res_perfect_optim_<costfun>.csv`): in `/data`, for example `/data/opt_res_latest.csv`. (The regressor's `csv_file` is an input: it is still read from `data_path`.) From Home Assistant, read the published sensors, or `GET /api/v1/plan` (the plan as JSON rows) and `GET /api/v1/last-run` (the last run's status and timings), both with the API token. The web UI's results page shows the same table.
- The saved entities (`entities/*.json`, `entities/metadata.json`, used by `continual_publish` and `entity_save`): `/data/entities/`. They are what `publish-data` posts to Home Assistant; read the sensors there.
- The action log (`action_logs.txt`) and `logger_emhass.log`: `/data/`. The same lines go to the console, so in the add-on they are in the add-on's log page; an action that fails returns its own error lines in its HTTP response.
- Trained models (`*_mlf.pkl`, `*_mlr.pkl`, `adjust_pv_regressor.pkl`) and the weather cache: `/data/`, signed with this install's key, so a copy only loads on the install that made it; another install fits its own.
- A CSV file made by `export-influxdb-to-csv`: `/data/<csv_filename>`; `regressor-model-fit` finds it there by its name.

In the add-on, `/data` is reachable only from the add-on itself; a Home Assistant backup of the add-on contains it. In Docker, `/data` is the volume you mount on `DATA_PATH`, so the files are in that folder on the host. Copying chosen files back to `data_path` for other tools (an opt-in export folder) is not built.

Downgrading to a version before this one: the older version reads `data_path` again and finds the files it left there before the upgrade, so its `publish-data` posts that old plan as current until its next optimization. It also writes its own files into `data_path` again, `params.pkl` among them, which holds the Home Assistant token. Run an optimization right after downgrading.

#### Store sensor data to CSV

Notify to a file
```yaml
notify:
  - platform: file
    name: heating_hours_prediction
    timestamp: false
    filename: /share/heating_prediction.csv
```
Then you need an automation to notify to this file
```yaml
alias: "Heating csv"
id: 157b1d57-73d9-4f39-82c6-13ce0cf42
trigger:
  - platform: time
    at: "23:59:32"
action:
  - service: notify.heating_hours_prediction
    data:
      message: >
        {% set degreeday = states('sensor.degree_day_daily') |float %}
        {% set heating_hours = states('sensor.heating_hours_today') |float | round(2) %}
        {% set solar = states('sensor.solar_daily') |float | round(3) %}
        {% set time = now() %}

          {{time}},{{degreeday}},{{solar}},{{heating_hours}}
```
