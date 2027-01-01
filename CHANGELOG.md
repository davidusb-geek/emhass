# Changelog

## 0.22.0 - 2027-01-01

This release brings major usability upgrades, including a guided setup wizard for first-time users, an optional built-in scheduler for day-ahead and MPC runs, and a new home battery sizing and ROI analysis tool. It also expands thermal modeling (`heat_topology` passive flows, internal gains, and configurable heat-pump temperatures), adds battery active power loss and tax corrections, and enhances load forecasting with a `week_mean` method and ML daily lags. Rounding out the update are timestamped price maps for per-load overrides, OpenAPI schema improvements, and key fixes for sequence load startup penalties and self-consumption cost reporting.

### Improvement
- feat: support configurable heat-pump source temperature (@lutorm)
- feat: passive storage-to-storage flows in heat_topology (#1521) (@vds00718)
- feat: internal gains and stoves on a heat_topology zone (@vds00718)
- feat: optional names for deferrable loads (#1500) (@smarthomejunkie)
- Show the effective ML and naive load forecast durations in results (@lucpo1)
- feat: optional built-in scheduler for day-ahead and MPC runs (@smarthomejunkie)
- feat: support timestamped price maps in cost_forecast_per_deferrable_load (@meks007)
- feat(ui): preserve separate tariff sensors and clarify live vs dry-run in setup wizard (@davidusb-geek)
- feat: add battery_active_power_loss, a fixed loss while a battery charges or discharges (@thijsdortmann)
- feat(ui): add pre-filled runtime parameter forms for all Advanced actions (@davidusb-geek)
- feat: allow ML load forecasts to switch to persistence after a cutoff (@lucpo1)
- Add optional battery energy tax correction to profit optimization (@jrswgtr)
- build(deps): bump google/osv-scanner-action/.github/workflows/osv-scanner-reusable.yml from 2.7.1 to 2.8.1 in the github-actions group (@dependabot[bot])
- build(deps): update cvxpy requirement from <1.10.0,>=1.6.0 to >=1.6.0,<1.11.0 (@dependabot[bot])
- feat: per-timestep supply_temperature on heat_topology heat pump sources (@vds00718)
- feat: add generated_at attribute and post optim_status last (@Blizzeq)
- feat: add action_name enum and RuntimeParams schema to OpenAPI (@Blizzeq)
- feat: add publish routing keys to runtime_params.json (@Blizzeq)
- feat: support power-change cost for modulating thermal_config loads (#1497) (@meks007)
- feat: daily lags in the ML forecaster with 30 days of training data or more (@JavierEscobarOrtiz)
- feat: mean bias error (MBE) in the load forecast calibration report (@JavierEscobarOrtiz)
- feat: add home battery sizing & techno-economic ROI analysis tool (@davidusb-geek)
- feat: week_mean load forecast method (mean of the last 7 days) (@JavierEscobarOrtiz)
- test: make WebSocket history tests independent of the current date (@MMicieli)
- feat(ui): guided setup wizard for first-time users (@smarthomejunkie)
- build(deps): bump SonarSource/sonarqube-scan-action from 8.5.1 to 9.0.0 (@dependabot[bot])

### Documentation
- docs: add a two-EMHASS walkthrough and simplify the coordinated backend page (@ameetdesh)
- docs: record live Sonar PR verification (#1401) (@MMicieli)

### Fix
- fix: replace orjson with meteorjson (#1522) (@timvink)
- fix: allow a regressor fit without timestamp (@mekkyz)
- fix(optimization): support a startup penalty on sequence loads (@OptimalNothing90)
- fix(optimization): report the net energy cost in cost_fun_selfcons (@OptimalNothing90)

## 0.21.0 - 2026-12-20

EMHASS v0.21.0 refreshes the user experience with a new dark theme and README video tutorials, while expanding core modeling and forecasting capabilities through finer MPC timestep control, more realistic battery and deferrable load physics, periodic ML features, and an upgrade to `skforecast` 0.28 with pandas 3 support. Under the hood, this release strengthens security and reliability across the participant API, TLS configuration, and CI test infrastructure, while fixing key issues in historical data retrieval, SOC recovery, coordinator load limits, configuration-page error handling, battery identification logging, and mobile Plotly chart rendering. 

**Upgrade notice:** In order to keep an upgraded `skforecast` the following action is needed by users: models fitted with a previous EMHASS version must be fitted again with `forecast-model-fit` (and tuned again if they were tuned).

### Improvement
- feat(ui): modern dark theme (CSS only) (@smarthomejunkie)
- build(deps): bump the codeql-action group with 2 updates (@dependabot[bot])
- feat(ci): automate Sonar analysis of pull requests, including forks (#1401) (@MMicieli)
- test: migrate remaining forecast HTTP mocks to HttpTestServer (@MMicieli)
- feat: optional shortened first MPC timestep (#1445) (@MMicieli)
- feat: periodic time features and scaling in the ML forecaster (@JavierEscobarOrtiz)
- chore: update skforecast to 0.28 (first version with pandas 3 support) (@JavierEscobarOrtiz)
- feat: optional on-state overhead power for deferrable loads (#1254) (@LesIT1)
- Add battery self-discharge to SOC balance (@bferanmi806-sketch)
- Add deferrable power-change penalty (@bferanmi806-sketch)
- test: migrate RetrieveHass and battery HTTP mocks to HttpTestServer (@MMicieli)
- build(deps): bump the codeql-action group with 2 updates (@dependabot[bot])
- Participant API hardening: commit records, logs and publish setup (@ameetdesh)

### Documentation
- docs: add video tutorial section to README (@smarthomejunkie)

### Fix
- fix: keep the time features flag in step with the fitted model (@JavierEscobarOrtiz)
- fix: correct configuration keys, load forecast CSV and timestep units (@Moohan)
- fix: consistent ssl_no_verify, no raw error text in commit replies, configuration page error handling, and test hardening (#1480) (@MMicieli)
- fix(coordinator): fall back when a remainder step breaks a group max_power at its ON level (@LesIT1)
- fix: count merged token keys without relying on PyYAML flatten_mapping (@JoshC1994)
- fix: battery identification log says "no change needed" when settings already match (@JoshC1994)
- Fix server pin tests at UTC midnight (@bferanmi806-sketch)
- fix(ci): document CPU baseline and fail Docker tests on startup errors (#1358) (@MMicieli)
- fix: bound battery identification logging and recover unreadable caches (@MMicieli)
- fix(retrieval): preserve held state across midnight buckets (@bferanmi806-sketch)
- fix: allow below-minimum SOC without PV recovery (@bferanmi806-sketch)
- fix: time-weight REST history buckets (@bferanmi806-sketch)
- fix: restore Plotly toolbar icons, responsive mobile chart scaling (@davidusb-geek)

## 0.20.0 - 2026-12-06

Version 0.20.0 focuses on **security hardening**, **resource bounds**, and **container isolation**, alongside behavior changes that may require configuration updates on existing deployments. Check the [published advisories](https://github.com/davidusb-geek/emhass/security/advisories) for full details.

### Security
- **Private data folder & signed state**: EMHASS now stores all generated state, results, logs, and models in its private `DATA_PATH` folder (`/data/` in Docker and the Home Assistant add-on) and treats `data_path` as read-only input when the two differ. `params.pkl` and `injection_dict.pkl` are replaced by `params.json` and `injection_dict.json` (mode `0600`), and ML/PV/weather `.pkl` files are authenticated with HMAC-SHA256 (`data_signing.key`). (@LesIT1)
- **Browser `Host`, `Origin`, framing, and CSP guards**: Added `Content-Security-Policy`, `X-Frame-Options: SAMEORIGIN` / `frame-ancestors 'self'`, `Origin` checks on state-changing requests, and `Host` allowlisting (`EMHASS_ALLOWED_HOSTS`, `EMHASS_FRAME_ANCESTORS`). Plotly charts now render as SVG instead of `eval`-based WebGL traces. (@LesIT1)
- **Bounded runtime and saved parameters**: Added `PARAM_BOUNDS` and per-solve memory/step budgets across `/set-config`, `/action/*`, `/get-json` (YAML anchors/aliases disabled), PV-bias, and thermal calibration payloads. (@LesIT1)
- **Database credential binding & read timeouts**: `/set-config` now refuses changing InfluxDB/VictoriaMetrics host/port or downgrading SSL while credentials are stored, and enforces strict connect/read timeouts off the event loop. (@LesIT1)
- **Bounded Home Assistant & Supervisor replies**: Enforced decompressed response size caps, connection/read timeouts, `no_attributes` history queries (with `aiohttp>=3.14.5`), and prioritized control-entity publishing within a 300 s budget. (@LesIT1)
- **Malformed-request guard & log rotation**: Malformed HTTP/WebSocket targets and `Host` headers now return `400` before reaching Quart, default Gunicorn worker restarts by request count are disabled (`MAX_REQUESTS` remains opt-in), and `action_logs.txt` is automatically trimmed above 4 MiB. (@LesIT1)

### Migration (action needed)
- **Shared `data_path` layouts (`/share/emhass` in the HA add-on, or `--data` outside `DATA_PATH`)**: `data_path` is now input-only (for CSV inputs). Generated files (`opt_res_latest.csv`, `plan_latest.json`, `last_run.json`, `action_logs.txt`, `entities`, and `.pkl` models) are written only to `DATA_PATH` (`/data/`). Latest results are imported once on first start; **re-fit ML forecaster/regressor models once** after upgrading, and ensure `/data` is persisted in Docker so `data_signing.key` is kept across restarts.
- **Home Assistant Webpage / iframe cards**: Framing from another origin or port (e.g., `:8123` framing `:5000`) is now blocked by default. Set `EMHASS_FRAME_ANCESTORS` (or the `emhass_frame_ancestors` add-on option) to allow your framing origin; Home Assistant Ingress continues to work without changes.
- **Reverse proxies, Tailscale (`*.ts.net`), and custom domains**: When behind a proxy that rewrites `Host`/`Origin`, or when accessing EMHASS via non-local hostnames with API auth disabled, add the public hostname/origin to `EMHASS_ALLOWED_HOSTS` (or `emhass_allowed_hosts` in the add-on).
- **`continual_publish`**: The background publish loop now starts only when `continual_publish: true` is enabled in the saved configuration; passing `"continual_publish": true` only in runtime parameters no longer starts it.
- **Database settings & parameter limits**: Moving an InfluxDB/VictoriaMetrics host or disabling SSL while credentials are stored must be done in `config.json` (or by a Home Assistant admin via Ingress). Requests or saved configs exceeding `PARAM_BOUNDS` now return `400`.

### Improvement
- test: migrate Solcast and Forecast.Solar response mocks to HttpTestServer (@MMicieli)
- test: migrate Solcast rooftop validation and weather cache tests off aioresponses (@MMicieli)
- build(deps): bump actions/checkout from 4.4.0 to 7.0.1 (@dependabot[bot])
- build(deps): bump actions/upload-artifact from 6.0.0 to 7.0.2 (@dependabot[bot])
- build(deps): bump astral-sh/setup-uv from 5.4.2 to 10.4.0 (@dependabot[bot])
- build(deps): bump actions/setup-python from 5.6.0 to 7.1.0 (@dependabot[bot])
- build(deps): bump peter-evans/repository-dispatch from 3.0.0 to 4.0.1 (@dependabot[bot])
- build(deps): bump github/codeql-action/analyze from 3.39.5 to 4.39.5 (@dependabot[bot])
- build(deps): bump actions/download-artifact from 6.0.0 to 8.0.2 (@dependabot[bot])
- build(deps): bump conda-incubator/setup-miniconda from 3.3.0 to 4.1.0 (@dependabot[bot])
- build(deps): bump codecov/codecov-action from 5.5.5 to 7.1.1 (@dependabot[bot])
- build(deps): bump SonarSource/sonarqube-scan-action from 7.2.1 to 8.5.1 (@dependabot[bot])
- build(deps): bump google/osv-scanner-action/.github/workflows/osv-scanner-reusable.yml from 2.0.1 to 2.7.1 in the github-actions group (@dependabot[bot])
- feat(docker): let the image run as a non-root user (@LesIT1)
- ci: check the bundled CEC databases against a rebuild from their sources (@LesIT1)
- chore: Pin CI actions to commit SHAs, trim workflow permissions, drop unused dependencies (@LesIT1)

### Documentation
- docs: clarify battery SOC defaults and target semantics (#1421) (@MMicieli)
- docs: send battery SOC with an explicit unit and correct recovery guidance (@MMicieli)

### Fix
- fix: restore CI test matrix after state_files and signed model changes (@davidusb-geek)
- fix: check the SoC sensor and rooftop ids, start continual_publish from the saved config (@LesIT1)
- fix: private data folder, signed state, data_path as input only (@LesIT1)
- fix: bound Home Assistant replies by size, time and shape (@LesIT1)
- fix: check server names and origins, send framing and content policies (@LesIT1)
- fix: bound the runtime and saved settings that size one run (@LesIT1)
- fix: keep a stored database login with its server, and bound database reads (@LesIT1)
- fix: return 400 for malformed requests that made Quart raise, and stop restarting the worker by request count by default (@LesIT1)
- fix: keep lock and counter files in a temp folder of EMHASS's own account (@LesIT1)
- fix(ci): enforce Sonar quality gates and document fork PR verification (#1401) (@MMicieli)

## 0.19.0 - 2026-11-25

Version 0.19.0 is a major release featuring a **modernized Web UI**, **native federated multi-site optimization**, and important **security hardening** improvements:

- **Modernized Web UI**: A complete overhaul of the dashboard, action views, and configuration pages for a cleaner, more responsive experience. Also hopefully easier for new users on-boarding.
- **Federated Coordinator & Participant API**: Native Dantzig-Wolfe coordinated optimization (`optimization_backend: dantzig_wolfe`), remote solver support, and the Participant API—complete with Home Assistant add-on secret configuration for multi-site deployments.
- **Security Hardening**: Overal improve of code security and addressed SonarQube Cloud findings. Check the [published advisories](https://github.com/davidusb-geek/emhass/security/advisories) for mode detail.

Many thanks to all contributors! Special mention to @ameetdesh, @LesIT1 and @MMicieli for the huge amount of work to make this possible!

### Improvement
- test: isolate ML DST recorder state between tests (Stage 4D-1) (@MMicieli)
- test: replace the pickled HTTP response fixtures with JSON bodies (@LesIT1)
- feat: Participant API: its secrets from the Home Assistant add-on's options (@ameetdesh)
- feat: soft soc_floor with hold and battery_discharge_availability for naive-mpc-optim (#1348) (@LesIT1)
- feat: extend deferrable_load_groups to batteries, weights, per-step limits and overlapping budgets (#1366) (@LesIT1)
- test: Stage 4C-2 tighten exception-test assertions (S5778, S8714) (@MMicieli)
- test: Stage 4C-1 — improve assertion clarity and specificity (@MMicieli)
- test: Stage 4B (S8997) — isolate shared test state and fixtures (@MMicieli)
- test: Stage 4A clarify NaN and cache-key stability assertions (@MMicieli)
- feat: EMHASS webui modernization (@davidusb-geek)
- test(forecast): cover #1287 Copenhagen Open-Meteo PV publishing across DST (@MMicieli)
- feat: Remote solvers and the participant API, native (stacked on #1362) (@ameetdesh)
- feat: hold short battery sensor silences at the last recorded state (#1073) (@LesIT1)
- ci: parallelize isolated DST coverage tests (Stage 3D) (@MMicieli)
- feat: Coordinated backend, native (optimization_backend: dantzig_wolfe) (@ameetdesh)

### Documentation
- docs: note that a hybrid inverter treats the PV forecast as DC (#1350) (@LesIT1)

### Fix
- fix: honour ssl_no_verify, log the listen address in use, match site names whole (@LesIT1)
- fix(docker): let the container start without network access (@LesIT1)
- Fix Docker run command --rm and --restart can be together in a run co… (@pgroene)
- fix: Remove '--rm' flag from Docker run command (@pgroene)
- fix: plan from the battery target when the SoC sensor cannot be asked (@draarivpatel-ui)
- fix: log the runtime parameters as JSON (#468) (@kirill-morozov-n)
- fix: use a reserved .invalid name for the example hass_url (@LesIT1)
- fix: put every REST history day on one epoch-anchored grid (#1381) (@LesIT1)
- fix: publish to one /api/states/ on a Core URL without a trailing slash (@LesIT1)
- fix: use one Supervisor URL check on every REST path (#1403) (@LesIT1)
- fix: align Open-Meteo weather and covariates by timestamp (#1353) (@MMicieli)
- fix: keep websocket statistics gaps for battery identification only (#1360) (@LesIT1)
- fix: count charge efficiency in the soc_target reach check (@LesIT1)
- fix: stop serving a retained near-ceiling battery_id estimate after an agreement hold (#1294) (@LesIT1)
- fix: read EMHASS_KEY for long-lived token (@anubhavlal07)
- fix: sanitise dry-run API error logs (CWE-117) (@MMicieli)
- fix: Addressing SonarQube Cloud issues (@davidusb-geek)
- fix(security): remove configuration UI DOM-XSS sinks (@MMicieli)
- fix(config UI): render parameter definition metadata as text (@MMicieli)
- fix: honor max_thermal_power on a thermal_battery load, and let supply_temperature follow a per-step profile (@pawelmaliczak)
- fix: do not warm-start HiGHS on an OptimizationCache hit (#1364) (@mathiasi)

## 0.18.11 - 2026-11-18
### Fix
- Fix Home Assistant add-on ingress port (8099) and expose `emhass_api_token` configuration option

## 0.18.10 - 2026-11-17

### Security
- **The web API now requires a token** Configuration and secrets changes, optimization runs and Home Assistant publishing used to be open to anyone who could reach the port. Every request except `/healthz`, `/login` and `/logout` now needs `Authorization: Bearer <token>` (or the browser login cookie). The server is closed by default: with no token configured EMHASS generates one at first start and keeps it in the data folder (`emhass_api_token`, mode 0600), and answers `503` if it cannot. See `docs/api_authentication.md`.
- Home Assistant add-on: ingress is served on its own port (8099) and trusted only for the Supervisor's address; the published API port always needs the token. The add-on release must declare `ingress_port: 8099` and the option `emhass_api_token`.
- The session cookie is set without a `Path`, the servers no longer let `X-Forwarded-For` choose the peer address, and the token is masked in every log record.
- Builds on the opt-in authentication merged in #1351 (@LesIT1).

### Migration (action needed)
- Add `Authorization: Bearer <token>` to every `rest_command`, `shell_command`, `curl`, Node-RED request and script that calls the EMHASS API; calls without it get `401`. The documentation examples show the header.
- Docker: keep `-v <host>/data:/data` (or set `EMHASS_API_TOKEN`), otherwise a container started with `--rm` generates a new token on every start.
- Read-only routes (`/api/v1/plan`, `/api/v1/last-run`, the web pages) need the token as well.
- `EMHASS_API_AUTH_DISABLED=true` restores the old unauthenticated behaviour on a network you fully control; it is logged at every start.

### Improvement
- test: fix false-positive HTTP session reuse test (Stage 3C) (@MMicieli)
- chore(deps): remove redundant dependencies and macOS CI preinstall (Stage 3B) (@MMicieli)
- test: make ML forecaster fixtures deterministic (Stage 3A) (@MMicieli)
- test: cover forecast interpolation, resampling and Solcast row periods (stage 2F) (@MMicieli)
- feat: opt-in API token authentication for the web server (@LesIT1)
- test: add thermal heat-balance and DP dispatch invariants (Stage 2E) (@MMicieli)
- test: verify deferrable-load min ON/OFF state invariants (Stage 2D) (@MMicieli)

### Documentation
- docs(cookbook): align the test notes of the custom PV forecast recipe (@JustAnotherPU)

### Fix
- fix: battery-first no longer penalizes import the battery cannot replace (#1253) (@LesIT1)
- fix: honour fractional operating hours of a semi-continuous load with one remainder step (#1105) (@MMicieli)

## 0.18.9 - 2026-11-14

Version 0.18.9 delivers critical web API security hardening alongside major functional upgrades, including full multi-inverter optimization and UI support, per-step availability masks for deferrable loads and heat sources, expanded Python 3.12–3.14 compatibility, and numerous reliability fixes across forecasting, thermal modeling, and atomic configuration saving. Many thanks to @LesIT1, @MMicieli, @thorstenhornung1, @JustAnotherPU, and @snauwaertc for their outstanding work, testing, and documentation contributions that made this release possible.

### Improvement
- test: add asymmetric-efficiency battery physics invariants (Stage 2C of #1269) (@MMicieli)
- Document runtime parameters and configurations (@davidusb-geek)
- test: Stage 2B (#1269) - tolerate solver noise in SOC deficit regression (@MMicieli)
- test: Stage 2A (#1269) - detect ignored per-load cost overrides (@MMicieli)
- feat: publish per-inverter sensors and the inverter attribute (#1150) (@LesIT1)
- feat: web UI per-inverter lists follow number_of_inverters (#1150 PR 5) (@LesIT1)
- feat: run more than one inverter, with PV clip and hybrid spill (#1150 PR 3b) (@LesIT1)
- feat: guards for more than one inverter, refusal kept (#1150 PR 3b, part 1) (@LesIT1)
- test: add aiohttp test-server fixture and migrate representative HTTP tests (@MMicieli)
- feat: per-inverter optimizer model, refusal kept (#1150 PR 3a) (@LesIT1)
- test: frozen-number pins for the one-inverter optimizer (#1150) (@LesIT1)
- feat: per-plant PV forecast series and P_PV_plant columns (#1150 PR 2) (@LesIT1)
- Stage 2 of #1220: Python 3.12-3.14 support and aioresponses/aiohttp 3.14 test compatibility (@MMicieli)
- feat: per-inverter config keys and validation (#1150, PR 1 of 6) (@LesIT1)
- chore: cleaning Dockerfile and github Workflows warnings (@davidusb-geek)
- feat: per-step availability mask for deferrable loads and heat sources (def_availability) (@thorstenhornung1)

### Documentation
- docs(cookbook): add custom PV forecast injection recipe (@JustAnotherPU)
- docs: cookbook recipe for two hybrid inverters (#1150) (@LesIT1)
- test/docs: AC-coupled battery-only inverter curve accounting (#1271) (@MMicieli)
- docs: count EV deadlines in elapsed steps from the first step and keep them strict (#1223) (@MMicieli)
- docs: make DST- and start-time-sensitive examples follow the first-step time grid (#1223) (@MMicieli)
- docs: fix parseable examples and fail-closed Node-RED SOC input (#1223) (@MMicieli)

### Fix
- fix: prevent log injection from cached battery-identification values (@MMicieli)
- fix: use interval-average PV power for Open-Meteo forecasts (@MMicieli)
- fix: do not enforce thermal_config bounds inside the thermal_inertia lag window (@snauwaertc)
- fix: validate battery_stress_segments and inverter_stress_segments (@LesIT1)
- fix: single-flight guard and atomic result files for live optimizations (refs #1304) (@MMicieli)
- fix: write config.json and params.pkl whole, one save at a time (@LesIT1)
- fix: refuse a request body orjson cannot write with a 400 (@LesIT1)
- fix: bound number_of_batteries at 100 and refuse a bad count with a 400 (@LesIT1)
- fix: replace deprecated aiohttp.BasicAuth in VictoriaMetrics authentication (@MMicieli)
- fix: read inverter_stress_segments for the inverter stress cost (@LesIT1)
- fix: hold near-ceiling battery identification fits backed only by the same-source cross-check (#1072) (@LesIT1)
- fix: stop Forecast.Solar overnight gaps becoming phantom PV (#1267) (@MMicieli)
- Fix config UI HTML-encoding of configuration values (#1290) (@MMicieli)
- fix: patching the thermal excess building gains (@davidusb-geek)

## 0.18.8 - 2026-11-01

### Improvement
- test: complete Stage 1 correctness and isolation fixes (#1269) (@MMicieli)
- test: isolate command-line and Home Assistant test side effects (#1269) (@MMicieli)
- style: remove two invalid CSS declarations (@MMicieli)
- test: isolate the Forecast.Solar and list-cache tests from the data-directory cache (@MMicieli)
- test: isolate the Solcast forecast tests from the data-directory cache (@MMicieli)
- test: isolate the Open-Meteo forecast tests from the data-directory cache (@MMicieli)
- test: make forecast index start assertions effective (#1269) (@MMicieli)
- test: make battery charge derating tests independent of solver tie-breaking (@MMicieli)
- chore: align Codecov coverage collection with pytest (#1269) (@MMicieli)
- feat: per-battery availability windows (EV / V2G battery that is not always connected) (@scruysberghs)
- chore(deps): update cvxpy requirement from <1.8.0,>=1.6.0 to >=1.6.0,<1.10.0 (@dependabot[bot])
- test: forward feasible_incumbent in the DP-refinement acceptance recorder (@MMicieli)
- feat: use VictoriaMetrics series entity labels produced by the HA Prometheus integration (@Crosenhain)
- feat: retry a timed-out weather fetch instead of stalling the cycle (@HFZR2005)

### Documentation
- docs: update param_definitions.json (@sajonasra)

### Fix
- fix: reject weather CSV data shorter than the forecast grid (@MMicieli)
- fix: improve web UI accessibility (@MMicieli)
- fix: preserve the current view when Basic/Advanced loading fails (@MMicieli)
- fix: fail closed when the configuration cannot be loaded (@MMicieli)
- fix: perfect-optim solves every historical window across a DST change (@MMicieli)
- fix: forward zero MIP gap to HiGHS (@bferanmi806-sketch)
- Fix MLForecaster DST horizons and load-history timestamp alignment (@MMicieli)
- fix: fetch weather covariates older than the forecast API reach from the Historical Forecast API (#1125) (@odiechoo)
- fix: use the peak power of sequence loads when publishing deferrable states (@Blizzeq)
- fix: preserve excess building gains in thermal temperature predictions (@renaatdb)

## 0.18.7 - 2026-10-23

### Improvement
- test: deterministic DP-refinement fixture and DST-safe fixed-clock fixtures (#1247, #1248) (@MMicieli)
- test: use an explicit tight MIP gap in the zone-overshoot last-step test (#1246) (@MMicieli)
- chore: align Python 3.11–3.13 support and CI (#1220 stage 1) (@MMicieli)
- feat: keep a time-limited solve's feasible plan; keep mutual exclusion in the relaxed fallback (#539) (@snauwaertc)
- feat: dry run: POST /api/v1/dry-run/<action> solves and returns the plan, writing nothing (@ameetdesh)
- test: add a drift guard for config_defaults and param_definitions (@HFZR2005)

### Documentation
- docs: thermal planning guide and a hybrid heating walkthrough (#539) (@snauwaertc)
- docs(cookbook): add Node-RED/MQTT/evcc EV charging recipe (no Home Assistant) (@OptimalNothing90)

### Fix
- fix: seed the thermal-lag dead zone with heat already in flight (prior_heat) (#539) (@snauwaertc)
- fix: handle NaN values in power columns when formatting injection dict (@Blizzeq)

## 0.18.6 - 2026-10-16

Rolling out anew version of EMHASS loaded with a bunch of fixes and improvements.
Update to this version to prepare for the upcoming DST change challenge.
Thanks to all contributors.

### Improvement
- test: DST regression suite for the time grid and forecast transport (#1189) (@MMicieli)
- feat: cap a heat pump's delivered heat with max_thermal_power (#539) (@snauwaertc)
- feat: opt-in DP COP refinement for shared-tank heat pumps (part 2 of #1187) (@snauwaertc)
- feat: dynamic-programming solver for a heat-pump-charged store (part 1 of #1187) (@snauwaertc)

### Documentation
- docs: clarify the DST-safe time-grid contract and Nordpool forecasts (#1189) (@MMicieli)
- docs: fix the Nordpool examples (timestamp mapping, no prepended value, hourly 24-entry days only) (#1189) (@MMicieli)
- docs: the DP COP refinement and the thermal math model (part 3 of #1187) (@snauwaertc)
- docs: cookbook recipes for DHW and heat pump (@snauwaertc)

### Fix
- fix: rebuild the cached problem when a sequence load's running state changes (@Blizzeq)
- fix: keep a positive deferrable load start when the end timestep is 0 or negative (@Blizzeq)
- fix: reject a state of charge above 1 before it reaches the solver (@HFZR2005)
- fix: keep the captured forecast start across Forecasts built from one params dict; explicit tz origin (#1189 follow-up) (@MMicieli)
- fix: keep forecast values on their UTC instants across a DST change (#1189) (@MMicieli)
- fix: use one UTC-safe time grid per request (#1189) (@MMicieli)
- fix: use the configured load sensor as var_model when var_model is unset or the stock default (@Blizzeq)
- fix: scale the soc_final penalty by the self-consumption big-M (@Blizzeq)
- fix: warn when heat_topology replaces configured loads; keep shared_thermal_tanks from config.json (@snauwaertc)
- fix: forward current_period_peak through the dayahead capacity-tariff path (@snauwaertc)
- fix: price a temperature bound that free gains alone break, instead of an infeasible run (@snauwaertc)
- fix: read def_load_config from config.json into optim_conf (@Blizzeq)
- fix: sleep to the next continual_publish period boundary (@Blizzeq)
- fix: interpolate interior Forecast.Solar gaps at sub-hourly steps (@Blizzeq)
- fix: replace fillna(method=...) removed in pandas 3 in the weather safety fill (@Blizzeq)
- Fix: validate Open-Meteo covariate cache span (@Unplanted6505)
- fix(command_line): fallback to nearest index when ffill/bfill returns -1 (@Blizzeq)

## 0.18.5 - 2026-10-09

This release brings massive upgrades to the thermal modeling engine, advanced hybrid-inverter configurations, and robust fixes for DST transitions and forecasting.

Thanks to @snauwaertc for an incredible overhaul of the thermal engine and heat topology.
On Batteries & Inverters, You can now define optional power-dependent efficiency curves for hybrid-inverters (AC-side, DC→AC, and AC→DC) for much more accurate modeling (@MMicieli). You now have more control over your battery's target state at the end of the optimization run (@lutorm). The web UI now properly displays the battery SOC chart when using more than one battery (@LesIT1).
On Timezones, DST & Forecasting, several fixes were proposed to ensure forecasts, endpoints, and naive-MPC horizons behave perfectly across Daylight Saving Time transitions.

A huge thank you to all our contributors for making this release possible!

### Improvement
- feat: one thermal model in heat_topology - building zones, tank-to-tank transfers, window solar (#539) (@snauwaertc)
- feat: edit heat_topology in a text box and validate it on save (#539) (@snauwaertc)
- feat: runtime shared tanks, per-tank start temperatures and extend mode for heat_topology (#539) (@snauwaertc)
- feat: add battery_soc_final_reward_factor. (@lutorm)
- feat: per-source overshoot and combi tanks for heat_topology (#539) (@snauwaertc)
- feat: per-source temperature ceiling and anti-cycling for heat_topology (#539) (@snauwaertc)
- feat: separate tariff schedule timezone from site timezone (@MMicieli)
- feat: optional power-dependent hybrid-inverter efficiency curves (AC-side, DC→AC and AC→DC) (@MMicieli)

### Fix
- fix: add the start <= on bound only for loads with a startup penalty (@snauwaertc)
- fix: apply custom_deferrable_state_id passed at runtime (@Blizzeq)
- fix: align the naive load forecast on the time of day for any horizon (@martinarva)
- fix: extend naive-MPC horizon across DST-short calendar days (@MMicieli)
- fix: resolve forecast endpoints inside DST transitions (@MMicieli)
- fix: preserve PV forecast on unexpected model load errors (@MMicieli)
- fix: avoid WebSocket reconnect deadlock (@mikamikasuki)
- fix: extend VictoriaMetrics FILL(previous) through query end (@MMicieli)
- fix: parse --debug and --log2file values as booleans (@Blizzeq)
- fix: show the battery SOC chart in the web UI with more than one battery (@LesIT1)
- fix: check the PV plant lists against pv_module_model before the plant loop (@LesIT1)
- fix: enforce forecast validity at optimizer boundaries (@MMicieli)
- fix: exclude pre-observation history from forecast calibration (@MMicieli)
- fix: shared thermal tanks - stale plans, missing comfort columns, and validation gaps (@snauwaertc)
- fix: last-run/plan status for Optimal_Inaccurate runs, and publish-data robustness (@snauwaertc)
- fix: thermal and heat_topology bugfixes on existing code (@snauwaertc)
- fix: center Plotly graph wrappers (@WartoWiedziec)

## 0.18.4 - 2026-09-27

### Improvement
- feat: support caller-supplied PV P10 and bias calibration (@MMicieli)

### Fix
- fix: serialise numpy scalars when publishing battery identification sensors (@Blizzeq)
- fix: correct battery derating example and Plotly centering selector (@WartoWiedziec)
- fix: scope deferrable load UI cardinality (#1116) (@MMicieli)
- fix: skip the mix-forecast blend on a NaN operand and warn when a dropped repair sensor leaves NaNs behind (@LesIT1)
- fix: preserve nested configuration arrays (#1115) (@WartoWiedziec)
- fix: stabilize results UI (#1104) (@WartoWiedziec)

## 0.18.3 - 2026-09-10

### Improvement
- feat: add VictoriaMetrics as a long-history data source (use_victoriametrics) (@scruysberghs)
- feat: add generic multi-component capacity charges (#540 Part B) (@MMicieli)
- feat: SOC-dependent charge power ceiling (@Sjeiz)

### Fix
- fix: missing await on rh.get_data() in export_influxdb_to_csv (@davidusb-geek)
- fix: proposed fix for adjust_pv_forecast method validation data leakage (@davidusb-geek)

## 0.18.2 - 2026-09-02

### Improvement
- feat: make Home Assistant horizon attributes optional (#1077) (@MMicieli)
- feat: add capacity charge consideration runtime mask (#540) (@MMicieli)
- feat: add capacity-charge measurement-interval aggregation (#540) (@MMicieli)

### Fix
- fix: Let optimizer know a sequence load is already running. (@lutorm)
- fix: scale thermal loss by timestep duration (#1074) (@MMicieli)
- fix: account Solcast quota per rooftop request (@MMicieli)
- fix: preserve Solcast period-average interval mapping (@MMicieli)
- fix: derive the window warning from the sequence length for sequence deferrable loads (#1081) (@LesIT1)
- fix: persist failed battery identification attempts so the model-age backoff engages (#1052) (@LesIT1)
- fix: keep partial days in REST history retrieval for battery identification (#1061) (@LesIT1)
- fix: build the csv/list forecast grid from the frozen start instead of re-reading the clock (#1076) (@LesIT1)

## 0.18.1 - 2026-08-15

### Improvement
- feat: mask the demand/capacity charge to a tariff demand window (capacity_charge_window) (@hossamnagy)

### Documentation
- docs: add forecast-to-MPC study (@OEB11)

### Fix
- fix: size the mlforecaster load forecast history retrieval from the trained model's lags (#1067) (@LesIT1)
- fix: tighten the battery identification RTE guardrail to reject near-lossless fits (@LesIT1)
- Fix: duplicate forecast_dates when Forecast is constructed on an exact half-interval tie second (@LesIT1)
- fix: battery identification no longer counts throughput across recorder gaps (#1051) (@LesIT1)
- fix: keep the relaxed-LP rescue one-shot so it cannot poison the cached problem (#1048) (@LesIT1)

## 0.18.0 - 2026-08-03

### EMHASS: The Multi-Battery Update

We are thrilled to announce the next version of EMHASS! The headliner for this release is a massive step forward for advanced energy management: **Multi-Battery Support**.

This highly requested feature allows EMHASS to model and optimize multiple independent batteries simultaneously. This is a game-changer for homes with an Electric Vehicle (EV) alongside stationary home storage, allowing you to manage and optimize their charge/discharge cycles independently.

Alongside multi-battery support, this release brings adaptive conformal inference for PV forecasting, new documentation recipes, and a healthy dose of bug fixes and stability improvements.

A huge thank you to all the contributors who made this release possible!

### Improvement
- feat: per-battery identification at number_of_batteries > 1 (@LesIT1)
- feat: self-tune PV forecast bias via adaptive conformal inference (#841) (@Whatsonyourmind)
- feat: support N stationary batteries via the deferrable-loads array pattern (#610 phase 1) (@LesIT1)

### Documentation
- docs: re-green Code Quality by formatting the heat topology example (@LesIT1)
- docs: fix ruff formatting  (@JoshC1994)
- docs: add the missing heat topology guide (@mohammadrezwankhan)
- docs(cookbook): demand / capacity charge recipe (#623) (@Whatsonyourmind)

### Fix
- fix: keep the optim path load history index tz-aware (#1036) (@LesIT1)
- fix: exempt battery identification sensors from the set_zero_min clip (@LesIT1)
- fix: infer publish-data index frequency from the saved CSV (#976) (@LesIT1)
- fix: re-normalise per-load deferrable arrays after runtime overrides (#1040) (@LesIT1)
- fix: warn when a runtime scalar masks a configured per-battery list (#1032 follow-up) (@LesIT1)
- fix: Fix datetime TypeError in _get_closest_index (@davidusb-geek)
- fix: bound set_nodischarge_to_grid export by PV surplus, not raw PV (#795 regression) (@petrister)
- fix: exclude curtailed timesteps from the adjusted PV forecast training data (@scruysberghs)
- fix: continuous time-of-day encoding for the adjusted PV forecast (removes hour-boundary sawtooth) (@scruysberghs)
- fix: weather-forecast-cache never refreshes a stale Solcast cache (#1016) (@SpengeSec)

## 0.17.9 - 2026-07-12

### Improvement
- Make set_battery_first_priority a soft penalty so it cannot cause infeasibility (#1002) (@LesIT1)
- feat: add forecast-calibration action to compare load forecast methods on your own history (#993) (@LesIT1)
- feat: Opt-in battery self-identification (learn capacity + round-trip efficiency from HA history) (@LesIT1)
- feat(api): add GET /api/v1/plan structured plan output (@OptimalNothing90)

### Fix
- fix: guard get_mix_forecast against a missing sensor column (#764) (@LesIT1)
- fix: plumb soc_final through dayahead-optim (#1002) (@twobeass)
- fix: Catch UnicodeDecodeError on torn pickle cache reads in web_server (@hossamnagy)
- fix: hold-last fill for dict forecasts with pre-horizon points (#1003) (@LesIT1)

## 0.17.8 - 2026-06-25

### Improvement
- feat: carry over completed operating timesteps for must-run deferrables (closes #983) (@LesIT1)
- feat: optional minimum off-time per deferrable load (#952) (@LesIT1)
- feat: optional def_current_power to pin a deferrable load's current power at t=0 (#605) (@LesIT1)
- feat: optional minimum on-time per deferrable load (#952) (@LesIT1)
- Document InfluxDB arithmetic expressions for sensor parameters (@dewi-ny-je)

### Documentation
- docs(cookbook): add EV recipe - EMHASS as planner, evcc as executor (@LesIT1)
- docs: document deferrable_load_max_cost (optional loads with a cost ceiling) (@LesIT1)

### Fix
- fix: atomic entity-file writes so continual_publish survives a partial read (@LesIT1)
- fix(thermal): keep solar gains when pv_power_forecast is passed (#997) (@LesIT1)
- fix(thermal): compute cooling demand for thermal_battery sense=cool (#994) (@LesIT1)
- fix: schedule cooling for shared-tank comfort_sense: cool zones (@Thimpey)
- fix: default lp_solver_mip_rel_gap to 0.01 to avoid deep-horizon solver timeouts (#986) (@LesIT1)
- fix: correct forecast dates when host clock differs from configured timezone (#984) (@LesIT1)
- fix: set_nodischarge_to_grid no longer blocks battery discharge to local load on AC-coupled systems (closes #936) (@LesIT1)
- fix: keep shared-tank sources active when operating_hours == 0 (@Thimpey)

## 0.17.7 - 2026-06-11
We are excited to announce the latest release of EMHASS! This version brings highly requested features for battery management, significant upgrades to forecasting, and a solid round of bug squashing.

Here are the major highlights of this release:

### Advanced Battery & Power Management
- Intermediate Battery SoC Targets: You can now set an optional intermediate State of Charge (SoC) target for a specific timestep.
- Battery First Priority: A new opt-in feature allows you to drain your battery completely before importing from the grid.
- Smarter Curtailment & Preservation: PV curtailment is now scheduled as late as possible, and we’ve introduced a new battery SoC surplus cost (high-SoC dwell penalty) to help preserve battery health.

### Enhanced Forecasting & Machine Learning
- Solcast & Open-Meteo Upgrades: Naive-MPC now auto-extends the forecast window to cover the prediction horizon (enabling multi-day Solcast!). We’ve also added a feature to blend Solcast P50/P10 forecasts and improved Open-Meteo fetching with timeouts and cold-start retries.
- MLForecaster Improvements: You can now add optional weather covariates to the ML forecaster, along with new backtest goodness-of-fit metrics to validate your models.

### Cost Optimization & Utility Billing
- Demand Charges: Added opt-in capacity/demand charge calculations that include a billing-period peak floor, perfect for more complex utility tariffs.
- InfluxDB Math: You can now use arithmetic expressions directly in InfluxDB var_list entries.

### Stability, UI, & Under-the-Hood
- Better Error Handling: Optimization failures now surface gracefully on publish instead of throwing a generic KeyError. We've also fixed weather cache compatibility issues and spurious startup warnings.
- Developer Goodies: We’ve automated OpenAPI JSON generation, greened our code-quality CI, and added per-deferrable command-state sensors.
- Documentation: The docs have been reorganized for better flow, and we've updated the Cookbook and Use Cases sections.

A huge thank you to all the contributors (@LesIT1, @BrettLynch123, @OptimalNothing90 and @Sjeiz) who helped make this release possible!

### Improvement
- feat: support arithmetic expressions in InfluxDB var_list entries (@LesIT1)
- style: green the code-quality CI (ruff format + import sort) (@LesIT1)
- feat: schedule PV curtailment as late as possible (closes #342) (@LesIT1)
- feat: opt-in capacity / demand charge with a billing-period peak floor (#623) (@LesIT1)
- feat: add battery SOC surplus cost (high-SOC dwell penalty) (@LesIT1)
- feat(mlforecaster): add backtest goodness-of-fit metrics and extract _build_weather_future helper (@BrettLynch123)
- feat(forecast): blend Solcast P50/P10 via weather_forecast_pv_quantile_bias (@LesIT1)
- feat: warn on unrecognized thermal_config keys (issue #943) (@LesIT1)
- feat: add set_battery_first_priority to drain battery before grid import (closes #834) (@LesIT1)
- feat: add optional weather covariates to the mlforecaster (#847) (@BrettLynch123)
- ci(codecov): skip Codecov upload on fork PRs so the run check can pass (@LesIT1)
- chore: add prek hook to auto-regenerate openapi.json (@OptimalNothing90)
- forecast: add timeout + cold-start retry to the Open-Meteo fetch (@BrettLynch123)
- feat: add optional per-deferrable command-state sensors (@BrettLynch123)
- test: raise node subprocess timeout to 120s for Windows CI flake (@OptimalNothing90)
- naive-mpc: auto-extend forecast window to cover prediction_horizon (enables multi-day Solcast, #404) (@LesIT1)
- Add optional intermediate battery SoC target (soc_target / soc_target_timestep) — addresses #553 (@LesIT1)
- feat: add openapi.json + auto-generation and drift check (@OptimalNothing90)

### Documentation
- docs: rearranged main header Use Casses and Cookbook sections (@davidusb-geek)
- docs: correct stale "integer hours only" claim for operating_hours_of_each_deferrable_load + add regression test (#373) (@LesIT1)

### Fix
- fix: keep sequence (list-power) deferrable loads active when operating_hours is 0 (closes #887) (@LesIT1)
- fix: recover from schema-incompatible weather forecast cache (issue #932) (@LesIT1)
- fix(utils): stop spurious deferrable_load_max_cost warning on startup (#929) (@LesIT1)
- fix: regenerate committed openapi.json (stale vs param_definitions) (@LesIT1)
- fix: pass soc_init to dayahead-optim from runtime parameters (@Sjeiz)
- fix: restore hybrid inverter AC power defaults to 5000 (#875) (@OptimalNothing90)
- fix: surface infeasible optimization on publish instead of KeyError (#875) (@OptimalNothing90)
- fix: cap aiohttp<3.13 in test extra for aioresponses compatibility (@OptimalNothing90)
- fix: return HTTP 200 (not 201) from JSON API endpoints (@OptimalNothing90)
- fix: close weather cache file before unlink (Windows WinError 32) (@OptimalNothing90)

## 0.17.6 - 2026-06-01
### Improvement
- feat: add runtime_params.json (machine-readable runtime param schema) (@OptimalNothing90)
- feat: add /healthz liveness/readiness endpoint (@OptimalNothing90)
- optimization: parameterise battery_*_power_max for cache stability (@BrettLynch123)
- test(resilience): parameterised stringly-typed guard for optim_conf array params (@OptimalNothing90)
- optimization: deactivate deferrables whose [start, end] is entirely outside the horizon (@BrettLynch123)
- retrieve_hass: fetch HA history concurrently with asyncio.gather (@BrettLynch123)
- command_line: stop the OptimizationCache invalidating every MPC tick (@BrettLynch123)
- optimization: split optim_solve into build / solve / extract sub-stages (@BrettLynch123)
- Thermal battery for cooling (#11) (@mime24)
- Add optional max cost threshold for deferred loads. (@lutorm)
- test: add schema-contract and defaults-smoke prevention tests (closes #869) (@OptimalNothing90)
### Documentation
- docs(advanced_solvers): add Low-Power Hardware Tuning section (@BrettLynch123)
### Fix
- fix: atomic, lock-serialized writes to shared entities/metadata.json (@rmounce)
- fix: restore delete-on-stale behaviour for Open-Meteo forecast cache (@tomvanacker85)
- fix: skip single-constant pin when window is outside horizon (#899, follows #873/#910) (@OptimalNothing90)
- fix: deferrable single-constant pin firing on stringly-typed def_current_state (#873) (@OptimalNothing90)
- fix: repair config page rendering for null-default params (#880, #904) (@OptimalNothing90)
- fix: resolve llms.txt links via html_baseurl (#884) (@OptimalNothing90)
- fix(thermal): sense=null guard + thermal_config cooling dynamics (@OptimalNothing90)
- fix: LP retry silently skips battery/inverter constraints on cached-problem paths (@hossamnagy)
- fix(optimization): guard string-null cost_forecast_per_deferrable_load (@OptimalNothing90)
- fix(utils): guard string-null heat_topology in compile_heat_topology and treat_runtimeparams (@OptimalNothing90)

## 0.17.5 - 2026-05-22
### Fix
* **optimization:** Guard against string-null `cost_forecast_per_deferrable_load` (#879)
* **utils:** Guard against string-null `heat_topology` in `compile_heat_topology` and `treat_runtimeparams` (#878)

## 0.17.4 - 2026-05-20
A hotfix patched version.

### Fix
* **Config Page Crash Resolved (#872, fixes #869):** Fixed a critical UI rendering crash on the configuration page introduced in v0.17.3. 
  * The JavaScript configuration renderer (`buildParamElement`) now safely handles `null` and `[null, null]` defaults without throwing a `TypeError`. 
  * Newly added parameter types (`array.array.float` for `cost_forecast_per_deferrable_load` and `object` for `heat_topology`) are now correctly recognized and rendered as editable text inputs containing their JSON strings. 
  * This restores the rendering of deferrable loads, batteries, and the Save/Yaml buttons.

### Improvement
* **Hybrid Heating & Thermal Storage:** Added the `heat_topology` graph model to support complex hybrid heating setups and multi-source thermal storage configurations.

## 0.17.3 - 2026-05-20
**Thermal Upgrades, AI Integrations, and Smarter Control** 

Version `0.17.3` is a massive release packed with advanced thermal modeling, smarter battery management, and a huge leap forward in developer and AI-agent tooling. Thanks to the hard work of our contributors, EMHASS is now more robust, customizable, and easier to integrate than ever.

Here are the major highlights for this release:

### 🌡️ Thermal & HVAC Overhaul
We’ve vastly expanded the capabilities of the thermal battery model to support a wider array of real-world heating systems:
* **Advanced Weather Modeling:** Added weather-compensated supply temperatures, buffer floors, and surface solar gain calculations.
* **Broader System Support:** Introduced a new constant-efficiency mode to support gas, oil, and district heating systems, plus dedicated support for heat pump group hot water.
* **Finer Cost Control:** Added per-load cost forecasts for thermal batteries.

### 🔋 Smarter Battery & Load Logic
Optimization gets a major boost with new constraints and grouping logic:
* **Deferrable Load Groups:** You can now group deferrable loads together for synchronized optimization.
* **SOC Protection:** Added a tunable penalty for allowing the battery State of Charge (SOC) to drop below a specific threshold.
* **Runtime Accuracy:** Currently-running single-constant loads are now strictly pinned to the start of the horizon.
* **Constraint Fixes:** Resolved a logic flaw in the grid/battery interaction constraints and clamped adjusted PV forecasts so they can never drop below zero.

### 🤖 The "AI & API" Update
We are laying the groundwork for the future of automated coding and custom integrations:
* **New API Endpoint:** Easily fetch the latest optimization data with the new `GET /api/v1/last-run` JSON endpoint.
* **AI-Ready Documentation:** EMHASS now officially supports AI coding agents! We've added `llms.txt`, a comprehensive `AGENTS.md` ruleset, and specific behavioral guardrails to help AI assistants safely contribute to the project.
* **Logging & Schemas:** Added a runtime banner with per-stage execution timings and updated our parameter schemas with a new structured `unit` field for better machine readability.

### 🛠 UI, Fixes, & Stability
* **Web UI Improvements:** Optimization result tables now feature sticky first rows and columns for much easier reading on large datasets.
* **Concurrency Caching Fixes:** Resolved `pickle.UnpicklingError` and `EOFError` crashes that occurred during concurrent reads of cached data files by the web server.
* **API Protection:** Implemented daily call caps and stale cache reuse to prevent exhausting Solcast API rate limits.
* **Internationalization:** Swept the documentation to replace hardcoded `€/kWh` strings with a more welcoming, globally applicable `currency/kWh`.

---
**A huge thank you to the contributors who made this release possible:** @snauwaertc, @OptimalNothing90, @hossamnagy, @kallegrens, @carposio, @lutorm, @sokorn, @m8ram, @torsteinelv, @JosephSalisbury, @rdeknijf, and @dependabot!

### Improvement
- feat: weather-compensated supply T and buffer floor for thermal_battery (@snauwaertc)
- feat: per-load cost forecasts and surface solar gain on thermal_battery (@snauwaertc)
- feat: constant-efficiency mode for thermal_battery (gas / oil / district) (@snauwaertc)
- Add a penalty to the battery SOC being below a threshold. (@lutorm)
- feat(api): add GET /api/v1/last-run JSON endpoint (@OptimalNothing90)
- feat(schema): add unit field to param_definitions.json (#826) (@OptimalNothing90)
- chore: add pre-commit hooks mirroring CI ruff checks (@kallegrens)
- build(deps): update skforecast requirement from <0.21.0,>=0.19.1 to >=0.19.1,<0.23.0 (@dependabot[bot])
- Feature: heatpump group hotwater (@sokorn)
- Generalize Load cost forecast value (@m8ram)
- feat(logging): runtime banner + per-stage timings (closes #793) (@OptimalNothing90)
- Pin currently-running single-constant loads to start of horizon (@carposio)
- Add sticky first row and column to optimization results table (@carposio)
- Update optimization.py Fix logic flaw in grid/battery interaction constraints. (@torsteinelv)
- Add llms.txt support to documentation (@OptimalNothing90)
- New version v0.17.2 (@davidusb-geek)
- Adds support for deferrable load groups (@JosephSalisbury)
### Documentation
- docs(currency): sweep €/kWh → currency/kWh across docs + code comments (#854) (@OptimalNothing90)
- docs: capture default-values SoT + add AI-coder behavioral guardrails (@OptimalNothing90)
- docs: add develop_ai_coders.md AI-coder contributor onboarding (@OptimalNothing90)
- docs(cookbook): scaffold cookbook section + Node-RED MPC + battery-aware seed recipes (@OptimalNothing90)
- docs(schema): publish plan-output column schema + version constant (@OptimalNothing90)
- docs: add AGENTS.md (vendor-neutral rules for AI coding agents) (@OptimalNothing90)
- docs(study_cases): fix incorrect default-value claims and SOC pairing wording (@OptimalNothing90)
- docs: fix influxdb_measurement example value in passing_data.md (#809) (@OptimalNothing90)
- docs: fix broken link to config_defaults.json (#810) (@OptimalNothing90)
- docs(study_cases): add DHW walkthrough (Phase 1.1, depends on #812) (@OptimalNothing90)
- docs(study_cases): restructure study_case section per #808 (Phase 1) (@OptimalNothing90)
### Fix
- fix(ci): skip SonarQube Scan on fork PRs (#857) (@OptimalNothing90)
- Fix pickle.UnpicklingError crash on concurrent reads of cached data files (@hossamnagy)
- fix(test): pin load_forecast_method in test_load_deactivation_zero_operating_timesteps (#856) (@OptimalNothing90)
- fix: handle EOFError when reading pickle cache in web dashboard routes (@hossamnagy)
- fix(config): align config_defaults.json with param_definitions.json per #830 Option-B decision (@OptimalNothing90)
- fix: deduplicate DataFrame index before asfreq() in _apply_df_freq_horizon (@hossamnagy)
- fix: normalize None timesteps and use .get() for safe optim_conf reads (@hossamnagy)
- fix(schema): correct 5 default mismatches in param_definitions.json (@OptimalNothing90)
- fix(utils): wire ignore_pv_feedback_during_curtailment runtime flag (#818) (@OptimalNothing90)
- fix: regression_model default typo (AdaBoostRegression -> AdaBoostRegressor) (@OptimalNothing90)
- Fix sticky header horizontal scroll position on initial show (@carposio)
- fix(forecast): clamp adjusted PV forecast to >= 0 (fixes #521) (@rdeknijf)
- fix: prevent thermal battery infeasibility when q_input_start is zero (@OptimalNothing90)
- fix: add state_class to published sensors and prevent ML crash on short history (@kallegrens)
- fix: prevent Solcast rate limit exhaustion with daily call cap and stale cache reuse (@kallegrens)

## 0.17.2 - 2026-04-19
### Improvement
- Added support for deferrable load groups
- Updated versions of workflow actions
### Fix
- Prevent thermal battery infeasibility when `q_input_start` is zero
- Clean session closure to prevent aiohttp timeouts
- Resolve `UnboundLocalError` for `inv_stress_conf` on infeasible retry
- Fix DST-boundary crashes in forecast date range computation
- Fix documentation for location
- Support out-of-band initial SOC recovery in naive MPC

## 0.17.1 - 2026-03-18
### Improvement
- Added `set_deferrable_max_startups` parameter to enforce a hard physical limit on the maximum number of times a deferrable load can be turned on during an optimization horizon, preventing unwanted chattering
- Added new Websocket section to documentation
- Improving coverage: MLForecaster, web server and command line utils
- Improved automatic testing: Add tests for converting nested parameters to config, deferrable load padding, export time range parsing, NaN handling, and resampling/filtering of time series data. Add an MPC cache behavior test to verify cache hits for non-structural plant changes and cache misses for structural plant changes
- Deactivate binary variables for non-thermal loads with 0 operating timesteps to reduce MIP solve time
### Fix
- Ensure cached MPC optimizers are invalidated when structural plant configuration changes while still updating runtime-dependent parameters on cache hits
- Prevent stale internal optimization configuration by refreshing cached optimizer plant and optimization configs with latest runtime values
- Fixed logging initialization issue
- Fixed an issue where the REST API sends 'Bearer empty' when the token is not configured in the add-on
- Gracefully skip days with no history data during REST API retrieval
- Fixed Solcast API Accept header and sub-30min resampling issues
- Fix to REST API authentication fails when token is set to "empty" in addon mode issue

## 0.17.0 - 2026-02-28
### Improvement
- Added caching for the Optimization object to use warm start (@sokorn)
- Add thermal inertia extension for thermal battery model (@sokorn)
- Added parameter for relative MIP gap (@sokorn)
- Enhance HA add-on file management to use addon_configs folder (@mime24)
- Rename 'add-on' to 'app' (@AJediIAm)
- Update skforecast requirement from <0.20.0,>=0.19.1 to >=0.19.1,<0.21.0 (@dependabot)
### Fix
- Reuse HTTP session across post_data calls (@sokorn)
- Handle corrupted metadata.json file (@rmounce)
- Pin cvxpy version to <1.8.0 (@rmounce)
- Fix ruff format in retrieve_hass.py (@mime24)

### ⚠️ POSSIBLE BREAKING CHANGE: HA Add-on File Management

This release updates how EMHASS handles file management within Home Assistant, aligning with the new HA standard of using the dedicated `/addon_configs` folder for user-facing configuration files.

* **What changed:** Configuration and data files have been migrated to the new `addon_configs` directory structure.
* **Why it might break your setup:** If you are an advanced user who has written custom shell commands, external scripts, or backup automations that point strictly to the old hardcoded `/share/emhass` or `/config` directory paths, **those paths will likely fail** after this update.
* **Action Required:** Please review any custom automations or scripts that read from or write to EMHASS files directly and update the paths to reflect the new `/addon_configs/` location.

## 0.16.2 - 2026-01-29
### Improvement
- Added support for a thermal inertia parameter for the basic thermal model
- Handle time-dependent battery weights (@rmounce)
### Fix
- Fix Docker signal handling with tini and pin uvicorn version (@rmounce)
- Fix "typical" load forecast method fails with maximum_power_from_grid as vector (list)
- Fix warning logging messages on sensor_replace_zero
- Fix for correct handling of open-meteo temp_air variable

## 0.16.1 - 2026-01-23
### Fix
- Hot fix for InfluxDB not passed credentials
- Fixed optimization window size mismatch issue
- Fixed optim_status key not found error when falling back to LP problem

## 0.16.0 - 2026-01-21

### 🚀 Major Optimization Engine Overhaul

This release marks a significant milestone in the evolution of EMHASS. We have completely re-engineered the core optimization backend, moving from **PuLP** to **CVXPY**. This modern, vectorized architecture unlocks substantial performance improvements and paves the way for advanced energy management features.

### Key Highlights

* **⚡ CVXPY & Vectorization:** The constraint generation logic has been rewritten using vectorization. This mathematical streamlining allows EMHASS to construct optimization problems significantly faster, reducing overhead especially for complex configurations or long prediction horizons. Benchmarks show optimization times are 4-5x faster, clocking in at approximately 0.1s per iteration for standard use cases compared to previous implementation.
* **🏎️ HiGHS Solver Standard:** We have adopted **HiGHS** as the new default solver. HiGHS is a state-of-the-art, open-source linear optimization solver that offers vastly superior performance and stability compared to the legacy CBC/GLPK solvers.
* **📦 Simplified Dependencies:** No more system-level dependencies! Because HiGHS is bundled as a Python wheel, the Docker image is lighter, and installation is more robust—you no longer need to install `coinor-cbc` or `glpk` via apt.
* **🔧 Commercial Solver Support:** Power users with licenses for **Gurobi** or **CPLEX** can now easily plug them in via environment variables (`LP_SOLVER=GUROBI`) without code modifications, thanks to the standardized interface of CVXPY.
* **🏗️ Modular Architecture:** The optimization class has been refactored into smaller, testable helper methods, improving code maintainability and making it easier for contributors to add new constraints (like the new internal gains logic for thermal batteries) without breaking existing features.

### Improvement
- Refactor optimization.py to use cvxpy
- Added internal gains factor to heating demand calculation (@sokorn)
- Add vector support for maximum power to or from grid (@mk2lehe)

### ⚠️ BREAKING CHANGE: Solver Configuration

We have modernized the optimization backend to use CVXPY. As a result, the solver configuration has been simplified and **both** `lp_solver` and `lp_solver_path` parameters have been **removed**.

* **Removed:** `lp_solver` and `lp_solver_path` are no longer supported in the configuration.
* **New Default:** The application now defaults to the **HiGHS** solver, which is bundled directly with EMHASS. No external binary paths or apt packages are required.
* **Commercial Solvers:** If you wish to use **Gurobi** or **CPLEX** (requiring your own license), you must now specify this using the `LP_SOLVER` environment variable (e.g., `LP_SOLVER=GUROBI`), rather than the configuration file.

**Action Required:**

1. **Remove** `lp_solver` and `lp_solver_path` from your configuration files (`config.json` or `options.json`) to avoid validation warnings.
2. If you previously relied on a custom solver path, ensure you are satisfied with the new default HiGHS solver (recommended) or configure the environment variable for a commercial alternative.

## 0.15.6 - 2026-01-18
### Improvement
- New feature that allows users to disable SSL communication with Home Assistant
### Fix
- Fix issues with missing `long_train_data.pkl` file and load power sensor name updated by the user
- Fix broken MLRegressor by removing unnecessary loading of a CSV file
- Fix missing outdoor temperature data for thermal model

## 0.15.5 - 2026-01-16
### Fix
- Fix the thermal load parsing to use it on any type of optimization

## 0.15.4 - 2026-01-13
### Improvement
- Support selecting PV module and inverter models by approximate power rating in addition to explicit database names
- Introduce helper contexts and structured helpers for optimization setup, publishing, and forecast preparation
- Add explicit SonarCloud analysis and Codecov integration in CI workflow
- Added support to publish emhass package to conda repository
- Improved documentation: Reorganize and expand documentation sections, including for using InfluxDB as a data source and for passing secret parameters, clarifying differences between Docker/Python deployments and the Home Assistant add-on, and moving this content into the passing_data guide. Change theme to PyData Sphinx Theme
- Added extensive unit tests around Home Assistant data retrieval helpers, PV adjustment behavior, regressor preparation errors, weather forecast method branching, thermal loads publishing, and web server runtime parameter handling
- Update existing optimization and CLI tests to use mocks for heavy optimization routines allowing faster tests
### Fix
- Ensure InfluxDB is prioritized over WebSocket and REST when configured as a data source to avoid redundant queries to Home Assistant
- Fix runtime parameter parsing in the web server to properly handle malformed JSON payloads and default safely to empty parameters

## 0.15.3 - 2026-01-07
### Improvement
- Added new thermal model plots
- Implement thermal battery for underfloor heating from Langer & Volling (2020) (@sokorn)
- Add hybrid inverter stress cost (@rmounce)
- Introduce dynamic frontend visibility toggles for `InfluxDB` and machine-learning forecaster options in the web configuration UI
- Greatly improved coverage for the whole project. Added a new long-awaited unit testing suite for the web server
- Allow configuring the number of Bayesian optimization trials in the machine-learning forecaster tune API (@gieljnssns)
- Improve logging for non-hybrid systems to clarify that `inverter_ac_input_max` is ignored and `battery_charge_power_max` is used as the charge limit
- Expand and update configuration documentation for weather, load, load cost, and production price forecast methods, including references to dedicated forecast documentation and external data inputs
### Fix
- Solved issue with `historic_days_to_retrieve` not taken into account
- Clarify initialization logging for WebSocket, InfluxDB, and REST API data retrieval modes
- Fixed problem with missing prepare data method on MLForecaster workflow
- Always use the configured `battery_charge_power_max` as the effective battery DC charge limit, avoiding unintended constraint tightening from `inverter_ac_input_max` on non-hybrid systems

## 0.15.2 - 2025-12-19
### Improvement
- Update documentation and parameter definitions for adjusted PV regression models to include all available scikit-learn options (@sokorn)
- Removed device class and unit of measurement for optim status (@mime24)
### Fix
- Fixing some docs math mode and rearrange sections 
- Refactor REST API data retrieval to reuse one aiohttp ClientSession, solve issue #648 (@gieljnssns)
- Change regressor parameter to estimator in forecaster
- Remove warning log for runtime parameters parsing

## 0.15.1 - 2025-12-09
### Fix
- Hot fix for thermal model semi-continuous mode and continual publish caped to 60s

## 0.15.0 - 2025-12-09
### Improvement
- Added support for async emhass code (@gieljnssns)
- Added support for websocket data retrieval (@gieljnssns)
- Add feature to cache pv regression model (@sokorn)
- Added support for a more comprehensive list of `scikit-learn` models for both ML Forecaster and Regressor classes
- Improved documentation re-arranged sections
- Thermal model improvements:
	- Implemented a Min/Max temperature control, proposed by @werdnum
	- Implemented needed unit tests
	- Improved documentation
### Fix
- Fixed warning message because pickle files saved with old Numpy version
- A buch of code refactor following SonarCloud Code Analysis 
- Solved runtime param optimization_time_step not recognized, issue #563
- Attempt at solving data publish problem when containing both battery sensor definitions and a def_load_config, issue #587
- Fix timezone comparison issue with InfluxDB (@sokorn)
- Update skforecast requirement from <0.19.0,>=0.18.0 to >=0.18.0,<0.20.0
- Implement inverter AC input limit constraint

## 0.14.1 - 2025-11-29
### Improvement
- Improved InfluxDB version support documentation
- Adjust ML forecast tune lags with optizimation_time_step (@sokorn)
- Improved documentation for MLRegressor (@sokorn)
- Update description for semi_cont load parameter (@purcell-lab)
### Fix
- Refactored proposed changes for HA independent configuration
- Fixed behavior to run EMHASS independently from HA (@Jahper)
- Proposed solution to Maximum battery charging rate issue #613
- Proposed solution to solve issue with missing use of split_date_delta

## 0.14.0 - 2025-11-15
### Improvement
- Add InfluxDB integration for enhanced historical data retrieval (@scrusberghs)
- Added SSL feature for InfluxDB (@sokorn)
- Feature to export influxdb to csv file (@scrusberghs)
- Improvements to timezone handling and testing, use ISO8601 date format (@Crosenhain)
- Reduce severity of logged Open Meteo `forecast_days` minimum override message (@paulhomes)
### Fix
- Fix to InfluxDB query to avoid TypeError: Cannot compare tz-naive and tz-aware timestamps (@Jahper)
- Fix InfluxDB future data query and `use_influxdb` parameter type (@scrusberghs)
- Resolve time zone handling issues across daylight savings changes (@Squazel)
- Fix `forecast.py` to align CSV data with prediction window (@nielskool)
- Fix for `pytz.exceptions.NonExistentTimeError` with Open Meteo weather source during DST change (@paulhomes)
- Fix decimal precision for `unit_load_cost` and `unit_prod_price` sensors (@scrusberghs)

## 0.13.5 - 2025-09-19
### Improvement
- Use SVG render mode for Plotly figures (@Crosenhain)
- Constrain PV curtailment of hybrid inverter (@rmounce)
### Fix
- Fix operating_timesteps_of_each_deferrable_load validation formula (@scruysberghs)

## 0.13.4 - 2025-08-25
### Improvement
- Added support for minimum power value for each deferrable load
- Add configuration for hybrid inverter input power limit and efficiency (@rmounce)
- Add runtime parameter to prevent PV forecast feedback loop during curtailment (@scruysberghs)
- Update Docker documentation for volume mounting of config.json (@cabberley)
- Apply ruff formatting for improved code consistency (@polyfloyd)
- Set executable permissions for `__main__` entrypoints and remove unused shebangs (@polyfloyd)
- Correct minor typos in README documentation (@Ultimation)
### Fix
- Fixed naive load power forecast shifted timestamp issue #516
- Fix Docker build for aarch64 architecture (@polyfloyd)

## 0.13.3 - 2025-05-02
### Improvement
- Enhance optimization solver capabilities by adding HiGHS solver, improving thread configuration, and updating solver support across the project (@Crosenhain)
- Update spelling and extended some error messages to include more troubleshooting information (@kcoffau)
### Fix
- Fixed incorrect indentation in a for loop, leaving relevant constraints out of the optimisation (@purcell_lab)

## 0.13.2 - 2025-04-29
### Improvement
- Improved README and development documentation (@Crosenhain and @gieljnssns)
- Improved forecasting and optimization classes logging (@purcell_lab)
### Fix
- Fixed ML Regressor for correct time zone treatment (@gieljnssns)
- Fixed long standing problem to allow thermal and standard loads to be scheduled (@purcell_lab)
- Fixing Missing files in python package issue (@pail23)
- Fixed improper handling of home assistant API errors (@Gruek)
- Remove an extraneous comma in the pd.to_datetime() method call in retrieve_hass.py (@GeoDerp)
- Fixed the SettingWithCopyWarning Pandas problem and PV sensor handling when set_use_adjusted_pv is false (@paulhomes)

## 0.13.1 - 2025-04-21
### Improvement
- Add timeout and thread configuration for different LP solvers (CBC, GLPK, COIN). Thanks to @GeoDerp
- Clean up actions and add sourcery scan action. Thanks to @GeoDerp
- Cache Open-Meteo JSON reponse locally to reduce the number of API calls and add resilience. Thanks to @paulhomes
### Fix
- Update default weight battery value in config_defaults.json. Thanks to @purcell-lab
- Fix forecast output assignment and avoid SettingWithCopyWarning. Thanks to @radim2tej
- Fix for get_mix_forecast ValueError: cannot convert float NaN to integer. Thanks to @paulhomes
- Fix for hard-coded actual/forecast PV sensor names. Thanks to @paulhomes
- Update pyproject.toml to solve issue #495: Missing files in python package after 0.12.5. Thanks to @GeoDerp

## 0.13.0 - 2025-04-02
### Improvement
- Added a new feature to automatically adjust PV forecast using historical actual/forecast data
- Added Support for multiple days forecasting with CSV data. Thanks to @nielskool for this contribution!
- Refactored a new method `retrieve_home_assistant_data` in `command_line`
- Unified default training data for ML algorithms using `data/long_train_data.pkl`
- Added a presentation stack using `marp`
### Fix
- Fixed Value has dtype incompatible with int64 error, issue #465
- Fixed Runtime "delta_forecast_daily" not recognized, issue #479
- Attempt to fix Missing files in python package after 0.12.5, issue #495
- Fixed workflow for macos tests

## 0.12.8 - 2025-02-27
### Improvement
- Added a new method for weather forecast: open-meteo. This offers a very nice API to obtain weather forecasts. We are dropping the old scrapper method, if you were using the scapper method you just need to change the Weather forecast method to open-meteo
- Added support to `device_class` definition when posting sensors to HA. Thanks to @paulhomes for this contribution
- Improved github workflow Python testing
- Updated documentation
### Fix
- Fixed TZ shift issue when using the typical load power forecaster

## 0.12.7 - 2025-02-16
### Improvement
- A first batch of improvements (code reliability) proposed by SonarQube
### Fix
- Added missing files to Dockerfile
- Changes to the Dockerfile to make `/app/data` folder persistent. Thanks to @scruysberghs
- Fixing errors with missing sensor `power_load_no_var_loads`. Thanks to @scruysberghs
- Improved documentation and fixed automated testing for code quality. Thanks to @GeoDerp

## 0.12.6 - 2025-02-09
### Improvement
- Improved warning message in case of wrong URL setting
- Improved testing on typical load forecast method with different time steps
### Fix
- Solved missing file problem: data_load_cost_forecast.csv
- Fixed warning issue on `findall` method

## 0.12.5 - 2025-02-02
### Improvement
- Implemented new package manager uv resulting in faster builds. Thanks to @GeoDerp
- Implemented SonarQube automatic code review. Thanks to @GeoDerp
- Better management of SOC min/max to solve issue: MPC optim status infeasible when SOC lower than min SOC
### Fix
- Reverted back skforecast to latest version
- Fixed issue with list index out of range. Thanks to @meks007 for identifying and reporting this

## 0.12.4 - 2025-01-27
### Patch fix
- Fixed bugs on gunicorn logger and missing CBC modules

## 0.12.3 - 2025-01-26
### Improvement
- PVLib DBs append custom EMHASS modules and inverters. Thanks to @GeoDerp
- Added a `def_total_timestep` parameter (runtime only for now) that can be used instead of `def_total_hours` for passing timestep number instead of hour number. Thanks to @GeoDerp
- Updated list of currencies in utils.py. Thanks to @BDVGitHub
- Multiple roof_id support. Thanks to @radim2tej
### Fix
- Fix inconsistencies with Modules and Inverters from PVLib (thanks to help from @RafAustralia)
- Fix issue with NAN sensors causing crash errors if incorrect (error handling) @purcell-lab
- Fix Database path on optimization file (Thanks to @paulhomes for finding this issue)
- Fixed weight_battery_charge sign problem. Thanks to @radim2tej
- Fixed bug with out of index in list when retrieving config params from HA

## 0.12.2 - 2025-01-01
### Patch fix
- Fixed Problem with calling weather-forecast-cache
### Improvement
- Updated readthedocs.yml, got rid of duplicated requirements.txt

## 0.12.1 - 2024-12-30
### Patch fix
- Fixed error with retrieve config from HA

## 0.12.0 - 2024-12-29
### BREAKING CHANGE
- The solar PV system is now optional. If you have a PV system then use the switch on the webui or set the `set_use_pv` parameter to `True`
### Improvement
- A new load power forecast method based on statistic and typical household load power consumption. This and the optional PV, will make it easier for new users to on-board EMHASS because this new default behavior does not require any data retrieval from Home Assistant or any other external source
- Updated documentation

## 0.11.4 - 2024-12-24
### Fix
- Fix bug when treating runtime params, fix optimization_time_step timedelta 

## 0.11.3 - 2024-12-23
### Improvement
- Runtime parameters now support all config parameters
- Adopted the Ruff code fomatting
- Added a Github Actions for Google OSV security code scan 
- Updated the param_definitions.json 
- Bump skforecast from 0.13.0 to 0.14.0. This needed upgrading a bunch of deprecated options. Notably skforcast now uses the time series cross-validation object (cv) from sklearn 
### Fix
- Updated the default battery optimization weights
- Fix publish_data defaulting to opt_res_latest, tweak warning logs
- Added MLForecaster options to load_forecast_method for param_definitions.json

## 0.11.2 - 2024-10-31
### Improvement
- Added support to retrieve HA configuration. This will be used in the future to automatically retrieve some parameters as the currency
### Fix
- utils fix runtime parameter merge bugs 
- configuration_script.js fix placeholder value bug 

## 0.11.1 - 2024-10-29
### Fix
- Fix parameter saving and duplicate battery bugs 
- utils.py add more specific logging information for config 
- Fix issue where thermal runtime parameters were not being propagated into optim_conf 

## 0.11.0 - 2024-10-25

This version marks huge improvement works by @GeoDerp aiming to simplfy the intial and normal setup of EMHASS. The workflow for setting the EMHASS configuration regardless of the installation method has now been centralized on the single `config.json` file. The webserver has now a configuration tab that can be used to to modify and save the `config.json` file.

The complete discussion of the changes on this thread:
[https://github.com/davidusb-geek/emhass/pull/334](https://github.com/davidusb-geek/emhass/pull/334)

### Automatic version bot improvements
- Bump h5py from 3.11.0 to 3.12.1
- Bump markupsafe from 2.1.5 to 3.0.2

### Fix
- Revert to myst-parser==3.0.1 to solve documentation compilation failures

## 0.10.6 - 2024-07-14
### Fix
- Fixed bug on predicted room temeprature publish, wrong key on DataFrame

## 0.10.5 - 2024-07-12
### Improvement
- Added support for pubishing thermal load data, namely the predicted room temperature

## 0.10.4 - 2024-07-10
### Improvement
- Added a new thermal modeling, see the new section in the documentation for help to implement this of model for thermal deferrable loads
- Improved documentation

## 0.10.3 - 2024-07-06
### Improvement
- Added improved support for `def_start_penalty` option
- Improved documentation

## 0.10.2 - 2024-07-06
### Improvement
- Weather forecast caching and Solcast method fix by @GeoDerp
- Added a new configuration parameter to control wether we compute PV curtailment or not
- Added hybrid inverter to data publish
- It is now possible to pass these battery parameters at runtime: `SOCmin`, `SOCmax`, `Pd_max` and `Pc_max`
### Fix
- Fixed problem with negative PV forecast values in optimization.py, by @GeoDerp

## 0.10.1 - 2024-06-03
### Fix
- Fixed PV curtailment maximum possible value constraint
- Added PV curtailement to variable to publish to HA

## 0.10.0 - 2024-06-02
### BREAKING CHANGE
- In this new version we have added support for PV curtailment computation. While doing this the nominal PV peak power is needed. The easiest way find this information is by directly using the `inverter_model` defined in the configuration. As this is needed in the optimization to correctly compute PV curtailment, this parameter need to be properly defined for your installation. Before this chage this parameter was only needed if using the PV forecast method `scrapper`, but now it is not optional as it is directly used in the optimization. 
Use the dedicated webapp to find the correct model for your inverter, if you cannot find your exact brand/model then just pick an inverter with the same nominal power as yours: [https://emhass-pvlib-database.streamlit.app/](https://emhass-pvlib-database.streamlit.app/)
### Improvement
- Added support for hybrid inverters and PV curtailment computation
- Implemented a new `continual_publish` service that avoid the need of setting a special automation for data publish. Thanks to @GeoDerp
- Implement a deferrable load start penalty functionality. Thanks to @werdnum
  - This feature also implement a `def_current_state` that can be passed at runtime to let the optimization consider that a deferrable load is currently scheduled or under operation when launching the optimization task
### Fix
- Fixed forecast methods to treat delta_forecast higher than 1 day
- Fixed solar.forecast wrong interpolation of nan values

## 0.9.1 - 2024-05-13
### Fix
- Fix patch for issue with paths to modules and inverters database
- Fixed code formatting, or at least trying to keep a unique format

## 0.9.0 - 2024-05-10
### Improvement
- On this new version we now have a new method to train a regression model using Scikit-Learn methods. This is the contribution of @gieljnssns. Check the dedicated section the documentation to this new feature: [https://emhass.readthedocs.io/en/latest/mlregressor.html](https://emhass.readthedocs.io/en/latest/mlregressor.html)
- Again another bunch of nice improvements by @GeoDerp:
  - Added Dictionary var containing EMHASS paths
  - MLForcaster error suppression
  - Add `freq` as runtime parameter
  - Improved documentation added README buttons
- Bumping dependencies:
  - Bump h5py from 3.10.0 to 3.11.0
  - Bump myst-parser from 2.0.0 to 3.0.1
  - Bump skforecast from 0.11.0 to 0.12.0

## 0.8.6 - 2024-04-07
### Fix
- Fixed bug from forecast out method related to issue 240
- Fix patch for some issues with package file paths

## 0.8.5 - 2024-04-01
### Improvement
- Simplified fetch urls to relatives
- Improved code for passed forecast data error handling in utils.py
- Added new tests for forecast longer than 24h by changing parameter `delta_forecast`
- Added new files for updated PV modules and inverters database for use with PVLib
- Added a new webapp to help configuring modules and inverters: [https://emhass-pvlib-database.streamlit.app/](https://emhass-pvlib-database.streamlit.app/)
- Added a new `P_to_grid_max` variable, different from the current `P_from_grid_max` option
### Fix
- style.css auto format and adjusted table styling
- Changed pandas datetime rounding to nonexistent='shift_forward' to help survive DST change
- Dropped support for Python 3.9

## 0.8.4 - 2024-03-13
### Improvement
- Improved documentation
- Improved logging errors on missing day info
### Fix
- Missing round treatment for DST survival in utils.py 
- Webui large icons fix

## 0.8.3 - 2024-03-11
### Fix
- Fixed web_server options_json bug in standalone fix 

## 0.8.2 - 2024-03-10
### Improvement
- Proposed a new solution to survive DST using special option of Pandas `round` method
- Added option to `web_server` to init `data_path` as an options param
- Styling docs and html files on webui
- Advanced and basic pages improvements on webui
### Fix
- Fixed support for ARM achitectures

## 0.8.1 - 2024-02-28
### Improvement
- Improved documentation
### Fix
- Persistent data storage fix
- Docker Standalone Publish Workspace Fix

## 0.8.0 - 2024-02-25
### Improvement
- Thanks to the great work from @GeoDerp we now have a unified/centralized Dockerfile that allows for testing different installation configuration methods in one place. This greatly helps testing, notably emulating the add-on environment. This will improve overall testing for both teh core code and the add-on. Again many thanks!
- There were also a lot of nice improveements from @GeoDerp to the webui, namely: styling, dynamic table, optimization feedback after button press, logging, a new clear button, etc.
- From now on we will unify the semantic versioning for both the main core code and the add-on.

## 0.7.8 - 2024-02-18
### Improvement
Added some nice logging functionalities and responsiveness on the webui.
Thanks to @GeoDerp for this great work!
- new actionLogs.txt is generated in datapath storing sessions app.logger info
- on successful html button press, fetch is called to get html containing latest table data
- on html button press, If app.logger ERROR is present, send action log back and present on page.

## 0.7.7 - 2024-02-10
### Improvement
- Bumped the webui. Some great new features and styling. Now it is possible to pass data directly as lsit of values when using the buttons in the webui. Thanks to @GeoDerp
- Added two additional testing environment options. Thanks to @GeoDerp
### Fix
- Bump markupsafe from 2.1.4 to 2.1.5

## 0.7.6 - 2024-02-06
### Fix
- Fixed number of startups constraint for deferrable load at the begining of the optimization period
- Fixed list of bools from options.json
- Fixed some testing and debugging scripts

## 0.7.5 - 2024-02-04
### Fix
- Fixing again "perform_backtest": "false" has no effect

## 0.7.4 - 2024-02-04
### Fix
- Fixed broken build params method. Reverting back to alternate PR from @GeoDerp

## 0.7.3 - 2024-02-04
### Fix
- Fixed bug when booleans, solving "perform_backtest": "false" has no effect
- Refactored util.py method to handle optional parameters
- Updated web server, solving runtime issues
- Solved issue passing solcast and solar.forecast runtime params 
- Updated documentation requirements

## 0.7.2 - 2024-01-30
### Fix
- Patched new version wer server issues of missing list types

## 0.7.1 - 2024-01-29
### Fix
- Patched new version wer server issues accessing correct paths

## 0.7.0 - 2024-01-28
### Improvement
- Added a new feature to provide operating time windows for deferrable loads. Thanks to @michaelpiron
- Added lots of new options to be configured by the user. Thanks to @GeoDerp
- Updated stylesheet with mobile & dark theme by @GeoDerp
- Improved launch.json to fully test EMHASS on different configurations. Thanks to @GeoDerp
- Added new script to debug and develop new time series clustering feature
- Improved documentation. Thanks to @g1za
### Fix
- Updated github workflow actions/checkout to v4 and actions/setup-python to v5
- Changed default values for weight_battery_discharge and weight_battery_charge to zero
- Renamed classes to conform to PEP8
- Bump markupsafe from 2.1.3 to 2.1.4 

## 0.6.2 - 2024-01-04
### Improvement
- Added option to pass additional weight for battery usage
- Improved coverage
### Fix
- Updated optimization constraints to solve conflict for `set_def_constant` and `treat_def_as_semi_cont` cases

## 0.6.1 - 2023-12-18
### Fix
- Patching EMHASS for Python 3.11. New explicit dependecy h5py==3.10.0
- Updated Dockerfile to easily test add-on build

## 0.6.0 - 2023-12-16
### Improvement
- Now Python 3.11 is fully supported, thanks to @pail23
- We now publish the optimization status on sensor.optim_status
- Bumped setuptools, skforecast, numpy, scipy, pandas
- A good bunch of documentation improvements thanks to @g1za
- Improved code coverage (a little bit ;-)
### Fix
- Some fixes managing time zones, thanks to @pail23
- Bug fix on grid cost function equation, thanks to @michaelpiron
- Applying a first set of fixes proposed by @smurfix:
  - Don't ignore HTTP errors
  - Handle missing variable correctly
  - Slight error message improvement
  - Just use the default solver
  - Get locations from environment in non-app mode
  - Tolerate running directly from source

## 0.5.1 - 2023-10-19
### Improvement
- Improved documentation, thanks to @g1za
- Bumped skforecast to 0.10.1
- Added a new initial script for exploration of time series clustering. This will one day replace the need to configure the house load sensor with substracted deferrable load consumption
### Fix
- Updated automated tesing, dropped support for Python 3.8

## 0.5.0 - 2023-09-03
### Improvement
- Finally added support for ingress thanks to the work from @siku2
- Added a devcontainer and pave the way for ingress access
### Fix
- Added some code to fix some numerical syntax issues in tables

## 0.4.15 - 2023-08-11
### Improvement
- Bumped pvlib to 0.10.1
- Updated documentation for forecasts methods.
### Fix
- Fixed error message on utils.py

## 0.4.14 - 2023-07-17
### Improvement
- Bumped skforecast to latest 0.9.1.
- The standalone dockerfile was updated by @majorforg to include the CBC solver.
### Fix
- Fix rounding for price & cost forecasts by @purcell-lab

## 0.4.13 - 2023-06-29
### Improvement
- Added support for data reconstruction when missing values on last window for ML forecaster prediction.
- Added treatment of SOCtarget passed at runtime for day-ahead optimization.
- Added publish_prefix key to pass a common prefix to all published data.
### Fix
- Patched sensor rounding problem.
- Bump myst-parser from 1.0.0 to 2.0.0
- Fixed missing attributes is the sensors when using the custom IDs.

## 0.4.12 - 2023-06-03
### Improvement
- Added forecasts for unit_prod_price and unit_load_cost.
- Improved documentation.
### Fix
- Bump skforecast from 0.8.0 to 0.8.1

## 0.4.11 - 2023-05-27
### Improvement
- Adding new constraints to limit the dynamics (kW/sec) of deferrable loads and battery power. The LP formulation works correctly and a work should be done on integrating the user input parameters to control this functionality.
- Added new constraint to avoid battery discharging to the grid.
- Added possibility to set the logging level.
### Fix
- Bumped version of skforecast from 0.6.0 to 0.8.1. Doing this mainly implies changing how the exogenous data is passed to fit and predict methods.
- Fixed wrong path for csv files when using load cost and prod price forecasts.

## 0.4.10 - 2023-05-21
### Fix
- Fixed wrong name of new cost sensor.
- Fixed units of measurements of costs to €/kWh.
- Added color sequence to plot figures, now avery line should be plotted with a different color.

## 0.4.9 - 2023-05-20
### Fix
- Updated default value for total number of days for ML model training.
- Added publish of unit_load_cost and unit_prod_price sensors.
- Improved docs intro.
- Bump myst-parser from 0.18.1 to 1.0.0

## 0.4.8 - 2023-03-17
### Fix
- Fixed to correct index length for ML forecaster prediction series.

## 0.4.7 - 2023-03-16
### Fix
- Fixed wrong column name for var_load when using predict with ML forecaster.

## 0.4.6 - 2023-03-16
### Fix
- Fixed wrong path for saved ML forecaster model.

## 0.4.5 - 2023-03-10
### Fix
- Fixed default behavior for passed data.
- Added a new graph for tune results.

## 0.4.4 - 2023-03-09
### Fix
- Added missing possibility to set the method for load forecast to 'mlforecaster'.
- Fixed logging formatting.

## 0.4.3 - 2023-03-09
### Fix
- Fixed logging.
- Fixed missing module on docker standalone mode.

## 0.4.2 - 2023-03-07
### Fix
- Fixed handling of default passed params.

## 0.4.1 - 2023-03-06
### Improvement
- Improved the documentation and the in-code docstrings.
- Added the possibility to save the optimized model after a tuning routine.
- Added the possibility to publish predict results to a Home Assistant sensor.
- Added the possibility to provide custom entity_id, unit_of_measurement and friendly_name for each published data.

## 0.4.0 - 2023-03-06
### Improvement
- A brand new load forecast module and more... The new forecast module can actually be used to foreast any Home Assistant variable. The API provides fit, predict and tune methods. By the default it provides a more efficient way to forecast the power load consumption. It is based on the skforecast module that uses scikit-learn regression models considering auto-regression lags as features. The hyperparameter optimization is proposed using bayesian optimization from the optuna module.
- A new documentation section covering the new forecast module.
### Fix
- Fixed Solar.Forecast issues with lists of parameters.
- Fixed latex equations rendering on documentation, dropped Mathjax.
- Refactored images in documentation, now using only SVG for plotly figures.
- Bumped requirements to latest non-conflicting versions.

## 0.3.36 - 2023-01-31
### Fix
- Fixed message handling from request module.

## 0.3.35 - 2023-01-31
### Fix
- Fixed access to injection_dict for the first time that emhass is used.

## 0.3.34 - 2023-01-30
### Fix
- Fixed bugs with paths again, now using the official pathlib everywhere.

## 0.3.32 - 2023-01-30
### Fix
- Fixed bugs on handling data folder name.
- Improved warning messages when passing list of values with items detected as non digits.

## 0.3.29 - 2023-01-28
### Improvement
- Implemented data storage to survive add-on restarts.

## 0.3.25 - 2023-01-27
### Fix
- Fixed dependencies, uniform working versions of Numpy, Pandas and Tables.

## 0.3.24 - 2023-01-27
### Fix
- Fixed dependencies, rolled back to older fixed Numpy and Pandas versions.

## 0.3.23 - 2023-01-26
### Fix
- Fixed missing integration of additional `set_nocharge_from_grid` in the web server.
- Improved the documentation.

## 0.3.22 - 2023-01-26
### Improvement
- Improved unittest for mock get requests.
- Improved coverage.
### Fix
- Code works even if no battery data is configured.
- Added more explicit logging error message in the case of no data retrieved from Home Assistant.

## 0.3.21 - 2022-10-21
### Fix
- Fixed docstrings
- Added github worflows for coverage and automatic package compiling.
- Fixing interpolation for Forecast.Solar data.

## 0.3.20 - 2022-10-05
### Improvement
- Added more detailed examples to the forecast module documentation.
- Improved handling of datatime indexes in DataFrames on forecast module.
- Added warning messages if passed list values contains non numeric items.
- Added missing unittests for forecast module with request.get dependencies using MagicMock.
- Added the Solar.Forecast method.

## 0.3.19 - 2022-09-14
### Fix
- Updated default values for a working LP solver.
- Removed option to provide a custom web ui url.
- Added extra runtime parameters to use solcast PV forecast.

## 0.3.18 - 2022-08-27
### Improvement
- Improving documentation, added more information on forecast page.
- Added support for SolCast PV production forecasts. 
- Added possibility to pass some optimization parameters at runtime.
- Added some unittest for passing data as list testing.
### Fix
- Fixed small bug on webserver using pandas sum function for non numeric data. This was throwing the following message: Dropping of nuisance columns in DataFrame reductions (with 'numeric_only=None') is deprecated.

## 0.3.17 - 2022-06-12
### Fix
- Fixed wrong variables names for mixed forecasts.
- Fixed handling of load sensor name in command line setup function.

## 0.3.16 - 2022-06-10
### Improvement
- Improving documentation, added "what is this" section and added some infographics.
- Added new forecasts methods chapter in documentation.
- Added publish of sensors for p_grid_forecast & total value of cost function.
- Implemented now/current value forecast correction when using MPC.

## 0.3.15 - 2022-06-06
### Fix
- Fixed small bug with wrong DF variable name in web server.

## 0.3.14 - 2022-06-05
### Improvement
- Added one more table to the webui showing the cost totals.
### Fix
- Fixed wrong type error when serializing numpy ints. Converted ints to Python type.

## 0.3.13 - 2022-05-20
### Fix
- Fix wrong default value implementation for solver params.

## 0.3.12 - 2022-05-20
### Improvement
- Added support to provide solver name and path as parameters in the configuration file.

## 0.3.11 - 2022-05-23
### Fix
- Fixed unittests not passing.

## 0.3.10 - 2022-05-23
### Improvement
- Added data as attributes for forecasts (PV and load), deferrable loads and battery: power+SOC.
- Improved the graph in the webserver, now using subplots.
- Rearranged vertical space in index.html template.
### Fix
- Added threads option on waitress to possibly improve queue problem.

## 0.3.9 - 2022-05-19
### Improvement
- Improved publish data logging.
- Round published data.
- Attributes to forecasts published data.
- Improved centering html on small devices.
- Improved handling of closest index when publishing data.
### Fix
- Fixed problem with csv filenames, was using only filename specific to dayahead optimization.
- Fixed data list handling for load cost and prod price forecasts.
- Fixed publish data dictionary to contain only data from correct entity_id.
- May have solved double log lines.

## 0.3.8 - 2022-05-17
### Fix
- Still fixing issues when passing csv files and lists.

## 0.3.7 - 2022-05-17
### Fix
- Fixed None weather df issue when passing lists.
- Improved command line unittests.

## 0.3.6 - 2022-05-17
### Fix
- Fixed wrong handling of list values when preparing data for MPC.

## 0.3.5 - 2022-05-16
### Fix
- Fixed wrong mpc pred horizon param.

## 0.3.4 - 2022-05-16
### Fix
- Fixed unloaded json object problem.
- Added static style.css as package_data.

## 0.3.3 - 2022-05-15
### Fix
- Fixed dealing with bool and argparse module.
- Added the templates as package_data so that they can be found by jinja2 PackageLoader.

## 0.3.2 - 2022-05-13
### Fix
- Fixed command_line and utils problem when params is None.

## 0.3.1 - 2022-05-13
### Fix
- Fixed template rendering problems.

## 0.3.0 - 2022-05-12
### Improvement
- Improved the command line setup function to perform the correct amount calls as needed by each action.
- Added a new naive model predictive control function.
- Added runtime parameter option for better code order.
- Moved treatment of runtime parameters from the add-on to the core emhass module. This adds more clarity to the code and also was needed when passing runtime parameters to emhass in standalone mode.
- Added add-on paramter to command line to define if launching emhass from add-on or in standalone mode.
- Added new testing file for command_line.
- Added a webserver. Moved the webserver from the add-on to the core emhass module.
- Added a WSGI production server for flask using waitress.
- Added a Dockerfile and procedure to run emhass in standalone mode.
- Updated the documentation.

## 0.2.14 - 2022-05-05
### Improvement
- Added more info on publish data errors when not key found. This error may mean that the optimization task may need to be relaunched or it did not converged to a solution.
- Added better info to the configuration documentation when integrating PV module and inverter models from PVLib database. An underscore _ character should be added inplace of each special character.
### Fix
- Fixed missing timeStep product for correct deferrable load total energies.

## 0.2.13 - 2022-05-01
### Improvement
- Added support to pass list of PV plant parameters. This will enable to simulate mixed orientation systems, for example one east-facing array (azimuth=90) and one west-facing array (azimuth=270).
### Fix
- Fixed issue computing correct final cost values.

## 0.2.12 - 2022-04-28
### Improvement
- Added config parameter to consider that all PV power is injected to the grid.

## 0.2.11 - 2022-04-28
### Fix
- Fixed wrong handling of DateTimeIndex when dealing with forecast method for list of values and csv read.

## 0.2.10 - 2022-04-26
### Fix
- Fixed faulty forecast method for list of values and csv read.

## 0.2.9 - 2022-04-21
### Fix
- Fixed get_loc deprecation warning using now get_indexer pandas method. Improved selection of closest index.

## 0.2.8 - 2022-04-18
### Fix
- Fixed if sentence to correctly use the supervisor API for publish data.
- Fixing a error computing the nearest index of DataFrame. Using a try/catch strategy to use nearest method as a backup.

## 0.2.7 - 2022-04-18
### Fix
- Fixing a fatal error where the publish data function will never reach the savec csv file as the default filename is not equal to the expected filename in publish_data.

## 0.2.6 - 2022-04-16
### Improvement
- Improved handling of errors concerning solver issues with Pulp. Added support for `glpk` solver. For now just using a try/catch strategy but should update to solver passed as a parameter to EMHASS.

## 0.2.5 - 2022-04-12
### Fix
- Fixed missing numpy import in utils.

## 0.2.4 - 2022-04-12
### Fix
- Fixed missing command to retrieve PV power forecast when using list of values.
- Updated handling of freq definition to a pandas index.

## 0.2.3 - 2022-03-29
### Improvement
- Improved support for the new add-on and direct communication via the supervisor.
- The CLI now can return the version using the --version argument.
- Improved comments in forecast class.
### Added
- Added unittest for csv method for weather forecast.
- Added support for passing lists of values to all forecasting methods.
### Fix
- Removed dependency from PVLib Forecast class, as it has been marked as deprecated.
- Fixed failing docs builds due to uncompatible jinja2 an markupsafe versions.

## 0.2.2 - 2022-03-05
### Added
- Added a new input data file using pickle for tests.
- Added support to select if the logger should save to a file or not.
- Added CI workflow using github actions.
### Breaking changes
- Changed package usage of configuration file path, now the user must provide the complete path including the yaml file itself.
- Changed the names of the configuration and secrets yaml files. These changes will avoid compatibility issues when using hass add-ons.

## 0.2.1 - 2021-12-22
### Fixed
- Cleaned unittest implementation
### Added
- Added support to choose the methods for weather and load forecast from configuration file.
- Added new load cost and power production price forecasts, mainly allowing the user to load a CSV file with their own forecast.

## 0.2.0 - 2021-10-14
### Fixed
- Fixed tests to pass with latest changes on passing path and logger arguments.
- Updated requirements for PVLib and Protobuf.
- Removed unnecessary use of abstract classes.
- Fixed test_optimization bad setup.
- Fixed logger integration in classes
- Updated documentation
### Added
- Implemented typing for compatibility with Python4
- Implemented different types of cost functions

## 0.1.5 - 2021-09-22
### Fixed
- Fix a recurrent previous bug when using get_loc. The correct default behavior when using get_loc is changed from backfill to ffill.

## 0.1.4 - 2021-09-18
### Fixed
- Fixed a bug when publish-data and reading the CSV file, the index was not correctly defined, so there was a bug when applying pandas get_loc.
### Added
- Added a global requirements.txt file for pip install.

## 0.1.3 - 2021-09-17
### Fixed
- Fixed packaging and configuration for readthedocs.

## 0.1.2 - 2021-09-17
### Fixed
- Modified the cost function equation signs for more clarity. Now the LP is fixed to maximize a profit given by the revenues from selling PV to the grind minus the energy cost of consumed energy.
- Fixed a deprecation warning from PVLib when retrieving results from the ModelChain object. Now using modelchain.results.ac.

## 0.1.1 - 2021-09-17
### Fixed
- Fixed sign error in cost function.
- Change publish_data get_loc behavior from nearest to backfill.
- Changed and updated behavior of the logger. It is constructed and integrated directly in the main function of the command_line.py file. It now writes to a log file by default.
- Fixed some typos and errors in the documentation.

## 0.1.0 - 2021-09-12
### Added
- Added the first public repository for this project.


# Notes
All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
