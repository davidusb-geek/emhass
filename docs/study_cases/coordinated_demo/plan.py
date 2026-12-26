"""Plan one day of the demo house and print what the coordinator did.

The house load and the prices are sent with the run, so no real sensor is read.
Needs Python 3.9 or later.
"""

import json
import sys
import urllib.error
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

TOKEN = (Path(__file__).parent / "api_token").read_text().strip()
HOME = ZoneInfo("America/Los_Angeles")
STEP = timedelta(minutes=30)


def call(method, path, body=None):
    request = urllib.request.Request(
        f"http://localhost:5000{path}",
        None if body is None else json.dumps(body).encode(),
        {"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json"},
        method=method,
    )
    try:
        with urllib.request.urlopen(request, timeout=600) as reply:
            return reply.read()
    except urllib.error.HTTPError as error:
        sys.exit(f"{path} failed ({error.code}): {error.read().decode(errors='replace')}")
    except OSError as error:
        sys.exit(f"EMHASS did not answer ({error}). Is it still starting? Try again shortly.")


def latest():
    return json.loads(call("GET", "/api/v1/plan"))


def price(instant):
    """An EV tariff: cheap only from 01:00 to 04:00."""
    hour = instant.astimezone(HOME).hour
    if 1 <= hour < 4:
        return 0.08
    if 17 <= hour < 21:
        return 0.38
    return 0.14 if hour >= 23 or hour < 7 else 0.22


# Prices by timestamp, so EMHASS matches each one to its own step. They start at the
# last half hour, with one step to spare, as EMHASS may start its plan at the next one.
now = datetime.now(ZoneInfo("UTC"))
first = now.replace(minute=now.minute // 30 * 30, second=0, microsecond=0)
instants = [first + STEP * i for i in range(49)]

before = latest()["generated_at"]
call(
    "POST",
    "/action/naive-mpc-optim",
    {
        "prediction_horizon": 48,
        "load_power_forecast": [500] * 48,
        "load_cost_forecast": {t.isoformat(): price(t) for t in instants},
        "prod_price_forecast": [0.05] * 48,
    },
)
run = latest()
if not run["plan"] or run["generated_at"] == before:
    sys.exit("EMHASS made no new plan. See: docker logs emhass-main")
call("POST", "/action/publish-data", {})
plan = run["plan"]

print("backend_used:", plan[0].get("backend_used"))
print("garage_emhass:", plan[0].get("fed_remote_status_garage_emhass"))
print("\ntime   price  EV W  heater W  feeder W (limit 5760)")
for row in plan:
    start = datetime.fromisoformat(row["timestamp"].replace("Z", "+00:00")).astimezone(HOME)
    if start.hour < 7 or start.hour >= 23:
        ev = float(row["P_deferrable1"])
        heater = float(row.get("fed_remote_power_garage_emhass") or 0)
        feeder = -float(row.get("fed_node_power_garage") or 0)
        cost = float(row["unit_load_cost"])
        print(f"{start:%H:%M}  {cost:.2f}  {ev:5.0f}  {heater:7.0f}  {feeder:8.0f}")
