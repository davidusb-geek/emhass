"""Plan one day of the demo house and print what the coordinator did.

The house load and the prices are sent with the run, so no real sensor is read.
"""

import json
import urllib.request
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

TOKEN = (Path(__file__).parent / "api_token").read_text().strip()


def call(method, path, body=None):
    request = urllib.request.Request(
        f"http://localhost:5000{path}",
        None if body is None else json.dumps(body).encode(),
        {"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json"},
        method=method,
    )
    with urllib.request.urlopen(request, timeout=600) as reply:
        return reply.read()


def price(hour):
    """An EV tariff: cheap only from 01:00 to 04:00."""
    if 1 <= hour < 4:
        return 0.08
    if 17 <= hour < 21:
        return 0.38
    return 0.14 if hour >= 23 or hour < 7 else 0.22


# 48 half-hour steps from the current one
now = datetime.now(ZoneInfo("America/Los_Angeles"))
first = now.hour + (0.5 if now.minute >= 30 else 0)
hours = [(first + step / 2) % 24 for step in range(48)]

call(
    "POST",
    "/action/naive-mpc-optim",
    {
        "prediction_horizon": 48,
        "load_power_forecast": [500] * 48,
        "load_cost_forecast": [price(hour) for hour in hours],
        "prod_price_forecast": [0.05] * 48,
    },
)
call("POST", "/action/publish-data", {})
plan = json.loads(call("GET", "/api/v1/plan"))["plan"]

print("backend_used:", plan[0]["backend_used"])
print("garage_emhass:", plan[0].get("fed_remote_status_garage_emhass"))
print("\ntime   price  EV W  heater W  feeder W (limit 5760)")
for hour, row in zip(hours, plan, strict=True):
    if hour < 7 or hour >= 23:
        ev = float(row["P_deferrable1"])
        heater = float(row.get("fed_remote_power_garage_emhass") or 0)
        feeder = -float(row.get("fed_node_power_garage") or 0)
        clock = f"{int(hour):02d}:{int(hour % 1 * 60):02d}"
        print(f"{clock}  {price(hour):.2f}  {ev:5.0f}  {heater:7.0f}  {feeder:8.0f}")
