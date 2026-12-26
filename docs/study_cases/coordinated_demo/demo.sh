#!/usr/bin/env bash
# Starts two EMHASS in Docker: "main" (port 5000) and "garage" (port 5001).
# Needs the demo-ha Home Assistant and a long-lived token of it in HA_TOKEN.
# See ../coordinated_home.md.
set -euo pipefail
: "${HA_TOKEN:?set HA_TOKEN to a long-lived token of the demo Home Assistant}"
IMAGE=${IMAGE:-ghcr.io/davidusb-geek/emhass:v0.21.0}
cd "$(dirname "$0")"
umask 077

new_token() { python3 -c 'import secrets; print(secrets.token_urlsafe(24))'; }
API_TOKEN=$(new_token)
GARAGE_TOKEN=$(new_token)
echo "$API_TOKEN" > api_token
mkdir -p main/data garage/data

common="hass_url: http://demo-ha:8123/
long_lived_token: $HA_TOKEN
emhass_api_token: $API_TOKEN
time_zone: America/Los_Angeles
Latitude: 37.77
Longitude: -122.42
Altitude: 10"

# The same token on both sides: the garage expects it, the main EMHASS sends it.
printf '%s\nparticipant_token: %s\n' "$common" "$GARAGE_TOKEN" > garage/secrets_emhass.yaml
printf '%s\ngarage_token: %s\n' "$common" "$GARAGE_TOKEN" > main/secrets_emhass.yaml

# The garage: one 1.1 kW heater that must run 6 hours.
cat > garage/config.json <<'JSON'
{
  "participant_api": {"publish_prefix": "garage_"},
  "optimization_time_step": 30,
  "set_use_pv": false,
  "set_use_battery": false,
  "number_of_deferrable_loads": 1,
  "nominal_power_of_deferrable_loads": [1100],
  "operating_hours_of_each_deferrable_load": [6]
}
JSON

# The main EMHASS: a 3 kW water heater (3 h) in the house, and a 7 kW EV charger
# (28 kWh) wired behind the garage's 5.76 kW feeder.
cat > main/config.json <<'JSON'
{
  "optimization_backend": "dantzig_wolfe",
  "optimization_time_step": 30,
  "set_use_pv": false,
  "set_use_battery": false,
  "number_of_deferrable_loads": 2,
  "nominal_power_of_deferrable_loads": [3000, 7000],
  "operating_hours_of_each_deferrable_load": [3, 4],
  "treat_deferrable_load_as_semi_cont": [true, false],
  "site": [
    {"id": "grid", "max_import": 19200, "max_export": 5000},
    {"id": "garage", "parent": "grid", "type": "panel", "max_import": 5760, "max_export": 0},
    {"id": "deferrable0", "parent": "grid"},
    {"id": "deferrable1", "parent": "garage"},
    {"id": "garage_emhass", "parent": "garage",
     "solver": {"url": "http://emhass-garage:5000/participant",
                "token_secret": "garage_token",
                "trusted_network": true}}
  ]
}
JSON

port=5000
for name in main garage; do
  docker rm -f "emhass-$name" >/dev/null 2>&1 || true
  docker run -d --name "emhass-$name" --network emhass-demo -p "127.0.0.1:$port:5000" \
    -v "$PWD/$name/config.json:/share/config.json" \
    -v "$PWD/$name/secrets_emhass.yaml:/app/secrets_emhass.yaml:ro" \
    -v "$PWD/$name/data:/data" "$IMAGE" >/dev/null
  port=$((port + 1))
done
echo "Started emhass-main (port 5000) and emhass-garage (port 5001)."
