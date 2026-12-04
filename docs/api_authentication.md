# API authentication

EMHASS's web server requires credentials. Without them nobody can change the configuration or secrets,
run optimizations, or publish states to Home Assistant. This fixes GHSA-c39q-j4r5-9xq5, where anyone who could
reach the HTTP port could do all of that.

```{important}
**Upgrading from 0.18.9 or earlier:** every request to the API now needs `Authorization: Bearer <token>`.
Your existing `rest_command`, `shell_command`, `curl` and Node-RED calls get `401` until you add the header.
Read [Migrating](#migrating-from-an-unauthenticated-install) first.
```

## Quick start

| You run EMHASS as | Get your token | Use it |
|---|---|---|
| Home Assistant add-on | Open EMHASS in the sidebar, choose the key icon (**API token**; only Home Assistant administrators see it), or set your own in the add-on **Configuration** (`emhass_api_token`) | Automations send it as a bearer header; the web UI needs nothing (Home Assistant signs you in) |
| Docker | `docker exec emhass-container cat /data/emhass_api_token`, or set `-e EMHASS_API_TOKEN=...` | Bearer header; browser: open `/login` |
| Python / source | Set `EMHASS_API_TOKEN` or `emhass_api_token` in `secrets_emhass.yaml` | Same |

Send it with every call:

```bash
curl -H "Authorization: Bearer $EMHASS_API_TOKEN" -H "Content-Type: application/json" \
  -X POST -d '{}' http://localhost:5000/action/publish-data
```

```yaml
# configuration.yaml
rest_command:
  emhass_publish:
    url: http://localhost:5000/action/publish-data
    method: POST
    headers:
      authorization: !secret emhass_bearer
      content-type: application/json
    payload: "{}"
```

```yaml
# secrets.yaml (Home Assistant): the word Bearer, a space, then the token
emhass_bearer: "Bearer PASTE_THE_TOKEN_HERE"
```

A Home Assistant `shell_command` runs inside Home Assistant, so it cannot read `$EMHASS_API_TOKEN`: write the token
in the command (or use `rest_command` with `!secret`, which is cleaner).

## What needs credentials

Every request except `GET /healthz`, `/login` and `/logout`: the web pages, `/action/<action>`, `/set-config`,
`/get-config`, `/get-json`, `/api/v1/*` and the static files. A request without valid credentials gets `401` (pages in a
browser go to `/login`). The health check stays open so container health checks keep working.

By design, an authenticated caller can read any Home Assistant entity that EMHASS can read, since a request may choose
at runtime which sensors a run reads and publishes to.

## The token

**Where it comes from**, in this order, a later source replacing an earlier one (the same order as the other secrets):

1. the `EMHASS_API_TOKEN` environment variable;
2. `emhass_api_token` in `options.json` (add-on option);
3. `emhass_api_token` in `secrets_emhass.yaml` (quote it: YAML can change an unquoted number).

**If none is set, EMHASS generates one** the first time it starts and keeps it in the data folder (the folder `DATA_PATH` names, `/data` by default, even when `data_path` is moved elsewhere), in the file
`emhass_api_token` (mode `0600` on POSIX; never a link). On Windows the file gets the permissions of its folder, see [Change data_path](mlregressor.md#change-data-path). Later starts reuse it, so it survives restarts. The log names the file,
never the token. In the add-on the web UI shows it to you through ingress. Set `EMHASS_API_TOKEN_AUTOGENERATE=false` to
disable generation: EMHASS then answers `503` until you configure a token (Home Assistant ingress is still served, since it needs no token).

**Rules.** At least 16 characters (use a long random value, for example `openssl rand -base64 32`; URL-safe characters
are safest). A source that exists but cannot be used (unreadable, broken YAML or JSON, a number instead of text, the key
twice) makes every request except `/healthz` answer `503`; it never falls back to running open. So does a token in force
(the source that wins) that is a copy of a placeholder value published in the example file or this documentation, such
as `replace-with-a-long-random-value`, since everyone who reads the example knows it. A copy is a token that contains
one, ignoring case, quotes, spaces and separators, and fewer than 16 other ASCII letters and digits once the words
`Authorization` and `Bearer` are left out. Both rules apply even with `EMHASS_API_AUTH_DISABLED=true`: fix the token,
or remove it, and restart. Changing the token needs a restart, and signs out all browser sessions.

```{warning}
With Docker, keep the data folder: `-v /emhass/data:/data`. Without it, a container started with `--rm` forgets
the generated token and makes a new one on every start, and your automations keep failing. Setting
`EMHASS_API_TOKEN` avoids the question.
```

## Home Assistant add-on and ingress

The add-on is reached two ways. **Ingress** (the EMHASS panel in the sidebar) is already protected by Home Assistant's
login. **The API port** (5000, used by your automations) is reachable from your network, so it needs the token.

EMHASS therefore listens on two ports when it runs as an add-on:

| Port | Who may use it | Credentials |
|---|---|---|
| 5000 (API, published) | any client | bearer token or login cookie, always |
| 8099 (ingress, not published) | only the Supervisor, address `172.30.32.2` | none: Home Assistant has signed the user in. Any other peer is refused with `403`, even with the token |

This follows Home Assistant's own rule for add-ons: ingress runs on a port of its own, and only connections from
`172.30.32.2` are accepted. Ingress is recognised by **which port accepted the connection and who connected**, never by a
header: a client that reaches a port can send any header (`X-Ingress-Path`, `X-Forwarded-For`, `X-Remote-User-*`), so
none is used to recognise ingress. (The identity headers the Supervisor adds are read for two purposes only, the administrator-only token page below and a database server change through `/set-config`, and only after the port and peer rule has already held.)
The servers are configured not to rewrite the peer address from `X-Forwarded-For`.

**What EMHASS relies on from Home Assistant's ingress** (read from the Supervisor's `api/ingress.py` and the add-on developer documentation; not run against a live Supervisor):

- The Supervisor connects from `172.30.32.2` to the add-on's `ingress_port`, and refuses a browser that has no valid ingress session.
- With `panel_admin: true` (the default, and set explicitly in the add-on) it answers `403` unless the signed-in user is an administrator, and a request with no resolvable user is denied.
- It adds `X-Remote-User-Id` and `X-Remote-User-Groups` after removing any copy the client sent. EMHASS reads them **only** for the `/api-token` page and for the key link on the home page, and to let an administrator change the server of a database whose login is stored (see [the configuration](config.md)), and only on the ingress port: each needs a user id and the group `system-admin`, so the page stays administrator-only even for a configuration that set `panel_admin: false`. A request with no user identity gets `403`. The database exception also needs a real add-on (`SUPERVISOR_TOKEN` set) and `EMHASS_INGRESS_PEERS` left unset, so that the peer is the Supervisor at its default address.
- It forwards redirects (`Location`), `Set-Cookie` and other response headers unchanged and does not follow redirects, and it serves the app under `/api/hassio_ingress/<token>/`, which the app does not see. Every URL, redirect and link EMHASS emits is therefore relative (a test scans the UI assets and the redirects), and the login cookie is set without a `Path`.

A request that arrives through ingress and changes something must be JSON (the web UI always sends JSON), so a forged
cross-site form post is refused.

Settings (normally automatic): `EMHASS_INGRESS_PORT` (default `8099` when `SUPERVISOR_TOKEN` is set, which the Supervisor
does for add-ons; unset otherwise) and `EMHASS_INGRESS_PEERS` (default `172.30.32.2`; a comma-separated list of
addresses or networks that **replaces** the default).

**Supervisor requirement.** The administrator-only token page, and the administrator's database server change, trust `X-Remote-User-Groups`, which only a Supervisor that adds the header *and* removes any client-supplied copy can vouch for (the version that introduced this has not been identified here, so it is not claimed). On a Supervisor without that behaviour, do not rely on the page: set `emhass_api_token` in the add-on options and leave the generated token unused. A Supervisor that does not send the header refuses the database change to administrators too; change the server in `config.json` then. The same Supervisor behaviour is also what makes `panel_admin` effective. The add-on must declare `ingress_port: 8099` and the option `emhass_api_token` (see the add-on repository). The stable
add-on pins the EMHASS image to its own version, so both change in one update. Do not mix them: an older add-on
configuration (ingress on port 5000) with this image shows the login page and gives you no way to learn the token, and
this add-on configuration with an older image has nothing listening on 8099. The `emhass-test` add-on follows the
floating `test` image, so update both together there as well.

## Browser login

Open `/login`, enter the token. The session cookie is `HttpOnly` and `SameSite=Strict`, lasts 30 days, and stops working
when EMHASS restarts or the token changes. It is set without a `Path`, so the browser sends it only below the folder `/login`
was served from. A request that carries only the cookie must be JSON when it changes something. Logging out clears the
browser's copy; a copy held elsewhere stays valid until it expires or EMHASS restarts.

## Browser protections

These protect the web UI and the API from pages in your browser, whatever the access control setting.

**Who may frame EMHASS.** By default every page (every HTTP response from the app) carries
`Content-Security-Policy: ... frame-ancestors 'self'` and `X-Frame-Options: SAMEORIGIN`: only EMHASS's own origin
(same scheme, host and port) may show EMHASS in a frame. The Home Assistant panel (ingress) is on Home Assistant's
origin, which is EMHASS's origin there, so it keeps working. Any other page that frames EMHASS, a Home Assistant iframe
or webpage card on `http://192.0.2.60:8123` that embeds `http://192.0.2.60:5000/` included, gets the browser's error
page in the frame, and the browser console (developer tools) says that framing was refused because of
`frame-ancestors`. The plain-text `400` that the server sends for a malformed request before the app sees it, and a
refused WebSocket handshake, do not carry these headers. At start EMHASS logs one line that names the rule in
force: an information line "Frames: ..." for its own origin or a list, a warning "... is *: any page may show EMHASS
in a frame" for `*`. To allow other pages, set `EMHASS_FRAME_ANCESTORS`:

```bash
EMHASS_FRAME_ANCESTORS="same-host"                          # any page on the host EMHASS is reached by, any port
EMHASS_FRAME_ANCESTORS="http://192.0.2.60:8123 https://ha.example.com"  # these origins only
EMHASS_FRAME_ANCESTORS="same-host https://ha.example.com"   # both
```

Entries are separated by commas or spaces. `same-host` allows `http://<host>:*` and `https://<host>:*`, where
`<host>` is the name or IPv4 address in the request's `Host`, but only when that is an IP address, a name without a
dot, a name under one of the local suffixes below, or a name in `EMHASS_ALLOWED_HOSTS`. Any other name, and an IPv6
address or a name with `_` (a policy cannot name those), gets EMHASS's own origin only. Every other entry is an origin,
`scheme://host[:port]` (the host may start with `*.`, the port may be `*` and is written without leading zeros); it is
allowed exactly, and does not bring the same-host pages with it. `same-host` counts only as a whole entry
(`xsame-host` or `same-host;` is ignored, `http://same-host:8123` is an origin). Other entries are ignored and
counted in a warning at start. The whole value `*` allows any page. `self` (or an empty value) is the default;
`none` and `'none'` are read as `self`, because the ingress panel needs EMHASS's own origin. `X-Frame-Options` is
sent only when the rule is EMHASS's own origin alone: it cannot name other origins or ports, and current browsers
follow `frame-ancestors`. While `same-host` is on, the header depends on the request's host, so every response that
carries EMHASS's policy also carries `Vary: Host` (added to any names already in `Vary`), and a cache keeps one copy
per name. The `/api-token` page keeps its own policy and gets no `Vary: Host`: it may only be framed by its own
origin, whatever this setting says.

What `same-host` costs: the `SameSite=Strict` login cookie is also sent to frames from another port of the same host
(`SameSite` ignores ports), so any page served from another port of that host can show the signed-in EMHASS UI in a
frame, cover it with its own content and get the user to click EMHASS's buttons (an optimization, publishing data).
That includes every web app on the host and, on a Home Assistant host, files anyone with access to Home Assistant's
`config/www` folder serves under `/local/` on port 8123. Use it only when you trust every web app on that host, and
prefer listing the one origin that needs it (`http://192.0.2.60:8123`), which has the same effect for that origin
only. Listing Home Assistant's origin does not close the `/local/` path: those files are served from that same
origin, so anyone who can put a file in `config/www` can still frame the signed-in EMHASS UI and get a click through.
The same holds for other add-ons' ingress pages: they are served from Home Assistant's origin too, so listing that
origin also lets them frame EMHASS. Listing it only leaves out the other web apps on the host. Home Assistant add-on
users set it as the add-on option `emhass_frame_ancestors`, which needs an add-on version that offers that option (see
[Settings in the add-on options](#settings-in-the-add-on-options)).

Behind a reverse proxy that replaces `Host` with its upstream, `same-host` names the upstream (`127.0.0.1`), not the
name in the address bar; list the framing origin instead. A name typed with a trailing dot (`http://emhass.lan.:8123`)
is a different origin to the browser and is not covered.

**Content-Security-Policy.** The pages may only load scripts and styles from EMHASS, images from EMHASS or `data:` and
`blob:` URLs, and fonts from EMHASS or `data:` URLs; they may only connect to EMHASS and post forms to EMHASS;
`<base>` may only point at EMHASS, and plugins and `eval` are refused. The charts are stored as
HTML with inline scripts, so inline script is still allowed: the policy does not stop injected markup from running, but
such script cannot load code from, or send data with `fetch`, images or forms to, another origin. It does not stop
navigation: script that opens a window or moves the page to another origin (`window.open`, a link with
`target=_blank`, setting `location`) can carry data in that URL. Making the policy strict (no inline script) needs the
charts to be drawn from data by the static script, and is left for later. The `/api-token` page keeps its own policy
(`sandbox; frame-ancestors 'self'`).

All charts are drawn as SVG. Plotly would switch a chart with more than 1000 points to WebGL, which plotly.js builds
with `eval`-like code that the policy refuses (the chart would stay blank). Results saved by an older version can hold
such charts; EMHASS draws them as SVG when it serves the page, and running the action again stores them as SVG. The
charts' "Share chart" button (it uploads the chart to Plotly's cloud service) is removed from new charts; results saved
by an older version keep it until the action runs again.

**Server names (DNS rebinding).** A browser treats a response as part of the origin of the name it asked for, whatever
address that name resolved to, so EMHASS checks the name in `Host`. With access control on (the default) the browser
holds no credentials for a name the user has not signed in under, and the check is off unless `EMHASS_ALLOWED_HOSTS`
is set. With `EMHASS_API_AUTH_DISABLED=true` the check is on, and EMHASS answers `403` to any `Host` that is not:

- an IP address, `localhost` or a name under `.localhost`;
- a name without a dot (`emhass`, a Docker or Compose service name, a Home Assistant add-on host name);
- a name under `.local`, `.lan`, `.home`, `.home.arpa`, `.internal` or `.localdomain` (not delegated in public DNS);
- a name in `EMHASS_ALLOWED_HOSTS`.

`EMHASS_ALLOWED_HOSTS` is a comma- or space-separated list of host names. An entry may carry a port
(`emhass.example.com:8443`) and may be written as an origin (`https://emhass.example.com/`). An entry that starts with
`.` or `*.` covers that name and every name below it (`.example.com`). An entry's port is compared with the port of an
`Origin` only (the name check takes the name from `Host` with any port), and the scheme of an entry written as an
origin is not compared. Entries that are none of these (a path, a character a host name cannot hold, a port outside
1 to 65535 or written with leading zeros, a name whose last label is a number such as `*.0.0.1`, an IPv6 zone id) are
ignored and counted in a warning at start. A `Host` with a port outside 1 to 65535 or an IPv6 zone id is malformed and
refused while the check is on. A `Host` port with leading zeros (`localhost:05000`) is read as its number: browsers,
curl, requests and aiohttp send none, but Python's `urllib` copies them from the URL as typed. Such a port may have at
most five digits; a longer one (`localhost:005000`) is malformed and refused. The whole value `*` turns both checks
off. A list with at least one usable entry also turns the checks on while access control is on; a list with none does
not, and says so in a warning at start. The health check (`/healthz`), the participant API (it has a token of its own)
and Home Assistant ingress are never checked. `X-Forwarded-Host` is not read.

A name outside these rules has to be listed, because a DNS server outside your network can answer for it. Names that
are not local by these rules and must be listed: Tailscale names (`*.ts.net`), FRITZ!Box names
(`*.fritz.box`, `.box` is a public top-level domain), Kubernetes names shorter than the full
`<service>.<namespace>.svc.cluster.local` (which is under `.local`), Podman's `*.dns.podman` names, and any public name.
Podman's `host.containers.internal` and Docker's `host.docker.internal` are under `.internal` and need nothing.

**Changes from another origin.** While the check is on, a request that changes something (any method but `GET`,
`HEAD` and `OPTIONS`, and every WebSocket handshake) and carries an `Origin` header is refused with `403` unless that
origin is EMHASS itself (same host and port as `Host`) or its host is in `EMHASS_ALLOWED_HOSTS` (with the port, when the
entry names one; any port otherwise). Only the exact form browsers send is accepted (`scheme://host[:port]`); `null`
and two `Origin` headers are refused. The scheme is not compared with the connection, so EMHASS behind a TLS proxy that
passes `Host` on works. Browsers send `Origin` on such requests, also over plain HTTP, where they leave out the
`Sec-Fetch-Site` header that the older cross-site check relies on. Clients that send no `Origin` (curl,
`rest_command`, Node-RED, scripts) are not affected. The login page asks the browser to send its origin on the form
(`<meta name="referrer" content="same-origin">`), so signing in works while the check is on.

**If you get `403` "this server name is not allowed" or "sent by a page on another origin"**, either access control is
off or `EMHASS_ALLOWED_HOSTS` is set, and you reach EMHASS by a name the rules above do not cover. Add the name in your
browser's address bar to `EMHASS_ALLOWED_HOSTS`. The IP address helps for "this server name is not allowed" only: behind
a reverse proxy that replaces `Host` with its upstream, or drops the port (nginx `proxy_set_header Host $host` on a port
other than 80 or 443), changes from the UI are refused even by IP or a local name until that name is listed. The refusal
text never repeats the name; it names `EMHASS_ALLOWED_HOSTS` and the add-on option `emhass_allowed_hosts`. The
server log (`uvicorn.error`, not the action log) counts refusals once a minute without naming them. The count is
written at the server's `WARNING` level, so it does not appear when the server log level is `error` or `critical`
(the count is still reset).

| Deployment | With access control on (default) | With `EMHASS_API_AUTH_DISABLED=true` |
|---|---|---|
| Add-on panel (ingress) | unchanged | unchanged (ingress is not checked) |
| Direct port by IP, `localhost`, `homeassistant.local`, a dotless name | unchanged | unchanged |
| Docker / Compose clients using the service name (`http://emhass:5000`) | unchanged | unchanged |
| Kubernetes: `emhass` or `emhass.<ns>.svc.cluster.local` | unchanged | unchanged |
| Kubernetes: `emhass.<ns>` or `emhass.<ns>.svc` | unchanged | `403` until the name is listed |
| Podman: `host.containers.internal`, a pod or container name | unchanged | unchanged |
| Tailscale (`*.ts.net`), FRITZ!Box (`*.fritz.box`) | unchanged | `403` until the name is listed |
| `rest_command`, curl, Node-RED by IP or local name | unchanged | unchanged |
| The same clients by a public name (`emhass.example.com`) | unchanged | `403` until the name is listed |
| Reverse proxy that passes the browser's `Host` (Caddy, Traefik) on a public name | unchanged | `403` until the name is listed |
| Reverse proxy that sends its upstream as `Host` (nginx `proxy_pass` default) | unchanged | pages load; changes from the UI get `403` until the public name is listed |
| Reverse proxy that drops the port (`Host $host` on a non-default port) | unchanged | pages load; changes from the UI get `403` until the name is listed, also for an IP or a local name |
| A dashboard on the same host, another port, that frames `http://host:5000/` (Home Assistant iframe card) | refused until `EMHASS_FRAME_ANCESTORS` lists its origin or `same-host` | same |
| A dashboard on another host that frames EMHASS | refused until `EMHASS_FRAME_ANCESTORS` lists its origin | same |
| `EMHASS_ALLOWED_HOSTS` set with access control on | names outside the rules get `403`; browser login still works | as with it off |

**Known limits.**

- The server name check trusts the local suffixes above: a device that can answer for such a name on your network
  (mDNS, the router's DNS) can still rebind it, but such a device can already reach EMHASS directly.
- With access control off, the name check and the origin check are the protections for the API in the browser. Keep
  access control on.
- With `EMHASS_FRAME_ANCESTORS=same-host`, any page on another port of the same host can frame the signed-in UI and
  get a user to click its buttons (see above). Only EMHASS's own origin may frame it by default.
- The Content-Security-Policy allows inline script and inline styles, and does not govern navigation (see above).
- The `/api-token` page tells a page visit from a script by the `Sec-Fetch-*` headers, which browsers send where they
  send fetch metadata (HTTPS origins and `localhost`). Where the browser sends no such headers (Home Assistant opened
  over plain HTTP by a name other than `localhost`), the check does not apply and the page is served to any request
  that arrives through ingress as an administrator. Open Home Assistant over HTTPS, or set `emhass_api_token`
  yourself and leave the page unused. A service worker on the Home Assistant origin sees the page as it passes it on
  (the page accepts such a navigation, `Sec-Fetch-Mode: navigate` with `Sec-Fetch-Dest: empty`).

### Settings in the add-on options

Both settings are also read from the add-on's `options.json` as `emhass_allowed_hosts` and `emhass_frame_ancestors`
(text, or a list of text). A value with at least one usable entry replaces the environment variable, as
`emhass_api_token` does. An absent value, `null`, blank text, `[]` or a list of blank text such as `[""]` counts as
not set and leaves the environment variable in charge, even when that is `*`. A value that is present
but has no usable entry, or is neither text nor a list of text, gets a warning at start that names the option, never
its value, and then each setting has its own rule:

- `emhass_frame_ancestors`: EMHASS's own origin only, whatever `EMHASS_FRAME_ANCESTORS` says, so a typo never falls
  back to a wider rule from the environment (such as `*`).
- `emhass_allowed_hosts`: ignored, and `EMHASS_ALLOWED_HOSTS` applies. That never allows more than the environment's
  list, and an unusable value can neither replace a good list nor turn the name check off.

The start-up lines say which of the two each rule came from. Add-on users set `emhass_allowed_hosts` and
`emhass_frame_ancestors` in the add-on **Configuration** (they are listed under "Show unused optional configuration
options"), where they are optional and unset unless you fill them in. They need an add-on version that declares them in
its schema: an option the add-on does not declare does not reach EMHASS, so with an add-on that does not offer them they
have no effect and the defaults above apply.

## Migrating from an unauthenticated install

**The contract.** After upgrading, API calls without a token fail with `401` and a message that names the fix. Nothing is
silently left open, and nothing silently keeps working without credentials.

1. **Upgrade.** EMHASS starts, finds no token, generates one and logs where it is.
2. **Find the token** (table above).
3. **Update your callers**: add the header to every `rest_command`, `shell_command`, `curl`, Node-RED HTTP request and
   script. The examples in this documentation already show it.
4. **Check**: `curl -i http://HOST:5000/api/v1/last-run` returns `401`; with the header it returns `200`.

Compatibility notes:

- *Dashboards and sensors that read `/api/v1/plan` or `/api/v1/last-run`* need the header too (reads are protected).
- *Dashboards that embed `http://host:5000/`* (Home Assistant iframe or webpage cards) need their origin in
  `EMHASS_FRAME_ANCESTORS` (or `same-host`, with the cost described in
  [Browser protections](#browser-protections)); until then the frame shows the browser's error page. Add-on users
  set it as the add-on option `emhass_frame_ancestors` (in an add-on version that offers it). Those that live on a
  different site than EMHASS also cannot keep the
  `SameSite=Strict` login cookie and stay on the login page. Embed the EMHASS panel through Home Assistant ingress
  instead, or call the API with the bearer header.
- *Reverse proxies* (nginx, Traefik, Cloudflare tunnels) only need to pass the `Authorization` header through. They must not
  add credentials themselves unless you want the proxy to be the access control.
- *Trusted networks*: if you accept the risk on a network you fully control, `EMHASS_API_AUTH_DISABLED=true` restores the old
  behaviour. It is loud (a warning at every start), explicit, and it re-opens the advisory. The server name and
  origin checks then apply to browser requests (see [Browser protections](#browser-protections)); list the names you
  use in `EMHASS_ALLOWED_HOSTS` if they are not local.
- *Rolling back*: run the previous version; nothing on disk changes except the harmless `emhass_api_token` file.
- *CLI* (`emhass --action ...`) does not use the web server and is unaffected.

## Threat model

Assets: the configuration and secrets (Home Assistant token, InfluxDB and forecast keys), the ability to run actions,
the Home Assistant entities EMHASS publishes. Attackers considered: another device on the network, a web page in a
user's browser, another add-on or container on the same host, a local process on the host.

| Area | Control | Residual risk |
|---|---|---|
| Routes | one `before_request` hook, default closed; only `/healthz`, `/login`, `/logout` are open; tests enumerate every route in the URL map, unauthenticated on the API port and as a stranger on the ingress port, and pin the open list | a future route is protected automatically; on the ingress port the three open endpoints still answer anyone |
| Token | 16+ characters, no published placeholder value; constant-time comparison; never logged, placed in runtime parameters or sent in an error or a response, except `/api-token` (a Home Assistant administrator through ingress, opened as a page; where the browser sends no fetch metadata, see the known limits above); every log record masks it | a token given under a wrong key name, or cut by code that edits a value before logging, can escape the mask (the known cases are fixed) |
| No token | generated and persisted (written to a temporary file, flushed and hard-linked into place, so it appears complete or not at all; on a file system without hard links an exclusive create is used and a crash can leave an empty file, which is replaced when EMHASS next starts at least 10 seconds after the crash; a restart inside those 10 seconds answers `503` until it is restarted again), else `503`; never open | whoever can read the data folder can read the token. On POSIX the file is mode `0600`; **on Windows it is not restricted to its owner** (a warning is logged when it is generated): set `EMHASS_API_TOKEN` there |
| Bearer vs cookie | bearer works everywhere; cookie is for browsers | a copied cookie works until it expires or EMHASS restarts |
| CSRF | `SameSite=Strict`; cookie and ingress requests that change something must be JSON; the `Sec-Fetch-Site: cross-site` refusal; with access control off (or `EMHASS_ALLOWED_HOSTS` set), a change whose `Origin` is not EMHASS or a listed host is refused | none known with access control on; `SameSite` ignores ports, which is why JSON is also required. With it off, a browser that sends neither `Origin` nor `Sec-Fetch-Site` on a cross-site post is not stopped |
| DNS rebinding | access control (no credentials for the rebinding name); with it off, the server name check | with it off: a name the operator listed, or a local name answered by a device on the local network (the LAN's resolver or mDNS), which can reach EMHASS directly anyway |
| Framing | `frame-ancestors 'self'` and `X-Frame-Options: SAMEORIGIN` on every page (HTTP response from the app) by default; `EMHASS_FRAME_ANCESTORS` adds listed origins or `same-host` (local and listed names only); `/api-token` only its own origin | origins listed in `EMHASS_FRAME_ANCESTORS` may frame EMHASS; with `same-host`, a page on another port of the same host can frame the signed-in UI and get a user to click its buttons. A listed Home Assistant origin also covers its `/local/` files and other add-ons' ingress pages, which share that origin |
| Injected markup | every traced HTML sink escapes; CSP keeps scripts, connections, images and forms to EMHASS's origin | inline script is allowed (stored charts), so injected markup could still run script that acts on EMHASS itself, or navigate (`window.open`, `location`) to another origin with data in the URL |
| Cookie scope | no `Path`: browser scopes it to the login folder | the cookie is sent to every port of the same host (a browser rule) |
| Proxy trust | the TCP peer only; `forwarded_allow_ips` is empty and `proxy_headers=False`, so no header can change the peer | a deployment that re-enables forwarded headers lets a trusted forwarder choose the peer |
| Ingress | separate port; peer must be the Supervisor; every other peer gets `403`; no header is read | another add-on that can forge the Supervisor's source address could reach the ingress port (needs raw-socket rights and layer-2 position on the hassio network). With `--network host` the ingress port listens on every interface of the host, so a peer that can connect as `172.30.32.2` (a Supervised host) is the only one let in |
| `/api-token` | only through trusted ingress, only for a generated token, only when opened as a page (`Sec-Fetch-Mode: navigate` and a `Sec-Fetch-Dest` of a document or frame, none at all, or `empty` for a navigation a service worker passes on, so `fetch()` from another add-on's panel gets `403` where the browser sends fetch metadata: HTTPS origins and `localhost`), and served with `Content-Security-Policy: sandbox; frame-ancestors 'self'` and `X-Frame-Options: SAMEORIGIN`, so only its own origin may frame it and a page that frames or opens it cannot read its text (opaque origin) | a user who opens the page can read it. The page check relies on fetch metadata: where the browser sends none (plain HTTP by a name other than `localhost`), the page is served to any request that arrives through ingress as an administrator, so use HTTPS for Home Assistant, or set `emhass_api_token` yourself and leave the page unused. Script on the Home Assistant origin runs in the signed-in administrator's Home Assistant session and can drive EMHASS through ingress anyway; treat the token as equal to EMHASS admin access. A service worker registered on the Home Assistant origin sees the page as it passes the navigation on |
| Failure modes | unreadable/invalid source, short token, unwritable data folder: `503`, never open | a misconfiguration is an outage, not a breach; `/healthz` stays up |
| Brute force | 16+ characters; failed logins wait one second; failures are logged as a count once a minute | no lockout; use a long random token |
| Information | `/healthz` is open (status only) | readiness, uptime, the EMHASS and Python versions, the last run's time and status and the schema version are visible |

## Reference

| Variable | Meaning |
|---|---|
| `EMHASS_API_TOKEN` | the token (lowest precedence: `options.json` and the secrets file override it, as for other secrets) |
| `EMHASS_API_TOKEN_AUTOGENERATE` | `false` stops EMHASS generating a token |
| `EMHASS_API_AUTH_DISABLED` | `true`, `1`, `yes` or `on` switches access control off (logged) |
| `EMHASS_INGRESS_PORT` | the ingress listener's port |
| `EMHASS_INGRESS_PEERS` | peers trusted on the ingress port (default `172.30.32.2`) |
| `EMHASS_ALLOWED_HOSTS` | extra server names answered while access control is off (a list with a usable entry also turns the name check on with access control on); `*` = any. Also `emhass_allowed_hosts` in `options.json`, which then wins when it has a usable entry (one without is ignored) |
| `EMHASS_FRAME_ANCESTORS` | who may frame EMHASS besides its own origin (the default, also `self`): listed origins, `same-host` (any port of the host EMHASS is reached by, local and listed names only), or `*` = any; `none` is read as `self`. Also `emhass_frame_ancestors` in `options.json`, which then wins; a value there with no usable entry means EMHASS's own origin only |
| `DATA_PATH` | where the generated token is kept (default `/data/`) |

| Response | Meaning |
|---|---|
| `401` + `WWW-Authenticate: Bearer` | no or wrong token |
| `403` | a server name or `Origin` not allowed (see [Browser protections](#browser-protections)); a cookie or ingress request that changes something was not JSON; or any request or WebSocket handshake to the ingress port from a peer other than the Supervisor (only `/healthz`, `/login` and `/logout` still answer there); or `/api-token` opened by a script, by a user who is not an administrator, or with no user identity |
| `503` | access control is not usable: no token and none can be generated, or a token source is broken. Nothing ran |

## What has been verified

Verified by the automated tests in `tests/test_api_auth.py`, `tests/test_api_ingress.py` and
`tests/test_api_provisioning.py` (they also check that the shipped gunicorn settings reach uvicorn as an empty trust
list) and, for the browser protections, `tests/test_browser_guard.py` (the framing, policy, name and origin rules were
also checked in a browser, Chromium only, not Firefox or Safari), and by manual checks outside CI on the shipped
server stack (gunicorn with the shipped configuration, two listeners) and on the production Docker image with a probe
container at `172.30.32.2` and a stranger container on the same network:
the closed default, generation and persistence, the ingress listener and peer rule, forged headers, the proxy-header attack,
failure modes, log hygiene, and that refused requests write nothing and publish nothing.
**Not verified against a real Home Assistant Supervisor:** the Supervisor was emulated by a proxy that copies its documented
and source-confirmed behaviour (the address `172.30.32.2`, the headers it adds). Confirm on a real installation that the
panel opens through ingress and that `GET /api-token` works there before relying on it.
