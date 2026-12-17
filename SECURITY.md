# Security

This is a single-operator game server. There is no hosted service, no user account with a password, and no personal data beyond the world save the operator chose to keep. The operator is trusted by design. The `scores.json`, `world.json`, and config files are theirs, and a malicious operator is not a threat model.

There is no supported-version matrix and no coordinated-disclosure window. Only `master` and the latest tag matter, and a fix ships when it ships.

## What is worth reporting

Real defects break a boundary the design assumes:

- A way past the dashboard write gates at `/api/config`, `/api/train/start`, `/api/train/stop`, `/api/agents/start`, and `/api/agents/stop`. Those routes refuse non-loopback peers, refuse a non-loopback `Origin`, and require `application/json`.
- A way to reach GM control on port 8767 from a non-loopback peer. The GM handler closes every non-loopback connection regardless of the bind address.
- A way to make the server leak resources behind `TEXTMMO_MAX_CONNECTIONS`. That is a hard cap on concurrent players, not a rate limit. A WebSocket that goes silent is dropped by ping timeout, a TCP connection that never completes the handshake is closed after the open timeout, and a connection that never logs in is closed after `TEXTMMO_LOGIN_TIMEOUT` (default 120s, extended once by its first well-formed command). One peer is also capped at `TEXTMMO_MAX_PEER_CONNECTIONS` (default 256), so churn from a single address cannot hold every slot.

The write gates trust the TCP peer address, so the dashboard must never be proxied. A reverse proxy or TCP forwarder on the same host makes every remote request look loopback and removes the only write gate. For remote access use an SSH tunnel or a VPN, which authenticate the user before the traffic reaches loopback. `TEXTMMO_HTTP_HOST` is for read-only LAN exposure, not for putting the write routes behind a proxy.

Use **Security > Report a vulnerability** for those. Game balance problems, such as a profitable loop or a mob that cannot lose, are ordinary issues with reproduction steps, not security defects.

## What is not a defect

The dashboard binds `127.0.0.1` by default and its reads have no auth. Setting `TEXTMMO_HTTP_HOST=0.0.0.0` or `--http-host 0.0.0.0` exposes those reads to the LAN, which is an exposure decision the operator makes, not a vulnerability. `/api/state` publishes player names, guild vault totals, and recent deaths. `/api/activity/stream` publishes the command log, refuses non-loopback peers, and caps each peer at four slots so one viewer cannot crowd out the dashboard. The dashboard page sends `X-Frame-Options: DENY` and `Content-Security-Policy: frame-ancestors 'none'`, so another page cannot frame the dashboard and overlay its controls. `/metrics` stays off until `TEXTMMO_METRICS` or `--metrics` is set. A remote scraper also needs the wildcard dashboard bind. The same goes for publishing the GM port. The peer gate still refuses anything that is not loopback.

## See also

- [The dashboard](https://github.com/killerboyyy777/Machine-Learning-mmo/wiki/Engine-Overview#the-dashboard) explains the bind addresses, the write gates, and the metrics route.
- [Configuration](https://github.com/killerboyyy777/Machine-Learning-mmo/wiki/Operations#configuration) lists every environment variable named here.
