# Run the game server

End result: a world listening on `ws://localhost:8765` and a dashboard at http://localhost:8766/.

## What it assumes

Nothing. Running from a checkout needs Python 3.12 or newer.

## Steps

1. Install the released package and start it:

   ```bash
   pip install small-text-mmo-engine
   small-text-mmo
   ```

   Or run from a checkout:

   ```bash
   pip install -r requirements.txt
   python src/server.py
   ```

2. Open http://localhost:8766/ for the dashboard.

3. Connect a client to `ws://localhost:8765`. The ML stack and the terminal harness are clients too, so the next quick starts can use this same server.

4. Stop the server with Ctrl+C.

The server writes mutable state to the directory you launch it from. Set `TEXTMMO_DATA_DIR` to keep it elsewhere. See [save files and backups](../../README.md#save-files-and-backups).

## Other ways to run it

- Docker: `docker compose up`, or the prebuilt image in [the README](../../README.md#prebuilt-images).
- Standalone bundle: one executable per platform from the [latest release](https://github.com/killerboyyy777/Machine-Learning-mmo/releases/latest), described in [the README](../../README.md#standalone-bundle).

## The complete result

```bash
pip install small-text-mmo-engine
small-text-mmo
# in another terminal
curl http://localhost:8766/health
```

## What next

- [The protocol](../../README.md#the-protocol) explains the three ports.
- [Rooms](../../README.md#rooms) explains the world the server loads.
- [Use the dashboard](dashboard.md) covers the web and terminal views.
