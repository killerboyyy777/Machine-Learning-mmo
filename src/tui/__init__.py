"""Terminal UI for server and GM ops (#319).

`python -m tui` gives ops the same read-only view the browser dashboard
gets, over ssh, with no browser: the tab strip mirrors the dashboard
tabs, and most panels are rendered from `GET /api/state`, the endpoint
the dashboard already polls. The Config, Runs and Plugins tabs are the
exception: `tui.app.EXTRA_LOADERS` fetches `GET /api/config` and
`GET /api/plugins` on tab entry and polls `GET /api/runs` while that tab
is active, because those payloads are not in the state snapshot. Nothing
here is on the engine's import graph --
`src/server.py`, `src/ml/` and `src/torch_agents/` stay websockets-only -- and the
TUI itself speaks plain HTTP through the stdlib, so the only new
dependency is rich, and only for rendering.

This module deliberately re-exports just the rich-free pieces so the
snapshot/tab layer (and its tests) import without rich installed; the
app shell lives in `tui.app` and pulls rich in.
"""

from .snapshot import SnapshotClient, SnapshotError, SnapshotPoller
from .tabs import DEFAULT_TAB, TAB_IDS, TAB_LABELS, TABS, label_for, next_tab, prev_tab

__all__ = [
    "DEFAULT_TAB",
    "TABS",
    "TAB_IDS",
    "TAB_LABELS",
    "SnapshotClient",
    "SnapshotError",
    "SnapshotPoller",
    "label_for",
    "next_tab",
    "prev_tab",
]
