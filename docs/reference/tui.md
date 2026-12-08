# tui

The terminal dashboard. [The dashboard](../../README.md#the-dashboard) explains the browser and terminal views together.

```python
import tui
```

## DEFAULT_TAB

```python
DEFAULT_TAB = "overview"
```

The tab the terminal UI opens on. It matches the dashboard's landing tab.

[The dashboard](../../README.md#the-dashboard)

## TABS

```python
TABS = ...
```

The tab registry, a tuple of `(tab id, label)` pairs in dashboard order. `tests/test_tui.py` pins it against the dashboard's own list, so the two cannot drift.

[The dashboard](../../README.md#the-dashboard)

## TAB_IDS

```python
TAB_IDS = ...
```

The tab ids alone, in dashboard order. `python -m tui --tab` accepts these.

[The dashboard](../../README.md#the-dashboard)

## TAB_LABELS

```python
TAB_LABELS = ...
```

A map from tab id to display label. A label may differ from the id, such as `dungeon` shown as Dungeons.

[The dashboard](../../README.md#the-dashboard)

## SnapshotClient

```python
class SnapshotClient:
```

Fetches the dashboard snapshot over plain HTTP from `/api/state`. It uses the standard library, so the snapshot layer imports without rich installed.

[The dashboard](../../README.md#the-dashboard)

## SnapshotError

```python
class SnapshotError(Exception):
```

A snapshot could not be fetched or was not a JSON object.

[The dashboard](../../README.md#the-dashboard)

## SnapshotPoller

```python
class SnapshotPoller:
```

Polls a client on an interval and keeps the last good snapshot, so a single failed fetch does not blank the screen.

[The dashboard](../../README.md#the-dashboard)

## label_for

```python
def label_for(tab):
```

Returns the display label for a tab id.

[The dashboard](../../README.md#the-dashboard)

## next_tab

```python
def next_tab(tab):
```

Returns the tab after `tab`, wrapping at the end.

[The dashboard](../../README.md#the-dashboard)

## prev_tab

```python
def prev_tab(tab):
```

Returns the tab before `tab`, wrapping at the start.

[The dashboard](../../README.md#the-dashboard)
