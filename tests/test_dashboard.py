"""Dashboard contract tests (no server needed).

Run from the repo root:  python tests/test_dashboard.py
Covers #207: the canonical dashboard.html (promoted from dashboard2.html
in the swap) keeps every tab/view pairing, every $("id") referenced in JS
exists in markup, the default landing is Overview, and the snapshot-server
markers the client depends on are present. Old dashboard.html retired with
the swap; its blocks were removed, not ported.
"""

import os
import re

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
# --- canonical dashboard contract (#207 swap of the #205 revamp) ---
html = open(os.path.join(ROOT, "dashboard.html"), encoding="utf-8").read()
tabs = re.findall(r'data-tab="([\w-]+)"', html)
views = re.findall(r'id="(view-[\w-]+)"', html)
assert tabs, "no tabs found"
for tab in tabs:
    assert f"view-{tab}" in views, f"tab {tab!r} has no view div"
ids = set(re.findall(r'id="([\w-]+)"', html))
used = set(re.findall(r'\$\("([\w-]+)"\)', html))
assert not (used - ids), f"JS references missing ids: {sorted(used - ids)}"
m = re.search(
    r'<div class="tab active" data-tab="([\w-]+)" role="tab"[^>]*tabindex="0"', html
)
assert m and m.group(1) == "overview", "default tab is not overview"
# Vendored chart lib referenced (served by the dashboard HTTP handler).
assert '<script src="/uplot.min.js">' in html, "uplot script tag missing"
# An inline icon stops the automatic /favicon.ico request (#2149).
icon = re.search(r'<link rel="icon" href="(data:image/svg\+xml,[^"]+)">', html)
assert icon, "inline favicon link missing"
assert "/favicon.ico" not in html, "dashboard still points at /favicon.ico"
# Design tokens: spacing/type scales + font + radius on top of legacy vars.
for tok in ("--sp-md", "--fs-md", "--font", "--r-md"):
    assert tok in html, f"token {tok} missing"
# #2397: one field row is four grid cells, not four stacked children of one.
assert re.search(
    r"\.cfgrow\s*\{[^}]*display:\s*contents", html
), "config rows do not span their grid row"
# Market/Dungeons/GM (2/4) and Agents/Quests/Crafting (3/4) are functional.
assert "revamp 2/4 (#206)" not in html, "market/dungeon/gm still placeholder"
assert "revamp 3/4 (#209)" not in html, "agents/quests/crafting still placeholder"
for wid in (
    "m-treasury",
    "orders",
    "tradeHistory",
    "m-priceHist",
    "buffs",
    "bosses",
    "dungeons",
    "gmlog",
    "gm-send-gold",
    "gm-action",
    "gm-players",
    "gm-rooms",
    "agents",
    "noAgents",
    "agentActivity",
    "q-active",
    "q-turnins",
    "questCatalog",
    "matSupply",
    "noSupply",
    "matOrders",
    "noMatOrders",
    "mt-tax",
    "mt-taxmin",
    "mt-taxeff",
    "mt-reserve",
    "mt-orders",
    "mt-bids",
    "mt-fills",
    "mt-ttl",
    "mt-slots",
    "mt-slotprice",
    "mt-slotsmax",
    "mt-cap",
    "mt-hist",
    "cb-playerDmg",
    "cb-compDmg",
    "deathLog",
    "noDeaths",
    "flow-gather",
    "flow-craft",
    "flow-take",
    "flow-buy",
    "flow-sell",
    "cfgFile",
    "cfgForm",
    "cfgPresets",
    "cfgSave",
    "cfgMsg",
    "cfgPath",
    "cfgRestart",
    "themeToggle",
    "arenaSeason",
    "arenaBrackets",
    "arenaNoBrackets",
    "arenaTournamentLegend",
    "arenaTournamentStandings",
    "arenaNoTournamentStandings",
    "arenaPastSeasons",
):
    assert f'id="{wid}"' in html, f"missing widget {wid}"
# Players tab split out of World (more tabs, less content each).
assert re.search(
    r'<div class="tab" data-tab="players" role="tab"[^>]*>Players</div>', html
)
assert re.search(r'<div id="view-players" class="tabview" role="tabpanel"[^>]*>', html)
# North-up map: compass deltas put north exits above their source.
assert "north: [0, -1]" in html and "south: [0, 1]" in html
# No forced horizontal scroll: the 720px canvas floor is gone.
assert "min-width: 720px" not in html
# Tiles hold still: reserved widths + tabular numerals.
assert "tabular-nums" in html and "min-height: 120px" in html
# Round 2 follow-ups: no hardcoded dark surfaces remain (GM black stripe
# was #gmlog's #0b0f13; the map canvas fill is token-read in JS now).
assert "background: #0b0f13" not in html
assert "background: var(--panel2)" in html
# Tiles can never overlap: the world fits its container width with tiles
# scaled down as cells narrow (round 3), and the layout returns world
# dims the canvas sizes itself from.
assert "worldW, worldH" in html and "tileW, tileH" in html
# Charts: empty states render axes (no values.length early-out), themed
# palette keys at every call site, refit helper + tab-switch hook.
assert "!values.length" not in html and "history.length < 2" not in html
assert "hist.length >= 2" not in html
for key in ('"blue"', '"purple"', '"amber"'):
    assert key in html, f"palette key {key} missing"
assert "requestAnimationFrame(resizeCharts)" in html
# Containment: grid blowout kill, table scroll regions, capped roster,
# block canvas in trends.
for tok in (".grid > * { min-width: 0; }", ".tscroll.cap", ".trend canvas"):
    assert tok in html, f"containment {tok} missing"
# Quest turn-in feed + recipe browser widgets present.
for wid in ("questFeed", "recipeSearch", "recipeRows", "noRecipes"):
    assert f'id="{wid}"' in html, f"missing widget {wid}"
# Round 3: uPlot layers are absolutely positioned (the stacked-layers +
# overflow clip blanked every chart); the world fits its container with
# scaled tiles instead of growing+scrolling.
assert ".trend .u-under" in html and "position: absolute" in html
assert "availW" in html and "tileW, tileH" in html
assert "TILE_W + TILE_GAP" not in html, "map still grows+scrolls"
# Crafting order: flow first, recipe browser last.
assert html.index("Recent flow") < html.index("Recipe browser")
# Indoor/outdoor legend + full shelter coverage in world.json.
assert "solid tile = indoor, dashed = outdoor" in html
# #424 wild rendering: its own axis on top of indoor/outdoor, ASCII corner
# tooth (no emoji anywhere in this file), plus the legend entry.
for tok in (
    "red wash + W = wild",
    'WILD_MARK = "W"',
    "if (room.wild)",
    'wild = cssVar("--bad"',
):
    assert tok in html, f"wild render token {tok} missing"
assert chr(0x25B2) not in html, "non-ASCII wild marker in dashboard"
# Spawn-border fix: outdoor-home tile carries accent AND dash.
assert "ctx.setLineDash(outdoor ? [5, 4] : []);" in html
import json as _json  # noqa: E402
import os as _os  # noqa: E402

_world = _json.load(
    open(_os.path.join(_os.path.dirname(__file__), "..", "src", "world.json"))
)
assert (
    len(_world["rooms"]) == 43
)  # 32 map rooms + guild_hall + 6 wilds (#336) + 4 wild-interior chain rooms (#423)
assert all(isinstance(r.get("shelter"), bool) for r in _world["rooms"].values())
# Settled-price panel renamed to plain words.
assert "Price per completed sale" in html
assert "Settled-price history" not in html
# Split-lane live feel: SSE stream + shared row helper + start_ts ticker.
for tok in (
    "EventSource",
    "/api/activity/stream",
    "activityRow",
    "actMaxSeq",
    "start_ts",
    "startTs",
):
    assert tok in html, f"split-lane token {tok} missing"
# /OC robustness: guarded scores/servers/cmdClass, seq sort, empty states.
assert ".score.toFixed" not in html, "unguarded toFixed survives"
assert "s.server.players_online" not in html, "unguarded s.server survives"
assert '"cmd-"' in html and "function cmdClass" in html
assert "a.seq ?? -1" in html and "localeCompare" in html
assert "No scores recorded yet." in html
# Server lane: seq field, fan-out registry, SSE route, start timestamp.
_srv = open(_os.path.join(_os.path.dirname(__file__), "..", "src", "server.py")).read()
for tok in (
    '"seq": activity_seq',
    "activity_subscribers",
    "text/event-stream",
    '"start_ts": START_TIME',
):
    assert tok in _srv, f"server: split-lane token {tok} missing"
# Shelter veto: market is outdoor.
assert _world["rooms"]["market"]["shelter"] is False
# Quest panel states the full turn-in chain, not just the brief.
assert "turn-in:" in html and "hand it over" in html
# Chart readouts: always-visible current value per graph.
for wid in (
    "ovPlayersVal",
    "ovScoreVal",
    "ovVolumeVal",
    "histPlayersVal",
    "histScoreVal",
    "m-priceHistVal",
):
    assert f'id="{wid}"' in html, f"missing readout {wid}"
assert ".trendval" in html and "setTrendVal" in html
# Sort rule: every data table sortable + div-list controls present.
for tid in (
    "perf",
    "agents",
    "orders",
    "tradeHistory",
    "bosses",
    "matSupply",
    "matOrders",
    "questCatalog",
    "recipeRows",
    "steamOrders",
):
    assert f'data-sort="{tid}"' in html, f"table {tid} not sortable"
for wid in ("questFeedSort", "agentActivitySort", "activitySort", "dungeonSort"):
    assert f'id="{wid}"' in html, f"missing sort control {wid}"
assert "function sortRows" in html and "bindSortTables()" in html
# Recipe spec: ingredients column last, sortable result/tier/category.
ri = html.index('data-sort="recipeRows"')
assert ri < html.index("<th>tier</th>") < html.index("<th>category</th>")
assert html.index("<th>category</th>") < html.index("<th>ingredients</th>")
# Steam-market panel: picker, range, stats, ladder, orders, median/volume.
for wid in (
    "steamItem",
    "steamRange",
    "st-lowask",
    "st-med",
    "st-vol",
    "st-chart",
    "st-ladder",
    "st-ladderHead",
    "steamOrders",
    "noSteamOrders",
):
    assert f'id="{wid}"' in html, f"missing steam widget {wid}"
assert "uPlot.paths.bars" in html and "Item market" in html
# Hover readouts: cursor + setCursor hook + timestamps on every chart.
assert html.count("setCursor") >= 2, "hover hooks missing"
assert "fmtTs" in html and ".u-cursor-x" in html
# Theme micro-fix: toggle invalidates the map key AND repaints at once.
assert 'lastMapKey = "";' in html
i = html.index('$("themeToggle").addEventListener')
assert "renderAll(lastState)" in html[i : i + 1200], "toggle does not repaint at once"
assert "drag: {x: false, y: false}" in html
assert 'id="st-tip"' in html
# Commissions board: Quests-adjacent sortable panel + snapshot key.
for wid in ("commissions", "noCommissions"):
    assert f'id="{wid}"' in html, f"missing commissions widget {wid}"
assert 'data-sort="commissions"' in html
assert "renderCommissions" in html
assert "<th>posted</th>" in html and "fmtAge" in html
assert "<th>progress</th>" in html, "progress column missing"
assert "progFrac" in html and "hpbar" in html, "progress bar wiring missing"
for tok in (
    '"commissions": _commission_snapshot()',
    "def _commission_snapshot",
    '"created_ts": c.get("created_ts", 0)',
    '"progress": _commission_progress(c)',
    "def _commission_progress",
):
    assert tok in _srv, f"server: commissions token {tok} missing"
# PERF pass: guarded DOM writes, chart/map repaint skips, activity cap,
# throttled poll loop with hidden-tab slowdown.
assert "setInterval(tick" not in html, "1s setInterval loop still present"
for tok in (
    "function setHTML",
    "lastMapKey",
    "_dataKey",
    "slice(-80)",
    "visibilitychange",
    "schedulePoll",
    "10000 : 2000",
):
    assert tok in html, f"perf token {tok} missing"
# Trends moved to uPlot: no canvas line-chart helper may remain.
assert "drawLineChart" not in html, "legacy canvas charts still present"
# #211 regression pin: sections must receive the snapshot (render(s)).
assert re.search(r"try \{\s*render\(s\);", html), "renderAll drops s"
print("DASHBOARD_OK")

# --- renderMarket tolerates partial snapshots (#246) ---
rm = re.search(r"function renderMarket\(m\) \{(.*?)\n\}\n", html, re.DOTALL)
assert rm, "renderMarket not found"
body = rm.group(1)
assert "m.treasury ?? 0" in body or "treasury ?? 0" in body, "treasury default missing"
assert "m.collected_lifetime ?? 0" in body or "collected_lifetime ?? 0" in body
assert "m.trade_count ?? 0" in body or "trade_count ?? 0" in body
assert "m.orders || []" in body or "orders || []" in body
print("MARKET_DEFAULTS_OK")

# --- GM console follows the page origin, not hardcoded loopback (#236) ---
gm = re.search(r"function gmOpen\(\) \{(.*?)\n\}\n", html, re.DOTALL)
assert gm, "gmOpen not found"
assert "location.hostname" in gm.group(1), "gmOpen ignores page origin"
assert "ws://127.0.0.1" not in gm.group(1), "gmOpen still hardcodes loopback"
print("GM_ORIGIN_OK")

# --- GM-tab treasury live binding (V5 follow-up): the GM readout must
# refresh on snapshot ticks while the GM tab is active, and on GM ack ---
rt = re.search(r"function renderTreasury\(m\) \{(.*?)\n\}\n", html, re.DOTALL)
assert rt, "renderTreasury not found"
rtb = rt.group(1)
assert "m.treasury ?? 0" in rtb, "treasury default missing"
assert '"g-treasury"' in rtb, "g-treasury write missing"
assert "updateGMCosts" in rtb, "cost labels not refreshed"
gmsec = re.search(r"gm: \[(.*?)\n  \],", html, re.DOTALL)
assert gmsec and "renderTreasury" in gmsec.group(1), "gm tab has no treasury section"
assert re.search(
    r"onmessage[\s\S]{0,400}?tick\(\)", gm.group(1)
), "GM ack does not pull a fresh tick"
print("TREASURY_LIVE_OK")

# --- bughunt milestone: issue #376 (8 fixes + dungeon_clears) ---
# 1. renderActivity resync must not move the SSE cursor backward.
ra = re.search(r"function renderActivity\(activity\) \{(.*?)\n\}", html, re.DOTALL)
assert ra, "renderActivity not found"
assert "Math.max(actMaxSeq, mx)" in ra.group(1), "SSE cursor can move backward"
print("ACT_CURSOR_OK")

# 2. renderRooms guards partial room rows like renderRoomDrawer does.
rr = re.search(r"function renderRooms\(rooms\) \{(.*?)\n\}", html, re.DOTALL)
assert rr, "renderRooms not found"
rrb = rr.group(1)
assert "(r.players || [])" in rrb, "renderRooms players unguarded"
assert "(r.npcs || [])" in rrb, "renderRooms npcs unguarded"
assert "(r.items || [])" in rrb, "renderRooms items unguarded"
print("ROOMS_GUARD_OK")

# 3. cmdClass sanitizes the server token before class concatenation.
cc = re.search(r"function cmdClass\(cmd\) \{(.*?)\}", html, re.DOTALL)
assert cc, "cmdClass not found"
assert "A-Za-z0-9" in cc.group(1), "cmdClass does not sanitize"
print("CMDCLASS_OK")

# 4. gmOpen tolerates snapshots without a server block.
assert "(lastState.server || {}).gm_port" in gm.group(
    1
), "gmOpen crashes without server"
print("GM_PORT_OK")

# 5. renderRoomDrawer must not stack duplicate roomClose listeners.
rd = re.search(r"function renderRoomDrawer\(byId\) \{(.*?)\n\}\n", html, re.DOTALL)
assert rd, "renderRoomDrawer not found"
assert 'addEventListener("click"' not in rd.group(1), "roomClose listener stacks"
assert ".onclick" in rd.group(1) or "onclick=" in html, "roomClose has no single bind"
print("DRAWER_LISTENER_OK")

# 6. m-priceHist charts time order, independent of the table's display sort.
assert "history.slice().reverse()" not in html, "price chart follows table sort"
assert re.search(
    r"\(m\.history \|\| \[\]\)\.slice\(\)\.sort", html
), "price chart not chronological"
print("PRICE_ASC_OK")

# 7. resizeCharts reuses per-chart creation height (st-chart is 110).
assert "u._h" in html, "per-chart height missing"
rs = re.search(r"function resizeCharts\(\) \{(.*?)\n\}", html, re.DOTALL)
assert rs, "resizeCharts not found"
assert "height: 80" not in rs.group(1), "resizeCharts still forces 80"
assert "u._h || 80" in rs.group(1), "resizeCharts ignores creation height"
assert "u._h = H" in html, "st-chart height not stored"
print("CHART_HEIGHT_OK")

# 8. tick() generations stop overlapping fetches resolving out of order.
tk = re.search(r"async function tick\(\) \{(.*?)\n\}\n", html, re.DOTALL)
assert tk, "tick not found"
tkb = tk.group(1)
assert "tickGen" in tkb, "tick generation counter missing"
assert "gen !== tickGen" in tkb, "stale tick not dropped"
print("TICK_GEN_OK")

# Dungeon clears addendum: the four snapshot numbers are surfaced text-only.
for wid in ("dc-solo", "dc-group", "dc-solo-max", "dc-group-max"):
    assert f'id="{wid}"' in html, f"missing clears widget {wid}"
assert "function renderDungeonClears" in html, "renderDungeonClears missing"
assert "dungeon_clears" in html, "dungeon_clears not consumed"
dc = re.search(r"function renderDungeonClears\(c\) \{(.*?)\n\}", html, re.DOTALL)
assert dc, "renderDungeonClears not found"
assert ".textContent" in dc.group(1), "clears not text-only"
assert "innerHTML" not in dc.group(1), "clears risk layout shift"
print("CLEARS_OK")

# --- History rings (#333): craft + commission activity tables ---
for wid in (
    "craftHistory",
    "noCraftHistory",
    "craftHistoryCount",
    "commHistory",
    "noCommHistory",
    "commHistoryCount",
):
    assert f'id="{wid}"' in html, f"missing history widget {wid}"
assert 'data-sort="craftHistory"' in html
assert 'data-sort="commHistory"' in html
for fn in ("renderCraftHistory", "renderCommHistory"):
    assert f"function {fn}" in html, f"{fn} missing"
    body = re.search(rf"function {fn}\(.*?\) \{{(.*?)\n\}}", html, re.DOTALL)
    assert body, f"{fn} not found"
    assert ".textContent" in body.group(1), f"{fn} shows no numbers"
ch = re.search(r"craft_history", html)
assert ch, "craft_history not consumed"
assert "commission_history" in html, "commission_history not consumed"
assert "refund" in html and "forfeit" in html, "cancel economics not rendered"
for tok in (
    '"craft_history": list(craft_feed)',
    '"commission_history": list(comm_feed)',
    "craft_feed_seq",
    "comm_feed_seq",
):
    assert tok in _srv, f"server: history token {tok} missing"
print("HISTORY_TABLES_OK")

# --- Runs tab (#65): compare a finished run against the one still going ---
assert re.search(r'<div class="tab" data-tab="runs" role="tab"[^>]*>Runs</div>', html)
assert re.search(r'<div id="view-runs" class="tabview" role="tabpanel"[^>]*>', html)
for tid in ("runsTable", "runCmpTable"):
    assert f'data-sort="{tid}"' in html, f"table {tid} not sortable"
for wid in (
    "runsCount",
    "runsMetric",
    "runsBest",
    "runsTotal",
    "runsSelCount",
    "runsRunning",
    "runsHead",
    "runsBody",
    "noRuns",
    "runsCmpNote",
    "runsCmpMetric",
    "runCmpVal",
    "runCmp",
    "runCmpLegend",
    "runCmpHead",
    "runCmpBody",
    "noRunCmp",
):
    assert f'id="{wid}"' in html, f"missing runs widget {wid}"
assert 'runs: [["runs", s => renderRuns(s)]]' in html, "runs tab has no section"
for fn in (
    "renderRuns",
    "loadRuns",
    "scheduleRunsPoll",
    "compareChart",
    "markSorted",
    "specHead",
    "specRow",
    "bestRunNote",
):
    assert f"function {fn}" in html, f"{fn} missing"
assert 'fetch("/api/runs"' in html, "runs tab does not read /api/runs"
for tok in ("def _runs_payload", '"/api/runs"', "runlog.runs_payload"):
    assert tok in _srv, f"server: runs token {tok} missing"
# One column spec drives the header AND the sort keys: a header/key list that
# drifted apart would sort by the wrong field with no error. The runs table
# sorts by runCols (identity + per-kind metrics), not the identity-only base.
assert "runCols.map(c => c.key)" in html and "RUN_CMP_COLS.map(c => c.key)" in html
assert (
    'sortRows("runsTable"' in html and 'sortRows("runCmpTable"' in html
), "runs tables sort on a key bindSortTables never writes"
# The static pre-render must be the first bindSortTables() call, or the initial
# header walk sees an empty row and the table is never sortable.
assert re.search(
    r'specHead\(RUN_COLS\)\);\s*\nsetHTML\("runCmpHead".*?\nbindSortTables\(\);',
    html,
    re.DOTALL,
), "runs headers built after the sorter binds"
# The client cap is a duplicate of runlog.MAX_RUN_IDS on purpose (the page
# cannot import it), so it is asserted against the server value instead of a
# second hardcoded literal.
with open(os.path.join(ROOT, "ml", "runlog.py"), encoding="utf-8") as _rl_fh:
    RL_MAX_RUN_IDS = int(
        re.search(r"^MAX_RUN_IDS = (\d+)", _rl_fh.read(), re.MULTILINE).group(1)
    )


def _runs_section(h, marker):
    """Body of the runlog/dashboard function whose name starts with marker."""
    m = re.search(r"function " + marker + r"\w*\([^)]*\) \{(.*?)\n\}", h, re.DOTALL)
    assert m, f"{marker} not found"
    return m.group(1)


# Per-trainer columns: a fixed score/steps/score_hr list read "-" for every
# botfarm and soak run, and the header could not be rebuilt per kind.
assert "runTableCols" in html and "kind_fields" in html
assert (
    "runsData.root_name" in html and "runsData.root " not in html
), "runs payload path leak"
# A second poll must not attach a second click handler to a rebuilt <th>.
assert "dataset.sortBound" in html
# The server caps a request at MAX_RUN_IDS; a client that allowed more would
# show a checked box the payload has no series for.
assert "MAX_RUN_IDS" in html and f"MAX_RUN_IDS = {RL_MAX_RUN_IDS}" in html
# bestRunNote lands in textContent, so esc() would print its entities.
assert not re.search(
    r"esc\(", _runs_section(html, "bestRunNote")
), "bestRunNote escapes into textContent"
# The verdict ranks on a metric the owner picks, with direction from the
# server -- never a hardcoded assumption that score is what matters.
assert 'runsMetric = "score"' in html and "higher_is_better" in html
assert "dirFor(runsMetric) !== false" in html
# Selection is delegated: renderRuns rewrites the tbody on every poll, so a
# per-row listener would be re-attached (and stack) each time.
rr2 = re.search(r"function renderRuns\(s\) \{(.*?)\n\}\n", html, re.DOTALL)
assert rr2, "renderRuns not found"
assert "addEventListener" not in rr2.group(1), "renderRuns rebinds listeners"
assert '$("runsBody").addEventListener("change"' in html
# The catalog outlives the snapshot, so it polls only while its tab is up.
sp = re.search(r"function scheduleRunsPoll\(\) \{(.*?)\n\}\n", html, re.DOTALL)
assert sp and 'if (activeTab !== "runs") return;' in sp.group(1), "runs polls off-tab"
assert re.search(
    r'activeTab === "runs"\) \{\s*(?://[^\n]*\n\s*)*loadRuns\(\);', html
), "switching to Runs does not load"
# One dropped poll keeps the last good payload instead of blanking the table.
assert "runsError = String(e.message || e)" in html and "let runsData = null" in html
# Multi-series chart reuses the themed palette instead of hardcoding colors.
assert "seriesColor(i)" in html and "series:" in html

# --- Comparison x axis is time/steps, not the sample index (#429) ---------
# Runs that sampled at different cadences put their nth sample at the same x
# under an index axis, so the chart compared unequal amounts of training.
cc = _runs_section(html, "compareChart")
cx = _runs_section(html, "cmpXGrid")
ca = _runs_section(html, "cmpAxisValues")
assert 'id="runsCmpAxis"' in html and "runsCmpAxis" in html, "no x-axis picker"
assert '["time", "steps"].map(a' in html, "axis options not built"
# The axis has to come from the recorded x values, not a re-generated index.
assert "Array.from({length: n}, (_, i) => i)" not in cc.replace(
    "Array.from({length: n}, (_, i) => i))\n", ""
), "compareChart still plots a sample index"
assert "cmpXGrid(xsList)" in cc and "const data = [grid]" in cc, "x grid unused"
assert "byX.has(x) ? byX.get(x) : null" in cc, "series values not placed on their own x"
# #428 stands: a slot a run never recorded is a gap, never an invented value.
assert "byX.set(x, s[j])" in cc and cc.count("null") >= 2
assert 'scales: {x: {time: mode === "time"}}' in cc, "time axis not honoured"
# The scale's time flag is creation-time config, so switching axes rebuilds.
assert "u._axisMode !== mode" in cc and "u._axisMode = mode" in cc
assert "u._dataKey === dataKey" in cc and 'mode + "::" + grid.join' in cc
# Steps only offered when a run actually logs them; no timestamp falls back to
# the index rather than pretending a timeline exists.
assert 'mode === "steps" ? "steps" : "_ts"' in ca, "axis values not read from steps/_ts"
assert "pickSample(x, key)" in ca and "numOrNull" in ca, "axis values not numeric"
assert (
    "const axisAvail = { time: anyTs, steps: anySteps };" in html
), "axis availability map missing"
assert 'axisAvail[a] ? "" : " disabled"' in html, "axis offered with no data"
# select.options is an HTMLOptionsCollection; the headless smoke test drives
# this page through a DOM stub that has none, so touching it throws there.
assert (
    "axisSel.options" not in html
), "select.options must not be touched (absent from the smoke DOM stub)"
assert 'axisMode = wantsSteps ? "steps" : (anyTs ? "time" : "sample")' in html
assert 'runsCmpAxis === "steps" && anySteps' in html
# Hover names the x the value was recorded at, not a position in the array.
assert "const xs = (uu.data || [])[0] || [];" in cc
assert "_times" not in cc, "hover still reads the old per-series times array"
# Axis choice is a select like every other picker, bound by the shared handler.
assert '"runsMetric", "runsCmpMetric", "runsCmpAxis"' in html
assert "else runsCmpAxis = e.target.value" in html
print("RUNS_XAXIS_OK")

# --- config editor (#63) --------------------------------------------------
# The read-only viewer is gone: the tab now edits both config files.
assert "Config (read-only)" not in html, "read-only config viewer still present"
assert "Full editing lands with the config editor" not in html
assert 'fetch("/api/config"' in html, "config tab does not read /api/config"
assert "cfgForm" in html and "cfgSave" in html and "cfgFile" in html
# The editor's draft must survive a snapshot poll, so it is not wired into the
# per-tick section table; it loads on tab entry instead.
ts = re.search(r"const TAB_SECTIONS = \{(.*?)\n\};", html, re.DOTALL)
assert ts, "TAB_SECTIONS not found"
assert "config: []" in ts.group(1), "config still renders per tick"
assert re.search(
    r'activeTab === "config"\) loadConfig\(\);', html
), "switching to Config does not load"
# Writes go through POST; a GET-only dashboard could never save.
assert 'method: "POST"' in html and 'Content-Type": "application/json"' in html
# The server's loopback verdict gates the form: off-box viewers get every field
# with the inputs disabled rather than a form that fails on submit.
ce = _runs_section(html, "renderConfigEditor")
assert "cfgData.editable" in ce, "editor ignores the server's editable verdict"
assert "disabled" in ce, "editor never disables inputs"
# Delegated, like every other re-rendered surface: per-row binding would stack
# duplicate handlers on every load.
cf = re.search(r"function renderConfigEditor\(\) \{(.*?)\n\}\n", html, re.DOTALL)
assert cf and "addEventListener" not in cf.group(1), "editor rebinds listeners"
assert "data-cfgkey" in html and "data-cfgreset" in html and "data-cfgpreset" in html
assert 'document.addEventListener("input"' in html
# Presets stage into the form; nothing is written until Save.
ap = _runs_section(html, "applyConfigPreset")
assert "cfgDraft[" in ap and "saveConfig" not in ap, "preset writes instead of staging"
sv = re.search(r"async function saveConfig\(\) \{(.*?)\n\}\n", html, re.DOTALL)
assert sv and "cfgData.editable" in sv.group(1), "save ignores the editable verdict"
# Tooltips: every field carries its help text, from the server schema.
assert 'title="${esc(field.help)}"' in html
# An overlay inherits values from the file it layers on; the row names that
# source instead of calling every absent value a code default.
assert 'field.source === "base"' in html, "inherited config values unlabelled"
assert '<span class="tag">inherited</span>' in html
assert "inherited from base" in html
# Restart, not live-apply: both loaders read these files at startup.
assert "restart" in html.lower() and "Restart" in html
print("CONFIG_EDITOR_OK")

# --- one-click training (#64, control plane for #177) ---------------------
# The Start Training panel lives in the Agents tab; it posts field VALUES and
# the server builds argv, so the page never assembles a command line.
for wid in (
    "trainState",
    "trainAbout",
    "trainPresets",
    "trainForm",
    "trainCheckpoints",
    "trainMsg",
    "trainStart",
    "trainStop",
    "trainStatus",
):
    assert f'id="{wid}"' in html, f"missing training widget {wid}"
# Four endpoints: two LAN reads, two loopback writes.
for tok in (
    'fetch("/api/trainers"',
    'fetch("/api/train/status"',
    'fetch("/api/train/start"',
    'fetch("/api/train/stop"',
):
    assert tok in html, f"training endpoint {tok} unused"
assert 'method: "POST"' in html and "JSON.stringify(trainValues())" in html
# The server's editable verdict gates the buttons, like the config editor:
# off-box viewers see the form but cannot launch.
tr = _runs_section(html, "renderTrainStatus")
assert (
    "trainData.editable" in tr and ".disabled" in tr
), "training ignores the editable verdict"
rf = _runs_section(html, "renderTrainForm")
assert (
    "trainData.editable" in rf and "disabled" in rf
), "training presets ignore the editable verdict"
# Presets stage values into the form; nothing launches until Start is pressed.
ap = _runs_section(html, "applyTrainPreset")
assert (
    "el.value" in ap and 'fetch("/api/train/start"' not in ap
), "training preset launches instead of staging"
# Delegated listeners, like every other re-rendered surface: per-row binding
# would stack a handler on every status poll.
for fn in ("renderTrainForm", "renderTrainStatus"):
    fb = re.search(rf"function {fn}\(.*?\) \{{(.*?)\n\}}", html, re.DOTALL)
    assert fb and "addEventListener" not in fb.group(1), f"{fn} rebinds listeners"
assert 'document.addEventListener("click"' in html and "data-trainpreset" in html
# The options fetch is lazy and the status poll stops off-tab.
assert re.search(
    r'activeTab === "agents"\) \{\s*(?://[^\n]*\n\s*)*if \(!trainData\) loadTrainers\(\);',
    html,
), "switching to Agents does not load training options"
sp = re.search(r"function scheduleTrainPoll\(\) \{(.*?)\n\}", html, re.DOTALL)
assert sp and 'if (activeTab !== "agents") return;' in sp.group(
    1
), "training polls off-tab"
# Server side: start/stop ride the same loopback + content-type gate.
for tok in (
    '"/api/train/start"',
    '"/api/train/stop"',
    '"/api/train/status"',
    '"/api/trainers"',
    "_train_start",
    "_train_stop",
    "_trainers_payload",
    "_train_payload",
    "launching = path",
):
    assert tok in _srv, f"server: training token {tok} missing"
# (status, payload) is the helper convention; _send_json takes (payload,
# status). Unpacking with * flipped the two and every reply 500'd at
# send_response(dict). Live-proof caught it, so pin the unpack here too.
assert (
    "_send_json(*_train" not in _srv
), "training reply must not splat (status, payload)"
for tok in ("status, result = _train_start", "status, result = _train_stop"):
    assert tok in _srv, f"server: training dispatch {tok!r} missing"
print("TRAINING_PANEL_OK")

# --- drop-in plugins (#177): same control-plane shape as training ----------
assert re.search(
    r'<div class="tab" data-tab="plugins" role="tab"[^>]*>Plugins</div>', html
)
assert re.search(r'<div id="view-plugins" class="tabview" role="tabpanel"[^>]*>', html)
for wid in (
    "pluginDir",
    "pluginAbout",
    "pluginList",
    "pluginRejected",
    "pluginHelp",
    "pluginForm",
    "pluginMsg",
    "agentState",
    "agentStatus",
    "agentStart",
    "agentStop",
):
    assert f'id="{wid}"' in html, f"missing plugin widget {wid}"
for tok in (
    'fetch("/api/plugins"',
    'fetch("/api/agents/status"',
    'fetch("/api/agents/start"',
    'fetch("/api/agents/stop"',
):
    assert tok in html, f"plugins endpoint {tok} unused"
assert "JSON.stringify({" in html and "plugin: pluginSelected" in html
# The form comes from config_schema, not a hardcoded field list: every type
# the admission layer can emit has a rendering branch.
for fn in ("pluginFieldRow", "pluginRunRow", "renderPluginForm", "renderAgentStatus"):
    assert f"function {fn}" in html, f"{fn} missing"
pf = _runs_section(html, "pluginFieldRow")
for typ in ('"bool"', '"int"', '"float"'):
    assert f"type === {typ}" in pf, f"{typ} schema type not rendered"
assert "data-pluginkey" in html and "data-runkey" in html
# The server's editable verdict gates selection and both buttons, off-box
# viewers keep the inventory read-only.
for fn in ("renderPluginForm", "renderAgentStatus"):
    fb = re.search(rf"function {fn}\(.*?\) \{{(.*?)\n\}}", html, re.DOTALL)
    assert fb and "pluginData.editable" in fb.group(1), f"{fn} ignores editable"
    assert fb and "addEventListener" not in fb.group(1), f"{fn} rebinds listeners"
assert 'document.addEventListener("click"' in html and "data-plugin-select" in html
# Admission and launch are lazy: the inventory is fetched on tab entry, and
# the status poll stops when the tab is hidden.
assert re.search(
    r'activeTab === "plugins"\) \{\s*(?://[^\n]*\n\s*)*if \(!pluginData\) loadPlugins\(\);',
    html,
), "switching to Plugins does not load the inventory"
sp = re.search(r"function schedulePluginPoll\(\) \{(.*?)\n\}", html, re.DOTALL)
assert sp and 'if (activeTab !== "plugins") return;' in sp.group(
    1
), "plugins polls off-tab"
# Server side: the read stays LAN-visible, the writes ride the loopback gate.
for tok in (
    '"/api/plugins"',
    '"/api/agents/start"',
    '"/api/agents/stop"',
    '"/api/agents/status"',
    "agent launches are loopback-only",
    "_plugins_payload",
    "_agents_start",
    "_agents_stop",
    "_agent_payload",
    "_agent_slot",
    'agents = path in ("/api/agents/start", "/api/agents/stop")',
):
    assert tok in _srv, f"server: plugins token {tok} missing"
assert "_send_json(*_agent" not in _srv, "agent reply must not splat (status, payload)"
for tok in ("status, result = _agents_start", "status, result = _agents_stop"):
    assert tok in _srv, f"server: plugins dispatch {tok!r} missing"
# Starting goes through admission: the server never trusts a client-supplied
# plugin name that load_plugins did not admit.
assert "plugin {name!r} is not admitted" in _srv
assert "--slot" in _srv and "_agent_slot(name, config)" in _srv
print("PLUGINS_PANEL_OK")

# --- player combat status (#13): identical data on the roster and tracker ---
perf = re.search(r"function renderPerf\(players\) \{(.*?)\n\}", html, re.DOTALL)
assert perf, "renderPerf missing"
assert "p.ammo" in perf.group(1) and "p.buffs" in perf.group(1)
assert "esc(ammo)" in perf.group(1) and "esc(buffs)" in perf.group(1)
tracker = re.search(r"function renderTracker\(players\) \{(.*?)\n\}", html, re.DOTALL)
assert tracker, "renderTracker missing"
assert "p.ammo" in tracker.group(1) and "p.buffs" in tracker.group(1)
assert "<th>ammo</th><th>buffs</th>" in html
print("PLAYER_STATUS_RENDER_OK")

# --- dashboard perf polish (#131): CSS containment, skeleton, dev metrics ---
# The Worker/msgpack half of #131 is a documented no-op: the page fetches JSON
# via res.json(), so there is no binary decode to move off the main thread.
for tok in (
    "contain: layout style paint",
    "table-layout: fixed",
    "text-overflow: ellipsis",
    "content-visibility: auto",
    "contain-intrinsic-size",
    "@keyframes sk-shimmer",
    "body.dev-on .dev-only",
):
    assert tok in html, f"perf CSS token {tok} missing"
# Skeleton is fixed-height and shimmers only while the first fetch is in flight.
assert 'id="skeleton"' in html and 'class="skeleton"' in html
assert "setSkeleton(true)" in html and "setSkeleton(false)" in html
# Dev badges live in the header, outside the pinned tab views, with new ids.
for wid in ("devFps", "devRender", "devMem"):
    assert f'id="{wid}"' in html, f"missing dev badge {wid}"
    assert f'$("{wid}")' in html, f"dev badge {wid} never written"
# Every host API the smoke DOM lacks must be guarded; no querySelector.
for fn in ("devMode", "devNow", "devFrame", "setSkeleton", "updateDevBadges"):
    assert f"function {fn}" in html, f"perf helper {fn} missing"
assert "[?&]dev=1(?:&|$)" in html, "dev overlay not gated by ?dev=1"
for tok in (
    'typeof location !== "undefined"',
    'typeof performance !== "undefined"',
    'typeof requestAnimationFrame === "function"',
    "performance.memory",
):
    assert tok in html, f"unguarded or missing host API: {tok}"
# The new helpers use $() only; the rest of the page may use querySelector.
_helper_block = html[html.index("function devMode") : html.index("let tickGen = 0;")]
assert "querySelector" not in _helper_block
assert "setInterval(updateDevBadges, 1000)" in html
# The overlay is opt-in: a normal (?dev absent) page never declares dev-on.
assert 'document.body.classList.add("dev-on")' in html
assert "new Worker" not in html and "msgpack" not in html
print("PERF_PANEL_OK")

# --- #755 accessibility: keyboard tabs, visible focus, text state, narrow forms ---
# The tabs are divs, so an explicit role and a roving tabindex put them in the
# tab order; a click-only handler left keyboard users with no way to reach them.
assert '<div class="tabs" role="tablist">' in html, "tab bar has no tablist role"
_tabs = re.findall(r'<div class="tab(?: active)?" data-tab="[\w-]+"[^>]*>', html)
assert len(_tabs) == 14, f"expected 14 tabs, found {len(_tabs)}"
assert all('role="tab"' in t for t in _tabs), "a tab is missing role=tab"
assert (
    sum('tabindex="0"' in t for t in _tabs) == 1
), "exactly one tab is in the tab order"
assert (
    sum('tabindex="-1"' in t for t in _tabs) == 13
), "inactive tabs must be out of the tab order"
_tab_meta = re.findall(
    r'data-tab="([\w-]+)"[^>]*id="tab-([\w-]+)"[^>]*aria-selected="(true|false)"'
    r'[^>]*aria-controls="view-([\w-]+)"',
    html,
)
assert len(_tab_meta) == 14, "tabs lack id/aria-selected/aria-controls"
for _name, _id, _selected, _panel in _tab_meta:
    assert _name == _id == _panel, f"tab ARIA linkage drifted for {_name}"
assert [m[2] for m in _tab_meta].count("true") == 1, "exactly one tab is selected"
_panels = re.findall(
    r'<div id="view-([\w-]+)" class="tabview(?: active)?"'
    r' role="tabpanel" aria-labelledby="tab-([\w-]+)">',
    html,
)
assert len(_panels) == 14, "views lack role=tabpanel/aria-labelledby"
for _name, _label in _panels:
    assert _name == _label, f"panel ARIA linkage drifted for {_name}"
_kd = re.search(
    r'tab\.addEventListener\("keydown", e => \{(.*?)\n  \}\);', html, re.DOTALL
)
assert _kd, "tabs have no keydown handler"
for _key in ("ArrowRight", "ArrowLeft", "Home", "End"):
    assert f'e.key === "{_key}"' in _kd.group(1), f"tab keydown ignores {_key}"
assert "e.preventDefault()" in _kd.group(1), "tab keydown does not cancel scrolling"
assert "next.click()" in _kd.group(1) and "next.focus()" in _kd.group(1)
_click = re.search(r'tab\.addEventListener\("click",.*?\n  \}\);', html, re.DOTALL)
assert _click, "tabs have no click handler"
assert 't.setAttribute("aria-selected", "false")' in _click.group(
    0
), "activation does not deselect other tabs"
assert 'tab.setAttribute("aria-selected", "true")' in _click.group(
    0
), "activated tab is not marked selected"
assert 't.setAttribute("tabindex", "-1")' in html, "activation does not clear tabindex"
assert (
    'tab.setAttribute("tabindex", "0")' in html
), "activated tab stays out of the tab order"
# The old :focus rule removed the outline, leaving colour as the only cue.
assert re.search(
    r":focus-visible[^{]*\{[^}]*outline: 2px solid var\(--accent\)"
    r"[^}]*outline-offset: 2px",
    html,
), "no visible :focus-visible outline"
# Both NPC render sites must spell out the dead state, not just tint it.
_dead = 'n.alive ? (n.max_hp ? ` (${n.hp}/${n.max_hp})` : "") : " (dead)"'
assert html.count(_dead) == 2, "dead-NPC text marker missing from a render site"
# The two fixed-column forms need a single-column layout on narrow screens.
assert (
    "@media (max-width: 700px) { .gmform, .cfgform { grid-template-columns: 1fr; } }"
    in html
), "narrow-screen form layout missing"
print("A11Y_OK")

# Issue 1072 requires the README ammo claim to match the dashboard render.
readme = open(os.path.join(os.path.dirname(ROOT), "README.md"), encoding="utf-8").read()
_old_ammo_claim = (
    "including zero counts, and the dashboard Players table and "
    "character tracker show the same view"
)
assert (
    _old_ammo_claim not in readme
), "README still claims the dashboard shows zero-count ammo"
assert (
    "`stats` lists every ammo variant, including variants with a zero count." in readme
), "README does not state that stats includes zero counts"
assert (
    "dashboard Players table and character tracker show only the variants a player carries"
    in readme
), "README does not state that the dashboard shows carried variants only"
assert (
    html.count(".filter(item => item.count > 0)") == 2
), "expected two carried-only ammo filters in the dashboard"
print("AMMO_DOCS_OK")

# --- #317 companion breeding: read-only depth and prolific-parent views ---
for wid in (
    "lin-breeds",
    "lin-maxdepth",
    "lin-parents",
    "lineageDepth",
    "noLineageDepth",
    "lineageParents",
    "noLineageParents",
):
    assert f'id="{wid}"' in html, f"missing lineage widget {wid}"
assert 'data-sort="lineageDepth"' in html
assert 'data-sort="lineageParents"' in html
assert "function renderCompanionLineage" in html
assert "s.companion_lineage || {}" in html
for tok in (
    '"companion_lineage": _companion_lineage_snapshot()',
    "def _companion_lineage_snapshot",
):
    assert tok in _srv, f"server: lineage token {tok} missing"
_lin = re.search(r"function renderCompanionLineage\(l\) \{(.*?)\n\}", html, re.DOTALL)
assert _lin, "renderCompanionLineage not found"
assert ".textContent" in _lin.group(1), "lineage stats not text-only"
assert "innerHTML" not in _lin.group(1), "lineage stats risk layout shift"
assert "esc(p.parent)" in _lin.group(1), "lineage parent not escaped"
print("LINEAGE_WIDGETS_OK")

print("ALL_DASHBOARD_OK")
