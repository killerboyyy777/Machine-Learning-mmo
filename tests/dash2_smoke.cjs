// Runtime smoke for the canonical dashboard.html (manual visual-proof
// tool, #209 revamp through the #207 swap which promoted dashboard2.html).
// (Kept filename: history. It tests dashboard.html now.)
//
// Executes the REAL inline script against DOM stubs with three snapshots
// (live-shaped, EMPTY {}, live-twice for change-guard idempotence) plus
// sort-flip, seq-sort, and the north-up GEO + tile OVERLAP proofs against
// real world.json exits. Any throw or failed assertion exits nonzero.
//
// Run from the repo root (requires node, no dependencies):
//     node tests/dash2_smoke.cjs
// CI runs this in the node-harness job (.github/workflows/tests.yml).
const fs = require("fs");
const vm = require("vm");
const path = require("path");

const ROOT = path.join(__dirname, "..", "src");
const html = fs.readFileSync(path.join(ROOT, "dashboard.html"), "utf8");
const realIds = new Set([...html.matchAll(/id="([\w-]+)"/g)].map(m => m[1]));

const PERF = { htmlWrites: 0, mapRepaints: 0, sized: 0 };
const intervalTimers = new Map();
let nextIntervalId = 1;
function makeEl(id) {
  return {
    _html: "", _text: "",
    set innerHTML(v) { this._html = String(v); PERF.htmlWrites++; },
    get innerHTML() { return this._html; },
    set textContent(v) { this._text = String(v); },
    get textContent() { return this._text; },
    style: {}, dataset: {}, value: "",
    classList: { add() {}, remove() {}, toggle() {} },
    // Listeners are recorded so a delegated handler can be dispatched: the
    // real DOM does the dispatching, and a stub that dropped them would
    // silently prove nothing about the handler body.
    _handlers: {},
    addEventListener(t, fn) { (this._handlers[t] ||= []).push(fn); },
    fire(t, ev) { for (const fn of this._handlers[t] || []) fn(ev); },
    appendChild() {}, prepend() {},
    get children() { return []; },
    getContext() {
      PERF.mapRepaints++;
      return new Proxy({}, { get: (t, p) => (p === "canvas" ? undefined : () => {}),
        set: () => true });
    },
    getBoundingClientRect: () => ({ left: 0, top: 0, width: 1200, height: 480 }),
  };
}

const els = {};
const docHandlers = {};
// The tab wiring binds only when querySelectorAll(".tab") returns a tab bar;
// an empty list skips every handler and leaves the keyboard proof to static
// text. These stubs carry the attributes and focus the handler reads back.
const TAB_NAMES = ["overview", "world", "players", "market", "dungeon", "arena",
  "agents", "plugins", "quests", "crafting", "guilds", "config", "runs", "gm"];
const stubTabs = TAB_NAMES.map(name => {
  const el = makeEl("tab-" + name);
  el.dataset.tab = name;
  el._attrs = {};
  el.setAttribute = (k, v) => { el._attrs[k] = String(v); };
  el.focused = false;
  el.focus = () => { el.focused = true; };
  el.click = () => el.fire("click", {});
  return el;
});
const stubViews = TAB_NAMES.map(name => (els["view-" + name] = makeEl("view-" + name)));
const sandbox = {
  console, Math, JSON, Object, Array, String, Number, Boolean, Date,
  document: {
    documentElement: { dataset: {} },
    hidden: false,
    getElementById: id => (els[id] ||= (realIds.has(id) ? makeEl(id) : undefined)),
    querySelectorAll: sel => (sel === ".tab" ? stubTabs : sel === ".tabview" ? stubViews : []),
    createElement: () => makeEl("dyn"),
    // Recorded like the element stubs: the config editor delegates on
    // document, and a no-op here would prove nothing about those handlers.
    addEventListener(t, fn) { (docHandlers[t] ||= []).push(fn); },
  },
  window: { devicePixelRatio: 1, addEventListener() {} },
  location: { hostname: "127.0.0.1" },
  uPlot: class {
    constructor(o, d) { this.opts = o; this.data = d; this.constructor.created++; }
    setData(d) { this.data = d; this.constructor.updated++; }
    setSize() { PERF.sized++; }
    destroy() { this.constructor.destroyed++; }
  },
  EventSource: undefined,
  fetch: async () => { throw new Error("no network in smoke"); },
  setInterval: (fn, ms) => { const id = nextIntervalId++; intervalTimers.set(id, { fn, ms }); return id; },
  setTimeout: () => 0, clearTimeout: () => {},
  clearInterval: id => { intervalTimers.delete(id); },
  WebSocket: function () { throw new Error("no sockets in smoke"); },
};
sandbox.globalThis = sandbox;
sandbox.uPlot.created = 0; sandbox.uPlot.updated = 0; sandbox.uPlot.destroyed = 0;
sandbox.uPlot.paths = { bars: () => ({}) };
vm.createContext(sandbox);

const scripts = [...html.matchAll(/<script(?![^>]*src=)[^>]*>([\s\S]*?)<\/script>/g)].map(m => m[1]);
if (!scripts.length) { console.error("NO_INLINE_SCRIPT"); process.exit(1); }
let code = scripts.join("\n")
  .replace(/^\s*tick\(\);\s*$/m, "")
  .replace(/^\s*schedulePoll\(\);\s*$/m, "");
vm.runInContext(code, sandbox, { filename: "dashboard2.js" });

const live = {
  server: { players_online: 2, connections: 3, uptime: 99, gm_port: 8767, ws_port: 8765,
    start_ts: 1700000000 },
  market: { treasury: 100.5, collected_lifetime: 7, trade_count: 1, tax_rate: 0.1, tax_min: 1,
    tax_effective_pct: 21.9, reserve: 500,
    rules: { order_ttl_s: 86400, time_skew_s: 300, slots_base: 3, slot_price_base: 50,
      slots_max: 64, price_max: 1000000000000, history_size: 50 },
    orders: [{ id: 1, item: "Healing Herb", price: 9, seller: "A", ts: 1 },
      { id: 2, item: "Healing Herb", price: 12, seller: "B", ts: 2 }],
    history: [{ time: "t", buyer: "B", seller: "A", item: "Healing Herb", price: 9, tax: 1, payout: 8 }] },
  combat: { player_damage: 123, companion_damage: 45 },
  death_log: [
    { id: "1:1", t: 12.5, player: "Older", level: 2, room: "forest_edge",
      killer: "Wolf", killer_room: "forest_edge", dmg: 4, hp_before: 5 },
    { id: "1:2", t: 30, player: "Newest <b>", level: 3, room: "town_square",
      killer: null, killer_room: "town_square", dmg: 0, hp_before: 10 },
  ],
  rooms: [{ id: "town_square", name: "Town Square", shelter: false,
    exits: [{ dir: "north", to: "x", to_name: "X" }],
    players: [{ name: "A", level: 2 }], npcs: [{ name: "N", alive: true, hp: 3, max_hp: 5 }],
    items: ["Healing Herb", "Iron Ore"], gold: 0 }],
  players: [
    { name: "A", level: 2, score: 10.5, kills: 1, deaths: 0, gold: 5, hp: 18, max_hp: 20,
      room: "town_square", last_action: "gather",
      recent_actions: [{ seq: 5, time: "t", cmd: "gather" }, { seq: 3, time: "t", cmd: "craft" }] },
    { name: "B", level: 5, score: 99.9, kills: 9, deaths: 1, gold: 50, hp: 20, max_hp: 20,
      room: "market", last_action: "buy", recent_actions: [] }],
  scores: [{ name: "A", level: 2, score: 10.5 }],
  history: [{ players_online: 1, top_scores: [{ score: 5 }], market_orders: 0 },
    { players_online: 2, top_scores: [{ score: 10.5 }], market_orders: 1 }],
  activity: [{ seq: 9, time: "t", name: "A", level: 2, cmd: "gather" },
    { seq: 7, time: "t", name: "A", level: 2, cmd: "buy" }],
  buffs: { xp: 0, gold: 0 },
  bosses: [{ name: "E", room: "r", hp: 10, max_hp: 10, attack: 2 }],
  dungeons: [{ id: 1, party: ["A"], max_floor_reached: 1,
    floors: [{ floor: 1, guards_alive: 0, guards_total: 1, cleared: true }] }],
  catalog: { players: ["A"], items: ["Healing Herb"], rooms: ["town_square"] },
  quests: {
    catalog: [{ id: "guard_charm", giver_name: "Town Guard", room: "town_square",
      brief: "craft a charm", reward_xp: 50, reward_gold: 25 }],
    active: { guard_charm: 1 }, completions: { guard_charm: 3 }, turnins_last_min: 1,
    recent_turnins: [{ seq: 4, t: "12:00:01", name: "A", qid: "guard_charm" }],
  },
  recipes: [
    { id: "iron_plate", result: "Iron Plate", result_qty: 1,
      inputs: [{ item: "Iron Ore", qty: 2 }], tier: 2, category: "equipment" },
    { id: "herb_tea", result: "Herb Tea", result_qty: 1,
      inputs: [{ item: "Healing Herb", qty: 1 }], tier: 1, category: "consumable" },
  ],
  commissions: [
    { id: 2, poster: "B", target: "wolf", required_kills: 3, reward_gold: 10,
      reward_xp: 5, status: "completed", filled_by: "A", created_ts: 1700000060 },
    { id: 1, poster: "A", target: "rat", required_kills: 2, reward_gold: 5,
      reward_xp: 3, status: "open", filled_by: null, created_ts: 1700000000 },
  ],
  arena: {
    // Saved history rows are kept verbatim, so an old or hand-edited row can
    // lack scores; the panel must render it instead of throwing (#1938).
    live: [{ match_id: 3, team_size: 1, state: "fighting", round: 2 }],
    ladder: [],
    recent: [{ match_id: 7, winner: 1, team_size: 1 }],
    tournaments: {
      version: 2, season: 3, season_matches: 5, season_limit: 24, clamps: 1,
      standings: [{ name: "A", rating: 1016, peak: 1020, wins: 1, losses: 0,
        draws: 0, matches: 1 }],
      standings_size: 1,
      past_seasons: [{ season: 2, matches: 24, standings: [{ name: "B", rating: 990 }],
        standings_size: 9 }],
      brackets: [{ id: 4, season: 3, seed: 2, champion: "A",
        rounds: [{ round: 1, matches: [{ a: "A", b: "B", score_a: 1 }] }] }],
      bracket_count: 4, match_count: 28, past_season_count: 1,
    },
  },
};

// Runs catalog (#65). /api/runs cannot resolve in the vm -- fetch throws by
// design -- so seed the last-good payload the tab renders from. td_loss is
// deliberately better on the LOWER-scoring run: a verdict that ignores the
// server's higher_is_better would then crown the same run twice.
const RUNS_FIXTURE = {
  // root_name, not root: the payload must not carry an absolute path (#65).
  root_name: "runs",
  fields: [{ name: "score", higher_is_better: true },
           { name: "td_loss", higher_is_better: false },
           { name: "fitness", higher_is_better: true },
           { name: "episodes", higher_is_better: true },
           { name: "steps", higher_is_better: true },
           { name: "score_hr", higher_is_better: true },
           { name: "alive", higher_is_better: true }],
  // Per-kind column lists: the runs table must show a botfarm's fitness and a
  // soak's episodes, not just the dqn metrics (#65 send-back).
  kind_fields: {
    dqn: ["steps", "total_steps", "total_reward"],
    ml_botfarm: ["steps", "fitness", "top_score"],
    soak: ["episodes", "mean_reward", "alive"],
  },
  runs: [
    { run_id: "20260101-120000", kind: "dqn", status: "finished", seed: 7,
      config_hash: "abcdef1234567890", git_sha: "1234567890abcdef",
      started: 1700000000, metrics: { score: 10, steps: 500, score_hr: 20, td_loss: 0.9,
                                      total_steps: 500, total_reward: 12 } },
    { run_id: "20260101-130000", kind: "dqn", status: "running", seed: 8,
      config_hash: "abcdef1234567890", git_sha: "1234567890abcdef",
      started: 1700003600, metrics: { score: 4, steps: 120, score_hr: 8, td_loss: 0.5,
                                      total_steps: 120, total_reward: 3 } },
    { run_id: "20260101-140000", kind: "ml_botfarm", status: "finished", seed: 9,
      config_hash: "12345678abcdef90", git_sha: "abcdef1234567890",
      started: 1700007200, metrics: { steps: 900, fitness: 3.5, top_score: 44,
                                      total_reward: null } },
    { run_id: "20260101-150000", kind: "soak", status: "failed", seed: null,
      config_hash: "", git_sha: "",
      started: 1700010800, metrics: { episodes: 120, mean_reward: -0.25, alive: 0,
                                      steps: null, total_steps: null } },
  ],
  series: {
    "20260101-120000": [{ _ts: 1700000000, score: 1, td_loss: 1.4 },
                        { _ts: 1700000100, score: 6, td_loss: 1.1 },
                        { _ts: 1700000200, score: 10, td_loss: 0.9 }],
    "20260101-130000": [{ _ts: 1700003600, score: 2, td_loss: 0.7 },
                        { _ts: 1700003700, score: 4, td_loss: 0.5 }],
  },
};
vm.runInContext("runsData = " + JSON.stringify(RUNS_FIXTURE) + "; runsSel = []", sandbox);

const sections = vm.runInContext("TAB_SECTIONS", sandbox);
let failed = 0;
function runAll(snap, label) {
  for (const [tab, entries] of Object.entries(sections)) {
    for (const [name, render] of entries) {
      try { render(snap); }
      catch (e) { failed++; console.error(`FAIL ${label} ${tab}/${name}: ${e.message}`); }
    }
  }
}
runAll(live, "live");
// The GM stream section names the port from the snapshot (#1519).
if (!els["g-gm-port"] || els["g-gm-port"]._text !== "8767") {
  failed++; console.error("FAIL gm port readout: " +
    JSON.stringify(els["g-gm-port"] && els["g-gm-port"]._text));
}
runAll({}, "empty");
runAll(live, "live2");
PERF.htmlWrites = 0; sandbox.uPlot.updated = 0; PERF.sized = 0; PERF.mapRepaints = 0;
runAll(live, "live3-idempotent");
console.log(`idempotent: html=${PERF.htmlWrites} setData=${sandbox.uPlot.updated} setSize=${PERF.sized} map=${PERF.mapRepaints}`);
if (PERF.htmlWrites || sandbox.uPlot.updated || PERF.sized || PERF.mapRepaints) {
  failed++; console.error("FAIL perf regression: idle tick churns");
}

// seq sort: gather(seq5) before craft(seq3) despite equal times.
const feedHtml = els["agentActivity"]._html;
if (!feedHtml.includes("gather") || !feedHtml.includes("craft") ||
    feedHtml.indexOf("gather") > feedHtml.indexOf("craft")) {
  failed++; console.error("FAIL seq-sort not newest-first");
}
// Sort flip: orders default price-asc (9 before 12); flip col 3 desc.
const oAsc = els["orders"]._html;
if (!oAsc.includes(">9<") || !oAsc.includes(">12<") ||
    oAsc.indexOf(">9<") > oAsc.indexOf(">12<")) { failed++; console.error("FAIL orders default not price-asc"); }
vm.runInContext('sortState["orders"] = {col: 3, dir: -1}', sandbox);
vm.runInContext("renderMarket", sandbox)(live.market);
const oDesc = els["orders"]._html;
if (!oDesc.includes(">9<") || !oDesc.includes(">12<") ||
    oDesc.indexOf(">9<") < oDesc.indexOf(">12<")) { failed++; console.error("FAIL orders flip not price-desc"); }
// Posted cells show an age, not raw epoch seconds; ts stays the sort key (#1723).
const nowSec = Math.floor(Date.now() / 1000);
vm.runInContext("renderMarket", sandbox)({
  treasury: 0, history: [],
  orders: [{ id: 7, item: "Herb", price: 3, seller: "S", ts: nowSec - 120 }],
  bids: [{ id: 8, item: "Herb", price: 2, buyer: "B", ts: nowSec - 3600 }],
});
if (!els["orders"]._html.includes("2m ago") ||
    els["orders"]._html.includes(String(nowSec - 120))) {
  failed++; console.error("FAIL order posted not an age: " + els["orders"]._html);
}
if (!els["bidOrders"]._html.includes("1h ago") ||
    els["bidOrders"]._html.includes(String(nowSec - 3600))) {
  failed++; console.error("FAIL bid posted not an age: " + els["bidOrders"]._html);
}
vm.runInContext('delete sortState["orders"]', sandbox);
vm.runInContext("renderMarket", sandbox)(live.market);
// Tournament view (#1322): bracket, standings and closed seasons render from
// the arena snapshot, and the legend names the season.
const bracketHtml = els["arenaBrackets"]._html;
if (!bracketHtml.includes("champion") || !bracketHtml.includes("A 1 B")) {
  failed++; console.error("FAIL tournament bracket render: " + bracketHtml);
}
const tourStandings = els["arenaTournamentStandings"]._html;
if (!tourStandings.includes("A") || !tourStandings.includes("1016")) {
  failed++; console.error("FAIL tournament standings render: " + tourStandings);
}
if (!els["arenaPastSeasons"]._html.includes("closed after 24 matches")) {
  failed++; console.error("FAIL closed season render: " + els["arenaPastSeasons"]._html);
}
if (!els["arenaTournamentLegend"]._text.includes("season 3")) {
  failed++; console.error("FAIL tournament legend: " + els["arenaTournamentLegend"]._text);
}
// #2150: arena history rows are stored verbatim, so a winner carrying HTML
// must render as text, never as an element.
vm.runInContext("renderArena", sandbox)({
  recent: [{ match_id: 9, winner: '<img src=x onerror=alert(1)>', team_size: 1 }],
});
const recentHtml = els["arenaRecent"]._html;
if (recentHtml.includes("<img") || !recentHtml.includes("&lt;img")) {
  failed++; console.error("FAIL arena winner not escaped: " + recentHtml);
}
// Breeding widgets (#317): depth rows ascend, prolific rows rank by
// count, a parent name cannot inject markup, and missing data is safe.
const LINEAGE_FIXTURE = {
  breeds: 3, parents: 2, max_depth: 2,
  depth: [{depth: 2, offspring: 1}, {depth: 1, offspring: 2}],
  prolific: [{parent: "Alice", offspring: 2}, {parent: "Bob <&>", offspring: 1}],
};
vm.runInContext("renderCompanionLineage(" + JSON.stringify(LINEAGE_FIXTURE) + ")", sandbox);
const depthHtml = els["lineageDepth"]._html;
const depthRows = [...depthHtml.matchAll(/<tr><td>(\d+)<\/td><td>(\d+)<\/td><\/tr>/g)]
  .map(m => [Number(m[1]), Number(m[2])]);
if (JSON.stringify(depthRows) !== JSON.stringify([[1, 2], [2, 1]])) {
  failed++; console.error("FAIL breeding depth order: " + JSON.stringify(depthRows));
}
const parHtml = els["lineageParents"]._html;
if (parHtml.indexOf("Alice") > parHtml.indexOf("Bob")) {
  failed++; console.error("FAIL prolific parent order");
}
if (!parHtml.includes("Bob &lt;&amp;&gt;") || parHtml.includes("Bob <&>")) {
  failed++; console.error("FAIL prolific parent escaping");
}
if (els["lin-breeds"]._text !== "3" || els["lin-maxdepth"]._text !== "2") {
  failed++; console.error("FAIL breeding stat readouts");
}
for (const emptyArg of ["null", "{}"]) {
  vm.runInContext("renderCompanionLineage(" + emptyArg + ")", sandbox);
  if (els["lineageDepth"]._html !== "" || els["lineageParents"]._html !== "" ||
      els["lin-breeds"]._text !== "0" ||
      els["noLineageDepth"].style.display !== "" ||
      els["noLineageParents"].style.display !== "") {
    failed++; console.error("FAIL missing-data lineage: " + emptyArg);
  }
}

// Combat log (#2294): newest first, escaped names, and a missing killer is a
// dash instead of a throw. Damage totals come from the combat block.
vm.runInContext("renderCombatLog", sandbox)(live);
const deathHtml = els["deathLog"]._html;
if (!deathHtml.includes("Newest &lt;b&gt;") || deathHtml.includes("<b>")) {
  failed++; console.error("FAIL death log escaping: " + deathHtml);
}
if (deathHtml.indexOf("Newest") > deathHtml.indexOf("Older")) {
  failed++; console.error("FAIL death log not newest-first: " + deathHtml);
}
if (els["cb-playerDmg"]._text !== "123" || els["cb-compDmg"]._text !== "45") {
  failed++; console.error("FAIL combat totals: " + els["cb-playerDmg"]._text +
    "/" + els["cb-compDmg"]._text);
}
vm.runInContext("renderCombatLog", sandbox)({});
if (els["noDeaths"].style.display !== "") {
  failed++; console.error("FAIL empty combat log did not show its empty state");
}
// Market terms (#2293): percent readout and counts from the snapshot.
vm.runInContext("renderMarketTerms", sandbox)(live.market);
for (const [id, want] of [["mt-tax", "10%"], ["mt-taxmin", "1g"],
  ["mt-taxeff", "21.9%"], ["mt-reserve", "500g"], ["mt-orders", "2"],
  ["mt-bids", "0"], ["mt-fills", "1"], ["mt-ttl", "24h"], ["mt-slots", "3"],
  ["mt-slotprice", "50g"], ["mt-slotsmax", "64"],
  ["mt-cap", "1,000,000,000,000g"], ["mt-hist", "50"]]) {
  if (els[id]._text !== want) {
    failed++; console.error(`FAIL market terms ${id}=${els[id]._text} want ${want}`);
  }
}
// A TTL that is not a whole number of hours picks a readable unit instead of
// printing a raw fraction (#2313).
for (const [ttl, want] of [[45, "45s"], [300, "5m"], [5400, "1.5h"]]) {
  vm.runInContext("renderMarketTerms", sandbox)({ rules: { order_ttl_s: ttl } });
  if (els["mt-ttl"]._text !== want) {
    failed++; console.error(`FAIL ttl ${ttl}=${els["mt-ttl"]._text} want ${want}`);
  }
}
// A market block from an older server has no rules: the panel shows dashes,
// never undefined or a throw.
vm.runInContext("renderMarketTerms", sandbox)({});
if (els["mt-ttl"]._text !== "-" || els["mt-slots"]._text !== "-") {
  failed++; console.error("FAIL missing market rules: " + els["mt-ttl"]._text);
}

// Recipe spec: ingredients column last + result-asc default. Scoped to
// the recipe table: other tables (e.g. craft history) may reuse the
// "result" header word without affecting the recipe spec.
const recipeTable = (html.match(/<table data-sort="recipeRows">[\s\S]*?<\/table>/) || [""])[0];
const thOrder = [...recipeTable.matchAll(/<th>(result|tier|category|ingredients)<\/th>/g)].map(m => m[1]);
if (thOrder.join(",") !== "result,tier,category,ingredients") {
  failed++; console.error("FAIL recipe column order: " + thOrder.join(","));
}
const rHtml = els["recipeRows"]._html;
if (!rHtml.includes("Herb Tea") || !rHtml.includes("Iron Plate") ||
    rHtml.indexOf("Herb Tea") > rHtml.indexOf("Iron Plate")) {
  failed++; console.error("FAIL recipe default not result-asc");
}
// Quest chain text present.
if (!els["questCatalog"]._html.includes("turn-in:")) { failed++; console.error("FAIL quest chain missing"); }
// Readout values set from live data.
for (const [id, want] of [["ovPlayersVal", "2"], ["ovScoreVal", "10.5"], ["m-priceHistVal", "9"]]) {
  if (els[id]._text !== want) { failed++; console.error(`FAIL readout ${id}=${els[id]._text} want ${want}`); }
}
// Price history charts time order, not the table's display sort (#1520):
// sorting the table by price must not reorder the chart's points.
vm.runInContext('sortState["tradeHistory"] = {col: 5, dir: -1}', sandbox);
vm.runInContext("renderMarket", sandbox)({
  treasury: 0, orders: [], bids: [],
  history: [
    { time: "10:00:03", ts: 300, price: 1, buyer: "B", seller: "S", item: "c" },
    { time: "10:00:01", ts: 100, price: 3, buyer: "B", seller: "S", item: "a" },
    { time: "10:00:02", ts: 200, price: 2, buyer: "B", seller: "S", item: "b" },
  ],
});
const priceU = vm.runInContext("charts['m-priceHist']", sandbox);
if (priceU._times.join(",") !== "10:00:01,10:00:02,10:00:03" ||
    priceU.data[1].join(",") !== "3,2,1") {
  failed++; console.error("FAIL price chart follows table sort: " +
    priceU._times.join(",") + " / " + priceU.data[1].join(","));
}
vm.runInContext('delete sortState["tradeHistory"]', sandbox);
// Steam panel renders ladder + stats from live data.
if (!els["st-ladderHead"]._html.includes("for sale starting at")) {
  failed++; console.error("FAIL steam ladder head");
}
if (els["st-lowask"]._text !== "9g") { failed++; console.error("FAIL steam lowask=" + els["st-lowask"]._text); }
// Commissions board: newest-first default (#2 before #1), open tagged,
// posted-age rendered from created_ts.
const cHtml = els["commissions"]._html;
if (!cHtml.includes("#2") || !cHtml.includes("#1") ||
    cHtml.indexOf("#2") > cHtml.indexOf("#1")) { failed++; console.error("FAIL commissions not newest-first"); }
if (!cHtml.includes(">open<") || !cHtml.includes("wolf")) { failed++; console.error("FAIL commissions content"); }
if (!cHtml.includes(" ago</td>")) { failed++; console.error("FAIL commissions posted-age missing"); }
// ---- Guilds tab (#588) -----------------------------------------------
// A fresh world ships an all-zero block and an empty ring: the cards must
// read 0 and both empty-state lines must show.
vm.runInContext("renderGuilds", sandbox)({
  count: 0, members_total: 0, online_members: 0, largest: 0,
  vault_gold_total: 0, vault_items_total: 0, invites_pending: 0,
  audit_entries: 0, audit_entries_written: 0, history: [],
});
if (els["guild-count"]._text !== "0" || els["guild-vault-gold"]._text !== "0") {
  failed++; console.error("FAIL guild cards on a fresh world");
}
if (els["guildFeed"]._html !== "" || els["noGuildFeed"].style.display !== "" ||
    els["noGuilds"].style.display !== "") {
  failed++; console.error("FAIL guild empty state");
}
// A populated block: totals read, ring shown newest-first.
vm.runInContext("renderGuilds", sandbox)({
  count: 1, members_total: 3, online_members: 2, largest: 3,
  vault_gold_total: 120, vault_items_total: 4, invites_pending: 1,
  audit_entries: 9, audit_entries_written: 9,
  history: ["Iron Choir: #1 12:00 Aria founded the guild.",
            "Iron Choir: #2 12:01 Aria deposited 50 gold."],
});
if (els["guild-count"]._text !== "1" || els["guild-vault-gold"]._text !== "120") {
  failed++; console.error("FAIL guild totals");
}
const gHtml = els["guildFeed"]._html;
if (!gHtml.includes("#2") || !gHtml.includes("#1") ||
    gHtml.indexOf("#2") > gHtml.indexOf("#1")) {
  failed++; console.error("FAIL guild feed not newest-first");
}
if (els["noGuilds"].style.display !== "none" || els["noGuildFeed"].style.display !== "none") {
  failed++; console.error("FAIL guild empty state stayed visible");
}
// Hover hooks: drive the stored setCursor fns with a fake cursor.
// Trend chart: idx 1 shows "value @ time", null restores current.
const ovU = vm.runInContext("charts['ovPlayers']", sandbox);
const hook = ovU.opts.hooks.setCursor[0];
hook({ cursor: { idx: 1 }, data: [[0, 1], [5, 6]], _times: ["a", "b"], _current: 9 });
if (els["ovPlayersVal"]._text !== "6 @ b") { failed++; console.error("FAIL hover show: " + els["ovPlayersVal"]._text); }
hook({ cursor: { idx: null }, data: [[0, 1], [5, 6]], _times: ["a", "b"], _current: 9 });
if (els["ovPlayersVal"]._text !== "9") { failed++; console.error("FAIL hover restore: " + els["ovPlayersVal"]._text); }
// Steam chart: idx 0 shows the bucket label, null restores the caption.
const stU = vm.runInContext("charts['st-chart']", sandbox);
const stHook = stU.opts.hooks.setCursor[0];
stHook({ cursor: { idx: 0 }, _labels: ["8g median | 2 fills"] });
if (els["st-tip"]._text !== "8g median | 2 fills") { failed++; console.error("FAIL steam hover: " + els["st-tip"]._text); }
stHook({ cursor: { idx: null }, _labels: [] });
if (els["st-tip"]._text !== "hover a bucket for its median + fills") {
  failed++; console.error("FAIL steam hover restore: " + els["st-tip"]._text);
}
// Theme invalidation: identical rooms skip repaint; clearing the key
// (what the toggle handler does) repaints exactly once.
const roomsOnce = live.rooms;
vm.runInContext("renderWorldMap", sandbox)(roomsOnce);
const mm0 = PERF.mapRepaints;
vm.runInContext("renderWorldMap", sandbox)(roomsOnce);
if (PERF.mapRepaints !== mm0) { failed++; console.error("FAIL map guard skipped"); }
vm.runInContext('lastMapKey = ""', sandbox);
vm.runInContext("renderWorldMap", sandbox)(roomsOnce);
if (PERF.mapRepaints !== mm0 + 1) { failed++; console.error("FAIL theme invalidate repaint"); }

// ---- Dashboard defect cluster (#1359-#1367) --------------------------
// #1359: the ladder and order table follow the selected item even when it
// has no fills in the window; the chart early-return used to skip them and
// leave the previous item's book on screen.
vm.runInContext('steamItemKey = ""; steamItem = null', sandbox);
const twoItemMarket = {
  orders: [{ id: 1, item: "Alpha", price: 5, seller: "s1", ts: 1 },
           { id: 2, item: "Beta", price: 7, seller: "s2", ts: 2 }],
  history: [{ item: "Alpha", price: 5, time: "t" }],
  bids: [],
};
vm.runInContext("renderSteam", sandbox)(twoItemMarket);
vm.runInContext('steamItem = "Beta"', sandbox);
vm.runInContext("renderSteam", sandbox)(twoItemMarket);
if (!els["st-ladder"]._html.includes("7g") || els["st-ladder"]._html.includes("5g")) {
  failed++; console.error("FAIL steam ladder stayed on the previous item: " + els["st-ladder"]._html);
}
if (!els["steamOrders"]._html.includes("s2") || els["steamOrders"]._html.includes("s1")) {
  failed++; console.error("FAIL steam orders stayed on the previous item");
}

// #1360: the agents table has eleven headers; its sort keys must line up.
const agentsTable = (html.match(/<table data-sort="agents">[\s\S]*?<\/table>/) || [""])[0];
const agentsHeaders = [...agentsTable.matchAll(/<th>/g)].length;
if (vm.runInContext("AGENT_COLS.length", sandbox) !== agentsHeaders) {
  failed++; console.error("FAIL agents sort keys=" +
    vm.runInContext("AGENT_COLS.length", sandbox) + " headers=" + agentsHeaders);
}
vm.runInContext('sortState["agents"] = {col: 9, dir: 1}', sandbox);
vm.runInContext("renderAgents", sandbox)([
  { name: "A", last_action: "gather", kills: 0, deaths: 0, gold: 0, hp: 1, max_hp: 1, room: "r" },
  { name: "B", last_action: "buy", kills: 0, deaths: 0, gold: 0, hp: 1, max_hp: 1, room: "r" },
]);
const agentRows = [...els["agents"]._html.matchAll(/<td>([AB])<\/td>/g)].map(m => m[1]);
if (agentRows.join("") !== "BA") {
  failed++; console.error("FAIL agents last-action sort: " + agentRows.join(""));
}
vm.runInContext('delete sortState["agents"]', sandbox);

// #1362: plugin strings from the server are data, never markup.
const pluginFixture = {
  editable: true,
  plugin_dir: "C:\\R&D <x>",
  plugin_dir_present: true,
  error: "bad <img> & name",
  plugins: [{ name: "p<1>", source: "s&1", agent_type: "a<b", config_schema: {} }],
  rejected: [],
};
vm.runInContext("pluginData = " + JSON.stringify(pluginFixture) +
  "; pluginSelected = 'p<1>'", sandbox);
vm.runInContext("renderPluginForm()", sandbox);
for (const [id, want] of [
  ["pluginDir", "R&amp;D &lt;x&gt;"],
  ["pluginAbout", "bad &lt;img&gt; &amp; name"],
  ["pluginHelp", "p&lt;1&gt;: a&lt;b agent from s&amp;1."],
]) {
  const got = els[id]._html;
  if (!got.includes(want) || got.includes("<img>") || got.includes("<x>")) {
    failed++; console.error(`FAIL plugin ${id} not escaped: ` + got);
  }
}

// #1363: the Start button ships disabled until the trainers form loads.
if (!/<button id="trainStart"[^>]*\bdisabled\b/.test(html)) {
  failed++; console.error("FAIL trainStart is enabled before the trainers form");
}

// #1365: hit-testing compares screen pixels, so the radius must grow with
// the drawn tile instead of shrinking by dividing by zoom.
const clickRooms = [
  { id: "town_square", exits: { east: "market" } },
  { id: "market", exits: { west: "town_square" } },
];
vm.runInContext("lastState = {rooms: " + JSON.stringify(clickRooms) + "}" +
  "; mapView = {x: 0, y: 0, k: 4}; openRoomId = null", sandbox);
vm.runInContext("renderWorldMap", sandbox)(clickRooms);
const mapCanvas = els["worldMapCanvas"];
mapCanvas.clientWidth = 1200;
mapCanvas.clientHeight = 480;
const mapPos = vm.runInContext("mapLayout", sandbox)(clickRooms, 1200).positions;
const clickX = mapPos["town_square"].x * 4 - 100;
const clickY = mapPos["town_square"].y * 4;
mapCanvas.fire("mouseup", { clientX: clickX, clientY: clickY });
if (vm.runInContext("openRoomId", sandbox) !== "town_square") {
  failed++; console.error("FAIL map click missed at 4x: openRoomId=" +
    vm.runInContext("openRoomId", sandbox));
}
vm.runInContext("mapView = {x: 0, y: 0, k: 1}; openRoomId = null", sandbox);

// #1366: hover timestamps are sample metadata, not chart geometry; a
// repeated value must not pin the old times.
vm.runInContext('trendChart("ovPlayers", [0, 0, 0], "blue", ["t1", "t2", "t3"])', sandbox);
vm.runInContext('trendChart("ovPlayers", [0, 0, 0], "blue", ["t4", "t5", "t6"])', sandbox);
const trendTimes = vm.runInContext("charts['ovPlayers']._times.join(',')", sandbox);
if (trendTimes !== "t4,t5,t6") {
  failed++; console.error("FAIL trend hover times stayed stale: " + trendTimes);
}

// ---- Runs tab (#65) --------------------------------------------------
const runRowsHtml = els["runsBody"]._html;
if (runRowsHtml.indexOf("20260101-120000") < runRowsHtml.indexOf("20260101-130000")) {
  failed++; console.error("FAIL runs not newest-first");
}
if (!runRowsHtml.includes('data-run="20260101-130000"')) {
  failed++; console.error("FAIL runs compare checkbox missing");
}
if (!runRowsHtml.includes(">finished<") || !runRowsHtml.includes(">running<")) {
  failed++; console.error("FAIL runs status column");
}
if (els["runsTotal"]._text !== "4" || els["runsRunning"]._text !== "1") {
  failed++; console.error(`FAIL runs counters ${els["runsTotal"]._text}/${els["runsRunning"]._text}`);
}
// textContent: the directory name comes from the payload, is never an
// absolute path, and may contain markup that must render literally (#1523).
if (!els["runsCount"]._text.includes("in runs") || els["runsCount"]._html !== "") {
  failed++; console.error("FAIL runs count not textContent: " + els["runsCount"]._text);
}
sandbox.MARKUP_RUNS = JSON.parse(JSON.stringify(RUNS_FIXTURE));
sandbox.MARKUP_RUNS.root_name = "<b>runs</b>";
vm.runInContext("runsData = MARKUP_RUNS; renderRuns({})", sandbox);
if (!els["runsCount"]._text.includes("<b>runs</b>") ||
    els["runsCount"]._html !== "") {
  failed++; console.error("FAIL runs root markup not literal: " + els["runsCount"]._text);
}
vm.runInContext("runsData = " + JSON.stringify(RUNS_FIXTURE) + "; renderRuns({})", sandbox);
// Per-kind columns (#65 send-back): a fixed score/steps/score_hr list left
// every botfarm and soak metric blank. Column set = identity + union of kinds.
const runColsLabels = vm.runInContext("runCols.map(c => c.label)", sandbox);
for (const want of ["steps", "total_steps", "total_reward", "fitness", "top_score",
                    "episodes", "mean_reward", "alive"]) {
  if (!runColsLabels.includes(want)) {
    failed++; console.error("FAIL runs table missing per-kind column " + want);
  }
}
const nAll = els["runsHead"]._html.split("</th>").length;
const oneKind = {dqn: ["steps"]};
vm.runInContext("runsData.kind_fields = ONE_KIND; renderRuns({})", Object.assign(sandbox, { ONE_KIND: oneKind }));
const nOne = els["runsHead"]._html.split("</th>").length;
if (nOne === nAll) {
  failed++; console.error("FAIL runs header ignored a changed kind-field set");
}
// An unchanged kind set must not rebuild the column spec or re-bind the
// sorter: the tab polls every 5s and the handlers stack if they do.
vm.runInContext("runColsRef = runCols", sandbox);
vm.runInContext("runsData.kind_fields = ONE_KIND; renderRuns({})", sandbox);
if (vm.runInContext("runColsRef === runCols", sandbox) !== true) {
  failed++; console.error("FAIL runs column spec rebuilt on every poll");
}
sandbox.RUNS0 = RUNS_FIXTURE;
vm.runInContext("runsData = RUNS0; renderRuns({})", sandbox);
// A metric the server no longer offers snaps back to one it does, instead of
// leaving the verdict reading about a metric no run has.
vm.runInContext('runsMetric = "gone_metric"; renderRuns({})', sandbox);
const snapped = vm.runInContext("runsMetric", sandbox);
if (!["score", "td_loss", "fitness", "episodes", "steps", "score_hr", "alive"].includes(snapped)) {
  failed++; console.error("FAIL metric snap left an unknown metric: " + snapped);
}
// Score ranks the better-scoring run first...
if (!els["runsBest"]._text.startsWith("20260101-120000 wins on score")) {
  failed++; console.error("FAIL best-by-score verdict: " + els["runsBest"]._text);
}
// Runs of a kind that records no "score" at all (botfarm/soak) used to make the
// verdict claim nothing had a score. fitness is the farm's own axis.
vm.runInContext('runsMetric = "fitness"; runsSel = ["20260101-140000"]; renderRuns({})', sandbox);
if (!els["runsBest"]._text.startsWith("20260101-140000 is the only run with a fitness")) {
  failed++; console.error("FAIL per-kind verdict: " + els["runsBest"]._text);
}
// bestRunNote lands in textContent: esc() there printed "&amp;" literally.
vm.runInContext('runsSel = []; runsMetric = "score"; renderRuns({})', sandbox);
const escNote = vm.runInContext("bestRunNote", sandbox)(
  [{ run_id: "a&b", metrics: { score: 1 } }, { run_id: "c", metrics: { score: 2 } }],
  "score", true);
if (escNote.includes("&amp;") || escNote.includes("&lt;")) {
  failed++; console.error("FAIL bestRunNote double-escapes: " + escNote);
}
// A tie at the top counts only the runs sharing the top value (#1722).
const tieNote = vm.runInContext("bestRunNote", sandbox)(
  [{ run_id: "a", metrics: { score: 10 } },
   { run_id: "b", metrics: { score: 10 } },
   { run_id: "c", metrics: { score: 5 } }],
  "score", true);
if (tieNote !== "a ties 1 other run on score at 10") {
  failed++; console.error("FAIL bestRunNote tie count: " + tieNote);
}
// ...and switching to a loss metric must flip it, not keep crowning the same
// run, since the direction comes from the server rather than the column name.
vm.runInContext('runsMetric = "td_loss"; renderRuns({})', sandbox);
if (!els["runsBest"]._text.startsWith("20260101-130000 wins on td_loss")) {
  failed++; console.error("FAIL best-by-loss verdict: " + els["runsBest"]._text);
}
if (!els["runsMetric"]._html.includes("td_loss (lower is better)")) {
  failed++; console.error("FAIL metric picker direction hint missing");
}
// Two selected runs: comparison table fills, chart builds one line each,
// padded to a shared x axis so the shorter run ends in a gap not a resample.
vm.runInContext('runsMetric = "score"; runsSel = ["20260101-120000", "20260101-130000"]; renderRuns({})', sandbox);
if (els["runsSelCount"]._text !== "2") { failed++; console.error("FAIL sel count " + els["runsSelCount"]._text); }
const cmpHtml = els["runCmpBody"]._html;
if (!cmpHtml.includes("20260101-120000") || !cmpHtml.includes("20260101-130000")) {
  failed++; console.error("FAIL comparison rows missing");
}
const cmpU = vm.runInContext("charts['runCmp']", sandbox);
if (!cmpU || cmpU.data.length !== 3 || cmpU.data[2][2] !== null) {
  failed++; console.error("FAIL comparison chart series/padding");
}
if ((els["runCmpLegend"]._html.match(/<span>/g) || []).length !== 2) {
  failed++; console.error("FAIL comparison legend");
}
const cmpHook = cmpU.opts.hooks.setCursor[0];
// The two fixture runs were logged an hour apart, so on a time axis their
// samples sit at different instants and one hover names the run that actually
// has a sample there. The old assertion pinned sample index 1 onto both runs,
// which is the false shared timeline #429 is about: it made a faster-cadence
// run look like it had a value where it had none.
const grid = cmpU.data[0];
if (grid.length !== 5 || grid[3] !== 1700003600) {
  failed++; console.error("FAIL comparison x grid is not the union of run timestamps: " + JSON.stringify(grid));
}
cmpHook({ cursor: { idx: 1 }, data: cmpU.data, _current: cmpU._current, _labels: cmpU._labels });
if (!els["runCmpVal"]._text.includes("20260101-120000: 6") ||
    !els["runCmpVal"]._text.includes("@")) {
  failed++; console.error("FAIL comparison hover names the run at that instant: " + els["runCmpVal"]._text);
}
if (els["runCmpVal"]._text.includes("20260101-130000")) {
  failed++; console.error("FAIL comparison hover invented a value for a run with no sample there: " + els["runCmpVal"]._text);
}
cmpHook({ cursor: { idx: 3 }, data: cmpU.data, _current: cmpU._current, _labels: cmpU._labels });
if (!els["runCmpVal"]._text.includes("20260101-130000: 2")) {
  failed++; console.error("FAIL comparison hover misses the other run at its own instant: " + els["runCmpVal"]._text);
}
cmpHook({ cursor: { idx: null }, data: cmpU.data, _current: cmpU._current });
if (els["runCmpVal"]._text !== cmpU._current) {
  failed++; console.error("FAIL comparison hover restore");
}
// Same series count, different runs: uPlot is reused, but the hover must
// name the runs whose values it shows (#1518).
vm.runInContext(
  'runsData.series["20260101-140000"] = [{_ts: 1700007200, score: 3}];' +
  'runsSel = ["20260101-120000", "20260101-140000"]; renderRuns({})', sandbox);
if (vm.runInContext("charts['runCmp']", sandbox) !== cmpU) {
  failed++; console.error("FAIL comparison chart rebuilt for a same-count swap");
}
cmpU.cursor = { idx: 3 };
cmpHook(cmpU);
if (!els["runCmpVal"]._text.includes("20260101-140000: 3") ||
    els["runCmpVal"]._text.includes("20260101-130000")) {
  failed++; console.error("FAIL comparison hover kept the old run names: " + els["runCmpVal"]._text);
}
vm.runInContext('delete runsData.series["20260101-140000"]', sandbox);
// Dropping a run changes the series count, which uPlot treats as creation-time
// config: the chart has to rebuild, not setData onto a 2-line config.
const destroyedBefore = sandbox.uPlot.destroyed;
vm.runInContext('runsSel = ["20260101-120000"]; renderRuns({})', sandbox);
const cmpU2 = vm.runInContext("charts['runCmp']", sandbox);
if (sandbox.uPlot.destroyed !== destroyedBefore + 1 || cmpU2.data.length !== 2) {
  failed++; console.error("FAIL comparison chart rebuild on series change");
}
// Ticking past the server's MAX_RUN_IDS: the box un-ticks itself instead of
// sending a query the server silently truncates (checked box, no series).
const cap = vm.runInContext("MAX_RUN_IDS", sandbox);
sandbox.FULL_SEL = Array.from({ length: cap }, (_, i) => "20260101-12000" + i);
vm.runInContext("runsSel = FULL_SEL", sandbox);
const box = { checked: true, dataset: { run: "20260101-999999" } };
els["runsBody"].fire("change", { target: box });
if (box.checked !== false) {
  failed++; console.error("FAIL selection cap: a " + (cap + 1) + "th run stayed ticked");
}
if (vm.runInContext("runsSel.length", sandbox) !== cap) {
  failed++; console.error("FAIL selection cap: runsSel grew past " + cap);
}
// Un-ticking still removes, or a capped selection could never be reduced.
els["runsBody"].fire("change", { target: { checked: false, dataset: { run: sandbox.FULL_SEL[0] } } });
if (vm.runInContext("runsSel.length", sandbox) !== cap - 1) {
  failed++; console.error("FAIL selection cap: un-tick did not remove");
}
// --- Config editor (#63) -------------------------------------------------
// The config tab's editor is async (fetch + save), so this case lives in an
// async function and the verdicts run from its continuation: a promise the
// harness never awaits would prove nothing.
const CFG_FIXTURE = {
  editable: true,
  files: [
    { id: "server", label: "server_config.json", path: "server_config.json",
      restart: "Restart the server to apply.",
      sections: [
        { name: "scoring", fields: [
          { key: "ACTION_WINDOW", type: "int", value: 20, text: "20", default: 20,
            present: true, min: 1, max: 500, step: 1, help: "actions scored per turn" },
          { key: "DEATH_PENALTY", type: "float", value: 5, text: "5.0", default: 5,
            present: true, min: 0, max: 100, step: 0.5, help: "score lost on death" } ] },
        { name: "economy", fields: [
          { key: "TAX_RATE", type: "float", value: 0.1, text: "0.1", default: 0.1,
            present: true, min: 0, max: 1, step: 0.01, help: "market tax fraction" } ] } ] },
    { id: "ml", label: "ml/ml_config.json", path: "ml/ml_config.json",
      restart: "Restart training to apply.",
      sections: [
        { name: "curriculum", fields: [
          { key: "CURRICULUM_THRESHOLDS", type: "list", value: [0, 10, 30, 60],
            text: "[0, 10, 30, 60]", default: [0, 10, 30, 60], present: true, count: 4,
            min: 0, max: 1000, step: 1, help: "score gates per stage" } ] } ] },
  ],
  presets: [
    { name: "Balanced", help: "code defaults", values: { server: {}, ml: {} } },
    { name: "Fast Training", help: "sharper reward, denser curriculum",
      values: { server: { "scoring.DEATH_PENALTY": 2 }, ml: { "curriculum.CURRICULUM_THRESHOLDS": [0, 5, 15, 30] } } },
    { name: "Economy Focus", help: "lower tax", values: { server: { "economy.TAX_RATE": 0.05 }, ml: {} } },
  ],
};
const cfgFetches = [];
let cfgPayload = CFG_FIXTURE;
sandbox.fetch = async (url, opts) => {
  cfgFetches.push({ url, opts });
  if (opts && opts.method === "POST") {
    return { ok: true, status: 200, json: async () => ({ ok: true, changed: ["economy.TAX_RATE"],
      restart: "Restart the server to apply." }) };
  }
  return { ok: true, status: 200, json: async () => cfgPayload };
};

async function configCase() {
  await vm.runInContext("loadConfig()", sandbox);
  if (vm.runInContext("cfgData === null", sandbox)) {
    failed++; console.error("FAIL config editor did not load the payload");
  }
  // Every field carries its bounds, its tooltip, and the server's value text
  // (0.10 on disk has to read 0.1 here, or every load looks dirty).
  const form = els["cfgForm"]._html;
  if (!form.includes('title="actions scored per turn"') || !form.includes('min="1"') ||
      !form.includes('max="500"') || !form.includes('value="0.1"') ||
      !form.includes("data-cfgreset")) {
    failed++; console.error("FAIL config field row missing bounds/tooltip/value: " + form);
  }
  if (!els["cfgPresets"]._html.includes("Fast Training") ||
      (els["cfgPresets"]._html.match(/data-cfgpreset=/g) || []).length !== 3) {
    failed++; console.error("FAIL config presets not rendered");
  }
  if (els["cfgSave"].disabled !== false) {
    failed++; console.error("FAIL save disabled on a loopback editable payload");
  }
  // #1361: a draft reset has to repaint the inputs even when the generated
  // HTML is unchanged; typing changes the DOM, not the change-guard cache.
  const cachedForm = vm.runInContext("lastHTML.cfgForm", sandbox);
  els["cfgForm"]._html = cachedForm.replace('value="0.1"', 'value="0.25"');
  vm.runInContext('cfgDraft["server|economy.TAX_RATE"] = "0.25"', sandbox);
  await vm.runInContext("loadConfig()", sandbox);
  if (els["cfgForm"]._html.includes('value="0.25"') ||
      vm.runInContext("Object.keys(cfgDraft).length", sandbox) !== 0) {
    failed++; console.error("FAIL config reset left the typed input on screen");
  }
  // The other file renders its own shape: a list field, not a scalar.
  vm.runInContext('cfgFile = "ml"; renderConfigEditor()', sandbox);
  if (!els["cfgForm"]._html.includes('value="[0, 10, 30, 60]"')) {
    failed++; console.error("FAIL ml file not rendered: " + els["cfgForm"]._html);
  }
  // A preset stages into the draft and must not fetch: the operator still
  // presses Save, so a preset can never be a silent write.
  vm.runInContext('cfgFile = "server"; cfgDraft = {}; renderConfigEditor()', sandbox);
  const beforePreset = cfgFetches.length;
  for (const fn of docHandlers["click"] || []) {
    fn({ target: { closest: sel => (sel === "[data-cfgpreset]" ? { dataset: { cfgpreset: "2" } } : null) } });
  }
  if (cfgFetches.length !== beforePreset) {
    failed++; console.error("FAIL preset wrote without pressing Save");
  }
  if (vm.runInContext('cfgDraft["server|economy.TAX_RATE"]', sandbox) !== "0.05") {
    failed++; console.error("FAIL preset did not stage its value");
  }
  // A value retyped to what the field already holds is not an edit.
  vm.runInContext('cfgDraft = { "server|economy.TAX_RATE": "0.1" }; renderConfigEditor()', sandbox);
  const beforeNoop = cfgFetches.length;
  await vm.runInContext("saveConfig()", sandbox);
  if (cfgFetches.length !== beforeNoop) {
    failed++; console.error("FAIL save sent an edit that changes nothing");
  }
  if (!els["cfgMsg"]._text.includes("nothing changed")) {
    failed++; console.error("FAIL no-op save verdict: " + els["cfgMsg"]._text);
  }
  // A real edit posts the file id and the dotted keys.
  vm.runInContext('cfgDraft = { "server|economy.TAX_RATE": "0.05" }; renderConfigEditor()', sandbox);
  const beforeEdit = cfgFetches.length;
  await vm.runInContext("saveConfig()", sandbox);
  // A successful save reloads, so the POST is in the middle of the window
  // rather than last; looking only at the tail would miss it.
  const window = cfgFetches.slice(beforeEdit);
  const post = window.find(f => f.opts && f.opts.method === "POST");
  if (!post || post.url !== "/api/config") {
    failed++; console.error("FAIL save did not POST /api/config");
  } else {
    const sent = JSON.parse(post.opts.body);
    if (sent.file !== "server" || sent.edits["economy.TAX_RATE"] !== "0.05") {
      failed++; console.error("FAIL save body wrong: " + post.opts.body);
    }
  }
  // The reload after a save must not wipe the save verdict it just showed.
  if (!els["cfgMsg"]._text.includes("wrote 1 value")) {
    failed++; console.error("FAIL save verdict was wiped by its reload: " + els["cfgMsg"]._text);
  }
  // An off-box viewer gets the same fields with writes refused: the dashboard
  // binds 0.0.0.0, so the client has to honour the server's verdict.
  vm.runInContext("cfgData.editable = false; renderConfigEditor()", sandbox);
  if (els["cfgSave"].disabled !== true || !els["cfgPresets"]._html.includes("disabled")) {
    failed++; console.error("FAIL read-only payload still offered a save");
  }
  const beforeReadOnly = cfgFetches.length;
  await vm.runInContext("saveConfig()", sandbox);
  if (cfgFetches.length !== beforeReadOnly) {
    failed++; console.error("FAIL save fired on a non-editable payload");
  }
  // A dropped fetch must not wipe the form the operator is halfway through.
  sandbox.CFG_FIXTURE_2 = CFG_FIXTURE;
  vm.runInContext('cfgFile = "server"; cfgData = CFG_FIXTURE_2', sandbox);
  cfgPayload = null;
  sandbox.fetch = async () => { throw new Error("boom"); };
  await vm.runInContext("loadConfig()", sandbox);
  if (!els["cfgMsg"]._text.includes("could not load config")) {
    failed++; console.error("FAIL load error not surfaced: " + els["cfgMsg"]._text);
  }
  if (vm.runInContext("cfgData === null", sandbox)) {
    failed++; console.error("FAIL a failed load dropped the last good schema");
  }
  sandbox.fetch = async (url, opts) => {
    cfgFetches.push({ url, opts });
    return { ok: true, status: 200, json: async () => CFG_FIXTURE };
  };
  // #2350: a later successful load clears the error the failed one showed.
  await vm.runInContext("loadConfig()", sandbox);
  if (els["cfgMsg"]._text !== "") {
    failed++;
    console.error("FAIL stale config load error survived a good reload: " + els["cfgMsg"]._text);
  }
  // #2351: a preset repaints even when it generates the same HTML as the last
  // render, because typed text lives in the DOM, not in the change guard.
  vm.runInContext("cfgDraft = {}; renderConfigEditor()", sandbox);
  els["cfgForm"]._html = els["cfgForm"]._html.replace('value="0.1"', 'value="0.99"');
  for (const fn of docHandlers["click"] || []) {
    fn({ target: { closest: sel => (sel === "[data-cfgpreset]" ? { dataset: { cfgpreset: "0" } } : null) } });
  }
  if (els["cfgForm"]._html.includes('value="0.99"')) {
    failed++;
    console.error("FAIL preset left the typed value on screen");
  }
}

async function dashboardDefectCase() {
  // #1363: Start is inert until /api/trainers has filled the form; a click
  // before that posted {} and launched the launcher defaults.
  const calls = [];
  sandbox.fetch = async (url, opts) => {
    calls.push({url, opts});
    return {ok: true, status: 200, json: async () => ({running: false})};
  };
  vm.runInContext("trainData = null; trainBusy = false; trainRunning = false", sandbox);
  await vm.runInContext("startTraining()", sandbox);
  if (calls.some(c => c.url === "/api/train/start")) {
    failed++; console.error("FAIL training started before its form loaded");
  }
}

async function geoCase() {
  // North-up GEO + tile OVERLAP on the town subgraph (real world.json exits).
  const geoRooms = [
  { id: "town_square", exits: { north: "forest_edge", east: "old_shop", south: "graveyard", west: "market" } },
  { id: "market", exits: { east: "town_square", west: "artisan_row" } },
  { id: "graveyard", exits: { north: "town_square", up: "mountain_pass", enter: "dungeon_entrance", down: "crypt_hall" } },
  { id: "forest_edge", exits: { south: "town_square", north: "deep_forest", east: "healing_spring" } },
  { id: "old_shop", exits: { west: "town_square", east: "harbor_lane" } },
  { id: "artisan_row", exits: { east: "market" } },
  { id: "deep_forest", exits: { south: "forest_edge" } },
  { id: "healing_spring", exits: { west: "forest_edge" } },
  { id: "harbor_lane", exits: { west: "old_shop" } },
  { id: "mountain_pass", exits: { down: "graveyard" } },
  { id: "crypt_hall", exits: { up: "graveyard" } },
];
const layout = vm.runInContext("mapLayout", sandbox)(geoRooms);
const missing = geoRooms.filter(r => !layout.positions[r.id]).map(r => r.id);
if (missing.length) {
  console.error(`GEO_FAIL rooms not positioned: ${missing.join(",")}`);
  process.exit(1);
}
let geoFail = 0;
for (const r of geoRooms) {
  for (const [dir, target] of Object.entries(r.exits)) {
    if (!layout.positions[target]) continue;
    const a = layout.positions[r.id], b = layout.positions[target];
    const d = dir.toLowerCase();
    let ok = true;
    if (d === "north") ok = b.y < a.y;
    else if (d === "south") ok = b.y > a.y;
    else if (d === "east") ok = b.x > a.x;
    else if (d === "west") ok = b.x < a.x;
    if (!ok) { geoFail++; console.error(`GEO_FAIL ${dir} ${r.id} -> ${target}`); }
  }
}
const again = vm.runInContext("mapLayout", sandbox)(geoRooms);
if (JSON.stringify(layout.positions) !== JSON.stringify(again.positions)) {
  geoFail++; console.error("GEO_FAIL nondeterministic");
}
const TW = layout.tileW, TH = layout.tileH;
const ids = Object.keys(layout.positions);
for (let i = 0; i < ids.length; i++) {
  for (let j = i + 1; j < ids.length; j++) {
    const a = layout.positions[ids[i]], b = layout.positions[ids[j]];
    if (Math.abs(a.x - b.x) < TW && Math.abs(a.y - b.y) < TH) {
      geoFail++; console.error(`OVERLAP ${ids[i]} vs ${ids[j]}`);
    }
  }
}
if (geoFail) { console.error(`GEO_FAIL (${geoFail})`); process.exit(1); }
  console.log(`GEO_OK (north-up, deterministic, no overlap at tile ${TW}x${TH})`);

}

async function arenaFollowLifecycleCase() {
  // A completed match returns 404. That is terminal, unlike a transient
  // network/5xx error, so the dashboard must release its 2s polling timer.
  sandbox.fetch = async () => ({ ok: false, status: 404, json: async () => ({}) });
  vm.runInContext('arenaFollowStart("404")', sandbox);
  const endedTimer = vm.runInContext("arenaFollowTimer", sandbox);
  await new Promise(resolve => setTimeout(resolve, 0));
  if (endedTimer === null || intervalTimers.has(endedTimer) ||
      vm.runInContext("arenaFollowTimer", sandbox) !== null) {
    failed++; console.error("ARENA_FOLLOW_404_FAIL: completed match left polling active");
  } else {
    console.log("ARENA_FOLLOW_404_STOP_OK");
  }

  // A 503 can be a short-lived concurrent-read race. Keep polling so the
  // dashboard can recover when the next snapshot succeeds.
  sandbox.fetch = async () => ({ ok: false, status: 503, json: async () => ({}) });
  vm.runInContext('arenaFollowStart("503")', sandbox);
  const retryTimer = vm.runInContext("arenaFollowTimer", sandbox);
  await new Promise(resolve => setTimeout(resolve, 0));
  if (retryTimer === null || !intervalTimers.has(retryTimer) ||
      vm.runInContext("arenaFollowTimer", sandbox) !== retryTimer) {
    failed++; console.error("ARENA_FOLLOW_503_FAIL: transient error stopped polling");
  } else {
    console.log("ARENA_FOLLOW_503_RETRY_OK");
  }
  vm.runInContext("arenaFollowStop()", sandbox);
  if (intervalTimers.has(retryTimer)) {
    failed++; console.error("ARENA_FOLLOW_STOP_FAIL: explicit stop left polling active");
  }
}

async function arenaFollowRewatchCase() {
  // Stop clears the DOM AND the change guard (#985). Rewatching the same
  // still-live match fetches byte-identical HTML, which setHTML would skip.
  const payload = {
    match_id: "42", state: "live", round: 1,
    scores: { team1: 1, team2: 2 },
    teams: {
      team1: [{ name: "A", hp: 10, rating: 5 }],
      team2: [{ name: "B", hp: 9, rating: 6 }],
    },
    events: ["A hits B"],
  };
  sandbox.fetch = async () => ({ ok: true, status: 200, json: async () => payload });
  vm.runInContext('arenaFollowStart("42")', sandbox);
  await new Promise(resolve => setTimeout(resolve, 0));
  const panel = sandbox.document.getElementById("arenaFollow");
  const first = panel.innerHTML;
  if (!first.includes("A 10hp") || vm.runInContext("arenaFollowTimer", sandbox) === null) {
    failed++; console.error("ARENA_FOLLOW_REWATCH_SETUP_FAIL");
  }
  for (const fn of docHandlers["click"] || []) {
    fn({ target: { id: "arenaFollowStop", closest: () => null } });
  }
  if (panel.innerHTML !== "" || vm.runInContext("lastHTML.arenaFollow", sandbox) !== "") {
    failed++; console.error("ARENA_FOLLOW_STOP_CACHE_FAIL: stop left a stale guard");
  }
  vm.runInContext('arenaFollowStart("42")', sandbox);
  await new Promise(resolve => setTimeout(resolve, 0));
  if (panel.innerHTML !== first) {
    failed++; console.error("ARENA_FOLLOW_REWATCH_FAIL: panel stayed empty");
  } else {
    console.log("ARENA_FOLLOW_REWATCH_OK");
  }
  vm.runInContext("arenaFollowStop()", sandbox);
}

async function arenaFollowStaleCase() {
  // A response from a match no longer followed must neither render nor stop
  // the current loop (#1522).
  const pending = [];
  sandbox.fetch = url => new Promise(resolve => pending.push({url, resolve}));
  const reply = payload => ({ ok: true, status: 200, json: async () => payload });
  const viewing = id => ({
    match_id: id, state: "live", round: 1, scores: { team1: 1, team2: 0 },
    teams: { team1: [{ name: id + "1", hp: 10, rating: 5 }], team2: [] },
    events: [],
  });
  vm.runInContext('arenaFollowStart("A")', sandbox);
  const timerA = vm.runInContext("arenaFollowTimer", sandbox);
  vm.runInContext('arenaFollowStart("B")', sandbox);
  const timerB = vm.runInContext("arenaFollowTimer", sandbox);
  if (timerA === timerB || intervalTimers.has(timerA)) {
    failed++; console.error("ARENA_FOLLOW_STALE_FAIL: start did not replace the loop");
  }
  pending[0].resolve(reply(viewing("A")));
  await new Promise(resolve => setTimeout(resolve, 0));
  if (els["arenaFollow"]._html.includes("A1") ||
      els["arenaFollowStatus"]._text.includes("#A")) {
    failed++; console.error("ARENA_FOLLOW_STALE_FAIL: late success from A rendered");
  }
  pending[1].resolve(reply(viewing("B")));
  await new Promise(resolve => setTimeout(resolve, 0));
  if (!els["arenaFollow"]._html.includes("B1")) {
    failed++; console.error("ARENA_FOLLOW_STALE_FAIL: B never rendered");
  }
  vm.runInContext('arenaFollowStart("C")', sandbox);
  vm.runInContext('arenaFollowStart("D")', sandbox);
  const timerD = vm.runInContext("arenaFollowTimer", sandbox);
  pending[2].resolve({ ok: false, status: 404, json: async () => ({}) });
  await new Promise(resolve => setTimeout(resolve, 0));
  if (vm.runInContext("arenaFollowTimer", sandbox) !== timerD ||
      !intervalTimers.has(timerD)) {
    failed++; console.error("ARENA_FOLLOW_STALE_FAIL: late 404 stopped the current follow");
  } else {
    console.log("ARENA_FOLLOW_STALE_OK");
  }
  vm.runInContext("arenaFollowStop()", sandbox);
  pending[3].resolve(reply(viewing("D")));
  await new Promise(resolve => setTimeout(resolve, 0));
}

async function arenaFollowOverlapCase() {
  // #2352: two ticks for the SAME match overlap; the older response must not
  // overwrite the newer one.
  const pending = [];
  sandbox.fetch = url => new Promise(resolve => pending.push({ url, resolve }));
  const reply = payload => ({ ok: true, status: 200, json: async () => payload });
  const viewing = (round, hp) => ({
    match_id: "77", state: "live", round, scores: { team1: 1, team2: 0 },
    teams: { team1: [{ name: "A", hp, rating: 5 }], team2: [] }, events: [],
  });
  vm.runInContext('arenaFollowStart("77")', sandbox);
  const timer = vm.runInContext("arenaFollowTimer", sandbox);
  intervalTimers.get(timer).fn(); // the 2s tick lands while the first is open
  if (pending.length !== 2) {
    failed++; console.error("ARENA_FOLLOW_OVERLAP_FAIL: second tick did not start");
  }
  pending[1].resolve(reply(viewing(2, 8)));
  await new Promise(resolve => setTimeout(resolve, 0));
  pending[0].resolve(reply(viewing(1, 10)));
  await new Promise(resolve => setTimeout(resolve, 0));
  if (!els["arenaFollowStatus"]._text.includes("round 2") ||
      els["arenaFollow"]._html.includes("A 10hp")) {
    failed++; console.error("ARENA_FOLLOW_OVERLAP_FAIL: the older response won");
  } else {
    console.log("ARENA_FOLLOW_OVERLAP_OK");
  }
  vm.runInContext("arenaFollowStop()", sandbox);
}

async function pollOverlapCase() {
  // #2352: a late status poll must not overwrite a newer one.
  const pending = [];
  sandbox.fetch = url => new Promise(resolve => pending.push({ url, resolve }));
  vm.runInContext("pollTrainOnce()", sandbox);
  vm.runInContext("pollTrainOnce()", sandbox);
  pending[1].resolve({ ok: true, json: async () => ({ running: true, pid: 2 }) });
  await new Promise(resolve => setTimeout(resolve, 0));
  pending[0].resolve({ ok: true, json: async () => ({ running: false, pid: 1 }) });
  await new Promise(resolve => setTimeout(resolve, 0));
  if (vm.runInContext("trainStatusData.running", sandbox) !== true) {
    failed++; console.error("TRAIN_POLL_OVERLAP_FAIL: the older response won");
  } else {
    console.log("TRAIN_POLL_OVERLAP_OK");
  }
  pending.length = 0;
  vm.runInContext("pollAgentsOnce()", sandbox);
  vm.runInContext("pollAgentsOnce()", sandbox);
  pending[1].resolve({ ok: true, json: async () => ({ running: true, pid: 2 }) });
  await new Promise(resolve => setTimeout(resolve, 0));
  pending[0].resolve({ ok: true, json: async () => ({ running: false, pid: 1 }) });
  await new Promise(resolve => setTimeout(resolve, 0));
  if (vm.runInContext("agentStatusData.running", sandbox) !== true) {
    failed++; console.error("AGENT_POLL_OVERLAP_FAIL: the older response won");
  } else {
    console.log("AGENT_POLL_OVERLAP_OK");
  }
}

async function statusMessageCase() {
  // #2350: a successful reload clears the previous failure message.
  sandbox.fetch = async url => {
    const path = String(url);
    if (path === "/api/trainers") {
      return { ok: true, status: 200, json: async () => (
        { editable: true, fields: [], presets: [], ws_url: "ws://x", checkpoints: [] }) };
    }
    if (path === "/api/plugins") {
      return { ok: true, status: 200, json: async () => (
        { editable: true, plugins: [{ name: "p1", config_schema: {} }] }) };
    }
    return { ok: true, status: 200, json: async () => ({}) };
  };
  vm.runInContext('trainMsg("could not load training options: boom", "bad")', sandbox);
  await vm.runInContext("loadTrainers()", sandbox);
  if (els["trainMsg"]._text !== "") {
    failed++; console.error("FAIL stale trainers error survived: " + els["trainMsg"]._text);
  }
  vm.runInContext('pluginMsg("could not load plugins: boom", "bad")', sandbox);
  await vm.runInContext("loadPlugins()", sandbox);
  if (els["pluginMsg"]._text !== "") {
    failed++; console.error("FAIL stale plugins error survived: " + els["pluginMsg"]._text);
  }
  console.log("STALE_LOAD_MESSAGE_OK");
}

function tabCase() {
  // Dispatch the keydown on a real tab stub: the handler walks the tabEls it
  // captured at load time, calls next.click() and next.focus(), and the click
  // handler owns the aria-selected / tabindex swap.
  vm.runInContext("lastState = null", sandbox);
  for (const t of stubTabs) {
    const selected = t.dataset.tab === "overview";
    t._attrs["aria-selected"] = selected ? "true" : "false";
    t._attrs["tabindex"] = selected ? "0" : "-1";
    t.focused = false;
  }
  const keyCase = (from, key, want) => {
    const ev = { key: key, defaultPrevented: false,
      preventDefault() { this.defaultPrevented = true; } };
    stubTabs[from].fire("keydown", ev);
    const next = stubTabs[want];
    const prev = stubTabs[from];
    if (!ev.defaultPrevented) {
      failed++; console.error("FAIL tab " + key + " did not preventDefault");
    }
    if (next._attrs["aria-selected"] !== "true" || next._attrs["tabindex"] !== "0") {
      failed++; console.error("FAIL tab " + key + " did not select " + next.dataset.tab);
    }
    if (prev._attrs["aria-selected"] !== "false" || prev._attrs["tabindex"] !== "-1") {
      failed++; console.error("FAIL tab " + key + " left " + prev.dataset.tab + " selected");
    }
    if (!next.focused) {
      failed++; console.error("FAIL tab " + key + " did not focus " + next.dataset.tab);
    }
    if (vm.runInContext("activeTab", sandbox) !== next.dataset.tab) {
      failed++; console.error("FAIL tab " + key + " activeTab drift");
    }
    if (stubTabs.filter(t => t._attrs["aria-selected"] === "true").length !== 1) {
      failed++; console.error("FAIL tab " + key + " left multiple tabs selected");
    }
  };
  keyCase(0, "ArrowRight", 1);
  keyCase(1, "ArrowLeft", 0);
  keyCase(5, "Home", 0);
  keyCase(2, "End", 13);
  console.log("TAB_KEYS_OK");
}

async function activityStreamRestartCase() {
  // A restart resets the server's activity_seq while the client still holds
  // a high-water mark: the first post-restart frame has a lower seq and must
  // reset the cursor, not be dropped as a duplicate (#932).
  const sources = [];
  sandbox.EventSource = function (url) {
    this.url = url;
    this.readyState = 1;
    this.close = () => { this.closed = true; };
    sources.push(this);
  };
  sandbox.EventSource.CLOSED = 2;
  vm.runInContext("actMaxSeq = 9; actData = []; actSource = null; actStream()", sandbox);
  const src = sources[sources.length - 1];
  if (!src || src.url !== "/api/activity/stream?since=9") {
    failed++; console.error("FAIL activity stream cursor url: " + (src && src.url));
  }
  const frame = seq => ({ data: JSON.stringify({
    seq: seq, time: "t", name: "A", level: 2, cmd: "gather",
  }) });
  src.onmessage(frame(1));
  if (vm.runInContext("actMaxSeq", sandbox) !== 1 ||
      vm.runInContext("actData.length", sandbox) !== 1) {
    failed++; console.error("FAIL activity restart frame dropped: seq=" +
      vm.runInContext("actMaxSeq", sandbox) + " rows=" +
      vm.runInContext("actData.length", sandbox));
  }
  src.onmessage(frame(2));
  if (vm.runInContext("actMaxSeq", sandbox) !== 2 ||
      vm.runInContext("actData.length", sandbox) !== 2) {
    failed++; console.error("FAIL activity post-restart events dropped");
  }
  src.onmessage(frame(2));
  if (vm.runInContext("actData.length", sandbox) !== 2) {
    failed++; console.error("FAIL activity duplicate no longer deduped");
  }
  // A 503 fails the EventSource for good (readyState CLOSED): the dead object
  // must be released so the next poll opens a fresh stream (#1521).
  if (typeof src.onerror !== "function") {
    failed++; console.error("FAIL activity stream has no error handler");
  } else {
    src.readyState = 0;  // CONNECTING: a dropped stream retries by itself
    src.onerror();
    if (vm.runInContext("actSource", sandbox) !== src) {
      failed++; console.error("FAIL activity stream dropped while reconnecting");
    }
    src.readyState = sandbox.EventSource.CLOSED;
    sandbox.fetch = async () => ({ status: 200 });
    src.onerror();
    if (vm.runInContext("actSource", sandbox) !== null || !src.closed) {
      failed++; console.error("FAIL dead activity stream not released");
    }
    // #1898: no rebuild until the probe says the failure was retryable.
    vm.runInContext("actStream()", sandbox);
    if (sources.length !== 1) {
      failed++; console.error("FAIL activity stream reopened before the probe");
    }
    await null;
    await null;
    vm.runInContext("actStream()", sandbox);
    if (sources.length !== 2 || vm.runInContext("actSource", sandbox) !== sources[1]) {
      failed++; console.error("FAIL activity stream did not reconnect");
    }
    // A 403 is permanent: the poll must not open another stream.
    const refused = sources[1];
    refused.readyState = sandbox.EventSource.CLOSED;
    sandbox.fetch = async () => ({ status: 403 });
    refused.onerror();
    await null;
    await null;
    vm.runInContext("actStream()", sandbox);
    if (sources.length !== 2) {
      failed++; console.error("FAIL activity stream reopened after a 403");
    }
  }
  // #1959: the DNS root dot is the same loopback host the server accepts.
  sandbox.location.hostname = "localhost.";
  vm.runInContext("actSource = null; actStreamBlocked = false", sandbox);
  vm.runInContext("actStream()", sandbox);
  if (sources.length !== 3) {
    failed++; console.error("FAIL activity stream refused localhost.");
  }
  sandbox.location.hostname = "127.0.0.1";
  console.log("ACTIVITY_SSE_RESTART_OK");
}

function auditRenderCase() {
  // #1795: a commission row without a timestamp renders "-", not "- ago".
  vm.runInContext("renderCommissions", sandbox)([
    { id: 9, target: "wolf", required_kills: 1, reward_gold: 1, reward_xp: 1,
      poster: "P", status: "open", created_ts: 0 },
  ]);
  const cHtml = els["commissions"]._html;
  if (cHtml.includes("- ago")) {
    failed++; console.error("FAIL commission without a timestamp: " + cHtml);
  }
  if (!cHtml.includes("<td>-</td>")) {
    failed++; console.error("FAIL commission timestamp cell: " + cHtml);
  }
  // #1796: the empty marker only when nothing else is rendered.
  vm.runInContext("renderRooms", sandbox)([
    { id: "a", name: "Gold Room", players: [], npcs: [], items: [], gold: 5, exits: [] },
    { id: "b", name: "Exit Room", players: [], npcs: [], items: [], gold: 0,
      exits: [{ dir: "north", to: "x", to_name: "X" }] },
    { id: "c", name: "Empty Room", players: [], npcs: [], items: [], gold: 0, exits: [] },
  ]);
  const rHtml = els["rooms"]._html;
  const empties = (rHtml.match(/class="empty"/g) || []).length;
  if (empties !== 1) {
    failed++; console.error("FAIL empty markers=" + empties);
  }
  if (!rHtml.includes("5 gold (death drop)") || !rHtml.includes("north -> X")) {
    failed++; console.error("FAIL room tags missing");
  }
  // #1794: a failed trainers load leaves an empty form; Start stays disabled
  // and a click posts nothing.
  vm.runInContext(
    "trainData = {editable: true, ws_url: 'ws://x', error: 'launcher unavailable'};" +
      "trainStatusData = {running: false}; renderTrainStatus()",
    sandbox
  );
  if (els["trainStart"].disabled !== true) {
    failed++; console.error("FAIL Start enabled after a failed trainers load");
  }
  // Stop only signals the child, so a degraded trainers payload must not
  // take away the only control over a running job.
  vm.runInContext("trainStatusData = {running: true}; renderTrainStatus()", sandbox);
  if (els["trainStop"].disabled !== false) {
    failed++; console.error("FAIL Stop disabled by a failed trainers load");
  }
  vm.runInContext("trainStatusData = {running: false}; renderTrainStatus()", sandbox);
  const posted = [];
  sandbox.fetch = async url => {
    posted.push(String(url));
    return { ok: true, json: async () => ({ ok: true }) };
  };
  vm.runInContext("startTraining()", sandbox);
  if (posted.some(url => url.includes("/api/train/start"))) {
    failed++; console.error("FAIL Start posted after a failed trainers load");
  }
  // #1793: the loopback-only activity stream is never opened off-box, where
  // its 403 is permanent and indistinguishable from the retryable 503.
  const sources = [];
  sandbox.EventSource = function (url) {
    this.url = url;
    this.readyState = 1;
    this.close = () => {};
    sources.push(this);
  };
  sandbox.EventSource.CLOSED = 2;
  vm.runInContext("actSource = null; actStreamBlocked = false", sandbox);
  sandbox.location.hostname = "192.168.1.20";
  vm.runInContext("actStream()", sandbox);
  if (sources.length !== 0) {
    failed++; console.error("FAIL off-box activity stream opened");
  }
  sandbox.location.hostname = "127.0.0.2";
  vm.runInContext("actStream()", sandbox);
  if (sources.length !== 1) {
    failed++; console.error("FAIL loopback activity stream missing");
  }
  console.log("AUDIT_RENDER_OK");
}

configCase().then(dashboardDefectCase).then(geoCase).then(arenaFollowLifecycleCase).then(arenaFollowRewatchCase).then(arenaFollowStaleCase).then(arenaFollowOverlapCase).then(pollOverlapCase).then(statusMessageCase).then(tabCase).then(activityStreamRestartCase).then(auditRenderCase).then(() => {
  if (failed) {
    console.error("PROVE_FAIL (" + failed + ")");
    process.exitCode = 1;
    return;
  }
  console.log("PROVE_OK (live+empty+idempotent+seq+sortflip+recipe+chain+readouts+steam+commissions+guilds+hover+theme+runs+config+arena-follow+arena-follow-rewatch+tabs+activity-sse-restart)");
}).catch(e => {
  console.error("SMOKE_THREW " + ((e && e.stack) || e));
  process.exit(1);
});
