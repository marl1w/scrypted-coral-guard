// Executes the review page's script in a minimal fake DOM (node vm, stubbed fetch) and reports what happened: Load more / empty messages for the three lists
// and the Filter menu (open/close, keyboard, choices, summary words, reset, URL hash). usage: node ui_harness.js <path to ui.html>  -> JSON on stdout
const fs = require("fs"), vm = require("vm");
const html = fs.readFileSync(process.argv[2], "utf8");
const script = /<script>([\s\S]*)<\/script>/.exec(html)[1];
const head = html.slice(0, html.indexOf("<script>"));

function boot(hash) {
  const doc = { _l: {}, activeElement: null };
  class El {
    constructor(tag) { this.tagName = String(tag).toUpperCase(); this.children = []; this.hidden = false; this.className = ""; this._text = ""; this.style = {}; this.dataset = {}; this.value = ""; this.attrs = {}; this._l = {}; this.parent = null;
      const self = this; this.classList = { add: c => { if (!self.className.split(" ").includes(c)) self.className = (self.className + " " + c).trim() }, remove: c => { self.className = self.className.split(" ").filter(x => x !== c).join(" ") }, contains: c => self.className.split(" ").includes(c) }; }
    get textContent() { return this._text + this.children.map(c => c.textContent).join("") }
    set textContent(v) { this._text = String(v); this.children = [] }
    appendChild(c) { c.parent = this; this.children.push(c); return c }
    replaceChildren(...c) { this.children = c; this._text = "" }
    setAttribute(k, v) { this.attrs[k] = String(v) }
    getAttribute(k) { return this.attrs[k] === undefined ? null : this.attrs[k] }
    insertRow() { const r = new El("tr"); this.children.push(r); r.insertCell = () => { const c = new El("td"); r.children.push(c); return c }; return r }
    querySelectorAll() { return [] }
    addEventListener(t, f) { (this._l[t] = this._l[t] || []).push(f) }
    focus() { doc.activeElement = this }
    contains(o) { for (let n = o; n; n = n.parent) if (n === this) return true; return false }
    set innerHTML(v) { throw new Error("innerHTML is not allowed") }
  }
  const ids = {};
  for (const m of head.matchAll(/<(\w+)([^>]*)>/g)) {
    const id = /\sid="([^"]+)"/.exec(m[2]); if (!id) continue;
    const e = new El(m[1]); e.id = id[1]; e.hidden = /\shidden(\s|$|=)/.test(m[2]); ids[id[1]] = e;
  }
  const initial = { more: ids.more.hidden, empty: ids.empty.hidden, noReviewedTab: !("reView" in ids) && !("tRe" in ids) };
  const state = { responder: () => ({ total: 0, items: [], cameras: [], rows: [], totals: {}, days: [], groups: [] }), calls: [], hash: [] };
  Object.assign(doc, { querySelector: s => (s[0] === "#" ? ids[s.slice(1)] || new El("x") : new El("x")), querySelectorAll: () => [], createElement: t => new El(t),
    createTextNode: t => { const e = new El("#text"); e._text = String(t); return e }, createElementNS: (ns, t) => new El(t),
    addEventListener(t, f) { (this._l[t] = this._l[t] || []).push(f) }, removeEventListener(t, f) { this._l[t] = (this._l[t] || []).filter(x => x !== f) } });
  const ctx = vm.createContext({ document: doc, console, URLSearchParams, Promise, Date, Math, JSON, Number, String, Array, Set, Object, RegExp, Image: function () {}, setTimeout, encodeURIComponent,
    location: { hash: hash || "" }, history: { replaceState: (a, b, h) => state.hash.push(String(h)) },
    fetch: url => { state.calls.push(String(url)); const body = state.responder(String(url)); return Promise.resolve({ ok: true, json: () => Promise.resolve(body) }) } });
  return { El, ids, doc, ctx, state, initial, script: () => vm.runInContext(script, ctx) };
}
const tick = () => new Promise(r => setTimeout(r, 5));
const meta = i => ({ id: "ep-" + String(i).padStart(6, "0"), camera: "cam", display_name: "Cam", start_ms: 1000 + i, end_ms: 2000 + i, mode: "shadow", kind: "camera", outcome: "confirmed", groups: ["person"], label: null, frames: [], status: "closed" });
const page = (n, total) => ({ total, items: Array.from({ length: n }, (_, i) => meta(i)) });
const SUMMARY = { cameras: [{ camera: "garden_1", display_name: "Garden" }, { camera: "door_2", display_name: "Door" }], totals: { events: 9, closed: 8, ongoing: 1, reviewable: 2, reviewed: 6, correct: 4, false_alarm: 1, missed: 1, wrong_class: 0, precision: 0.6667 }, rows: [], days: [], groups: [] };

(async () => {
  const out = { scenarios: {} };
  const B = boot(""); B.state.responder = u => (u.includes("summary") ? SUMMARY : page(0, 0));
  B.script(); await tick(); await tick();
  const { ids, ctx, state } = B;
  const run = async code => { await vm.runInContext(code, ctx); await tick(); await tick() };
  const ev = code => vm.runInContext(code, ctx);
  out.initial = B.initial;

  // ---- Load more / empty message per list ----
  const lists = [
    ["events", "#more", "empty", "load(true)", "load(false)", u => u.startsWith("v1/journal?") && !u.includes("labelled") && !u.includes("summary") && !u.includes("next"), 24],
  ];
  for (const [name, more, emptyId, first, next, match, limit] of lists) {
    const btn = ids[more.slice(1)], empty = ids[emptyId], res = {};
    btn.hidden = false;
    const set = (n, t) => { state.responder = u => (match(u) ? page(n, t) : u.includes("summary") ? SUMMARY : {}) };
    set(0, 0); await run(first); res.empty = { hidden: btn.hidden, emptyShown: !empty.hidden };
    set(limit, limit * 2 + 5); await run(first); res.firstPage = { hidden: btn.hidden, emptyShown: !empty.hidden };
    set(limit, limit * 2 + 5); await run(next); res.middlePage = { hidden: btn.hidden };
    set(5, limit * 2 + 5); await run(next); res.lastPage = { hidden: btn.hidden };
    set(limit, limit); await run(first); res.exactlyOnePage = { hidden: btn.hidden };
    set(0, 0); await run(first); await run(next); await run(next); res.emptyThenMoreClicks = { hidden: btn.hidden, emptyShown: !empty.hidden };
    out.scenarios[name] = res;
  }
  state.responder = u => (u.includes("summary") ? SUMMARY : page(0, 0));
  await run("load(true)"); await run("load(false)");
  out.eventsGridChildren = ids.grid.children.length;

  // ---- Filter menu ----
  state.responder = u => (u.includes("summary") ? SUMMARY : page(0, 0));
  await run("cams()");
  const bar = ids.evBar.children[0], wrap = bar.children[0], btn = wrap.children[0], menu = wrap.children[1], stateEl = bar.children[1];
  const labelsOf = () => menu.children.filter(c => c.tagName === "BUTTON").map(b => b.textContent);
  const fire = (el, type, e) => { e.preventDefault = () => {}; for (const f of el._l[type] || []) f(e) };
  const m = out.menu = {};
  m.initial = { menuHidden: menu.hidden, expanded: btn.getAttribute("aria-expanded"), stateHidden: stateEl.hidden, text: btn.textContent };
  btn.onclick(); m.open = { menuHidden: menu.hidden, expanded: btn.getAttribute("aria-expanded"), focusOnChecked: B.doc.activeElement && B.doc.activeElement.getAttribute("aria-checked") === "true", labels: labelsOf() };
  m.groupsEvents = JSON.parse(ev('JSON.stringify(groupsFor("ev").map(g=>g.id))')); 
  m.groupsSummary = JSON.parse(ev('JSON.stringify(groupsFor("su").map(g=>g.id))')); m.groupsValidate = JSON.parse(ev('JSON.stringify(groupsFor("va").map(g=>g.id))'));
  m.cameraOptions = JSON.parse(ev('JSON.stringify(groupsFor("ev")[0].options)'));
  // keyboard
  const items = []; for (const c of menu.children) { if (c.tagName === "BUTTON") items.push(c); else if (c.tagName === "LABEL") items.push(c.children[1]) }      // buttons and date inputs, in order
  const first = items[0], last = items[items.length - 1];
  fire(wrap, "keydown", { key: "ArrowDown" }); const afterDown = B.doc.activeElement;
  fire(wrap, "keydown", { key: "End" }); const atEnd = B.doc.activeElement;
  fire(wrap, "keydown", { key: "ArrowDown" }); const wrapDown = B.doc.activeElement;                 // past the last item: back to the first
  fire(wrap, "keydown", { key: "Home" }); const atHome = B.doc.activeElement;
  fire(wrap, "keydown", { key: "ArrowUp" }); const wrapUp = B.doc.activeElement;                      // above the first item: the last
  m.keyboard = { down: afterDown === items[1], end: atEnd === last, wrapDown: wrapDown === first, home: atHome === first, wrapUp: wrapUp === last, items: items.length };
  fire(wrap, "keydown", { key: "Escape" }); m.escape = { menuHidden: menu.hidden, focusOnButton: B.doc.activeElement === btn };
  btn.onclick(); fire(wrap, "keydown", { key: "Tab" }); m.tab = { menuHidden: menu.hidden };
  btn.onclick(); for (const f of B.doc._l.pointerdown || []) f({ target: ids.grid }); m.outside = { menuHidden: menu.hidden };
  // choices
  const pick = (text, nth = 0) => { btn.onclick(); const b = menu.children.filter(c => c.tagName === "BUTTON" && c.textContent === text)[nth]; b.onclick(); };
  state.calls.length = 0; state.hash.length = 0;
  pick("Garden"); await tick(); await tick();
  m.camera = { filter: ev("F.ev.camera"), menuHidden: menu.hidden, request: state.calls.some(u => u.startsWith("v1/journal?") && u.includes("camera=garden_1")), hash: state.hash[state.hash.length - 1] || "", summary: btn.title, chips: stateEl.children.length };
  pick("person"); pick("7 days");
  m.words = { summary: btn.title, chips: stateEl.children.map(c => c.children[0].textContent), shared: ev('summaryOf("va")'), stateHidden: stateEl.hidden, dotShown: !btn.children[2].hidden, filter: ev("JSON.stringify(F.ev)"), hash: state.hash[state.hash.length - 1],
              requestHasAll: state.calls.some(u => u.includes("camera=garden_1") && u.includes("group=person") && u.includes("from=")) };
  pick("confirmed");
  m.outcome = { filter: ev("F.ev.outcome"), request: state.calls.some(u => u.includes("outcome=confirmed")) };
  btn.onclick(); const labelsBefore = labelsOf(); m.hasReset = labelsBefore.includes("Reset"); fire(wrap, "keydown", { key: "Escape" });
  pick("Reset"); await tick(); await tick();
  m.reset = { filter: ev("JSON.stringify(F.ev)"), stateHidden: stateEl.hidden, dotHidden: btn.children[2].hidden, summary: btn.title, hash: state.hash[state.hash.length - 1] };
  // each active filter is a chip with its own remove button
  pick("Garden"); pick("person"); await tick();
  stateEl.children[0].children[1].onclick(); await tick(); await tick();
  m.chipRemove = { filter: ev("JSON.stringify(F.ev)"), chips: stateEl.children.map(c => c.children[0].textContent), hash: state.hash[state.hash.length - 1] };
  pick("Reset"); await tick();
  // date fields override the period
  btn.onclick(); const dates = menu.children.filter(c => c.tagName === "LABEL"); dates[0].children[1].value = "2026-10-01"; dates[0].children[1].onchange();
  m.dates = { filter: ev("F.ev.from"), summary: btn.title }; fire(wrap, "keydown", { key: "Escape" }); pick("Reset");
  // summary tab: its default period is 7 days (not shown), another choice is
  m.summaryDefault = ev('summaryOf("su")'); ev('F.su.period="14d"'); m.summaryChoice = ev('summaryOf("su")'); ev('F.su.period="all"');
  // the Events recap: one compact row of metrics
  await run("recap()"); m.recap = ids.evRecap.children.map(c => c.children.map(x => x.textContent).join(" "));
  // validate and summary requests use their own filters
  ev('F.va.camera="door_2";F.va.category="vehicle"'); state.calls.length = 0; await run("vLoad(null,false)");
  m.validateRequest = state.calls.find(u => u.startsWith("v1/journal/next")) || "";
  ev('F.va.camera="";F.va.category=""');

  // ---- hash persistence: a reload keeps the filters and the tab ----
  const B2 = boot("#t=re&re.camera=door_2&re.label=missed&su.category=animal&ev.from=2026-10-01&ev.period=bogus&va.to=garbage");
  B2.state.responder = u => (u.includes("summary") ? SUMMARY : page(0, 0));
  B2.script(); await tick(); await tick();
  const c2 = code => vm.runInContext(code, B2.ctx);
  out.hash = { tab: c2("TAB"), ev: JSON.parse(c2("JSON.stringify(F.ev)")), same: c2("F.ev===F.va&&F.va===F.su"), eventsShown: !B2.ids.evView.hidden,
    summaryText: c2('summaryOf("ev")'), summaryOfSummaryTab: c2('summaryOf("su")'),
    request: B2.state.calls.some(u => u.startsWith("v1/journal?") && u.includes("camera=door_2") && u.includes("label=missed")) };
  // ---- Validate (0.4.0): Previous/Next with the place in the walk, pending choices kept, a validated entry shows its verdict and Change ----
  const B3 = boot("#t=va");
  const epi = (id, label, truth) => ({ ...meta(0), id, label, truth, frames: [] });
  const walk = { "va-1": epi("va-1", null), "va-2": epi("va-2", "correct", "person") };
  B3.state.responder = u => {
    if (u.includes("summary")) return SUMMARY;
    if (u.startsWith("v1/journal/next")) { const item = u.includes("after=va-1") ? walk["va-2"] : u.includes("before=va-2") ? walk["va-1"] : walk["va-1"];
      return { item, remaining: 1, position: item.id === "va-1" ? 1 : 2, total: 2 } }
    const m = /^v1\/journal\/(va-\d)$/.exec(u); if (m) return walk[m[1]];
    return page(0, 0) };
  B3.script(); await tick(); await tick();
  const c3 = code => vm.runInContext(code, B3.ctx), r3 = async code => { await vm.runInContext(code, B3.ctx); await tick(); await tick() };
  const vrow = () => B3.ids.vBody.children.find(c => c.className === "vbar"), navText = () => vrow().children[1].children[1].textContent;
  const va = out.validate = {};
  va.first = { id: c3("V.cur.id"), nav: navText(), buttons: vrow().children[0].children.map(b => b.textContent) };
  c3('vToggle("vehicle")'); const posts0 = B3.state.calls.filter(u => u.includes("/label")).length;
  await r3("vSkip()"); va.next = { id: c3("V.cur.id"), nav: navText(), row: vrow().children[0].textContent, hasConfirm: vrow().children[0].children.some(b => /Confirm/.test(b.textContent)) };
  await r3("vChange()"); va.change = { sel: c3("V.sel.size"), confirmDisabled: !!vrow().children[0].children.find(b => /Confirm/.test(b.textContent)).disabled,
    emptyOn: vrow().children[0].children.find(b => /Empty/.test(b.textContent)).className.includes(" on") };
  await r3("vBack()"); va.back = { id: c3("V.cur.id"), sel: JSON.parse(c3("JSON.stringify([...V.sel])")), posts: B3.state.calls.filter(u => u.includes("/label")).length - posts0 };
  await r3("vBack()"); va.backAgain = { id: c3("V.cur.id"), asked: B3.state.calls.some(u => u.includes("before=va-1")) };
  c3("V.all=true"); B3.state.calls.length = 0; await r3("vLoad(null,false)"); va.allRequest = B3.state.calls.find(u => u.startsWith("v1/journal/next")) || "";

  // ---- Dataset (0.4.0): newest first with the boxes, stats, detail actions ----
  const B4 = boot("#t=ds");
  const row = (i, kind) => ({ id: String(i).padStart(20, "0"), camera: "garden_1", ts: 1e12 + i, kind, source: "verifier", label_source: "model", split: "train", boxes: 1,
    labels: kind === "person" ? [[0, .5, .5, .2, .4]] : [], dropped: kind === "negative" ? [{ cls: "person", score: 0.6, box: [.1, .1, .2, .3], why: "lookalike" }] : undefined });
  const DSR = { enabled: true, frames: 2, bytes: 3e6, max_bytes: 1e10, by_kind: { person: 1, negative: 1 }, by_source: { verifier: 2 }, by_split: { train: 2 }, by_label_source: { model: 2 },
    by_light: {}, by_camera: { garden_1: 2 }, captured: 2, total: 2, offset: 0, items: [row(1, "person"), row(2, "negative")],
    by_reason: { visit: 1, answer: 1 }, captured_by: { visit: 1 } };
  DSR.by_kind.needs_boxes = 1;
  B4.state.responder = u => (u.includes("summary") ? SUMMARY : u.startsWith("v1/dataset?") ? DSR : u.startsWith("v1/dataset/") ? { ...row(1, "person"), label_source: "human" } : page(0, 0));
  B4.script(); await tick(); await tick();
  const c4 = code => vm.runInContext(code, B4.ctx), r4 = async code => { await vm.runInContext(code, B4.ctx); await tick(); await tick() };
  const dsg = B4.ids.dsGrid, card0 = dsg.children[0];
  const ds = out.dataset = {};
  ds.list = { shown: !B4.ids.dsView.hidden, cards: dsg.children.length, request: B4.state.calls.find(u => u.startsWith("v1/dataset?")) || "",
    boxLabels: card0.children[0].children[1].children.map(b => b.textContent), dropped: dsg.children[1].children[0].children[1].children.map(b => [b.textContent, b.style.borderStyle]),
    stats: B4.ids.dsStats.children.map(c => c.textContent), filters: B4.ids.dsBar.children.map(c => c.tagName), more: B4.ids.dsMore.hidden, empty: B4.ids.dsEmpty.hidden };
  await r4("dsOpen(0)"); ds.detail = { on: B4.ids.dsDetail.classList.contains("on"), text: B4.ids.dsDetail.textContent };
  B4.state.calls.length = 0; const key = k => { for (const f of B4.doc._l.keydown || []) f({ key: k, target: {}, preventDefault() {} }) };
  key("p"); await tick(); await tick(); ds.kindPost = B4.state.calls.slice();
  key("d"); ds.armed = /Delete this frame/.test(B4.ids.dsDetail.textContent); key("Escape"); ds.disarmed = !/Delete this frame/.test(B4.ids.dsDetail.textContent);
  B4.state.calls.length = 0; key("h"); await tick(); await tick(); await tick(); ds.confirm = { calls: B4.state.calls.slice(), cur: c4("DS.cur") };
  ds.boxBody = { needs: c4('DS.row={kind:"needs_boxes",labels:[]};JSON.stringify(dsBoxBody([[10,.5,.5,.1,.1]]))'),
    needsPerson: c4('JSON.stringify(dsBoxBody([[10,.5,.5,.1,.1],[0,.2,.2,.1,.3]]))'), plain: c4('DS.row={kind:"person",labels:[]};JSON.stringify(dsBoxBody([[0,.5,.5,.1,.1]]))') };
  console.log(JSON.stringify(out));
})().catch(e => { console.error(e); process.exit(1) });
