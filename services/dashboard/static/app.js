/* Stack dashboard page. No libraries. Every value from the server goes into the page with textContent, never as HTML.
   A left sidebar (sections with live counts and status dots, the GPU holder and VRAM at its foot; a bottom tab bar on a phone), a top
   bar (health line, state word, refresh tick, range picker) and a grid of panels on three surface levels. Overview: decode and prefill
   speed over time, the VRAM map, the model state strip, host tiles with bar sparklines, per model residency lanes, a journal, recent
   requests with a tokens chart. A click on a request or a model opens a drawer with its full record. History comes from the server's
   recorder (/api/history), the live state from /api/state.
   Colour encodes meaning. Amber is the accent (the decode hero follows the model's state), cyan is prefill, yellow and red are trouble,
   four kind colours (speech, text, render, lease) mark every model, and each host tile has its own muted hue.
   An overlay adds tabs, workloads, kinds and panels with /plugins.js (dash_plugins.py, README "Plugins"). */
"use strict";

// The overlay's page plugins: each pushes an object onto window.DASH_PLUGINS (keys below, where they are used).
const PLUGINS = (typeof window !== "undefined" && window.DASH_PLUGINS) || [];
const plugCall = (key, ...args) => PLUGINS.flatMap((p) => (typeof p[key] === "function" ? [].concat(p[key](...args) || []) : []));

// [id, label, the server parts this tab reads in depth, the raw parts whose trouble flags the tab, section]
const TABS = [
  ["overview", "Overview", "", ["builds"], "Stack"],
  ["gpu", "GPU & Host", "", [], "Stack"],
  ["events", "Events", "", [], "Stack"],
  ["speech", "Speech", "router", [], "Workloads"],
  ["text", "Text", "", [], "Workloads"],
  ["voice", "Voice", "", [], "Workloads"],
  ["llama-swap", "llama-swap", "router,leases", ["llama-swap", "leases", "router"], "Infra"],
  ["services", "Services", "", ["services"], "Infra"],
  ["requests", "Requests", "", [], "hidden"],
];
// plugins: tabs ([id, label, deep parts, flag parts, section], added after the last tab of their section) and flags ({tab: [parts]})
for (const p of PLUGINS) for (const t of p.tabs || []) TABS.splice(TABS.map((x) => x[4]).lastIndexOf(t[4]) + 1, 0, t);
for (const p of PLUGINS) for (const [id, parts] of Object.entries(p.flags || {})) { const t = TABS.find((x) => x[0] === id); if (t) t[3].push(...parts); }
const PHONE_TABS = PLUGINS.reduce((a, p) => p.phoneTabs || a, ["overview", "speech", "llama-swap", "services"]);
// what belongs to each workload tab: llama-swap models by group or name, systemd units and llama-swap managed services by name
const WL = {
  speech: { title: "Speech", kind: "speech", model: (m, g) => g === "asr" || g === "speakers" || m === "auto", svc: /^(router|preprocess|parakeet|speakers|asr)/ },
  text: { title: "Text", kind: "text", model: (m, g) => g === "text" || /embed|rerank/.test(m), svc: /^(text|embed|rerank)/ },
  voice: { title: "Voice", kind: "speech", model: (m, g) => g === "voice", svc: /^(tts|voice)/ },
};
for (const p of PLUGINS) Object.assign(WL, p.workloads || {});   // plugins: workloads ({id: {title, kind, model(m, g), svc}})
const ICONS = {
  overview: ["M2.5 2.5h4.5v4.5H2.5z", "M9 2.5h4.5v4.5H9z", "M2.5 9h4.5v4.5H2.5z", "M9 9h4.5v4.5H9z"],
  gpu: ["M3 4h10v8H3z", "M6 7h4v2H6z", "M5 2v2M8 2v2M11 2v2M5 12v2M8 12v2M11 12v2"],
  events: ["M3 4h10", "M3 8h10", "M3 12h6"],
  requests: ["M3 4h10", "M3 8h10", "M3 12h6"],
  speech: ["M2 8h1M5 5v6M8 3v10M11 5v6M14 8h-1"],
  text: ["M3 3h10M8 3v10M6 13h4"],
  voice: ["M8 2a2 2 0 012 2v4a2 2 0 01-4 0V4a2 2 0 012-2z", "M4.5 8a3.5 3.5 0 007 0M8 11.5V14"],
  "llama-swap": ["M3 5h9l-2-2M13 11H4l2 2"],
  services: ["M2.5 3h11v4h-11z", "M2.5 9h11v4h-11z", "M4.8 5h.01", "M4.8 11h.01"],
};
for (const p of PLUGINS) Object.assign(ICONS, p.icons || {});   // plugins: icons ({id: [svg path, ...]})
const RANGES = ["15m", "1h", "6h", "24h"];
const POLL_MS = 3000;
const HIST_POLL_MS = 10000;
const HIST_KEY = "dash-history-v2";
const RANGE_KEY = "dash-range";
const HIST_S = 15 * 60;
const PILLS = 30;
const CELL_MIB = 64;
const $ = (id) => document.getElementById(id);
let state = null, fetchedAt = 0, failing = false, pending = null;
let slots = null, slotBusy = false;
let hdata = null, hfailing = false, hbusy = false, h24 = null;
const H24 = () => (range === "24h" ? hdata : h24);
let range = "1h";
let reqFilter = "all", reqLimit = 50, evFilter = "default", evSearch = "", ovLimit = 15;
const wlLimit = {};
let sel = null;   // the open drawer: { type: "req", id, ts } or { type: "model", name }
try { const r = localStorage.getItem(RANGE_KEY); if (RANGES.includes(r)) range = r; } catch (e) { /* storage blocked */ }
let current = (location.hash || "#overview").slice(1);
if (current === "models") current = "llama-swap";
if (!TABS.some((t) => t[0] === current)) current = "overview";
const openDetails = new Set();

/* ---------------------------------------------------------------- DOM helpers */
function el(tag, cls, ...kids) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  for (const k of kids.flat(Infinity)) {
    if (k == null || k === false || k === "") continue;
    n.append(k.nodeType ? k : document.createTextNode(String(k)));
  }
  return n;
}
const div = (cls, ...k) => el("div", cls, ...k);
const span = (cls, ...k) => el("span", cls, ...k);
const SVGNS = "http://www.w3.org/2000/svg";
function svg(tag, attrs) { const n = document.createElementNS(SVGNS, tag); for (const [k, v] of Object.entries(attrs || {})) n.setAttribute(k, v); return n; }
const unit = (u) => el("small", "u", u);   // a unit: smaller and dimmer than its value
function icon(name) {
  const s = svg("svg", { viewBox: "0 0 16 16", class: "ic", "aria-hidden": "true" });
  for (const d of ICONS[name]) s.append(svg("path", { d, fill: "none", stroke: "currentColor", "stroke-width": "1.4", "stroke-linecap": "round", "stroke-linejoin": "round" }));
  return s;
}

/* ---------------------------------------------------------------- formatting */
function bytes(n, digits) {
  if (n == null || isNaN(n)) return "n/a";
  const u = ["B", "KB", "MB", "GB", "TB"];
  let i = 0, v = Number(n);
  while (v >= 1000 && i < u.length - 1) { v /= 1000; i++; }
  const d = digits != null ? Math.min(digits, v >= 10 || i === 0 ? 0 : digits) : (v < 10 && i > 0 ? 1 : 0);
  return `${v.toFixed(d)} ${u[i]}`;
}
function gb(mbv) { if (mbv == null) return "n/a"; const v = mbv / 1024; return v < 0.05 ? "0" : v >= 10 ? (Number.isInteger(Math.round(v * 10) / 10) ? String(Math.round(v)) : v.toFixed(1)) : v.toFixed(1); }
const gib = (b) => (b / 2 ** 30);
const g1 = (v) => (v >= 100 ? v.toFixed(0) : v.toFixed(1));
function two(a, ua, b, ub) { return b ? `${a} ${ua} ${b} ${ub}` : `${a} ${ua}`; }   // "21 m", not "21 m 0 s"
function dur(s) {   // to the second under an hour, for running timers
  if (s == null || isNaN(s) || s < 0) return "n/a";
  s = Math.round(s);
  if (s < 60) return `${s} s`;
  if (s < 3600) return two(Math.floor(s / 60), "m", s % 60, "s");
  return short(s);
}
function short(s) {   // rounded, for glances
  if (s == null || isNaN(s) || s < 0) return "n/a";
  if (s < 60) return `${Math.round(s)} s`;
  if (s < 3600) return `${Math.floor(s / 60)} m`;
  if (s < 86400) return two(Math.floor(s / 3600), "h", Math.floor((s % 3600) / 60), "m");
  return two(Math.floor(s / 86400), "d", Math.floor((s % 86400) / 3600), "h");
}
const nowS = () => (state ? state.ts : Date.now() / 1000);
function ago(epoch) { return epoch ? `${short(nowS() - epoch)} ago` : "n/a"; }
function hm(epoch) { return new Date(epoch * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", hour12: false }); }
function hms(epoch) { return new Date(epoch * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false }); }
function clock(epoch) { return epoch ? new Date(epoch * 1000).toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", hour12: false }) : "n/a"; }
function pct(n, d = 0) { return n == null ? "n/a" : `${Number(n).toFixed(d)} %`; }
const thou = (n) => (n == null ? "n/a" : Math.round(n).toLocaleString("en-US"));
function lvl(p, warn, err) { return p >= err ? "error" : p >= warn ? "warn" : "calm"; }
const TROUBLE = (s) => s === "warn" || s === "error";
const worst = (list) => (list.includes("error") ? "error" : list.includes("warn") ? "warn" : "ok");
const sentence = (s) => (s ? s.charAt(0).toUpperCase() + s.slice(1) : "");
const stateWord = (st) => ({ ok: "up", idle: "idle", stopped: "idle", warn: "check", error: "down" }[st] || st);
const ctxK = (n) => (n >= 1024 && n % 1024 === 0 ? `${n / 1024}k` : kfmt(n));
const kfmt = (n) => (n >= 1000 ? `${(n / 1000).toFixed(n >= 10000 ? 0 : 1)}k` : String(Math.round(n)));
const liveSlot = (model) => (slots && slots.available && (!model || slots.model === model) ? slots : null);
const wholeLease = () => ((state && state.tabs.leases && state.tabs.leases.gpu_leases) || []).find((l) => l.kind !== "voice" && !l.ended);
const routerNote = () => (wholeLease() ? `CPU only · kept up by the ${wholeLease().kind} lease` : "CPU only");
const dn = (m) => (m === "auto" ? "speech router" : m);
const jobId = (s) => { const m = /([0-9a-f]{4,})$/.exec(String(s || "")); return m ? m[1] : String(s || ""); };
const idSpan = (s) => { const x = span("", jobId(s)); if (jobId(s) !== s) x.title = s; return x; };
const pulseWord = (P) => (P.word === "Working" ? "Generating" : P.word || "Idle");
const modelWord = (st) => ({ ready: "Loaded", starting: "Loading", loading: "Loading", stopping: "Unloading" }[st] || (st ? stateWord(st) : "Not loaded"));
const median = (a) => { const s = a.filter((x) => x > 0).sort((x, y) => x - y); return s.length ? s[Math.floor(s.length / 2)] : null; };
function niceMax(v) {
  if (!(v > 0)) return 1;
  const p = 10 ** Math.floor(Math.log10(v)), f = v / p;
  return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 2.5 ? 2.5 : f <= 5 ? 5 : 10) * p;
}
const rangeS = () => ({ "15m": 900, "1h": 3600, "6h": 21600, "24h": 86400 }[range]);

/* what kind of GPU work a llama-swap group is; one hue per kind marks every model on the page */
// plugins: kindOfGroup ({group: kind}), kindLabel ({kind: label}), modelKinds ({name prefix: kind})
const KIND_OF_GROUP = Object.assign({ asr: "speech", speakers: "speech", voice: "speech", text: "text" }, ...PLUGINS.map((p) => p.kindOfGroup || {}));
const KIND_LABEL = Object.assign({ speech: "speech", text: "text", render: "render", lease: "lease", other: "other", manual: "manual" }, ...PLUGINS.map((p) => p.kindLabel || {}));
const KINDS = ["speech", "text", "render", "lease", "other"];
const MODEL_KINDS = Object.assign({}, ...PLUGINS.map((p) => p.modelKinds || {}));
const kindOf = (group) => KIND_OF_GROUP[group] || "other";
function kindMap() {
  const sw = (state && state.tabs["llama-swap"]) || {};
  const map = {};
  for (const g of sw.groups || []) for (const m of g.members || []) map[m.model] = kindOf(g.name);
  for (const r of sw.running || []) if (r.group) map[r.model] = kindOf(r.group);
  map.auto = "speech";   // the speech router, whatever group lists it
  return map;
}
function kindFor(model, map) {
  const m = map || kindMap();
  if (m[model]) return m[model];
  if (String(model).startsWith("manual")) return "manual";
  const pre = Object.keys(MODEL_KINDS).find((x) => String(model).startsWith(x));
  return pre ? MODEL_KINDS[pre] : "other";
}
/* a model's name with its kind colour: the same chip in request rows, lanes, the Models tab and the drawer */
function chip(model, map, extra) { return span(`chip ${kindFor(model, map)}`, el("i"), span("cn", dn(model)), extra || null); }

/* ---------------------------------------------------------------- components */
function section(title, body, opts = {}) {
  const hd = div("hd", el("h3", "", title, opts.qual ? span("qual", opts.qual) : null), opts.count != null ? span("count", opts.count) : null, opts.meta ? span("meta", opts.meta) : null, opts.action || null);
  return el("section", `pn sec ${opts.cls || ""}`, hd, div(`bd ${opts.flush ? "flush" : ""}`, body));
}
function part(title, body, meta) { return div("part", el("h4", "", title, meta ? span("meta", meta) : null), body); }
function status(st, text) { return span(`st ${st || ""}`, text); }
function kindTag(kind, label) { return span(`kind ${kind}`, el("i"), label === "" ? null : label || KIND_LABEL[kind]); }
function meter(p, cls, thin) {
  const i = el("i", cls || "active");
  i.style.width = `${Math.max(0, Math.min(100, p || 0))}%`;
  return div(`meter ${thin ? "thin" : ""}`, i);
}
function mrow(label, value, p, cls) { return div("mrow", span("l", label), meter(p, cls), span("v num", value)); }
function mgrid(...r) { return div("mgrid", r); }
function lead(cls, say, sub) { return div("lead", div(`say ${cls || ""}`, say), sub ? div("sub", sub) : null); }
function facts(items) {
  const dl = el("dl", "facts");
  for (const [k, v, u, cls] of items) dl.append(div("", el("dt", "", k), el("dd", `num ${cls || ""}`, v, u ? unit(` ${u}`) : null)));
  return dl;
}
function kv(rows) {
  const dl = el("dl", "kv");
  for (const [k, v] of rows) { if (v == null || v === "") continue; dl.append(el("dt", "", k), el("dd", "", v)); }
  return dl;
}
function row(title, detail, end, opts = {}) {
  const r = el(opts.onClick ? "button" : "li", `row ${opts.cls || ""}`, opts.lead || null, div("main", div("t", title), detail ? div("d", detail) : null), end != null ? div("end", end) : null);
  if (opts.onClick) { r.type = "button"; r.addEventListener("click", opts.onClick); }
  return r;
}
function rows(items) { return el("ul", "rows", items); }
function empty(what, why) { return div("empty", div("", what), why ? div("why", why) : null); }
function notice(st, title, detail, onClick) {
  const n = el(onClick ? "button" : "div", `notice ${st}`, div("", div("t", title), detail ? div("d", detail) : null));
  if (onClick) { n.type = "button"; n.addEventListener("click", onClick); }
  return n;
}
function table(heads, body) {
  const t = el("table", "tbl");
  t.append(el("thead", "", el("tr", "", heads.map((h) => el("th", typeof h === "object" ? h.cls : "", typeof h === "object" ? h.t : h)))));
  // a body row is a list of cells, or { key, cls, cells, click } when the row needs a class or opens a drawer: the first cell then holds a
  // real button (keyboard and screen readers), and a click anywhere on the row does the same
  t.append(el("tbody", "", body.map((r) => {
    const tr = el("tr", Array.isArray(r) ? "" : `${r.cls || ""}${r.click ? " click" : ""}`, (Array.isArray(r) ? r : r.cells).map((c) => (c && c.td ? c.td : el("td", "", c))));
    if (!Array.isArray(r) && r.click) {
      tr.dataset.key = r.key;
      const first = tr.firstElementChild, b = el("button", "rowbtn");
      b.type = "button"; b.dataset.key = `b:${r.key}`;
      b.append(...first.childNodes);
      first.append(b);
      tr.addEventListener("click", r.click);
    }
    return tr;
  })));
  return div("scroll", t);
}
const td = (cls, ...k) => ({ td: el("td", cls, ...k) });
function details(key, summary, body) {
  const d = el("details", "", el("summary", "", summary), body);
  d.open = openDetails.has(key);
  d.addEventListener("toggle", () => { d.open ? openDetails.add(key) : openDetails.delete(key); });
  return d;
}
function log(lines) { return el("pre", "log", lines && lines.length ? lines.join("\n") : "(nothing to show)"); }
function pageHead(title, sts, quiet) {
  // the line under the title says what is normal, or names a warning; failures are in the band under the top bar
  const bad = sts.filter((s) => s && s.state === "warn");
  return div("page-hd", span(`sub ${bad.length ? "warn" : ""}`, bad.length ? bad.map((s) => sentence(s.line)).join("; ") : quiet || sentence((sts.find((x) => x && !TROUBLE(x.state)) || {}).line || "")));
}
function actionButton(id, label) {
  const a = (state.controls.actions || []).find((x) => x.id === id);
  if (!state.controls.enabled || !a) return null;
  const b = el("button", "btn", label || a.label);
  b.type = "button";
  b.addEventListener("click", () => openConfirm(a));
  return b;
}
const go_ = (id) => () => go(id);
function linkTo(text, id) { const b = el("button", "linkish", text); b.type = "button"; b.addEventListener("click", go_(id)); return b; }
function label(text, qual) { return div("lab", text, qual ? span("qual", qual) : null); }
// The building blocks a plugin may use (every value still goes in with textContent).
const KIT = { el, div, span, section, part, status, lead, kv, row, rows, empty, details, log, linkTo, label, dur, short, sentence, jobId, idSpan };
const reqKey = (r) => `r:${r.id}:${r.ts}`;
let openerKey = null, drawerKey = "", drawerText = "";
function openReq(r) { sel = { type: "req", id: r.id, ts: r.ts }; openerKey = `b:${reqKey(r)}`; renderDrawer(); markSel(); }
function openModel(name) { sel = { type: "model", name }; openerKey = `b:m:${name}`; renderDrawer(); markSel(); }
function closeDrawer() {
  sel = null; renderDrawer(); markSel();
  const back = openerKey && document.querySelector(`[data-key="${CSS.escape(openerKey)}"]`);
  if (back) back.focus();
}
function markSel() {
  // the selected look on the open row, without rebuilding the page
  const key = sel ? (sel.type === "req" ? `r:${sel.id}:${sel.ts}` : `m:${sel.name}`) : null;
  for (const n of document.querySelectorAll("#panel tr.click, #panel .lane.click")) n.classList.toggle("sel", !!key && n.dataset.key === key);
}
function modelBtn(name, map) { const b = el("button", "chipbtn", chip(name, map)); b.type = "button"; b.dataset.key = `b:m:${name}`; b.addEventListener("click", (e) => { e.stopPropagation(); openModel(name); }); return b; }

/* ---------------------------------------------------------------- derived state */
function manualProcs() {
  // processes on the card that llama-swap did not start (a llama-server run by hand), from the holder
  return gpuHolder().manual || [];
}
const FREE = { kind: null, name: "free", say: "The card is free", detail: "The next request loads its model.", resident: [], waiting: [], render: "off", rendering: false, manual: [], manual_mb: 0 };
function gpuHolder() {
  // the server's one holder object (dash_history.holder); every sentence about who has the card is read from it
  const h = (state && state.holder) || FREE;
  return Object.assign({}, h, { short: h.name, sub: h.detail, running: h.resident, manualMb: h.manual_mb });
}
function serviceList(t) {
  // the parts whose health the Services column shows, each with a stable key for its heartbeat strip
  const units = ((t.services && t.services.units) || []).map((u) => ({
    key: `u:${u.unit}`, name: u.kind === "timer" ? `${u.service} timer` : u.service, line: u.line, st: u.state === "ok" ? "ok" : u.state || "",
  }));
  const extra = [];
  if (t.router) extra.push({ key: "router", name: "speech router", line: t.router.status.line, st: t.router.status.state === "muted" ? "idle" : t.router.status.state === "busy" ? "ok" : t.router.status.state });
  if (t["llama-swap"]) extra.push({ key: "swap", name: "model server", line: t["llama-swap"].status.line, st: t["llama-swap"].status.state === "busy" ? "ok" : t["llama-swap"].status.state });
  return [...extra, ...units];
}
function problems(T) {
  const out = [];
  for (const [id, , , raw] of TABS) for (const r of raw) {
    const s = T[r] && T[r].status;
    if (s && TROUBLE(s.state)) out.push({ st: s.state, text: s.line, tab: id, raw: r });
  }
  return out;
}

/* ---------------------------------------------------------------- history kept in this browser (heartbeat strips) */
let hist = [];
try { hist = JSON.parse(localStorage.getItem(HIST_KEY) || "[]"); } catch (e) { hist = []; }
function record() {
  if (hist.length && hist[hist.length - 1].t >= state.ts) return;
  const s = {};
  for (const x of serviceList(state.tabs)) s[x.key] = x.st;
  hist.push({ t: state.ts, s });
  const cut = state.ts - HIST_S;
  while (hist.length && hist[0].t < cut) hist.shift();
  try { localStorage.setItem(HIST_KEY, JSON.stringify(hist)); } catch (e) { /* storage full or blocked */ }
}
function pills(key) {
  // one pill per poll, newest on the right; polls this browser has not seen are grey, never green
  const last = hist.slice(-PILLS);
  const cells = [];
  for (let i = 0; i < PILLS - last.length; i++) cells.push(el("i", "none"));
  let prev = null;
  for (const p of last) {
    if (prev && p.t - prev.t > 30) cells.push(el("i", "none"));   // a gap while the page was closed
    const st = p.s ? p.s[key] : undefined;
    cells.push(el("i", st === undefined ? "none" : st === "ok" ? "ok" : st === "idle" ? "idle" : TROUBLE(st) ? st : "idle"));
    prev = p;
  }
  return div("pills", cells.slice(-PILLS));
}

/* ---------------------------------------------------------------- charts */
function resample(vals, n) {
  // mean of each group, nulls skipped; null where a whole group has no reading
  const out = [], size = vals.length / n;
  for (let i = 0; i < n; i++) {
    const a = Math.floor(i * size), b = Math.max(a + 1, Math.floor((i + 1) * size));
    let s = 0, c = 0;
    for (let j = a; j < b && j < vals.length; j++) if (vals[j] != null) { s += vals[j]; c++; }
    out.push(c ? s / c : null);
  }
  return out;
}
function spark(vals, o = {}) {
  // one bar per slice of the range, scaled 0..max (or min..max), the newest one brighter; the colour is the tile's hue, or a level
  const n = o.n || 30, v = vals && vals.length ? resample(vals, n) : new Array(n).fill(null);
  const known = v.filter((x) => x != null);
  const max = o.max != null ? o.max : niceMax(Math.max(...known, 0)), min = o.min || 0;
  const box = div("spark");
  v.forEach((x, i) => {
    const b = el("i", x == null ? "none" : i === n - 1 ? "now" : "");
    b.style.height = x == null ? "2px" : `${Math.max(2, Math.min(100, 100 * (x - min) / (max - min || 1)))}%`;
    if (x != null && o.level) { const l = o.level(x); if (l) b.classList.add(l); }
    box.append(b);
  });
  return box;
}
function bucketReqs(reqs, t0, t1, n, key, model) {
  // the mean of `key` (decode or prefill speed) of one model's requests that ended in each bucket; null where none did (a gap, not a zero)
  const step = (t1 - t0) / n, sum = new Array(n).fill(0), cnt = new Array(n).fill(0);
  for (const r of reqs) {
    const v = r[key], i = Math.floor((r.ts - t0) / step);
    if (!(v > 0) || i < 0 || i >= n || (model && r.model !== model)) continue;
    sum[i] += v; cnt[i]++;
  }
  return sum.map((s, i) => (cnt[i] ? s / cnt[i] : null));
}
function monotone(pts) {
  // a smooth curve through the points that never overshoots them (Fritsch and Carlson): "M x,y C ..."
  const n = pts.length;
  const d = [], m = [];
  for (let i = 0; i < n - 1; i++) d.push((pts[i + 1][1] - pts[i][1]) / ((pts[i + 1][0] - pts[i][0]) || 1));
  m.push(d[0]);
  for (let i = 1; i < n - 1; i++) m.push(d[i - 1] * d[i] <= 0 ? 0 : (d[i - 1] + d[i]) / 2);
  m.push(d[n - 2]);
  for (let i = 0; i < n - 1; i++) {
    if (d[i] === 0) { m[i] = 0; m[i + 1] = 0; continue; }
    const a = m[i] / d[i], b = m[i + 1] / d[i], s = a * a + b * b;
    if (s > 9) { const t = 3 / Math.sqrt(s); m[i] = t * a * d[i]; m[i + 1] = t * b * d[i]; }
  }
  let out = `M${pts[0][0].toFixed(1)},${pts[0][1].toFixed(1)}`;
  for (let i = 0; i < n - 1; i++) {
    const dx = (pts[i + 1][0] - pts[i][0]) / 3;
    out += `C${(pts[i][0] + dx).toFixed(1)},${(pts[i][1] + m[i] * dx).toFixed(1)} ${(pts[i + 1][0] - dx).toFixed(1)},${(pts[i + 1][1] - m[i + 1] * dx).toFixed(1)} ${pts[i + 1][0].toFixed(1)},${pts[i + 1][1].toFixed(1)}`;
  }
  return out;
}
function areaChart(vals, o) {
  // flat on the ground: no gridlines, the largest value in the top corner, "now" at the right edge. A smooth line over each run of
  // buckets that have data, with a faint area under it; a lone bucket is a dot, never a dash and never a line to or from zero; the
  // latest point is marked, and a dotted line holds it to now only while it is recent.
  const n = vals.length, W = 600, H = 100;
  const known = vals.filter((v) => v != null);
  const top = o.max || niceMax(Math.max(...known, 0) * 1.05);
  const x = (i) => ((i + 0.5) / n) * W, y = (v) => H - 3 - (Math.min(v, top) / top) * (H - 12);
  const s = svg("svg", { class: `chart ${o.cls || ""}`, viewBox: `0 0 ${W} ${H}`, preserveAspectRatio: "none", role: "img", "aria-label": o.aria || "" });
  const box = div("chartbox", s, span("cmax", known.length ? thou(top) : ""), span("cleft", `-${range}`), span("cnow", "now"), known.length ? null : span("cnone", o.none || "nothing in this range"));
  const dotAt = (i, big) => {
    const d = span(`cdot ${big ? "big" : ""} ${o.cls || ""}`);
    d.style.left = `${(100 * x(i)) / W}%`; d.style.bottom = `${100 - y(vals[i])}%`;
    box.append(d);
  };
  let last = -1;
  const lastKnown = vals.reduce((m, v, i) => (v != null ? i : m), -1);
  for (let i = 0; i < n;) {
    if (vals[i] == null) { i++; continue; }
    let j = i;
    while (j + 1 < n && vals[j + 1] != null) j++;
    if (j > i) {
      const pts = [];
      for (let k = i; k <= j; k++) pts.push([x(k), y(vals[k])]);
      const curve = monotone(pts);
      s.append(svg("path", { class: "fill", d: `M${pts[0][0].toFixed(1)},${H}L${pts[0][0].toFixed(1)},${pts[0][1].toFixed(1)}${curve.slice(curve.indexOf("C"))}L${pts[pts.length - 1][0].toFixed(1)},${H}Z` }));
      s.append(svg("path", { class: "line", d: curve, "vector-effect": "non-scaling-stroke" }));
    } else if (i !== lastKnown) dotAt(i, false);
    last = j;
    i = j + 1;
  }
  if (last >= 0) {
    if (last < n - 1 && n - 1 - last <= n * 0.15) s.append(svg("path", { class: "line last", d: `M${x(last).toFixed(1)},${y(vals[last]).toFixed(1)}L${W},${y(vals[last]).toFixed(1)}`, "vector-effect": "non-scaling-stroke" }));
    dotAt(last, true);
  }
  return box;
}

/* ---------------------------------------------------------------- overview: hero panels, VRAM map, state strip, tiles */
function heroState(P) {
  const w = (P && P.word) || "Idle";
  return w === "Generating" ? "hot" : w === "Reading" ? "amber" : "idle";
}


function vramCats(g, sw) {
  // MiB per holder: a process is a text, speech, render or lease model when llama-swap owns it, "manual" when nobody does, the rest "other"
  const mib = { speech: 0, text: 0, render: 0, lease: 0, other: 0, manual: 0 }, procs = {};
  const map = kindMap(), groupOf = {};
  for (const r of (sw && sw.running) || []) groupOf[r.model] = r.group;
  let seen = 0;
  for (const p of g.processes || []) {
    const k = p.manual ? "manual" : p.model ? (groupOf[p.model] ? kindOf(groupOf[p.model]) : kindFor(p.model, map)) : "other";
    mib[k] += p.mb || 0; seen += p.mb || 0;
    (procs[k] = procs[k] || []).push(p);
  }
  mib.other += Math.max(0, (g.used_mb || 0) - seen);   // what no process list explains (the driver, the desktop) is "other"
  return { mib, procs };
}
function vramMap(g, sw, compact) {
  if (!g || !g.available) return div("", empty("No NVIDIA card is readable", g && g.reason));
  const totalMib = g.total_mb, cells = Math.round(totalMib / CELL_MIB);
  const { mib, procs } = vramCats(g, sw);
  const free = Math.max(0, totalMib - (g.used_mb || 0));
  const order = [...KINDS, "manual"];
  const counts = {}; let used = 0;
  for (const k of order) { counts[k] = Math.round(mib[k] / CELL_MIB); used += counts[k]; }
  counts.free = Math.max(0, cells - used);
  const grid = div("vgrid");
  for (const k of [...order, "free"]) for (let i = 0; i < counts[k]; i++) grid.append(el("i", k));
  while (grid.childElementCount < cells) grid.append(el("i", "free"));
  const gibText = (m) => `${m / 1024 >= 10 ? (m / 1024).toFixed(0) : (m / 1024).toFixed(1)} GiB`;
  const legend = div("vlegend", [...order, "free"].filter((k) => k === "free" || mib[k] >= CELL_MIB / 2).map((k) => {
    const who = k === "manual" ? ` ${(procs.manual || []).map((p) => `${p.name} pid ${p.pid}`).join(", ")}` : "";
    return span(`vl ${k}`, el("i"), k, span("g", `${gibText(k === "free" ? free : mib[k])}${who}`));
  }));
  return [div("vhead", span("vbig num", gb(g.used_mb)), span("vof", `of ${gb(totalMib)} GiB`), span("vfree", `${gb(free)} free`)), grid, legend, compact ? null : null];
}
const STAGE_LABEL = { speech: "speech", speakers: "speakers", text: "text", render: KIND_LABEL.render, lease: KIND_LABEL.lease };
function strip(P) {
  const word = pulseWord(P), active = new Set();
  if (["Idle", "Loading", "Reading", "Generating", "Working", "Error"].includes(word)) active.add(word);
  const sl = liveSlot();
  if (sl && (sl.phase === "reading" || sl.phase === "generating") && word !== "Error" && word !== "Loading") { active.clear(); active.add(sl.phase === "reading" ? "Reading" : "Generating"); }
  if (P.queued > 0) active.add("Queued");
  const hs = heroState(P);
  const man = manualProcs();
  const words = ["Idle", "Loading", "Reading", "Generating", "Working", "Queued", "Error"].filter((w) => active.has(w)).map((w) => span(`w on ${w === "Error" ? "error" : w === "Generating" ? "hot" : w === "Idle" ? "idle" : "amber"}`, w));
  const kmap = { speech: "speech", speakers: "speech", text: "text", render: "render", lease: "lease" };
  if (!words.length) words.push(span("w on amber", word));
  const live = (P.stage_active || []).length ? P.stage_active : (P.stage_resident || []).length ? P.stage_resident : [];
  const stages = live.length ? live.map((s) => span(`sg ${kmap[s]} on`, el("i"), STAGE_LABEL[s])) : [span("sg none", "none")];
  let right, fill = 0, ind = false;
  if (word === "Error") right = P.error || "llama-swap is not answering";
  else if (word === "Loading") { right = `loading ${(P.loading || [P.model]).join(", ")}${P.queued ? `, ${P.queued} waiting` : ""}`; ind = true; }
  else if (P.progress != null) { right = `${P.model} · ${dur(P.elapsed)} · about ${Math.round(P.progress)} % (estimated)`; fill = P.progress; }
  else if (word === "Idle") right = man.length ? `idle, with ${man.map((p) => `${p.name} pid ${p.pid}`).join(", ")} on the card` : "measured, nothing running";
  else right = `${P.model || (P.stage_active || []).join(", ")}${P.elapsed != null ? ` · ${dur(P.elapsed)}` : ""}`;
  let known = P.progress != null;
  if (sl && sl.phase === "reading" && sl.prompt_total) {
    fill = Math.min(100, (100 * sl.prompt_done) / sl.prompt_total); ind = false; known = true;
    right = `Reading prompt ${thou(sl.prompt_done)} / ${thou(sl.prompt_total)} tokens · ${Math.round(fill)} %${sl.reused ? ` · ${thou(sl.reused)} reused` : ""}`;
  } else if (sl && sl.phase === "generating") {
    ind = true; known = false;
    right = `Generating · ${thou(sl.decoded)} tokens${sl.rate ? ` · ${sl.rate.toFixed(sl.rate >= 100 ? 0 : 1)} tok/s now` : ""}`;
  }
  const bar = div(`sbar ${ind ? "ind" : ""} ${hs}`, el("i"));
  bar.firstChild.style.width = `${ind ? 25 : fill}%`;
  return el("section", "pn strip", div("srow", div("sw", label("model state"), words), div("ss", label("pipeline"), stages), div("sright", right)), ind || known ? bar : null);
}



/* ---------------------------------------------------------------- overview: residency lanes */
function axisLabel(frac) { const s = rangeS() * (1 - frac); return frac >= 1 ? "now" : `-${s >= 3600 ? `${Math.round(s / 3600)}h` : `${Math.round(s / 60)}m`}`; }



/* ---------------------------------------------------------------- Speculum grammar: pickers, sparklines, metric groups */
function setRange(r) { range = r; try { localStorage.setItem(RANGE_KEY, r); } catch (e) { /* blocked */ } hdata = null; render(); pollHistory(); }
function rangePicker() {
  const box = div("rpick");
  for (const r of RANGES) {
    const b = el("button", "rb", r); b.type = "button"; b.setAttribute("aria-pressed", String(r === range));
    b.addEventListener("click", () => setRange(r));
    box.append(b);
  }
  return box;
}
const pctile = (a, p) => { const x = a.filter((v) => v != null).sort((m, n) => m - n); return x.length ? x[Math.min(x.length - 1, Math.floor(p * x.length))] : null; };
function bucketBy(reqs, t0, t1, n, reduce) {
  // one value per bucket from the requests that ended in it; null where none did
  const step = (t1 - t0) / n, boxes = Array.from({ length: n }, () => []);
  for (const r of reqs) { const i = Math.floor((r.ts - t0) / step); if (i >= 0 && i < n) boxes[i].push(r); }
  return boxes.map((b) => (b.length ? reduce(b) : null));
}
const mean = (a) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : null);
function fmtMs(ms) { return ms == null ? ["-", ""] : ms >= 1000 ? [(ms / 1000).toFixed(ms >= 10000 ? 0 : 1), "s"] : [String(Math.round(ms)), "ms"]; }

/* ---------------------------------------------------------------- sparse request series: a step line that holds each request's value, dots at the requests */
function niceScale(max) {
  // a top and a step from 1, 2, 2.5, 5 times a power of ten, at most four intervals
  if (!(max > 0)) return { top: 1, step: 0.25 };
  const raw = max / 4, p = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 2.5, 5, 10].map((k) => k * p).find((x) => x >= raw - 1e-12);
  return { top: Math.ceil(max / step - 1e-9) * step, step };
}
const tickTxt = (v, step) => (Number.isInteger(step) ? thou(v) : v.toFixed(1));
const modelReqs = (model) => (hdata && hdata.available ? hdata.requests.filter((r) => !model || r.model === model).sort((a, b) => a.ts - b.ts) : []);
const modelRuns = (model) => { const l = hdata && hdata.available ? hdata.lanes.find((x) => x.model === model) : null; return l && l.runs.length ? l.runs : null; };
function stepVals(rs, fn, t0, t1, n, runs) {
  // the value of the latest request at or before each bucket; empty where the model was not resident or before the first request
  const step = (t1 - t0) / n, out = new Array(n).fill(null), pts = rs.map((r) => [r.ts, fn(r)]).filter((p) => p[1] != null && p[0] <= t1);
  let k = -1;
  for (let i = 0; i < n; i++) {
    const end = t0 + (i + 1) * step, tc = t0 + (i + 0.5) * step;
    while (k + 1 < pts.length && pts[k + 1][0] <= end) k++;
    if (k < 0 || (runs && !runs.some((r) => tc >= r.t0 && tc <= r.t1))) continue;
    out[i] = pts[k][1];
  }
  return out;
}
function reqDots(rs, fn, t0, t1) {
  return rs.filter((r) => r.ts >= t0 && r.ts <= t1 && fn(r) != null).map((r) => ({ f: (r.ts - t0) / (t1 - t0), v: fn(r), r }));
}
function stepPath(vals, x0, x1, y) {
  // horizontal runs joined by vertical risers; one path per unbroken stretch
  const n = vals.length, w = (x1 - x0) / n, out = [];
  for (let i = 0; i < n;) {
    if (vals[i] == null) { i++; continue; }
    let j = i, d = `M${(x0 + i * w).toFixed(1)},${y(vals[i]).toFixed(1)}`;
    for (; j < n && vals[j] != null; j++) d += `${j > i ? `V${y(vals[j]).toFixed(1)}` : ""}H${(x0 + (j + 1) * w).toFixed(1)}`;
    out.push({ d, i, j: j - 1 });
    i = j;
  }
  return out;
}
function sparkStep(rs, fn, runs, o = {}) {
  const n = 60, H_ = hdata && hdata.available ? hdata : null, box = div("gspark");
  const dots = H_ ? reqDots(rs, fn, H_.since, H_.until) : [];
  if (!H_ || !dots.length) { box.append(div("gnone")); return box; }
  const vals = stepVals(rs, fn, H_.since, H_.until, n, runs), W = 200, Ht = 36;
  const all = [...vals.filter((v) => v != null), ...dots.map((d) => d.v)], max = (o.max != null ? o.max : Math.max(...all) * 1.15) || 1;
  const y = (v) => Ht - 2 - (Math.min(v, max) / max) * (Ht - 6), s_ = svg("svg", { viewBox: `0 0 ${W} ${Ht}`, preserveAspectRatio: "none", "aria-hidden": "true" });
  for (const p of stepPath(vals, 0, W, y)) {
    const wd = W / n;
    s_.append(svg("path", { class: "fill", d: `${p.d}V${Ht}H${(p.i * wd).toFixed(1)}Z` }), svg("path", { class: "line", d: p.d, "vector-effect": "non-scaling-stroke" }));
  }
  box.append(s_);
  hover(box, n, (i) => ({ head: hms(H_.since + ((i + 0.5) / n) * (H_.until - H_.since)), rows: [[null, o.lab || "", vals[i] == null ? "not loaded" : `${fmtV(vals[i])} ${o.u || ""}`.trim()]] }));
  return box;
}
function sparkBars(vals, o = {}) {
  // a counting series: thin bars from zero, empty slots where nothing happened
  const n = vals.length, W = 200, Ht = 36, box = div("gspark"), H_ = hdata && hdata.available ? hdata : null;
  if (!vals.some((v) => v > 0)) { box.append(div("gnone")); return box; }
  const max = Math.max(...vals) * 1.1, s_ = svg("svg", { viewBox: `0 0 ${W} ${Ht}`, preserveAspectRatio: "none", "aria-hidden": "true" });
  s_.append(svg("path", { class: "base", d: `M0,${Ht - 1}H${W}`, "vector-effect": "non-scaling-stroke" }));
  vals.forEach((v, i) => { if (v > 0) { const h = Math.max(2, (v / max) * (Ht - 4)); s_.append(svg("rect", { class: "bar", x: ((i + 0.15) * W) / n, y: Ht - 1 - h, width: (0.7 * W) / n, height: h })); } });
  box.append(s_);
  if (H_) hover(box, n, (i) => ({ head: hms(H_.since + ((i + 0.5) / n) * (H_.until - H_.since)), rows: [[null, o.lab || "", `${fmtV(vals[i])} ${o.u || ""}`.trim()]] }));
  return box;
}
function rollP95(rs, w = 20) {
  const out = new Map();
  rs.forEach((r, i) => { const p = pctile(rs.slice(Math.max(0, i - w + 1), i + 1).map((x) => x.ms).filter((x) => x > 0), 0.95); if (p != null) out.set(r.id, p); });
  return out;
}
function sparkLine(vals, o = {}) {
  // a 1.5 px line with a soft fill under it; a lone bucket is a dot, empty buckets are gaps
  const n = o.n || 48, W = 200, H = 36, box = div("gspark");
  const v = vals && vals.length ? resample(vals, n) : [];
  const known = v.filter((x) => x != null);
  if (!known.length) { box.append(div("gnone")); return box; }
  const max = o.max != null ? o.max : (Math.max(...known) * 1.15 || 1), min = o.min || 0;
  const y = (x) => H - 2 - ((Math.min(Math.max(x, min), max) - min) / (max - min || 1)) * (H - 6), px = (i) => (((i + 0.5) / v.length) * W).toFixed(1);
  const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, preserveAspectRatio: "none", "aria-hidden": "true" });
  for (let i = 0; i < v.length;) {
    if (v[i] == null) { i++; continue; }
    let j = i;
    while (j + 1 < v.length && v[j + 1] != null) j++;
    if (j > i) {
      let d = `M${px(i)},${y(v[i]).toFixed(1)}`;
      for (let k = i + 1; k <= j; k++) d += `L${px(k)},${y(v[k]).toFixed(1)}`;
      s.append(svg("path", { class: "fill", d: `${d}L${px(j)},${H}L${px(i)},${H}Z` }), svg("path", { class: "line", d, "vector-effect": "non-scaling-stroke" }));
    } else s.append(svg("path", { class: "line dot", d: `M${px(i)},${y(v[i]).toFixed(1)}h0.01`, "vector-effect": "non-scaling-stroke" }));
    i = j + 1;
  }
  box.append(s);
  const HD = hdata && hdata.available ? hdata : null;
  if (HD) hover(box, v.length, (i) => ({ head: hms(HD.since + ((i + 0.5) / v.length) * (HD.until - HD.since)), rows: [[null, o.lab || "", v[i] == null ? "no data" : `${fmtV(v[i])} ${o.u || ""}`.trim()]] }));
  return box;
}
function hover(plot, n, info, kind) {
  // desktop only: a crosshair and a tooltip that follow the mouse; touch and keyboard read the tables
  const line = div("xhair"), tip = div("tip");
  line.hidden = tip.hidden = true;
  plot.append(line, tip);
  const hide = () => { line.hidden = tip.hidden = true; };
  plot.addEventListener("pointerleave", hide);
  plot.addEventListener("pointermove", (e) => {
    if (e.pointerType !== "mouse") return;
    const r = plot.getBoundingClientRect(), f = (e.clientX - r.left) / r.width;
    if (f < 0 || f > 1) { hide(); return; }
    const i = Math.min(n - 1, Math.max(0, Math.floor(f * n))), d = info(i);
    line.style.left = `${(100 * (i + 0.5)) / n}%`;
    tip.replaceChildren(div("th", d.head), ...d.rows.map((x) => div("tr", x[0] ? span(`kdot ${x[0]}`, el("i")) : null, span("tn", x[1]), span("tv num", x[2]))));
    tip.style.left = `${(100 * (i + 0.5)) / n}%`;
    tip.classList.toggle("flip", f > 0.55);
    line.hidden = tip.hidden = false;
  });
}
const fmtV = (v) => (v == null ? "no data" : v >= 100 ? thou(Math.round(v)) : v.toFixed(1));
function mcell(label_, value, unitTxt, o = {}) {
  return div(`mc ${o.cls || ""}`, div("ml", label_, o.qual ? span("mq", o.qual) : null), div("mv num", value, unitTxt ? unit(` ${unitTxt}`) : null), o.sub ? (() => { const d = div("msub", o.sub); d.title = o.sub; return d; })() : null,
    o.sparkEl !== undefined ? o.sparkEl : o.spark === undefined ? null : sparkLine(o.spark, { ...o.sparkOpts, u: unitTxt, lab: label_ }));
}
function mgroup(title, cls, cells) { return div(`mg ${cls}`, div("mt", title), div("mcells", cells)); }

function waitingNow() {
  const P = state.pulse || {}, H = hdata && hdata.available ? hdata : null;
  const refused = H ? H.requests.filter((r) => state.ts - r.ts < 300 && (r.status === 503 || r.status === 429)).length : 0, parts = [];
  if (P.queued > 0) parts.push(`${P.queued} queued`);
  if (refused) parts.push(`${refused} refused in 5 min`);
  return { n: (P.queued || 0) + refused, text: parts.join(", ") || "nothing waiting" };
}
function metricsPanel() {
  const T = state.tabs, ov = T.overview, g = ov.gpu || {}, m = ov.memory || {}, c = ov.cpu || {}, P = state.pulse || {}, h = gpuHolder();
  const H = hdata && hdata.available ? hdata : null, reqs = H ? H.requests : [], tot = H ? H.totals : null, dec = P.decode, pre = P.prefill;
  const ms = (model, key) => (H && H.models && H.models[model] ? H.models[model][key] : null);
  const t0 = H ? H.since : 0, t1 = H ? H.until : 0, N = 48;
  const durs = reqs.map((r) => r.ms).filter((x) => x > 0), p95 = pctile(durs, 0.95), med = median(durs);
  const rpm = reqs.filter((r) => state.ts - r.ts < 600).length / 10;
  const hit = tot && tot.cached + tot.new ? (100 * tot.cached) / (tot.cached + tot.new) : null;
  const perMin = H ? bucketBy(reqs, t0, t1, N, (b) => b.length).map((x) => (x == null ? 0 : x / ((t1 - t0) / N / 60))) : null;
  const [p95v, p95u] = fmtMs(p95), [medv, medu] = fmtMs(med);
  const hostS = (key, grp) => (H ? H[grp][key].v : null);
  const gOk = g.available;
  return el("section", "pn metrics", div("mstrip",
    mgroup("Throughput", "g-thr", [
      mcell("Decode", dec ? dec.v.toFixed(1) : "-", "tok/s", { sparkEl: H && dec ? sparkStep(modelReqs(dec.model), (r) => (r.decode > 0 ? r.decode : null), modelRuns(dec.model), { u: "tok/s", lab: "decode" }) : undefined, qual: dec ? dec.model : "" }),
      mcell("Prefill", pre ? thou(pre.v) : "-", "tok/s", { sparkEl: H && pre ? sparkStep(modelReqs(pre.model), (r) => (r.prefill > 0 ? r.prefill : null), modelRuns(pre.model), { u: "tok/s", lab: "prefill" }) : undefined, qual: pre ? pre.model : "" }),
      mcell("Output", tot ? thou(tot.output) : "-", "tok", { sparkEl: H ? sparkBars(bucketBy(reqs, t0, t1, N, (b) => b.reduce((x, r) => x + r.output, 0)).map((x) => x || 0), { u: "tok", lab: "output" }) : undefined, qual: range }),
      mcell("Cache hit", hit == null ? "-" : hit.toFixed(0), "%", { sparkEl: H ? sparkStep(modelReqs(null), (r) => (r.cached + r.new > 0 ? (100 * r.cached) / (r.cached + r.new) : null), null, { max: 100, u: "%", lab: "cache hit" }) : undefined }),
    ]),
    mgroup("Card", "g-card", [
      div("mc mhold", div("ml", "Holder"), div("mv", span(`kdot ${h.kind || "free"}`, el("i")), h.name)),
      mcell("VRAM", gOk ? gb(g.used_mb) : "-", gOk ? `/ ${gb(g.total_mb)} GiB` : "GiB", { spark: H ? H.gpu.vram.v : null, sparkOpts: { max: gOk ? g.total_mb : 12288 } }),
      mcell("GPU load", gOk ? Math.round(g.util_pct) : "-", "%", { spark: hostS("util", "gpu"), sparkOpts: { max: 100 } }),
      mcell("Waiting", waitingNow().n, "", { sub: waitingNow().text }),
    ]),
    mgroup("Requests", "g-req", [
      mcell("Per minute", rpm >= 10 ? rpm.toFixed(0) : rpm.toFixed(1), "", { sparkEl: perMin ? sparkBars(perMin, { u: "per min", lab: "requests" }) : undefined, qual: "last 10 min" }),
      mcell("Failed", tot ? tot.errors : "-", "", { cls: tot && tot.errors ? "bad" : "", sub: range }),
      mcell("P95 duration", p95v, p95u, { sparkEl: H ? (() => { const rs = modelReqs(null), pm = rollP95(rs); return sparkStep(rs, (r) => (pm.has(r.id) ? pm.get(r.id) / 1000 : null), null, { u: "s", lab: "p95 duration" }); })() : undefined }),
      mcell("Median duration", medv, medu),
    ]),
    mgroup("Host", "g-host", [
      mcell("CPU", c.util_pct != null ? Math.round(c.util_pct) : "-", "%", { spark: hostS("cpu", "host"), sparkOpts: { max: 100 } }),
      mcell("RAM", m.available ? g1(gib(m.used)) : "-", m.available ? `/ ${g1(gib(m.total))} GiB` : "GiB", { spark: hostS("mem", "host"), sparkOpts: { max: m.available ? m.total : undefined } }),
      mcell("GPU temp", gOk && g.temp_c != null ? Math.round(g.temp_c) : "-", "°C", { spark: hostS("temp", "gpu"), sparkOpts: { min: 25, max: 95 }, cls: gOk && g.temp_c >= 83 ? "warn" : "" }),
      mcell("Power", gOk && g.power_w != null ? Math.round(g.power_w) : "-", gOk && g.power_limit_w ? `/ ${Math.round(g.power_limit_w)} W` : "W", { spark: hostS("power", "gpu"), sparkOpts: { max: gOk && g.power_limit_w ? g.power_limit_w : 170 } }),
    ])));
}

/* ---------------------------------------------------------------- charts with axes: decode speed per model */
function multiChart(series, o = {}) {
  const n = series.length ? series[0].vals.length : 60, W = 600, H = 200;
  const all = series.flatMap((x) => [...x.vals.filter((v) => v != null), ...x.dots.map((d) => d.v)]);
  const { top, step } = niceScale(Math.max(...all, 0) * 1.02), py = (v) => H - 2 - (Math.min(v, top) / top) * (H - 6), box = div("mchart"), plot = div("mplot");
  const s_ = svg("svg", { viewBox: `0 0 ${W} ${H}`, preserveAspectRatio: "none", role: "img", "aria-label": o.aria || "decode speed per model" });
  for (let v = 0; v <= top + step / 2; v += step) {
    s_.append(svg("line", { class: `grid${v === 0 ? " base" : ""}`, x1: 0, x2: W, y1: py(v), y2: py(v), "vector-effect": "non-scaling-stroke" }));
    const l = span("ylab num", tickTxt(v, step)); l.style.top = `${100 * (py(v) / H)}%`; plot.append(l);
  }
  for (const f of [0, 0.25, 0.5, 0.75, 1]) {
    if (f > 0 && f < 1) s_.append(svg("line", { class: "grid v", x1: W * f, x2: W * f, y1: 0, y2: H, "vector-effect": "non-scaling-stroke" }));
    const l = span(`xlab num ${f === 1 ? "end" : f === 0 ? "start" : ""}`, axisLabel(f)); l.style.left = `${100 * f}%`; plot.append(l);
  }
  const seen = {}, nDots = series.reduce((a, x) => a + x.dots.length, 0);
  series.forEach((x) => {
    const idx = (seen[x.kind] = (seen[x.kind] || 0) + 1) - 1, g = svg("g", { class: `ser ${x.kind} d${idx}` });
    for (const p of stepPath(x.vals, 0, W, py)) g.append(svg("path", { class: "line", d: p.d, "vector-effect": "non-scaling-stroke" }));
    if (nDots <= 60) for (const d of x.dots) g.append(svg("path", { class: "line dot", d: `M${(d.f * W).toFixed(1)},${py(d.v).toFixed(1)}h0.01`, "vector-effect": "non-scaling-stroke" }));
    s_.append(g);
  });
  plot.prepend(s_);
  const HD = hdata && hdata.available ? hdata : null;
  if (HD && all.length) hover(plot, n, (i) => {
    const t0 = HD.since + (i / n) * (HD.until - HD.since), t1 = HD.since + ((i + 1) / n) * (HD.until - HD.since), rows = series.map((x) => [x.kind, x.name, x.vals[i] == null ? "-" : `${fmtV(x.vals[i])} tok/s`]);
    for (const x of series) for (const d of x.dots) if (d.r.ts >= t0 && d.r.ts < t1) rows.push([x.kind, `request ${hms(d.r.ts)}`, `${fmtMs(d.r.ms).join(" ")}, ${fmtV(d.v)} tok/s`]);
    return { head: hms((t0 + t1) / 2), rows };
  });
  box.append(plot);
  if (!all.length) box.append(span("cnone", o.none || "no requests in this range"));
  return box;
}
function stateOf(model) {
  const sw = state.tabs["llama-swap"] || {}, r = gpuHolder().resident.find((x) => x.model === model);
  if ((sw.inflight || []).some((x) => x.model === model)) return [state.pulse && state.pulse.word === "Reading" && state.pulse.model === model ? "Reading" : "Generating", "gen"];
  if (r) return r.state === "ready" ? ["Loaded", "on"] : ["Loading", "load"];
  return ["Not loaded", "off"];
}
function legendRow(names, kmap) {
  return div("mlegend", names.map((n) => { const [t, c] = stateOf(n); return span("mlg", modelBtn(n, kmap), c === "off" ? span("dim", t) : span(`pill ${c}`, t)); }));
}
function activityPanel(filter, o = {}) {
  const H = hdata && hdata.available ? hdata : null, kmap = kindMap();
  const names = H ? [...new Set(H.requests.map((r) => r.model))].filter((n) => n && (filter || (() => true))(n)) : [];
  const series = names.map((n) => {
    const rs = modelReqs(n), fn = (r) => (r.decode > 0 ? r.decode : null);
    return { name: n, kind: kindFor(n, kmap), vals: stepVals(rs, fn, H.since, H.until, 120, modelRuns(n)), dots: reqDots(rs, fn, H.since, H.until) };
  }).filter((x) => x.dots.length).sort((x, y) => y.dots.length - x.dots.length).slice(0, 4);
  if (!series.length && !o.force) return null;
  const legendNames = [...new Set([...series.map((x) => x.name), ...gpuHolder().resident.map((r) => r.model).filter(filter || (() => true))])];
  return el("section", `pn act ${o.cls || ""}`, div("hd", el("h3", "", "Throughput", span("qual", "decode tok/s per model")), rangePicker()),
    div("bd", H ? [multiChart(series, { none: `no requests in ${range}` }), legendNames.length ? legendRow(legendNames, kmap) : null] : empty(hdata ? "History is off" : "Reading history")));
}

/* ---------------------------------------------------------------- the card: VRAM map, holder, who waits */
function cardPanel() {
  const T = state.tabs, g = T.overview.gpu, sw = T["llama-swap"], h = gpuHolder();
  if (!g || !g.available) return el("section", "pn card", div("hd", el("h3", "", "Card")), div("bd", empty("No NVIDIA card is readable", g && g.reason)));
  const { mib, procs } = vramCats(g, sw), free = Math.max(0, g.total_mb - (g.used_mb || 0));
  const cells = Math.round(g.total_mb / CELL_MIB), counts = {};
  let used = 0;
  for (const k of [...KINDS, "manual"]) { counts[k] = Math.round(mib[k] / CELL_MIB); used += counts[k]; }
  const grid = div("vgrid");
  for (const k of [...KINDS, "manual"]) for (let i = 0; i < counts[k]; i++) grid.append(el("i", k));
  while (grid.childElementCount < cells) grid.append(el("i", "free"));
  const gt = (m) => `${(m / 1024).toFixed(m / 1024 >= 10 ? 0 : 1)} GiB`;
  const list = [...KINDS, "manual"].filter((k) => mib[k] >= CELL_MIB / 2).map((k) => div("hrow", span(`kdot ${k}`, el("i")), span("hn", k === "manual" ? (procs.manual || []).map((p) => `${p.name} pid ${p.pid}`).join(", ") : k === "other" ? "driver and other" : (procs[k] || []).map((p) => p.model).filter(Boolean).join(", ") || k), span("hv num", gt(mib[k]))));
  list.push(div("hrow", span("kdot free", el("i")), span("hn", "free"), span("hv num", gt(free))));
  return el("section", "pn card", div("hd", el("h3", "", "Card", span("qual", `${g.name.replace("NVIDIA GeForce ", "")} · 1 cell = 64 MiB`))),
    div("bd", div("chold", span(`kdot ${h.kind || "free"}`, el("i")), span("cn", h.name), h.lease ? span("cq", `${short(h.lease.age)} lease`) : null),
      waitingNow().n ? div("cwait", span("lab", "waiting"), waitingNow().text) : null,
      div("vhead", span("vbig num", gb(g.used_mb)), span("vof", `of ${gb(g.total_mb)} GiB`), span("vfree", `${gb(free)} free`)), grid, div("hlist", list)));
}

/* ---------------------------------------------------------------- model timeline */
function timelinePanel(filter, o = {}) {
  const H = hdata;
  if (!H || !H.available) return el("section", "pn timeline", div("hd", el("h3", "", "Model timeline")), div("bd", empty(H ? "History is off" : "Reading history", H && H.reason)));
  const W = 1000, span_ = H.until - H.since, x = (t) => Math.max(0, Math.min(W, ((t - H.since) / span_) * W));
  const lanes = H.lanes.filter((l) => (l.runs.length || l.ticks.length) && (!filter || filter(l.model))), kmap = kindMap();
  const rows_ = lanes.map((l) => {
    const kind = l.model.startsWith("manual:") ? "manual" : kindFor(l.model, kmap) !== "other" ? kindFor(l.model, kmap) : l.kind;
    const s = svg("svg", { class: "ltrack", viewBox: `0 0 ${W} 26`, preserveAspectRatio: "none", role: "img", "aria-label": `${l.model} residency` });
    s.append(svg("rect", { class: "rail", x: 0, y: 12, width: W, height: 12 }));
    for (const r of l.runs) {
      const a = x(r.t0), w = Math.max(2, x(r.t1) - a);
      s.append(svg("rect", { class: `run ${kind} ${r.state === "ready" ? "" : "load"}`, x: a, y: 12, width: w, height: 12 }));
      if (r.state !== "ready") s.append(svg("rect", { class: "hatch", x: a, y: 12, width: w, height: 12 }));
    }
    for (const t of l.ticks) s.append(svg("line", { class: `tick ${kind}`, x1: x(t), x2: x(t), y1: 1, y2: 10, "vector-effect": "non-scaling-stroke" }));
    const row_ = div(`lane click ${sel && sel.type === "model" && sel.name === l.model ? "sel" : ""}`, div("lname", modelBtn(l.model.replace("manual:", "manual "), { [l.model.replace("manual:", "manual ")]: kind }), l.model === "auto" ? div("lsub", routerNote()) : null), s,
      span("r num", l.resident_s ? short(l.resident_s) : "-"), span("r num", thou(H.requests.filter((q) => q.model === l.model).length)));
    row_.firstChild.firstChild.dataset.key = `b:m:${l.model}`;
    row_.dataset.key = `m:${l.model}`;
    row_.addEventListener("click", () => openModel(l.model));
    return row_;
  });
  const head = div("lane lhead", span("", "model"), span(), span("r", span("rl", "resident"), span("rs", "res")), span("r", "req"));
  const axis = div("lane laxisrow", span(), div("laxis", [0, 0.25, 0.5, 0.75, 1].map((f) => span(`ax a${Math.round(f * 100)}`, axisLabel(f)))), span(), span());
  const legend = div("llegend", span("vl load", el("i"), "loading"), span("vl req", el("i"), "request"), H.recorded_since && H.recorded_since > H.since + 120 ? span("rec", `recorded since ${hm(H.recorded_since)}`) : null);
  return el("section", `pn timeline ${o.cls || ""}`, div("hd", el("h3", "", "Model timeline", span("qual", "load and unload per model, ticks are requests")), rangePicker()),
    div("bd flush", rows_.length ? [head, rows_, axis, legend] : div("lane-empty", `No model was resident in the last ${range}.`)));
}

/* ---------------------------------------------------------------- request history */
function splitBar(r) {
  const tot = r.cached + r.new, bar = div("splitbar");
  if (tot) { const c = el("i", "c"), f = el("i", "f"); c.style.width = `${(100 * r.cached) / tot}%`; f.style.width = `${(100 * r.new) / tot}%`; bar.append(c, f); }
  return bar;
}
function historyPanel(reqs, key, o = {}) {
  const H = hdata;
  if (!H || !H.available) return el("section", "pn history", div("hd", el("h3", "", "Request history")), div("bd", empty(H ? "History is off" : "Reading history")));
  const limit = o.limit || ovLimit, shown = reqs.slice(0, limit), kmap = kindMap();
  const hasTok = reqs.some((r) => r.cached + r.new > 0), hasOut = reqs.some((r) => r.output > 0), hasDec = reqs.some((r) => r.decode > 0), hasBad = reqs.some((r) => r.status >= 400);
  const more = reqs.length > shown.length ? el("button", "btn small", "Show more") : null;
  if (more) { more.type = "button"; more.addEventListener("click", () => { if (o.onMore) o.onMore(); else ovLimit += 15; renderPanel(); }); }
  const heads = ["time", "model", hasTok ? { t: "split cached / fresh", cls: "hide-phone" } : null, hasTok ? { t: "prompt", cls: "r hide-phone" } : null, hasOut ? { t: "output", cls: "r hide-phone" } : null,
    { t: "duration", cls: "r" }, hasDec ? { t: "decode", cls: "r" } : null, hasBad ? { t: "", cls: "r" } : null].filter(Boolean);
  const body = shown.map((r) => {
    const bad = r.status >= 400;
    return { key: reqKey(r), cls: bad ? "bad" : "", click: () => openReq(r), cells: [td("num nw", hms(r.ts)), td("mdl", span(`kdot ${kindFor(r.model, kmap)}`, el("i")), dn(r.model || "?")),
      hasTok ? td("hide-phone", splitBar(r)) : null, hasTok ? td("r num hide-phone", r.cached + r.new ? thou(r.cached + r.new) : "-") : null, hasOut ? td("r num hide-phone", r.output ? thou(r.output) : "-") : null,
      td("r num nw", fmtMs(r.ms).join(" ")), hasDec ? td("r num nw", r.decode > 0 ? `${r.decode.toFixed(1)} t/s` : "-") : null, hasBad ? td(`r num nw ${bad ? "st-bad" : ""}`, bad ? statusText(r) : "") : null].filter(Boolean) };
  });
  return el("section", "pn history", div("hd", el("h3", "", "Request history", span("qual", "newest first")), more || null),
    div("bd flush", [shown.length ? table(heads, body) : div("lane-empty", `No requests in the last ${range}.`), o.tot && o.tot.requests ? totalsLine(o.tot) : null]));
}

/* ---------------------------------------------------------------- events: the typed journal */
function warnReq(r) { return r.ms >= 30000 || (r.cached === 0 && r.new >= 4000); }
function eventList(filter, src) {
  const H = src || hdata;
  if (!H || !H.available) return [];
  const ev = [], TYPE = { fail: "error", swap: "swap", lease: "lease", job: "job" }, open = {}, loads = {};
  const recent = H.requests.slice(0, 80);
  for (const e of (H.events || []).slice().sort((a, b) => a.ts - b.ts)) {
    const fm = e.kind === "fail" ? /^(.+) failed with (\d+)$/.exec(e.text) : null;
    if (fm && recent.some((r) => r.model === fm[1] && String(r.status) === fm[2] && Math.abs(r.ts - e.ts) < 10)) continue;   // the request row below carries the details
    const lm = /^(\w+) lease (opened|closed)(?: by (.+))?$/.exec(e.text);
    if (lm) {
      if (lm[2] === "opened") open[lm[1]] = { ts: e.ts, who: lm[3] };
      else { const o = open[lm[1]]; delete open[lm[1]]; ev.push({ ts: e.ts, type: "lease", text: o ? `${lm[1]} lease · job ${jobId(o.who)} · ${hms(o.ts)} to ${hms(e.ts)} · ${dur(e.ts - o.ts)}` : `${lm[1]} lease ended` }); }
      continue;
    }
    const lo = /^(\S+) (loading|ready|loaded|unloaded)$/.exec(e.text);
    if (lo) { (loads[lo[1]] = loads[lo[1]] || []).push(e); continue; }
    ev.push({ ts: e.ts, type: TYPE[e.kind] || "load", text: e.text.replace(/^auto\b/, "speech router").replace(/failed with 499$/, "closed by the client (499)"), model: /^auto\b/.test(e.text) ? "auto" : undefined });
  }
  for (const [k, o] of Object.entries(open)) ev.push({ ts: o.ts, type: "lease", text: `${k} lease · job ${jobId(o.who)} · since ${hms(o.ts)} · running` });
  for (const [m, list] of Object.entries(loads)) {
    if (list.length >= 3) ev.push({ ts: list[list.length - 1].ts, type: "load", model: m, text: `${dn(m)} loaded and unloaded ${Math.ceil(list.length / 2)} times since ${hm(list[0].ts)}` });
    else for (const e of list) ev.push({ ts: e.ts, type: "load", model: m, text: e.text.replace(/^auto\b/, "speech router") });
  }
  const med = {};
  for (const r of H.requests) (med[r.model] = med[r.model] || []).push(r.ms);
  for (const k of Object.keys(med)) med[k] = med[k].length >= 5 ? median(med[k]) : null;
  for (const r of H.requests.slice(0, 80)) {
    const bad = r.status >= 400, cold = r.cached === 0 && r.new >= 4000, slow = med[r.model] && r.ms >= Math.max(10000, 3 * med[r.model]);
    ev.push({ ts: r.ts, type: bad ? "error" : cold || slow ? "warn" : "request", model: r.model,
      text: `${dn(r.model)} · ${r.cached + r.new + r.output > 0 ? `${thou(r.cached + r.new)} in, ${thou(r.output)} out · ` : ""}${(r.ms / 1000).toFixed(1)} s${bad ? (r.status === 499 ? ` · client closed (499)${closeCause(r) ? `, ${closeCause(r)}` : ""}` : ` · status ${r.status}`) : cold ? " · cold prompt" : slow ? ` · ${(r.ms / med[r.model]).toFixed(0)}x its median` : ""}` });
  }
  return ev.filter((e) => !filter || filter(e)).sort((a, b) => b.ts - a.ts);
}
function eventsPanel(filter, o = {}) {
  const all = eventList(filter), kmap = kindMap(), q = evSearch.toLowerCase();
  const pick = (t, e) => (t === "default" ? e.type !== "request" : e.type === t);
  const cnt = (t) => all.filter((e) => pick(t, e)).length;
  const shownAll = all.filter((e) => pick(evFilter, e) && (!q || e.text.toLowerCase().includes(q)));
  const shown = shownAll.slice(0, o.limit || 14);
  const chips = div("filters inline", [["default", "Events"], ["load", "Load"], ["swap", "Swap"], ["lease", "Lease"], ["job", "Build"], ["warn", "Warn"], ["error", "Error"], ["request", "Request"]].filter(([v]) => v === "default" || v === "request" || v === evFilter || cnt(v)).map(([v, t]) => {
    const b = el("button", `fchip ${v}`, t, span("n", cnt(v))); b.type = "button"; b.setAttribute("aria-pressed", String(evFilter === v));
    b.addEventListener("click", () => { evFilter = v; renderPanel(); });
    return b;
  }));
  const search = o.search ? el("input", "fsearch") : null;
  if (search) { search.type = "search"; search.placeholder = "filter"; search.value = evSearch; search.setAttribute("aria-label", "Filter events"); search.dataset.key = "evsearch";
    search.addEventListener("input", () => { evSearch = search.value; renderPanel(); }); }
  const rows_ = shown.map((e) => {
    const first = (e.model || e.text.split(" ")[0]), k = kmap[first] ? kindFor(first, kmap) : null;
    return div(`evrow ${e.type}`, span("et num", hms(e.ts)), span(`tag ${e.type}`, e.type), span("em", k ? span(`kdot ${k}`, el("i")) : null, e.text));
  });
  return el("section", "pn events", div("hd", el("h3", "", "Events", span("qual", "newest first")), div("ctl", chips, search)),
    div("bd flush", rows_.length ? div("evbox", rows_) : div("lane-empty", all.length ? "Nothing matches this filter." : `Nothing happened in the last ${range}.`)));
}

/* ---------------------------------------------------------------- running now: one row per job */
function runningNow() {
  const T = state.tabs, rows_ = [];
  const cl = wholeLease();
  if (cl) { const nm = span("rn", `${jobId(cl.holder) !== cl.holder ? "job " : "lease "}${jobId(cl.holder)} · ${(cl.models || []).join(", ")}`); nm.title = cl.holder; rows_.push(div("rnrow job", span("kdot lease", el("i")), nm, span("re num", `${dur(cl.age)} elapsed`))); }
  if (gpuHolder().rendering) rows_.push(div("rnrow", span("kdot render", el("i")), span("rn", gpuHolder().name), div("meter thin ind", el("i", "active")), span("re num", "")));
  if (T.builds && T.builds.status && T.builds.status.state === "busy") rows_.push(div("rnrow", span("kdot other", el("i")), span("rn", `Build, ${T.builds.status.line}`), div("meter thin ind", el("i", "active")), span("re num", "")));
  return rows_.length ? div("running", label("running now"), rows_) : null;
}

/* ---------------------------------------------------------------- totals and the context panel */
function sumAgg(list) {
  const z = { requests: 0, new: 0, cached: 0, output: 0, busy_s: 0, failed: 0, prefill_tok: 0, prefill_s: 0, decode_tok: 0, decode_s: 0, last: 0 };
  for (const x of list) for (const k of Object.keys(z)) z[k] += k === "last" ? 0 : x[k] || 0;
  z.last = Math.max(0, ...list.map((x) => x.last || 0));
  z.prefill_avg = z.prefill_s ? z.prefill_tok / z.prefill_s : null; z.decode_avg = z.decode_s ? z.decode_tok / z.decode_s : null;
  return z;
}
function totalsLine(a) {
  const bits = [range === "24h" ? "Last 24 h" : `Since ${hm(hdata.since)}`, `${thou(a.requests)} requests`,
    `${thou(a.new)} prompt tokens read${a.prefill_avg ? ` at ${thou(Math.round(a.prefill_avg))} tok/s` : ""} (${thou(a.cached)} reused)`,
    `${thou(a.output)} written${a.decode_avg ? ` at ${a.decode_avg.toFixed(1)} tok/s` : ""}`, `GPU busy ${dur(a.busy_s)}`, `${thou(a.failed)} failed`];
  return div("totline", bits.map((b) => span("", b)));
}
function totalsFor(filter) {
  const H = hdata && hdata.available && hdata.model_totals ? hdata.model_totals : null;
  if (!H) return null;
  const ents = Object.entries(H.models).filter(([m]) => !filter || filter(m));
  return ents.length ? sumAgg(ents.map((e) => e[1])) : null;
}
function totalsPanel(filter) {
  const H = hdata && hdata.available && hdata.model_totals ? hdata.model_totals : null;
  if (!H) return null;
  const kmap = kindMap(), ents = Object.entries(H.models).filter(([m]) => !filter || filter(m)).sort((a, b) => b[1].requests - a[1].requests);
  if (!ents.length) return null;
  const tot = sumAgg(ents.map((e) => e[1])), sp = (v, u) => (v ? `${thou(Math.round(v))}${u}` : "-");
  const cells = (name, a, total) => [td(total ? "totname" : "mdl", total ? "All" : span(`kdot ${kindFor(name, kmap)}`, el("i")), total ? null : dn(name)), td("r num", thou(a.requests)), td("r num", thou(a.new)), td("r num hide-phone", thou(a.cached)), td("r num", thou(a.output)),
    td("r num hide-phone", sp(a.prefill_avg, "")), td("r num", a.decode_avg ? a.decode_avg.toFixed(1) : "-"), td("r num nw hide-phone", dur(a.busy_s)), td(`r num ${a.failed ? "st-bad" : ""}`, thou(a.failed)), td("r num nw hide-phone", a.last ? hm(a.last) : "-")];
  const body = ents.map(([m, a]) => ({ key: `m:${m}`, click: () => openModel(m), cells: cells(m, a) }));
  body.push({ cls: "totrow", cells: cells("", tot, true) });
  return section("Totals", table(["model", { t: "requests", cls: "r" }, { t: "prompt read", cls: "r" }, { t: "reused", cls: "r hide-phone" }, { t: "written", cls: "r" }, { t: "read tok/s", cls: "r hide-phone" }, { t: "write tok/s", cls: "r" }, { t: "busy", cls: "r hide-phone" }, { t: "failed", cls: "r" }, { t: "last used", cls: "r hide-phone" }], body),
    { flush: true, qual: range === "24h" ? "last 24 h" : `since ${hm(hdata.since)}` });
}
function ctxRows(model) {
  const T = state.tabs, sw = T["llama-swap"] || {}, sp = ((sw.models || []).find((x) => x.model === model) || {}).spec || {}, g = T.overview.gpu || {}, m = T.overview.memory || {};
  const sl = liveSlot(model), H = hdata && hdata.available ? hdata : null, last = H ? H.requests.find((r) => r.model === model) : null;
  const nctx = (sl && sl.n_ctx) || sp.ctx, used = sl && sl.context_used ? sl.context_used : last ? last.cached + last.new + last.output : null, out = [];
  if (nctx && used) out.push(mrow("Context", `${kfmt(used)} / ${ctxK(nctx)} · ${Math.round((100 * used) / nctx)} %${sl ? "" : " · last request"}`, (100 * used) / nctx, used / nctx > 0.9 ? "warn" : "active"));
  const proc = (g.processes || []).find((p) => p.model === model), kvl = (k, v) => div("kvl", span("l", k), span("v num", v));
  const rowsx = [];
  if (sp.host_layers) rowsx.push(kvl("Weights", `${proc ? `${gb(proc.mb)} GiB on the card, ` : ""}expert layers ${sp.host_layers} on the host`));
  else if (proc) rowsx.push(kvl("Weights", `all on the card, ${gb(proc.mb)} GiB`));
  if (m.available) out.push(mrow("System RAM", `${g1(gib(m.used))} / ${g1(gib(m.total))} GiB`, (100 * m.used) / m.total, m.used / m.total > 0.9 ? "warn" : "active"));
  if (g.available && g.temp_c != null) out.push(mrow("GPU temp", `${Math.round(g.temp_c)} °C`, (100 * g.temp_c) / 95, g.temp_c >= 83 ? "warn" : "active"));
  return { meters: out.length ? mgrid(...out) : null, lines: rowsx, spec: sp };
}
function essentialsLine(sp) {
  const bits = [sp.file, sp.ctx ? `ctx ${ctxK(sp.ctx)}` : null, sp.kv ? `KV ${sp.kv}` : null, sp.mtp ? `MTP, ${sp.draft_max || "?"} drafted` : null, sp.template].filter(Boolean);
  return bits.length ? div("essent", bits.map((b) => span("", b))) : null;
}
function modelPanel(model) {
  if (!model) return null;
  const r = ctxRows(model);
  if (!r.meters && !r.lines.length) return null;
  return section("Context", [r.meters, ...r.lines, essentialsLine(r.spec)], { qual: dn(model) });
}
function focusModel() {
  const sl = liveSlot();
  if (sl) return sl.model;
  const r = gpuHolder().resident.find((x) => x.state === "ready");
  return r ? r.model : null;
}
function twoOrOne(...nodes) { const n = nodes.filter(Boolean); return n.length > 1 ? div("pair", n) : n[0] || null; }
function closeCause(r) {
  if (r.status !== 499) return "";
  const H = hdata && hdata.available ? hdata : null;
  if (H && (H.events || []).some((e) => /lease closed/.test(e.text) && Math.abs(e.ts - r.ts) <= 20)) return "the job ended";
  if (r.ms >= 250000) return "a long wait, likely a client timeout";
  return "";
}
const statusText = (r) => (r.status === 499 ? "client closed (499)" : String(r.status));

/* ---------------------------------------------------------------- Overview */
function viewOverview() {
  const P = state.pulse || {}, H = hdata && hdata.available ? hdata : null;
  const out = [strip(P), runningNow(), metricsPanel(), div("pair", activityPanel(null, { force: true }), cardPanel()), totalsPanel(), twoOrOne(timelinePanel(), modelPanel(focusModel())), historyPanel(H ? H.requests : [], "ov", { tot: H && H.model_totals ? H.model_totals.all : null }), eventsPanel(null)];
  return [div("ov2", out)];
}

/* ---------------------------------------------------------------- workload tabs: one template */
function members(id) {
  const wl = WL[id], T = state.tabs, sw = T["llama-swap"] || {}, models = [];
  for (const g of sw.groups || []) for (const m of g.members || []) if (wl.model(m.model, g.name) && !models.some((x) => x.model === m.model)) models.push({ model: m.model, group: g.name });
  for (const r of sw.running || []) if (!models.some((x) => x.model === r.model) && wl.model(r.model, r.group)) models.push({ model: r.model, group: r.group });
  for (const name of Object.keys((hdata && hdata.models) || {})) if (!models.some((x) => x.model === name) && wl.model(name, null)) models.push({ model: name, group: null });   // seen in the history, not in the config
  const units = ((T.services && T.services.units) || []).filter((u) => wl.svc.test(u.service));
  const managed = ((T.services && T.services.managed) || []).filter((x) => wl.svc.test(x.service));
  return { models, units, managed, names: new Set(models.map((m) => m.model)) };
}
function tabState(id) {
  // "error" only when something in the tab failed: a unit, or a request in the range; "warn" for a restarted unit
  if (!state) return "";
  const T = state.tabs, H = hdata && hdata.available ? hdata : null;
  if (id === "overview") return "";
  if (id === "services") { const u = (T.services && T.services.units) || []; return u.some((x) => x.state === "error") ? "error" : u.some((x) => x.state === "warn") ? "warn" : ""; }
  if (id === "llama-swap") { const w = worst((TABS.find((t) => t[0] === id)[3] || []).map((r) => T[r] && T[r].status && T[r].status.state)); return w === "ok" ? "" : w; }
  if (WL[id]) {
    const m = members(id);
    if (m.units.some((u) => u.state === "error")) return "error";
    return m.units.some((u) => u.state === "warn") ? "warn" : "";
  }
  return "";
}

function unitsBlock(m, title) {
  const rows_ = [...m.units.map((u) => ({ name: u.kind === "timer" ? `${u.service} timer` : u.service, st: u.state === "ok" ? "" : u.state, line: u.line, up: u.kind === "timer" ? (u.next ? `next ${hm(u.next)}` : "-") : u.since ? short(state.ts - u.since) : "-", rs: u.restarts, u })),
    ...m.managed.map((x) => ({ name: x.service, st: "", line: modelWord(x.state === "stopped" ? "" : x.state), up: "-", rs: null, managed: true }))];
  if (!rows_.length) return null;
  const failed = rows_.filter((r) => r.u && r.u.state === "error");
  return section(title || "Units", [table(["unit", "state", { t: "up", cls: "r" }, { t: "restarts", cls: "r hide-phone" }], rows_.map((r) => ({ cls: r.st === "error" ? "bad" : "", cells: [td("", r.name, r.managed ? span("dim", "  llama-swap") : null), status(r.st, r.line), td("r num nw", r.up), td(`r num hide-phone ${r.rs > 0 ? "st-bad" : "dim"}`, r.rs == null ? "-" : r.rs)] }))),
    ...failed.map((r) => div("ufail", div("", `${r.name} failed${r.u.exit_code != null ? `, exit ${r.u.exit_code}` : ""}${r.u.failed_at ? ` at ${hm(r.u.failed_at)} (${ago(r.u.failed_at)})` : ""}`), r.u.log && r.u.log.length ? log(r.u.log) : null))],
    { flush: true, count: rows_.length });
}
const idleOpen = {};
function modelsBlock(m, reqs, id) {
  if (!m.models.length) return null;
  const kmap = kindMap(), res = new Map(gpuHolder().resident.map((r) => [r.model, r]));
  const mrow = (x) => {
    const mine = reqs.filter((r) => r.model === x.model), [t, c] = stateOf(x.model), r = res.get(x.model);
    return { key: `m:${x.model}`, click: () => openModel(x.model), mine: mine.length, cells: [td("mdl", span(`kdot ${kindFor(x.model, kmap)}`, el("i")), dn(x.model)), td("", x.model === "auto" && r ? span("dim", routerNote()) : c === "off" ? span("dim", t) : span(`pill ${c}`, t)), td("r num hide-phone", r && r.ttl ? short(r.ttl) : "-"), td("r num", thou(mine.length)), td("r num nw", median(mine.map((q) => q.decode)) ? `${median(mine.map((q) => q.decode)).toFixed(1)} t/s` : "-")] };
  };
  const all = m.models.map(mrow), live = all.filter((x) => x.mine || res.has(x.key.slice(2))), idle = all.filter((x) => !live.includes(x));
  const rows_ = live.slice();
  if (idle.length) {
    const open = !!idleOpen[id];
    rows_.push({ key: `idle:${id}`, cls: "idlerow", click: () => { idleOpen[id] = !open; renderPanel(); }, cells: [td("", open ? `Hide ${idle.length} idle` : `${idle.length} more, idle in this range`), td(), td(), td(), td()] });
    if (open) rows_.push(...idle);
  }
  if (!live.length) {
    const b = el("button", "muted-line linkish", idleOpen[id] ? `Hide ${idle.length} idle` : `${idle.length} models, none loaded or used in this range`);
    b.type = "button"; b.addEventListener("click", () => { idleOpen[id] = !idleOpen[id]; renderPanel(); });
    if (idleOpen[id]) return section("Models", table(["model", "state", { t: "idle unload", cls: "r hide-phone" }, { t: "requests", cls: "r" }, { t: "decode median", cls: "r" }], [...rows_.slice(0, -1), ...idle]), { flush: true, count: m.models.length });
    return section("Models", b, { count: m.models.length });
  }
  return section("Models", table(["model", "state", { t: "idle unload", cls: "r hide-phone" }, { t: "requests", cls: "r" }, { t: "decode median", cls: "r" }], rows_),
    { flush: true, count: m.models.length });
}
function workloadMetrics(id, m, reqs, reqs24 = []) {
  const wl = WL[id], H = hdata && hdata.available ? hdata : null, N = 48, res = gpuHolder().resident.filter((r) => m.names.has(r.model)).length;
  const cells = [];
  if (m.models.length) cells.push(mcell("Loaded", res, `/ ${m.models.length}`, { sub: res ? gpuHolder().resident.filter((r) => m.names.has(r.model)).map((r) => r.model).join(", ") : reqs.length ? `last used ${hm(Math.max(...reqs.map((r) => r.ts)))}` : reqs24.length ? `last used ${hm(Math.max(...reqs24.map((r) => r.ts)))}` : "never used in 24 h" }));
  if (reqs.length && H) {
    const durs = reqs.map((r) => r.ms).filter((x) => x > 0), [pv, pu] = fmtMs(pctile(durs, 0.95)), dm = median(reqs.map((r) => r.decode)), failed = reqs.filter((r) => r.status >= 400).length;
    const top = reqs.reduce((a, r) => { a[r.model] = (a[r.model] || 0) + 1; return a; }, {}), lead_ = Object.keys(top).sort((x, y) => top[y] - top[x])[0];
    cells.push(mcell("Requests", thou(reqs.length), "", { sparkEl: sparkBars(bucketBy(reqs, H.since, H.until, N, (b) => b.length).map((x) => x || 0), { u: "requests", lab: "requests" }), qual: range }));
    if (dm) cells.push(mcell("Decode median", dm.toFixed(1), "tok/s", { sparkEl: sparkStep(modelReqs(lead_), (r) => (r.decode > 0 ? r.decode : null), modelRuns(lead_), { u: "tok/s", lab: "decode" }), qual: lead_ }));
    { const rs_ = reqs.slice().sort((a, b) => a.ts - b.ts), pm = rollP95(rs_); cells.push(mcell("P95 duration", pv, pu, { sparkEl: sparkStep(rs_, (r) => (pm.has(r.id) ? pm.get(r.id) / 1000 : null), null, { u: "s", lab: "p95 duration" }) })); }
    if (failed) cells.push(mcell("Failed", failed, "", { cls: "bad", sub: range }));
  }
  if (!cells.length && m.units.length) cells.push(mcell("Units", m.units.length, "", { sub: `${m.units.filter((u) => u.state === "ok").length} healthy` }));
  return cells.length ? el("section", "pn metrics solo", div("mstrip", mgroup(wl.title, `kind-${wl.kind}`, cells))) : null;
}
function leaseBlock(kind) {
  const L = (state.tabs.leases && state.tabs.leases.gpu_leases) || [], list = L.filter((l) => l.kind === kind);
  if (!list.length) return null;
  return section(`${sentence(kind)} lease`, list.map((le) => [
    kv([["Holder", idSpan(le.holder)], ["Models", (le.models || []).join(", ")], ["Open for", dur(le.age)], ["Last beat", `${short(le.beat_age)} ago`], ["Beats missed", `${le.beats_missed} of ${le.beats_allowed}`], ["Ended", le.ended]]),
    div("gap", mgrid(mrow("Idle left", `${short(le.idle_left)} of ${short(le.max_idle_s)}`, 100 * le.idle_left / le.max_idle_s, le.idle_left < 30 ? "warn" : "active"),
      mrow("Time left", `${short(le.total_left)} of ${short(le.max_total_s)}`, 100 * le.total_left / le.max_total_s, "active")))]), { qual: "GPU lease" });
}
function extraBlocks(id) {
  const T = state.tabs, h = gpuHolder(), out = [];
  out.push(leaseBlock(id));   // a lease kind with the tab's id: voice, or a whole-card kind an overlay names after its tab
  if (id === "speech") {
    const R = T.router, rh = R && R.health;
    if (R && R.loaded && rh) out.push(section("Router", [kv([["Status", rh.status], ["Speech", rh.speech_model], ["Translate", rh.translate_model], ["Speakers", rh.speakers_model]]),
      R.jobs && R.jobs.length ? part("Jobs", rows(R.jobs.map((j) => row(`${j.method} ${j.path}`, j.id, span("num", dur(j.elapsed)))))) : null], { qual: "language routing" }));
  }
  out.push(...plugCall("sections", id, T, h, KIT));   // plugins: sections(tab id, tabs, holder, KIT) -> [section]
  return out.filter(Boolean);
}
function idleModels(m, reqs24, id) {
  if (!m.models.length) return null;
  const kmap = kindMap(), last = {}, cnt = {};
  for (const r of reqs24) { if (!m.names.has(r.model)) continue; last[r.model] = Math.max(last[r.model] || 0, r.ts); cnt[r.model] = (cnt[r.model] || 0) + 1; }
  const used = m.models.filter((x) => last[x.model]).sort((a, b) => last[b.model] - last[a.model]), never = m.models.length - used.length;
  const body = [];
  if (used.length) body.push(table(["model", { t: "last used", cls: "r" }, { t: "requests, 24 h", cls: "r" }], used.map((x) => ({ key: `m:${x.model}`, click: () => openModel(x.model), cells: [td("mdl", span(`kdot ${kindFor(x.model, kmap)}`, el("i")), dn(x.model)), td("r num nw", hm(last[x.model])), td("r num", thou(cnt[x.model]))] }))));
  if (never) body.push(div("muted-line", used.length ? `${never} more, never used in 24 h` : `${m.models.length} models, not loaded, never used in 24 h`));
  return section("Models", body, { flush: true, count: m.models.length });
}
function workloadView(id) {
  const wl = WL[id], m = members(id), H = hdata && hdata.available ? hdata : null, reqs = H ? H.requests.filter((r) => m.names.has(r.model)) : [];
  const idle = !reqs.length && !gpuHolder().resident.some((r) => m.names.has(r.model)), reqs24 = idle && H24() && H24().available ? H24().requests.filter((r) => m.names.has(r.model)) : [];
  const hasName = (text) => [...m.names].some((n) => text.includes(n)) || m.units.some((u) => text.includes(u.service)) || m.managed.some((x) => text.includes(x.service));
  const evf = (e) => hasName(e.text) || e.text.includes(`${id} lease`) || plugCall("eventFilter", id, e).some(Boolean);
  const hasEvents = eventList(evf, idle ? H24() : null).some((e) => e.type !== "request");
  const out = [workloadMetrics(id, m, reqs, reqs24), activityPanel((n) => m.names.has(n), { cls: `kind-${wl.kind}` }),
    twoOrOne(idle ? idleModels(m, reqs24, id) : modelsBlock(m, reqs, id), modelPanel((gpuHolder().resident.find((r) => m.names.has(r.model) && r.state === "ready") || {}).model)), totalsPanel((n) => m.names.has(n)), ...extraBlocks(id), reqs.length ? historyPanel(reqs, id, { limit: wlLimit[id] || 10, onMore: () => { wlLimit[id] = (wlLimit[id] || 10) + 10; }, tot: totalsFor((n) => m.names.has(n)) }) : null,
    unitsBlock(m), hasEvents ? eventsPanel(evf) : null];
  const body = out.filter(Boolean);
  if (body.length <= 1) body.push(section(wl.title, empty("Nothing to show yet")));
  return [div("wl", body)];
}
function gpuView() {
  const T = state.tabs, g = T.overview.gpu, m = T.overview.memory || {}, c = T.overview.cpu || {}, k = T.overview.disk || {};
  const H = hdata && hdata.available ? hdata : null, gOk = g && g.available;
  const hs = (key, grp) => (H && H[grp] && H[grp][key] ? H[grp][key].v : null);
  const strip_ = el("section", "pn metrics gh", div("mstrip",
    mgroup("Card", "g-card", [
      mcell("GPU load", gOk ? Math.round(g.util_pct) : "-", "%", { spark: hs("util", "gpu"), sparkOpts: { max: 100 } }),
      mcell("VRAM", gOk ? gb(g.used_mb) : "-", gOk ? `/ ${gb(g.total_mb)} GiB` : "GiB", { spark: hs("vram", "gpu"), sparkOpts: { max: gOk ? g.total_mb : 12288 } }),
      mcell("Temperature", gOk && g.temp_c != null ? Math.round(g.temp_c) : "-", "°C", { spark: hs("temp", "gpu"), sparkOpts: { min: 25, max: 95 }, cls: gOk && g.temp_c >= 90 ? "bad" : gOk && g.temp_c >= 83 ? "warn" : "" }),
      mcell("Power", gOk && g.power_w != null ? Math.round(g.power_w) : "-", gOk && g.power_limit_w ? `/ ${Math.round(g.power_limit_w)} W` : "W", { spark: hs("power", "gpu"), sparkOpts: { max: gOk && g.power_limit_w ? g.power_limit_w : 170 } }),
      gOk && g.fan_pct != null ? mcell("Fan", Math.round(g.fan_pct), "%") : null,
    ].filter(Boolean)),
    mgroup("Host", "g-host", [
      mcell("CPU", c.util_pct != null ? Math.round(c.util_pct) : "-", "%", { spark: hs("cpu", "host"), sparkOpts: { max: 100 }, sub: c.cores ? `${c.cores} cores${c.load ? `, load ${c.load[0].toFixed(1)}` : ""}` : "" }),
      mcell("RAM", m.available ? g1(gib(m.used)) : "-", m.available ? `/ ${g1(gib(m.total))} GiB` : "GiB", { spark: hs("mem", "host"), sparkOpts: { max: m.available ? m.total : undefined } }),
      m.available && m.swap_used != null ? mcell("Swap", g1(gib(m.swap_used)), "GiB") : null,
      k.available ? mcell("Disk free", bytes(k.free, 0).split(" ")[0], `${bytes(k.free, 0).split(" ")[1]} of ${bytes(k.total, 0)}`) : null,
    ].filter(Boolean))));
  const procs = section("Processes on the card", gOk && g.processes.length ? table(["process", "pid", "model", { t: "vram", cls: "r" }],
    g.processes.map((p) => [td("", p.name), td("num", p.pid), td("", p.model ? span(`kdot ${kindFor(p.model)}`, el("i")) : p.manual ? span("kdot manual", el("i")) : null, p.model || (p.manual ? "started outside llama-swap" : "")), td("r num", `${gb(p.mb)} GiB`)]))
    : empty("No process is using the card"), { flush: true, count: gOk ? g.processes.length : 0 });
  return [div("ov2", [strip_, procs, div("pair even", cardPanel(), timelinePanel())])];
}
function eventsView() { return [div("ov2", [eventsPanel(null, { limit: 200, search: true })])]; }

/* ---------------------------------------------------------------- overview and requests: the request list */
function reqRows(list, o = {}) {
  const kmap = kindMap();
  const heads = ["time", "model", { t: "status", cls: "hide-phone" }, { t: "cached", cls: "r hide-phone" }, { t: "new", cls: "r hide-phone" }, { t: "output", cls: "r hide-phone" }, { t: "tok/s", cls: "r" }, { t: "duration", cls: "r" }];
  const body = list.map((r) => {
    const bad = r.status >= 400;
    return { key: reqKey(r), cls: bad ? "bad" : "", click: () => openReq(r),
      cells: [td("num nw", hms(r.ts)), td("mdl", chip(r.model || "?", kmap)), td(`hide-phone num ${bad ? "st-bad" : "dim"}`, r.status), td("r num hide-phone", r.cached ? thou(r.cached) : "-"), td("r num hide-phone", r.new ? thou(r.new) : "-"),
        td("r num hide-phone", r.output ? thou(r.output) : "-"), td("r num", r.decode > 0 ? r.decode.toFixed(1) : "-"), td("r num nw", `${(r.ms / 1000).toFixed(1)} s`)] };
  });
  return table(heads, body);
}
function tokensChart(list) {
  // one column per request, square root scale so one huge prompt does not flatten the rest; the largest is labelled
  const items = list.slice(0, 40).reverse();
  if (!items.length) return null;
  const tot = (r) => r.cached + r.new + r.output, maxTok = Math.max(1, ...items.map(tot));
  const box = div("tchart");
  for (const r of items) {
    const col = div("tcol"), h = Math.sqrt(tot(r) / maxTok);
    for (const k of ["output", "new", "cached"]) { const i = el("i", k); i.style.height = `${(100 * h * r[k]) / (tot(r) || 1)}%`; col.append(i); }
    box.append(col);
  }
  return section("tokens per request", [div("tlegend", span("vl cached", el("i"), "cached"), span("vl new", el("i"), "new prompt"), span("vl output", el("i"), "output")),
    div("tframe", box, span("cmax", `max ${thou(maxTok)}`), span("cleft", hm(items[0].ts)), span("cnow", hm(items[items.length - 1].ts)))], { cls: "tpr", qual: `last ${items.length}, square root scale` });
}
function totalsView(H) {
  const t = H.totals, hit = t.cached + t.new ? (100 * t.cached) / (t.cached + t.new) : 0;
  const speed = (v) => (v == null ? "-" : `${v.toFixed(1)} tok/s`);
  return section("totals", el("dl", "kv2", [["requests", thou(t.requests)], ["failed", t.errors ? span("bad", thou(t.errors)) : "0"], ["new prompt tokens", thou(t.new)], ["cached", `${thou(t.cached)}${t.cached ? `  (${hit.toFixed(0)} % hit)` : ""}`],
    ["output tokens", thou(t.output)], ["decode median", speed(t.decode_p50)], ["decode best", speed(t.decode_best)], ["prefill median", speed(t.prefill_p50)], ["prefill best", speed(t.prefill_best)]]
    .flatMap(([k, v]) => [el("dt", "", k), el("dd", "num", v)])), { cls: "totals", qual: `all models, last ${range}` });
}
function requestsPanel(limit) {
  const H = hdata;
  if (!H || !H.available) return [section("recent requests", empty(H ? "History is off" : "Reading history", H && H.reason), { cls: "reqs" })];
  const list = H.requests.slice(0, limit);
  const left = list.length ? [reqRows(list), limit < H.requests.length ? div("more", linkTo(`All ${thou(H.requests.length)} requests`, "requests")) : null]
    : div("lane-empty", `No requests in the last ${range}. Measured, nothing asked.`);
  return [section("recent requests", left, { cls: "reqs", flush: true, qual: `newest first, click one for its record` }),
    div("rside", tokensChart(H.requests), totalsView(H))];
}


/* ---------------------------------------------------------------- overview */
function failures(T) {
  // everything that failed, from the server's failures object: units (exit code, when), other parts in error, failed requests
  const f = state && state.failures, out = [];
  if (f) {
    for (const u of f.units) out.push(`${u.service} ${u.line || "failed"}${u.exit_code != null && !/exit/.test(u.line || "") ? `, exit code ${u.exit_code}` : ""}${u.at ? ` at ${hm(u.at)}` : ""}`);
    for (const o of f.other) out.push(sentence(o.line || `${o.part} failed`));
    const n = hdata && hdata.available ? hdata.totals.errors : f.requests.count;
    if (n) out.push(`${n} ${n === 1 ? "request" : "requests"} failed in the last ${hdata && hdata.available ? range : "hour"}`);
  }
  return out;
}
function healthLine(T, P) {
  // the top bar line: what is normal, or the warnings (yellow). Failures are in the band under the bar, not here.
  const bad = problems(T), warn = bad.filter((p) => p.st === "warn");
  const g = T.overview.gpu, hold = gpuHolder(T);
  if (!(g && g.available)) return { cls: "warn", text: "The GPU cannot be read" };
  if (bad.some((p) => p.st === "error")) return { cls: "", text: "" };
  if (warn.length) return { cls: "warn", text: warn.map((p) => sentence(p.text)).join("; ") };
  const what = pulseWord(P) === "Idle" ? (hold.manual.length ? `${hold.manual[0].name} (pid ${hold.manual[0].pid}) holds ${gb(hold.manualMb)} GiB outside llama-swap` : "nothing running")
    : P.word === "Working" ? `${(P.stage_active || []).join(" and ") || "a job"} at work` : `${pulseWord(P).toLowerCase()} on ${dn(P.model || "a model")}`;
  return { cls: "", text: `healthy · ${what}` };
}

function viewRequests() {
  const H = hdata;
  if (!H || !H.available) return [div("page", section("requests", empty(H ? "History is off" : "Reading history", H && H.reason)))];
  const kmap = kindMap(), all = H.requests, by = {};
  for (const r of all) { const b = by[r.model] || (by[r.model] = { model: r.model, n: 0, out: 0, tps: [], pps: [], ms: 0, err: 0 }); b.n++; b.out += r.output; b.ms += r.ms; if (r.decode > 0) b.tps.push(r.decode); if (r.prefill > 0) b.pps.push(r.prefill); if (r.status >= 400) b.err++; }
  const models = Object.values(by).sort((a, b) => b.n - a.n);
  if (reqFilter !== "all" && reqFilter !== "failed" && !by[reqFilter]) reqFilter = "all";
  const out = [];
  if (models.length) out.push(section("by model", table(["model", { t: "requests", cls: "r" }, { t: "failed", cls: "r" }, { t: "decode median", cls: "r" }, { t: "prefill median", cls: "r hide-phone" }, { t: "output tokens", cls: "r hide-phone" }, { t: "time busy", cls: "r hide-phone" }],
    models.map((b) => ({ key: `m:${b.model}`, click: () => openModel(b.model), cells: [td("mdl", chip(b.model, kmap)), td("r num", thou(b.n)), td(`r num ${b.err ? "st-bad" : ""}`, b.err), td("r num nw", median(b.tps) ? `${median(b.tps).toFixed(1)} tok/s` : "-"),
      td("r num nw hide-phone", median(b.pps) ? `${thou(median(b.pps))} tok/s` : "-"), td("r num hide-phone", thou(b.out)), td("r num nw hide-phone", short(b.ms / 1000))] }))), { flush: true, qual: `last ${range}, click a model`, cls: "bymodel" }));
  const nFail = all.filter((r) => r.status >= 400).length;
  const opts = [["all", `all ${thou(all.length)}`], ...models.map((b) => [b.model, b.model]), ["failed", `failed only ${nFail}`]];
  const chips = div("filters", opts.map(([v, t]) => {
    const b = el("button", "fchip", t); b.type = "button"; b.setAttribute("aria-pressed", String(reqFilter === v));
    b.addEventListener("click", () => { reqFilter = v; reqLimit = 50; renderPanel(); });
    return b;
  }));
  const list = reqFilter === "all" ? all : reqFilter === "failed" ? all.filter((r) => r.status >= 400) : all.filter((r) => r.model === reqFilter);
  const shown = list.slice(0, reqLimit);
  const more = list.length > shown.length ? el("button", "linkish", `${Math.min(50, list.length - shown.length)} more of ${thou(list.length - shown.length)}`) : null;
  if (more) { more.type = "button"; more.addEventListener("click", () => { reqLimit += 50; renderPanel(); }); }
  out.push(section("requests", [chips, shown.length ? reqRows(shown) : div("lane-empty", reqFilter === "failed" ? `Nothing failed in the last ${range}.` : `No requests in the last ${range}.`), more ? div("more", more) : null],
    { cls: "reqs", flush: true, qual: `newest first, ${thou(shown.length)} of ${thou(list.length)}` }));
  out.push(div("rside", tokensChart(list.length ? list : all), totalsView(H)));
  return [div("reqpage", out)];
}

/* ---------------------------------------------------------------- drawer: one request, or one model */
function drawerRequest() {
  const H = hdata, r = H && H.requests.find((q) => q.id === sel.id && q.ts === sel.ts);
  if (!r) return [div("dh", el("h3", "", "Request"), closeBtn()), div("db", empty("This request is no longer in the range", "Pick a longer range, or it has aged out of the 24 hours the recorder keeps."))];
  const kmap = kindMap(), kind = kindFor(r.model, kmap), total = r.cached + r.new + r.output, bad = r.status >= 400;
  const stack = div("sbarx big", ["cached", "new", "output"].map((k) => { const i = el("i", k); i.style.width = `${total ? (100 * r[k]) / total : 0}%`; return i; }));
  const readS = r.prefill > 0 ? r.new / r.prefill : null, writeS = r.decode > 0 ? r.output / r.decode : null;
  const other = readS != null && writeS != null ? Math.max(0, r.ms / 1000 - readS - writeS) : null;
  const h3 = el("h3", "", span(`kdot ${kind}`, el("i")), r.model || "?");
  h3.id = "drawer-title";
  return [div("dh", h3, closeBtn()),
    div("db",
      div("dsub", `${new Date(r.ts * 1000).toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false })}, ${ago(r.ts)}`, span(`code ${bad ? "bad" : ""}`, ` ${r.status === 499 ? statusText(r) : `status ${r.status}`}`)),
      part("Tokens", [stack, el("dl", "kv2", [["cached prompt", thou(r.cached)], ["new prompt", thou(r.new)], ["output", thou(r.output)], ["prompt in all", thou(r.cached + r.new)], ["cache hit", r.cached + r.new ? `${(100 * r.cached / (r.cached + r.new)).toFixed(0)} %` : "-"]].flatMap(([k, v]) => [el("dt", "", k), el("dd", "num", v)]))]),
      part("Speed", el("dl", "kv2", [["prefill", r.prefill > 0 ? `${r.prefill.toFixed(1)} tok/s` : "not reported"], ["decode", r.decode > 0 ? `${r.decode.toFixed(1)} tok/s` : "not reported"]].flatMap(([k, v]) => [el("dt", "", k), el("dd", "num", v)]))),
      part("Time", [el("dl", "kv2", [["duration", `${(r.ms / 1000).toFixed(2)} s`], ["reading the prompt", readS != null ? `${readS.toFixed(2)} s` : "-"], ["writing", writeS != null ? `${writeS.toFixed(2)} s` : "-"],
        ["everything else", other != null ? `${other.toFixed(2)} s` : "-"]].flatMap(([k, v]) => [el("dt", "", k), el("dd", "num", v)])),
        div("note", "Duration includes loading the model when it was not resident, and any wait in llama-swap's queue. The speeds above are llama-swap's own, never derived from the duration.")]),
      part("Where", el("dl", "kv2", [["path", r.path || "-"], ["request id", `#${r.id}`], ["capture", r.capture ? "llama-swap holds the prompt and reply" : "none kept"]].flatMap(([k, v]) => [el("dt", "", k), el("dd", "num", v)]))),
      r.status === 499 ? part("Closed by the client", div("note", closeCause(r) ? `Cause: ${closeCause(r)}.` : "The client hung up before the reply was finished. The server does not say why.")) : null)];
}
function drawerModel() {
  const name = sel.name, H = hdata, T = state.tabs, sw = T["llama-swap"], isManual = name.startsWith("manual:");
  const kmap = kindMap(), kind = isManual ? "manual" : kindFor(name, kmap);
  const spec = (sw.models || []).find((m) => m.model === name);
  const running = (sw.running || []).find((r) => r.model === name);
  const lane = H && H.available ? H.lanes.find((l) => l.model === name) : null;
  const reqs = H && H.available ? H.requests.filter((r) => r.model === name) : [];
  const h3 = el("h3", "", span(`kdot ${kind}`, el("i")), isManual ? name.replace("manual:", "manual ") : name);
  h3.id = "drawer-title";
  const body = [div("dsub", isManual ? "A process on the card that llama-swap did not start." : `${spec && spec.group ? `group ${spec.group}` : ""}${running ? `, ${running.state}, up ${short(running.age)}` : ", not loaded"}`)];
  if (spec) body.push(part("Config", [el("dl", "kv2", [["idle unload", (running && running.ttl) || spec.ttl ? short((running && running.ttl) || spec.ttl) : "never"], ["aliases", (spec.aliases || []).join(", ") || "none"], ["group", spec.group || "none"]].flatMap(([k, v]) => [el("dt", "", k), el("dd", "num", v)])),
    spec.cmd ? [div("lab sm", "command"), el("pre", "cmd", spec.cmd.replace(/ (--?[a-zA-Z][\w-]*)/g, "\n  $1").trim())] : null]));
  if (name === "auto") body.push(part("Router", div("note", routerNote())));
  const sl = liveSlot(name);
  if (sl) body.push(part("Working now", el("dl", "kv2", (sl.phase === "reading"
    ? [["state", "Reading"], ["prompt", `${thou(sl.prompt_done)} / ${thou(sl.prompt_total)} tokens · ${Math.round((100 * sl.prompt_done) / sl.prompt_total)} %`], ["reused", thou(sl.reused)]]
    : [["state", "Generating"], ["written", `${thou(sl.decoded)} tokens`], ["speed now", sl.rate ? `${sl.rate.toFixed(1)} tok/s` : "-"]]).flatMap(([k, v]) => [el("dt", "", k), el("dd", "num", v)]))));
  if (running && !isManual && name !== "auto") { const cr = ctxRows(name); body.push(part("Context", [cr.meters, ...cr.lines])); }
  if (spec && spec.spec && spec.spec.file) {
    const sp = spec.spec;
    body.push(part("Model file", el("dl", "kv2", [["file", sp.file], ["context", sp.ctx ? `${thou(sp.ctx)} tokens` : "-"], ["KV cache", sp.kv || "-"], ["slots", sp.slots || "-"], ["batch", sp.batch || "-"],
      ["MTP", sp.mtp ? `on, up to ${sp.draft_max || "?"} drafted tokens (the server reports no acceptance rate)` : "off"], ["template", sp.template || "default"], ["vision", sp.vision ? "yes" : "no"],
      ["weights", sp.host_layers ? `expert layers ${sp.host_layers} on the host` : "all on the card"]].flatMap(([k, v]) => [el("dt", "", k), el("dd", "num", v)]))));
  }
  const mt = hdata && hdata.available && hdata.model_totals ? hdata.model_totals.models[name] : null;
  if (mt) body.push(part("Totals", el("dl", "kv2", [["requests", thou(mt.requests)], ["prompt read", `${thou(mt.new)}${mt.prefill_avg ? ` at ${thou(Math.round(mt.prefill_avg))} tok/s` : ""}`], ["reused", thou(mt.cached)], ["written", `${thou(mt.output)}${mt.decode_avg ? ` at ${mt.decode_avg.toFixed(1)} tok/s` : ""}`],
    ["busy", dur(mt.busy_s)], ["failed", thou(mt.failed)], ["last used", mt.last ? hm(mt.last) : "-"]].flatMap(([k, v]) => [el("dt", "", k), el("dd", "num", v)])), `last ${range}`));
  if (running) body.push(part("Now", el("dl", "kv2", [["state", modelWord(running.state)], ["port", running.port], ["up", short(running.age)]].flatMap(([k, v]) => [el("dt", "", k), el("dd", "num", v)]))));
  if (lane) {
    const runs = lane.runs.slice().reverse().slice(0, 8);
    body.push(part("Load and unload", runs.length ? rows(runs.map((q) => row(`${hm(q.t0)} to ${q.t1 >= H.until - 15 ? "now" : hm(q.t1)}`, q.state === "ready" ? "resident" : "loading", span("num dim", short(q.t1 - q.t0))))) : div("note", "Not resident in this range."), `last ${range}`));
  }
  body.push(part("Requests", reqs.length ? [el("dl", "kv2", [["count", thou(reqs.length)], ["failed", thou(reqs.filter((r) => r.status >= 400).length)], ["decode median", median(reqs.map((r) => r.decode)) ? `${median(reqs.map((r) => r.decode)).toFixed(1)} tok/s` : "-"],
    ["prefill median", median(reqs.map((r) => r.prefill)) ? `${median(reqs.map((r) => r.prefill)).toFixed(1)} tok/s` : "-"], ["output tokens", thou(reqs.reduce((a, r) => a + r.output, 0))]].flatMap(([k, v]) => [el("dt", "", k), el("dd", "num", v)])),
    rows(reqs.slice(0, 6).map((r) => row(hms(r.ts), `${thou(r.new)} new, ${thou(r.output)} out`, span("num dim", r.decode > 0 ? `${r.decode.toFixed(1)} tok/s` : "-"), { onClick: () => openReq(r) })))] : div("note", `No requests in the last ${range}.`), `last ${range}`));
  return [div("dh", h3, closeBtn()), div("db", body)];
}
function closeBtn() { const b = el("button", "dclose", "Close"); b.type = "button"; b.addEventListener("click", closeDrawer); return b; }
function renderDrawer() {
  const d = $("drawer"), scrim = $("scrim");
  if (!sel || !state) {
    if (!d.hidden) { d.hidden = true; scrim.hidden = true; document.body.classList.remove("drawer-open"); }
    drawerKey = ""; drawerText = "";
    return;
  }
  let nodes;
  try { nodes = sel.type === "req" ? drawerRequest() : drawerModel(); } catch (e) { nodes = [div("dh", el("h3", "", "Could not draw this"), closeBtn()), div("db", empty(String(e)))]; }
  nodes = nodes.filter(Boolean);
  const key = sel.type === "req" ? reqKey(sel) : `m:${sel.name}`, text = nodes.map((n) => n.textContent).join("|"), wasHidden = d.hidden;
  if (wasHidden || key !== drawerKey || text !== drawerText) {
    const db0 = d.querySelector(".db"), keep = db0 && key === drawerKey ? db0.scrollTop : 0, hadFocus = d.contains(document.activeElement);
    d.replaceChildren(...nodes);
    const db = d.querySelector(".db");
    if (db) db.scrollTop = keep;
    drawerKey = key; drawerText = text;
    if (hadFocus && !wasHidden) d.querySelector(".dclose").focus();
  }
  if (wasHidden) {
    d.hidden = false; scrim.hidden = false; document.body.classList.add("drawer-open");
    d.querySelector(".dclose").focus();
  }
}
document.addEventListener("keydown", (e) => {
  if (!sel) return;
  if (e.key === "Escape") { closeDrawer(); return; }
  if (e.key !== "Tab") return;
  const f = [...$("drawer").querySelectorAll("button, a[href], input, select, textarea, [tabindex]:not([tabindex='-1'])")].filter((x) => !x.disabled);
  if (!f.length) return;
  const first = f[0], last = f[f.length - 1], ae = document.activeElement;
  if (!$("drawer").contains(ae)) { e.preventDefault(); first.focus(); }
  else if (e.shiftKey && ae === first) { e.preventDefault(); last.focus(); }
  else if (!e.shiftKey && ae === last) { e.preventDefault(); first.focus(); }
});
$("scrim").addEventListener("click", closeDrawer);

/* ---------------------------------------------------------------- Models (was GPU & Models) */
function viewModels() {
  const T = state.tabs, g = T.overview.gpu, sw = T["llama-swap"], L = T.leases, R = T.router;
  const out = [];
  const h = gpuHolder(T), kmap = kindMap();
  const resState = Object.fromEntries(h.resident.map((r) => [r.model, r.state]));
  if (!(L.holders.length || L.gpu_leases.length)) out.push(div("muted-line", span("", "No lease open."), linkTo("Card and VRAM map on GPU & Host", "gpu")));
  else out.push(section("leases", [
    L.holders.length && !L.gpu_leases.length ? rows(L.holders.map((x) => row(x.who, x.what, span("dim nw", x.since ? ago(x.since) : "")))) : null,
    L.gpu_leases.map((le) => part(`${sentence(le.kind)} lease`, [
      kv([["Holder", idSpan(le.holder)], ["Models", (le.models || []).join(", ")], ["Open for", dur(le.age)], ["Last beat", `${short(le.beat_age)} ago`], ["Beats missed", `${le.beats_missed} of ${le.beats_allowed}`], ["Ended", le.ended]]),
      div("gap", mgrid(mrow("Idle left", `${short(le.idle_left)} of ${short(le.max_idle_s)}`, 100 * le.idle_left / le.max_idle_s, le.idle_left < 30 ? "warn" : "active"),
        mrow("Time left", `${short(le.total_left)} of ${short(le.max_total_s)}`, 100 * le.total_left / le.max_total_s, "active"))),
    ], le.ended ? "ended, not cleaned up" : "open")),
  ], { count: L.gpu_leases.length }));

  const mclick = (name) => ({ key: `m:${name}`, click: () => openModel(name) });
  if (!sw.reachable) out.push(section("models", empty("llama-swap does not answer", `${sw.base}. Its unit is on the Services tab.`)));
  else {
    out.push(section("loaded now", sw.running.length
      ? table(["Model", "State", { t: "Up", cls: "r" }, { t: "Unloads after idle", cls: "r" }],
        sw.running.map((r) => ({ ...mclick(r.model), cells: [td("mdl", chip(r.model, kmap)), status(r.state === "ready" ? "" : "active", modelWord(r.state)), td("r num nw", r.age == null ? "" : short(r.age)), td("r num nw", r.ttl ? short(r.ttl) : "never")] })))
      : div("bd-pad", empty("No model is loaded")), { flush: true, count: sw.running.length }));
    out.push(section("model groups", [
      !sw.groups.some((grp) => grp.members.some((m) => resState[m.model])) ? null : table(["Group", "Kind", "Loaded", "Rule"], sw.groups.filter((grp) => grp.members.some((m) => resState[m.model])).map((grp) => {
        const live = grp.members.filter((m) => resState[m.model]);
        return [td("mdl", grp.name), kindTag(kindOf(grp.name)),
          live.length ? live.map((m) => `${m.model} (${modelWord(resState[m.model]).toLowerCase()})`).join(", ") : td("d", `none of ${grp.members.length}`),
          td("d", [grp.exclusive ? "takes the card alone" : null, grp.persistent ? "stays loaded" : null, grp.swap ? "one at a time" : null].filter(Boolean).join(", ") || "shares the card")];
      })),
      div("muted-line", `${sw.groups.filter((grp) => !grp.members.some((m) => resState[m.model])).length} idle groups: ${sw.groups.filter((grp) => !grp.members.some((m) => resState[m.model])).map((grp) => grp.name).join(", ")}`),
      div("fold", details("groups-all", `Every model, ${sw.groups.reduce((a, grp) => a + grp.members.length, 0)} in all`,
        table(["Model", "Group", "State"], sw.groups.flatMap((grp) => grp.members.map((m) => ({ ...mclick(m.model), cells: [td("mdl", chip(m.model, kmap)), grp.name, status(resState[m.model] === "ready" || !resState[m.model] ? "" : "active", modelWord(resState[m.model]))] })))))),
    ], { flush: true, count: sw.groups.length }));
  }

  const rt = R.loaded ? (R.health ? R.health.status : R.state) : "not loaded";
  out.push(section("other services", [
    div("svc-row", span("kdot speech", el("i")), span("sn", "speech router"), span("sv", rt), linkTo("Open", "speech")),
    ...plugCall("serviceRows", T, h, KIT),   // plugins: serviceRows(tabs, holder, KIT) -> [row]
  ], { flush: true }));

  out.push(...plugCall("infraSections", T, h, KIT));   // plugins: infraSections(tabs, holder, KIT) -> [section]
  if (sw.reachable) {
    out.push(section("in flight", sw.inflight.length
      ? table(["Model", "Request", { t: "Running", cls: "r" }], sw.inflight.map((r) => [td("mdl", chip(r.model, kmap)), `${r.method} ${r.path}`, td("r num nw", dur(r.elapsed))]))
      : div("bd-pad", empty("No request in flight")), { flush: true, count: sw.inflight.length }));
    out.push(section("llama-swap", [kv([["Version", sw.version], ["Built", sw.build_date], ["Address", sw.base], ["Paused", sw.paused ? "yes" : "no"], ["Config", sw.config_source]]),
      div("gap", details("swap-log", `Log, last ${sw.log.length} lines, secrets removed`, log(sw.log)))]));
  }
  return [div("page", out)];
}

/* ---------------------------------------------------------------- Services */
function viewServices() {
  const T = state.tabs, d = T.services;
  const order = { error: 0, warn: 1 };
  // a timer and the service it starts are one row: the service's state, the timer's next run
  const groups = {};
  for (const u of d.units) (groups[u.service] = groups[u.service] || []).push(u);
  const units = Object.values(groups).map((g) => {
    const tm = g.find((x) => x.kind === "timer"), svc = g.find((x) => x.kind !== "timer"), base = [...g].sort((a, b) => (order[a.state] ?? 2) - (order[b.state] ?? 2))[0];
    return { ...(svc || base), state: base.state, line: base.line, next: tm ? tm.next : null, timerOnly: !svc, unit: (svc || base).unit };
  }).sort((a, b) => (order[a.state] ?? 2) - (order[b.state] ?? 2));
  const bad = units.filter((r) => TROUBLE(r.state));
  const showChecks = hist.some((p) => p.s && Object.entries(p.s).some(([k, v]) => k.startsWith("u:") && TROUBLE(v)));
  const out = [pageHead("Services", [], bad.length ? `${bad.length} of ${units.length} down: ${bad.map((r) => r.service).join(", ")}` : `All ${units.length} running`)];
  if (!units.length) out.push(section("systemd units", empty("No units to show")));
  else out.push(section("systemd units", table(["Service", "State", showChecks ? "Last checks" : null, { t: "Up or next", cls: "r" }, { t: "Restarts", cls: "r hide-phone" }, { t: "At boot", cls: "hide-phone" }, state.controls.enabled ? "" : null].filter((x) => x !== null),
    units.map((r) => {
      const st = r.state === "ok" ? "" : r.state;
      const nm = el("b", "", r.service);
      nm.title = r.description || "";
      const cells = [td("", nm), status(st, r.line), showChecks ? pills(`u:${r.unit}`) : null,
        td("r num nw", r.next ? `timer, next ${hm(r.next)}` : r.since ? short(state.ts - r.since) : ""),
        td(`r num hide-phone ${r.restarts > 0 ? "" : "d"}`, r.restarts == null ? "" : r.restarts), td("hide-phone", r.enabled === "linked" ? "via timer" : r.enabled || "")].filter((c) => c !== null);
      if (state.controls.enabled) cells.push(td("r", r.kind === "service" && r.service !== "dashboard" ? actionButton(`restart:${r.service}`, "Restart") : null));
      return { cls: TROUBLE(r.state) ? `bad ${r.state}` : "good", cells };
    })), { flush: true, count: units.length, cls: "svcs" }));
  if (d.managed.length) out.push(section("started by llama-swap when needed", table(["Service", "State"],
    d.managed.map((m) => { const nm = td("mdl", m.service); nm.td.title = m.description || ""; return [nm, status(m.state === "ready" ? "" : m.state === "stopped" ? "" : "active", modelWord(m.state === "stopped" ? "" : m.state))]; })), { flush: true, count: d.managed.length }));
  return [div("page", out)];
}

const VIEWS = { overview: viewOverview, gpu: gpuView, events: eventsView, requests: viewRequests, "llama-swap": viewModels, services: viewServices, ...Object.fromEntries(Object.keys(WL).map((id) => [id, () => workloadView(id)])) };

/* ---------------------------------------------------------------- sidebar, bottom bar, top bar, render loop */
function tabFails(id) {
  const H = hdata && hdata.available ? hdata : null;
  if (!H || !WL[id] || !state) return 0;
  const m = members(id);
  return H.requests.filter((r) => m.names.has(r.model) && r.status >= 400).length;
}
function tabCount(id) {
  // a count in the nav means something needs attention
  if (!state) return null;
  const T = state.tabs, units = (T.services && T.services.units) || [];
  const bad = id === "services" ? units.filter((u) => u.state === "error").length : WL[id] ? members(id).units.filter((u) => u.state === "error").length : 0;
  return bad ? [`${bad} down`, "error"] : null;
}

function renderNav() {
  for (const [boxId, cls, only] of [["nav", "ni", null], ["tabbar", "ti", null], ["bottom", "bi", PHONE_TABS]]) {
    const box = $(boxId);
    if (!box.children.length) {
      let sect = "";
      for (const [id, lab, , , section_] of TABS) {
        if (section_ === "hidden" || (only && !only.includes(id))) continue;
        if (boxId === "nav" && section_ !== sect) { sect = section_; box.append(div("nsec", section_)); }
        const b = el("button", cls, el("span", "ico", icon(id)), span("tl", lab), span("tc"), span("nb"));
        b.type = "button"; b.id = `${boxId}-${id}`;
        b.addEventListener("click", () => go(id));
        box.append(b);
      }
    }
    for (const [id, , , , section_] of TABS) {
      const b = $(`${boxId}-${id}`);
      if (!b) continue;
      const c = tabCount(id), st = tabState(id);
      if (id === current) b.setAttribute("aria-current", "page"); else b.removeAttribute("aria-current");
      b.classList.toggle("failed", st === "error"); b.classList.toggle("warned", st === "warn");
      const tc = b.querySelector(".tc");
      tc.className = `tc ${st === "error" ? "error" : st === "warn" ? "warn" : ""}`;
      tc.textContent = c ? c[0] : "";
      const nb = b.querySelector(".nb"), nf = tabFails(id);
      nb.textContent = nf ? String(nf) : ""; nb.title = nf ? `${nf} failed request${nf === 1 ? "" : "s"}` : "";
    }
    if (boxId === "tabbar") { const cur = $(`tabbar-${current}`); if (cur && cur.scrollIntoView) { const bx = box.getBoundingClientRect(), cb = cur.getBoundingClientRect(); if (cb.left < bx.left || cb.right > bx.right) box.scrollLeft += cb.left - bx.left - 12; } }
  }
}
function renderSideFoot() {
  const f = $("sfoot");
  if (!state) { f.replaceChildren(); return; }
  const T = state.tabs, h = gpuHolder(T), g = T.overview.gpu, P = state.pulse || {};
  const kids = [div("lab", "gpu holder"), div(`sh ${h.kind || "free"}`, el("i"), span("shn", h.short))];
  if (g && g.available) {
    const { mib } = vramCats(g, T["llama-swap"]);
    const bar = div("vbar");
    for (const k of [...KINDS, "manual"]) if (mib[k] > 0) { const i = el("i", k); i.style.width = `${100 * mib[k] / g.total_mb}%`; bar.append(i); }
    kids.push(bar, div("vtext num", span("", `${gb(g.used_mb)} / ${gb(g.total_mb)} GiB`), span("dim", `${Math.round(g.util_pct)} % load`)));
  }
  kids.push(div(`sstate ${heroState(P)}`, pulseWord(P).toLowerCase()));
  f.replaceChildren(...kids);
}
function renderRange() {
  const box = $("range");
  if (!box.children.length) for (const r of RANGES) { const b = el("button", "rb", r); b.type = "button"; b.dataset.r = r; b.addEventListener("click", () => setRange(r)); box.append(b); }
  box.classList.toggle("off", current !== "requests");
  for (const b of box.children) b.setAttribute("aria-pressed", String(b.dataset.r === range));
}
let lastHealth = "", lastAlert = "";
function announce(text) { const a = $("announce"); a.textContent = ""; setTimeout(() => { a.textContent = text; }, 50); }
function renderBar() {
  $("host").textContent = state ? state.host : "";
  $("title").textContent = (TABS.find((t) => t[0] === current) || [])[1] || "";
  const hb = $("health"), sw = $("stateword");
  if (!state) { hb.textContent = failing ? "Cannot reach the dashboard" : "Reading the stack"; sw.textContent = ""; return; }
  const T = state.tabs, P = state.pulse || {}, h = healthLine(T, P);
  hb.className = `health ${h.cls}`;
  if (hb.textContent !== h.text) hb.textContent = h.text;
  if (h.text !== lastHealth) { if (lastHealth && h.cls) announce(h.text); lastHealth = h.text; }
  const w = P.word || "Idle", man = manualProcs().length;
  sw.className = `stateword ${w === "Generating" ? "hot" : w === "Reading" || w === "Loading" || w === "Working" ? "amber" : w === "Error" ? "error" : "idle"}`;
  sw.textContent = w === "Idle" && man ? "manual" : w.toLowerCase();
  sw.hidden = true;   // the sidebar holder card says it
  renderAlert();
}
function renderAlert() {
  const box = $("alert"), list = state ? failures(state.tabs) : [];
  if (!list.length) { box.hidden = true; box.replaceChildren(); lastAlert = ""; return; }
  const text = list.join(" · ");
  if (text === lastAlert) return;
  lastAlert = text; announce(`Failure: ${text}`);
  const unitsBad = ((state.tabs.services && state.tabs.services.units) || []).some((u) => u.state === "error");
  const nReq = hdata && hdata.available ? hdata.totals.errors : 0;
  const links = [];
  if (unitsBad) { const b = el("button", "alink", "Services"); b.type = "button"; b.addEventListener("click", go_("services")); links.push(b); }
  if (nReq) { const b = el("button", "alink", "Failed requests"); b.type = "button"; b.addEventListener("click", () => { reqFilter = "failed"; go("requests"); }); links.push(b); }
  box.replaceChildren(span("atext", text), div("alinks", links));
  box.hidden = false;
}
function renderPanel() {
  const panelEl = $("panel");
  if (!state) { panelEl.replaceChildren(div("loading", "Reading the stack")); return; }
  let nodes;
  try { nodes = VIEWS[current](); } catch (e) { nodes = [section("this tab could not be drawn", empty(String(e)))]; }
  const y = window.scrollY, ae = document.activeElement, key = ae && panelEl.contains(ae) && ae.dataset ? ae.dataset.key : null;
  panelEl.replaceChildren(...nodes);
  if (key) { const n = panelEl.querySelector(`[data-key="${CSS.escape(key)}"]`); if (n) n.focus({ preventScroll: true }); }   // the poll rebuilds the page; the focus stays where it was
  if (y) window.scrollTo(0, y);
}
let lastFresh = "";
function renderFresh() {
  const f = $("fresh"), t = $("fresh-text"), bar = $("lost");
  const lost = failing && !!state;
  document.body.classList.toggle("lost", lost);
  bar.hidden = !lost;
  if (!state) { f.className = "fresh"; t.textContent = failing ? "cannot reach the dashboard" : "connecting"; return; }
  const age = Math.round((Date.now() - fetchedAt) / 1000);
  const mode = lost ? "lost" : age > 12 ? "stale" : "ok";
  if (mode !== lastFresh) { if (mode !== "ok") announce(mode === "lost" ? "Disconnected from the dashboard" : "The reading is stale"); lastFresh = mode; }
  if (lost) { bar.textContent = `Disconnected. Showing the last reading, from ${hm(fetchedAt / 1000)} (${short(age)} ago).`; f.className = "fresh lost"; t.textContent = "disconnected"; return; }
  f.className = age > 12 ? "fresh stale" : "fresh";
  t.textContent = age > 12 ? `stale, updated ${short(age)} ago` : `updated ${age} s ago`;
}
function renderFoot() {
  const c = state && state.controls;
  $("foot").textContent = !state ? "" : c.enabled ? "Controls are on. Each action asks for confirmation and the token from the dashboard log." : "";
}
function render() {
  renderBar(); renderNav(); renderSideFoot(); renderRange(); renderPanel(); renderDrawer(); renderFresh(); renderFoot();
}
function go(id) {
  current = id; sel = null;
  history.replaceState(null, "", `#${id}`);
  render();
  window.scrollTo(0, 0);
  poll();
  pollHistory();
}
async function pollSlots() {
  // the loaded model's slot, only while it has a request in flight (a request to /upstream restarts the model's idle timer)
  if (!state || document.hidden || slotBusy) return;
  const P = state.pulse || {}, sw = state.tabs["llama-swap"] || {}, m = P.model || ((sw.inflight || [])[0] || {}).model;
  if (!m || !(sw.inflight || []).some((x) => x.model === m)) { if (slots) { slots = null; render(); } return; }
  slotBusy = true;
  try {
    const r = await fetch(`/api/slots?model=${encodeURIComponent(m)}`, { cache: "no-store" });
    if (r.ok) { slots = await r.json(); render(); }
  } catch (e) { slots = null; } finally { slotBusy = false; }
}
setInterval(pollSlots, 2000);
function pulseTick() { const t = $("tick"); t.classList.remove("beat"); void t.offsetWidth; t.classList.add("beat"); }
async function poll() {
  try {
    const parts = TABS.find((t) => t[0] === current)[2];
    const r = await fetch(`/api/state?tab=${encodeURIComponent(parts)}`, { cache: "no-store" });
    if (!r.ok) throw new Error(String(r.status));
    state = await r.json(); fetchedAt = Date.now(); failing = false;
    record(); pulseTick();
    render();
  } catch (e) { failing = true; renderFresh(); }
}
async function pollHistory() {
  if (hbusy) return;
  hbusy = true;
  const asked = range;
  try {
    const r = await fetch(`/api/history?range=${asked}`, { cache: "no-store" });
    if (!r.ok) throw new Error(String(r.status));
    const d = await r.json();
    if (asked === range) {
      hdata = d; hfailing = false;
      if (WL[current] && asked !== "24h") { try { const r2 = await fetch("/api/history?range=24h", { cache: "no-store" }); if (r2.ok) h24 = await r2.json(); } catch (e) { /* the 24 h record is optional */ } }
      if (state) render();
    }
  } catch (e) { hfailing = true; } finally { hbusy = false; }
}
function schedule() { setTimeout(async () => { if (!document.hidden) await poll(); schedule(); }, POLL_MS); }
function scheduleHistory() { setTimeout(async () => { if (!document.hidden) await pollHistory(); scheduleHistory(); }, HIST_POLL_MS); }
document.addEventListener("visibilitychange", () => { if (!document.hidden) { poll(); pollHistory(); } });
setInterval(renderFresh, 1000);

/* ---------------------------------------------------------------- controls: confirm, then POST */
function openConfirm(a) {
  pending = a;
  $("confirm-title").textContent = a.label;
  $("confirm-note").textContent = a.note || "";
  $("confirm-cmd").textContent = a.command;
  $("confirm-result").hidden = true;
  $("confirm-ok").disabled = false;
  try { $("confirm-token").value = sessionStorage.getItem("dash-token") || ""; } catch (e) { /* storage blocked */ }
  $("confirm").showModal();
}
$("confirm-cancel").addEventListener("click", () => $("confirm").close());
$("confirm-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  if (!pending) return;
  const token = $("confirm-token").value.trim();
  try { sessionStorage.setItem("dash-token", token); } catch (e) { /* storage blocked */ }
  const out = $("confirm-result");
  $("confirm-ok").disabled = true;
  out.hidden = false; out.textContent = "Running...";
  try {
    const r = await fetch("/api/control", { method: "POST", headers: { "Content-Type": "application/json", "X-Dashboard-Token": token }, body: JSON.stringify({ action: pending.id }) });
    const j = await r.json();
    out.textContent = j.ok ? `Done (exit ${j.code}).\n${j.output || ""}` : `Not done: ${j.error || `exit ${j.code}`}\n${j.output || ""}`;
  } catch (e) { out.textContent = `Request failed: ${e}`; }
  $("confirm-ok").disabled = false;
  poll();
});

render();
poll().then(() => { schedule(); });
pollHistory().then(scheduleHistory);
