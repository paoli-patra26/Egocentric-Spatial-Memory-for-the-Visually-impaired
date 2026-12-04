/* Spatial Memory Graph view: lane layout, collapse/expand, filters, zoom/pan, selection.
   Pure view code: it draws exactly the nodes/edges it is given (already filtered to the playback time by
   derive() in app.js). It never creates nodes or relationships of its own. Entry point: renderGraph(D). */

const GV = {
  expanded: new Set(),      // object ids whose observation history is shown
  showObs: false,           // show the observations of every object
  fObj: "", fPer: "", fLoc: "", movesOnly: false,
  sel: null,                // selected node id
  k: 1, x: 0, y: 0,         // zoom / pan
  userMoved: false,         // user zoomed or panned: stop auto-fitting
  lastD: null, lastModel: null, lastKey: "", optKey: "",
};

const GCOL = { obj: "#8b5cf6", obs: "#60a5fa", loc: "#4ade80", evt: "#ff5d6c", per: "#ec4899", att: "#f9a8d4" };
const GW = { obj: 176, obs: 172, loc: 176, evt: 156, per: 156, att: 132 };
const GH = { obj: 40, obs: 40, loc: 40, evt: 40, per: 40, att: 28 };
const GROW = 52, GGAP = 78, GTOP = 46;
const LANE_TITLE = { obj: "Objects", obs: "Observations", loc: "Locations", evt: "Movement events", per: "People" };
const gtrunc = (s, n) => { s = String(s == null ? "" : s); return s.length > n ? s.slice(0, n - 1) + "…" : s; };
const EVT_KIND = { tracker_removed_with_person: "left view", vlm_targeted_verification: "carried", inferred_location_change: "relocated", tracker_suspected_removed: "may have left view", missing_from_snapshot: "missing" };
const EV_SHORT = { vlm_image: "VLM", vlm_targeted_verification: "VLM check", inferred_location_change: "inferred", tracker_removed_with_person: "tracker+VLM", tracker_suspected_removed: "suspected" };

/* ---------- model: which nodes/edges are shown, and where ---------- */
function buildGraphModel(D) {
  const nodes = D.nodes || [], edges = D.edges || [];
  const byId = new Map(nodes.map((n) => [n.id, n]));
  const out = (rel, src) => edges.filter((e) => e[1] === rel && e[0] === src).map((e) => e[2]);
  const inc = (rel, tgt) => edges.filter((e) => e[1] === rel && e[2] === tgt).map((e) => e[0]);
  const locOfObs = (oid) => out("OBSERVED_AT", oid)[0];
  const byT = (a, b) => (byId.get(a).t || 0) - (byId.get(b).t || 0);

  let objs = nodes.filter((n) => n.type === "obj").map((n) => n.id);
  let pers = nodes.filter((n) => n.type === "per").map((n) => n.id);
  const info = {};
  for (const o of objs) {
    const obs = out("HAS_OBSERVATION", o).filter((i) => byId.has(i)).sort(byT);
    const evts = out("HAS_MOVEMENT_EVENT", o).filter((i) => byId.has(i)).sort(byT);
    info[o] = { obs, evts, locs: new Set(obs.map(locOfObs).filter(Boolean)) };
    for (const ev of evts) {
      const f = out("MOVED_FROM", ev)[0], r = out("RESULTED_IN", ev)[0];
      if (f) info[o].locs.add(f);
      if (r && locOfObs(r)) info[o].locs.add(locOfObs(r));
    }
  }
  // filters
  if (GV.fPer) { objs = []; pers = pers.filter((p) => p === GV.fPer); }
  if (GV.fObj) { objs = objs.filter((o) => o === GV.fObj); pers = []; }
  if (GV.fLoc) { objs = objs.filter((o) => info[o].locs.has(GV.fLoc)); pers = []; }
  if (GV.movesOnly) { objs = objs.filter((o) => info[o].evts.length); pers = []; }

  const expandedOf = (o) => GV.showObs || GV.expanded.has(o);
  const shown = objs.map((o) => ({ id: o, ...info[o], expand: expandedOf(o) && info[o].obs.length > 0 }));
  const anyObs = shown.some((s) => s.expand);
  const locIds = new Set(); shown.forEach((s) => s.locs.forEach((l) => byId.has(l) && locIds.add(l)));
  const anyEvt = shown.some((s) => s.evts.length);
  const lanes = ["obj"]; if (anyObs) lanes.push("obs"); lanes.push("loc"); if (anyEvt) lanes.push("evt"); if (pers.length) lanes.push("per");
  let cx = 74 + GW.obj / 2; const laneX = {};
  for (const l of lanes) { laneX[l] = cx; cx += GW[l] / 2 + GGAP + (lanes[lanes.indexOf(l) + 1] ? GW[lanes[lanes.indexOf(l) + 1]] / 2 : 0); }
  laneX.att = laneX.per;   // clothing sits in the People lane, under the person wearing it
  const model = { nodes: [], edges: [], lanes, laneX, w: 0, h: 0, empty: !shown.length && !pers.length };
  const pos = {};
  const place = (id, type, y, l1, l2, extra = {}) => { const n = byId.get(id); const p = { id, type, x: laneX[type], y, w: GW[type], h: GH[type], l1, l2, n, ...extra }; pos[id] = p; model.nodes.push(p); return p; };

  // order objects: first-seen time, then two barycenter passes against the location order to reduce crossings
  let order = shown.slice().sort((a, b) => ((byId.get(a.id).t || 0) - (byId.get(b.id).t || 0)));
  const locOrderOf = (ord) => { const seen = []; for (const s of ord) for (const l of s.obs.map(locOfObs).concat([...s.locs])) if (l && locIds.has(l) && !seen.includes(l)) seen.push(l); return seen; };
  for (let pass = 0; pass < 2; pass++) {
    const lo = locOrderOf(order);
    const bary = (s) => { const idx = [...s.locs].filter((l) => lo.includes(l)).map((l) => lo.indexOf(l)); return idx.length ? idx.reduce((a, b) => a + b, 0) / idx.length : 0; };
    order = order.map((s, i) => ({ s, i, b: bary(s) })).sort((a, b) => a.b - b.b || a.i - b.i).map((x) => x.s);
  }
  // bands
  let y = GTOP;
  for (const s of order) {
    const rows = Math.max(1, s.expand ? s.obs.length : 0, s.evts.length);
    const h = rows * GROW;
    const cy = y + h / 2 - 6;
    const lastT = s.obs.length ? byId.get(s.obs[s.obs.length - 1]).t : null, firstT = s.obs.length ? byId.get(s.obs[0]).t : null;
    place(s.id, "obj", cy, gtrunc(byId.get(s.id).label, 24), `${s.obs.length} obs${firstT != null ? " · " + fmt(firstT) + (lastT !== firstT ? "–" + fmt(lastT) : "") : ""}`, { expandable: s.obs.length > 0, expanded: s.expand });
    if (s.expand) s.obs.forEach((oid, i) => {
      const n = byId.get(oid); const raw = (n.full || n.label || "").split(" @ ").slice(1).join(" @ ");
      place(oid, "obs", y + i * GROW + GGAP / 4 + 6, `${fmt(n.t)} · ${EV_SHORT[n.evidence] || n.evidence || ""}`, gtrunc(raw || (byId.get(locOfObs(oid)) || {}).label, 27), { owner: s.id });
    });
    s.evts.forEach((eid, i) => {
      const n = byId.get(eid), r = out("RESULTED_IN", eid)[0], rl = r ? byId.get(locOfObs(r)) : null;
      place(eid, "evt", y + i * GROW + GGAP / 4 + 6, EVT_KIND[n.evidence] || "movement", `${fmt(n.t)} · ${rl ? "→ " + gtrunc(rl.label, 14) : "destination unknown"}`, { pending: !r, owner: s.id });
    });
    y += h + 14;
  }
  // locations: ordered by the mean y of what points at them, then separated
  const locPos = [...locIds].map((l) => {
    const ys = []; for (const s of order) { if (s.expand) s.obs.forEach((o) => locOfObs(o) === l && ys.push(pos[o].y)); else if (s.locs.has(l)) ys.push(pos[s.id].y); s.evts.forEach((e) => (out("MOVED_FROM", e)[0] === l || (out("RESULTED_IN", e)[0] && locOfObs(out("RESULTED_IN", e)[0]) === l)) && ys.push(pos[e].y)); }
    return { l, b: ys.length ? ys.reduce((a, b) => a + b, 0) / ys.length : 1e6 };
  }).sort((a, b) => a.b - b.b);
  let ly = GTOP + 18;
  for (const lp of locPos) {
    ly = Math.max(ly, lp.b); const n = byId.get(lp.l);
    const here = shown.reduce((c, s) => c + s.obs.filter((o) => locOfObs(o) === lp.l).length, 0);
    place(lp.l, "loc", ly, gtrunc(n.label, 26), `${here} sighting${here === 1 ? "" : "s"}`);
    ly += GROW;
  }
  // people (each with the attributes it wears)
  let py = GTOP + 18;
  for (const pid of pers) {
    const n = byId.get(pid);
    const maybe = out("POSSIBLY_SAME_AS", pid).length > 0;
    place(pid, "per", py, gtrunc(n.label, 22), maybe ? "identity uncertain" : "PERSON");
    py += GROW - 6;
    for (const a of out("WEARING", pid).filter((i) => byId.has(i))) { place(a, "att", py - 6, gtrunc(byId.get(a).label, 18), "", { owner: pid }); py += 34; }
    py += 14;
  }
  model.w = cx - GGAP + 40;
  model.h = Math.max(y, ly, py) + 30;

  // ---------- edges (only between nodes that are shown)
  const E = (a, b, rel, cls, label) => pos[a] && pos[b] && model.edges.push({ a, b, rel, cls, label });
  for (const s of order) {
    if (s.expand) {
      s.obs.forEach((o) => { E(s.id, o, "HAS_OBSERVATION", "e-has"); const l = locOfObs(o); if (l) E(o, l, "OBSERVED_AT", "e-at"); });
    } else {
      const counts = new Map(); s.obs.forEach((o) => { const l = locOfObs(o); if (l) counts.set(l, (counts.get(l) || 0) + 1); });
      const lastLoc = s.obs.length ? locOfObs(s.obs[s.obs.length - 1]) : null;
      counts.forEach((c, l) => E(s.id, l, "OBSERVED_AT", l === lastLoc ? "e-last" : "e-older", c > 1 ? c + "×" : ""));
    }
    s.evts.forEach((e) => {
      E(s.id, e, "HAS_MOVEMENT_EVENT", "e-evt");
      const f = out("MOVED_FROM", e)[0]; if (f) E(e, f, "MOVED_FROM", "e-from");
      const r = out("RESULTED_IN", e)[0];
      if (r) { if (s.expand && pos[r]) E(e, r, "RESULTED_IN", "e-res"); else { const rl = locOfObs(r); if (rl) E(e, rl, "RESULTED_IN", "e-res"); } }
      if (s.expand) inc("FOLLOWED_BY", e).forEach((o) => E(o, e, "FOLLOWED_BY", "e-evt"));
    });
  }
  for (const pid of pers) { out("WEARING", pid).forEach((a) => E(pid, a, "WEARING", "e-wear")); }
  edges.filter((e) => e[1] === "POSSIBLY_SAME_AS").forEach((e) => E(e[0], e[2], "POSSIBLY_SAME_AS", "e-maybe", "possibly same"));
  model.pos = pos; model.byId = byId; model.info = info;
  return model;
}

/* ---------- drawing ---------- */
function nodeShape(p) {
  const x = p.x - p.w / 2, y = p.y - p.h / 2, c = GCOL[p.type];
  if (p.type === "evt") return `<path class="g-shape ${p.pending ? "pending" : ""}" d="M${x + 10} ${y} H${x + p.w - 10} L${x + p.w} ${p.y} L${x + p.w - 10} ${y + p.h} H${x + 10} L${x} ${p.y} Z" fill="rgba(255,93,108,.13)" stroke="${c}"/>`;
  if (p.type === "att") return `<rect class="g-shape" x="${x}" y="${y}" width="${p.w}" height="${p.h}" rx="14" fill="rgba(249,168,212,.10)" stroke="${c}"/>`;
  const rx = p.type === "obs" ? 6 : 10;
  return `<rect class="g-shape ${p.type === "per" && p.l2 !== "PERSON" ? "uncertain" : ""}" x="${x}" y="${y}" width="${p.w}" height="${p.h}" rx="${rx}" fill="${c}22" stroke="${c}"/>`;
}

function nodeTip(p) {
  const n = p.n, b = [`${LANE_TITLE[p.type] || p.type}: ${n.full || n.label}`];
  if (n.t != null && ["obs", "evt", "per", "att"].includes(p.type)) b.push("t = " + fmt(n.t));
  if (n.desc) b.push(n.desc);
  if (n.evidence) b.push("evidence: " + n.evidence);
  return b.join("\n");
}

function drawGraph(model) {
  const svg = $("graph");
  if (!model.nodes.length) { svg.innerHTML = ""; return; }
  const sel = GV.sel, selEdges = new Set();
  model.edges.forEach((e, i) => { if (sel && (e.a === sel || e.b === sel)) selEdges.add(i); });
  const nbr = new Set(sel ? [sel] : []); selEdges.forEach((i) => { nbr.add(model.edges[i].a); nbr.add(model.edges[i].b); });
  let s = `<defs>` + Object.entries({ "e-has": "#6a6a7a", "e-at": "#60a5fa", "e-last": "#4ade80", "e-older": "#5a7a66", "e-evt": "#ff5d6c", "e-from": "#ff5d6c", "e-res": "#4ade80", "e-wear": "#ec4899", "e-maybe": "#f5b83d" })
    .map(([c, col]) => `<marker id="ar-${c}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="${col}"/></marker>`).join("") + `</defs><g id="gz">`;
  // lane backgrounds + titles
  const top = 0;
  for (const l of model.lanes) { const x = model.laneX[l] - GW[l] / 2 - 14; s += `<rect class="g-lane" x="${x}" y="${top}" width="${GW[l] + 28}" height="${model.h}" rx="12"/><text class="g-col" x="${model.laneX[l]}" y="22" text-anchor="middle">${LANE_TITLE[l]}</text>`; }
  // edges (under the nodes)
  model.edges.forEach((e, i) => {
    const A = model.pos[e.a], B = model.pos[e.b]; if (!A || !B) return;
    let d, lx, ly;
    if (e.rel === "POSSIBLY_SAME_AS") { const x = A.x - A.w / 2, ox = x - 58; d = `M${x} ${A.y} C${ox} ${A.y} ${ox} ${B.y} ${x} ${B.y}`; lx = ox - 4; ly = (A.y + B.y) / 2; }
    else {
      const fwd = B.x >= A.x; const sx = fwd ? A.x + A.w / 2 : A.x - A.w / 2, tx = fwd ? B.x - B.w / 2 : B.x + B.w / 2;
      if (Math.abs(B.x - A.x) < 8) { const ox = A.x - A.w / 2 - 28; d = `M${A.x - A.w / 2} ${A.y} C${ox} ${A.y} ${ox} ${B.y} ${B.x - B.w / 2} ${B.y}`; lx = ox; ly = (A.y + B.y) / 2; }
      else { const dx = (tx - sx) * 0.5; d = `M${sx} ${A.y} C${sx + dx} ${A.y} ${tx - dx} ${B.y} ${tx} ${B.y}`; lx = (sx + tx) / 2; ly = (A.y + B.y) / 2 - 4; }
    }
    const dim = sel && !selEdges.has(i) ? " dim" : "", hi = selEdges.has(i) ? " hi" : "";
    s += `<path class="g-e ${e.cls}${dim}${hi}" d="${d}" marker-end="url(#ar-${e.cls === "e-at" || e.cls === "e-last" || e.cls === "e-older" || e.cls === "e-has" || e.cls === "e-evt" || e.cls === "e-from" || e.cls === "e-res" || e.cls === "e-wear" || e.cls === "e-maybe" ? e.cls : "e-has"})"><title>${esc(e.rel)}: ${esc(model.pos[e.a].n.label)} → ${esc(model.pos[e.b].n.label)}</title></path>`;
    if (e.label) s += `<text class="g-el${dim}" x="${lx}" y="${ly}" text-anchor="middle">${esc(e.label)}</text>`;
  });
  // nodes
  for (const p of model.nodes) {
    const dim = sel && !nbr.has(p.id) ? " dim" : "", cur = sel === p.id ? " selected" : "";
    const x = p.x - p.w / 2, y = p.y - p.h / 2;
    s += `<g class="g-node ${p.type}${dim}${cur}" data-id="${esc(p.id)}"><title>${esc(nodeTip(p))}</title>${nodeShape(p)}`;
    if (p.l2) s += `<text class="g-l1" x="${p.x}" y="${p.y - 3}" text-anchor="middle">${esc(p.l1)}</text><text class="g-l2" x="${p.x}" y="${p.y + 11}" text-anchor="middle">${esc(p.l2)}</text>`;
    else s += `<text class="g-l1" x="${p.x}" y="${p.y + 4}" text-anchor="middle">${esc(p.l1)}</text>`;
    if (p.type === "obj" && p.expandable) s += `<g class="g-toggle" data-toggle="${esc(p.id)}"><circle cx="${x + p.w - 11}" cy="${y + 11}" r="8"/><text x="${x + p.w - 11}" y="${y + 15}" text-anchor="middle">${p.expanded ? "−" : "+"}</text><title>${p.expanded ? "Hide" : "Show"} observation history</title></g>`;
    s += `</g>`;
  }
  svg.innerHTML = s + `</g>`;
  applyGraphTransform();
}

function applyGraphTransform() { const g = $("gz"); if (g) g.setAttribute("transform", `translate(${GV.x} ${GV.y}) scale(${GV.k})`); }
function fitGraph() {
  const m = GV.lastModel, svg = $("graph"); if (!m || !m.nodes.length) return;
  const cw = svg.clientWidth || 800, ch = svg.clientHeight || 440;
  GV.k = Math.max(0.3, Math.min(1.1, cw / (m.w + 10), ch / (m.h + 10)));
  GV.x = Math.max(0, (cw - m.w * GV.k) / 2); GV.y = Math.max(0, (ch - m.h * GV.k) / 2);
  applyGraphTransform();
}

/* ---------- details panel ---------- */
function graphDetails(model) {
  const box = $("graphDetail"); if (!box) return;
  const p = GV.sel && model.pos[GV.sel];
  if (!p) { box.innerHTML = '<span class="dim">Click a node for its details and timestamp. Use + / − on an object to show or hide its observation history. Scroll to zoom, drag to pan.</span>'; return; }
  const n = p.n, rel = (GV.lastD.edges || []).filter((e) => e[0] === n.id || e[2] === n.id);
  const nameOf = (id) => ((model.byId.get(id) || {}).label || id).split(" @ ")[0];
  const rows = [["Type", LANE_TITLE[p.type] || p.type], ["Label", n.full || n.label]];
  if (n.t != null && p.type !== "obj" && p.type !== "loc") rows.push(["Time", "t = " + fmt(n.t) + " (video time)"]);
  if (n.desc) rows.push(["Description", n.desc]);
  if (n.evidence) rows.push(["Evidence", n.evidence]);
  if (n.conf != null) rows.push(["Confidence", n.conf]);
  rows.push(["Graph id", n.id]);
  box.innerHTML = `<div class="gd-grid">${rows.map(([k, v]) => `<b>${esc(k)}</b><span>${esc(v)}</span>`).join("")}</div>` +
    `<div class="gd-rel"><b>Relationships</b>${rel.map((e) => `<div>${esc(nameOf(e[0]))} <i>${esc(e[1])}</i> ${esc(nameOf(e[2]))}</div>`).join("") || "<div class='dim'>none yet</div>"}</div>`;
}

/* ---------- controls ---------- */
function graphOptions(D) {
  const key = D.nodes.map((n) => n.id).join(",") + "|" + GV.fObj + GV.fPer + GV.fLoc;
  if (key === GV.optKey) return; GV.optKey = key;
  const fill = (id, type, all, cur) => { const el = $(id); if (!el) return; const list = D.nodes.filter((n) => n.type === type); el.innerHTML = `<option value="">${all}</option>` + list.map((n) => `<option value="${esc(n.id)}">${esc(gtrunc(n.label, 30))}</option>`).join(""); el.value = list.some((n) => n.id === cur) ? cur : ""; if (el.value !== cur) { if (id === "gfObj") GV.fObj = ""; if (id === "gfPer") GV.fPer = ""; if (id === "gfLoc") GV.fLoc = ""; } };
  fill("gfObj", "obj", "All objects", GV.fObj); fill("gfPer", "per", "All people", GV.fPer); fill("gfLoc", "loc", "All locations", GV.fLoc);
}

function graphRefresh(refit) { if (GV.lastD) { GV.lastKey = ""; renderGraph(GV.lastD, refit); } }
function initGraphControls() {
  const on = (id, ev, fn) => { const el = $(id); if (el) el.addEventListener(ev, fn); };
  on("gfObj", "change", (e) => { GV.fObj = e.target.value; GV.userMoved = false; graphRefresh(true); });
  on("gfPer", "change", (e) => { GV.fPer = e.target.value; GV.userMoved = false; graphRefresh(true); });
  on("gfLoc", "change", (e) => { GV.fLoc = e.target.value; GV.userMoved = false; graphRefresh(true); });
  on("gfMoves", "change", (e) => { GV.movesOnly = e.target.checked; GV.userMoved = false; graphRefresh(true); });
  on("gfObs", "click", (e) => { GV.showObs = !GV.showObs; e.target.classList.toggle("active", GV.showObs); GV.userMoved = false; graphRefresh(true); });
  on("gfZoomIn", "click", () => { GV.k = Math.min(3, GV.k * 1.25); GV.userMoved = true; applyGraphTransform(); });
  on("gfZoomOut", "click", () => { GV.k = Math.max(0.2, GV.k / 1.25); GV.userMoved = true; applyGraphTransform(); });
  on("gfFit", "click", () => { GV.userMoved = false; fitGraph(); });
  on("gfReset", "click", () => { GV.expanded.clear(); GV.showObs = false; GV.fObj = GV.fPer = GV.fLoc = ""; GV.movesOnly = false; GV.sel = null; GV.userMoved = false; GV.optKey = ""; $("gfObs") && $("gfObs").classList.remove("active"); $("gfMoves") && ($("gfMoves").checked = false); graphRefresh(true); });
  const svg = $("graph"); if (!svg) return;
  svg.addEventListener("wheel", (e) => { e.preventDefault(); const r = svg.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top, f = e.deltaY < 0 ? 1.12 : 1 / 1.12, nk = Math.max(0.2, Math.min(3, GV.k * f)); GV.x = mx - (mx - GV.x) * (nk / GV.k); GV.y = my - (my - GV.y) * (nk / GV.k); GV.k = nk; GV.userMoved = true; applyGraphTransform(); }, { passive: false });
  let drag = null, moved = false;
  svg.addEventListener("pointerdown", (e) => { if (e.target.closest(".g-node")) return; drag = { x: e.clientX, y: e.clientY, gx: GV.x, gy: GV.y }; moved = false; svg.setPointerCapture(e.pointerId); svg.classList.add("panning"); });
  svg.addEventListener("pointermove", (e) => { if (!drag) return; const dx = e.clientX - drag.x, dy = e.clientY - drag.y; if (Math.abs(dx) + Math.abs(dy) > 3) moved = true; GV.x = drag.gx + dx; GV.y = drag.gy + dy; GV.userMoved = true; applyGraphTransform(); });
  const end = () => { if (drag && !moved && GV.sel) { GV.sel = null; graphRefresh(false); } drag = null; svg.classList.remove("panning"); };
  svg.addEventListener("pointerup", end); svg.addEventListener("pointercancel", end);
  svg.addEventListener("click", (e) => {
    const tg = e.target.closest(".g-toggle");
    if (tg) { const id = tg.dataset.toggle; GV.expanded.has(id) ? GV.expanded.delete(id) : GV.expanded.add(id); GV.userMoved = false; graphRefresh(true); return; }
    const nd = e.target.closest(".g-node");
    if (nd) { GV.sel = nd.dataset.id; graphRefresh(false); }
  });
}

/* ---------- entry point used by app.js ---------- */
function renderGraph(D, refit) {
  GV.lastD = D;
  $("graphEmpty").classList.toggle("hidden", D.nodes.length > 0);
  $("graphEmpty").textContent = state.mode === "live" && !state.analysisStarted ? "Video ready — awaiting playback." : "Spatial memory graph builds as the video is analyzed.";
  graphOptions(D);
  const key = D.nodes.map((n) => n.id).join(",") + "|" + D.edges.length + "|" + [...GV.expanded].join(",") + "|" + GV.showObs + GV.fObj + GV.fPer + GV.fLoc + GV.movesOnly + "|" + GV.sel;
  if (key === GV.lastKey && !refit) return;
  const hadNodes = GV.lastModel && GV.lastModel.nodes.length;
  GV.lastKey = key;
  if (GV.sel && !D.nodes.some((n) => n.id === GV.sel)) GV.sel = null;   // seeking back removed the selected node
  const model = buildGraphModel(D);
  GV.lastModel = model;
  // a big graph gets a taller panel (up to a limit) instead of being shrunk until it is unreadable
  $("graph").style.height = Math.round(Math.min(780, Math.max(460, model.h * 0.7))) + "px";
  drawGraph(model);
  if (refit || (!GV.userMoved && (!hadNodes || model.nodes.length !== (GV.lastCount || 0)))) fitGraph();
  GV.lastCount = model.nodes.length;
  graphDetails(model);
  if (model.empty && D.nodes.length) $("graph").innerHTML = '<text x="20" y="40" class="g-l2">Nothing matches the current filters.</text>';
}
