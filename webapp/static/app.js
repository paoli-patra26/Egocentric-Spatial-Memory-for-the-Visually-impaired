/* Egocentric Memory UI.
   Data modes (all panels read `state.analysis`, whose events carry their own provenance):
     mock   -> synthetic sample data from /api/mock/analysis (labelled MOCK everywhere)
     cached -> backend session analysis, only previously stored VLM results (0 new VLM calls)
     real   -> backend session analysis, new VLM calls allowed (cache reused per frame, flagged)
   The UI itself never calls a VLM; the Python backend does. */
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s == null ? "" : s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const fmt = (t) => (t || 0).toFixed(1) + "s";

const state = {
  mode: "live",           // "mock" | "live"
  viewMode: "results",    // "results" (accumulated analysis results) | "playback" (playhead-synchronized)
  analysis: null,         // {duration, objects[], events[], graph?, frames?, data_source?}
  info: null,             // backend status dict (live)
  predefinedVideos: [],   // list of 4 predefined videos from /api/predefined_videos
  sessionId: null,
  videoUrl: null,
  videoName: null,
  virtual: { playing: false, t: 0, last: 0 },
  backend: false,
  liveError: null,
  rev: 0,
  analysisStarted: false, // false = unknown / not yet analysed video: no stored results are shown
  replay: false,         // true when Analyse only replayed stored results (no new VLM calls)
  lastSearch: null,
};

/* ---------- data adapters ---------- */
async function api(method, path, body) {
  const r = await fetch(path, { method, headers: body ? { "Content-Type": "application/json" } : {}, body: body ? JSON.stringify(body) : undefined });
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error || j.message || r.statusText);
  return j;
}
const source = {
  mock: () => api("GET", "/api/mock/analysis"),
  predefined: () => api("GET", "/api/predefined_videos"),
  analysis: (sid) => api("GET", `/api/session/${sid}/analysis`),
  start: (sid, body) => api("POST", `/api/session/${sid}/start`, body),
  control: (sid, act) => api("POST", `/api/session/${sid}/${act}`, {}),
  search: (sid, q, t) => api("POST", `/api/session/${sid}/search`, { q, t }),
};

/* ---------- time handling ---------- */
const video = $("video");
const hasVideo = () => state.mode === "live" && !!state.videoUrl;
const duration = () => (hasVideo() && isFinite(video.duration) ? video.duration : state.analysis ? state.analysis.duration : 0);
const now = () => (hasVideo() ? video.currentTime : state.virtual.t);
const processedT = () => {
  if (state.analysis) {
    if (state.analysis.processed_t != null) return state.analysis.processed_t;
    if (state.analysis.last_t != null) return state.analysis.last_t;
    return state.analysis.duration || 0;
  }
  return 0;
};

function getEffectiveTime() {
  if (state.mode === "mock") {
    return state.viewMode === "playback" ? state.virtual.t : (state.analysis ? state.analysis.duration : 0);
  }
  // In real mode: results view shows all data up to the last processed frame
  return state.viewMode === "results" ? processedT() : now();
}

function setTime(t) {
  t = Math.max(0, Math.min(duration() || 0, t));
  state.viewMode = "playback";
  resetRenderKeys();
  if (hasVideo()) video.currentTime = t; else state.virtual.t = t;
  tick();
}

function togglePlay() {
  state.viewMode = "playback";
  resetRenderKeys();
  if (hasVideo()) {
    video.paused ? video.play() : video.pause();
  } else if (state.analysis && state.mode === "mock") {
    const v = state.virtual;
    v.playing = !v.playing;
    v.last = performance.now();
    if (v.playing && v.t >= duration()) v.t = 0;
  }
  lastKey = "";
  tick();
}

function loop(ts) {
  const v = state.virtual;
  if (!hasVideo() && v.playing) {
    v.t += (ts - v.last) / 1000;
    v.last = ts;
    if (v.t >= duration()) { v.t = duration(); v.playing = false; }
  }
  tick();
  requestAnimationFrame(loop);
}

let lastKey = "";
let lastOverlayKey = "";
let lastDetKey = "";
let lastMemKey = "";
let lastGraphKey = "";
let lastTimelineKey = "";
let lastAlertsKey = "";
let lastSelectorKey = "";
let lastPipelineKey = "";

function resetRenderKeys() {
  if (typeof GV !== "undefined") GV.lastKey = "";
  lastKey = "";
  lastOverlayKey = "";
  lastDetKey = "";
  lastMemKey = "";
  lastGraphKey = "";
  lastTimelineKey = "";
  lastAlertsKey = "";
  lastSelectorKey = "";
  lastPipelineKey = "";
}

function tick() {
  const t = now(), d = duration(), proc = processedT();
  $("timeNow").textContent = fmt(t);
  $("timeDur").textContent = fmt(d);
  $("tcBadge").textContent = "playhead t = " + fmt(t) + (state.mode === "live" && proc > 0 ? " · processed t = " + fmt(proc) : "");
  const playing = hasVideo() ? !video.paused : state.virtual.playing;
  $("play").textContent = playing ? "❚❚" : "▶";
  if (d > 0 && document.activeElement !== $("seek")) $("seek").value = Math.round((t / d) * 1000);
  const effT = getEffectiveTime();
  renderViewBar(effT, t);
  const n = state.analysis ? state.analysis.events.filter((e) => e.t <= effT + 0.05).length : 0;
  const fCount = state.analysis && state.analysis.frames ? state.analysis.frames.filter((f) => f.t <= effT + 0.05).length : 0;
  const curF = state.analysis && state.analysis.frames ? state.analysis.frames.filter((f) => f.t <= effT + 0.05).slice(-1)[0] : null;
  const curFId = curF ? curF.frame : -1;
  const tierBucket = Math.floor(effT / 2);
  // graph nodes (locations, people, attributes) can appear without a new event: include them in the redraw key
  const gN = state.analysis && state.analysis.graph ? state.analysis.graph.nodes.filter((x) => x.t != null && x.t <= effT + 0.05).length : 0;
  const pN = state.analysis ? (state.analysis.objects || []).filter((o) => o.is_person && o.first_t != null && o.first_t <= effT + 0.05).length : 0;
  const cN = state.analysis ? (state.analysis.objects || []).reduce((c, o) => c + (o.clothing_t || []).filter((x) => x.t <= effT + 0.05).length, 0) : 0;
  const key = n + "|" + fCount + "|" + curFId + "|" + tierBucket + "|" + state.mode + "|" + state.viewMode + "|" + state.rev + "|" + gN + "|" + pN + "|" + cN;
  if (key !== lastKey) { lastKey = key; render(); }
  renderYoloOverlay(t);
  renderVideoAlert(t);
  renderTicksState(effT);
}

/* ---------- derivation ---------- */
function derive(t) {
  const a = state.analysis;
  const out = { events: [], objs: {}, nodes: [], edges: [], recent: [], checks: [], labelOf: (x) => x };
  if (!a) return out;
  const labelOf = (id) => (a.objects.find((o) => o.id === id) || { label: id }).label;
  out.labelOf = labelOf;
  const evs = a.events.filter((e) => e.t <= t + 0.05);
  out.events = evs;
  // Persistent person entities: visible from their first sighting; clothing only once it has been described.
  out.people = (a.objects || []).filter((o) => o.is_person && o.first_t != null && o.first_t <= t + 0.05).map((o) => ({
    ...o, clothingNow: (o.clothing_t || []).filter((c) => c.t <= t + 0.05).map((c) => c.label),
  }));
  let obsN = 0, evtN = 0;
  for (const e of evs) {
    if (e.type === "not_visible") { out.checks.push({ ...e, label: labelOf(e.object) }); continue; }
    const o = (out.objs[e.object] = out.objs[e.object] || { id: e.object, label: labelOf(e.object), obs: [], unresolved: null, moves: [] });
    if (e.type === "observation") {
      const obs = { id: "obs:" + ++obsN, t: e.t, location: e.location, evidence: e.evidence, confidence: e.confidence, note: e.note, source: e.source };
      o.obs.push(obs);
      if (state.mode === "mock") {
        out.nodes.push({ id: obs.id, type: "obs", label: o.label, sub: "t=" + fmt(e.t) });
        out.nodes.push({ id: "loc:" + e.location, type: "loc", label: e.location });
        out.edges.push([o.id, "HAS_OBSERVATION", obs.id], [obs.id, "OBSERVED_AT", "loc:" + e.location]);
      }
      if (state.mode === "mock" && o.unresolved && e.resolves_movement) {
        out.edges.push([o.unresolved.id, "RESULTED_IN", obs.id]);
        o.unresolved.resolvedAt = e.t; o.unresolved.resolvedLoc = e.location; o.unresolved.resolvedSource = e.source; o.unresolved = null;
      }
      if (e.t > t - 8) out.recent.push({ ...e, label: o.label });
    } else {
      const last = o.obs[o.obs.length - 1];
      const mv = { id: "evt:" + ++evtN, t: e.t, type: e.type, from: e.from || (last && last.location), note: e.note, evidence: e.evidence, source: e.source, resolvedAt: null };
      if (state.mode !== "mock" && e.resolved_t != null && e.resolved_t <= t + 0.05) {
        mv.resolvedAt = e.resolved_t; mv.resolvedLoc = e.resolved_location; mv.returned = e.returned; mv.resolvedSource = e.source;
      }
      o.moves.push(mv);
      o.unresolved = mv.resolvedAt == null ? mv : null;
      if (state.mode === "mock") {
        out.nodes.push({ id: mv.id, type: "evt", label: e.type === "carried" ? "carried" : "suspected", sub: "t=" + fmt(e.t) });
        if (last) out.edges.push([last.id, "FOLLOWED_BY", mv.id]);
      }
      if (e.t > t - 8) out.recent.push({ ...e, label: o.label });
    }
  }
  if (state.mode === "mock") {
    for (const o of Object.values(out.objs)) out.nodes.unshift({ id: o.id, type: "obj", label: o.label });
    const seen = new Set();
    out.nodes = out.nodes.filter((n) => (seen.has(n.id) ? false : (seen.add(n.id), true)));
  } else if (a.graph) {
    // Real graph rows saved by graph_memory.py, filtered to what exists at video time t.
    const typ = { OBJECT: "obj", PERSON: "per", OBSERVATION: "obs", LOCATION: "loc", ATTRIBUTE: "att", MOVEMENT_EVENT: "evt" };
    const vis = new Set();
    for (const n of a.graph.nodes) {
      if (n.t == null || n.t > t + 0.05) continue;  // same cut-off as the events/objects above
      vis.add(n.id);
      let label = n.label;
      if (n.type === "OBSERVATION") label = n.label.split(" @ ")[0];
      if (n.type === "MOVEMENT_EVENT") {
        const ev = (a.events || []).find((e) => e.node_id === n.id) || {};
        const obj = (a.objects || []).find((o) => o.id === ev.object);
        const objName = obj ? obj.label : (ev.object ? ev.object.replace(/^obj:/, "").replace(/_/g, " ") : "");
        const act = ev.type === "carried" ? "carried" : ev.type === "relocated" ? "moved" : "suspected move";
        const dest = ev.resolved_t != null && ev.resolved_t <= t + 0.05 ? "" : " → ?";
        label = (objName ? `${act} (${objName})` : act) + dest;
      }
      out.nodes.push({ id: n.id, type: typ[n.type], label, full: n.label, desc: n.desc, conf: n.conf, evidence: n.evidence, t: n.t,
                       sub: n.type === "OBSERVATION" || n.type === "MOVEMENT_EVENT" ? "t=" + fmt(n.t) : "" });
    }
    out.edges = a.graph.edges.filter((e) => vis.has(e.source_id) && vis.has(e.target_id)).map((e) => [e.source_id, e.relation, e.target_id]);
  }
  return out;
}

function tier(o, t) {
  if (o.unresolved) return "uncertain";
  const last = o.obs[o.obs.length - 1];
  if (!last) return "uncertain";
  const age = t - last.t; // simple video-time thresholds (the Ask panel uses recall.py's heuristic)
  return age < 10 ? "fresh" : age < 25 ? "aging" : "stale";
}

/* ---------- rendering ---------- */
const EVNAME = { vlm_image: "vlm_image", vlm_targeted_verification: "targeted check", missing_from_snapshot: "inferred" };
const EVCLS = { vlm_image: "e1", vlm_targeted_verification: "e2", missing_from_snapshot: "e3" };
const srcTag = (src) => {
  if (state.mode === "mock") return '<span class="badge">MOCK</span>';
  const s = String(src || "unknown");
  const cls = s === "new" ? "fresh" : s === "cached" ? "aging" : "";
  return `<span class="badge ${cls}">${esc(s.toUpperCase())}</span>`;
};
const srcSuffix = (src) => (state.mode === "mock" ? " · MOCK" : " · " + String(src || "unknown").toUpperCase());

function render() {
  const playT = now();
  const effT = getEffectiveTime();
  const D = derive(effT);
  renderViewBar(effT, playT);
  renderUploadPanel();
  renderPipelineStages();
  renderStateBanner(D, effT);
  renderAlerts(D, effT); renderDetections(D, effT); renderMemory(D, effT); renderTimeline(D, effT);
  renderGraph(D); renderStatus(D); renderSuggest(D); renderMode(); renderRun();
}

function renderStateBanner(D, t) {
  const el = $("stateBanner");
  if (!el) return;
  let cls, txt, sub = "";
  const i = state.info || {};
  if (state.mode !== "live" || !state.sessionId) { el.style.display = "none"; return; }
  if (!state.analysisStarted) {
    el.style.display = "none"; return;   // before playback: only the subtle "Video ready" status is shown
  } else if (["running", "paused", "stopping"].includes(i.status)) {
    cls = "analysing"; txt = "ANALYSING"; sub = `${i.frames_done || 0}/${i.frames_planned || "?"} keyframes processed · analysed up to t = ${fmt(processedT())}`;
  } else {
    const objs = Object.values(D.objs);
    const pending = objs.filter((o) => o.unresolved);
    const found = objs.flatMap((o) => o.moves.filter((m) => m.resolvedAt != null && t >= m.resolvedAt && t - m.resolvedAt < 8).map((m) => ({ o, m })));
    const unc = D.checks.filter((c) => t - c.t < 8 && !objs.some((o) => o.id === c.object && o.moves.length));
    if (pending.length) { cls = "moved"; txt = "OBJECT MOVED · DESTINATION UNKNOWN"; sub = pending.map((o) => o.label).join(", ") + " — last known location kept until it is seen again"; }
    else if (found.length) { cls = "found"; txt = "OBJECT FOUND AT NEW LOCATION"; sub = found.map((f) => `${f.o.label} → ${f.m.resolvedLoc}`).join(" · "); }
    else if (unc.length) { cls = "uncertain"; txt = "OBJECT TEMPORARILY NOT VISIBLE · UNCERTAIN"; sub = [...new Set(unc.map((c) => c.label))].join(", ") + " — no evidence of movement"; }
    else if (D.recent.some((e) => e.type === "observation")) { cls = "visible"; txt = "ANALYSED · OBJECTS CURRENTLY VISIBLE"; sub = "Seen within the last 8 s of playback"; }
    else { cls = "visible"; txt = "ANALYSED · NOTHING NEW AT THIS TIME"; sub = `Playback t = ${fmt(t)} · analysed up to t = ${fmt(processedT())}`; }
  }
  el.style.display = "flex";
  el.className = "state-banner st-" + cls;
  el.innerHTML = `<b>${esc(txt)}</b><span>${esc(sub)}</span>`;
}

function renderUploadPanel() {
  const fnEl = $("umFilename");
  const specEl = $("umSpecs");
  const statEl = $("umStatus");
  if (!fnEl) return;

  if (state.mode === "mock" || !state.sessionId) {
    fnEl.textContent = state.mode === "mock" ? "Demo sample timeline" : "No video uploaded";
    specEl.textContent = "—";
    statEl.textContent = state.liveError ? state.liveError : "Upload an egocentric video to begin";
    statEl.style.color = state.liveError ? "var(--red)" : "";
    return;
  }

  const i = state.info || {};
  const dispName = state.videoName || i.filename || "uploaded_video.mp4";
  fnEl.textContent = dispName;
  const w = i.width || video.videoWidth || 1280;
  const h = i.height || video.videoHeight || 720;
  const fpsVal = i.fps ? Number(i.fps).toFixed(2) : "30.00";
  const durVal = i.duration || duration() || 0;
  specEl.textContent = `${w}×${h} · ${fpsVal} fps · ${fmt(durVal)}`;

  if (state.liveError) {
    statEl.textContent = state.liveError;
    statEl.style.color = "var(--red)";
  } else {
    statEl.style.color = "";
    const fDone = i.frames_done != null ? i.frames_done : 0;
    if (["running", "paused", "stopping"].includes(i.status)) {
      statEl.textContent = `Analysing video… ${fDone}/${i.frames_planned || "?"} keyframes processed (${i.phase || "processing"})`;
    } else if (!state.analysisStarted) {
      statEl.textContent = "Video ready — awaiting playback.";
    } else if (state.replay) {
      statEl.textContent = `Replaying cached analysis (no new VLM calls) · ${fDone} keyframes`;
    } else if (fDone > 0) {
      statEl.textContent = `Analysis complete · ${fDone} keyframes analysed (ready for questions)`;
    } else {
      statEl.textContent = "Starting analysis…";
    }
  }
}

function renderPipelineStages() {
  const box = $("pipeSteps");
  if (!box) return;
  const defaultStages = [
    { key: "video_loading", label: "1. Video loading", state: state.mode === "live" && hasVideo() ? "done" : "pending" },
    { key: "event_detection", label: "2. Event detection", state: "pending" },
    { key: "yolo_detection", label: "3. YOLO object detection", state: "pending" },
    { key: "vlm_analysis", label: "4. VLM semantic analysis", state: "pending" },
    { key: "structured_memory", label: "5. Structured memory creation", state: "pending" },
    { key: "graphrag_update", label: "6. GraphRAG update", state: "pending" },
    { key: "recall_ready", label: "7. Recall ready", state: "pending" },
  ];
  const stages = (state.mode === "live" && state.info && state.info.stages) ? state.info.stages : defaultStages;
  const restored = state.mode === "live" && state.analysisStarted && state.replay;
  const pKey = `${state.mode}|${state.sessionId}|${restored}|${stages.map((s) => `${s.key}:${s.state}`).join(",")}`;
  if (lastPipelineKey === pKey) return;
  lastPipelineKey = pKey;
  box.innerHTML = stages.map((s) => `<span class="pipe-step ${esc(s.state)}"><i class="p-dot"></i>${esc(s.label)}</span>`).join("")
    + (restored ? '<span class="pipe-note">restored from saved analysis · memories appear as the video plays</span>' : "");
}

function renderViewBar(effT, playT) {
  const isResults = state.viewMode === "results";
  if ($("btnViewResults")) $("btnViewResults").classList.toggle("active", isResults);
  if ($("btnViewPlayback")) $("btnViewPlayback").classList.toggle("active", !isResults);
  const badge = $("viewStatusBadge");
  const detail = $("viewDetail");
  const proc = processedT();

  if (state.mode === "mock") {
    if (badge) {
      badge.className = "badge aging";
      badge.textContent = isResults ? "ALL OBSERVATIONS" : "PLAYBACK SYNC";
    }
    if (detail) detail.textContent = isResults ? `Displaying all events (t ≤ ${fmt(effT)})` : `Displaying events at playhead t = ${fmt(playT)}`;
    return;
  }
  if (!state.analysisStarted || !state.analysis || !state.analysis.frames || !state.analysis.frames.length) {
    const analysing = state.analysisStarted && state.info && ["running", "paused", "stopping"].includes(state.info.status);
    if (badge) {
      badge.className = "badge";
      badge.textContent = !state.analysisStarted ? "READY" : analysing ? "ANALYSING" : "WAITING";
    }
    if (detail) detail.textContent = !state.analysisStarted
      ? "Video ready — awaiting playback. Memory builds as the video plays."
      : "Analysis in progress; results appear as keyframes are processed.";
    return;
  }
  if (isResults) {
    if (badge) {
      badge.className = "badge fresh";
      badge.textContent = "ALL OBSERVATIONS";
    }
    if (detail) detail.textContent = `All observations up to processed t = ${fmt(proc)} (playback t = ${fmt(playT)}) — includes events after the playhead`;
  } else {
    if (badge) {
      badge.className = "badge aging";
      badge.textContent = "PLAYBACK SYNC";
    }
    if (detail) detail.textContent = `Playback t = ${fmt(playT)} · analysed up to t = ${fmt(proc)} — only information known at or before the playhead is shown`;
  }
}

function renderMode() {
  const badge = $("modeBadge");
  if (badge) {
    const mock = state.mode === "mock";
    badge.style.display = "none";
  }
  const b = $("mockBanner");
  if (b) {
    b.style.display = "none";
  }
  if ($("searchSrc")) $("searchSrc").style.display = "none";
}

/* ---------- continuous detection overlay (tracks.json; independent of the VLM) ---------- */
const TRACK_COLORS = { person: "#f472b6", bottle: "#4ade80", dustbin: "#facc15", notebook: "#60a5fa", book: "#60a5fa", laptop: "#a78bfa", backpack: "#fb923c", shoe: "#2dd4bf", keys: "#fde047", remote: "#94a3b8" };
let tracksFetchAt = 0;

async function loadTracks() {
  if (!state.sessionId || state.mode !== "live") return;
  if (state.tracks && state.tracks.sessionId === state.sessionId && state.tracks.status === "done") return;
  if (performance.now() - tracksFetchAt < 2000) return;
  tracksFetchAt = performance.now();
  const sid = state.sessionId;
  try {
    const doc = await api("GET", `/api/session/${sid}/tracks`);
    if (sid === state.sessionId) state.tracks = { ...doc, sessionId: sid };
  } catch (e) { /* keep previous state; retried on the next tick */ }
}

function trackBoxesAt(tr, t) {
  const S = tr.samples || [];
  if (!S.length || t < S[0].t - 0.2 || t > S[S.length - 1].t + 0.3) return [];
  let lo = 0, hi = S.length - 1;
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (S[mid].t <= t) lo = mid; else hi = mid - 1; }
  const a = S[lo], b = S[Math.min(lo + 1, S.length - 1)];
  const span = Math.max(1e-6, b.t - a.t), w = b === a ? 0 : Math.min(1, Math.max(0, (t - a.t) / span));
  const nextById = new Map(b.d.map((d) => [d[0], d]));
  const out = [];
  for (const d of a.d) {
    const n = nextById.get(d[0]);
    const box = n ? d.slice(4, 8).map((v, i) => v + (n[4 + i] - v) * w) : d.slice(4, 8);
    out.push({ id: d[0], label: d[1], n: d[2], conf: n ? Math.max(d[3], n[3]) : d[3], box });
  }
  return out;
}

function renderYoloOverlay(playT) {
  const svg = $("yoloOverlay");
  const badge = $("yoloBadge");
  if (!svg) return;
  if (state.analysisStarted) loadTracks();
  const tr = state.tracks && state.tracks.sessionId === state.sessionId ? state.tracks : null;
  if (!hasVideo() || !tr || !state.analysisStarted) { svg.innerHTML = ""; if (badge) badge.style.display = "none"; return; }
  if (badge) {
    badge.style.display = "block";
    badge.textContent = tr.status === "done" ? "LIVE DETECTION · YOLO-World + ByteTrack"
      : tr.status === "error" ? "Detection failed: " + (tr.error || "")
      : `Detection preparing… ${Math.round((tr.progress || 0) * 100)}%`;
  }
  if (tr.status !== "done") { svg.innerHTML = ""; return; }
  const W = tr.width || 1024, H = tr.height || 576;
  if (svg.getAttribute("viewBox") !== `0 0 ${W} ${H}`) svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const boxes = trackBoxesAt(tr, playT);
  const key = boxes.map((b) => b.id + ":" + b.box.map((v) => v.toFixed(3)).join(",")).join("|");
  if (key === lastOverlayKey) return;
  lastOverlayKey = key;
  svg.innerHTML = boxes.map((b) => {
    const [x1, y1, x2, y2] = [b.box[0] * W, b.box[1] * H, b.box[2] * W, b.box[3] * H];
    const c = TRACK_COLORS[b.label] || "#e5e7eb";
    let name = `${b.label} #${b.n}`;
    if (b.label === "person") {
      // Show the persistent PERSON identity, not the temporary tracker id.
      const pi = tr.person_identities && tr.person_identities.track_identity[String(b.id)];
      name = !pi ? "person" : pi.person
        ? `person ${pi.person}${pi.status === "uncertain" ? ` (maybe ${pi.possibly_same_as})` : ""}`
        : `person ?${pi.possibly_same_as ? ` (maybe ${pi.possibly_same_as})` : ""}`;
    }
    const text = `${name} ${Math.round(b.conf * 100)}%`;
    const tw = text.length * 8.4 + 12, ty = y1 > 24 ? y1 - 24 : y1;
    return `<rect class="trk-box" x="${x1}" y="${y1}" width="${x2 - x1}" height="${y2 - y1}" rx="4" stroke="${c}"/>` +
      `<rect x="${x1}" y="${ty}" width="${tw}" height="22" rx="4" fill="${c}"/>` +
      `<text class="trk-label" x="${x1 + 6}" y="${ty + 16}">${esc(text)}</text>`;
  }).join("");
}

/* ---------- on-video movement alert (memory events at the playhead) ---------- */
let lastVideoAlertKey = "";
function renderVideoAlert(playT) {
  const stage = $("stage");
  let el = $("videoAlert");
  if (!el) { el = document.createElement("div"); el.id = "videoAlert"; stage.appendChild(el); }
  const a = state.analysis;
  let html = "", cls = "", key = "none";
  if (a && state.mode === "live" && hasVideo()) {
    const label = (id) => (a.objects.find((o) => o.id === id) || { label: String(id || "object").replace(/^obj:/, "").replace(/_/g, " ") }).label;
    const moves = a.events.filter((e) => ["carried", "suspected_movement", "relocated"].includes(e.type));
    let best = null;
    for (const e of moves) {
      if (e.resolved_t != null && e.resolved_t <= playT + 0.05 && playT - e.resolved_t < 6) {
        if (!best || e.resolved_t > best.t) best = { t: e.resolved_t, e, found: true };
      } else if (e.type !== "relocated" && e.t <= playT + 0.05 && playT - e.t < 6 && (e.resolved_t == null || e.resolved_t > playT)) {
        if (!best || e.t > best.t) best = { t: e.t, e, found: false };
      }
    }
    if (best) {
      const e = best.e, L = esc(label(e.object));
      key = `${e.node_id}:${best.found}`;
      if (best.found) {
        cls = "found";
        html = e.returned
          ? `Your ${L} is back at ${esc(e.resolved_location)}.<small>Moved at ${fmt(e.t)} and seen again at its previous location at ${fmt(e.resolved_t)}.</small>`
          : `Your ${L} was found at a new location: ${esc(e.resolved_location)}.<small>Movement resolved · previously: ${esc(e.from || "unknown")} · first seen there at ${fmt(e.resolved_t)}${e.type === "relocated" ? " · the move itself was not observed" : ""}</small>`;
      } else {
        cls = "unknown";
        const out = e.evidence === "tracker_removed_with_person";
        html = `Your ${L} has been moved${out ? " out of view" : ""}. Its new location is currently unknown.<small>NEW LOCATION UNKNOWN · last reliably observed: ${esc(e.from || "unknown")} · ${out ? "left the camera's field of view" : e.type === "carried" ? "seen being picked up / carried" : "missing from its last location"} at ${fmt(e.t)}</small>`;
      }
    }
  }
  if (key === lastVideoAlertKey) return;
  lastVideoAlertKey = key;
  el.className = html ? "video-alert " + cls : "";
  el.innerHTML = html;
  el.style.display = html ? "block" : "none";
}

function renderAlerts(D, t) {
  const box = $("alerts");
  const items = [];
  for (const o of Object.values(D.objs)) for (const m of o.moves) items.push({ k: "move", o, m, t: m.t });
  const lastCheck = D.checks[D.checks.length - 1];
  const checkSuperseded = lastCheck && Object.values(D.objs).some((o) => o.id === lastCheck.object && o.moves.length);
  if (lastCheck && !checkSuperseded && t - lastCheck.t < 15) items.push({ k: "check", e: lastCheck, t: lastCheck.t });
  items.sort((a, b) => b.t - a.t);
  const top3 = items.slice(0, 3);
  const alKey = "alerts|" + top3.map((it) => it.k === "check" ? `c:${it.t}:${it.e.label}` : `m:${it.t}:${it.o.id}:${it.m.resolvedAt}`).join("|");
  if (lastAlertsKey === alKey) return;
  lastAlertsKey = alKey;
  box.innerHTML = top3.map((it) => {
    if (it.k === "check") { const e = it.e; return `<div class="alert notseen"><div class="ic">○</div><div><b>${esc(e.label)} is temporarily not visible</b><span>Uncertain: seen missing in one checked frame at ${fmt(e.t)}. No evidence that it was moved; it may be hidden or outside the camera's view.</span></div><div class="tag">NOT VISIBLE · UNCERTAIN${srcSuffix(e.source)}</div></div>`; }
    const { o, m } = it;
    if (m.resolvedAt != null && m.returned) return `<div class="alert confirmed"><div class="ic">✓</div><div><b>Your ${esc(o.label)} is back at ${esc(m.resolvedLoc)}</b><span>Moved at ${fmt(m.t)} · seen again at its previous location at ${fmt(m.resolvedAt)}</span></div><div class="tag">RETURNED${srcSuffix(m.resolvedSource)}</div></div>`;
    if (m.resolvedAt != null) return `<div class="alert confirmed"><div class="ic">✓</div><div><b>Your ${esc(o.label)} was found at a new location: ${esc(m.resolvedLoc)}</b><span>Movement resolved · previously: ${esc(m.from || "unknown")} → now ${esc(m.resolvedLoc)} · first seen there at ${fmt(m.resolvedAt)} (placement time not observed)${m.type === "relocated" ? " · the move itself was not observed" : ""}</span></div><div class="tag">NEW LOCATION${srcSuffix(m.resolvedSource)}</div></div>`;
    if (m.type === "carried") {
      const out = m.evidence === "tracker_removed_with_person";
      return `<div class="alert suspected"><div class="ic">⚑</div><div><b>Your ${esc(o.label)} has been moved${out ? " out of view" : ""}. Its new location is currently unknown.</b><span>Last reliably observed location: ${esc(m.from || "unknown")} (kept until it is seen elsewhere) · ${out ? "left the camera's field of view" : "seen being picked up / carried"} at ${fmt(m.t)}</span></div><div class="tag">NEW LOCATION UNKNOWN${srcSuffix(m.source)}</div></div>`;
    }
    return `<div class="alert suspected"><div class="ic">!</div><div><b>Your ${esc(o.label)} may have been moved. Its new location is currently unknown.</b><span>Last known location: ${esc(m.from || "unknown")} · missing from a later checked snapshot at ${fmt(m.t)} (suspected, not confirmed)</span></div><div class="tag">SUSPECTED · DESTINATION UNKNOWN${srcSuffix(m.source)}</div></div>`;
  }).join("");
}

function renderDetections(D, t) {
  const box = $("detections");
  if (state.mode === "live") {
    const fr = ((state.analysis && state.analysis.frames) || []).filter((f) => f.t <= t + 0.05);
    const f = fr[fr.length - 1];
    if (!f) {
      const firstF = state.analysis && state.analysis.frames && state.analysis.frames[0];
      const firstHint = firstF && state.viewMode === "results" ? ` (first keyframe at t = ${fmt(firstF.t)})` : "";
      const emptyKey = `empty|${state.viewMode}|${firstHint}|${state.analysisStarted}`;
      $("detCount").textContent = 0;
      if (lastDetKey !== emptyKey) {
        lastDetKey = emptyKey;
        box.innerHTML = `<div class="empty">${!state.analysisStarted ? "Video ready — awaiting playback." : "No analysed keyframe reached yet" + esc(firstHint) + "."}</div>`;
      }
      return;
    }
    const detKey = `live|${f.frame}|${state.viewMode}|${state.rev}`;
    if (lastDetKey === detKey) return;
    lastDetKey = detKey;

    const yoloDets = (f.yolo && f.yolo.detections) || [];
    const yoloModel = (f.yolo && f.yolo.model) || "yolo26n.pt";
    const yoloRows = yoloDets.length
      ? yoloDets.map((d) => {
          const [x1, y1, x2, y2] = d.bbox_xyxy.map((v) => Math.round(v));
          const confPct = (d.confidence * 100).toFixed(1) + "%";
          const isBook = String(d.label).toLowerCase() === "book";
          const tier = d.confidence_tier || (d.confidence >= 0.35 ? "confirmed" : "low_confidence_candidate");
          const tierLabel = tier === "confirmed" ? "confirmed" : "low-conf candidate";
          const itemCls = isBook ? "yolo-item-book" : "yolo-item";
          const badgeCls = tier === "confirmed" ? (isBook ? "" : "fresh") : "aging";
          return `<div class="item ${itemCls}"><div class="top"><b>${esc(d.label)}</b><span class="badge ${badgeCls}">YOLO · ${confPct} (${esc(tierLabel)})</span></div><div class="sub mono">bbox [${x1}, ${y1}, ${x2}, ${y2}] px (${f.yolo.width}×${f.yolo.height})</div><div class="sub"><i class="ev-dot e-yolo"></i> YOLO 2D detection (${esc(yoloModel)})</div></div>`;
        })
      : [`<div class="item"><div class="sub"><i class="ev-dot e-yolo"></i> <b>YOLO detections (${esc(yoloModel)}):</b> 0 detections in frame ${f.frame}</div></div>`];

    const vlmRows = [];
    for (const o of f.observations || []) vlmRows.push(`<div class="item"><div class="top"><b>${esc(o.object_name)}</b>${srcTag(f.general_source)}</div><div class="sub">${esc(o.location)}</div><div class="sub"><i class="ev-dot e1"></i> VLM observation · ${esc(o.description || "")}</div></div>`);
    for (const c of f.targeted_checks || []) {
      const res = !c.valid ? `rejected (${esc(c.reason)})` : c.visible ? `visible · ${esc(c.state)} · ${esc(c.location)}` : "not visible in this frame";
      vlmRows.push(`<div class="item"><div class="top"><b>${esc(c.object)}</b>${srcTag(c.source)}</div><div class="sub">${res}</div><div class="sub"><i class="ev-dot e2"></i> VLM targeted verification</div></div>`);
    }
    $("detCount").textContent = yoloDets.length + vlmRows.length;
    const err = f.error ? `<div class="item"><div class="sub" style="color:var(--red)">Frame error: ${esc(f.error)}</div></div>` : "";
    const skipped = f.status === "skipped_no_cache" ? '<div class="empty">No cached result for this frame (cached mode never calls the VLM).</div>' : "";
    const labelPrefix = state.viewMode === "results" ? "Latest analyzed frame: " : "";
    box.innerHTML =
      `<div class="small dim">${labelPrefix}Frame ${f.frame} · t=${fmt(f.t)} <button type="button" class="btn btn-sm" style="padding:1px 7px;font-size:11px;margin-left:6px" onclick="setTime(${f.t})">Seek to ${fmt(f.t)}</button></div>` +
      `<div class="det-sec-title"><span>YOLO detections (bottle &amp; book)</span><span>${yoloDets.length} box(es)</span></div>` +
      yoloRows.join("") +
      `<div class="det-sec-title"><span>VLM observations (GraphRAG memory)</span><span>${vlmRows.length} item(s)</span></div>` +
      (vlmRows.join("") || skipped || '<div class="empty">No VLM objects returned for this frame.</div>') +
      err;
    return;
  }
  const list = D.recent.filter((e) => e.type === "observation");
  const mockKey = `mock|${list.map((e) => e.t + e.label).join(",")}`;
  $("detCount").textContent = list.length;
  if (lastDetKey === mockKey) return;
  lastDetKey = mockKey;
  box.innerHTML = list.length ? list.map((e) => `<div class="item"><div class="top"><b>${esc(e.label)}</b>${srcTag(e.source)}</div><div class="sub">${esc(e.location)} · <span class="mono">${fmt(e.t)}</span></div><div class="sub"><i class="ev-dot ${EVCLS[e.evidence] || "e1"}"></i> ${esc(EVNAME[e.evidence] || e.evidence)} · conf ${e.confidence}</div></div>`).join("") : '<div class="empty">No detections in the last 8s of video time.</div>';
}

function renderMemory(D, t) {
  const objs = Object.values(D.objs).filter((o) => o.obs.length);
  const people = D.people || [];
  $("memCount").textContent = objs.length + people.length;
  const firstF = state.analysis && state.analysis.frames && state.analysis.frames[0];
  const firstHint = firstF && state.viewMode === "results" ? ` (first observation at t = ${fmt(firstF.t)})` : "";
  const memSig = objs.length || people.length
    ? people.map((p) => `${p.id}:${p.clothingNow.length}`).join("|") + "#" + objs.map((o) => {
        const last = o.obs[o.obs.length - 1];
        return `${o.id}:${o.obs.length}:${last.t}:${tier(o, t)}:${o.unresolved ? 1 : 0}`;
      }).join("|")
    : `empty|${state.viewMode}|${firstHint}|${state.analysisStarted}`;
  if (lastMemKey === memSig) return;
  lastMemKey = memSig;
  const peopleHtml = people.map((p) => `<div class="item"><div class="top"><b>${esc(p.label)}</b><span class="badge fresh" style="margin-left:6px">PERSON</span>${p.identity_uncertain ? `<span class="badge aging">identity uncertain · maybe ${esc((p.possibly_same_as || []).join(", "))}</span>` : ""}</div><div class="sub">Wearing: <b style="text-transform:none;color:var(--text)">${esc(p.clothingNow.join(", ") || "no clothing described yet")}</b></div><div class="sub"><span class="mono">${fmt(p.first_t)}</span> · first seen</div></div>`).join("");
  $("memory").innerHTML = objs.length || people.length ? peopleHtml + objs.map((o) => {
    const last = o.obs[o.obs.length - 1], tr = tier(o, t);
    const isPerson = o.id.includes("person") || o.label.toLowerCase().includes("person");
    const personBadge = isPerson ? '<span class="badge fresh" style="margin-left:6px">PERSON</span>' : "";
    return `<div class="item"><div class="top"><b>${esc(o.label)}</b>${personBadge}<span class="badge ${tr}">${o.unresolved ? "moved · location unknown" : tr}</span></div><div class="sub">Last observed: <b style="text-transform:none;color:var(--text)">${esc(last.location)}</b></div><div class="sub"><span class="mono">${fmt(last.t)}</span> · ${srcTag(last.source)} · ${o.obs.length} obs${o.unresolved ? " · movement unresolved" : ""}</div></div>`;
  }).join("") : `<div class="empty">${!state.analysisStarted && state.mode === "live" ? "Video ready — awaiting playback." : "No objects remembered yet" + esc(firstHint) + "."}</div>`;
}

function renderTimeline(D, t) {
  const all = D.events;  // events at or before the effective time: future events are never listed
  $("evCount").textContent = String(all.length);
  if (!all.length) {
    const emptyKey = "empty|" + state.analysisStarted;
    if (lastTimelineKey !== emptyKey) {
      lastTimelineKey = emptyKey;
      $("timeline").innerHTML = `<div class="empty">${!state.analysisStarted && state.mode === "live" ? "Video ready — awaiting playback." : "No events yet."}</div>`;
    }
    return;
  }
  const tlKey = `${state.rev}|${state.viewMode}|${all.length}`;
  if (lastTimelineKey === tlKey) return;
  lastTimelineKey = tlKey;
  const labelOf = (id) => (state.analysis.objects.find((o) => o.id === id) || { label: id }).label;
  $("timeline").innerHTML = all.map((e) => {
    const L = labelOf(e.object);
    const future = e.t > t ? " future" : "";
    const title = e.type === "observation" ? `${esc(L)} @ ${esc(e.location)}`
      : e.type === "carried" ? `${esc(L)} picked up / carried — destination unknown${e.resolved_t != null ? ` (found at ${esc(e.resolved_location)}, ${fmt(e.resolved_t)})` : ""}`
      : e.type === "relocated" ? `${esc(L)} moved: ${esc(e.from || "?")} → ${esc(e.resolved_location || "?")}`
      : e.type === "not_visible" ? `${esc(L)} not visible (checked frame)`
      : `${esc(L)} missing from checked snapshot`;
    return `<div class="tl ${e.type}${future}" data-t="${e.t}"><div class="t">${fmt(e.t)}</div><div class="body"><b>${title}</b> ${srcTag(e.source)}<div>${esc(e.note)}</div></div></div>`;
  }).join("");
  $("timeline").querySelectorAll(".tl").forEach((el) => {
    el.style.cursor = "pointer";
    el.onclick = () => {
      const et = parseFloat(el.dataset.t);
      setTime(et);
    };
  });
}

function renderStatus(D) {
  const a = state.analysis, i = state.info, mock = state.mode === "mock";
  let rows;
  if (mock) {
    rows = [
      [hasVideo() ? "ok" : "off", "Video loaded", hasVideo() ? esc(state.videoName) : "none"],
      [a ? "warn" : "off", "Analysis status", a ? "MOCK" : "none"],
      [state.backend ? "ok" : "off", "Backend / session", state.backend ? "available (not used)" : "unavailable"],
      ["ok", "VLM calls (this run / lifetime)", "0 / 0"],
      ["ok", "Errors", "0"],
    ];
  } else {
    const ds = (a && a.data_source) || "none";
    const awaiting = i && ["ready", "not_analysed"].includes(i.status);
    const statusText = awaiting ? "Ready — awaiting playback" : (i ? `${esc(i.status)} (${ds.toUpperCase()})` : ds.toUpperCase());
    const statusCls = awaiting ? "off" : (ds === "none" ? "off" : "ok");
    rows = [
      [hasVideo() ? "ok" : "off", "Video loaded", hasVideo() ? esc(state.videoName) : "none"],
      [statusCls, "Analysis status", statusText],
      ["ok", "Backend / session", state.sessionId || "-"],
      [i && i.vlm_calls_this_run ? "warn" : "ok", "VLM calls (this run / lifetime)", i && i.vlm_calls_this_run != null ? `${i.vlm_calls_this_run} / ${i.vlm_calls_lifetime}` : "-"],
      [i && (i.errors || []).length ? "warn" : "ok", "Errors", i ? (i.errors || []).length : "0"],
    ];
  }
  $("status").innerHTML = rows.map(([c, l, v]) => `<li class="${c}"><span class="s"></span>${l}<em>${v}</em></li>`).join("");
  $("procChip").textContent = mock ? (a ? "mock timeline" : "idle") : (i ? (["ready", "not_analysed"].includes(i.status) ? "ready" : i.status) : "idle");
  const hasYolo = state.mode === "live" && !!state.tracks && state.tracks.status === "done" && (state.tracks.samples || []).length > 0;
  document.querySelectorAll(".ev").forEach((el) => {
    if (el.dataset.ev === "yolo_bbox") {
      el.classList.toggle("active", !!hasYolo);
    } else {
      el.classList.toggle("active", D.events.some((e) => e.evidence === el.dataset.ev));
    }
  });
  $("sourceLine").textContent = state.liveError ? state.liveError : !a ? "No analysis loaded" : mock ? "Synthetic sample timeline (not real detections)" : `Session ${state.sessionId} · ${(a.data_source || "none")} data`;
}

function renderRun() {
  const i = state.info, live = state.mode === "live";
  $("runBox").style.display = live && state.analysisStarted ? "block" : "none";   // no progress box before playback
  if (!live || !i || !state.analysisStarted) return;
  const pct = i.frames_planned ? Math.round((i.frames_done / i.frames_planned) * 100) : 0;
  $("runBar").style.width = pct + "%";
  $("runInfo").innerHTML = `${esc(i.status)} · ${i.frames_done}/${i.frames_planned || "?"} frames · last processed t=${i.processed_t == null ? "-" : fmt(i.processed_t)}<br><span class="dim">${esc(i.phase || "")}</span>`;
  $("runErrors").innerHTML = i.errors.map((e) => `<div class="small" style="color:var(--red)">frame ${e.frame}: ${esc(e.error)}</div>`).join("");
  const running = ["running", "paused", "stopping"].includes(i.status);
  $("btnPause").textContent = i.status === "paused" ? "Resume" : "Pause";
  $("btnPause").disabled = !running; $("btnStop").disabled = !running; $("btnStart").disabled = running;
}

function renderTicksState(t) {
  document.querySelectorAll(".tick").forEach((el) => {
    const future = parseFloat(el.dataset.t) > t;
    el.classList.toggle("future", future);
    el.style.display = future && state.viewMode === "playback" ? "none" : "";  // do not reveal future events
  });
}
function buildTicks() {
  const a = state.analysis, d = duration();
  $("ticks").innerHTML = a && d ? a.events.map((e) => `<div class="tick ${e.type}" data-t="${e.t}" style="left:${Math.min(100, (e.t / d) * 100)}%" title="${fmt(e.t)} · ${esc(e.note)}"></div>`).join("") : "";
  document.querySelectorAll(".tick").forEach((el) => (el.onclick = () => setTime(parseFloat(el.dataset.t))));
}

/* ---------- search ---------- */
const DEMO_QUESTIONS = {
  bf93c2c16e6faf48: [
    "Where is the black water bottle?",
    "Where was the black water bottle before?",
    "Was the black water bottle moved?",
    "Where is the key?",
  ],
  db6a0f19571acbd0: [
    "Where is the person?",
    "What is the woman wearing?",
    "What is underneath the table?",
    "Where is the turquoise water bottle?",
    "Where is the notebook?",
    "Was the notebook moved?",
    "Where are the black shoes?",
  ],
  eaa9991418723322: [
    "Where is the green dustbin?",
    "Where was the green dustbin before?",
    "Was the green dustbin moved?",
    "Where is the black water bottle?",
  ],
  f1ff0015cac7c215: [
    "Where is the black water bottle?",
    "Was the black water bottle moved?",
    "Where is the green dustbin?",
    "Where is the book or notebook?",
  ],
};

function renderSuggest(D) {
  const custom = state.mode === "live" && state.sessionId && DEMO_QUESTIONS[state.sessionId];
  if (custom) {
    $("suggest").innerHTML = custom.map((q) => `<button type="button">${esc(q)}</button>`).join("");
  } else {
    const names = (state.analysis ? state.analysis.objects : []).map((o) => o.label);
    $("suggest").innerHTML = names.slice(0, 4).map((n) => `<button type="button">Where was the ${esc(n)} last seen?</button>`).join("") +
      (names[0] ? `<button type="button">Was the ${esc(names[0])} moved?</button>` : "");
  }
  $("suggest").querySelectorAll("button").forEach((b) => (b.onclick = () => { $("q").value = b.textContent; $("searchForm").requestSubmit(); }));
}
/* ---------- voice interaction (Web Speech API STT & SpeechSynthesis TTS) ---------- */
const SpeechRecognitionAPI = window.SpeechRecognition || window.webkitSpeechRecognition || null;
const speechSynth = window.speechSynthesis || null;
let recognitionInstance = null;
let isRecordingVoice = false;
let currentUtterance = null;
let lastAnswerSpeechText = "";

function setVoiceStatus(kind, msg, showStopBtn = false) {
  const box = $("voiceStatus");
  const msgEl = $("voiceMsg");
  const stopBtn = $("btnStopMic");
  const micBtn = $("btnMic");
  if (!box || !msgEl) return;
  if (!kind) {
    box.style.display = "none";
    box.className = "voice-status";
    if (micBtn) micBtn.classList.remove("listening");
    if (stopBtn) stopBtn.style.display = "none";
    return;
  }
  box.style.display = "flex";
  box.className = `voice-status ${kind}`;
  msgEl.textContent = msg;
  if (micBtn) micBtn.classList.toggle("listening", kind === "listening");
  if (stopBtn) stopBtn.style.display = showStopBtn ? "inline-flex" : "none";
}

function stopVoiceRecording() {
  if (recognitionInstance && isRecordingVoice) {
    try {
      recognitionInstance.stop();
    } catch (e) {
      // ignore if already stopped
    }
  }
  isRecordingVoice = false;
  if ($("btnMic")) $("btnMic").classList.remove("listening");
  if ($("btnStopMic")) $("btnStopMic").style.display = "none";
}

function startVoiceRecording() {
  if (!SpeechRecognitionAPI) {
    setVoiceStatus(
      "error",
      "Speech recognition is not supported in this browser. Please type your question or use Chrome / Edge."
    );
    return;
  }
  if (isRecordingVoice) {
    stopVoiceRecording();
    setVoiceStatus("ready", "Recording stopped. You can edit the question above before clicking Ask.");
    return;
  }
  stopAnswerSpeech();
  try {
    recognitionInstance = new SpeechRecognitionAPI();
    recognitionInstance.lang = "en-US";
    recognitionInstance.continuous = false;
    recognitionInstance.interimResults = true;
    recognitionInstance.maxAlternatives = 1;

    let finalTranscript = "";

    recognitionInstance.onstart = () => {
      isRecordingVoice = true;
      setVoiceStatus("listening", "Listening… Speak your question now.", true);
    };

    recognitionInstance.onresult = (event) => {
      let interim = "";
      for (let i = event.resultIndex; i < event.results.length; i++) {
        const transcriptPiece = event.results[i][0].transcript;
        if (event.results[i].isFinal) {
          finalTranscript += transcriptPiece + " ";
        } else {
          interim += transcriptPiece;
        }
      }
      const combined = (finalTranscript + interim).trim();
      if (combined && $("q")) {
        $("q").value = combined;
      }
    };

    recognitionInstance.onerror = (event) => {
      isRecordingVoice = false;
      const errCode = event && event.error ? String(event.error) : "unknown";
      if (errCode === "not-allowed" || errCode === "service-not-allowed") {
        setVoiceStatus(
          "error",
          "Microphone permission was denied. Please allow microphone access in your browser address bar or type your question."
        );
      } else if (errCode === "no-speech") {
        setVoiceStatus("error", "No speech was detected. Click the microphone to try again or type your question.");
      } else if (errCode === "audio-capture") {
        setVoiceStatus("error", "No working microphone was found on this device.");
      } else {
        setVoiceStatus("error", `Speech recognition error (${errCode}). You can type or edit your question manually.`);
      }
    };

    recognitionInstance.onend = () => {
      const wasListening = isRecordingVoice;
      isRecordingVoice = false;
      if ($("btnMic")) $("btnMic").classList.remove("listening");
      if ($("btnStopMic")) $("btnStopMic").style.display = "none";
      if (wasListening) {
        const curText = $("q") ? $("q").value.trim() : "";
        if (curText) {
          setVoiceStatus(
            "ready",
            "Transcribed into the question box. Review or edit the text if needed, then click Ask."
          );
          $("q").focus();
        } else {
          setVoiceStatus(null, "");
        }
      }
    };

    recognitionInstance.start();
  } catch (err) {
    isRecordingVoice = false;
    setVoiceStatus("error", "Could not start speech recognition: " + err.message);
  }
}

function stopAnswerSpeech() {
  if (speechSynth) {
    try {
      speechSynth.cancel();
    } catch (e) {
      // ignore
    }
  }
  currentUtterance = null;
  updateTtsButtons("idle");
}

function updateTtsButtons(statusText) {
  const playBtn = $("btnTtsPlay");
  const pauseBtn = $("btnTtsPause");
  const stopBtn = $("btnTtsStop");
  const stEl = $("ttsState");
  if (!playBtn) return;
  const isSpeaking = statusText === "speaking";
  const isPaused = statusText === "paused";
  if (pauseBtn) {
    pauseBtn.disabled = !(isSpeaking || isPaused);
    pauseBtn.textContent = isPaused ? "Resume" : "Pause";
  }
  if (stopBtn) {
    stopBtn.disabled = !(isSpeaking || isPaused);
  }
  if (stEl) {
    if (statusText === "unsupported") {
      stEl.textContent = "Speech synthesis is not supported in this browser.";
      stEl.style.color = "var(--amber)";
    } else if (isSpeaking) {
      stEl.textContent = "Speaking answer…";
      stEl.style.color = "var(--green)";
    } else if (isPaused) {
      stEl.textContent = "Speech paused";
      stEl.style.color = "var(--amber)";
    } else {
      stEl.textContent = "Ready to read answer aloud";
      stEl.style.color = "";
    }
  }
}

function playAnswerSpeech() {
  if (!speechSynth || typeof window.SpeechSynthesisUtterance === "undefined") {
    updateTtsButtons("unsupported");
    return;
  }
  if (!lastAnswerSpeechText) return;
  // Prevent overlapping speech by cancelling any active or queued utterance first
  try {
    speechSynth.cancel();
  } catch (e) {
    // ignore
  }
  const utter = new SpeechSynthesisUtterance(lastAnswerSpeechText);
  utter.lang = "en-US";
  utter.rate = 1.0;
  utter.onstart = () => updateTtsButtons("speaking");
  utter.onpause = () => updateTtsButtons("paused");
  utter.onresume = () => updateTtsButtons("speaking");
  utter.onend = () => {
    currentUtterance = null;
    updateTtsButtons("idle");
  };
  utter.onerror = () => {
    currentUtterance = null;
    updateTtsButtons("idle");
  };
  currentUtterance = utter;
  speechSynth.speak(utter);
  updateTtsButtons("speaking");
}

function togglePauseAnswerSpeech() {
  if (!speechSynth) return;
  if (speechSynth.paused) {
    speechSynth.resume();
    updateTtsButtons("speaking");
  } else if (speechSynth.speaking) {
    speechSynth.pause();
    updateTtsButtons("paused");
  }
}

function renderTtsControlsHtml() {
  return `<div class="tts-bar" id="ttsBar">
    <button type="button" class="btn btn-sm" id="btnTtsPlay" title="Read this answer aloud">🔊 Play Answer</button>
    <button type="button" class="btn btn-sm" id="btnTtsPause" disabled title="Pause or resume reading">Pause</button>
    <button type="button" class="btn btn-sm" id="btnTtsStop" disabled title="Stop reading">Stop</button>
    <span class="tts-state" id="ttsState">Ready to read answer aloud</span>
  </div>`;
}

function bindTtsControls(speechText) {
  stopAnswerSpeech();
  lastAnswerSpeechText = String(speechText || "").trim();
  const playBtn = $("btnTtsPlay");
  const pauseBtn = $("btnTtsPause");
  const stopBtn = $("btnTtsStop");
  if (playBtn) playBtn.onclick = playAnswerSpeech;
  if (pauseBtn) pauseBtn.onclick = togglePauseAnswerSpeech;
  if (stopBtn) stopBtn.onclick = stopAnswerSpeech;
}

function buildMockSpeechText(cardEl) {
  if (!cardEl) return "";
  const clone = cardEl.cloneNode(true);
  const bar = clone.querySelector("#ttsBar");
  if (bar) bar.remove();
  return clone.textContent.replace(/\s+/g, " ").trim();
}

function buildLiveSpeechText(r) {
  if (!r || r.status !== "ok") {
    const msg = (r && r.message) || "No matching recall result.";
    const opts = r && r.matching_objects ? " Matching objects: " + r.matching_objects.join(", ") + "." : "";
    return `${msg}${opts}`;
  }
  const rec = r.recall || {};
  const lastLoc = rec.last_observed_location || "Unknown location";
  const lastHist = (r.history && r.history[r.history.length - 1]) || {};
  const lastT = lastHist.t != null ? `${fmt(lastHist.t)} seconds` : "unknown time";
  const tier = rec.freshness_tier || "fresh";
  const conf = rec.effective_confidence != null ? rec.effective_confidence : "0.5";

  let mvSpeech = "No movement was detected.";
  const dest = (rec.destination_status || "").toLowerCase();
  const susp = (rec.suspected_movement || "").toLowerCase();
  if (dest.includes("confirmed at newly observed")) {
    mvSpeech = `Object moved to ${rec.newly_observed_location || lastLoc}.`;
  } else if (dest.includes("unknown") || dest.includes("unconfirmed") || susp.includes("held") || susp.includes("carried") || susp.includes("missing")) {
    mvSpeech = "Suspected movement was detected, but the final destination is unconfirmed.";
  }

  const parts = [
    `For ${r.object}:`,
    r.headline,
    `Last observed location: ${lastLoc} at ${lastT}.`,
    mvSpeech,
    `Spatial confidence is ${tier} with effective score ${conf}.`,
    "Observation trail:",
    ...(r.history || []).map((h) => {
      const mvText = (h.movement_events || [])
        .map((m) => `followed by movement at ${fmt(m.t)} seconds ${m.resulted_in_location ? "resolved at " + m.resulted_in_location : "with destination unconfirmed"}`)
        .join(", ");
      return `At ${fmt(h.t)} seconds: ${h.location}${mvText ? ", " + mvText : ""}.`;
    }),
    r.disclaimer,
  ];
  return parts.filter(Boolean).join(". ").replace(/\.\s*\./g, ".");
}

function mockAnswer(q) {
  const D = derive(now());
  const text = q.toLowerCase();
  const toks = (s) => s.toLowerCase().split(/\W+/).filter((w) => w && w !== "sample");
  const hits = Object.values(D.objs).filter((o) => toks(o.label).every((w) => text.includes(w)) || toks(o.label).slice(-1).some((w) => text.includes(w)));
  if (!state.analysis) return '<div class="empty">Load a timeline first (mock data for now).</div>';
  if (!hits.length) return `<div class="ans-card"><div class="k">No match</div>${renderTtsControlsHtml()}<p>Nothing in memory matches that yet at t = ${fmt(now())}.</p></div>`;
  if (hits.length > 1) return `<div class="ans-card"><div class="k">Ambiguous</div>${renderTtsControlsHtml()}<p>Multiple objects match: ${hits.map((h) => esc(h.label)).join(", ")}. Be more specific.</p></div>`;
  const o = hits[0], last = o.obs[o.obs.length - 1], prev = o.obs[o.obs.length - 2];
  let body;
  if (/previous|before|earlier|used to/.test(text)) body = prev ? `<div class="k">Previously observed</div><p><b>${esc(prev.location)}</b> at ${fmt(prev.t)}.</p>` : `<div class="k">Previously observed</div><p>No earlier location recorded.</p>`;
  else if (/move|moved|movement|current|still|picked up|carried|taken|missing/.test(text)) {
    const m = o.moves[o.moves.length - 1];
    if (!m) body = `<div class="k">Movement</div><p>No movement evidence recorded for ${esc(o.label)}.</p>`;
    else if (m.resolvedAt != null) body = `<div class="k">Moved (observed)</div><p>Seen at <b>${esc(m.from)}</b>, then again at <b>${esc(m.resolvedLoc)}</b> (${fmt(m.resolvedAt)}).</p>`;
    else body = `<div class="k">Unconfirmed</div><p>${m.type === "carried" ? "Observed held/carried" : "Suspected movement"} at ${fmt(m.t)}; destination <b>not observed</b>.</p>`;
  } else body = `<div class="k">Last observed</div><p><b>${esc(last.location)}</b> at ${fmt(last.t)} · freshness ${tier(o, now())}.</p>`;
  const note = o.unresolved ? `<div class="ans-note">Movement is unresolved, so the last location may no longer be correct.</div>` : "";
  return `<div class="ans-card"><div class="k" style="color:var(--amber)">MOCK ANSWER · video time ${fmt(now())}</div>${renderTtsControlsHtml()}${body}${note}</div>`;
}
function liveAnswer(r) {
  if (r.status !== "ok") {
    return `<div class="ans-card">
      <div class="ans-header">
        <span class="ans-obj">Query Result</span>
        <span class="badge ${r.status === 'not_found' ? 'aging' : 'uncertain'}">${esc(String(r.status).toUpperCase())}</span>
      </div>
      ${renderTtsControlsHtml()}
      <p style="margin:8px 0">${esc(r.message || "No result found.")}${r.matching_objects ? "<br><span class='dim'>Did you mean:</span> " + r.matching_objects.map(esc).join(", ") : ""}</p>
    </div>`;
  }

  const rec = r.recall || {};
  const lastHist = (r.history && r.history[r.history.length - 1]) || {};
  const lastLoc = rec.last_observed_location || "Unknown location";
  const lastT = lastHist.t != null ? `${fmt(lastHist.t)}s` : (r.memory_covers_up_to_t != null ? `${fmt(r.memory_covers_up_to_t)}s` : "—");

  // Movement status display
  let mvText = "No movement detected";
  let mvClass = "fresh";
  const dest = (rec.destination_status || "").toLowerCase();
  const susp = (rec.suspected_movement || "").toLowerCase();
  if (dest.includes("confirmed at newly observed")) {
    mvText = `Moved to ${esc(rec.newly_observed_location || lastLoc)}`;
    mvClass = "fresh";
  } else if (dest.includes("unknown") || dest.includes("unconfirmed") || susp.includes("held") || susp.includes("carried") || susp.includes("missing")) {
    mvText = "Suspected movement (destination unconfirmed)";
    mvClass = "uncertain";
  } else if (rec.suspected_movement && !susp.startsWith("no ")) {
    mvText = esc(rec.suspected_movement);
    mvClass = "aging";
  }

  const tier = rec.freshness_tier || "fresh";
  const conf = rec.effective_confidence != null ? rec.effective_confidence : "0.5";

  // Trail
  const trailHtml = (r.history || []).map((h) => {
    const moves = (h.movement_events || []).map((m) =>
      ` → <span class="tag-move">Movement at ${fmt(m.t)}s (${m.resulted_in_location ? "resolved at " + esc(m.resulted_in_location) : "destination unconfirmed"})</span>`
    ).join("");
    return `<div class="trail-item">
      <span class="trail-t">t = ${fmt(h.t)}s</span>
      <span class="trail-loc"><b>${esc(h.location)}</b> <span class="dim">(${esc(EVNAME[h.evidence] || h.evidence)})</span>${moves}</span>
    </div>`;
  }).join("");

  return `<div class="ans-card">
    <div class="ans-header">
      <span class="ans-obj">🎯 <b>${esc(r.object)}</b></span>
      <span class="badge ${tier === 'fresh' ? 'fresh' : (tier === 'uncertain' ? 'uncertain' : 'aging')}">${esc(tier.toUpperCase())} · Confidence ${esc(conf)}</span>
    </div>

    ${renderTtsControlsHtml()}

    <div class="ans-headline"><b>${esc(r.headline)}</b></div>

    <div class="ans-grid">
      <div class="ans-field">
        <span class="ans-k">Last Observed Location</span>
        <span class="ans-v"><b>${esc(lastLoc)}</b></span>
      </div>
      <div class="ans-field">
        <span class="ans-k">Observation Timestamp</span>
        <span class="ans-v">${esc(lastT)}</span>
      </div>
      <div class="ans-field">
        <span class="ans-k">Movement Status</span>
        <span class="ans-v"><span class="badge ${mvClass}">${mvText}</span></span>
      </div>
      <div class="ans-field">
        <span class="ans-k">Spatial Confidence</span>
        <span class="ans-v">${esc(tier)} (effective score: ${esc(conf)})</span>
      </div>
    </div>

    ${trailHtml ? `<div class="ans-sec-title">Observation History Trail</div><div class="trail-box">${trailHtml}</div>` : ""}

    <div class="ans-note">${esc(r.disclaimer || "Memory reflects historical observations recorded up to playback time.")}</div>
  </div>`;
}

/* ---------- session handling ---------- */
let pollTimer = null;
async function refreshSession() {
  if (!state.sessionId || !state.analysisStarted) return;
  const sid = state.sessionId;
  try {
    const a = await source.analysis(sid);
    // A response that arrives after the user switched / re-uploaded a video must not be shown.
    if (sid !== state.sessionId || !state.analysisStarted) return;
    state.replay = !!(a.status_info && a.status_info.replay);
    state.info = a.status_info; state.analysis = a; state.rev++; state.liveError = null;
    if (state.predefinedVideos && state.predefinedVideos.length) {
      const pv = state.predefinedVideos.find((v) => v.session_id === state.sessionId);
      if (pv && a.status_info) {
        pv.status = a.status_info.status;
        pv.frames_done = a.status_info.frames_done;
        pv.processed_t = a.status_info.processed_t;
        pv.stages = a.status_info.stages;
      }
    }
    buildTicks(); resetRenderKeys(); tick();
    const running = ["running", "paused", "stopping"].includes(a.status_info.status);
    if (running && !pollTimer) pollTimer = setInterval(refreshSession, 1500);
    if (!running && pollTimer) { clearInterval(pollTimer); pollTimer = null; }
  } catch (err) { if (sid === state.sessionId) { state.liveError = "Backend error: " + err.message; render(); } }
}

/* Forget everything about the previously selected video (panels, timers, tracks, answers). */
function clearSessionState() {
  if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }
  state.sessionId = null; state.analysis = null; state.info = null; state.tracks = null;
  state.analysisStarted = false; state.replay = false; state.lastSearch = null; state.liveError = null;
  state.viewMode = "playback"; lastOverlayKey = ""; lastVideoAlertKey = "";
  searchSeq++;
  if (typeof GV !== "undefined") { GV.expanded.clear(); GV.showObs = false; GV.fObj = GV.fPer = GV.fLoc = ""; GV.movesOnly = false; GV.sel = null; GV.userMoved = false; GV.optKey = ""; GV.lastModel = null; }
  $("q").value = "";
  $("answer").innerHTML = '<div class="empty">Video ready — awaiting playback.</div>';
  buildTicks(); resetRenderKeys(); render();
}

async function selectPredefinedVideo(sid) {
  if (!state.predefinedVideos || !state.predefinedVideos.length) {
    try {
      const pRes = await api("GET", "/api/predefined_videos");
      state.predefinedVideos = pRes.videos || [];
    } catch (e) {}
  }
  let pv = (state.predefinedVideos || []).find((v) => v.session_id === sid);
  if (!pv) {
    try {
      const sRes = await api("GET", "/api/sessions");
      const match = (sRes.sessions || []).find((v) => v.session_id === sid);
      if (match) {
        pv = {
          session_id: match.session_id,
          video_url: match.url,
          filename: match.filename,
          title: match.filename,
          default_watchlist: match.default_watchlist || []
        };
      }
    } catch (e) {}
  }
  if (!pv) return;
  if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }
  stopVoiceRecording();
  stopAnswerSpeech();
  setVoiceStatus(null, "");
  state.sessionId = pv.session_id;
  state.videoUrl = pv.video_url;
  state.videoName = pv.filename;
  state.mode = "live";
  state.viewMode = "playback";
  state.analysis = null;
  state.tracks = null; lastOverlayKey = "";
  state.analysisStarted = false; state.replay = false;
  state.info = { status: "not_analysed", frames_done: 0, frames_planned: 0, errors: [] };
  state.liveError = null;
  if ($("watchlist") && pv.default_watchlist && pv.default_watchlist.length) {
    $("watchlist").value = pv.default_watchlist.join(", ");
  }
  $("q").value = "";
  $("answer").innerHTML = '<div class="empty">Ask about any remembered object in this video.</div>';
  video.pause();
  video.src = pv.video_url;
  $("stage").classList.add("has-video");
  $("vidName").textContent = `${pv.title} · ${pv.filename}`;
  video.onloadedmetadata = () => { buildTicks(); resetRenderKeys(); tick(); };
  resetRenderKeys();
  render();
}

async function loadMock() {
  if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }
  stopVoiceRecording();
  stopAnswerSpeech();
  setVoiceStatus(null, "");
  state.mode = "mock";
  state.sessionId = null;
  state.videoUrl = null;
  state.videoName = null;
  state.info = null;
  state.liveError = null;
  if (video.src) {
    video.pause();
    video.removeAttribute("src");
    video.load();
  }
  $("stage").classList.remove("has-video");
  $("vidName").textContent = "mock timeline (no video)";
  state.analysis = await source.mock();
  state.viewMode = "results";
  state.virtual.t = 0;
  state.virtual.playing = false;
  buildTicks();
  resetRenderKeys();
  tick();
}

let autoStarting = false;
/* Pressing play (or seeking) on a loaded video activates the pipeline automatically:
   a video with saved analysis is replayed chronologically (no VLM calls); a new video is analysed for real. */
async function ensureAnalysisStarted() {
  if (state.analysisStarted || autoStarting || state.mode !== "live" || !state.sessionId) return;
  autoStarting = true;
  try { await startRun(); } finally { autoStarting = false; }
}

async function startRun() {
  const mode = ($("srcMode") && $("srcMode").value) || "cached";
  if (mode === "mock") return loadMock();
  if (!state.sessionId) { state.liveError = "Upload a video file first before starting analysis."; render(); return; }
  state.mode = "live";
  const watchlist = $("watchlist") ? $("watchlist").value.split(",").map((s) => s.trim()).filter(Boolean) : [];
  state.analysisStarted = true;      // only now may analysis results appear in the dashboard
  state.viewMode = "playback";       // default: only what is known at the playhead
  state.liveError = null;
  try {
    const st = await source.start(state.sessionId, { mode, watchlist });
    state.replay = !!(st && st.replay);
  } catch (err) {
    if (!/already running/i.test(err.message)) state.liveError = "Could not start analysis: " + err.message;
  }
  await refreshSession();
  state.viewMode = "playback";
  resetRenderKeys();
  tick();
}

async function handleVideoFileUpload(f) {
  if (!f) return;
  stopVoiceRecording();
  stopAnswerSpeech();
  setVoiceStatus(null, "");
  clearSessionState();   // a new upload never inherits the previous video's dashboard
  $("vidName").textContent = "uploading…";
  if ($("umStatus")) $("umStatus").textContent = `Uploading ${f.name} (${(f.size / (1024 * 1024)).toFixed(1)} MB) & verifying video stream…`;
  try {
    const r = await fetch("/api/upload", { method: "POST", headers: { "X-Filename": f.name }, body: f });
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(j.error || r.statusText);
    state.videoUrl = j.url;
    state.videoName = f.name;
    state.liveError = null;
    video.pause();
    video.src = j.url;
    $("stage").classList.add("has-video");
    $("vidName").textContent = f.name;
    video.onloadedmetadata = () => { buildTicks(); resetRenderKeys(); tick(); };
    if ($("watchlist") && j.default_watchlist && j.default_watchlist.length) {
      $("watchlist").value = j.default_watchlist.join(", ");
    }
    if (j.session_id) {
      // Isolated backend session keyed by SHA-256 content hash
      state.sessionId = j.session_id;
      state.mode = "live";
      state.viewMode = "playback";
      state.analysis = null;
      state.tracks = null; lastOverlayKey = "";
      state.info = {
        status: "not_analysed",
        filename: f.name,
        width: j.width,
        height: j.height,
        fps: j.fps,
        duration: j.duration,
        frames_done: 0,
        frames_planned: 0,   // unknown until analysis actually plans its keyframes
        errors: [],
      };
      state.lastSearch = null;
      if ($("srcMode")) {
        $("srcMode").value = j.prepared_session ? "cached" : "real";
      }
      // Video ready: nothing is loaded or fetched until playback starts (play or seek begins the replay / analysis).
      state.viewMode = "playback";
      state.analysisStarted = false;
      if ($("umStatus")) $("umStatus").textContent = "Video ready — awaiting playback.";
      $("q").value = "";
      $("answer").innerHTML = '<div class="empty">Video ready — press play; memory builds as the video plays.</div>';
      resetRenderKeys();
      render();
    }
  } catch (err) {
    state.liveError = "Upload rejected: " + err.message;
    $("vidName").textContent = "upload failed";
    resetRenderKeys();
    render();
  }
}

$("btnViewResults").onclick = () => {
  state.viewMode = "results";
  lastKey = "";
  tick();
};
$("btnViewPlayback").onclick = () => {
  state.viewMode = "playback";
  lastKey = "";
  tick();
};

if ($("loadDemo")) $("loadDemo").onclick = loadMock;
$("btnStart").onclick = startRun;
$("btnPause").onclick = async () => { const i = state.info; if (!i) return; await source.control(state.sessionId, i.status === "paused" ? "resume" : "pause"); refreshSession(); };
$("btnStop").onclick = async () => { await source.control(state.sessionId, "stop"); refreshSession(); };
$("play").onclick = togglePlay;
$("mute").onclick = () => { video.muted = !video.muted; $("mute").textContent = video.muted ? "🔇" : "🔊"; };
$("seek").oninput = (e) => setTime((e.target.value / 1000) * duration());
$("file").onchange = async (e) => {
  const f = e.target.files[0];
  if (f) await handleVideoFileUpload(f);
  e.target.value = "";
};

if ($("btnMic")) $("btnMic").onclick = startVoiceRecording;
if ($("btnStopMic")) $("btnStopMic").onclick = () => {
  stopVoiceRecording();
  setVoiceStatus("ready", "Recording stopped. Review or edit your question above, then click Ask.");
};

const dropZone = $("dropZone");
if (dropZone) {
  ["dragenter", "dragover"].forEach((evName) => {
    dropZone.addEventListener(evName, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropZone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((evName) => {
    dropZone.addEventListener(evName, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropZone.classList.remove("dragover");
    });
  });
  dropZone.addEventListener("drop", async (e) => {
    const files = e.dataTransfer && e.dataTransfer.files;
    if (files && files.length > 0) {
      await handleVideoFileUpload(files[0]);
    }
  });
}

function onPlaybackUpdate() {
  if (hasVideo() && !video.paused && state.viewMode !== "playback") {
    state.viewMode = "playback";
    resetRenderKeys();
  }
  tick();
}
video.addEventListener("timeupdate", onPlaybackUpdate);
video.addEventListener("seeked", () => {
  state.viewMode = "playback";
  resetRenderKeys();
  tick();
  ensureAnalysisStarted();
});
video.addEventListener("play", () => {
  state.viewMode = "playback";
  resetRenderKeys();
  tick();
  ensureAnalysisStarted();
});
video.addEventListener("pause", tick);

let searchSeq = 0;
$("searchForm").onsubmit = async (e) => {
  e.preventDefault(); const q = $("q").value.trim(); if (!q) return;
  stopVoiceRecording();
  stopAnswerSpeech();
  setVoiceStatus(null, "");
  if (state.mode === "mock") {
    $("answer").innerHTML = mockAnswer(q);
    bindTtsControls(buildMockSpeechText($("answer").querySelector(".ans-card")));
    return;
  }
  if (!state.sessionId) { $("answer").innerHTML = '<div class="empty">Upload a video and run an analysis first.</div>'; return; }
  if (!state.analysisStarted) { $("answer").innerHTML = '<div class="empty">Video ready — press play; memory builds as the video plays.</div>'; return; }
  const reqId = ++searchSeq;
  try {
    const res = await source.search(state.sessionId, q, getEffectiveTime());
    if (reqId === searchSeq) {
      $("answer").innerHTML = liveAnswer(res);
      bindTtsControls(buildLiveSpeechText(res));
    }
  } catch (err) {
    if (reqId === searchSeq) {
      $("answer").innerHTML = `<div class="ans-card"><div class="k">error</div>${renderTtsControlsHtml()}<p>${esc(err.message)}</p></div>`;
      bindTtsControls("Error: " + err.message);
    }
  }
};
document.querySelectorAll("[data-goto]").forEach((a) => (a.onclick = () => setTimeout(() => $("q").focus(), 500)));

async function initSession() {
  state.mode = "live";
  state.sessionId = null;
  state.videoUrl = null;
  state.videoName = null;
  state.analysis = null;
  state.tracks = null; lastOverlayKey = "";
  state.info = null;
  state.liveError = null;
  if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }
  stopVoiceRecording();
  stopAnswerSpeech();
  setVoiceStatus(null, "");
  if (video.src) {
    video.pause();
    video.removeAttribute("src");
    video.load();
  }
  $("stage").classList.remove("has-video");
  if ($("vidName")) $("vidName").textContent = "No video";
  if ($("watchlist")) $("watchlist").value = "";
  if ($("umFilename")) $("umFilename").textContent = "No video uploaded";
  if ($("umSpecs")) $("umSpecs").textContent = "—";
  if ($("umStatus")) $("umStatus").textContent = "Waiting for video upload";
  if ($("q")) $("q").value = "";
  if ($("answer")) $("answer").innerHTML = '<div class="empty">Upload a video to ask memory questions.</div>';
  try {
    const pRes = await api("GET", "/api/predefined_videos");
    state.predefinedVideos = pRes.videos || [];
  } catch (e) {}
  resetRenderKeys();
  render();
}

fetch("/api/mode").then((r) => r.json()).then((m) => { state.backend = m.backend_connected; render(); });
initGraphControls();
initSession();
requestAnimationFrame(loop);
