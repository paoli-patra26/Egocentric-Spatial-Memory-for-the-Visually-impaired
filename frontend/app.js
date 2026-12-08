/* Spatial Memory Assistant UI. Renders memory.qa.Answer.to_dict() as returned by the backend (or demo data). */
const $ = (s) => document.querySelector(s);
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

const KIND_LABEL = { observed: "Observed", vlm_reported: "VLM reported", perception_reported: "Perception reported",
  inferred: "Inferred", derived: "Derived", no_record: "No record" };
const STATUS_LABEL = { answered: "Answered", qualified: "Answered with caveats", partial: "Partly answered",
  no_record: "No record", insufficient_evidence: "Not enough evidence", ambiguous: "Several matches",
  needs_clarification: "Needs clarification", unsupported: "Not supported", error: "Error" };

function fmtTime(t, basis, wall) {
  if (t === null || t === undefined) return "—";
  const s = basis === "t_capture_mono_ns" ? `mono ${t} ns` : `${Number(t).toFixed(1)} s`;
  return wall ? `${s} (camera clock ${wall})` : s;
}

/* ---------------------------------------------------------------- mode / connection */
function setBadge() {
  const b = $("#mode-badge");
  const m = Api.mode;
  b.className = "badge " + (m === "live" ? "live" : m === "demo" ? "demo" : "off");
  b.textContent = m === "live" ? `Live · ${Api.base}` : m === "demo" ? "Demo mode — sample data" : "Backend unreachable";
  $("#demo-banner").hidden = m !== "demo";
}

async function connect() {
  $("#mode-badge").textContent = "Connecting…";
  const mode = await Api.connect();
  if (mode === "offline") Api.useDemo();
  setBadge();
  if (mode === "offline") {
    $("#demo-banner").innerHTML = `<strong>Demonstration mode.</strong> The backend at <code>${esc(Api.base)}</code>
      did not answer <code>POST /query</code>, so this page shows <em>sample data</em>. Nothing here is live.`;
  }
  refreshPanels();
}

/* ---------------------------------------------------------------- ask */
async function ask(question) {
  const btn = $("#ask-btn");
  btn.disabled = true;
  $("#answer").innerHTML = `<p class="empty"><span class="spinner" aria-hidden="true"></span>Searching memory…</p>`;
  $("#evidence").innerHTML = `<p class="empty">Waiting for the answer…</p>`;
  try {
    const a = await Api.query(question);
    if (!a || (!a.text && !(a.claims || []).length && !a.clarification)) throw new Error("The backend returned an empty answer.");
    renderAnswer(a);
    renderEvidence(a);
  } catch (e) {
    $("#answer").innerHTML = `<p class="err" role="alert">Could not get an answer: ${esc(e.message)}</p>`;
    $("#evidence").innerHTML = `<p class="empty">No evidence: the question was not answered.</p>`;
  } finally { btn.disabled = false; }
}

function renderAnswer(a) {
  const claims = a.claims || [], caveats = a.caveats || [];
  const notNow = caveats.find((c) => c.code === "last_observed_not_current");
  const say = claims.length ? claims.map((c) => c.text).join(" ") : (a.status === "error" ? "Sorry, I could not answer that reliably." : "");
  $("#answer").innerHTML = `
    ${say ? `<p class="say">${esc(say)}</p>` : ""}
    ${a.clarification ? `<div class="clarify"><strong>Question for you:</strong> ${esc(a.clarification)}</div>` : ""}
    <div class="meta">
      <span class="tag ${esc(a.status)}">${esc(STATUS_LABEL[a.status] || a.status)}</span>
      ${a.frame && a.frame.category ? `<span class="tag">${esc(a.frame.category.replace(/_/g, " "))}</span>` : ""}
      ${a.demo ? `<span class="tag demo">sample data</span>` : ""}
    </div>
    ${notNow ? `<div class="notnow"><strong>Last observed, not current.</strong> ${esc(notNow.text)}</div>` : ""}
    ${claims.length ? `<ol class="claims">${claims.map(renderClaim).join("")}</ol>` : ""}
    ${caveats.filter((c) => c !== notNow).length ? `<ul class="caveats" aria-label="Caveats">
      ${caveats.filter((c) => c !== notNow).map((c) => `<li>${esc(c.text)}</li>`).join("")}</ul>` : ""}
    ${(a.problems || []).length ? `<p class="err">Answer withheld: ${esc(a.problems.join("; "))}</p>` : ""}`;
}

function renderClaim(c) {
  const cites = (c.evidence || []).map((e) => `<span class="cite" title="${esc(e.node || "")}">${esc(e.msg_id)} @ ${esc(fmtTime(e.t, e.time_basis))}</span>`).join("");
  const why = c.kind === "no_record" ? `<span class="cite">rests on: ${esc((c.support_flags || []).join(", "))}</span>` : cites;
  return `<li class="claim"><p><span class="kind k-${esc(c.kind)}">${esc(KIND_LABEL[c.kind] || c.kind)}</span>${esc(c.text)}</p>
    <div class="cites">${why}</div></li>`;
}

function renderEvidence(a) {
  const items = [];
  (a.claims || []).forEach((c, i) => (c.evidence || []).forEach((e) => items.push({ c, i, e })));
  const direct = (k) => (k === "observed" ? "Direct observation" : k === "inferred" ? "Inference by memory"
    : k === "derived" ? "Comparison of cited evidence" : k === "vlm_reported" ? "VLM description (uncalibrated)" : "Perception report");
  if (!items.length) {
    const nr = (a.claims || []).filter((c) => c.kind === "no_record");
    $("#evidence").innerHTML = nr.length
      ? `<p class="empty">No observations support this: the answer rests on an explicit "no record" from retrieval
         (${esc(nr.flatMap((c) => c.support_flags || []).join(", "))}). No record is not proof of absence.</p>`
      : `<p class="empty">This answer cites no observations.</p>`;
    return;
  }
  $("#evidence").innerHTML = items.map(({ c, i, e }) => `
    <div class="ev-item">
      <dl class="ev-row">
        <dt>Claim</dt><dd>#${i + 1} · ${esc(direct(c.kind))}</dd>
        <dt>Message</dt><dd>${esc(e.msg_id)}</dd>
        <dt>Time</dt><dd>${esc(fmtTime(e.t, e.time_basis, e.detail && e.detail.capture_times && e.detail.capture_times.t_capture_wall))}</dd>
        <dt>Objects</dt><dd>${esc((c.subjects || []).join(", ") || "—")}</dd>
        <dt>Source</dt><dd>${esc(e.provenance)} · ${esc(e.kind)}</dd>
        ${e.detail && e.detail.confidence !== undefined ? `<dt>Score</dt><dd>${esc(e.detail.confidence)} (${esc(e.detail.confidence_kind || "")})</dd>` : ""}
        ${e.node ? `<dt>Graph node</dt><dd>${esc(e.node)}</dd>` : ""}
      </dl>
    </div>`).join("");
}

/* ---------------------------------------------------------------- side panels */
async function refreshPanels() {
  renderStatus(await safe(Api.status()));
  renderObservations(await safe(Api.observations()));
  renderMemory(await safe(Api.memory()));
}
async function safe(p) { try { return await p; } catch (e) { return { error: e.message }; } }

function notProvided(r, what) {
  if (r.error) return `<p class="err">Could not load ${what}: ${esc(r.error)}</p>`;
  if (r.missing) return `<p class="empty">The backend does not provide ${what} yet.</p>`;
  return null;
}

function renderStatus(r) {
  const el = $("#status");
  const msg = notProvided(r, "perception status");
  if (msg) { el.innerHTML = `<dd style="grid-column:1/-1;text-align:left">${msg}</dd>`; return; }
  const s = r.data || {};
  const dot = (v) => (v === "ok" || v === "running" ? "ok" : v === "demo" ? "warn" : v ? "bad" : "");
  const vlm = s.vlm || {};
  el.innerHTML = `
    <dt>Camera</dt><dd><span class="dot ${dot(s.camera_state)}"></span>${esc(s.camera_state ?? "unknown")}</dd>
    <dt>Perception</dt><dd><span class="dot ${dot(s.perception_state)}"></span>${esc(s.perception_state ?? "unknown")}</dd>
    <dt>Session</dt><dd>${esc(s.session_id ?? "—")}</dd>
    <dt>Observations received</dt><dd>${esc(s.observation_count ?? "—")}</dd>
    <dt>Last observation</dt><dd>${esc(s.last_observation ?? "—")}</dd>
    <dt>Memory snapshot age</dt><dd>${s.snapshot_age_s == null ? "—" : esc(Number(s.snapshot_age_s).toFixed(1) + " s")}</dd>
    <dt>VLM</dt><dd><span class="dot ${dot(vlm.state)}"></span>${esc(vlm.state ?? "unknown")}${vlm.pending != null ? ` · ${esc(vlm.pending)} pending` : ""}</dd>`;
}

function renderObservations(r) {
  const el = $("#observations");
  const msg = notProvided(r, "recent observations");
  if (msg) { el.innerHTML = `<li style="display:block">${msg}</li>`; return; }
  const obs = (r.data && r.data.observations) || [];
  if (!obs.length) { el.innerHTML = `<li style="display:block"><p class="empty">No observations yet.</p></li>`; return; }
  el.innerHTML = obs.map((o) => {
    const loc = o.location && (o.location.text || (o.location.location_id && o.location.location_id !== "unknown" && o.location.location_id));
    const what = o.event_type ? o.event_type.replace(/_/g, " ") : o.provenance === "vlm_interpreted" ? "described by VLM" : "detected";
    return `<li>
      <time>${esc(fmtTime(o.t, o.time_basis))}</time>
      <div class="what"><strong>${esc(o.class || "object")}</strong>${o.track_id != null ? ` · track ${esc(o.track_id)}` : ""} · ${esc(what)}
        <div class="loc">${loc ? esc(loc) : `<span class="unknown">location unknown</span>`}${o.confidence != null ? ` · score ${esc(o.confidence)}` : ""}</div></div>
      <span class="id">${esc(o.msg_id)}</span></li>`;
  }).join("");
}

function renderMemory(r) {
  const el = $("#memory");
  const msg = notProvided(r, "the memory graph");
  if (msg) { el.innerHTML = msg; return; }
  const m = r.data || { objects: [], relations: [] };
  const objs = m.objects || [], rels = m.relations || [];
  if (!objs.length) { el.innerHTML = `<p class="empty">Memory has no objects yet.</p>`; return; }
  const W = 720, rowH = 54, H = Math.max(180, 40 + objs.length * rowH);
  const pos = {};
  objs.forEach((o, i) => { pos[o.object_key] = { x: 250, y: 34 + i * rowH }; });
  const edges = rels.filter((e) => pos[e.a] && pos[e.b]).map((e, i) => {
    const a = pos[e.a], b = pos[e.b], bend = 60 + 30 * (i % 3);
    const inferred = e.status !== "observed";
    const label = e.relation === "co_visible" ? `same frame ×${e.support ?? "?"}` : e.relation === "same_place" ? "same place (inferred)" : e.relation;
    const my = (a.y + b.y) / 2;
    return `<path d="M${a.x - 70} ${a.y} C ${a.x - 70 - bend} ${a.y}, ${b.x - 70 - bend} ${b.y}, ${b.x - 70} ${b.y}" fill="none"
      stroke="${inferred ? "#a78bfa" : "#2dd4bf"}" stroke-width="2" ${inferred ? 'stroke-dasharray="5 4"' : ""}/>
      <text x="${a.x - 80 - bend}" y="${my + 4}" fill="#9aa8bf" font-size="11" text-anchor="end">${esc(label)}</text>`;
  }).join("");
  const nodes = objs.map((o) => {
    const p = pos[o.object_key], l = o.location || {};
    const known = l.status && l.status !== "unknown";
    const where = known ? (l.location_id && l.location_id !== "unknown" ? l.location_id : `“${l.text}”`) : "location unknown";
    return `<g><rect x="${p.x - 70}" y="${p.y - 18}" width="140" height="36" rx="10" fill="#0f1727" stroke="#1f2b42"/>
      <text x="${p.x}" y="${p.y + 1}" fill="#e6edf7" font-size="13" text-anchor="middle">${esc(o.label)}</text>
      <text x="${p.x}" y="${p.y + 13}" fill="#9aa8bf" font-size="9" text-anchor="middle">${esc(o.object_key)}</text>
      <line x1="${p.x + 70}" y1="${p.y}" x2="${p.x + 110}" y2="${p.y}" stroke="#1f2b42"/>
      <text x="${p.x + 116}" y="${p.y + 4}" font-size="12" fill="${known ? "#e6edf7" : "#6b7a93"}" ${known ? "" : 'font-style="italic"'}>${esc(where.length > 52 ? where.slice(0, 50) + "…" : where)}</text></g>`;
  }).join("");
  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Objects in memory, their recorded locations and recorded relations">
    ${edges}${nodes}</svg>
    <div class="legend"><span class="lv">observed relation</span><span class="li">inferred relation</span></div>
    ${rels.length ? "" : `<p class="empty">No relations between objects are recorded.</p>`}`;
}

/* ---------------------------------------------------------------- wiring */
$("#ask-form").addEventListener("submit", (e) => { e.preventDefault(); const q = $("#question").value.trim(); if (q) ask(q); });
document.querySelectorAll(".chip").forEach((b) => b.addEventListener("click", () => { $("#question").value = b.textContent; ask(b.textContent); }));
$("#settings-btn").addEventListener("click", () => {
  const f = $("#settings"); f.hidden = !f.hidden; $("#settings-btn").setAttribute("aria-expanded", String(!f.hidden));
  $("#api-base").value = Api.base; if (!f.hidden) $("#api-base").focus();
});
$("#settings").addEventListener("submit", (e) => { e.preventDefault(); Api.setBase($("#api-base").value.trim()); connect(); });
$("#use-demo").addEventListener("click", () => { Api.setBase(""); connect(); });
setInterval(() => { if (Api.mode === "live") refreshPanels(); }, 5000);
connect();
