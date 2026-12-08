/* DEMONSTRATION DATA ONLY. Hand-written samples shaped like memory.qa.Answer.to_dict() and the proposed
   /status, /observations and /memory responses. Never shown as live: the page labels demo mode everywhere. */
const DemoData = (() => {
  const SID = "demo-session (sample data)";
  const ev = (msg_id, t, kind, provenance, extra = {}) => ({ kind, session_id: SID, msg_id, t, time_basis: "video_t_s",
    provenance, node: `${kind === "event" ? "evt" : "sig"}:${SID}:${msg_id}`, ...extra });
  const cav = (code, text) => ({ code, text, subjects: [] });
  const NOTNOW = cav("last_observed_not_current", "This is the last recorded observation, not confirmation of where it is now.");
  const ABS = cav("absence_not_proof", "Not having a record does not mean it is not there; the camera can miss objects.");

  const answers = {
    keys: {
      status: "no_record", frame: { category: "object_location" },
      claims: [{ text: "I have no record of your keys.", kind: "no_record", evidence: [], subjects: [], times: [],
                 support_flags: ["absence_not_proof"], detail: {} }],
      caveats: [ABS], clarification: null,
    },
    desk: {
      status: "qualified", frame: { category: "scene_at_place" },
      claims: [
        { text: "At 11.0 s into the recording, the vision-language model recorded the location of a book (obj:25#1) as 'on top of another book on the desk'.",
          kind: "vlm_reported", subjects: ["obj:25#1"], times: [11.0], support_flags: [],
          evidence: [ev("obs-000071", 11.0, "location_claim", "vlm_interpreted", { detail: { class: "book", location_text: "on top of another book on the desk" } })],
          detail: { location_text: "on top of another book on the desk", relation: "ON" } },
        { text: "At 24.7 s into the recording, the vision-language model recorded the location of a book (obj:199#1) as 'on the desk, next to an open laptop'.",
          kind: "vlm_reported", subjects: ["obj:199#1"], times: [24.7], support_flags: [],
          evidence: [ev("obs-000168", 24.7, "location_claim", "vlm_interpreted", { detail: { class: "book", location_text: "on the desk, next to an open laptop" } })],
          detail: { location_text: "on the desk, next to an open laptop", relation: "ON" } },
      ],
      caveats: [NOTNOW, cav("location_vlm_text_only", "The location is the vision-language model's description, not a measured position.")],
      clarification: null,
    },
    bottle: {
      status: "qualified", frame: { category: "object_location" },
      claims: [
        { text: "I last saw your bottle at 18.2 s into the recording.", kind: "observed", subjects: ["obj:42#1"], times: [18.2],
          support_flags: [], evidence: [ev("obs-000119", 18.2, "detection", "observed", { detail: { class: "bottle", confidence: 0.71, confidence_kind: "detector_score" } })],
          detail: { confidence: 0.71, confidence_kind: "detector_score" } },
        { text: "At 18.2 s into the recording, the vision-language model described where it was as 'on the grey shelf'.",
          kind: "vlm_reported", subjects: ["obj:42#1"], times: [18.2], support_flags: [],
          evidence: [ev("obs-000124", 18.2, "location_claim", "vlm_interpreted", { detail: { class: "bottle", location_text: "on the grey shelf" } })],
          detail: { location_text: "on the grey shelf", location_status: "vlm_text_only" } },
        { text: "Perception reported that it left the camera view at 18.2 s into the recording.", kind: "perception_reported",
          subjects: ["obj:42#1"], times: [18.2], support_flags: [],
          evidence: [ev("ev-000021", 18.2, "event", "perception_event", { detail: { event_type: "object_disappeared" } })], detail: {} },
      ],
      caveats: [NOTNOW, cav("reported_disappeared", "Leaving the camera view is not proof that it was taken away."),
                cav("location_vlm_text_only", "The location is the vision-language model's description, not a measured position.")],
      clarification: null,
    },
    bag: {
      status: "qualified", frame: { category: "temporal_order" },
      claims: [
        { text: "I saw your backpack from 3.4 to 6.1 s into the recording.", kind: "observed", subjects: ["obj:7#1"], times: [3.4, 6.1],
          support_flags: [], evidence: [ev("obs-000012", 3.4, "detection", "observed"), ev("obs-000030", 6.1, "detection", "observed")], detail: {} },
        { text: "I saw your cell phone from 9.8 to 12.0 s into the recording.", kind: "observed", subjects: ["obj:31#1"], times: [9.8, 12.0],
          support_flags: [], evidence: [ev("obs-000052", 9.8, "detection", "observed"), ev("obs-000066", 12.0, "detection", "observed")], detail: {} },
        { text: "I first saw your backpack before your cell phone; the last sighting of the backpack was before the first sighting of the cell phone.",
          kind: "derived", subjects: ["obj:7#1", "obj:31#1"], times: [], support_flags: [],
          evidence: [ev("obs-000012", 3.4, "detection", "observed"), ev("obs-000030", 6.1, "detection", "observed")], detail: {} },
      ],
      caveats: [], clarification: null,
    },
  };

  function answer(question) {
    const q = question.toLowerCase();
    const key = /\bkeys?\b/.test(q) ? "keys" : /\bdesk\b/.test(q) ? "desk" : /\bbottle\b/.test(q) ? "bottle"
      : /\b(bag|backpack)\b/.test(q) ? "bag" : null;
    const a = key ? answers[key] : {
      status: "unsupported", frame: { category: "unsupported" }, claims: [], caveats: [],
      clarification: "Demo mode only answers the four example questions. Connect a backend for real answers.",
    };
    const text = [...a.claims.map((c) => c.text), ...a.caveats.map((c) => c.text), a.clarification].filter(Boolean).join(" ");
    return new Promise((res) => setTimeout(() => res({ question, ...a, text, results: [], problems: [], demo: true }), 350));
  }

  return {
    answer,
    status: { camera_state: "demo", perception_state: "demo", session_id: SID, observation_count: 236,
      last_observation: "35.3 s into the recording", snapshot_age_s: null, vlm: { state: "demo", pending: 0 } },
    observations: [
      { msg_id: "obs-000201", t: 35.3, time_basis: "video_t_s", class: "laptop", track_id: 262, provenance: "observed", confidence: 0.58, location: null },
      { msg_id: "ev-000029", t: 24.7, time_basis: "video_t_s", class: "book", track_id: 199, provenance: "perception_event", event_type: "object_disappeared", location: null },
      { msg_id: "obs-000168", t: 24.7, time_basis: "video_t_s", class: "book", track_id: 199, provenance: "vlm_interpreted", location: { text: "on the desk, next to an open laptop", relation: "ON" } },
      { msg_id: "ev-000021", t: 18.2, time_basis: "video_t_s", class: "bottle", track_id: 42, provenance: "perception_event", event_type: "object_disappeared", location: null },
      { msg_id: "obs-000124", t: 18.2, time_basis: "video_t_s", class: "bottle", track_id: 42, provenance: "vlm_interpreted", location: { text: "on the grey shelf", relation: "ON" } },
      { msg_id: "obs-000071", t: 11.0, time_basis: "video_t_s", class: "book", track_id: 25, provenance: "vlm_interpreted", location: { text: "on top of another book on the desk", relation: "ON" } },
      { msg_id: "obs-000052", t: 9.8, time_basis: "video_t_s", class: "cell phone", track_id: 31, provenance: "observed", confidence: 0.44, location: null },
      { msg_id: "obs-000012", t: 3.4, time_basis: "video_t_s", class: "backpack", track_id: 7, provenance: "observed", confidence: 0.63, location: null },
    ],
    memory: {
      objects: [
        { object_key: "obj:199#1", label: "book", location: { status: "vlm_text_only", text: "on the desk, next to an open laptop" } },
        { object_key: "obj:200#1", label: "notebook", location: { status: "unknown" } },
        { object_key: "obj:168#1", label: "notebook", location: { status: "unknown" } },
        { object_key: "obj:42#1", label: "bottle", location: { status: "vlm_text_only", text: "on the grey shelf" } },
        { object_key: "obj:262#1", label: "laptop", location: { status: "unknown" } },
        { object_key: "obj:7#1", label: "backpack", location: { status: "unknown" } },
      ],
      relations: [
        { relation: "co_visible", status: "observed", a: "obj:199#1", b: "obj:200#1", support: 13 },
        { relation: "co_visible", status: "observed", a: "obj:199#1", b: "obj:168#1", support: 7 },
      ],
    },
  };
})();
