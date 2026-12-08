/* API adapter. The backend is NOT assumed to exist: on load the page probes it and falls back to a clearly
   labelled demo mode. Base URL: ?api=<url>, the API button, or localStorage("smaApiBase").

   Proposed contract (see frontend/README.md). /query returns memory.qa.Answer.to_dict() unchanged:
     POST {base}/query          {"question": str, "session_id": str|null} -> Answer.to_dict()
     GET  {base}/status         -> perception/session status (optional)
     GET  {base}/observations   -> {"observations": [...]} (optional)
     GET  {base}/memory         -> {"objects": [...], "relations": [...]} (optional)
*/
const Api = (() => {
  const params = new URLSearchParams(location.search);
  let base = params.get("api") || localStorage.getItem("smaApiBase") || "";
  let mode = "unknown"; // live | demo | offline

  async function get(path, timeoutMs = 2500) {
    const ctl = new AbortController();
    const timer = setTimeout(() => ctl.abort(), timeoutMs);
    try {
      const r = await fetch(base.replace(/\/$/, "") + path, { signal: ctl.signal });
      if (r.status === 404) return { missing: true };
      if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
      return { data: await r.json() };
    } finally { clearTimeout(timer); }
  }

  return {
    get base() { return base; },
    get mode() { return mode; },
    setBase(url) { base = url || ""; if (base) localStorage.setItem("smaApiBase", base); else localStorage.removeItem("smaApiBase"); },
    useDemo() { mode = "demo"; },

    /** Probe the backend: live only if POST /query exists (OPTIONS/GET health may not). */
    async connect() {
      if (!base) { mode = "demo"; return mode; }
      try {
        const r = await fetch(base.replace(/\/$/, "") + "/query", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ question: "__ping__", session_id: null }),
          signal: AbortSignal.timeout ? AbortSignal.timeout(2500) : undefined,
        });
        mode = r.status === 404 ? "offline" : "live";
      } catch { mode = "offline"; }
      return mode;
    },

    async query(question, sessionId = null) {
      if (mode === "demo") return DemoData.answer(question);
      const r = await fetch(base.replace(/\/$/, "") + "/query", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, session_id: sessionId }),
      });
      if (!r.ok) throw new Error(`The backend answered HTTP ${r.status}.`);
      const body = await r.json();
      return body && body.answer && body.answer.claims ? body.answer : body; // tolerate {answer: ...}
    },

    async status() { return mode === "demo" ? { data: DemoData.status } : get("/status"); },
    async observations() { return mode === "demo" ? { data: { observations: DemoData.observations } } : get("/observations?limit=50"); },
    async memory() { return mode === "demo" ? { data: DemoData.memory } : get("/memory"); },
  };
})();
