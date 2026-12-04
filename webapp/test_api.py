"""API smoke tests for the web backend. Phase 'nollm' makes NO VLM calls.
Usage: python webapp/test_api.py nollm
"""
import hashlib
import json
import sys
import time
import urllib.request
import urllib.error

BASE = "http://127.0.0.1:8765"


def call(method, path, body=None, headers=None):
    data = json.dumps(body).encode() if isinstance(body, (dict, list)) else body
    req = urllib.request.Request(BASE + path, data=data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (" -- " + str(detail) if detail else ""))
    return ok


def wait_done(sid, timeout=600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        _, st = call("GET", f"/api/session/{sid}/status")
        if st["status"] not in ("running", "paused", "stopping"):
            return st
        time.sleep(1.5)
    raise TimeoutError


def nollm():
    results = []
    s, m = call("GET", "/api/mode")
    results.append(check("mode lists mock/cached/real", s == 200 and m["modes"] == ["mock", "cached", "real"], m))
    s, mock = call("GET", "/api/mock/analysis")
    results.append(check("mock analysis still served", s == 200 and mock["source"] == "mock"))
    s, ss = call("GET", "/api/sessions")
    results.append(check("sessions listed", s == 200 and len(ss["sessions"]) >= 1, [x["filename"] + ":" + x["session_id"] for x in ss["sessions"]]))
    s, e = call("GET", "/api/session/ffffffffffffffff/status")
    results.append(check("unknown session -> 404", s == 404, e))
    s, e = call("GET", "/api/session/not-an-id/status")
    results.append(check("malformed session id -> 404", s == 404))
    sid = next(x["session_id"] for x in ss["sessions"] if x["duration"] > 30)  # testvideo.mp4 (38.7s)
    for bad in ({"mode": "bogus"}, {"mode": "cached", "max_frames": 999}, {"mode": "cached", "frames": [10**9]},
                {"mode": "cached", "interval_s": 0}):
        s, e = call("POST", f"/api/session/{sid}/start", bad)
        results.append(check(f"invalid start {bad} -> 400", s == 400, e))
    s, e = call("POST", f"/api/session/{sid}/search", {"q": ""})
    results.append(check("empty search -> 400", s == 400, e))
    s, st = call("POST", f"/api/session/{sid}/start", {"mode": "cached", "frames": [212, 450], "watchlist": ["black water bottle"]})
    results.append(check("cached start accepted (202)", s == 202, st["status"]))
    st = wait_done(sid)
    results.append(check("cached mode with empty cache makes 0 VLM calls", st["vlm_calls_this_run"] == 0 and st["vlm_calls_lifetime"] == st["vlm_calls_lifetime"], st))
    results.append(check("cached mode frames skipped, no errors", st["frames_done"] == 2 and not st["errors"], st["errors"]))
    s, a = call("GET", f"/api/session/{sid}/analysis")
    results.append(check("empty-cache analysis has no events/objects (nothing fabricated)", a["events"] == [] and a["data_source"] == "none", a["data_source"]))
    print("ALL PASS" if all(results) else "SOME FAILED")


def real1():
    """One real clip, minimum frames [212, 450]. Makes at most 4 VLM calls (only on first run)."""
    main_db = r"D:\EgocentricMemory\spatial_memory.db"
    h0 = hashlib.sha256(open(main_db, "rb").read()).hexdigest()
    _, ss = call("GET", "/api/sessions")
    sid = next(x["session_id"] for x in ss["sessions"] if x["duration"] > 30)
    body = {"mode": "real", "frames": [212, 450], "watchlist": ["black water bottle"]}
    s, st = call("POST", f"/api/session/{sid}/start", body)
    print("started", s, st["status"])
    st = wait_done(sid)
    print("run1 status:", {k: st[k] for k in ("status", "frames_done", "processed_t", "vlm_calls_this_run", "cache_hits_this_run", "vlm_calls_lifetime", "errors")})
    _, a = call("GET", f"/api/session/{sid}/analysis")
    print("data_source:", a["data_source"])
    for f in a["frames"]:
        print("FRAME", f["frame"], f["t"], f["reason"], f["status"], "general:", f["general_source"], "targeted:", f["targeted_sources"])
        for o in f["observations"]:
            print("   general obs:", o)
        for c in f["targeted_checks"]:
            print("   targeted:", c)
    for e in a["events"]:
        print("EVENT", e["t"], e["type"], e.get("object"), e.get("location") or e.get("from"), e["evidence"], e["source"], "resolves" if e.get("resolves_movement") else "")
    print("GRAPH nodes:", [(n["id"], n["type"], n["label"], n["t"]) for n in a["graph"]["nodes"]])
    print("GRAPH edges:", [(e["source_id"], e["relation"], e["target_id"]) for e in a["graph"]["edges"]])
    res = [check("run finished without errors", st["status"] == "done" and not st["errors"])]
    res.append(check("at most 4 new VLM calls on first real run", st["vlm_calls_this_run"] <= 4, st["vlm_calls_this_run"]))
    obs = [e for e in a["events"] if e["type"] == "observation"]
    res.append(check("real observations saved and in graph", len(obs) > 0 and any(n["type"] == "OBSERVATION" for n in a["graph"]["nodes"]), len(obs)))
    res.append(check("event timestamps are video-relative frame times", all(abs(e["t"] - 7.071) < 0.01 or abs(e["t"] - 15.011) < 0.01 for e in obs), sorted({e["t"] for e in obs})))
    counts1 = (len(a["events"]), len(a["graph"]["nodes"]), len(a["graph"]["edges"]))
    # search via recall.py
    for q in ("Where was the black water bottle last seen?", "Where was the black water bottle previously seen?", "Was the black water bottle moved?"):
        s, r = call("POST", f"/api/session/{sid}/search", {"q": q, "t": 20})
        print("SEARCH", q, "->", r.get("status"), r.get("headline"), r.get("details"))
    # rerun from cache: no duplicates, 0 new calls
    s, st2 = call("POST", f"/api/session/{sid}/start", {"mode": "cached", "frames": [212, 450], "watchlist": ["black water bottle"]})
    st2 = wait_done(sid)
    _, a2 = call("GET", f"/api/session/{sid}/analysis")
    counts2 = (len(a2["events"]), len(a2["graph"]["nodes"]), len(a2["graph"]["edges"]))
    res.append(check("rerun (cached) makes 0 new VLM calls", st2["vlm_calls_this_run"] == 0 and st2["cache_hits_this_run"] > 0, st2["cache_hits_this_run"]))
    res.append(check("rerun produced no duplicate events/nodes/edges", counts1 == counts2, (counts1, counts2)))
    res.append(check("rerun data is labelled cached", a2["data_source"] == "cached", a2["data_source"]))
    h1 = hashlib.sha256(open(main_db, "rb").read()).hexdigest()
    res.append(check("original spatial_memory.db unchanged", h0 == h1, h1))
    print("ALL PASS" if all(res) else "SOME FAILED")


if __name__ == "__main__":
    {"nollm": nollm, "real1": real1}[sys.argv[1]]()
