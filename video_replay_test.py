"""
Reproducible video replay harness for the event-triggered VLM + GraphRAG pipeline.

Stages (run in order):
  python video_replay_test.py trigger   -> replay ALL frames through EventTriggerStateMachine (no VLM)
  python video_replay_test.py vlm       -> run the REAL VLM on a few selected frames, cache raw results
  python video_replay_test.py pipeline  -> run EventMemoryPipeline variants on a TEMPORARY database
                                           and write video_test_results.txt / video_memory_output.txt

The main spatial_memory.db is never opened for writing; its SHA-256 is checked before/after.
"""
import hashlib
import io
import json
import os
import sqlite3
import sys
import time
from contextlib import redirect_stdout

import cv2

import event_detector
import graph_memory
import recall

VIDEO_PATH = os.path.abspath("testvideo.mp4")
MAIN_DB = os.path.abspath("spatial_memory.db")
FRAMES_DIR = os.path.abspath("video_test_frames")
# Optional cache version tag (python video_replay_test.py vlm v2) keeps experiments
# separate from the original vlm_cache.json.
_CACHE_TAG = sys.argv[2] if len(sys.argv) > 2 else ""
CACHE_PATH = os.path.join(
    FRAMES_DIR, f"vlm_cache_{_CACHE_TAG}.json" if _CACHE_TAG else "vlm_cache.json"
)
TRIGGER_LOG_PATH = os.path.join(FRAMES_DIR, "trigger_replay.json")
TEMP_DB = os.path.abspath("temp_video_test.db")

# Frames chosen by manual inspection of the video (see contact sheets):
SELECTED_FRAMES = [
    (212, "initial: bottle standing on the table [state-machine trigger frame]"),
    (330, "movement: person holding bottle, table still partly in view"),
    (450, "final: bottle on the grey shelf unit"),
    (712, "later table view: bottle not on table [state-machine trigger frame]"),
]

# Trigger-state-machine settings (same defaults as event_detector.py).
CHANGE_THRESHOLD = event_detector.DEFAULT_CHANGE_THRESHOLD
SETTLE_THRESHOLD = event_detector.DEFAULT_SETTLE_THRESHOLD
SETTLE_SECONDS = event_detector.DEFAULT_SETTLE_SECONDS
COOLDOWN_SECONDS = event_detector.DEFAULT_COOLDOWN_SECONDS


def sha256_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def frame_path(idx):
    return os.path.join(FRAMES_DIR, f"frame_{idx:04d}.jpg")


def read_frame(idx):
    cap = cv2.VideoCapture(VIDEO_PATH)
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Could not read frame {idx}")
    return frame


# ---------------------------------------------------------------- stage: trigger
def stage_trigger():
    os.makedirs(FRAMES_DIR, exist_ok=True)
    cap = cv2.VideoCapture(VIDEO_PATH)
    fps = cap.get(cv2.CAP_PROP_FPS)
    sm = event_detector.EventTriggerStateMachine(
        change_threshold=CHANGE_THRESHOLD,
        settle_threshold=SETTLE_THRESHOLD,
        settle_seconds=SETTLE_SECONDS,
        cooldown_seconds=COOLDOWN_SECONDS,
    )
    triggers, motion_starts, idx = [], [], 0
    prev_state = sm.state
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = idx / fps
        with redirect_stdout(io.StringIO()):
            dec = sm.update(frame, current_time=t)
        if prev_state == "MONITORING" and dec["state"] == "MOTION_ACTIVE":
            motion_starts.append({"frame": idx, "t": round(t, 2)})
        prev_state = dec["state"]
        if dec["should_trigger"]:
            triggers.append({
                "frame": idx, "t": round(t, 2), "reason": dec["trigger_reason"],
                "peak_change": round(dec["peak_change_score"], 2),
            })
        idx += 1
    cap.release()
    out = {"total_frames": idx, "fps": fps, "motion_starts": motion_starts, "triggers": triggers}
    with open(TRIGGER_LOG_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


# ---------------------------------------------------------------- stage: vlm
def stage_vlm():
    from vlm_to_memory import analyze_image
    os.makedirs(FRAMES_DIR, exist_ok=True)
    cache = {}
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH) as f:
            cache = json.load(f)
    for idx, label in SELECTED_FRAMES:
        key = str(idx)
        if key in cache and cache[key].get("status") == "ok":
            print(f"frame {idx}: cached")
            continue
        cv2.imwrite(frame_path(idx), read_frame(idx))
        t0 = time.perf_counter()
        buf = io.StringIO()
        try:
            with redirect_stdout(buf):
                result = analyze_image(frame_path(idx))
            cache[key] = {"status": "ok", "label": label, "result": result,
                          "seconds": round(time.perf_counter() - t0, 2),
                          "raw_log": buf.getvalue()}
        except Exception as error:  # recorded, never silently corrected
            cache[key] = {"status": "error", "label": label, "error": repr(error),
                          "seconds": round(time.perf_counter() - t0, 2),
                          "raw_log": buf.getvalue()}
        with open(CACHE_PATH, "w") as f:
            json.dump(cache, f, indent=2)
        print(f"frame {idx}: {cache[key]['status']} in {cache[key]['seconds']}s")


# ---------------------------------------------------------------- stage: pipeline
class Checks:
    def __init__(self):
        self.rows = []

    def add(self, name, passed, detail=""):
        self.rows.append((name, bool(passed), detail))

    def lines(self):
        return [f"[{'PASS' if p else 'FAIL'}] {n}" + (f" -- {d}" if d else "") for n, p, d in self.rows]


def make_pipeline(db, continuity, analyze_fn):
    return event_detector.EventMemoryPipeline(
        db_path=db,
        monitored_location="on the table" if continuity else None,
        scene_continuity=continuity,
        snapshot_path=None,
        analyze_fn=analyze_fn,
    )


def run_sequence(db, continuity, analyze_by_frame, frames, fps, log):
    """Feed frames (chronological) through EventMemoryPipeline using analyze_by_frame."""
    current = {"idx": None}
    pipe = make_pipeline(db, continuity, lambda _p: analyze_by_frame(current["idx"]))
    outcomes = []
    for idx in frames:
        current["idx"] = idx
        buf = io.StringIO()
        with redirect_stdout(buf):
            res = pipe.process_triggered_snapshot(
                frame=None, trigger_reason="video_replay_selected_frame",
                change_score=0.0, timestamp=f"video_t={idx / fps:.1f}s",
            )
        log.append(f"--- frame {idx} (t={idx / fps:.1f}s) pipeline log ---")
        log.extend(buf.getvalue().strip().splitlines())
        outcomes.append((idx, res))
    return pipe, outcomes


def dump_graph(db):
    conn = sqlite3.connect(db)
    conn.row_factory = sqlite3.Row
    lines = ["NODES:"]
    for r in conn.execute("SELECT node_id,node_type,label,timestamp,confidence,evidence_type,source_record_id FROM graph_nodes ORDER BY rowid"):
        lines.append("  " + " | ".join(str(r[k]) for k in r.keys()))
    lines.append("EDGES:")
    for r in conn.execute("SELECT source_id,relation,target_id FROM graph_edges ORDER BY id"):
        lines.append(f"  {r['source_id']} -[{r['relation']}]-> {r['target_id']}")
    lines.append("FLAT TABLE observations:")
    for r in conn.execute("SELECT id,object_name,location,description,evidence_type FROM observations ORDER BY id"):
        lines.append("  " + " | ".join(str(r[k]) for k in r.keys()))
    conn.close()
    return lines


def recall_text(db, query):
    buf = io.StringIO()
    with redirect_stdout(buf):
        res = recall.recall_object(query, db_path=db)
    return res, buf.getvalue()


def stage_pipeline():
    main_hash_before = sha256_file(MAIN_DB)
    with open(CACHE_PATH) as f:
        cache = json.load(f)
    with open(TRIGGER_LOG_PATH) as f:
        trig = json.load(f)
    fps = trig["fps"]
    frames = [i for i, _ in SELECTED_FRAMES]

    def real_vlm(idx):
        entry = cache[str(idx)]
        if entry["status"] != "ok":
            raise RuntimeError(f"Real VLM failed on frame {idx}: {entry['error']}")
        return entry["result"]

    checks = Checks()
    res_lines, mem_lines = [], []

    res_lines += ["VIDEO TEST RESULTS", "=" * 70,
                  f"Video: {VIDEO_PATH}",
                  f"Frames: {trig['total_frames']} @ {fps:.2f} fps",
                  f"Trigger settings: change={CHANGE_THRESHOLD}, settle={SETTLE_THRESHOLD}, "
                  f"settle_seconds={SETTLE_SECONDS}, cooldown={COOLDOWN_SECONDS}",
                  "", "STAGE 1: full-video replay through EventTriggerStateMachine (no VLM)",
                  f"  motion starts detected: {len(trig['motion_starts'])} -> {trig['motion_starts']}",
                  f"  settled triggers: {len(trig['triggers'])} -> {trig['triggers']}",
                  "  NOTE: handheld, panning camera -> scene change is camera motion, not only object motion.",
                  "", "STAGE 2: REAL qwen2.5vl:3b detections on selected frames (cached raw results)"]
    for idx, label in SELECTED_FRAMES:
        e = cache[str(idx)]
        res_lines.append(f"  frame {idx} (t={idx / fps:.1f}s) [{label}] status={e['status']} vlm_seconds={e['seconds']}")
        if e["status"] == "ok":
            for o in e["result"]["observations"]:
                res_lines.append(f"      - {o['object_name']} | {o['location']} | {o['description']}")
            if not e["result"]["observations"]:
                res_lines.append("      (no validated observations)")
        else:
            res_lines.append(f"      ERROR: {e['error']}")
    vlm_calls = len(SELECTED_FRAMES)
    checks.add("VLM not run on every frame", vlm_calls < trig["total_frames"] / 100,
               f"{vlm_calls} VLM calls for {trig['total_frames']} frames")

    def bottle_obs(idx):
        e = cache[str(idx)]
        if e["status"] != "ok":
            return []
        return [o for o in e["result"]["observations"] if "bottle" in o["object_name"].lower()]

    bottle_f212, bottle_f450 = bottle_obs(212), bottle_obs(450)
    bottle_f330, bottle_f712 = bottle_obs(330), bottle_obs(712)
    checks.add("Real VLM detected a bottle in initial frame f212", bool(bottle_f212),
               str([o["object_name"] for o in bottle_f212]))
    checks.add("Real VLM detected a bottle in final shelf frame f450", bool(bottle_f450),
               str([o["object_name"] for o in bottle_f450]))
    checks.add("Real VLM reported NO bottle in later table frame f712", not bottle_f712,
               str([o["object_name"] for o in bottle_f712]))

    # ---- Variant A: MAIN test, no continuity assumption
    for p in (TEMP_DB,):
        if os.path.exists(p):
            os.remove(p)
    logA = []
    pipeA, outA = run_sequence(TEMP_DB, False, real_vlm, frames, fps, logA)
    res_lines += ["", "VARIANT A (MAIN): real VLM output, scene_continuity=False"] + ["  " + l for l in logA]
    checks.add("A: no disappearance inference without continuity",
               all(r["status"] != "ok" or (not r["disappearance_checked"] and not r["missing_events"]) for _, r in outA))
    checks.add("A: VLM calls equal selected frames", pipeA.vlm_call_count == vlm_calls, f"{pipeA.vlm_call_count} calls")
    gA = dump_graph(TEMP_DB)
    ra, ta = recall_text(TEMP_DB, "black water bottle")
    rb, tb = recall_text(TEMP_DB, "bottle")
    mem_lines += ["VARIANT A (MAIN, real VLM, scene_continuity=False) -- graph memory", "=" * 70] + gA
    mem_lines += ["", "QUERY: 'Where was the black water bottle last observed?' -> recall_object('black water bottle')", ta,
                  "QUERY: recall_object('bottle')", tb]
    a_locs = []
    if isinstance(ra, dict) and ra.get("status") == "ok":
        a_locs = [h["location"] for h in ra["history"]]
    checks.add("A: recall resolved 'black water bottle' to one object",
               isinstance(ra, dict) and ra.get("status") == "ok",
               (ra or {}).get("status", "none") if isinstance(ra, dict) else "none")
    # before/after: does real VLM history show table then shelf?
    before_after = ("table" in " ".join(a_locs).lower() and "shelf" in " ".join(a_locs).lower())
    checks.add("A: REAL VLM history shows table -> shelf (before/after)", before_after, f"locations in history: {a_locs}")

    # ---- Variant B: EXPERIMENTAL, continuity enabled, real VLM output
    if os.path.exists(TEMP_DB):
        os.remove(TEMP_DB)
    logB = []
    pipeB, outB = run_sequence(TEMP_DB, True, real_vlm, frames, fps, logB)
    res_lines += ["", "VARIANT B (EXPERIMENTAL): real VLM output, scene_continuity=True, monitored='on the table'",
                  "  (continuity is an ASSUMPTION: handheld camera does not hold a fixed view)"] + ["  " + l for l in logB]
    flagged_B = [e for _, r in outB for e in r.get("missing_events", [])]
    res_lines.append(f"  suspected-movement events created: {[e['object_name'] for e in flagged_B]}")
    gB = dump_graph(TEMP_DB)
    rbB, tbB = recall_text(TEMP_DB, "black water bottle")
    mem_lines += ["", "VARIANT B (EXPERIMENTAL, real VLM, scene_continuity=True) -- graph memory", "=" * 70] + gB
    mem_lines += ["", "QUERY: recall_object('black water bottle')", tbB]
    res_lines.append("  (Variant B is informational; no pass/fail assumed because it depends on VLM naming/locations.)")

    # ---- Variant C: deterministic graph logic with controlled observations
    if os.path.exists(TEMP_DB):
        os.remove(TEMP_DB)
    controlled = {
        212: {"observations": [
            {"object_name": "black water bottle", "location": "on the table", "description": "controlled: black bottle on table"},
            {"object_name": "blue notebook", "location": "on the table", "description": "controlled: notebook"}]},
        330: {"observations": [
            {"object_name": "blue notebook", "location": "on the table", "description": "controlled: notebook, bottle gone"}]},
        450: {"observations": [
            {"object_name": "black water bottle", "location": "on the shelf", "description": "controlled: black bottle on shelf"}]},
        712: {"observations": [
            {"object_name": "blue notebook", "location": "on the table", "description": "controlled: notebook"}]},
    }
    logC = []
    pipeC, outC = run_sequence(TEMP_DB, True, lambda i: controlled[i], frames, fps, logC)
    res_lines += ["", "VARIANT C (DETERMINISTIC GRAPH-LOGIC TEST, NOT VLM RESULTS): controlled observations, continuity=True"] \
        + ["  " + l for l in logC]
    flagged_C = [e for _, r in outC for e in r.get("missing_events", [])]
    checks.add("C (controlled): suspected movement created for bottle when missing from valid repeat table snapshot",
               len(flagged_C) == 1 and flagged_C[0]["object_id"] == "obj:black_water_bottle", str(flagged_C))
    rc, tc = recall_text(TEMP_DB, "black water bottle")
    mem_lines += ["", "VARIANT C (DETERMINISTIC controlled observations, NOT VLM) -- graph memory", "=" * 70] + dump_graph(TEMP_DB)
    mem_lines += ["", "QUERY: recall_object('black water bottle')", tc]
    ok_c = isinstance(rc, dict) and rc.get("status") == "ok"
    hist = rc["history"] if ok_c else []
    checks.add("C (controlled): initial table observation preserved", ok_c and len(hist) >= 1 and hist[0]["location"] == "on the table")
    checks.add("C (controlled): later shelf observation linked to movement event via RESULTED_IN",
               ok_c and len(hist) == 2 and hist[0]["movement_events"]
               and hist[0]["movement_events"][0]["resulted_in_observation_id"] == hist[1]["observation_id"])
    checks.add("C (controlled): last observed location is the shelf; no longer uncertain",
               ok_c and rc["last_observed_location"] == "on the shelf" and rc["freshness_tier"] != "uncertain")
    # disappearance with failed VLM must not flag
    if os.path.exists(TEMP_DB):
        os.remove(TEMP_DB)
    seq = {212: controlled[212], 330: None}
    def flaky(i):
        if seq[i] is None:
            raise TimeoutError("simulated VLM timeout")
        return seq[i]
    pipeD, outD = run_sequence(TEMP_DB, True, flaky, [212, 330], fps, [])
    checks.add("C (controlled): VLM timeout does not mark bottle missing",
               all(not r["missing_events"] for _, r in outD) and outD[1][1]["status"] == "vlm_error")

    if os.path.exists(TEMP_DB):
        os.remove(TEMP_DB)
    main_hash_after = sha256_file(MAIN_DB)
    checks.add("Main spatial_memory.db SHA-256 unchanged", main_hash_before == main_hash_after,
               f"{main_hash_before} -> {main_hash_after}")

    res_lines += ["", "PASS/FAIL SUMMARY", "-" * 70] + checks.lines()
    n_fail = sum(1 for _, p, _ in checks.rows if not p)
    res_lines.append(f"TOTAL: {len(checks.rows) - n_fail} passed, {n_fail} failed")
    with open("video_test_results.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(res_lines) + "\n")
    with open("video_memory_output.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(mem_lines) + "\n")
    print("\n".join(checks.lines()))
    print(f"TOTAL: {len(checks.rows) - n_fail} passed, {n_fail} failed")


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    {"trigger": stage_trigger, "vlm": stage_vlm, "pipeline": stage_pipeline}.get(
        stage, lambda: print(__doc__))()

