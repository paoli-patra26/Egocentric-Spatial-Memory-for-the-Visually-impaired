"""
Reproducible end-to-end demonstration of Event-Triggered VLM + Dynamic GraphRAG
spatial memory on D:\\EgocentricMemory\\testvideo.mp4.

Clearly separates:
  1. Live/full-video EventTriggerStateMachine replay (1161 frames -> 2 settled triggers
     at frame 212 and frame 712; camera is handheld and panning, so scene_continuity=False).
  2. Manual 4-frame replay (frames 212, 330, 450, 712) through EventMemoryPipeline +
     analyze_image_with_watchlist(watchlist=["black water bottle"]), reusing recorded
     real qwen2.5vl:3b responses from existing caches without modifying spatial_memory.db.

Run:
  .\\.venv\\Scripts\\python.exe final_video_demo.py
"""
import hashlib
import io
import json
import os
import sqlite3
from contextlib import redirect_stdout

import event_detector
import graph_memory
import memory_db
import recall
from vlm_to_memory import (
    DEFAULT_WATCHLIST,
    analyze_image_with_watchlist,
    validate_targeted_verification,
    verify_object_in_image,
)

VIDEO_PATH = os.path.abspath("testvideo.mp4")
MAIN_DB = os.path.abspath("spatial_memory.db")
TEMP_DB = os.path.abspath("temp_final_demo.db")
RESULTS_TXT = os.path.abspath("final_video_demo_results.txt")

FRAMES_DIR = os.path.abspath("video_test_frames")
GENERAL_CACHE_PATH = os.path.join(FRAMES_DIR, "vlm_cache_v2.json")
TARGETED_CACHE_PATH = os.path.join(FRAMES_DIR, "targeted_bottle_cache.json")
TARGETED_330_CACHE_PATH = os.path.join(FRAMES_DIR, "targeted_bottle_330_cache.json")
TRIGGER_LOG_PATH = os.path.join(FRAMES_DIR, "trigger_replay.json")

# Fixed base ISO timestamps corresponding to the video timeline (7.1s, 11.0s, 15.0s, 23.8s)
# so freshness/age calculations and idempotency checks are deterministic and reproducible.
DEMO_FRAMES = [
    (
        212,
        "2026-10-29T18:00:07+05:30",
        "frame 212 (7.1s) [state-machine trigger]: bottle resting on wooden table",
    ),
    (
        330,
        "2026-10-29T18:00:11+05:30",
        "frame 330 (11.0s) [manual mid-movement selection]: bottle held/carried by person",
    ),
    (
        450,
        "2026-10-29T18:00:15+05:30",
        "frame 450 (15.0s) [manual post-placement selection]: bottle on grey shelving unit",
    ),
    (
        712,
        "2026-10-29T18:00:24+05:30",
        "frame 712 (23.8s) [state-machine trigger]: wooden table visible without bottle",
    ),
]
REFERENCE_QUERY_TIME = "2026-10-29T18:00:30+05:30"


def sha256_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def frame_image_path(idx):
    return os.path.join(FRAMES_DIR, f"frame_{idx:04d}.jpg")


class CachedVLMProvider:
    """
    Serves recorded real qwen2.5vl:3b responses from existing cache files and tracks
    whether any live Ollama calls were made.
    """

    def __init__(self):
        with open(GENERAL_CACHE_PATH, encoding="utf-8") as f:
            self.general_cache = json.load(f)
        with open(TARGETED_CACHE_PATH, encoding="utf-8") as f:
            self.targeted_cache = json.load(f)
        self.targeted_330 = None
        if os.path.exists(TARGETED_330_CACHE_PATH):
            with open(TARGETED_330_CACHE_PATH, encoding="utf-8") as f:
                self.targeted_330 = json.load(f)

        self.live_vlm_calls = 0
        self.cached_vlm_Lookups = 0
        self.rejected_cached_responses = []

    def general_analyze(self, image_path):
        frame_idx = self._extract_frame_idx(image_path)
        key = str(frame_idx)
        if key in self.general_cache and self.general_cache[key].get("status") == "ok":
            self.cached_vlm_Lookups += 1
            return self.general_cache[key]["result"]
        raise RuntimeError(f"No cached general VLM response for frame {frame_idx}")

    def targeted_verify(self, image_path, object_name):
        frame_idx = self._extract_frame_idx(image_path)

        # Check targeted_bottle_cache.json runs for frames 212, 450, 712.
        matching_runs = [
            r for r in self.targeted_cache.get("runs", [])
            if r.get("frame") == frame_idx
            and "Test B" in r.get("test_label", "")
            and r.get("status") == "ok"
        ]
        for run in matching_runs:
            validated = validate_targeted_verification(run.get("parsed"), object_name)
            if validated.get("valid"):
                self.cached_vlm_Lookups += 1
                validated["cache_source"] = f"targeted_bottle_cache.json:{run['id']}"
                return validated
            self.rejected_cached_responses.append({
                "frame": frame_idx,
                "run_id": run.get("id"),
                "reason": validated.get("reason"),
            })

        # Check frame 330 targeted cache file.
        if frame_idx == 330 and isinstance(self.targeted_330, dict):
            if self.targeted_330.get("valid"):
                self.cached_vlm_Lookups += 1
                out = dict(self.targeted_330)
                out["cache_source"] = "targeted_bottle_330_cache.json"
                return out

        # Fallback to live inference only if not cached.
        self.live_vlm_calls += 1
        live_res = verify_object_in_image(image_path, object_name)
        live_res["cache_source"] = "live_ollama_inference"
        return live_res

    @staticmethod
    def _extract_frame_idx(image_path):
        base = os.path.basename(image_path)
        digits = "".join(ch for ch in base if ch.isdigit())
        return int(digits)


def dump_database_state(db_path):
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    lines = []

    lines.append("FLAT TABLE (observations):")
    for r in conn.execute(
        "SELECT id, object_name, location, description, observed_at, confidence, evidence_type "
        "FROM observations ORDER BY id ASC"
    ):
        lines.append(
            f"  id={r['id']} | {r['object_name']} | loc='{r['location']}' | "
            f"t={r['observed_at']} | conf={r['confidence']} | evidence={r['evidence_type']}"
        )

    lines.append("\nGRAPH NODES (graph_nodes):")
    for r in conn.execute(
        "SELECT node_id, node_type, label, timestamp, confidence, evidence_type, source_record_id "
        "FROM graph_nodes ORDER BY rowid ASC"
    ):
        lines.append(
            f"  {r['node_id']} [{r['node_type']}] label='{r['label']}' | "
            f"t={r['timestamp']} | conf={r['confidence']} | evidence={r['evidence_type']} | "
            f"src_id={r['source_record_id']}"
        )

    lines.append("\nGRAPH EDGES (graph_edges):")
    for r in conn.execute(
        "SELECT source_id, relation, target_id, created_at FROM graph_edges ORDER BY id ASC"
    ):
        lines.append(f"  {r['source_id']} -[{r['relation']}]-> {r['target_id']} (t={r['created_at']})")

    conn.close()
    return lines


def count_db_items(db_path):
    conn = sqlite3.connect(db_path)
    obs_rows = conn.execute("SELECT COUNT(*) FROM observations").fetchone()[0]
    nodes = conn.execute("SELECT COUNT(*) FROM graph_nodes").fetchone()[0]
    edges = conn.execute("SELECT COUNT(*) FROM graph_edges").fetchone()[0]
    evt_nodes = conn.execute(
        "SELECT COUNT(*) FROM graph_nodes WHERE node_type = 'MOVEMENT_EVENT'"
    ).fetchone()[0]
    conn.close()
    return {
        "flat_observations": obs_rows,
        "graph_nodes": nodes,
        "graph_edges": edges,
        "movement_events": evt_nodes,
    }


def answer_demo_queries(db_path, reference_time=REFERENCE_QUERY_TIME):
    """
    Run the existing recall_object interface against db_path and format direct
    answers to the three required spatial memory questions.
    """
    buf = io.StringIO()
    with redirect_stdout(buf):
        recall_res = recall.recall_object(
            "black water bottle",
            db_path=db_path,
            reference_time=reference_time,
        )
    formatted_recall_output = buf.getvalue().strip()

    history = recall_res.get("history", []) if isinstance(recall_res, dict) else []
    latest_obs = history[-1] if history else {}
    earlier_obs = history[0] if len(history) > 1 else {}

    # Check movement events attached to earlier observation(s).
    movement_events = []
    for obs in history:
        for evt in obs.get("movement_events", []):
            movement_events.append((obs, evt))

    q1_answer = (
        f"Last observed location: '{recall_res.get('last_observed_location')}' "
        f"(observed at {latest_obs.get('observed_at')}, frame 450, "
        f"evidence_type='{latest_obs.get('evidence_type')}', "
        f"description='{latest_obs.get('description')}')."
    )

    q2_answer = (
        f"Previously observed location: '{recall_res.get('previously_observed_location')}' "
        f"(observed at {earlier_obs.get('observed_at')}, frame 212, "
        f"evidence_type='{earlier_obs.get('evidence_type')}', "
        f"description='{earlier_obs.get('description')}')."
    )

    if movement_events:
        src_obs, evt = movement_events[-1]
        q3_answer = (
            f"Observed movement + unconfirmed current presence: "
            f"1) Direct visual movement evidence was recorded at {evt.get('timestamp')} (frame 330) "
            f"via {evt.get('evidence_type')} ({evt.get('description')}), linked from {src_obs.get('observation_id')} "
            f"('{src_obs.get('location')}') and resolved via RESULTED_IN -> {evt.get('resulted_in_observation_id')} "
            f"at '{evt.get('resulted_in_location')}' (frame 450). "
            f"2) At frame 712 (23.8s), the handheld camera panned back to the wooden table where targeted "
            f"verification reported visible=false; because the grey shelving unit is no longer in view, "
            f"the bottle's shelf location is the last confirmed historical observation "
            f"(freshness='{recall_res.get('freshness_tier')}', heuristic effective_confidence={recall_res.get('effective_confidence')}), "
            f"not live confirmation that it remains there right now."
        )
    else:
        q3_answer = "No movement events recorded."

    return {
        "recall_dict": recall_res,
        "formatted_recall": formatted_recall_output,
        "q1": q1_answer,
        "q2": q2_answer,
        "q3": q3_answer,
    }


def main():
    main_hash_before = sha256_file(MAIN_DB)

    if os.path.exists(TEMP_DB):
        os.remove(TEMP_DB)

    with open(TRIGGER_LOG_PATH, encoding="utf-8") as f:
        trigger_info = json.load(f)

    provider = CachedVLMProvider()

    def watchlist_analyze_fn(img_path):
        return analyze_image_with_watchlist(
            image_path=img_path,
            watchlist=DEFAULT_WATCHLIST,
            general_fn=provider.general_analyze,
            targeted_fn=provider.targeted_verify,
        )

    # Handheld panning video: scene_continuity=False so camera pans never fabricate
    # disappearance claims from a supposedly static monitored view.
    pipeline = event_detector.EventMemoryPipeline(
        db_path=TEMP_DB,
        monitored_location=None,
        scene_continuity=False,
        snapshot_path=None,
        analyze_fn=watchlist_analyze_fn,
    )

    frame_logs = []
    frame_outcomes = {}

    for frame_idx, iso_ts, frame_label in DEMO_FRAMES:
        img_path = frame_image_path(frame_idx)
        pipeline.snapshot_path = img_path
        buf = io.StringIO()
        with redirect_stdout(buf):
            outcome = pipeline.process_triggered_snapshot(
                frame=None,
                trigger_reason=(
                    "event_trigger_settled" if frame_idx in (212, 712) else "manual_selected_frame"
                ),
                change_score=0.0,
                timestamp=iso_ts,
            )
        frame_outcomes[frame_idx] = outcome
        frame_logs.append((frame_idx, iso_ts, frame_label, buf.getvalue().strip(), outcome))

    counts_after_pass1 = count_db_items(TEMP_DB)

    # Rerun the exact same 4-frame sequence on TEMP_DB to verify idempotency
    # (no duplicate observations or duplicate movement events).
    for frame_idx, iso_ts, _ in DEMO_FRAMES:
        pipeline.snapshot_path = frame_image_path(frame_idx)
        with redirect_stdout(io.StringIO()):
            pipeline.process_triggered_snapshot(
                frame=None,
                trigger_reason="rerun_idempotency_check",
                change_score=0.0,
                timestamp=iso_ts,
            )

    counts_after_pass2 = count_db_items(TEMP_DB)

    # Query recall interface for the 3 required questions + disambiguation check.
    qa = answer_demo_queries(TEMP_DB, reference_time=REFERENCE_QUERY_TIME)
    recall_res = qa["recall_dict"]

    # Check that generic "water bottle" (from frame 330 general enumeration) was NOT merged
    # into "black water bottle" (which has the distinguishing modifier "black").
    conn = sqlite3.connect(TEMP_DB)
    conn.row_factory = sqlite3.Row
    object_nodes = [
        dict(r) for r in conn.execute(
            "SELECT node_id, label FROM graph_nodes WHERE node_type = 'OBJECT' ORDER BY node_id"
        )
    ]
    conn.close()

    main_hash_after = sha256_file(MAIN_DB)

    # Evaluate strict pass/fail checks.
    history = recall_res.get("history", []) if isinstance(recall_res, dict) else []
    f212_ver = frame_outcomes[212]["targeted_checks"][0]["verification"]
    f330_ver = frame_outcomes[330]["targeted_checks"][0]["verification"]
    f450_check = frame_outcomes[450]["targeted_checks"][0]
    f712_ver = frame_outcomes[712]["targeted_checks"][0]["verification"]

    checks = [
        (
            "Frame 212 incomplete cached run1 (location=null) rejected by validator",
            any(r["frame"] == 212 and r["run_id"] == "frame_212_testB_run1" for r in provider.rejected_cached_responses),
            f"rejected={provider.rejected_cached_responses}",
        ),
        (
            "Frame 212 targeted verification detected black water bottle on table",
            f212_ver.get("valid") and f212_ver.get("visible") is True and "table" in (f212_ver.get("location") or "").lower(),
            f"loc='{f212_ver.get('location')}'",
        ),
        (
            "Frame 330 targeted verification detected black water bottle in state=held/carried and recorded MOVEMENT_EVENT",
            f330_ver.get("valid") and f330_ver.get("state") == "held/carried" and len(frame_outcomes[330].get("carried_events", [])) == 1,
            f"state='{f330_ver.get('state')}', events={frame_outcomes[330].get('carried_events')}",
        ),
        (
            "Frame 450 general enumeration detected black water bottle on grey shelving unit without redundant targeted call",
            not f450_check.get("triggered") and recall_res.get("last_observed_location") == "on the grey shelving unit",
            f"triggered={f450_check.get('triggered')}, last_loc='{recall_res.get('last_observed_location')}'",
        ),
        (
            "Frame 712 targeted verification reported visible=False and did NOT create a bogus relocation event",
            f712_ver.get("valid") and f712_ver.get("visible") is False and not frame_outcomes[712].get("missing_events") and not frame_outcomes[712].get("carried_events"),
            f"visible={f712_ver.get('visible')}, missing_events={frame_outcomes[712].get('missing_events')}",
        ),
        (
            "Original table observation preserved when shelf observation arrived (2 observations in bottle history)",
            len(history) == 2 and "table" in history[0]["location"].lower() and "shelving unit" in history[1]["location"].lower(),
            f"history_locations={[h['location'] for h in history]}",
        ),
        (
            "Movement event from Frame 330 linked to Frame 450 shelf observation via RESULTED_IN",
            len(history) == 2 and len(history[0]["movement_events"]) == 1 and history[0]["movement_events"][0]["resulted_in_observation_id"] == history[1]["observation_id"],
            f"movement_events={history[0]['movement_events'] if history else []}",
        ),
        (
            "Idempotency: rerunning the 4-frame sequence produced zero duplicate observations or movement events",
            counts_after_pass1 == counts_after_pass2,
            f"pass1={counts_after_pass1}, pass2={counts_after_pass2}",
        ),
        (
            "Distinct object names with different modifiers not merged ('black water bottle' vs uncolored 'water bottle')",
            any(n["node_id"] == "obj:black_water_bottle" for n in object_nodes) and any(n["node_id"] == "obj:water_bottle" for n in object_nodes),
            f"object_nodes={[n['node_id'] for n in object_nodes]}",
        ),
        (
            "Main spatial_memory.db SHA-256 unchanged",
            main_hash_before == main_hash_after,
            f"{main_hash_before} -> {main_hash_after}",
        ),
    ]

    report_lines = [
        "FINAL VIDEO SPATIAL MEMORY DEMONSTRATION RESULTS",
        "=" * 78,
        f"Project Directory: D:\\EgocentricMemory",
        f"Input Video:       {VIDEO_PATH} ({trigger_info['total_frames']} frames @ {trigger_info['fps']:.2f} fps)",
        f"VLM Model:         qwen2.5vl:3b (temperature=0, num_predict=400, repeat_penalty=1.2)",
        f"Watchlist:         {list(DEFAULT_WATCHLIST)}",
        f"Temporary DB:      {TEMP_DB}",
        f"Main DB Protected: {MAIN_DB} (SHA-256: {main_hash_after})",
        "",
        "1. LIVE EVENT-TRIGGERED REPLAY VS MANUAL FRAME SELECTION (TRANSPARENCY)",
        "-" * 78,
        "  - Full-video EventTriggerStateMachine replay (1161 frames, 0 VLM calls during motion):",
        f"    * Motion starts detected at frames: {trigger_info['motion_starts']}",
        f"    * Settled triggers fired at frames: {trigger_info['triggers']} (frames 212 and 712)",
        "  - Why frames 330 and 450 are manually selected in this replay:",
        "    * Because the camera is handheld and continuously panning between 7.7s and 22.3s,",
        "      inter-frame grayscale diff stays above settle_threshold (5.0) until frame 712.",
        "    * Therefore, frames 212 (7.1s) and 712 (23.8s) are actual EventTriggerStateMachine",
        "      settled trigger frames, while frames 330 (11.0s, bottle carried) and 450 (15.0s,",
        "      bottle on grey shelving unit) are manually selected keyframes for the relocation demo.",
        "  - Scene continuity setting: scene_continuity=False (a panning handheld camera does not",
        "    continuously monitor a fixed surface, so camera pans are never treated as proof of disappearance).",
        "",
        "2. VLM CALL ACCOUNTING & CACHE REUSE",
        "-" * 78,
        f"  - Cached real VLM responses reused during this run: {provider.cached_vlm_Lookups}",
        f"  - Live Ollama VLM calls made during this script run: {provider.live_vlm_calls}",
        "  - Note on prior cache preparation: 1 real targeted-verification VLM call was executed",
        "    once for Frame 330 and saved to video_test_frames/targeted_bottle_330_cache.json;",
        "    all other responses came from existing vlm_cache_v2.json and targeted_bottle_cache.json.",
        f"  - Incomplete cached responses rejected by validator: {provider.rejected_cached_responses}",
        "",
        "3. FRAME-BY-FRAME PIPELINE EXECUTION & EVIDENCE SOURCES",
        "-" * 78,
    ]

    for frame_idx, iso_ts, frame_label, log_text, outcome in frame_logs:
        report_lines.append(f"[{frame_label}] (timestamp={iso_ts})")
        for line in log_text.splitlines():
            report_lines.append(f"    {line}")
        for tc in outcome.get("targeted_checks", []):
            ver = tc.get("verification")
            if tc.get("triggered") and isinstance(ver, dict):
                report_lines.append(
                    f"    [WATCHLIST TARGETED CHECK] object='{tc['object_name']}' -> "
                    f"valid={ver.get('valid')}, visible={ver.get('visible')}, "
                    f"state='{ver.get('state')}', location={ver.get('location')!r}, "
                    f"source={ver.get('cache_source')}"
                )
            else:
                report_lines.append(
                    f"    [WATCHLIST TARGETED CHECK] object='{tc['object_name']}' -> "
                    f"skipped ({tc.get('reason')})"
                )
        report_lines.append("")

    report_lines.extend([
        "4. COMPLETE SQLITE & GRAPH MEMORY STATE (TEMP DB)",
        "-" * 78,
    ])
    report_lines.extend(dump_database_state(TEMP_DB))

    report_lines.extend([
        "",
        "5. SPATIAL MEMORY RECALL DEMONSTRATION (3 REQUIRED QUERIES)",
        "-" * 78,
        'Query 1: "Where was the black water bottle last observed?"',
        f"  Answer: {qa['q1']}",
        "",
        'Query 2: "Where was the black water bottle previously observed?"',
        f"  Answer: {qa['q2']}",
        "",
        'Query 3: "Was the bottle moved, or is its current location unconfirmed?"',
        f"  Answer: {qa['q3']}",
        "",
        "Raw output from recall.recall_object('black water bottle'):",
    ])
    for line in qa["formatted_recall"].splitlines():
        report_lines.append(f"  {line}")

    report_lines.extend([
        "",
        "6. VERIFICATION CHECKS (PASS / FAIL)",
        "-" * 78,
    ])
    for name, passed, detail in checks:
        status_str = "PASS" if passed else "FAIL"
        report_lines.append(f"[{status_str}] {name} -- {detail}")

    n_pass = sum(1 for _, p, _ in checks if p)
    report_lines.append(f"\nSUMMARY: {n_pass}/{len(checks)} checks passed.")

    with open(RESULTS_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines) + "\n")

    if os.path.exists(TEMP_DB):
        os.remove(TEMP_DB)

    print("\n".join(report_lines))


if __name__ == "__main__":
    main()
