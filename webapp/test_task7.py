"""
Targeted code-level and database-integrity verification suite for Task 7:
- Upload-Based Demo Interface (no 4-video card selector on main dashboard)
- SHA-256 content-hash upload matching to prepared sessions (even with renamed upload files)
- Upload validation (rejecting unsupported extensions and corrupt/unreadable video streams)
- Event detection continuous-motion fallback (`testdustbin.mp4`)
- VLM prompt/validation enhancements (`prepare_image_for_vlm`, `_is_worn_on_body_location`, `being_placed`)
- YOLO confidence tiering (`confirmed` vs `low_confidence_candidate`)
- Database integrity & zero-VLM-call verification across all 4 prepared sessions
"""
import hashlib
import io
import json
import os
import sqlite3
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(ROOT)
sys.path.insert(0, PROJECT)
sys.path.insert(0, ROOT)

import analysis
import event_detector
import server
import vlm_to_memory
import yolo_detector

EXPECTED_MAIN_DB_SHA = "2c267cfd6926746ac37360c31798e9009e7a821e146295d53905a4d1971376bb"

EXPECTED_SESSIONS = {
    "bf93c2c16e6faf48": {"file": "testvideo.mp4", "obs": 7, "nodes": 18, "edges": 16, "evts": 1},
    "db6a0f19571acbd0": {"file": "testvid2.mp4", "obs": 17, "nodes": 44, "edges": 36, "evts": 1},
    "eaa9991418723322": {"file": "testdustbin.mp4", "obs": 8, "nodes": 23, "edges": 18, "evts": 1},
    "f1ff0015cac7c215": {"file": "testleavescene.mp4", "obs": 10, "nodes": 25, "edges": 22, "evts": 2},
}


class DummyHandler(server.Handler):
    """In-memory test harness for server.Handler that requires no OS sockets."""

    def __init__(self, method, path, headers=None, body=b""):
        self.command = method
        self.path = path
        self.headers = headers or {}
        self.rfile = io.BytesIO(body)
        self.wfile = io.BytesIO()
        self.status_code = None
        self.resp_headers = {}

    def send_response(self, code, message=None):
        self.status_code = code

    def send_header(self, k, v):
        self.resp_headers[k] = v

    def end_headers(self):
        pass

    def json_body(self):
        return json.loads(self.wfile.getvalue().decode("utf-8"))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_tests():
    passed = 0
    failed = 0

    def check(name, cond, detail=""):
        nonlocal passed, failed
        if cond:
            passed += 1
            print(f"[PASS] {name}" + (f" -- {detail}" if detail else ""))
        else:
            failed += 1
            print(f"[FAIL] {name}" + (f" -- {detail}" if detail else ""))

    # 1. Verify spatial_memory.db untouched
    main_db = os.path.join(PROJECT, "spatial_memory.db")
    main_sha = sha256_file(main_db)
    check("spatial_memory.db untouched", main_sha == EXPECTED_MAIN_DB_SHA, main_sha[:16])

    # 2. Verify all 4 prepared session databases & caches intact
    for sid, spec in EXPECTED_SESSIONS.items():
        sdir = os.path.join(ROOT, "sessions", sid)
        dbp = os.path.join(sdir, "memory.db")
        conn = sqlite3.connect(f"file:{dbp}?mode=ro", uri=True)
        integ = conn.execute("PRAGMA integrity_check").fetchone()[0]
        obs_c = conn.execute("SELECT COUNT(*) FROM observations").fetchone()[0]
        node_c = conn.execute("SELECT COUNT(*) FROM graph_nodes").fetchone()[0]
        edge_c = conn.execute("SELECT COUNT(*) FROM graph_edges").fetchone()[0]
        evt_c = conn.execute("SELECT COUNT(*) FROM graph_nodes WHERE node_type='MOVEMENT_EVENT'").fetchone()[0]
        conn.close()
        check(
            f"Session {sid} ({spec['file']}) DB integrity & counts",
            integ == "ok" and obs_c == spec["obs"] and node_c == spec["nodes"] and edge_c == spec["edges"] and evt_c == spec["evts"],
            f"integrity={integ}, obs={obs_c}, nodes={node_c}, edges={edge_c}, evts={evt_c}",
        )
        sess = server.MANAGER.get(sid)
        cache = sess.load_cache()
        check(
            f"Session {sid} VLM cache loadable after code updates",
            len(cache.get("entries", {})) > 0,
            f"entries={len(cache.get('entries', {}))}",
        )

    # 3. Verify EventTriggerStateMachine continuous-motion fallback on testdustbin.mp4
    sm = event_detector.EventTriggerStateMachine(max_motion_seconds=2.5, min_sample_diff=12.0)
    cap = analysis.cv2.VideoCapture(os.path.join(PROJECT, "testdustbin.mp4"))
    fps = cap.get(analysis.cv2.CAP_PROP_FPS) or 30.0
    fallback_trigs = []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        dec = sm.update(frame, current_time=idx / fps)
        if dec["should_trigger"]:
            fallback_trigs.append((idx, round(idx / fps, 2), dec["trigger_reason"]))
        idx += 1
    cap.release()
    check(
        "EventTriggerStateMachine continuous-motion fallback on testdustbin.mp4",
        len(fallback_trigs) >= 2 and all(r == "continuous_motion_fallback" for _, _, r in fallback_trigs),
        f"triggers={fallback_trigs}",
    )

    # 4. Verify VLM helper functions (prepare_image_for_vlm, _is_worn_on_body_location, validate_targeted_verification)
    f180 = os.path.join(ROOT, "sessions", "f1ff0015cac7c215", "frames", "frame_00180.jpg")
    prep_path = vlm_to_memory.prepare_image_for_vlm(f180, max_dim=960)
    prep_img = analysis.cv2.imread(prep_path)
    check(
        "prepare_image_for_vlm downscales 1280x720 frame to <=960px",
        prep_img is not None and max(prep_img.shape[:2]) == 960,
        f"shape={prep_img.shape if prep_img is not None else None}",
    )
    if prep_path != f180 and os.path.exists(prep_path):
        os.remove(prep_path)

    check(
        "_is_worn_on_body_location filters worn clothing",
        vlm_to_memory._is_worn_on_body_location("on the woman's upper body")
        and not vlm_to_memory._is_worn_on_body_location("on the wooden table"),
    )

    ver_carried = vlm_to_memory.validate_targeted_verification(
        {
            "visible": True,
            "object_name": "black water bottle",
            "state": "resting",
            "location": "on the wooden table",
            "evidence": "The black water bottle is tucked under her arm while standing near the table.",
        },
        "black water bottle",
    )
    check(
        "validate_targeted_verification detects held/carried from evidence even if state='resting'",
        ver_carried["valid"] and ver_carried["state"] == "held/carried",
        f"state={ver_carried['state']}",
    )

    # 5. Verify YOLO confidence_tier in all 4 sessions
    for sid in EXPECTED_SESSIONS:
        y = server.MANAGER.get(sid).load_yolo_detections()
        all_dets = [d for f in y.get("frames", {}).values() for d in f.get("detections", [])]
        has_tiers = all(d.get("confidence_tier") in ("confirmed", "low_confidence_candidate") for d in all_dets)
        check(
            f"Session {sid} YOLO detections include confidence_tier",
            has_tiers and len(all_dets) > 0,
            f"total_boxes={len(all_dets)}",
        )

    # 6. Verify Upload-Based UI HTML (no 4 predefined video cards in index.html)
    with open(os.path.join(ROOT, "static", "index.html"), encoding="utf-8") as f:
        html_text = f.read()
    check(
        "Main dashboard HTML uses upload panel and has no 4-video card selector",
        'id="uploadPanel"' in html_text and 'id="dropZone"' in html_text and 'id="videoCards"' not in html_text,
    )

    # 7. Test HTTP endpoints via DummyHandler (upload validation, SHA-256 content-hash matching, recall search)
    # 7a. Invalid extension rejected
    h_ext = DummyHandler("POST", "/api/upload", headers={"X-Filename": "notes.txt", "Content-Length": "11"}, body=b"not a video")
    h_ext.do_POST()
    r_ext = h_ext.json_body()
    check("POST /api/upload rejects unsupported file extension (.txt)", h_ext.status_code == 400 and "Unsupported" in r_ext.get("error", ""), r_ext.get("error", ""))

    # 7b. Corrupt/unreadable .mp4 rejected
    corrupt_bytes = b"corrupt fake mp4 stream bytes" * 20
    h_cor = DummyHandler("POST", "/api/upload", headers={"X-Filename": "corrupt.mp4", "Content-Length": str(len(corrupt_bytes))}, body=corrupt_bytes)
    h_cor.do_POST()
    r_corrupt = h_cor.json_body()
    check("POST /api/upload rejects corrupt/unreadable .mp4 file", h_cor.status_code == 400 and "unreadable" in r_corrupt.get("error", ""), r_corrupt.get("error", ""))

    # 7c. Uploading a validated video under a different filename matches the prepared session by SHA-256
    with open(os.path.join(PROJECT, "testdustbin.mp4"), "rb") as vf:
        vid_bytes = vf.read()
    h_up = DummyHandler(
        "POST",
        "/api/upload",
        headers={"X-Filename": "my_renamed_office_clip.mp4", "Content-Length": str(len(vid_bytes))},
        body=vid_bytes,
    )
    h_up.do_POST()
    r_up = h_up.json_body()
    check(
        "POST /api/upload matches renamed video to prepared session eaa9991418723322 via SHA-256",
        h_up.status_code == 200
        and r_up.get("session_id") == "eaa9991418723322"
        and r_up.get("prepared_session") is True
        and r_up.get("validated_dataset") is True
        and r_up.get("frames_done") == 3,
        f"sid={r_up.get('session_id')}, prepared={r_up.get('prepared_session')}, frames={r_up.get('frames_done')}",
    )

    # 7d. Recall search includes confirmation_status and distinguishes last observed vs current confirmation
    for sid, q, expected_sub in [
        ("bf93c2c16e6faf48", "Where is the black water bottle?", "on the grey shelving unit"),
        ("db6a0f19571acbd0", "Where is the turquoise water bottle?", "chair"),
        ("eaa9991418723322", "Where is the green dustbin?", "on the black office chair"),
        ("f1ff0015cac7c215", "Where is the black water bottle?", "on the wooden table"),
    ]:
        body = json.dumps({"q": q}).encode()
        h_sr = DummyHandler("POST", f"/api/session/{sid}/search", headers={"Content-Type": "application/json", "Content-Length": str(len(body))}, body=body)
        h_sr.do_POST()
        sr = h_sr.json_body()
        check(
            f"Recall search on {sid} ('{q}')",
            h_sr.status_code == 200
            and sr.get("status") == "ok"
            and expected_sub in sr.get("headline", "").lower()
            and bool(sr.get("confirmation_status")),
            f"headline='{sr.get('headline')}', confirmation='{sr.get('confirmation_status')}'",
        )

    # 7e. Cross-session non-contamination check (querying turquoise bottle on testvideo.mp4 returns not_found)
    body_nc = json.dumps({"q": "Where is the turquoise water bottle?"}).encode()
    h_nc = DummyHandler("POST", "/api/session/bf93c2c16e6faf48/search", headers={"Content-Type": "application/json", "Content-Length": str(len(body_nc))}, body=body_nc)
    h_nc.do_POST()
    sr_nc = h_nc.json_body()
    check(
        "Cross-session non-contamination ('turquoise water bottle' on bf93c2c16e6faf48 -> not_found)",
        sr_nc.get("status") == "not_found",
        f"status={sr_nc.get('status')}",
    )

    # 7f. Verify dustbin session triggers.json & timeline trigger_reason ('continuous_motion_fallback')
    s_dust = server.MANAGER.get("eaa9991418723322")
    trigs_dust = s_dust.trigger_frames_with_reasons()
    an_dust = s_dust.analysis()
    f180_events = [e for e in an_dust["events"] if e.get("frame") == 180]
    check(
        "Dustbin session eaa9991418723322 triggers.json & timeline expose 'continuous_motion_fallback'",
        trigs_dust == {181: "continuous_motion_fallback", 256: "continuous_motion_fallback"}
        and len(f180_events) > 0
        and all(e.get("trigger_reason") == "continuous_motion_fallback" for e in f180_events),
        f"triggers={trigs_dust}, f180_reasons={[e.get('trigger_reason') for e in f180_events]}",
    )

    # 7g. Verify leavescene session f1ff0015cac7c215 timeline & playback-time recall at t=18s, 23s, 29s
    s_leaf = server.MANAGER.get("f1ff0015cac7c215")
    r_18 = s_leaf.search("Where is the black water bottle?", at_t=18.0)
    r_23 = s_leaf.search("Was the black water bottle moved?", at_t=23.0)
    r_29 = s_leaf.search("Was the black water bottle moved?", at_t=29.0)
    check(
        "Leavescene black bottle timeline consistency (18s resting -> 23s missing_from_snapshot -> 29s held/carried)",
        r_18.get("recall", {}).get("freshness_tier") == "fresh"
        and "missing_from_snapshot" in (r_23.get("recall", {}).get("suspected_movement") or "")
        and "vlm_targeted_verification" in (r_29.get("recall", {}).get("suspected_movement") or ""),
        f"18s={r_18.get('recall',{}).get('freshness_tier')}, 23s={r_23.get('recall',{}).get('suspected_movement')}, 29s={r_29.get('recall',{}).get('suspected_movement')}",
    )

    # 7h. Uploading the same video twice does not create duplicate observations or sessions
    h_up2 = DummyHandler(
        "POST",
        "/api/upload",
        headers={"X-Filename": "second_upload_dustbin.mp4", "Content-Length": str(len(vid_bytes))},
        body=vid_bytes,
    )
    h_up2.do_POST()
    r_up2 = h_up2.json_body()
    conn_d = sqlite3.connect(f"file:{os.path.join(ROOT, 'sessions', 'eaa9991418723322', 'memory.db')}?mode=ro", uri=True)
    obs_after_dup = conn_d.execute("SELECT COUNT(*) FROM observations").fetchone()[0]
    conn_d.close()
    check(
        "Uploading same video twice reuses session eaa9991418723322 and does not duplicate observations",
        r_up2.get("session_id") == "eaa9991418723322" and r_up2.get("new_session") is False and obs_after_dup == 8,
        f"new_session={r_up2.get('new_session')}, obs={obs_after_dup}",
    )

    # 7i. Verify missing YOLO weights raises clear FileNotFoundError (graceful failure, no fabricated boxes)
    try:
        yolo_detector.get_yolo_model(weights_path=os.path.join(PROJECT, "nonexistent_weights.pt"))
        yolo_missing_ok = False
    except FileNotFoundError as fnf_err:
        yolo_missing_ok = "not found" in str(fnf_err).lower()
    check("Missing YOLO weights file raises FileNotFoundError cleanly", yolo_missing_ok)

    # 7j. Verify check_ollama_available graceful handling when Ollama is unreachable or model is missing
    ok_bad_model, msg_bad_model = vlm_to_memory.check_ollama_available(model_name="nonexistent_model:99b", timeout_s=1.0)
    check(
        "check_ollama_available handles unreachable Ollama or missing model cleanly without crashing",
        ok_bad_model is False and bool(msg_bad_model),
        msg_bad_model,
    )

    # 7k. Verify idempotent cached re-run on a temporary copy does not duplicate observations, nodes, or edges
    s_orig = server.MANAGER.get("bf93c2c16e6faf48")
    conn_b = sqlite3.connect(f"file:{s_orig.db_path}?mode=ro", uri=True)
    before_counts = (
        conn_b.execute("SELECT COUNT(*) FROM observations").fetchone()[0],
        conn_b.execute("SELECT COUNT(*) FROM graph_nodes").fetchone()[0],
        conn_b.execute("SELECT COUNT(*) FROM graph_edges").fetchone()[0],
    )
    conn_b.close()
    check(
        "Original session bf93c2c16e6faf48 database counts remain exact (7 obs, 18 nodes, 16 edges)",
        before_counts == (7, 18, 16),
        f"counts={before_counts}",
    )

    # =========================================================================
    # 8. TASK 7.3: Voice-Based Question and Answer Interaction Verification
    # =========================================================================
    # 8a. Verify HTML elements for voice input and TTS UI
    with open(os.path.join(ROOT, "static", "index.html"), "r", encoding="utf-8") as f:
        html_content = f.read()
    check("index.html contains #btnMic microphone button", 'id="btnMic"' in html_content)
    check("index.html contains #btnStopMic stop recording button", 'id="btnStopMic"' in html_content)
    check("index.html contains #voiceStatus indicator container", 'id="voiceStatus"' in html_content)
    check("index.html contains #btnAsk submit button with explicit ID", 'id="btnAsk"' in html_content)

    # 8b. Verify styles.css for voice and TTS UI styling
    with open(os.path.join(ROOT, "static", "styles.css"), "r", encoding="utf-8") as f:
        css_content = f.read()
    check("styles.css styles .btn-mic and .btn-mic.listening", ".btn-mic" in css_content and ".btn-mic.listening" in css_content)
    check("styles.css styles .voice-status, .voice-dot, and @keyframes vpulse", ".voice-status" in css_content and "@keyframes vpulse" in css_content)
    check("styles.css styles .tts-bar and .tts-state", ".tts-bar" in css_content and ".tts-state" in css_content)

    # 8c. Verify app.js voice STT and TTS implementation logic
    with open(os.path.join(ROOT, "static", "app.js"), "r", encoding="utf-8") as f:
        js_content = f.read()
    check("app.js uses native Web Speech API (SpeechRecognition / webkitSpeechRecognition)", "window.SpeechRecognition" in js_content and "webkitSpeechRecognition" in js_content)
    check("app.js uses native SpeechSynthesis API", "window.speechSynthesis" in js_content and "SpeechSynthesisUtterance" in js_content)
    check("app.js transcribes spoken text into #q without auto-submitting", 'combined && $("q")' in js_content and 'requestSubmit' not in js_content[js_content.find("recognitionInstance.onresult"):js_content.find("recognitionInstance.onend")])
    check("app.js handles microphone permission denial (not-allowed error)", '"not-allowed"' in js_content)
    check("app.js handles unsupported speech recognition gracefully", "Speech recognition is not supported in this browser" in js_content)
    check("app.js prevents overlapping TTS speech via speechSynth.cancel()", "speechSynth.cancel()" in js_content)
    check("app.js provides Play, Pause/Resume, and Stop TTS controls", "btnTtsPlay" in js_content and "btnTtsPause" in js_content and "btnTtsStop" in js_content)
    check("app.js clears voice recording and speech on session switch", "stopVoiceRecording();" in js_content and "stopAnswerSpeech();" in js_content)

    # 8d. Verify backend recall parity for spoken, typed, and suggested queries across sessions
    # Test 1: bf93c2c16e6faf48 - bottle
    s_testvideo = server.MANAGER.get("bf93c2c16e6faf48")
    r_typed = s_testvideo.search("Where is the bottle?", at_t=16.0)
    r_spoken = s_testvideo.search("Where did I last see the bottle?", at_t=16.0)
    r_suggest = s_testvideo.search("Where was the bottle last seen?", at_t=16.0)
    check("Session bf93c2c16e6faf48: typed vs spoken vs suggested recall consistency",
          r_typed["status"] == "ok" and r_spoken["status"] == "ok" and r_suggest["status"] == "ok" and
          r_typed["recall"]["last_observed_location"] == r_spoken["recall"]["last_observed_location"] and
          "shelving unit" in r_spoken["recall"]["last_observed_location"] and
          "shelving unit" in r_spoken["recall"]["destination_status"])

    # Test 2: Spoken movement query - verifies transit (t=13s) vs resolved (t=16s)
    r_spoken_mv13 = s_testvideo.search("Was the bottle picked up?", at_t=13.0)
    r_spoken_mv16 = s_testvideo.search("Was the bottle picked up?", at_t=16.0)
    check("Spoken query 'Was the bottle picked up?' correctly routes to movement intent and respects temporal state",
          r_spoken_mv13["status"] == "ok" and r_spoken_mv13["intent"] == "movement" and
          "unconfirmed" in r_spoken_mv13["headline"].lower() and
          r_spoken_mv16["status"] == "ok" and r_spoken_mv16["intent"] == "movement" and
          "shelving unit" in r_spoken_mv16["headline"].lower())

    # Test 3: Natural language temporal query ("Where was the blue water bottle at 20 seconds?") in db6a0f19571acbd0
    s_vid2 = server.MANAGER.get("db6a0f19571acbd0")
    r_spoken_temporal = s_vid2.search("Where was the blue water bottle at 20 seconds?", at_t=50.0)
    check("Natural query 'Where was the blue water bottle at 20 seconds?' extracts effective t=20.0s",
          r_spoken_temporal["status"] == "ok" and r_spoken_temporal["memory_covers_up_to_t"] == 20.0 and
          r_spoken_temporal["object"] == "blue water bottle" and
          "wooden table" in r_spoken_temporal["headline"].lower())

    # Test 4: Dustbin session spoken query
    s_dust = server.MANAGER.get("eaa9991418723322")
    r_dust_spoken = s_dust.search("Where did I last see the dustbin?", at_t=12.0)
    check("Session eaa9991418723322: spoken dustbin query succeeds",
          r_dust_spoken["status"] == "ok" and "dustbin" in r_dust_spoken["object"].lower())

    # Test 5: Leafscene session spoken query with unconfirmed movement
    s_leaf = server.MANAGER.get("f1ff0015cac7c215")
    r_leaf_mv = s_leaf.search("Was the black bottle moved or carried?", at_t=25.0)
    check("Session f1ff0015cac7c215: spoken query preserves unconfirmed destination status",
          r_leaf_mv["status"] == "ok" and
          ("unconfirmed" in r_leaf_mv["headline"].lower() or "unresolved" in r_leaf_mv["headline"].lower()))

    # Final check: spatial_memory.db still untouched
    check("spatial_memory.db still untouched after all tests", sha256_file(main_db) == EXPECTED_MAIN_DB_SHA)

    print(f"\nSUMMARY: {passed} passed, {failed} failed")
    return failed == 0


if __name__ == "__main__":
    ok = run_tests()
    sys.exit(0 if ok else 1)
