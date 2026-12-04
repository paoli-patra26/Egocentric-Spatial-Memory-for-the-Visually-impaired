"""
Automated Verification Suite for Task 3B:
Offline YOLO Detection, Video Bounding-Box Overlay, and Timestamp Display Fix.
"""

import hashlib
import json
import os
import sqlite3
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
WEBAPP_DIR = os.path.join(ROOT, "webapp")
if WEBAPP_DIR not in sys.path:
    sys.path.insert(0, WEBAPP_DIR)

import analysis
import graph_memory
import yolo_detector

EXPECTED_MAIN_DB_SHA256 = "2c267cfd6926746ac37360c31798e9009e7a821e146295d53905a4d1971376bb"
SESSION_ID = "bf93c2c16e6faf48"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_tests():
    results = []

    def check(name, cond, detail=""):
        results.append((name, bool(cond), detail))
        status = "PASS" if cond else "FAIL"
        print(f"[{status}] {name}: {detail}")

    # 1. Main DB SHA-256 integrity
    main_db = os.path.join(ROOT, "spatial_memory.db")
    actual_sha = sha256_file(main_db)
    check(
        "1. Main spatial_memory.db SHA-256 unchanged",
        actual_sha == EXPECTED_MAIN_DB_SHA256,
        f"sha256={actual_sha}",
    )

    # 2. Backups and Active Session DB integrity (no YOLO records in SQLite)
    sdir = os.path.join(WEBAPP_DIR, "sessions", SESSION_ID)
    bak1 = os.path.join(sdir, "backup_before_task1", "memory.db")
    bak2 = os.path.join(sdir, "backup_before_task2", "memory.db")
    bak3 = os.path.join(sdir, "backup_before_task3b", "memory.db")
    sess_db = os.path.join(sdir, "memory.db")

    conn = sqlite3.connect(f"file:{sess_db}?mode=ro", uri=True)
    obs_count = conn.execute("SELECT COUNT(*) FROM observations").fetchone()[0]
    node_count = conn.execute("SELECT COUNT(*) FROM graph_nodes").fetchone()[0]
    edge_count = conn.execute("SELECT COUNT(*) FROM graph_edges").fetchone()[0]
    yolo_in_db = conn.execute(
        "SELECT COUNT(*) FROM graph_nodes WHERE lower(evidence_type) LIKE '%yolo%' OR lower(node_type) LIKE '%yolo%'"
    ).fetchone()[0]
    conn.close()

    check(
        "2. Backups preserved & GraphRAG DB strictly separated from YOLO",
        os.path.isfile(bak1)
        and os.path.isfile(bak2)
        and os.path.isfile(bak3)
        and obs_count == 8
        and node_count == 20
        and edge_count == 18
        and yolo_in_db == 0
        and sha256_file(sess_db) == sha256_file(bak3),
        f"obs={obs_count}, nodes={node_count}, edges={edge_count}, yolo_in_db={yolo_in_db}, matches_task3b_backup={sha256_file(sess_db) == sha256_file(bak3)}",
    )

    # 3. Step 1: Timestamp display fix in graph_memory.py without changing stored evidence
    mgr = analysis.Manager()
    mgr.scan_uploads(os.path.join(WEBAPP_DIR, "uploads"))
    sess = mgr.get(SESSION_ID)

    search_12s = sess.search("was the black water bottle moved?", at_t=12.0)
    susp_12s = search_12s["recall"]["suspected_movement"]
    fmt_recall_12s = search_12s["formatted_recall"]

    conn = sqlite3.connect(f"file:{sess_db}?mode=ro", uri=True)
    raw_evt_ts = conn.execute("SELECT timestamp FROM graph_nodes WHERE node_id='evt:1'").fetchone()[0]
    conn.close()

    check(
        "3. Step 1: Suspected movement timestamp formatted as video-relative seconds (t=11.0s) while stored ISO timestamp is preserved",
        "t=11.0s" in susp_12s
        and "2000-01-01" not in susp_12s
        and "2000-01-01" not in fmt_recall_12s
        and raw_evt_ts == "2000-01-01T00:00:11.008+00:00",
        f"suspected_movement='{susp_12s}', stored_ts='{raw_evt_ts}'",
    )

    # 4. Step 2: Standalone YOLO detector on frames 212, 330, 450, 712
    fdir = os.path.join(sdir, "frames")
    specs = [
        {"frame": 212, "t": 7.072, "image_path": os.path.join(fdir, "frame_00212.jpg")},
        {"frame": 330, "t": 11.008, "image_path": os.path.join(fdir, "frame_00330.jpg")},
        {"frame": 450, "t": 15.011, "image_path": os.path.join(fdir, "frame_00450.jpg")},
        {"frame": 712, "t": 23.750, "image_path": os.path.join(fdir, "frame_00712.jpg")},
    ]
    report = yolo_detector.detect_keyframes(specs)
    f212 = report["frames"]["212"]
    f330 = report["frames"]["330"]
    f450 = report["frames"]["450"]
    f712 = report["frames"]["712"]

    det_summary = (
        f"f212={len(f212['detections'])} (conf={f212['detections'][0]['confidence'] if f212['detections'] else None}, bbox={f212['detections'][0]['bbox_xyxy'] if f212['detections'] else None}), "
        f"f330={len(f330['detections'])}, "
        f"f450={len(f450['detections'])} (conf={f450['detections'][0]['confidence'] if f450['detections'] else None}, bbox={f450['detections'][0]['bbox_xyxy'] if f450['detections'] else None}), "
        f"f712={len(f712['detections'])}"
    )
    check(
        "4. Step 2: Offline YOLO bottle detections on keyframes 212, 330, 450, 712 (explicit empty list when not detected)",
        len(f212["detections"]) == 1
        and f212["detections"][0]["label"] == "bottle"
        and f212["detections"][0]["confidence"] > 0.5
        and len(f330["detections"]) == 0
        and len(f450["detections"]) == 1
        and f450["detections"][0]["label"] == "bottle"
        and f450["detections"][0]["confidence"] > 0.35
        and len(f712["detections"]) == 0,
        det_summary,
    )

    # 5. Bounding-box coordinate validity and frame-dimension checks
    coords_valid = True
    for fk, fdata in report["frames"].items():
        w, h = fdata["width"], fdata["height"]
        if (w, h) != (1024, 576):
            coords_valid = False
        for d in fdata["detections"]:
            x1, y1, x2, y2 = d["bbox_xyxy"]
            nx1, ny1, nx2, ny2 = d["bbox_norm"]
            if not (0.0 <= x1 < x2 <= w and 0.0 <= y1 < y2 <= h):
                coords_valid = False
            if not (0.0 <= nx1 < nx2 <= 1.0 and 0.0 <= ny1 < ny2 <= 1.0):
                coords_valid = False

    check(
        "5. Bounding-box coordinate validity & frame dimensions (1024x576)",
        coords_valid,
        f"all boxes within 0<=x1<x2<=1024 and 0<=y1<y2<=576; normalized in [0, 1]",
    )

    # 6. Backend API & Frontend Overlay Synchronization Check
    an = sess.analysis()
    frames_by_idx = {f["frame"]: f for f in an["frames"]}
    with open(os.path.join(WEBAPP_DIR, "static", "index.html"), encoding="utf-8") as f:
        html_src = f.read()
    with open(os.path.join(WEBAPP_DIR, "static", "app.js"), encoding="utf-8") as f:
        js_src = f.read()

    has_svg_overlay = 'id="yoloOverlay"' in html_src and 'preserveAspectRatio="xMidYMid meet"' in html_src
    has_sync_fn = "getSynchronizedYoloFrame" in js_src and "renderYoloOverlay" in js_src and "YOLO_SYNC_TOLERANCE_S = 0.25" in js_src
    api_has_yolo = (
        len(frames_by_idx[212]["yolo"]["detections"]) == 1
        and len(frames_by_idx[330]["yolo"]["detections"]) == 0
        and len(frames_by_idx[450]["yolo"]["detections"]) == 1
        and len(frames_by_idx[712]["yolo"]["detections"]) == 0
    )

    check(
        "6. Step 3 & 4: Session analysis exposes separate YOLO detections & UI synchronizes SVG overlay with playhead",
        has_svg_overlay and has_sync_fn and api_has_yolo,
        f"has_svg_overlay={has_svg_overlay}, has_sync_fn={has_sync_fn}, api_has_yolo={api_has_yolo}",
    )

    # 7. Task 2 Recall Preservation at 8s and 16s & Zero VLM Calls
    s8 = sess.search("Where is the black water bottle?", at_t=8.0)
    s16 = sess.search("Where is the black water bottle?", at_t=16.0)
    s16_prev = sess.search("Where was the black water bottle before that?", at_t=16.0)
    s16_move = sess.search("Was the black water bottle moved?", at_t=16.0)

    recall_ok = (
        "wooden table" in s8["recall"]["last_observed_location"]
        and "None" in s8["recall"]["previously_observed_location"]
        and "shelving unit" in s16["recall"]["last_observed_location"]
        and "wooden table" in s16["recall"]["previously_observed_location"]
        and "wooden table" in s16_prev["headline"]
        and "shelving unit" in s16_move["headline"]
        and sess.run_new_calls == 0
    )
    check(
        "7. Task 2 recall at 8s and 16s preserved & zero VLM calls made",
        recall_ok,
        f"at_8s='{s8['recall']['last_observed_location']}', at_16s='{s16['recall']['last_observed_location']}' (prior='{s16['recall']['previously_observed_location']}'), vlm_calls={sess.run_new_calls}",
    )

    passed = sum(1 for _, ok, _ in results if ok)
    print(f"\nSummary: {passed}/{len(results)} checks passed.")
    if passed != len(results):
        sys.exit(1)


if __name__ == "__main__":
    run_tests()
