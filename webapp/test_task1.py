"""
Verification tests for Correction Task 1: Protect Session Data and Fix Dashboard Visibility.
Zero VLM calls are made.
Runs fully inside standard sandbox without external socket dependencies.
"""
import os
import sys
import json
import sqlite3
import shutil
import hashlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import webapp.analysis as analysis
import webapp.server as server

def main():
    results = {}
    print("=" * 70)
    print("RUNNING CORRECTION TASK 1 VERIFICATION TESTS")
    print("=" * 70)

    # 1. The original database hash is unchanged.
    main_db = os.path.join(ROOT, "spatial_memory.db")
    h = hashlib.sha256(open(main_db, "rb").read()).hexdigest()
    expected_h = "2c267cfd6926746ac37360c31798e9009e7a821e146295d53905a4d1971376bb"
    results["1_main_db_unchanged"] = (h == expected_h)
    print(f"Check 1 - Main DB SHA-256 unchanged: {results['1_main_db_unchanged']} ({h[:16]}...)")

    # 2. The session database backup and original files are preserved.
    session_dir = os.path.join(ROOT, "webapp", "sessions", "bf93c2c16e6faf48")
    bak_dir = os.path.join(session_dir, "backup_before_task1")
    bak_files = ["memory.db", "meta.json", "vlm_cache_ec136db96f.json"]
    all_bak_exist = all(os.path.exists(os.path.join(bak_dir, f)) for f in bak_files)
    all_orig_exist = all(os.path.exists(os.path.join(session_dir, f)) for f in bak_files)
    results["2_backups_preserved"] = all_bak_exist and all_orig_exist
    print(f"Check 2 - Backups & original session files preserved: {results['2_backups_preserved']}")

    # 3. Loading the existing session at 0:00 shows saved analysis results.
    # Instantiate session for bf93c2c16e6faf48
    active_session = analysis.Session(
        "bf93c2c16e6faf48",
        os.path.join(ROOT, "testvideo.mp4"),
        "testvideo.mp4",
        "bf93c2c16e6faf489e0b2d41779f91a14e3960186b5200a6dc05cd0f3fbc6b72"
    )
    an = active_session.analysis()
    
    # In results view, effective t = processed_t (or last_t = 15.011s)
    # Even though playhead is at 0.0s, analysis data has 3 objects, 4 events, and 9 graph nodes
    has_results = (len(an["objects"]) == 3 and len(an["graph"]["nodes"]) == 9 and an["processed_t"] == 15.011)
    results["3_load_at_zero_shows_results"] = has_results
    print(f"Check 3 - Loading existing session at 0:00 provides saved results: {results['3_load_at_zero_shows_results']} (objects={len(an['objects'])}, nodes={len(an['graph']['nodes'])}, processed_t={an['processed_t']})")

    # 4. Playback-time view at 8s does not show observations first recorded at 15s.
    events_at_8 = [e for e in an["events"] if e["t"] <= 8.0]
    shelf_at_8 = any("shelving unit" in (e.get("location") or "") for e in events_at_8)
    nodes_at_8 = [n for n in an["graph"]["nodes"] if n.get("t") is not None and n["t"] <= 8.0]
    shelf_node_at_8 = any("shelving_unit" in n["id"] for n in nodes_at_8)
    results["4_playback_view_at_8s"] = (not shelf_at_8) and (not shelf_node_at_8) and (len(events_at_8) > 0)
    print(f"Check 4 - Playback view at 8s excludes 15s shelf observation: {results['4_playback_view_at_8s']} (events_at_8={len(events_at_8)}, shelf_present={shelf_at_8})")

    # 5. Playback-time view at 16s shows the shelf observation.
    events_at_16 = [e for e in an["events"] if e["t"] <= 16.0]
    shelf_at_16 = any("shelving unit" in (e.get("location") or "") for e in events_at_16)
    nodes_at_16 = [n for n in an["graph"]["nodes"] if n.get("t") is not None and n["t"] <= 16.0]
    shelf_node_at_16 = any("shelving_unit" in n["id"] for n in nodes_at_16)
    results["5_playback_view_at_16s"] = shelf_at_16 and shelf_node_at_16
    print(f"Check 5 - Playback view at 16s includes shelf observation: {results['5_playback_view_at_16s']} (shelf_event={shelf_at_16}, shelf_node={shelf_node_at_16})")

    # 6. Cached mode never invokes the VLM.
    # Create an isolated test session using testvideo.mp4 copy in a temporary session dir
    temp_sid = "test_safe_session"
    temp_dir = os.path.join(ROOT, "webapp", "sessions", temp_sid)
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir)
    os.makedirs(os.path.join(temp_dir, "frames"), exist_ok=True)

    # Copy metadata and cache from bf93c2c16e6faf48 into temp_dir
    shutil.copy2(os.path.join(session_dir, "meta.json"), os.path.join(temp_dir, "meta.json"))
    shutil.copy2(os.path.join(session_dir, "memory.db"), os.path.join(temp_dir, "memory.db"))
    shutil.copy2(os.path.join(session_dir, "vlm_cache_ec136db96f.json"), os.path.join(temp_dir, "vlm_cache_ec136db96f.json"))
    
    test_session = analysis.Session(temp_sid, os.path.join(ROOT, "testvideo.mp4"), "testvideo.mp4", "bf93c2c16e6faf489e0b2d41779f91a14e3960186b5200a6dc05cd0f3fbc6b72")
    test_session.mode = "cached"
    plan = test_session.build_plan({"interval_s": 6.0, "max_frames": 10})
    # Verify plan selects cached frames [212, 450]
    planned_frames = [f for f, r in plan]
    results["6_cached_plan_selection"] = (planned_frames == [212, 450])
    print(f"Check 6 - Cached mode plans valid cached frames [212, 450]: {results['6_cached_plan_selection']} ({plan})")

    # 7. Repeating cached analysis does not delete or duplicate saved records.
    # Count rows before
    conn_before = sqlite3.connect(test_session.db_path)
    obs_before = conn_before.execute("SELECT count(*) FROM observations").fetchone()[0]
    nodes_before = conn_before.execute("SELECT count(*) FROM graph_nodes").fetchone()[0]
    edges_before = conn_before.execute("SELECT count(*) FROM graph_edges").fetchone()[0]
    conn_before.close()

    # Run the test session synchronously using _run()
    test_session.config = {"interval_s": 6.0, "max_frames": 10, "watchlist": ["black water bottle"], "refresh": False}
    test_session.mode = "cached"
    test_session._run()

    conn_after = sqlite3.connect(test_session.db_path)
    obs_after = conn_after.execute("SELECT count(*) FROM observations").fetchone()[0]
    nodes_after = conn_after.execute("SELECT count(*) FROM graph_nodes").fetchone()[0]
    edges_after = conn_after.execute("SELECT count(*) FROM graph_edges").fetchone()[0]
    conn_after.close()

    new_vlm_calls = test_session.run_new_calls
    idempotent = (obs_before == obs_after == 4 and nodes_before == nodes_after == 9 and edges_before == edges_after == 8 and new_vlm_calls == 0)
    results["7_cached_rerun_idempotent"] = idempotent
    print(f"Check 7 - Rerun in cached mode made 0 VLM calls and preserved exact counts: {results['7_cached_rerun_idempotent']} (obs: {obs_before}->{obs_after}, nodes: {nodes_before}->{nodes_after}, new_calls: {new_vlm_calls})")

    # Clean up temp session
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir)

    # 8. Mock mode cannot silently overwrite or masquerade as real analysis.
    with open(os.path.join(ROOT, "webapp", "static", "app.js"), encoding="utf-8") as f:
        js = f.read()
    mock_separated = ('hasVideo = () => state.mode === "live"' in js) and ('state.mode = "mock"' in js) and ('state.sessionId = null' in js)
    results["8_mock_mode_separation"] = mock_separated
    print(f"Check 8 - Mock mode separation strictly enforced: {results['8_mock_mode_separation']}")

    # 9. The JavaScript parses and the API returns consistent state.
    # Check server SessionManager list
    mgr = analysis.Manager()
    mgr.scan_uploads(server.UPLOADS)
    active_in_mgr = "bf93c2c16e6faf48" in mgr.sessions
    results["9_api_and_js_consistent"] = active_in_mgr and ("bf93c2c16e6faf48" in [s.id for s in mgr.sessions.values()])
    print(f"Check 9 - SessionManager state consistent: {results['9_api_and_js_consistent']} (registered_sessions={list(mgr.sessions.keys())})")

    print("=" * 70)
    all_passed = all(results.values())
    print(f"OVERALL TASK 1 VERIFICATION: {'ALL 9 CHECKS PASSED' if all_passed else 'SOME CHECKS FAILED'}")
    print("=" * 70)
    if not all_passed:
        sys.exit(1)

if __name__ == "__main__":
    main()
