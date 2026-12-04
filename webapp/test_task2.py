"""
Verification tests for Correction Task 2: Restore the Movement Event in the Active Session.
Zero VLM calls are made.
"""
import os
import sys
import json
import sqlite3
import hashlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import webapp.analysis as analysis
import webapp.apply_task2_movement as apply_task2

def main():
    results = {}
    print("=" * 70)
    print("RUNNING CORRECTION TASK 2 VERIFICATION TESTS")
    print("=" * 70)

    session_dir = os.path.join(ROOT, "webapp", "sessions", "bf93c2c16e6faf48")
    db_path = os.path.join(session_dir, "memory.db")
    meta_path = os.path.join(session_dir, "meta.json")

    # 1. No VLM calls were made.
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    results["1_no_vlm_calls"] = (meta.get("total_new_calls") == 3)
    print(f"Check 1 - No new VLM calls made (lifetime calls = {meta.get('total_new_calls')}): {results['1_no_vlm_calls']}")

    # 2. Original database hash remains unchanged.
    main_db = os.path.join(ROOT, "spatial_memory.db")
    h = hashlib.sha256(open(main_db, "rb").read()).hexdigest()
    expected_h = "2c267cfd6926746ac37360c31798e9009e7a821e146295d53905a4d1971376bb"
    results["2_main_db_unchanged"] = (h == expected_h)
    print(f"Check 2 - Main DB SHA-256 unchanged: {results['2_main_db_unchanged']} ({h[:16]}...)")

    # 3. Existing table and shelf observations remain unchanged.
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    obs3 = conn.execute("SELECT * FROM graph_nodes WHERE node_id = 'obs:3'").fetchone()
    obs4 = conn.execute("SELECT * FROM graph_nodes WHERE node_id = 'obs:4'").fetchone()
    obs3_valid = obs3 and "on the wooden table" in obs3["label"]
    obs4_valid = obs4 and "on the grey shelving unit" in obs4["label"]
    results["3_existing_observations_intact"] = bool(obs3_valid and obs4_valid)
    print(f"Check 3 - Existing table and shelf observations intact: {results['3_existing_observations_intact']} (obs:3={obs3['label']}, obs:4={obs4['label']})")

    # 4. A valid carrying event appears in the graph and timeline.
    evt1 = conn.execute("SELECT * FROM graph_nodes WHERE node_id = 'evt:1'").fetchone()
    evt1_valid = evt1 and evt1["node_type"] == "MOVEMENT_EVENT" and "held/carried" in evt1["description"]
    
    sess = analysis.Session("bf93c2c16e6faf48", os.path.join(ROOT, "testvideo.mp4"), "testvideo.mp4", "bf93c2c16e6faf489e0b2d41779f91a14e3960186b5200a6dc05cd0f3fbc6b72")
    an = sess.analysis()
    carried_in_timeline = any(e["type"] == "carried" and e.get("node_id") == "evt:1" for e in an["events"])
    results["4_carrying_event_present"] = bool(evt1_valid and carried_in_timeline)
    print(f"Check 4 - Valid carrying event in graph and timeline: {results['4_carrying_event_present']} (evt:1={dict(evt1) if evt1 else None})")

    # 5. Edges link the correct observation/event/observation sequence: obs:3 -> evt:1 -> obs:4
    fb_edge = conn.execute("SELECT * FROM graph_edges WHERE source_id = 'obs:3' AND relation = 'FOLLOWED_BY' AND target_id = 'evt:1'").fetchone()
    res_edge = conn.execute("SELECT * FROM graph_edges WHERE source_id = 'evt:1' AND relation = 'RESULTED_IN' AND target_id = 'obs:4'").fetchone()
    edges_valid = bool(fb_edge and res_edge)
    results["5_movement_edges_link_sequence"] = edges_valid
    print(f"Check 5 - Movement edges link obs:3 -> evt:1 -> obs:4: {results['5_movement_edges_link_sequence']}")

    # 6. Re-running the graph update creates no duplicates (idempotency check).
    nodes_cnt_before = conn.execute("SELECT count(*) FROM graph_nodes").fetchone()[0]
    edges_cnt_before = conn.execute("SELECT count(*) FROM graph_edges").fetchone()[0]
    conn.close()

    apply_task2.apply()

    conn2 = sqlite3.connect(db_path)
    nodes_cnt_after = conn2.execute("SELECT count(*) FROM graph_nodes").fetchone()[0]
    edges_cnt_after = conn2.execute("SELECT count(*) FROM graph_edges").fetchone()[0]
    conn2.close()

    idempotent = (nodes_cnt_before == nodes_cnt_after and edges_cnt_before == edges_cnt_after)
    results["6_idempotent_no_duplicates"] = idempotent
    print(f"Check 6 - Re-running update is idempotent (nodes={nodes_cnt_before}->{nodes_cnt_after}, edges={edges_cnt_before}->{edges_cnt_after}): {results['6_idempotent_no_duplicates']}")

    # 7. The timeline is chronological.
    event_times = [e["t"] for e in an["events"]]
    is_chronological = all(event_times[i] <= event_times[i+1] for i in range(len(event_times) - 1))
    bottle_events = [e for e in an["events"] if "bottle" in (e.get("object") or "")]
    results["7_timeline_chronological"] = is_chronological and len(bottle_events) >= 3
    print(f"Check 7 - Timeline is strictly chronological: {results['7_timeline_chronological']} (timestamps={[round(t, 2) for t in event_times]})")

    # 8. Search at 8s excludes the future shelf observation.
    search8 = sess.search("Where is the black water bottle?", at_t=8.0)
    shelf_at_8 = "shelving unit" in (search8.get("headline") or "") or any("shelving unit" in (h.get("location") or "") for h in search8.get("history", []))
    table_at_8 = "wooden table" in (search8.get("headline") or "")
    results["8_search_at_8s_excludes_shelf"] = (not shelf_at_8) and table_at_8
    print(f"Check 8 - Search at 8s excludes future shelf (headline='{search8.get('headline')}'): {results['8_search_at_8s_excludes_shelf']}")

    # 9. Search at 16s includes the shelf observation.
    search16 = sess.search("Where is the black water bottle?", at_t=16.0)
    shelf_at_16 = "shelving unit" in (search16.get("headline") or "")
    prev_table_16 = any("wooden table" in (h.get("location") or "") for h in search16.get("history", []))
    results["9_search_at_16s_includes_shelf"] = shelf_at_16 and prev_table_16
    print(f"Check 9 - Search at 16s confirms shelf location (headline='{search16.get('headline')}'): {results['9_search_at_16s_includes_shelf']}")

    # 10. Dashboard/API consistency:
    # All nodes and edges returned by analysis() correspond to stored SQLite records
    an2 = sess.analysis()
    results["10_api_consistency"] = (
        len(an2["graph"]["nodes"]) == nodes_cnt_after and
        len(an2["graph"]["edges"]) == edges_cnt_after and
        an2["processed_t"] == 23.75
    )
    print(f"Check 10 - API response matches SQLite state (nodes={len(an2['graph']['nodes'])}, edges={len(an2['graph']['edges'])}, processed_t={an2['processed_t']}): {results['10_api_consistency']}")

    print("=" * 70)
    all_passed = all(results.values())
    print(f"OVERALL TASK 2 VERIFICATION: {'ALL 10 CHECKS PASSED' if all_passed else 'SOME CHECKS FAILED'}")
    print("=" * 70)
    if not all_passed:
        sys.exit(1)

if __name__ == "__main__":
    main()

