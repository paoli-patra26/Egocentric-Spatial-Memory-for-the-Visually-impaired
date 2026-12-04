"""
Demo-readiness validation for the four prerecorded videos (read-only: opens session DBs with
mode=ro and never writes). Expectations come from watching the videos, not from cached output:

  testvideo.mp4      black bottle on the wooden table -> picked up ~10-11 s -> grey shelf ~13-14 s
  testvid2.mp4       turquoise bottle on the table (16-24 s) -> on a chair seat (from ~32 s);
                     notebook on the desk (~30 s) -> put on the floor (~52-54 s)
  testdustbin.mp4    green dustbin under the table -> picked up ~4-5 s -> set down by an office chair ~9-11 s
  testleavescene.mp4 black bottle on the table -> picked up ~19-20 s and carried out of view;
                     destination never shown (must stay UNKNOWN)

Usage:  .venv\\Scripts\\python.exe webapp\\test_demo_videos.py
"""
import io
import json
import os
import sqlite3
import sys
from contextlib import redirect_stdout

ROOT = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(ROOT)
sys.path.insert(0, PROJECT)
sys.path.insert(0, ROOT)

import analysis  # noqa: E402
import graph_memory  # noqa: E402

SESSIONS = {
    "bf93c2c16e6faf48": "testvideo.mp4",
    "db6a0f19571acbd0": "testvid2.mp4",
    "eaa9991418723322": "testdustbin.mp4",
    "f1ff0015cac7c215": "testleavescene.mp4",
}
CLOTHING_WORDS = {"shirt", "jeans", "pants", "trousers", "top", "t-shirt", "dress", "skirt", "jacket"}

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(("[PASS] " if ok else "[FAIL] ") + name + (f" -- {detail}" if detail else ""))


def ro(sid):
    p = os.path.join(ROOT, "sessions", sid, "memory.db")
    conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def generic_checks(sid, sess):
    conn = ro(sid)
    tag = f"[{SESSIONS[sid]}]"
    check(f"{tag} SQLite integrity", conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok")
    flat = conn.execute("SELECT COUNT(*) FROM observations").fetchone()[0]
    gobs = conn.execute("SELECT COUNT(*) FROM graph_nodes WHERE node_type='OBSERVATION'").fetchone()[0]
    unlinked = conn.execute("""SELECT COUNT(*) FROM observations o WHERE NOT EXISTS
        (SELECT 1 FROM graph_nodes g WHERE g.node_type='OBSERVATION' AND g.source_record_id=o.id)""").fetchone()[0]
    check(f"{tag} flat table and graph observations are 1:1", flat == gobs and unlinked == 0,
          f"flat={flat}, graph={gobs}, unlinked={unlinked}")
    evts = conn.execute("SELECT * FROM graph_nodes WHERE node_type='MOVEMENT_EVENT'").fetchall()
    no_owner = [e["node_id"] for e in evts if not conn.execute(
        "SELECT 1 FROM graph_edges WHERE target_id=? AND relation='HAS_MOVEMENT_EVENT'", (e["node_id"],)).fetchone()]
    check(f"{tag} every MOVEMENT_EVENT is linked from its OBJECT (HAS_MOVEMENT_EVENT)", not no_owner, f"missing={no_owner}")
    bad_res = []
    for e in evts:
        for r in conn.execute("""SELECT g.timestamp FROM graph_edges x JOIN graph_nodes g ON g.node_id=x.target_id
                                 WHERE x.source_id=? AND x.relation='RESULTED_IN'""", (e["node_id"],)):
            if r["timestamp"] < e["timestamp"]:
                bad_res.append(e["node_id"])
    check(f"{tag} RESULTED_IN never points to an observation before the movement", not bad_res, f"bad={bad_res}")
    pending = {}
    for o in conn.execute("SELECT node_id FROM graph_nodes WHERE node_type='OBJECT'"):
        with graph_memory._connect(os.path.join(ROOT, "sessions", sid, "memory.db")) as c2:
            n = len(graph_memory._unresolved_events(c2, o["node_id"]))
        if n > 1:
            pending[o["node_id"]] = n
    check(f"{tag} no duplicate pending movement events per object", not pending, f"{pending}")
    labels = [r["label"] for r in conn.execute("SELECT label FROM graph_nodes WHERE node_type='OBJECT'")]
    clothing_objs = [l for l in labels if set(l.split()) & CLOTHING_WORDS]
    persons = [r[0] for r in conn.execute("SELECT node_id FROM graph_nodes WHERE node_type='PERSON'")]
    uncertain = {r[0] for r in conn.execute("SELECT source_id FROM graph_edges WHERE relation='POSSIBLY_SAME_AS'")}
    confirmed = [p for p in persons if p not in uncertain]
    check(f"{tag} one woman -> at most one confirmed PERSON; extra entities explicitly uncertain; no clothing objects",
          len(confirmed) <= 1 and not clothing_objs,
          f"persons={persons}, uncertain={sorted(uncertain)}, clothing_objects={clothing_objs}")
    tr_doc = sess.load_tracks() or {}
    n_tracklets = sum(1 for t in tr_doc.get("tracks", []) if t["label"] == "person")
    check(f"{tag} tracker person ids are not used as person identities",
          len(persons) <= max(1, len((tr_doc.get("person_identities") or {}).get("identities", []))),
          f"person tracklets={n_tracklets}, identities={[i['id'] for i in (tr_doc.get('person_identities') or {}).get('identities', [])]}, PERSON nodes={len(persons)}")
    conn.close()
    check(f"{tag} run finished without pipeline errors", sess.status in ("done", "finished_previous_run") and not sess.errors,
          f"status={sess.status}, errors={sess.errors[:2]}")
    cache_file = os.path.join(ROOT, "sessions", sid, f"vlm_cache_{analysis.analysis_version()}.json")
    cache = json.load(open(cache_file, encoding="utf-8")) if os.path.exists(cache_file) else {"entries": {}}
    created = sorted(v.get("created", "") for v in cache["entries"].values())
    covered = all(f"g:{f['frame']}" in cache["entries"] for f in sess.frames if f.get("general_source") != "skipped_duplicate")
    check(f"{tag} VLM results are from the current prompt/model version (fresh run, not old caches)",
          bool(created) and covered and created[0] >= "2026-11-04",
          f"cache={os.path.basename(cache_file)}, entries={len(created)}, created {created[0][:19] if created else '-'} .. {created[-1][:19] if created else '-'}")
    manual = [f["frame"] for f in sess.frames if f.get("reason") == "manual_selection"]
    check(f"{tag} keyframes chosen automatically (no manual frame selection)", not manual, f"manual={manual}")
    tr = sess.load_tracks()
    check(f"{tag} continuous detection tracks available for the overlay", tr is not None and len(tr["samples"]) > 0,
          f"tracks={len(tr['tracks']) if tr else 0}, samples={len(tr['samples']) if tr else 0}")


def ask(sess, q, t):
    with redirect_stdout(io.StringIO()):
        return sess.search(q, t)


def recall(sess, name, t):
    with redirect_stdout(io.StringIO()):
        return graph_memory.recall_from_graph(name, db_path=sess.db_path, reference_time=analysis.iso_at(t))


def loc_key(text):
    return graph_memory.location_key(text or "")


def movement_events(sess, head):
    A = sess.analysis()
    ids = {o["id"] for o in A["objects"] if o["label"].split() and o["label"].split()[-1] == head}
    return [e for e in A["events"] if e["type"] in ("carried", "suspected_movement", "relocated") and e["object"] in ids]


def no_false_moves(s, tag, allowed_heads):
    A = s.analysis()
    label = {o["id"]: o["label"] for o in A["objects"]}
    moved = sorted({label.get(e["object"], str(e["object"])) for e in A["events"]
                    if e["type"] in ("carried", "suspected_movement", "relocated")})
    bad = [m for m in moved if m.split()[-1] not in allowed_heads]
    check(f"{tag} no false movement events (only {sorted(allowed_heads)} move in this video)", not bad,
          f"moved={moved}")


def video_testvideo(s):
    tag = "[testvideo.mp4]"
    no_false_moves(s, tag, {"bottle"})
    r9 = recall(s, "bottle", 9.0)
    check(f"{tag} t=9s bottle last observed on the table", r9.get("status") == "ok" and loc_key(r9["last_observed_location"]).endswith("table"),
          r9.get("last_observed_location") or r9.get("message"))
    ev = movement_events(s, "bottle")
    first = ev[0] if ev else None
    check(f"{tag} movement event for the bottle between 9 s and 15 s, from the table",
          first is not None and 9.0 <= first["t"] <= 15.5 and loc_key(first["from"]).endswith("table"),
          f"events={[(e['type'], e['t'], e['from'], e['resolved_location']) for e in ev]}")
    rend = recall(s, "bottle", s.duration)
    check(f"{tag} end of video: bottle last observed on the shelf, table preserved as previous",
          rend.get("status") == "ok" and loc_key(rend["last_observed_location"]).endswith("shelf")
          and loc_key(rend["previously_observed_location"]).endswith("table"),
          f"last={rend.get('last_observed_location')}, prev={rend.get('previously_observed_location')}")
    check(f"{tag} movement resolved by the shelf observation (RESULTED_IN)",
          first is not None and first["resolved_location"] and loc_key(first["resolved_location"]).endswith("shelf"),
          f"resolved_location={first and first['resolved_location']}")


def video_testvid2(s):
    tag = "[testvid2.mp4]"
    no_false_moves(s, tag, {"bottle", "notebook"})
    early = [e for e in movement_events(s, "bottle") if e["t"] < 24.0]
    check(f"{tag} no bottle movement before it leaves the table (first seen there ~16 s)", not early,
          f"early={[(e['type'], e['t'], e['from']) for e in early]}")
    rb = recall(s, "water bottle", s.duration)
    check(f"{tag} end: bottle last observed on a chair, table preserved as previous",
          rb.get("status") == "ok" and loc_key(rb["last_observed_location"]).endswith("chair")
          and loc_key(rb["previously_observed_location"]).endswith("table"),
          f"last={rb.get('last_observed_location')}, prev={rb.get('previously_observed_location')}, status={rb.get('status')}, {rb.get('matching_objects','')}")
    evb = movement_events(s, "bottle")
    check(f"{tag} bottle movement event resolved at the chair",
          any(e["resolved_location"] and loc_key(e["resolved_location"]).endswith("chair") for e in evb),
          f"events={[(e['type'], e['t'], e['from'], e['resolved_location']) for e in evb]}")
    rn = recall(s, "notebook", s.duration)
    check(f"{tag} end: notebook last observed at floor level (on the floor / under or by the desk)",
          rn.get("status") == "ok" and loc_key(rn["last_observed_location"]).startswith(("on_floor", "under_", "near_")),
          f"last={rn.get('last_observed_location')}, prev={rn.get('previously_observed_location')}, {rn.get('message','')}")
    r20 = recall(s, "water bottle", 20.0)
    check(f"{tag} t=20s bottle on the table (no premature update)",
          r20.get("status") == "ok" and loc_key(r20["last_observed_location"]).endswith("table"),
          r20.get("last_observed_location") or r20.get("message"))


def video_testdustbin(s):
    tag = "[testdustbin.mp4]"
    no_false_moves(s, tag, {"dustbin"})
    r2 = recall(s, "dustbin", 2.0)
    check(f"{tag} t=2s dustbin under / beside the table", r2.get("status") == "ok" and graph_memory.same_place(loc_key(r2["last_observed_location"]), "under_table"),
          r2.get("last_observed_location") or r2.get("message"))
    ev = movement_events(s, "dustbin")
    check(f"{tag} dustbin movement event (picked up / moved) from under the table",
          any(graph_memory.same_place(loc_key(e["from"]), "under_table") for e in ev),
          f"events={[(e['type'], e['t'], e['from'], e['resolved_location']) for e in ev]}")
    rend = recall(s, "dustbin", s.duration)
    check(f"{tag} end: dustbin at its new place by the chair / on the floor (not under the original table)",
          rend.get("status") == "ok" and not graph_memory.same_place(loc_key(rend["last_observed_location"]), "under_table")
          and graph_memory.same_place(loc_key(rend["previously_observed_location"]), "under_table"),
          f"last={rend.get('last_observed_location')}, prev={rend.get('previously_observed_location')}")


def video_testleavescene(s):
    tag = "[testleavescene.mp4]"
    no_false_moves(s, tag, {"bottle", "dustbin"})
    r15 = recall(s, "black water bottle", 15.0)
    check(f"{tag} t=15s bottle on the table", r15.get("status") == "ok" and loc_key(r15["last_observed_location"]).endswith("table"),
          r15.get("last_observed_location") or r15.get("message"))
    ev = movement_events(s, "bottle")
    carried = [e for e in ev if e["type"] in ("carried", "suspected_movement")]
    check(f"{tag} bottle movement event when it is picked up and leaves view (18-22 s), from the table",
          any(18.0 <= e["t"] <= 22.0 and loc_key(e["from"]).endswith("table") for e in carried),
          f"events={[(e['type'], e['t'], e['from'], e['resolved_location']) for e in ev]}")
    rend = recall(s, "black water bottle", s.duration)
    check(f"{tag} end: destination stays UNKNOWN; last observed location kept (no invented location)",
          rend.get("status") == "ok" and "unknown" in rend["destination_status"].lower()
          and loc_key(rend["last_observed_location"]).endswith("table"),
          f"last={rend.get('last_observed_location')}, dest={rend.get('destination_status')}")
    q = ask(s, "Where is my black water bottle?", s.duration)
    check(f"{tag} question answer says moved / location unknown", "unknown" in (q.get("headline") or "").lower(), q.get("headline"))


def main():
    with redirect_stdout(io.StringIO()):
        M = analysis.Manager()
        M.register_predefined_videos()
    per_video = {
        "bf93c2c16e6faf48": video_testvideo, "db6a0f19571acbd0": video_testvid2,
        "eaa9991418723322": video_testdustbin, "f1ff0015cac7c215": video_testleavescene,
    }
    only = set(sys.argv[1:])  # optional: restrict to given session ids
    for sid, fn in per_video.items():
        if only and sid not in only:
            continue
        s = M.get(sid)
        print(f"\n===== {SESSIONS[sid]} ({sid}) mode={s.mode} frames={[(f['frame'], f['reason']) for f in s.frames]}")
        generic_checks(sid, s)
        fn(s)
    print(f"\nSUMMARY: {sum(results)} passed, {len(results) - sum(results)} failed")
    return all(results)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
