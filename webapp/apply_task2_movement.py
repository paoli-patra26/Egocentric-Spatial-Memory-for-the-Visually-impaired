"""
Apply verified movement event and evidence to active session bf93c2c16e6faf48.
Zero VLM calls are made. Uses verified caches only.
"""
import os
import sys
import json
import sqlite3
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import graph_memory
import memory_db
import vlm_to_memory

def apply():
    session_dir = os.path.join(ROOT, "webapp", "sessions", "bf93c2c16e6faf48")
    db_path = os.path.join(session_dir, "memory.db")
    meta_path = os.path.join(session_dir, "meta.json")
    cache_path = os.path.join(session_dir, "vlm_cache_ec136db96f.json")

    # 1. Update vlm_cache_ec136db96f.json with verified entries
    with open(os.path.join(ROOT, "video_test_frames", "targeted_bottle_330_cache.json"), encoding="utf-8") as f:
        t330_raw = json.load(f)
    with open(os.path.join(ROOT, "video_test_frames", "vlm_cache_v2.json"), encoding="utf-8") as f:
        v2 = json.load(f)
    with open(os.path.join(ROOT, "video_test_frames", "targeted_bottle_cache.json"), encoding="utf-8") as f:
        tc = json.load(f)
    r712 = next(r for r in tc["runs"] if r.get("frame") == 712 and "Test B" in r.get("test_label", ""))
    val712 = vlm_to_memory.validate_targeted_verification(r712["parsed"], "black water bottle")

    with open(cache_path, encoding="utf-8") as f:
        session_cache = json.load(f)

    session_cache["entries"]["g:330"] = {
        "result": v2["330"]["result"],
        "seconds": 5.0,
        "created": "2026-10-29T18:00:11+05:30"
    }
    session_cache["entries"]["t:330:black_water_bottle"] = {
        "result": t330_raw,
        "seconds": t330_raw.get("seconds", 9.3),
        "created": "2026-10-29T18:00:11+05:30"
    }
    session_cache["entries"]["g:712"] = {
        "result": v2["712"]["result"],
        "seconds": 5.0,
        "created": "2026-10-29T18:00:24+05:30"
    }
    session_cache["entries"]["t:712:black_water_bottle"] = {
        "result": val712,
        "seconds": 5.0,
        "created": "2026-10-29T18:00:24+05:30"
    }
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(session_cache, f, indent=1)
    print("Updated session cache with verified entries for 330 and 712.")

    # 2. Update memory.db
    t330_iso = "2000-01-01T00:00:11.008+00:00"
    for obs in v2["330"]["result"]["observations"]:
        memory_db.save_observation(
            obs["object_name"], obs["location"], obs["description"],
            confidence=0.5, observed_at=t330_iso, db_path=db_path
        )

    # Record MOVEMENT_EVENT for black water bottle at 11.008s
    evt_id = graph_memory.record_movement_event(
        object_name="black water bottle",
        description="Bottle observed being held/carried in hand at 11.01s (destination not yet observed)",
        timestamp=t330_iso,
        confidence=0.5,
        evidence_type="vlm_targeted_verification",
        db_path=db_path
    )
    print(f"Recorded movement event {evt_id} at {t330_iso}.")

    # Link evt_id -> obs:4 (resulted_in shelf observation at 15.011s)
    graph_memory.add_edge(evt_id, "RESULTED_IN", "obs:4", created_at="2000-01-01T00:00:15.011+00:00", db_path=db_path)
    print(f"Linked {evt_id} -[RESULTED_IN]-> obs:4.")

    t712_iso = "2000-01-01T00:00:23.750+00:00"
    for obs in v2["712"]["result"]["observations"]:
        memory_db.save_observation(
            obs["object_name"], obs["location"], obs["description"],
            confidence=0.5, observed_at=t712_iso, db_path=db_path
        )
    print("Saved frame 712 observations.")

    # 3. Update meta.json
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)

    frame_330_rec = {
        "frame": 330,
        "t": 11.008,
        "reason": "manual_selection",
        "general_source": "cached",
        "targeted_sources": {
            "black water bottle": "cached"
        },
        "status": "ok",
        "observations": v2["330"]["result"]["observations"],
        "targeted_checks": [
            {
                "object": "black water bottle",
                "valid": True,
                "visible": True,
                "state": "held/carried",
                "location": t330_raw["location"],
                "evidence": t330_raw["evidence"],
                "reason": "ok",
                "source": "cached"
            }
        ],
        "carried_events": [
            {
                "object_name": "black water bottle",
                "event_id": evt_id,
                "location": t330_raw["location"]
            }
        ],
        "error": None
    }

    frame_712_rec = {
        "frame": 712,
        "t": 23.75,
        "reason": "motion_settled_trigger",
        "general_source": "cached",
        "targeted_sources": {
            "black water bottle": "cached"
        },
        "status": "ok",
        "observations": v2["712"]["result"]["observations"],
        "targeted_checks": [
            {
                "object": "black water bottle",
                "valid": True,
                "visible": False,
                "state": "not_visible",
                "location": None,
                "evidence": val712["evidence"],
                "reason": val712["reason"],
                "source": "cached"
            }
        ],
        "carried_events": [],
        "error": None
    }

    existing_frames = {fr["frame"]: fr for fr in meta.get("frames", [])}
    existing_frames[330] = frame_330_rec
    existing_frames[712] = frame_712_rec

    meta["frames"] = sorted(existing_frames.values(), key=lambda x: x["frame"])
    meta["last_t"] = 23.75
    meta["config"]["frames"] = [212, 330, 450, 712]

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    print("Updated meta.json with frames 330 and 712.")

if __name__ == "__main__":
    apply()

