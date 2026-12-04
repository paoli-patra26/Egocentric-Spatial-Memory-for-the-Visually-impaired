"""
Backend adapter between the web UI and the existing spatial-memory pipeline.

- One isolated session per video (keyed by the video file's SHA-256), each with its own
  SQLite memory database and VLM-response cache under webapp/sessions/<id>/.
- Reuses EventTriggerStateMachine / EventMemoryPipeline / analyze_image_with_watchlist /
  recall.recall_object unchanged. The original spatial_memory.db is never opened.
- Video-relative time: observation timestamps are stored as EPOCH + t seconds, so the
  existing graph/recall code (ISO timestamps) works while the UI shows seconds from start.
"""
import hashlib
import io
from contextlib import redirect_stdout
import inspect
import json
import os
import re
import shutil
import sqlite3
import threading
import time
from datetime import datetime, timedelta, timezone

import cv2

import event_detector
import graph_memory
import object_tracker
import recall
import vlm_to_memory
import yolo_detector

ROOT = os.path.dirname(os.path.abspath(__file__))
SESSIONS_DIR = os.path.join(ROOT, "sessions")
PROJECT_DIR = os.path.dirname(ROOT)
EPOCH = datetime(2000, 1, 1, tzinfo=timezone.utc)
ID_RE = re.compile(r"^[0-9a-f]{16}$")
MAX_FRAMES_LIMIT = 30

PREDEFINED_VIDEOS = [
    {
        "key": "original_demo",
        "session_id_prefix": "bf93c2c16e6faf48",
        "filename": "testvideo.mp4",
        "title": "Original Demo",
        "subtitle": "Black water bottle moved from wooden table to grey shelving unit",
        "default_watchlist": ["black water bottle"],
        "recommended_frames": [212, 330, 450, 712],
        "thumb_frame": 212,
    },
    {
        "key": "object_movement",
        "session_id_prefix": "db6a0f19571acbd0",
        "filename": "testvid2.mp4",
        "title": "Object Movement",
        "subtitle": "Shoes, green dustbin, turquoise bottle & notebook movements across room",
        "default_watchlist": ["turquoise water bottle", "notebook", "green dustbin"],
        "recommended_frames": [360, 540, 900, 1040, 1500, 1580],
        "thumb_frame": 540,
    },
    {
        "key": "dustbin_movement",
        "session_id_prefix": "eaa9991418723322",
        "filename": "testdustbin.mp4",
        "title": "Dustbin Movement",
        "subtitle": "Green dustbin under desk picked up, carried, and placed on chair",
        "default_watchlist": ["green dustbin", "black water bottle"],
        "recommended_frames": [30, 180, 300],
        "thumb_frame": 30,
    },
    {
        "key": "table_scene",
        "session_id_prefix": "f1ff0015cac7c215",
        "filename": "testleavescene.mp4",
        "title": "Table Scene",
        "subtitle": "Bottle, notebook, laptop & keys on wooden table; bottle carried away",
        "default_watchlist": ["black water bottle", "green dustbin"],
        "recommended_frames": [180, 510, 664, 839],
        "thumb_frame": 180,
    },
]

VALIDATED_DEMO_BY_SID = {spec["session_id_prefix"]: spec for spec in PREDEFINED_VIDEOS}
DUPLICATE_FRAME_DIFF_THRESHOLD = 8.0

PIPELINE_STAGE_DEFS = [
    ("video_loading", "1. Video loading"),
    ("event_detection", "2. Event detection"),
    ("yolo_detection", "3. YOLO object detection"),
    ("vlm_analysis", "4. VLM semantic analysis"),
    ("structured_memory", "5. Structured memory creation"),
    ("graphrag_update", "6. GraphRAG update"),
    ("recall_ready", "7. Recall ready"),
]


def _is_held_location(loc_text):
    if not loc_text:
        return False
    low = loc_text.strip().lower()
    return any(
        kw in low
        for kw in (
            "held by",
            "in hand",
            "in a person's hand",
            "person's hand",
            "being carried",
            "carried by",
            "holding",
            "carrying",
            "under arm",
            "under her arm",
            "under his arm",
        )
    )


FURNITURE_HEADS = {
    "chair", "chairs", "table", "tables", "desk", "desks", "shelf", "shelves", "shelving", "unit",
    "cabinet", "cabinets", "cupboard", "door", "doors", "wall", "floor", "sofa", "bench", "whiteboard",
    "window", "workstation", "workstations", "partition", "partitions",
    # fixtures attached to the building: not things a person loses or moves
    "handle", "knob", "hinge", "lamp", "switch", "socket", "light",
}
CLOTHING_HEADS = {"jeans", "shirt", "t-shirt", "tshirt", "top", "pants", "trousers", "dress", "skirt", "jacket",
                  "hoodie", "sweater", "shorts", "lanyard", "cardigan", "blouse"}
WORN_RE = re.compile(r"\b(hair|ear|ears|head)\b|'s (ear|head)\b")   # whole words only: 'chair' must not match 'hair'
WORN_PHRASES = ("'s neck", "'s waist", "'s wrist", "'s shoulder", "around her", "around his", "on her ", "on his ",
                "around the neck", "person's body", "worn")
# Which tracker classes correspond to a memory object (by canonical head noun).
TRACK_CLASSES_FOR = {
    "bottle": {"bottle"}, "dustbin": {"dustbin", "handbag"}, "notebook": {"notebook", "book"},
    "book": {"book", "notebook"}, "laptop": {"laptop"}, "backpack": {"backpack", "handbag"},
    "shoes": {"shoe"}, "shoe": {"shoe"}, "remote": {"remote"}, "control": {"remote"}, "key": {"keys"},
}
TARGETED_SUPPORT_WINDOW_S = 0.7
HEDGED_RE = re.compile(r"\b(possibly|ambiguous|not clearly|unclear|cannot be determined|can't be determined|"
                       r"hard to tell|might be|may be)\b")
CORROBORATION_WINDOW_S = 15.0
HANDLED_TRACK_END_S = 3.0      # a touched object counts as handled if its track ends this soon after contact
# Objects a person typically picks up and carries. For objects the user did NOT list, the tracker alone may
# only raise a check for these; bulky flat items (notebook, book, laptop) are routinely hidden by a body.
CARRYABLE_CLASSES = {"bottle", "dustbin", "backpack", "shoe", "keys", "remote", "cup", "cell phone"}
REMOVAL_LOOKBACK_S = 12.0      # how far back a 'not visible' check may attribute a tracker removal


REACH_GAP = 0.06  # normalised edge-to-edge gap still counted as "within arm's reach"


def _box_gap(a, b):
    """Largest of the horizontal / vertical edge-to-edge gaps between two boxes (0 if overlapping)."""
    return max(0.0, max(a[0], b[0]) - min(a[2], b[2]), max(a[1], b[1]) - min(a[3], b[3]))


REAPPEAR_WINDOW_S = 4.0   # a same-class track restarting this soon at the same spot = occlusion
REAPPEAR_DIST = 0.15


def _track_boxes(tracks_doc):
    """{track_id: [(t, box), ...]} from the sample list."""
    out = {}
    for s in tracks_doc.get("samples", []):
        for d in s["d"]:
            out.setdefault(d[0], []).append((s["t"], d[4:8]))
    return out


def _center(b):
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def track_really_ended(tr, tracks_doc, boxes=None):
    """
    False when the track only broke because of occlusion: another track of the same class starts
    within REAPPEAR_WINDOW_S at (nearly) the same place where this one was last seen.
    """
    boxes = boxes or _track_boxes(tracks_doc)
    mine = boxes.get(tr["id"])
    if not mine:
        return True
    lx, ly = _center(mine[-1][1])
    for other in tracks_doc.get("tracks", []):
        if other["id"] == tr["id"] or other["label"] != tr["label"]:
            continue
        if tr["last_t"] < other["first_t"] <= tr["last_t"] + REAPPEAR_WINDOW_S and boxes.get(other["id"]):
            ox, oy = _center(boxes[other["id"]][0][1])
            dx, dy = _camera_shift(tracks_doc, boxes, tr["last_t"], other["first_t"], exclude={tr["id"], other["id"]})
            if ((ox - dx - lx) ** 2 + (oy - dy - ly) ** 2) ** 0.5 <= REAPPEAR_DIST:
                return False
    return True


def _camera_shift(tracks_doc, boxes, t0, t1, exclude=()):
    """
    Median image shift of static scene objects between t0 and t1 (handheld camera motion), from
    non-person tracks visible at both times. (0, 0) when no such reference object exists.
    """
    def at(samples, t):
        best = min(samples, key=lambda s: abs(s[0] - t))
        return best[1] if abs(best[0] - t) <= 0.35 else None

    shifts = []
    for tr in tracks_doc.get("tracks", []):
        if tr["id"] in exclude or tr["label"] == "person" or not boxes.get(tr["id"]):
            continue
        if tr["first_t"] <= t0 and tr["last_t"] >= t1:
            b0, b1 = at(boxes[tr["id"]], t0), at(boxes[tr["id"]], t1)
            if b0 and b1:
                (x0, y0), (x1, y1) = _center(b0), _center(b1)
                shifts.append((x1 - x0, y1 - y0))
    if not shifts:
        return 0.0, 0.0
    xs, ys = sorted(s[0] for s in shifts), sorted(s[1] for s in shifts)
    return xs[len(xs) // 2], ys[len(ys) // 2]


EDGE_MARGIN = 0.03       # a box this close to the image border was leaving (or entering) the frame
PAN_SHIFT = 0.06         # median scene shift (normalised) within +-0.5 s that counts as a camera pan


def _touches_edge(box):
    return box[0] <= EDGE_MARGIN or box[1] <= EDGE_MARGIN or box[2] >= 1 - EDGE_MARGIN or box[3] >= 1 - EDGE_MARGIN


def track_exits(tracks_doc):
    """
    Classify why each object track ended (people are excluded):
      carried_out_of_view      a person was at the object, the rest of the scene stayed in view, no
                               same-class track continued / reappeared there  -> movement alert candidate
      occluded                 a same-class track restarts at the same spot within seconds
      still_visible            another track of the same class is alive when this one ends
      camera_pan               the whole scene shifted (camera moved) while the object left at the border
      uncertain_disappearance  none of the above is established -> qualified "not visible" only
    Each entry: {label, track, t, kind, evidence: {near_person, at_edge, scene_in_view, camera_shift}}.
    """
    if not tracks_doc:
        return []
    samples = tracks_doc.get("samples", [])
    tracks = tracks_doc.get("tracks", [])
    end_t = samples[-1]["t"] if samples else 0
    boxes = _track_boxes(tracks_doc)
    out = []
    for tr in tracks:
        if tr["label"] == "person" or tr["samples"] < 10 or tr["last_t"] > end_t - 1.5:
            continue
        near_person = False
        for s_ in samples:
            if not (tr["last_t"] - 1.0 <= s_["t"] <= tr["last_t"]):
                continue
            mine = next((d for d in s_["d"] if d[0] == tr["id"]), None)
            if mine is None:
                continue
            for p in (d for d in s_["d"] if d[1] == "person"):
                if _box_gap(mine[4:8], p[4:8]) <= REACH_GAP:
                    near_person = True
        scene_in_view = any(
            o["id"] != tr["id"] and o["label"] != "person" and o["samples"] >= 10
            and o["first_t"] <= tr["last_t"] - 1.0 and o["last_t"] >= tr["last_t"] + 1.5
            for o in tracks
        )
        last_box = boxes[tr["id"]][-1][1] if boxes.get(tr["id"]) else None
        at_edge = bool(last_box and _touches_edge(last_box))
        dx, dy = _camera_shift(tracks_doc, boxes, tr["last_t"] - 0.5, tr["last_t"] + 0.5, exclude={tr["id"]})
        pan = (dx * dx + dy * dy) ** 0.5 >= PAN_SHIFT
        still_visible = any(
            o["id"] != tr["id"] and o["label"] == tr["label"]
            and o["first_t"] <= tr["last_t"] and o["last_t"] >= tr["last_t"] + 1.0
            for o in tracks
        )
        if still_visible:
            kind = "still_visible"
        elif not track_really_ended(tr, tracks_doc, boxes):
            kind = "occluded"
        elif pan and at_edge and not near_person:
            kind = "camera_pan"
        elif near_person and scene_in_view:
            kind = "carried_out_of_view"
        else:
            kind = "uncertain_disappearance"
        out.append({"label": tr["label"], "track": tr["id"], "t": tr["last_t"], "kind": kind,
                    "evidence": {"near_person": near_person, "at_edge": at_edge, "scene_in_view": scene_in_view,
                                 "camera_shift": round((dx * dx + dy * dy) ** 0.5, 3)}})
    return out


def tracker_removals(tracks_doc):
    """Disappearances classified as 'carried out of view' (used together with a VLM 'not visible' check)."""
    return [x for x in track_exits(tracks_doc) if x["kind"] == "carried_out_of_view"]


CARRIED_MOVE_MIN = 0.025   # normalised, camera-compensated displacement a carried object must show


def carried_claim_contradicted(tracks_doc, name, t, half=0.7):
    """
    A VLM 'held/carried' claim is contradicted when the tracker has that kind of object visible at t and
    every such track is stationary relative to the scene (camera motion removed). A carried object moves.
    Measured on the demo videos: resting bottle 0.007, carried dustbin 0.056-0.318.
    """
    if not tracks_doc:
        return False
    head = (graph_memory.canonicalize_object_name(name) or "").split()[-1:] or [""]
    classes = TRACK_CLASSES_FOR.get(head[0], set()) - {"handbag"}
    if not classes:
        return False
    boxes = _track_boxes(tracks_doc)
    alive = []
    for tr in tracks_doc.get("tracks", []):
        if tr["label"] in classes and tr["first_t"] <= t - 0.2 and tr["last_t"] >= t + 0.2:
            pts = [(tt, b) for tt, b in boxes.get(tr["id"], []) if t - half <= tt <= t + half]
            if len(pts) >= 4:
                alive.append((tr, pts))
    if not alive:
        return False   # no independent evidence either way
    for tr, pts in alive:
        (t0, b0), (t1, b1) = pts[0], pts[-1]
        dx, dy = _camera_shift(tracks_doc, boxes, t0, t1, exclude={tr["id"]})
        c0, c1 = _center(b0), _center(b1)
        if ((c1[0] - c0[0] - dx) ** 2 + (c1[1] - c0[1] - dy) ** 2) ** 0.5 >= CARRIED_MOVE_MIN:
            return False
    return True


def postprocess_vlm_result(res, t, tracks_doc, explicit_watch=None):
    """
    Post-cache clean-up of one keyframe's VLM result (does not alter cached responses):
      - a targeted check the validator turned into 'held/carried' from evidence keywords while the
        model itself said 'resting' (and the location is a surface) is kept as resting,
      - clothing/accessories on a person become person attributes, furniture is not an object,
      - observations get `movement_corroborated` when the tracker saw a person handle an object
        of that type within the previous CORROBORATION_WINDOW_S seconds.
    """
    out = dict(res)
    obs = [dict(o) for o in res.get("observations") or []]
    worn = list(res.get("worn_items") or [])
    removals = tracker_removals(tracks_doc)
    checks = []
    kept, rejected = [], []
    for c in res.get("targeted_checks") or []:
        c = dict(c)
        ver = c.get("verification")
        if isinstance(ver, dict) and ver.get("valid") and ver.get("visible") is False:
            name = c.get("object_name") or ver.get("object_name") or ""
            head = (graph_memory.canonicalize_object_name(name) or "").split()[-1:] or [""]
            classes = TRACK_CLASSES_FOR.get(head[0], set()) - {"handbag"}  # strict: no stand-in classes
            hit = [r for r in removals if r["label"] in classes and t - REMOVAL_LOOKBACK_S <= r["t"] <= t]
            listed = explicit_watch is None or any(
                graph_memory._names_are_compatible_same_object(name, w) for w in explicit_watch)
            if hit and not listed:
                hit = [r for r in hit if r["label"] in CARRYABLE_CLASSES]
            if hit:
                r = hit[-1]
                # Objects the user listed get the full alert; objects only noticed by the tracker
                # are reported as a qualified suspicion.
                c["verification"] = {
                    **ver, "state": "removed_with_person" if listed else "suspected_removed",
                    "event_timestamp": iso_at(r["t"]),
                    "evidence": (f"Not visible in this frame (VLM) and its tracked box disappeared at t={r['t']}s "
                                 "while a person was at the object, with the rest of the scene still in view (tracker)."),
                }
                checks.append(c)
                continue
        if isinstance(ver, dict) and ver.get("valid") and ver.get("visible") and ver.get("state") == "held/carried":
            cname = c.get("object_name") or ver.get("object_name") or ""
            if carried_claim_contradicted(tracks_doc, cname, t):
                # The VLM says "carried", but the tracker has the object stationary in view: no movement event.
                rejected.append({"object_name": cname, "location": ver.get("location"), "evidence_type": "vlm_targeted_verification",
                                 "rejected_reason": "VLM 'held/carried' contradicted: tracker shows the object stationary at this time"})
                c["verification"] = {**ver, "state": "uncertain", "reason": "tracker_stationary_contradicts_carried"}
                checks.append(c)
                continue
            try:
                raw_state = str(json.loads(ver.get("raw_output") or "{}").get("state") or "").strip().lower()
            except (ValueError, AttributeError):
                raw_state = ""
            if raw_state in ("resting", "being_placed") and not _is_held_location(ver.get("location")):
                ver = {**ver, "state": raw_state, "reason": "model_state_resting_kept"}
                c["verification"] = ver
                name = c.get("object_name") or ver.get("object_name")
                if ver.get("location") and not any(
                        graph_memory._names_are_compatible_same_object(o.get("object_name", ""), name) for o in obs):
                    obs.append({"object_name": name, "location": ver["location"], "description": ver.get("evidence") or "",
                                "evidence_type": "vlm_targeted_verification", "state": raw_state})
        checks.append(c)
    seen_classes = {
        d[1] for s in (tracks_doc or {}).get("samples", []) if abs(s["t"] - t) <= TARGETED_SUPPORT_WINDOW_S
        for d in s["d"]
    }
    for o in obs:
        loc = (o.get("location") or "").lower()
        head = (graph_memory.canonicalize_object_name(o.get("object_name", "")) or "").split()[-1:] or [""]
        if any(p in loc for p in WORN_PHRASES) or WORN_RE.search(loc) or head[0] in CLOTHING_HEADS:
            worn.append(o)   # worn items become attributes of the person
        elif head[0] in FURNITURE_HEADS:
            rejected.append({**o, "rejected_reason": "furniture / building fixture, not a movable object"})
        elif o.get("evidence_type") == "vlm_targeted_verification" and tracks_doc:
            # Answers to the leading "Is a <X> visible?" question are only stored when the
            # independent detector also sees that kind of object now and the answer is not hedged.
            classes = TRACK_CLASSES_FOR.get(head[0], set()) - {"handbag"}
            if HEDGED_RE.search(loc):
                rejected.append({**o, "rejected_reason": "hedged / ambiguous VLM answer"})
            elif classes and not (classes & seen_classes):
                rejected.append({**o, "rejected_reason": "detector does not see this object type in this frame"})
            else:
                kept.append(o)
        else:
            kept.append(o)
    out["rejected_observations"] = rejected
    tracks_by_id = {tr["id"]: tr for tr in (tracks_doc or {}).get("tracks", [])}
    boxes = _track_boxes(tracks_doc) if tracks_doc else {}
    # Contact only counts as handling when the touched object's track really ends shortly afterwards
    # (picked up); a person walking in front of it, or briefly occluding it, does not.
    interactions = [
        e for e in (tracks_doc or {}).get("events", [])
        if e["type"] == "person_interaction" and e["track"] in tracks_by_id
        and tracks_by_id[e["track"]]["last_t"] <= e["t"] + HANDLED_TRACK_END_S
        and track_really_ended(tracks_by_id[e["track"]], tracks_doc, boxes)
    ]
    for o in kept:
        head = (graph_memory.canonicalize_object_name(o.get("object_name", "")) or "").split()[-1:] or [""]
        classes = TRACK_CLASSES_FOR.get(head[0], set())
        o["movement_corroborated"] = any(
            e["label"] in classes and t - CORROBORATION_WINDOW_S <= e["t"] <= t + 0.5 for e in interactions)
    out["observations"], out["targeted_checks"], out["worn_items"] = kept, checks, worn
    out.update(person_sightings_at(tracks_doc, t))
    return out


def person_sightings_at(tracks_doc, t, window=0.5):
    """
    Persistent person identities visible at keyframe time t (from tracker re-identification).
    Clothing is attributed only when exactly ONE identified person is visible.
    Returns {} when the track document has no person identities (legacy behaviour).
    """
    pid = (tracks_doc or {}).get("person_identities")
    if not pid:
        return {}
    visible = {d[0] for s in tracks_doc.get("samples", []) if abs(s["t"] - t) <= window
               for d in s["d"] if d[1] == "person"}
    persons = {}
    for tid in sorted(visible):
        info = pid["track_identity"].get(str(tid))
        if info and info.get("person"):
            p = persons.setdefault(info["person"], {"person": info["person"], "status": info["status"],
                                                    "possibly_same_as": info.get("possibly_same_as")
                                                    if info["status"] == "uncertain" else None, "tracks": []})
            p["tracks"].append(tid)
    return {"person_sightings": list(persons.values()),
            "worn_person": next(iter(persons)) if len(persons) == 1 else None}


def iso_at(t):
    return (EPOCH + timedelta(seconds=float(t))).isoformat(timespec="milliseconds")


def t_of(iso):
    return round((datetime.fromisoformat(iso) - EPOCH).total_seconds(), 3)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def analysis_version():
    """Changes whenever the model, inference options, or prompt/validation code changes."""
    src = "".join(inspect.getsource(fn) for fn in (
        vlm_to_memory.analyze_image,
        vlm_to_memory.verify_object_in_image,
        vlm_to_memory.validate_targeted_verification,
    )) + vlm_to_memory.MODEL_NAME
    return hashlib.sha256(src.encode()).hexdigest()[:10]


def _norm(s):
    return re.sub(r"[^a-z0-9]+", "_", s.strip().lower()).strip("_")


class Session:
    def __init__(self, sid, video_path, filename, video_sha):
        self.id = sid
        self.dir = os.path.join(SESSIONS_DIR, sid)
        os.makedirs(os.path.join(self.dir, "frames"), exist_ok=True)
        self.video_path = video_path
        self.filename = filename
        self.video_sha = video_sha
        self.db_path = os.path.join(self.dir, "memory.db")
        self.lock = threading.Lock()
        self.thread = None
        self.pause_evt = threading.Event()
        self.pause_evt.set()
        self.stop_flag = False
        # run state
        self.status = "idle"
        self.mode = None            # "cached" | "real"
        self.phase = ""
        self.current_stage = "video_loading"
        self.total_frames_planned = 0
        self.frames_done = 0
        self.last_t = None
        self.run_new_calls = 0
        self.run_cache_hits = 0
        self.errors = []
        self.frames = []            # per-frame evidence records
        self.config = {}
        self.plan = []
        # Continuous detection/tracking (independent of the VLM run)
        # A session is hidden ("unknown video") until the user explicitly starts analysis:
        # stored results of an earlier run are never served before that.
        self.revealed = False
        self.replay = False        # True when the last start() only replayed stored results
        self.tracks_lock = threading.Lock()
        self.tracks_status = "pending"
        self.tracks_progress = 0.0
        self.tracks_error = None
        cap = cv2.VideoCapture(video_path)
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1024
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 576
        cap.release()
        self.duration = round(self.frame_count / self.fps, 3)
        self._load_meta()
        if self.frames and os.path.exists(self.db_path):
            self.current_stage = "recall_ready"
        if object_tracker.load_tracks(self.tracks_path()) is not None:
            self.tracks_status, self.tracks_progress = "done", 1.0

    # ---------- continuous detection / tracking
    def tracks_path(self):
        return os.path.join(self.dir, "tracks.json")

    def load_tracks(self):
        return object_tracker.load_tracks(self.tracks_path())

    def ensure_tracks(self):
        """Run detection+tracking over the whole video once (thread-safe); returns the track doc."""
        with self.tracks_lock:
            doc = self.load_tracks()
            if doc is not None:
                if "person_identities" not in doc:
                    # Tracks made before person re-identification existed: add identities once.
                    doc = object_tracker.add_person_identities(self.video_path, doc, self.tracks_path())
                self.tracks_status, self.tracks_progress = "done", 1.0
                return doc
            self.tracks_status, self.tracks_error = "running", None

            def progress(done, total):
                self.tracks_progress = round(done / max(total, 1), 3)

            try:
                doc = object_tracker.track_video(self.video_path, self.tracks_path(), progress=progress)
                self.tracks_status, self.tracks_progress = "done", 1.0
                return doc
            except Exception as e:
                self.tracks_status, self.tracks_error = "error", repr(e)
                return None

    def ensure_thumbnail(self, frame_idx=0):
        thumb_path = os.path.join(self.dir, "thumb.jpg")
        if os.path.exists(thumb_path) and os.path.getsize(thumb_path) > 0:
            return thumb_path
        try:
            idx = max(0, min(int(frame_idx), max(0, self.frame_count - 1)))
            frame = self._read_frame(idx)
            h, w = frame.shape[:2]
            if w > 480:
                scale = 480.0 / w
                frame = cv2.resize(frame, (480, int(h * scale)))
            cv2.imwrite(thumb_path, frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        except Exception:
            pass
        return thumb_path

    # ---------- persistence
    def _meta_path(self):
        return os.path.join(self.dir, "meta.json")

    def _yolo_path(self):
        return os.path.join(self.dir, "yolo_detections.json")

    def load_yolo_detections(self):
        p = self._yolo_path()
        if os.path.exists(p):
            try:
                with open(p, encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return {"model": "yolo26n.pt", "class_filter": "bottle (COCO class 39)", "frames": {}}

    def save_yolo_detections(self, data):
        with open(self._yolo_path(), "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def _load_meta(self):
        self.total_new_calls = 0
        if os.path.exists(self._meta_path()):
            with open(self._meta_path(), encoding="utf-8") as f:
                m = json.load(f)
            self.total_new_calls = m.get("total_new_calls", 0)
            self.frames = m.get("frames", [])
            self.frames_done = len(self.frames)
            self.last_t = m.get("last_t")
            self.config = m.get("config", {})
            self.mode = m.get("mode")
            if self.frames:
                self.status = "finished_previous_run" if m.get("status") in ("done", "finished_previous_run") else "interrupted"

    def save_meta(self):
        with open(self._meta_path(), "w", encoding="utf-8") as f:
            json.dump({
                "video_sha256": self.video_sha, "filename": self.filename, "duration": self.duration,
                "status": self.status, "mode": self.mode, "last_t": self.last_t,
                "total_new_calls": self.total_new_calls, "config": self.config, "frames": self.frames,
            }, f, indent=1)

    # ---------- cache (valid for this video hash)
    def cache_path(self):
        return os.path.join(self.dir, f"vlm_cache_{analysis_version()}.json")

    def load_cache(self):
        p = self.cache_path()
        if os.path.exists(p):
            try:
                with open(p, encoding="utf-8") as f:
                    c = json.load(f)
                if c.get("video_sha256") == self.video_sha:
                    return c
            except Exception:
                pass
        # Caches written by an older prompt/model version are deliberately NOT reused.
        return {"video_sha256": self.video_sha, "analysis_version": analysis_version(), "entries": {}}

    def save_cache(self, cache):
        with open(self.cache_path(), "w", encoding="utf-8") as f:
            json.dump(cache, f, indent=1)

    # ---------- planning (event trigger scan; no VLM)
    def trigger_frames_with_reasons(self):
        p = os.path.join(self.dir, "triggers.json")
        key = {"video_sha256": self.video_sha, "params": [event_detector.DEFAULT_CHANGE_THRESHOLD,
               event_detector.DEFAULT_SETTLE_THRESHOLD, event_detector.DEFAULT_SETTLE_SECONDS,
               event_detector.DEFAULT_COOLDOWN_SECONDS]}
        if os.path.exists(p):
            try:
                with open(p, encoding="utf-8") as f:
                    d = json.load(f)
                if d.get("key") and d["key"].get("video_sha256") == self.video_sha:
                    reasons_map = d.get("trigger_reasons") or {}
                    out = {}
                    for idx in d.get("triggers", []):
                        r = reasons_map.get(str(idx), "motion_settled")
                        out[int(idx)] = "continuous_motion_fallback" if r == "continuous_motion_fallback" else "motion_settled_trigger"
                    return out
            except Exception:
                pass
        sm = event_detector.EventTriggerStateMachine(max_motion_seconds=2.5, min_sample_diff=12.0)
        cap = cv2.VideoCapture(self.video_path)
        trig, trig_reasons, idx = [], {}, 0
        self.phase = "scanning video for motion-settled and continuous-motion triggers"
        while True:
            if self.stop_flag:
                break
            ok, frame = cap.read()
            if not ok:
                break
            dec = sm.update(frame, current_time=idx / self.fps)
            if dec["should_trigger"]:
                trig.append(idx)
                trig_reasons[str(idx)] = dec.get("trigger_reason") or "motion_settled"
            idx += 1
        cap.release()
        if not self.stop_flag:
            with open(p, "w", encoding="utf-8") as f:
                json.dump({"key": key, "triggers": trig, "trigger_reasons": trig_reasons}, f)
        return {
            int(i): ("continuous_motion_fallback" if trig_reasons.get(str(i)) == "continuous_motion_fallback" else "motion_settled_trigger")
            for i in trig
        }

    def trigger_frames(self):
        return sorted(self.trigger_frames_with_reasons().keys())

    def build_plan(self, cfg):
        if cfg.get("frames"):
            return [(int(i), "manual_selection") for i in sorted(set(cfg["frames"]))]
        cache = self.load_cache()
        if self.mode == "cached" and cache.get("plan"):
            # Replay exactly the keyframes (and reasons) of the run that produced this cache.
            return [(int(i), str(r)) for i, r in cache["plan"]]
        cached_frames = set()
        for k in cache.get("entries", {}).keys():
            if k.startswith(("g:", "t:")):
                try:
                    cached_frames.add(int(k.split(":")[1]))
                except (ValueError, IndexError):
                    pass
        if self.mode == "cached" and cached_frames:
            trig_map = self.trigger_frames_with_reasons()
            return [(f, trig_map.get(f, "cached_keyframe")) for f in sorted(cached_frames)]
        return self.auto_plan(cfg)

    def auto_plan(self, cfg):
        """
        Choose VLM keyframes without manual selection. Candidates (higher score first):
          track_person_interaction (a tracked object overlaps a person: pick-up / put-down),
          session_start / session_end, track_appear / track_disappear of watched object types,
          motion-settled triggers, then interval samples. Keyframes are kept >= 1 s apart.
        """
        last_frame = max(0, self.frame_count - 1)
        cands = []

        def add(t, score, reason):
            t = max(0.0, min(float(t), self.duration - 0.2))
            cands.append((score, min(last_frame, int(round(t * self.fps))), reason))

        add(1.0, 4, "session_start")
        add(self.duration - 0.7, 4, "session_end")
        for i, rsn in self.trigger_frames_with_reasons().items():
            cands.append((3, i, rsn))

        watch_heads = {w.strip().lower().split()[-1] for w in (cfg.get("watchlist") or []) if w.strip()}
        watch_heads |= {graph_memory.canonicalize_object_name(w).split()[-1]
                        for w in (cfg.get("watchlist") or []) if w.strip()}
        tracks = self.ensure_tracks()
        for ev in (tracks or {}).get("events", []):
            relevant = ev["label"].split()[-1] in watch_heads
            if ev["type"] == "person_interaction":
                add(ev["t"] + 0.3, 5 if relevant else 2.5, "track_person_interaction")
            elif ev["type"] == "appear":
                add(ev["t"] + 0.4, 3.5 if relevant else 1.5, "track_appear")
            elif ev["type"] == "disappear":
                add(ev["t"] - 0.1, 3.5 if relevant else 1.5, "track_disappear")

        step = int(cfg.get("interval_s", 6.0) * self.fps)
        if step > 0:
            for i in range(step, self.frame_count, step):
                cands.append((1, i, "interval_sample"))

        cap_n = int(cfg.get("max_frames", 10))
        min_gap = self.fps * 1.0
        chosen = {}
        for score, f, reason in sorted(cands, key=lambda c: (-c[0], c[1])):
            if len(chosen) >= cap_n:
                break
            if all(abs(f - g) >= min_gap for g in chosen):
                chosen[f] = reason
        return sorted(chosen.items())

    # ---------- run control
    def start(self, mode, cfg):
        with self.lock:
            if self.thread and self.thread.is_alive():
                raise RuntimeError("analysis already running for this session")
            self.mode, self.config = mode, cfg
            self.stop_flag = False
            self.pause_evt.set()
            self.revealed = True
            self.replay = False
            has_db = os.path.exists(self.db_path) and os.path.getsize(self.db_path) > 0
            rebuild = bool(cfg.get("refresh") or cfg.get("rebuild"))
            # If session is already completed with saved database and valid frames, and no rebuild was requested:
            if not rebuild and has_db and len(self.frames) > 0 and all(f.get("status") in ("ok", "cached") for f in self.frames):
                self.replay = True
                self.status = "done"
                self.phase = "finished"
                self.current_stage = "recall_ready"
                self.frames_done = len(self.frames)
                self.total_frames_planned = len(self.frames)
                self.save_meta()
                return
            self.status, self.phase = "running", "starting"
            self.errors = []
            if rebuild:
                self.frames = []
                self.frames_done = 0
                self.last_t = None
            else:
                self.frames_done = len(self.frames)
            self.run_new_calls, self.run_cache_hits = 0, 0
            self.plan = []
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()

    def pause(self):
        if self.status == "running":
            self.pause_evt.clear()
            self.status = "paused"

    def resume(self):
        if self.status == "paused":
            self.status = "running"
            self.pause_evt.set()

    def stop(self):
        if self.thread and self.thread.is_alive():
            self.stop_flag = True
            self.pause_evt.set()
            self.status = "stopping"

    def _read_frame(self, idx):
        """Read frame `idx`; if it cannot be decoded (truncated / undecodable tail), use the nearest earlier one."""
        cap = cv2.VideoCapture(self.video_path)
        try:
            for back in (0, 1, 2, 3, 5, 8, 12, 20, 30):
                j = max(0, idx - back)
                cap.set(cv2.CAP_PROP_POS_FRAMES, j)
                ok, frame = cap.read()
                if ok:
                    return frame
        finally:
            cap.release()
        raise RuntimeError(f"could not read frame {idx}")

    def _run(self):
        try:
            cfg, mode = self.config, self.mode
            allow_new = mode == "real"
            # Protect existing session database and metadata with safety backups
            if os.path.exists(self.db_path):
                try:
                    shutil.copy2(self.db_path, self.db_path + ".bak")
                except Exception:
                    pass
            if os.path.exists(self._meta_path()):
                try:
                    shutil.copy2(self._meta_path(), self._meta_path() + ".bak")
                except Exception:
                    pass
            # Only if the user explicitly requested a refresh/rebuild, reset the database
            if cfg.get("refresh") or cfg.get("rebuild"):
                for p in (self.db_path, self.db_path + "-journal"):
                    if os.path.exists(p):
                        os.remove(p)
            self.current_stage = "event_detection"
            plan = self.build_plan(cfg)
            if self.stop_flag:
                self.status = "stopped"; self.save_meta(); return
            self.plan = plan
            self.total_frames_planned = len(plan)
            cache = self.load_cache()
            if allow_new:
                cache["plan"] = [[int(i), r] for i, r in plan]
                self.save_cache(cache)
            # Pre-flight Ollama availability check if any planned frame will require a new VLM call
            if allow_new:
                needs_live_vlm = bool(cfg.get("refresh")) or any(
                    f"g:{idx}" not in cache["entries"] for idx, _ in plan
                )
                if needs_live_vlm:
                    self.current_stage = "vlm_analysis"
                    self.phase = "verifying local Ollama VLM availability"
                    ok_ollama, msg_ollama = vlm_to_memory.check_ollama_available()
                    if not ok_ollama:
                        self.errors.append({"frame": None, "t": None, "error": msg_ollama})
                        self.status = "error"
                        self.phase = msg_ollama
                        self.save_meta()
                        return
            elif not cache.get("entries"):
                msg_no_cache = (
                    "No cached VLM results exist for this video yet. Switch data mode to "
                    "'Real analysis (new VLM calls)' and ensure local Ollama is running."
                )
                self.errors.append({"frame": None, "t": None, "error": msg_no_cache})
                self.status = "error"
                self.phase = msg_no_cache
                self.save_meta()
                return
            current = {"idx": None, "rec": None}
            consecutive_err = 0

            def general(path):
                key = f"g:{current['idx']}"
                ent = cache["entries"].get(key)
                if ent and not (cfg.get("refresh") and allow_new):
                    self.run_cache_hits += 1
                    current["rec"]["general_source"] = "cached"
                    return ent["result"]
                if not allow_new:
                    current["rec"]["general_source"] = "skipped_no_cache"
                    raise LookupError("no valid cached result and new VLM calls are disabled (cached mode)")
                t0 = time.perf_counter()
                res = vlm_to_memory.analyze_image(path)
                self.run_new_calls += 1; self.total_new_calls += 1
                cache["entries"][key] = {"result": res, "seconds": round(time.perf_counter() - t0, 2),
                                         "created": datetime.now().astimezone().isoformat(timespec="seconds")}
                self.save_cache(cache)
                current["rec"]["general_source"] = "new"
                return res

            def targeted(path, obj):
                key = f"t:{current['idx']}:{_norm(obj)}"
                ent = cache["entries"].get(key)
                if ent and not (cfg.get("refresh") and allow_new):
                    self.run_cache_hits += 1
                    current["rec"]["targeted_sources"][obj] = "cached"
                    return ent["result"]
                if not allow_new:
                    current["rec"]["targeted_sources"][obj] = "skipped_no_cache"
                    return {"valid": False, "visible": None, "object_name": obj, "state": "uncertain",
                            "location": None, "image_position": None, "evidence": "",
                            "reason": "no_cached_result_new_vlm_disabled"}
                t0 = time.perf_counter()
                res = vlm_to_memory.verify_object_in_image(path, obj)
                self.run_new_calls += 1; self.total_new_calls += 1
                cache["entries"][key] = {"result": res, "seconds": round(time.perf_counter() - t0, 2),
                                         "created": datetime.now().astimezone().isoformat(timespec="seconds")}
                self.save_cache(cache)
                current["rec"]["targeted_sources"][obj] = "new"
                return res

            watch = tuple(cfg.get("watchlist") or ())
            exits = [x for x in track_exits(self.load_tracks()) if x["kind"] == "carried_out_of_view"]

            def names_for(t_kf):
                """Watchlist plus remembered objects whose tracker box disappeared shortly before this keyframe."""
                names = list(watch)
                if not exits:
                    return tuple(names)
                try:
                    with graph_memory._connect(self.db_path) as c:
                        known = [r["label"] for r in c.execute("SELECT label FROM graph_nodes WHERE node_type = 'OBJECT'")]
                except Exception:
                    known = []
                for x in exits:
                    if not (t_kf - REMOVAL_LOOKBACK_S <= x["t"] <= t_kf) or x["label"] not in CARRYABLE_CLASSES:
                        continue
                    for lbl in known:
                        head = (graph_memory.canonicalize_object_name(lbl) or "").split()[-1:] or [""]
                        classes = TRACK_CLASSES_FOR.get(head[0], set()) - {"handbag"}
                        if x["label"] in classes and not any(
                                graph_memory._names_are_compatible_same_object(lbl, w) for w in names):
                            names.append(lbl)
                return tuple(names)


            tracks_doc = self.load_tracks()

            def analyze_fn(path):
                current["names"] = names_for(current["idx"] / self.fps)
                res = vlm_to_memory.analyze_image_with_watchlist(
                    path, watchlist=current["names"], general_fn=general, targeted_fn=targeted)
                res = postprocess_vlm_result(res, current["idx"] / self.fps, tracks_doc, explicit_watch=watch)
                current["rec"]["rejected_observations"] = res.get("rejected_observations", [])
                # Filter out general observations where the location is held/carried by a person
                # and convert them into held/carried movement verification checks so GraphRAG
                # records a MOVEMENT_EVENT instead of a static surface LOCATION node.
                resting_obs = []
                extra_checks = list(res.get("targeted_checks") or [])
                for item in res.get("observations") or []:
                    loc_val = (item.get("location") or "").strip()
                    if _is_held_location(loc_val):
                        obj_n = (item.get("object_name") or "").strip()
                        desc_n = (item.get("description") or "").strip()
                        already_carried = any(
                            isinstance(c.get("verification"), dict)
                            and c["verification"].get("state") == "held/carried"
                            and graph_memory._names_are_compatible_same_object(
                                c.get("object_name", ""), obj_n
                            )
                            for c in extra_checks
                        )
                        if not already_carried and obj_n:
                            extra_checks.append({
                                "object_name": obj_n,
                                "triggered": True,
                                "reason": "detected_held_in_general_enumeration",
                                "verification": {
                                    "valid": True,
                                    "visible": True,
                                    "object_name": obj_n,
                                    "state": "held/carried",
                                    "location": loc_val,
                                    "evidence": desc_n or f"Observed {loc_val}",
                                    "reason": "ok",
                                },
                            })
                    else:
                        resting_obs.append(item)
                res["observations"] = resting_obs
                res["targeted_checks"] = extra_checks
                return res

            pipe = event_detector.EventMemoryPipeline(
                db_path=self.db_path, monitored_location=None, scene_continuity=False,
                snapshot_path=None, analyze_fn=analyze_fn)

            last_analyzed_small = None
            for idx, reason in plan:
                self.pause_evt.wait()
                if self.stop_flag:
                    break
                t = round(idx / self.fps, 3)
                self.phase = f"analyzing frame {idx} (t={t}s)"
                rec = {"frame": idx, "t": t, "reason": reason, "general_source": None,
                       "targeted_sources": {}, "status": None, "observations": [],
                       "targeted_checks": [], "carried_events": [], "error": None}
                current["idx"], current["rec"] = idx, rec
                img = os.path.join(self.dir, "frames", f"frame_{idx:05d}.jpg")
                out = {}
                try:
                    raw_frame = self._read_frame(idx)
                    # Duplicate / near-identical frame suppression for newly sampled uncached frames
                    cur_small = event_detector.preprocess_frame(raw_frame) if raw_frame is not None else None
                    has_cached_frame = f"g:{idx}" in cache["entries"]
                    if (
                        last_analyzed_small is not None
                        and cur_small is not None
                        and not has_cached_frame
                        and not reason.startswith(("manual", "track_", "session_"))
                        and float(cv2.absdiff(cur_small, last_analyzed_small).mean()) < DUPLICATE_FRAME_DIFF_THRESHOLD
                    ):
                        rec["status"] = "skipped_duplicate_frame"
                        rec["general_source"] = "skipped_duplicate"
                        existing_map = {f["frame"]: f for f in self.frames}
                        existing_map[idx] = rec
                        self.frames = sorted(existing_map.values(), key=lambda x: x["frame"])
                        self.frames_done = len(self.frames)
                        self.last_t = max((f["t"] for f in self.frames), default=t)
                        self.save_meta()
                        continue
                    last_analyzed_small = cur_small
                    if not os.path.exists(img):
                        cv2.imwrite(img, raw_frame)
                    self.current_stage = "yolo_detection"
                    try:
                        yolo_store = self.load_yolo_detections()
                        existing_yolo = yolo_store.get("frames", {}).get(str(idx))
                        if existing_yolo is None or cfg.get("refresh"):
                            yolo_res = yolo_detector.detect_bottle_in_frame(img, frame_idx=idx, timestamp_s=t)
                            yolo_store["class_filter"] = "bottle (COCO class 39), book (COCO class 73)"
                            yolo_store.setdefault("frames", {})[str(idx)] = yolo_res
                            self.save_yolo_detections(yolo_store)
                    except Exception as yolo_err:
                        rec["yolo_warning"] = str(yolo_err)
                    self.current_stage = "vlm_analysis"
                    pipe.snapshot_path = img
                    out = pipe.process_triggered_snapshot(
                        frame=None, trigger_reason=reason, change_score=0.0, timestamp=iso_at(t))
                    self.current_stage = "structured_memory"
                    self.current_stage = "graphrag_update"
                    rec["status"] = out["status"]
                    if out["status"] == "vlm_error":
                        rec["error"] = out.get("error", "malformed VLM result")
                    if out.get("save_errors"):
                        rec["save_errors"] = out["save_errors"]
                        for msg in out["save_errors"]:
                            self.errors.append({"frame": idx, "t": t, "error": "memory write failed: " + msg})
                except Exception as e:  # never crash the worker
                    rec["status"], rec["error"] = "error", repr(e)
                # collect the exact evidence the pipeline used
                try:
                    g = cache["entries"].get(f"g:{idx}")
                    if g:
                        rec["observations"] = g["result"].get("observations", [])
                    for obj in current.get("names", watch):
                        ent = cache["entries"].get(f"t:{idx}:{_norm(obj)}")
                        if ent and (rec["targeted_sources"].get(obj) in ("new", "cached")):
                            v = ent["result"]
                            rec["targeted_checks"].append({
                                "object": obj, "valid": v.get("valid"), "visible": v.get("visible"),
                                "state": v.get("state"), "location": v.get("location"),
                                "evidence": v.get("evidence"), "reason": v.get("reason"),
                                "source": rec["targeted_sources"][obj]})
                    if out.get("carried_events"):
                        rec["carried_events"] = out["carried_events"]
                except Exception:
                    pass
                if rec["general_source"] == "skipped_no_cache":
                    rec["status"], rec["error"] = "skipped_no_cache", None  # expected in cached mode
                elif rec["status"] in ("vlm_error", "error"):
                    consecutive_err += 1
                    self.errors.append({"frame": idx, "t": t, "error": rec["error"]})
                else:
                    consecutive_err = 0
                existing_map = {f["frame"]: f for f in self.frames}
                existing_map[idx] = rec
                self.frames = sorted(existing_map.values(), key=lambda x: x["frame"])
                self.frames_done = len(self.frames)
                self.last_t = max((f["t"] for f in self.frames), default=t)
                self.save_meta()
                if consecutive_err >= 2:
                    self.phase = "aborted after 2 consecutive failures"
                    self.status = "error"; self.save_meta(); return
            try:
                for later, earlier, gap in graph_memory.link_possible_duplicate_objects(self.db_path):
                    print(f"[GRAPH] possible duplicate objects (not merged): '{later}' ~ '{earlier}' ({gap}s apart)")
            except Exception as e:
                self.errors.append({"frame": None, "t": None, "error": "duplicate linking failed: " + repr(e)})
            self.status = "stopped" if self.stop_flag else "done"
            self.phase = "finished" if self.status == "done" else "stopped by user"
            if self.status == "done":
                self.current_stage = "recall_ready"
            self.save_meta()
        except Exception as e:
            self.errors.append({"frame": None, "t": None, "error": repr(e)})
            self.status, self.phase = "error", "failed"
            self.save_meta()

    # ---------- reading results
    def stages_list(self):
        has_db = os.path.exists(self.db_path) and os.path.getsize(self.db_path) > 0
        has_frames = len(self.frames) > 0
        if self.status in ("done", "finished_previous_run") and has_db and has_frames:
            return [{"key": k, "label": lbl, "state": "done"} for k, lbl in PIPELINE_STAGE_DEFS]
        if self.status == "idle" and not has_frames:
            out = []
            for idx, (k, lbl) in enumerate(PIPELINE_STAGE_DEFS):
                out.append({"key": k, "label": lbl, "state": "done" if idx == 0 else "pending"})
            return out
        # Cumulative, honest progress of a live run: a stage is 'done' only once its work has completed.
        finished = self.status == "done"
        errored = self.status == "error"
        n_ok = sum(1 for f in self.frames if f.get("status") == "ok")
        states = {
            "video_loading": "done",
            "event_detection": "done" if self.plan else "active",
            "yolo_detection": ("done" if self.tracks_status == "done"
                               else "error" if self.tracks_status == "error" else "active"),
            "vlm_analysis": "done" if finished else ("active" if self.plan else "pending"),
            "structured_memory": "done" if finished else ("active" if n_ok else "pending"),
            "graphrag_update": "done" if finished else ("active" if n_ok else "pending"),
            "recall_ready": "done" if finished else "pending",
        }
        if errored:
            states[self.current_stage] = "error"
        if self.status in ("stopped", "interrupted"):
            for k in states:
                if states[k] == "active":
                    states[k] = "pending"
        return [{"key": k, "label": lbl, "state": states[k]} for k, lbl in PIPELINE_STAGE_DEFS]

    def status_dict(self):
        d = self._status_dict_raw()
        if not self.revealed:
            # Unknown video: nothing about earlier analyses of this file is exposed.
            d.update({"status": "not_analysed", "phase": "", "frames_planned": 0, "frames_done": 0,
                      "processed_t": None, "errors": [], "config": {}, "mode": None, "vlm_calls_this_run": 0,
                      "cache_hits_this_run": 0, "stages": [{"key": k, "label": lbl, "state": "done" if i == 0 else "pending"}
                                                           for i, (k, lbl) in enumerate(PIPELINE_STAGE_DEFS)],
                      "current_stage": "video_loading"})
        d["revealed"] = self.revealed
        d["replay"] = self.replay
        return d

    def _status_dict_raw(self):
        has_db = os.path.exists(self.db_path) and os.path.getsize(self.db_path) > 0
        is_prepared = has_db and len(self.frames) > 0 and all(f.get("status") in ("ok", "cached") for f in self.frames)
        v_spec = VALIDATED_DEMO_BY_SID.get(self.id)
        return {
            "session_id": self.id, "filename": self.filename, "video_sha256": self.video_sha,
            "duration": self.duration, "fps": self.fps, "width": self.width, "height": self.height,
            "frame_count": self.frame_count, "status": self.status, "mode": self.mode,
            "phase": self.phase, "current_stage": self.current_stage, "stages": self.stages_list(),
            "frames_planned": self.total_frames_planned, "frames_done": self.frames_done,
            "processed_t": self.last_t, "vlm_calls_this_run": self.run_new_calls,
            "cache_hits_this_run": self.run_cache_hits, "vlm_calls_lifetime": self.total_new_calls,
            "analysis_version": analysis_version(), "errors": self.errors, "config": self.config,
            "prepared_session": is_prepared, "validated_dataset": bool(v_spec),
            "default_watchlist": (v_spec["default_watchlist"] if v_spec else (self.config.get("watchlist") or ["black water bottle"])),
            "dataset_title": v_spec["title"] if v_spec else None,
            "tracking": {"status": self.tracks_status, "progress": self.tracks_progress, "error": self.tracks_error},
        }

    def _frame_for_t(self, t):
        for r in self.frames:
            if abs(r["t"] - t) < 0.002:
                return r
        return None

    def analysis(self):
        yolo_store = self.load_yolo_detections()
        yolo_frames = yolo_store.get("frames", {})
        enriched_frames = []
        for r in self.frames:
            rc = dict(r)
            y_entry = yolo_frames.get(str(r.get("frame")))
            rc["yolo"] = y_entry if y_entry is not None else {
                "frame": r.get("frame"),
                "t": r.get("t"),
                "width": 1024,
                "height": 576,
                "model": yolo_store.get("model", "yolo26n.pt"),
                "detections": [],
            }
            enriched_frames.append(rc)
        out = {"session_id": self.id, "duration": self.duration, "status": self.status,
               "processed_t": self.last_t, "objects": [], "events": [], "graph": {"nodes": [], "edges": []},
               "frames": [], "yolo_detections": yolo_store, "data_source": "none"}
        srcs = set()
        for r in self.frames:
            if r["general_source"]:
                srcs.add(r["general_source"])
            srcs.update(s for s in r["targeted_sources"].values())
        srcs &= {"new", "cached"}
        out["data_source"] = "mixed" if len(srcs) == 2 else (next(iter(srcs)) if srcs else "none")
        out["frames"] = enriched_frames
        if not os.path.exists(self.db_path):
            return out
        conn = sqlite3.connect("file:" + self.db_path.replace(os.sep, "/") + "?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        try:
            nodes = {r["node_id"]: dict(r) for r in conn.execute("SELECT * FROM graph_nodes ORDER BY rowid")}
            edges = [dict(r) for r in conn.execute("SELECT source_id, relation, target_id, created_at FROM graph_edges ORDER BY id")]
        except sqlite3.Error:
            conn.close(); return out
        conn.close()
        obj_of, loc_of, resolved_by, evt_from, evt_obj, moved_from = {}, {}, {}, {}, {}, {}
        for e in edges:
            if e["relation"] == "HAS_OBSERVATION": obj_of[e["target_id"]] = e["source_id"]
            elif e["relation"] == "OBSERVED_AT": loc_of[e["source_id"]] = e["target_id"]
            elif e["relation"] == "RESULTED_IN": resolved_by[e["source_id"]] = e["target_id"]
            elif e["relation"] == "FOLLOWED_BY": evt_from[e["target_id"]] = e["source_id"]
            elif e["relation"] == "HAS_MOVEMENT_EVENT": evt_obj[e["target_id"]] = e["source_id"]
            elif e["relation"] == "MOVED_FROM": moved_from[e["source_id"]] = e["target_id"]
        resolved = set(resolved_by.values())

        # One PERSON entity per person node (clothing are WEARING attributes, not objects).
        out_objs = []
        for n in nodes.values():
            if n["node_type"] == "PERSON":
                clothing = [nodes[e["target_id"]]["label"] for e in edges
                            if e["source_id"] == n["node_id"] and e["relation"] == "WEARING" and e["target_id"] in nodes]
                maybe = [e["target_id"] for e in edges
                         if e["source_id"] == n["node_id"] and e["relation"] == "POSSIBLY_SAME_AS"]
                clothing_t = [{"label": nodes[e["target_id"]]["label"], "t": t_of(e["created_at"])} for e in edges
                              if e["source_id"] == n["node_id"] and e["relation"] == "WEARING" and e["target_id"] in nodes]
                out_objs.append({"id": n["node_id"], "label": n["label"], "is_person": True, "clothing": clothing,
                                 "clothing_t": clothing_t,
                                 "first_t": t_of(n["timestamp"]), "identity_uncertain": bool(maybe),
                                 "possibly_same_as": [nodes[m]["label"] for m in maybe if m in nodes]})
        for n in nodes.values():
            if n["node_type"] == "OBJECT":
                out_objs.append({"id": n["node_id"], "label": n["label"]})
        out["objects"] = out_objs

        def src_for(rec, evidence):
            if evidence in ("tracker_removed_with_person", "tracker_suspected_removed"):
                return "tracker + vlm"   # detected by the tracker, confirmed by a VLM 'not visible' check
            if not rec: return "unknown"
            if evidence == "vlm_targeted_verification":
                return next(iter(rec["targeted_sources"].values()), "unknown")
            return rec["general_source"] or "unknown"

        events = []
        for nid, n in nodes.items():
            if n["node_type"] == "OBSERVATION":
                t = t_of(n["timestamp"]); rec = self._frame_for_t(t)
                loc = nodes.get(loc_of.get(nid), {}).get("label")
                events.append({"t": t, "type": "observation", "node_id": nid, "object": obj_of.get(nid), "location": loc,
                               "evidence": n["evidence_type"], "confidence": n["confidence"],
                               "resolves_movement": nid in resolved,
                               "note": (n["description"] or "").strip() or f"observed at {loc}",
                               "source": src_for(rec, n["evidence_type"]), "frame": rec and rec["frame"],
                               "trigger_reason": rec and rec["reason"]})
            elif n["node_type"] == "MOVEMENT_EVENT":
                t = t_of(n["timestamp"]); rec = self._frame_for_t(t)
                src_obs = evt_from.get(nid)
                from_loc_id = moved_from.get(nid) or loc_of.get(src_obs)
                loc_from = nodes.get(from_loc_id, {}).get("label")
                ev_type = {"vlm_targeted_verification": "carried", "tracker_removed_with_person": "carried", "inferred_location_change": "relocated",
                           "tracker_suspected_removed": "suspected_movement"}.get(
                    n["evidence_type"], "suspected_movement")
                res_obs = resolved_by.get(nid)
                res_loc_id = loc_of.get(res_obs) if res_obs else None
                events.append({"t": t, "type": ev_type, "node_id": nid,
                               "object": evt_obj.get(nid) or obj_of.get(src_obs), "from": loc_from,
                               "evidence": n["evidence_type"], "confidence": n["confidence"],
                               "note": n["description"] or "Movement detected; destination unknown.",
                               "resolved_t": t_of(nodes[res_obs]["timestamp"]) if res_obs in nodes else None,
                               "resolved_location": nodes.get(res_loc_id, {}).get("label") if res_loc_id else None,
                               "returned": bool(res_loc_id and res_loc_id == from_loc_id),
                               "source": src_for(rec, n["evidence_type"]), "frame": rec and rec["frame"],
                               "trigger_reason": rec and rec["reason"]})
        lbl = {o["id"]: o["label"] for o in out["objects"]}
        for r in self.frames:
            for c in r.get("targeted_checks", []):
                if c.get("valid") and c.get("visible") is False:
                    oid = next((o["id"] for o in out["objects"] if not o.get("is_person")
                                and graph_memory._names_are_compatible_same_object(c["object"], o["label"])),
                               "obj:" + _norm(graph_memory.canonicalize_object_name(c["object"]) or c["object"]))
                    if oid not in lbl:
                        out["objects"].append({"id": oid, "label": c["object"]}); lbl[oid] = c["object"]
                    events.append({"t": r["t"], "type": "not_visible", "object": oid, "evidence": "vlm_targeted_verification",
                                   "confidence": None, "note": f"{c['object']} not visible in checked frame at {round(r['t'], 2)}s (single frame; not proof the object was removed).",
                                   "source": c.get("source") or "cached", "frame": r["frame"], "trigger_reason": r["reason"]})
        events.sort(key=lambda e: (e["t"], {"observation": 0, "carried": 1, "suspected_movement": 1, "relocated": 1, "not_visible": 2}[e["type"]]))
        out["events"] = events
        # graph nodes/edges with video-relative t
        timed = ("OBSERVATION", "MOVEMENT_EVENT", "PERSON", "ATTRIBUTE")
        first_t = {}
        for e in edges:
            if e["source_id"] not in nodes or e["target_id"] not in nodes:
                continue
            for a, b in ((e["source_id"], e["target_id"]), (e["target_id"], e["source_id"])):
                if nodes[a]["node_type"] in ("OBJECT", "LOCATION") and nodes[b]["node_type"] in ("OBSERVATION", "MOVEMENT_EVENT"):
                    tt = t_of(nodes[b]["timestamp"])
                    first_t[a] = min(first_t.get(a, tt), tt)
        for nid, n in nodes.items():
            t = t_of(n["timestamp"]) if n["node_type"] in timed else first_t.get(nid)
            out["graph"]["nodes"].append({"id": nid, "type": n["node_type"], "label": n["label"], "t": t,
                                          "evidence": n["evidence_type"], "desc": n["description"],
                                          "conf": n["confidence"]})
        out["graph"]["edges"] = edges
        return out

    # ---------- recall-backed search
    def search(self, q, at_t=None):
        if not os.path.exists(self.db_path):
            return {"status": "no_memory", "message": "No analysis results yet for this video."}
        A = self.analysis()
        text = q.lower()
        # Natural language query timestamp support (e.g. "at 10 seconds", "at 10s", "at t=10s")
        m_time = re.search(r"\bat\s+(?:t\s*=\s*)?(\d+(?:\.\d+)?)\s*(?:s|sec|secs|second|seconds)\b", text)
        query_t = float(m_time.group(1)) if m_time else None
        effective_at_t = query_t if query_t is not None else at_t
        norm_text = text
        for pattern, repl in graph_memory.NAME_SYNONYMS:
            norm_text = re.sub(pattern, repl, norm_text)
        fam = lambda w: graph_memory.COLOR_FAMILIES.get(w, w)
        qtok = {fam(w) for w in re.findall(r"[a-z0-9]+", norm_text)}
        stop = {"the", "a", "an", "of", "my"}
        qmods = qtok & graph_memory.DISTINGUISHING_MODIFIERS
        qsing = {graph_memory.singular(w) for w in qtok}
        object_heads = {o["label"].split()[-1] for o in A["objects"] if not o.get("is_person") and o["label"].split()}

        # Person / clothing questions are answered from PERSON -WEARING-> ATTRIBUTE nodes only.
        person_words = {"person", "people", "persons", "woman", "man", "girl", "boy", "who", "wearing", "wear", "wore", "clothes",
                        "clothing", "p1", "p2", "p3"}
        if qtok & person_words and not (qtok & object_heads):
            ref_t = effective_at_t if effective_at_t is not None else self.last_t
            people = graph_memory.get_person_attributes(
                db_path=self.db_path, up_to=iso_at(ref_t) if ref_t is not None else None)
            if not people:
                return {"status": "not_found",
                        "message": "No person has been recorded in memory up to this point of the video."}
            def describe(p):
                worn = ", ".join(p["clothing"]) if p["clothing"] else "no clothing details recorded"
                maybe = f" (identity uncertain: possibly the same as {', '.join(p['possibly_same_as'])})" \
                    if p["possibly_same_as"] else ""
                return f"{p['label']}, first seen at t={t_of(p['first_seen'])}s, wearing: {worn}{maybe}"
            if qtok & {"same", "different", "distinct", "identical", "definitely", "differ"}:
                return identity_answer(self, people, round(float(ref_t), 3) if ref_t is not None else None)
            wanted = {graph_memory.singular(w) for w in qtok} - {graph_memory.singular(w) for w in person_words} - {
                "which", "what", "was", "were", "is", "the", "a", "an", "of", "that", "and", "in", "who", "wearing"}
            if wanted and qtok & {"wearing", "wear", "wore"}:
                hits = [p for p in people if wanted <= {graph_memory.singular(w) for c in p["clothing"] for w in re.findall(r"[a-z0-9]+", c.lower())}]
                if hits:
                    head = "; ".join(f"{p['label']} was wearing {', '.join(p['clothing'])}"
                                     + (f" (identity uncertain: possibly the same as {', '.join(p['possibly_same_as'])})" if p["possibly_same_as"] else "")
                                     for p in hits)
                    return {"status": "ok", "object": hits[0]["label"], "intent": "person", "headline": head,
                            "details": [f"Evidence: {h['person_id']} -WEARING-> {', '.join(h['clothing'])} (first described t={t_of(h['first_seen'])}s or later)" for h in hits],
                            "confirmation_status": "attribute recorded on the PERSON entity",
                            "memory_covers_up_to_t": round(float(ref_t), 3) if ref_t is not None else None,
                            "recall": {"last_observed_location": None, "clothing": hits[0]["clothing"]},
                            "disclaimer": "Memory reflects only the frames analysed so far."}
                return {"status": "not_found", "message": "No recorded person is described as wearing that up to this point of the video."}
            confirmed = [p for p in people if not p["possibly_same_as"]]
            if len(people) == 1:
                head = "One person recorded: " + describe(people[0])
            else:
                head = (f"{len(people)} person entities recorded ({len(confirmed)} confirmed distinct, "
                        f"{len(people) - len(confirmed)} with uncertain identity)")
            return {
                "status": "ok", "object": people[0]["label"], "intent": "person", "headline": head,
                "details": [describe(p) for p in people] + [
                    "Clothing is stored as WEARING attributes of a PERSON entity, not as separate objects.",
                    "Tracker ids are not identities: a person leaving and re-entering keeps the same PERSON "
                    "entity only when appearance matching is reliable; otherwise the identity is marked uncertain.",
                ],
                "confirmation_status": f"{len(people)} person entit{'y' if len(people) == 1 else 'ies'} in memory",
                "memory_covers_up_to_t": round(float(ref_t), 3) if ref_t is not None else None,
                "recall": {"last_observed_location": None, "clothing": people[0]["clothing"],
                           "people": [{"label": p["label"], "clothing": p["clothing"],
                                       "possibly_same_as": p["possibly_same_as"]} for p in people]},
                "disclaimer": "Memory reflects only the frames analyzed so far.",
            }

        full, head = [], []
        for o in A["objects"]:
            if o.get("is_person"):
                continue
            toks = [fam(w) for w in re.findall(r"[a-z0-9]+", o["label"].lower()) if w not in stop]
            if not toks:
                continue
            omods = set(toks) & graph_memory.DISTINGUISHING_MODIFIERS
            stoks = [graph_memory.singular(w) for w in toks]
            if all(w in qsing for w in stoks):
                full.append((len(toks), o))
            elif stoks[-1] in qsing and not (qmods - omods):
                head.append(o)
        if full:
            best = max(n for n, _ in full)
            cands = [o for n, o in full if n == best]
        else:
            cands = head
        if not cands:
            return {"status": "not_found", "message": "No remembered object matches that question."}
        if len(cands) > 1:
            with graph_memory._connect(self.db_path) as _c:
                _links = {frozenset((r[0], r[1])) for r in _c.execute(
                    "SELECT source_id, target_id FROM graph_edges WHERE relation = 'POSSIBLY_SAME_AS'")}
            _ids = [o["id"] for o in cands]
            if all(frozenset((a, b)) in _links for i, a in enumerate(_ids) for b in _ids[i + 1:]):
                _ref = iso_at(float(effective_at_t)) if effective_at_t is not None else (iso_at(self.last_t) if self.last_t is not None else None)
                parts, lines, best = [], [], None
                for o in cands:
                    with redirect_stdout(io.StringIO()):
                        r = recall.recall_object(o["label"], db_path=self.db_path, reference_time=_ref)
                    if isinstance(r, dict) and r.get("status") == "ok":
                        lt = r["history"][-1]
                        parts.append(f"'{r['object_name']}': last observed {r['last_observed_location']} at t={t_of(lt['observed_at'])}s")
                        lines.append(f"Evidence: {lt['observation_id']} @ t={t_of(lt['observed_at'])}s [{lt['evidence_type']}] for '{r['object_name']}'")
                        if best is None or lt["observed_at"] > best[0]:
                            best = (lt["observed_at"], r)
                if parts:
                    lines.append("The graph links these entries with POSSIBLY_SAME_AS but did NOT merge them: the evidence is not strong enough to say it is one object.")
                    r = best[1]
                    return {"status": "ok", "object": " / ".join(o["label"] for o in cands), "intent": "last",
                            "headline": "Possibly the same object, recorded as separate entries — " + "; ".join(parts),
                            "details": lines, "confirmation_status": "possible duplicate entries (not merged)",
                            "memory_covers_up_to_t": round(float(effective_at_t), 3) if effective_at_t is not None else self.last_t,
                            "recall": {"last_observed_location": r["last_observed_location"], "previously_observed_location": r["previously_observed_location"],
                                       "newly_observed_location": r["newly_observed_location"], "suspected_movement": r["suspected_movement"],
                                       "destination_status": r["destination_status"], "freshness_tier": r["freshness_tier"],
                                       "effective_confidence": r["effective_confidence"], "observation_count": r["observation_count"]},
                            "disclaimer": "Memory reflects only the frames analysed so far; it is not proof of current location."}
            return {"status": "ambiguous", "matching_objects": [o["label"] for o in cands],
                    "message": "Multiple remembered objects match. Name one specifically."}
        label = cands[0]["label"]
        ref = iso_at(float(effective_at_t)) if effective_at_t is not None else (iso_at(self.last_t) if self.last_t is not None else None)
        res = recall.recall_object(label, db_path=self.db_path, reference_time=ref)
        if isinstance(res, dict) and res.get("status") == "ambiguous":
            return {
                "status": "ambiguous",
                "matching_objects": res.get("matching_objects") or [label],
                "message": res.get("message") or "Multiple remembered objects match. Name one specifically.",
                "object": label,
            }
        if not isinstance(res, dict) or res.get("status") != "ok":
            return {"status": (res or {}).get("status", "error"), "message": (res or {}).get("message") or "Recall did not return a result.", "object": label}
        hist = res["history"]
        last = hist[-1]
        if re.search(r"previous|before|earlier|used to|prior", text):
            intent = "previous"
        elif re.search(r"carried|out of view|left the|picked up|taken", text):
            intent = "carried"
        elif re.search(r"confirm", text):
            intent = "confirmed"
        elif re.search(r"move|moved|movement|still|current|missing", text):
            intent = "movement"
        else:
            intent = "last"
        _lk = lambda h: graph_memory._loc_key_of_node(h.get("location_node_id"))
        # a different PLACE, judged like the graph does (near/under the same furniture is the same place)
        earlier = [h for h in hist[:-1] if not graph_memory.same_place(_lk(h), _lk(last))]
        _pending = [e for h in hist for e in h["movement_events"] if e["resulted_in_observation_id"] is None]
        details = []
        if intent == "previous":
            if earlier:
                h = earlier[-1]
                head = f"Previously observed: {h['location']} at t={t_of(h['observed_at'])}s"
                details.append(f"Evidence: {h['observation_id']} @ t={t_of(h['observed_at'])}s [{h['evidence_type']}]")
            elif _pending:
                head = (f"Before it was moved it was at {last['location']} (last reliable location, t={t_of(last['observed_at'])}s). "
                        "It has been moved and its new location is still unknown.")
                details.append(f"Evidence: {last['observation_id']} -FOLLOWED_BY-> {_pending[-1]['event_id']} [{_pending[-1]['evidence_type']}] (destination unknown)")
            else:
                head = "No earlier, different location is recorded."
        elif intent == "carried":
            evs = [(h, e) for h in hist for e in h["movement_events"]]
            if not evs:
                head = f"No movement of the {res['object_name']} is recorded; every observation so far is at {last['location']}."
            else:
                h, e = evs[-1]
                phrase = EVENT_PHRASES.get(e["evidence_type"], e["evidence_type"])
                seen_leaving = e["evidence_type"] in ("tracker_removed_with_person",)
                if seen_leaving:
                    head = f"Yes — the {res['object_name']} {phrase} at t={t_of(e['timestamp'])}s."
                elif e["evidence_type"] == "inferred_location_change":
                    head = (f"Not observed being carried. The {res['object_name']} {phrase}: it was at "
                            f"{h['location']} (t={t_of(h['observed_at'])}s) and later at {e['resulted_in_location']}.")
                else:
                    head = f"Possibly — the {res['object_name']} {phrase} (t={t_of(e['timestamp'])}s)."
                if e["resulted_in_observation_id"] is None:
                    head += " Its new location is still unknown."
            for h, e in evs:
                details.append(f"Evidence: {h['observation_id']} @ t={t_of(h['observed_at'])}s ({h['location']}) -FOLLOWED_BY-> {e['event_id']} "
                               f"@ t={t_of(e['timestamp'])}s [{e['evidence_type']}]"
                               + (f" -RESULTED_IN-> {e['resulted_in_observation_id']} ({e['resulted_in_location']})" if e["resulted_in_observation_id"] else " (destination unknown)"))
            details.append("A single-frame absence is not treated as proof of removal; only tracker-confirmed exits create 'left the field of view' events.")
        elif intent == "confirmed":
            unresolved = [e for h in hist for e in h["movement_events"] if e["resulted_in_observation_id"] is None]
            if unresolved:
                head = (f"No. The {res['object_name']} left {hist[-1]['location']} and has not been observed again; "
                        "its new location is unconfirmed (the previous location is only the last reliable one).")
            elif any(e["resulted_in_observation_id"] for h in hist for e in h["movement_events"]):
                done = [(h, e) for h in hist for e in h["movement_events"] if e["resulted_in_observation_id"]][-1][1]
                after = [h for h in hist if h["observation_id"] == done["resulted_in_observation_id"]]
                head = (f"Yes. The new location was first confirmed at t={t_of(after[0]['observed_at'])}s ({done['resulted_in_location']}); "
                        f"it has been observed there {sum(1 for h in hist if h['observed_at'] >= after[0]['observed_at'] and h['location_node_id'] == after[0]['location_node_id'])} time(s) since.")
                details.append(f"Evidence: {done['event_id']} -RESULTED_IN-> {done['resulted_in_observation_id']} @ t={t_of(after[0]['observed_at'])}s [{after[0]['evidence_type']}]")
            else:
                head = f"There was no movement to confirm: the {res['object_name']} has only been observed at {last['location']}."
        elif intent == "movement":
            head = res["destination_status"]
            details.append(res["suspected_movement"])
        else:
            head = f"Last observed: {res['last_observed_location']} at t={t_of(last['observed_at'])}s"
            if "unknown" in (res.get("destination_status") or "").lower():
                head += ". It has since been moved; its new location is currently unknown"
            elif res.get("newly_observed_location") and not res["newly_observed_location"].startswith("None"):
                head += f" (previously: {res['previously_observed_location']})"
            if res.get("suspected_movement") and res["suspected_movement"] != "No movement suspected":
                details.append(f"Movement / confirmation status: {res['destination_status']} ({res['suspected_movement']})")
            details.append(f"Evidence: {last['observation_id']} @ t={t_of(last['observed_at'])}s [{last['evidence_type']}] — last OBSERVED location, not a guarantee of where it is now.")
        dest_stat = res.get("destination_status") or ""
        new_loc = res.get("newly_observed_location") or ""
        if any(k in dest_stat.lower() for k in ("unresolved", "unconfirmed", "unknown")):
            confirmation_status = f"Unconfirmed current location ({dest_stat})"
        elif new_loc and not new_loc.lower().startswith(("no new", "none")):
            confirmation_status = f"Observed at new location: {new_loc}"
        else:
            confirmation_status = f"Last seen at {res['last_observed_location']} at t={t_of(last['observed_at'])}s (not continuously tracked after t={t_of(last['observed_at'])}s)"
        ref_t_str = f" at video t={round(float(effective_at_t), 1)}s" if effective_at_t is not None else ""
        details.append(f"Current confirmation status: {confirmation_status}")
        details.append(f"Freshness (recall.py heuristic{ref_t_str}): {res['freshness_tier']}, effective confidence {res['effective_confidence']}")
        details.append(f"{res['observation_count']} observation(s) recorded; evidence: {last['evidence_type']}")
        return {
            "status": "ok", "object": res["object_name"], "intent": intent, "headline": head, "details": details,
            "confirmation_status": confirmation_status,
            "memory_covers_up_to_t": round(float(effective_at_t), 3) if effective_at_t is not None else self.last_t,
            "recall": {k: res[k] for k in ("last_observed_location", "previously_observed_location", "newly_observed_location",
                                          "suspected_movement", "destination_status", "freshness_tier", "effective_confidence",
                                          "observation_count")},
            "history": [{"location": h["location"], "t": t_of(h["observed_at"]), "evidence": h["evidence_type"],
                         "movement_events": [{"t": t_of(m["timestamp"]), "evidence": m["evidence_type"],
                                              "resulted_in_location": m["resulted_in_location"]} for m in h["movement_events"]]}
                        for h in hist],
            "formatted_recall": graph_memory.format_graph_recall(res),
            "disclaimer": "Memory reflects only the frames analyzed so far; it is not proof of the object's current location.",
        }


EVENT_PHRASES = {
    "tracker_removed_with_person": "left the camera's field of view together with a person (tracker + VLM check)",
    "tracker_suspected_removed": "may have left the field of view with a person (suspected only)",
    "vlm_targeted_verification": "was reported held/carried by the VLM in a single frame",
    "inferred_location_change": "was seen at a different place later; the move itself was NOT observed",
    "missing_from_snapshot": "was missing from a later snapshot of its location (suspected)",
}


def identity_answer(session, people, ref_t):
    """Answer 'are P1 and P2 the same / different people?' strictly from the PERSON graph and tracker evidence."""
    doc = session.load_tracks() or {}
    pid = (doc.get("person_identities") or {}).get("track_identity", {})
    sims = {}
    for info in pid.values():
        if info.get("person") and info.get("similarity") is not None:
            sims[info["person"]] = max(sims.get(info["person"], 0.0), info["similarity"])
    method = (doc.get("person_identities") or {}).get("method", "appearance matching")
    if len(people) < 2:
        return {"status": "ok", "object": people[0]["label"], "intent": "person",
                "headline": "Only one person entity is recorded, so there is no pair to compare.",
                "details": [f"{people[0]['label']} — first seen at t={t_of(people[0]['first_seen'])}s."],
                "confirmation_status": "one person entity", "memory_covers_up_to_t": ref_t,
                "recall": {"last_observed_location": None}, "disclaimer": "Memory reflects only the frames analysed so far."}
    details, linked = [], []
    for p in people:
        key = p["person_id"].split(":")[1]
        if p["possibly_same_as"]:
            sim = sims.get(key)
            linked.append(p)
            details.append(f"{p['label']} -POSSIBLY_SAME_AS-> {', '.join(p['possibly_same_as'])}: identity NOT established"
                           + (f" (appearance similarity {sim:.2f}, below the confirmation threshold {object_tracker.REID_CONFIRM})" if sim is not None else ""))
        details.append(f"{p['label']}: first seen t={t_of(p['first_seen'])}s, wearing: {', '.join(p['clothing']) or 'no clothing described'}")
    if linked:
        head = (f"Not established either way. {linked[0]['label']} was kept as a separate entity only because appearance matching "
                f"was not reliable enough to confirm it is the same person as {', '.join(linked[0]['possibly_same_as'])}. "
                "The graph cannot say they are definitely different people, nor that they are the same.")
    else:
        head = "They are recorded as distinct entities because they were seen at the same time; no link between them was found."
    details.append(f"Method: {method}. Tracker ids are not identities; uncertain identities are never merged automatically.")
    return {"status": "ok", "object": people[0]["label"], "intent": "identity", "headline": head, "details": details,
            "confirmation_status": "identity uncertain" if linked else "distinct", "memory_covers_up_to_t": ref_t,
            "recall": {"last_observed_location": None, "people": [{"label": p["label"], "clothing": p["clothing"],
                                                                    "possibly_same_as": p["possibly_same_as"]} for p in people]},
            "disclaimer": "Memory reflects only the frames analysed so far."}


class Manager:
    def __init__(self):
        os.makedirs(SESSIONS_DIR, exist_ok=True)
        self.sessions = {}
        self.predefined = []
        self.lock = threading.Lock()
        self._track_queue = []
        self._track_cv = threading.Condition()
        self._track_thread = None

    # ---------- background detection/tracking (separate from the VLM run)
    def queue_tracking(self, session):
        if session.tracks_status == "done":
            return
        with self._track_cv:
            if session not in self._track_queue:
                self._track_queue.append(session)
            self._track_cv.notify()

    def start_tracking_worker(self):
        if self._track_thread and self._track_thread.is_alive():
            return

        def worker():
            while True:
                with self._track_cv:
                    while not self._track_queue:
                        self._track_cv.wait()
                    session = self._track_queue.pop(0)
                session.ensure_tracks()

        self._track_thread = threading.Thread(target=worker, daemon=True, name="tracking-worker")
        self._track_thread.start()
        # Predefined demo videos first, then any other registered session.
        ordered = [self.sessions[p["session_id"]] for p in self.predefined if p["session_id"] in self.sessions]
        ordered += [s for s in self.sessions.values() if s not in ordered]
        for s in ordered:
            self.queue_tracking(s)

    def register(self, video_path, filename):
        sha = sha256_file(video_path)
        sid = sha[:16]
        with self.lock:
            if sid in self.sessions:
                return self.sessions[sid], False
            s = Session(sid, video_path, filename, sha)
            self.sessions[sid] = s
            return s, True

    def register_predefined_videos(self, project_dir=None):
        pdir = project_dir or PROJECT_DIR
        items = []
        for spec in PREDEFINED_VIDEOS:
            vpath = os.path.join(pdir, spec["filename"])
            if not os.path.isfile(vpath):
                continue
            try:
                s, _ = self.register(vpath, spec["filename"])
                s.ensure_thumbnail(spec.get("thumb_frame", 0))
                items.append({
                    **spec,
                    "session_id": s.id,
                    "video_path": vpath,
                })
            except Exception:
                pass
        self.predefined = items
        return items

    def predefined_list(self):
        out = []
        for item in self.predefined:
            sid = item["session_id"]
            s = self.sessions.get(sid)
            if not s:
                continue
            st = s.status_dict()
            out.append({
                "key": item["key"],
                "session_id": sid,
                "filename": item["filename"],
                "title": item["title"],
                "subtitle": item["subtitle"],
                "default_watchlist": item["default_watchlist"],
                "recommended_frames": item["recommended_frames"],
                "duration": s.duration,
                "fps": round(s.fps, 2),
                "width": s.width,
                "height": s.height,
                "frame_count": s.frame_count,
                "status": st["status"],
                "frames_done": st["frames_done"],
                "processed_t": st["processed_t"],
                "stages": st["stages"],
                "video_url": f"/api/video/{sid}",
                "thumbnail_url": f"/api/thumb/{sid}",
            })
        return out

    def scan_uploads(self, uploads_dir):
        """Re-register previously uploaded videos (sessions are keyed by content hash)."""
        self.register_predefined_videos(PROJECT_DIR)
        for name in sorted(os.listdir(uploads_dir)):
            if os.path.splitext(name)[1].lower() in (".mp4", ".webm", ".mov", ".m4v", ".mkv"):
                try:
                    self.register(os.path.join(uploads_dir, name), name)
                except Exception:
                    pass

    def get(self, sid):
        if not ID_RE.match(sid or ""):
            raise KeyError("invalid session id")
        s = self.sessions.get(sid)
        if not s:
            raise KeyError("unknown session")
        return s

    def compare(self, a_id, b_id):
        A, B = self.get(a_id).analysis(), self.get(b_id).analysis()

        def latest(an):
            m = {}
            for e in an["events"]:
                if e["type"] == "observation":
                    m[e["object"]] = e
            return {o["id"]: (o["label"], m.get(o["id"])) for o in an["objects"] if o["id"] in m}
        la, lb = latest(A), latest(B)
        rows, used = [], set()
        for ida, (lab_a, ea) in la.items():
            match = next((idb for idb, (lab_b, _) in lb.items()
                          if idb not in used and graph_memory._names_are_compatible_same_object(lab_a, lab_b)), None)
            if match:
                used.add(match)
                lab_b, eb = lb[match]
                rows.append({"relation": "same_object_name", "label_a": lab_a, "location_a": ea["location"], "t_a": ea["t"],
                             "label_b": lab_b, "location_b": eb["location"], "t_b": eb["t"],
                             "same_location": ea["location"].strip().lower() == eb["location"].strip().lower()})
            else:
                rows.append({"relation": "only_in_a", "label_a": lab_a, "location_a": ea["location"], "t_a": ea["t"]})
        for idb, (lab_b, eb) in lb.items():
            if idb not in used:
                rows.append({"relation": "only_in_b", "label_b": lab_b, "location_b": eb["location"], "t_b": eb["t"]})
        return {"session_a": a_id, "session_b": b_id,
                "note": "Each session keeps its own video-relative clock (t_a and t_b are NOT comparable). "
                        "Matching is by object-name compatibility only and does not prove the same physical object.",
                "rows": rows}
