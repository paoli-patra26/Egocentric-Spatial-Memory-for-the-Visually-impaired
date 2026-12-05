"""Pure conversion functions: tracker / VLM / trigger outputs -> pieces of V1 contract messages.

No models, no I/O, no database. Everything here is unit-tested in perception/tests/test_adapters.py.
"""
import re

from object_tracker import DISPLAY_LABELS  # reuse the prototype's label mapping (e.g. 'trash can' -> 'dustbin')

# Confirmed decision 6: the 12 non-person display classes of yolo_world_ego.pt.
CLASSES = ("bottle", "dustbin", "shoe", "notebook", "book", "laptop", "backpack", "remote", "keys",
           "cell phone", "cup", "handbag")
PERSON = "person"  # kept internally for interaction evidence only (decision 4); never emitted

UNKNOWN_LOCATION = {"location_id": "unknown", "relation": "UNKNOWN", "basis": "unknown"}

DETECTOR_METHOD = "YOLO-World class score (yolo_world_ego.pt)"


def display_label(raw_label):
    """Model vocabulary word -> display class ('water bottle' -> 'bottle', 'trash can' -> 'dustbin')."""
    return DISPLAY_LABELS.get(raw_label, raw_label)


def norm_bbox(xyxy, width, height, ndigits=4):
    """Pixel box -> [x1, y1, x2, y2] fractions clamped to 0-1. None if the box is degenerate."""
    x1, y1, x2, y2 = (float(v) for v in xyxy)
    b = [min(1.0, max(0.0, x1 / width)), min(1.0, max(0.0, y1 / height)),
         min(1.0, max(0.0, x2 / width)), min(1.0, max(0.0, y2 / height))]
    b = [round(v, ndigits) for v in b]
    if not (b[0] < b[2] and b[1] < b[3]):
        return None
    return b


def detector_object(track_id, label, conf, bbox):
    """One tracked object for a detector/tracker observation (decision 1: track_id only, no object_id)."""
    return {
        "track_id": int(track_id),
        "class": label,
        "bbox": list(bbox),
        "confidence": {"value": round(float(conf), 4), "kind": "detector_score", "method": DETECTOR_METHOD},
        "state": "visible",
        "location": dict(UNKNOWN_LOCATION),  # the detector alone does not support a location
    }


def track_ref(track_id):
    """How events name a track (decision 1)."""
    return f"track:{int(track_id)}"


# ------------------------------------------------------------------ VLM text -> contract pieces
# Multi-word phrases first, then single words. Matching is on whole words, so 'notebook' != 'book'.
_CLASS_PHRASES = (
    ("water bottle", "bottle"), ("trash can", "dustbin"), ("garbage can", "dustbin"), ("waste bin", "dustbin"),
    ("cell phone", "cell phone"), ("mobile phone", "cell phone"), ("remote control", "remote"),
)
_CLASS_WORDS = {
    "bottle": "bottle", "thermos": "bottle", "flask": "bottle",
    "dustbin": "dustbin", "bin": "dustbin", "trashcan": "dustbin",
    "shoe": "shoe", "shoes": "shoe", "sneaker": "shoe", "sneakers": "shoe", "slipper": "shoe", "slippers": "shoe",
    "notebook": "notebook", "book": "book", "laptop": "laptop", "backpack": "backpack",
    "remote": "remote", "key": "keys", "keys": "keys", "keychain": "keys",
    "phone": "cell phone", "smartphone": "cell phone", "cellphone": "cell phone",
    "cup": "cup", "mug": "cup", "handbag": "handbag", "purse": "handbag",
}


def vlm_class(object_name):
    """VLM free-text name -> one of CLASSES, or None. Uses the last matching word (the head noun)."""
    text = " ".join(re.findall(r"[a-z]+", (object_name or "").lower()))
    for phrase, cls in _CLASS_PHRASES:
        if re.search(rf"\b{phrase}\b", text):
            return cls
    for word in reversed(text.split()):
        if word in _CLASS_WORDS:
            return _CLASS_WORDS[word]
    return None


_HELD_WORDS = ("held by", "holding", "in hand", "in a hand", "in her hand", "in his hand", "carried", "carrying",
               "under her arm", "under his arm", "under arm", "person's hand")
_UNKNOWN_TEXTS = {"", "unknown", "unknown location", "uncertain", "not visible", "none", "null", "n/a"}
_RELATION_PREFIXES = (
    (("on top of", "on"), "ON"),
    (("inside", "in"), "IN"),
    (("underneath", "under", "beneath", "below"), "UNDER"),
    (("next to", "near", "beside", "by", "close to"), "NEAR"),
)


def vlm_location(text):
    """
    VLM location text -> (Location dict, held: bool). location_id always stays 'unknown' (no anchors in V1).
      'on the wooden table' -> relation ON, basis vlm_text, text kept
      'held by a person'    -> relation HELD, held=True
      'unknown location'    -> the honest unknown location
    """
    raw = (text or "").strip()
    low = raw.lower().strip(" .")
    if low in _UNKNOWN_TEXTS or "unknown" in low:
        return dict(UNKNOWN_LOCATION), False
    if any(w in low for w in _HELD_WORDS):
        return {"location_id": "unknown", "relation": "HELD", "basis": "vlm_text", "text": raw}, True
    for prefixes, relation in _RELATION_PREFIXES:
        if any(low == p or low.startswith(p + " ") for p in prefixes):
            return {"location_id": "unknown", "relation": relation, "basis": "vlm_text", "text": raw}, False
    return {"location_id": "unknown", "relation": "UNKNOWN", "basis": "vlm_text", "text": raw}, False


def match_track(cls, visible_tracks, target=None):
    """
    Decision 2: attach a VLM object to a track only when
      - the VLM was asked about a specific track of this class (target = (track_id, class)), or
      - exactly one visible track of this class exists in that frame.
    visible_tracks: iterable of (track_id, class). Returns a track_id or None.
    """
    if cls is None:
        return None
    if target is not None and target[1] == cls:
        return int(target[0])
    same = [int(tid) for tid, c in visible_tracks if c == cls]
    return same[0] if len(same) == 1 else None


def vlm_object(track_id, cls, name, description, location_text, state_hint=None):
    """One VLM-interpreted object. No bbox and no confidence (the VLM gives neither); never a detector score."""
    location, held = vlm_location(location_text)
    held = held or state_hint == "held/carried"
    if held and location["relation"] != "HELD":
        location = {"location_id": "unknown", "relation": "HELD", "basis": "vlm_text",
                    "text": (location_text or "held by a person").strip() or "held by a person"}
    desc = " - ".join(p for p in ((name or "").strip(), (description or "").strip()) if p)
    obj = {"track_id": int(track_id), "class": cls, "state": "held" if held else "visible", "location": location}
    if desc:
        obj["description"] = desc
    return obj


def general_vlm_objects(result, visible_tracks):
    """
    vlm_to_memory.analyze_image result -> (objects, unmatched). `unmatched` items go to the debug log only.
    A track receives at most one VLM object per frame.
    """
    objects, unmatched, used = [], [], set()
    for item in (result or {}).get("observations", []):
        name = item.get("object_name", "")
        cls = vlm_class(name)
        tid = match_track(cls, visible_tracks)
        if tid is None or tid in used:
            reason = ("not_a_supported_class" if cls is None else
                      "already_attached" if tid in used else "no_unique_track_of_class")
            unmatched.append({"item": item, "class": cls, "reason": reason})
            continue
        used.add(tid)
        objects.append(vlm_object(tid, cls, name, item.get("description", ""), item.get("location", "")))
    for item in (result or {}).get("worn_items", []):
        unmatched.append({"item": item, "class": None, "reason": "worn_by_person"})
    return objects, unmatched


def targeted_vlm_objects(verification, target):
    """
    vlm_to_memory.verify_object_in_image result about one track -> (objects, unmatched).
    'Not visible' or an invalid answer yields no object (memory must not read absence from the VLM).
    """
    tid, cls = target
    if not verification or not verification.get("valid") or verification.get("visible") is not True:
        return [], [{"item": {k: v for k, v in (verification or {}).items() if k != "raw_output"},
                     "class": cls, "reason": "targeted_not_visible_or_invalid"}]
    return [vlm_object(tid, cls, verification.get("object_name") or cls, verification.get("evidence", ""),
                       verification.get("location", ""), state_hint=verification.get("state"))], []


def scene_change_evidence(decision):
    """EventTriggerStateMachine decision -> event evidence (real scores; no invented pixel percentages)."""
    return {
        "trigger_reason": decision.get("trigger_reason"),
        "step_change_score": round(float(decision.get("step_change_score", 0.0)), 3),
        "baseline_change_score": round(float(decision.get("baseline_change_score", 0.0)), 3),
        "peak_change_score": round(float(decision.get("peak_change_score", 0.0)), 3),
        "metric": "mean absolute grayscale difference (0-255) on a 320x240 frame",
    }
