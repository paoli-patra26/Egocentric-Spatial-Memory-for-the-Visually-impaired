"""
Continuous object detection + tracking for the video overlay
============================================================
Runs an open-vocabulary YOLO-World detector (vocabulary baked into `yolo_world_ego.pt`, so no
CLIP download is needed at runtime) with ByteTrack over a whole video and writes a compact
per-sample track file. This is completely independent of the slow VLM memory pipeline:

- The web UI draws these boxes continuously during playback (interpolated between samples).
- Track events (object appears / disappears / overlaps a person) are offered to the VLM frame
  planner as candidate keyframes. They are NOT written to memory and never raise alerts on
  their own: an object leaving the frame may just be a camera pan.

Post-processing for stable, readable boxes:
- person boxes that are stacked parts of one body (upper / lower) are merged into one box,
- duplicate boxes of different classes on the same object are suppressed,
- short-lived tracks (flicker) and weak tracks are dropped,
- each track keeps one label (confidence-weighted majority) and is smoothed over time.
"""

import json
import os
import threading
from collections import Counter, defaultdict

import cv2

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_PATH = os.path.join(PROJECT_DIR, "yolo_world_ego.pt")
TRACKS_VERSION = 2

# Display names aligned with the VLM / memory vocabulary.
DISPLAY_LABELS = {
    "trash can": "dustbin", "remote control": "remote",
    # 'bottle' prompts score far higher than 'water bottle' alone (0.54 vs 0.22 on the shelf frame
    # of testvideo.mp4), so several bottle prompts are used and shown as one class.
    "water bottle": "bottle", "thermos": "bottle", "flask": "bottle",
}
# Vocabulary baked into yolo_world_ego.pt (see build_detector).
VOCABULARY = [
    "person", "bottle", "water bottle", "thermos", "flask", "trash can", "shoe", "notebook", "book",
    "laptop", "backpack", "remote control", "keys", "cell phone", "cup", "handbag",
]


def build_detector(base_weights="yolov8s-worldv2.pt"):
    """One-off: bake VOCABULARY into a YOLO-World model (needs CLIP once; runtime does not)."""
    from ultralytics import YOLOWorld
    model = YOLOWorld(base_weights)
    model.set_classes(VOCABULARY)
    model.save(WEIGHTS_PATH)
    return WEIGHTS_PATH

DEFAULTS = {
    "stride": 3,             # analyse every 3rd frame (~10 samples/s at 30 fps)
    "imgsz": 800,
    "det_conf": 0.10,        # low threshold so ByteTrack can keep tracks through weak frames
    "min_track_samples": 6,  # drop tracks seen in fewer samples (~0.6 s; flicker)
    "min_track_conf": 0.35,  # a kept track must reach this confidence at least once
    "min_person_conf": 0.40,
    "smooth_alpha": 0.55,    # EMA weight of the newest box
}

_MODEL_LOCK = threading.Lock()


def _area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _intersection(a, b):
    return _area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def _iou(a, b):
    inter = _intersection(a, b)
    union = _area(a) + _area(b) - inter
    return inter / union if union > 0 else 0.0


def _same_body(a, b, frame_h):
    """True when two person boxes are parts of one body (nested, or stacked with x-overlap)."""
    inter = _intersection(a, b)
    if inter >= 0.6 * min(_area(a), _area(b)) or _iou(a, b) > 0.4:
        return True
    x_overlap = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    min_w = min(a[2] - a[0], b[2] - b[0])
    v_gap = max(a[1], b[1]) - min(a[3], b[3])
    return min_w > 0 and x_overlap >= 0.5 * min_w and v_gap <= 0.05 * frame_h


def _merge_person_boxes(dets, frame_h):
    """Merge person fragments into one box per person; keep the larger fragment's track id."""
    people = [d for d in dets if d["label"] == "person"]
    others = [d for d in dets if d["label"] != "person"]
    merged = []
    for d in sorted(people, key=lambda x: -_area(x["box"])):
        for m in merged:
            if _same_body(m["box"], d["box"], frame_h):
                b, e = m["box"], d["box"]
                m["box"] = (min(b[0], e[0]), min(b[1], e[1]), max(b[2], e[2]), max(b[3], e[3]))
                m["conf"] = max(m["conf"], d["conf"])
                if m["id"] is None:
                    m["id"] = d["id"]
                break
        else:
            merged.append(dict(d))
    return merged + others


def _suppress_cross_class(dets):
    """Keep one box when two different labels sit on the same object (e.g. book vs notebook)."""
    kept = []
    for d in sorted(dets, key=lambda x: -x["conf"]):
        if d["label"] != "person" and any(
            k["label"] != "person" and _iou(k["box"], d["box"]) > 0.6 for k in kept
        ):
            continue
        kept.append(d)
    return kept


def track_video(video_path, out_path=None, progress=None, should_stop=None, **overrides):
    """
    Detect and track objects across the whole video. Returns the track document (also written
    to `out_path` when given). `progress(done, total)` is called periodically.
    """
    from ultralytics import YOLO

    cfg = {**DEFAULTS, **overrides}
    if not os.path.isfile(WEIGHTS_PATH):
        raise FileNotFoundError(f"Detector weights not found: {WEIGHTS_PATH}")
    with _MODEL_LOCK:
        model = YOLO(WEIGHTS_PATH)  # own instance: ByteTrack state is per model

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    stride = int(cfg["stride"])

    raw = []  # [(frame_idx, [det...])]
    idx = 0
    try:
        while True:
            if should_stop and should_stop():
                return None
            if idx % stride:
                if not cap.grab():
                    break
                idx += 1
                continue
            ok, frame = cap.read()
            if not ok:
                break
            res = model.track(
                frame, persist=True, tracker="bytetrack.yaml", imgsz=cfg["imgsz"],
                conf=cfg["det_conf"], device="cpu", verbose=False,
            )[0]
            dets = []
            if res.boxes is not None and len(res.boxes):
                ids = res.boxes.id.tolist() if res.boxes.id is not None else [None] * len(res.boxes)
                for tid, cls, conf, xyxy in zip(ids, res.boxes.cls.tolist(), res.boxes.conf.tolist(),
                                                res.boxes.xyxy.tolist()):
                    label = DISPLAY_LABELS.get(res.names[int(cls)], res.names[int(cls)])
                    dets.append({"id": int(tid) if tid is not None else None, "label": label,
                                 "conf": float(conf), "box": tuple(float(v) for v in xyxy)})
            dets = _suppress_cross_class(_merge_person_boxes(dets, height))
            raw.append((idx, [d for d in dets if d["id"] is not None]))
            if progress and len(raw) % 20 == 0:
                progress(idx, n_frames)
            idx += 1
    finally:
        cap.release()

    doc = _postprocess(raw, cfg, fps, width, height, n_frames)
    doc["video"] = os.path.basename(video_path)
    doc["person_identities"] = assign_person_identities(doc, person_appearance(video_path, doc))
    if out_path:
        tmp = out_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(doc, f, separators=(",", ":"))
        os.replace(tmp, out_path)
    return doc


def _postprocess(raw, cfg, fps, width, height, n_frames):
    # Per-track statistics.
    by_track = defaultdict(list)
    for f_idx, dets in raw:
        for d in dets:
            by_track[d["id"]].append((f_idx, d))

    keep, label_of = set(), {}
    for tid, items in by_track.items():
        votes = Counter()
        for _, d in items:
            votes[d["label"]] += d["conf"]
        label = votes.most_common(1)[0][0]
        best = max(d["conf"] for _, d in items)
        min_conf = cfg["min_person_conf"] if label == "person" else cfg["min_track_conf"]
        if len(items) >= cfg["min_track_samples"] and best >= min_conf:
            keep.add(tid)
            label_of[tid] = label

    # Readable, stable ids: "<label> <n>" numbered per label in order of first appearance.
    first_seen = {tid: by_track[tid][0][0] for tid in keep}
    per_label, display_id = Counter(), {}
    for tid in sorted(keep, key=lambda t: first_seen[t]):
        per_label[label_of[tid]] += 1
        display_id[tid] = per_label[label_of[tid]]

    alpha = cfg["smooth_alpha"]
    smoothed, samples = {}, []
    track_info = {}
    for f_idx, dets in raw:
        t = round(f_idx / fps, 3)
        out = []
        for d in dets:
            tid = d["id"]
            if tid not in keep:
                continue
            prev = smoothed.get(tid)
            box = d["box"] if prev is None else tuple(alpha * n + (1 - alpha) * p for n, p in zip(d["box"], prev))
            smoothed[tid] = box
            out.append([
                tid, label_of[tid], display_id[tid], round(d["conf"], 3),
                round(box[0] / width, 4), round(box[1] / height, 4),
                round(box[2] / width, 4), round(box[3] / height, 4),
            ])
            info = track_info.setdefault(tid, {
                "id": tid, "label": label_of[tid], "n": display_id[tid],
                "first_t": t, "last_t": t, "samples": 0, "max_conf": 0.0,
            })
            info["last_t"] = t
            info["samples"] += 1
            info["max_conf"] = round(max(info["max_conf"], d["conf"]), 3)
        samples.append({"t": t, "f": f_idx, "d": out})

    return {
        "version": TRACKS_VERSION,
        "model": os.path.basename(WEIGHTS_PATH),
        "tracker": "bytetrack",
        "fps": fps, "frame_count": n_frames, "width": width, "height": height,
        "stride": cfg["stride"], "imgsz": cfg["imgsz"],
        "sample_dt": round(cfg["stride"] / fps, 4),
        "tracks": sorted(track_info.values(), key=lambda x: x["first_t"]),
        "events": track_events(samples, track_info),
        "samples": samples,
    }


def track_events(samples, track_info, min_gap_s=1.0):
    """
    Candidate keyframes derived from tracks (for the VLM planner only):
      appear / disappear of an object track, and the start of each person-object overlap.
    """
    events = []
    for info in track_info.values():
        if info["label"] == "person":
            continue
        events.append({"t": info["first_t"], "type": "appear", "track": info["id"], "label": info["label"]})
        events.append({"t": info["last_t"], "type": "disappear", "track": info["id"], "label": info["label"]})

    in_contact, last_contact_t = set(), {}
    for s in samples:
        people = [d for d in s["d"] if d[1] == "person"]
        touching = set()
        for d in s["d"]:
            if d[1] == "person":
                continue
            ob = d[4:8]
            ob_area = _area(ob)
            if ob_area > 0 and any(_intersection(ob, p[4:8]) >= 0.3 * ob_area for p in people):
                touching.add(d[0])
        for tid in touching - in_contact:
            if s["t"] - last_contact_t.get(tid, -1e9) >= min_gap_s:
                info = track_info[tid]
                events.append({"t": s["t"], "type": "person_interaction", "track": tid, "label": info["label"]})
        for tid in touching:
            last_contact_t[tid] = s["t"]
        in_contact = touching
    return sorted(events, key=lambda e: e["t"])


# ---------------------------------------------------------------------------
# Conservative person re-identification (tracker ids are NOT person identities)
# ---------------------------------------------------------------------------
# Measured on the four demo videos (colour-histogram similarity of upper/lower body):
#   same woman, same clothes: 0.22 .. 0.96   |   different outfit: up to 0.59
# The ranges overlap, so a tracklet is only linked to an existing person above REID_CONFIRM;
# everything else stays a separate, explicitly *uncertain* identity (never silently merged).
REID_CONFIRM = 0.75
REID_MARGIN = 0.10
REID_MIN_CROPS = 5
_H_BINS, _S_BINS = 18, 8


def _hs_hist(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [_H_BINS, _S_BINS], [0, 180, 0, 256])
    cv2.normalize(h, h, 1, 0, cv2.NORM_L1)
    return h


def person_appearance(video_path, doc):
    """Average upper-body / lower-body colour histograms per person track (full-body crops only)."""
    import numpy as np
    wanted = {}
    for s in doc["samples"]:
        people = [d for d in s["d"] if d[1] == "person"]
        if people:
            wanted[s["f"]] = people
    W, H = doc["width"], doc["height"]
    acc = {}
    cap = cv2.VideoCapture(video_path)
    f = 0
    try:
        while cap.grab():
            if f in wanted:
                ok, img = cap.retrieve()
                for p in wanted[f] if ok else []:
                    x1, y1, x2, y2 = int(p[4] * W), int(p[5] * H), int(p[6] * W), int(p[7] * H)
                    h, w = y2 - y1, x2 - x1
                    if h < 0.25 * H or w < 20:
                        continue  # too small / partial to describe reliably
                    cx1, cx2 = x1 + int(0.2 * w), x2 - int(0.2 * w)
                    upper = img[y1 + int(0.15 * h): y1 + int(0.5 * h), cx1:cx2]
                    lower = img[y1 + int(0.55 * h): y1 + int(0.9 * h), cx1:cx2]
                    if upper.size == 0 or lower.size == 0:
                        continue
                    a = acc.setdefault(p[0], {"u": np.zeros((_H_BINS, _S_BINS), np.float32),
                                              "l": np.zeros((_H_BINS, _S_BINS), np.float32), "n": 0})
                    a["u"] += _hs_hist(upper)
                    a["l"] += _hs_hist(lower)
                    a["n"] += 1
            f += 1
    finally:
        cap.release()
    return {tid: {"u": a["u"] / a["n"], "l": a["l"] / a["n"], "n": a["n"]} for tid, a in acc.items()}


def _appearance_similarity(a, b):
    return 0.5 * (cv2.compareHist(a["u"], b["u"], cv2.HISTCMP_CORREL)
                  + cv2.compareHist(a["l"], b["l"], cv2.HISTCMP_CORREL))


def assign_person_identities(doc, feats):
    """
    Map person tracklets to persistent identities P1, P2, ...:
      - tracklets that overlap in time are always different people,
      - a tracklet joins an existing identity only if its best appearance similarity is
        >= REID_CONFIRM with a clear margin over the next candidate (status 'reidentified'),
      - otherwise it gets its own identity with status 'uncertain' and `possibly_same_as`
        pointing at the most similar earlier identity (if any).
    """
    tracks = sorted((t for t in doc["tracks"] if t["label"] == "person"), key=lambda t: t["first_t"])
    identities, track_identity = [], {}
    describable = [t for t in tracks if feats.get(t["id"], {}).get("n", 0) >= REID_MIN_CROPS]
    for tr in describable:
        f = feats.get(tr["id"])
        scores = []
        for ident in identities:
            if any(o["first_t"] < tr["last_t"] and tr["first_t"] < o["last_t"] for o in ident["tracks"]):
                continue  # seen at the same time -> cannot be the same person
            sims = [_appearance_similarity(f, feats[o["id"]]) for o in ident["tracks"]
                    if f is not None and f["n"] >= REID_MIN_CROPS and feats.get(o["id"], {}).get("n", 0) >= REID_MIN_CROPS]
            scores.append((max(sims) if sims else None, ident))
        known = sorted((s for s in scores if s[0] is not None), key=lambda s: -s[0])
        best = known[0] if known else None
        runner = known[1][0] if len(known) > 1 else None
        if best and best[0] >= REID_CONFIRM and (runner is None or best[0] - runner >= REID_MARGIN):
            ident = best[1]
            ident["tracks"].append(tr)
            track_identity[tr["id"]] = {"person": ident["id"], "status": "reidentified",
                                        "similarity": round(float(best[0]), 3)}
            continue
        ident = {"id": f"P{len(identities) + 1}", "tracks": [tr]}
        identities.append(ident)
        if not scores:
            info = {"person": ident["id"], "status": "new"}
        else:
            cand = best or scores[-1]
            info = {"person": ident["id"], "status": "uncertain", "possibly_same_as": cand[1]["id"],
                    "similarity": round(float(cand[0]), 3) if cand[0] is not None else None,
                    "reason": ("appearance similarity below re-identification threshold" if cand[0] is not None
                               else "not enough full-body views to compare appearance")}
        track_identity[tr["id"]] = info
    # Brief / partial-body tracklets cannot be described: no new PERSON for them, only a
    # possible link to the identity nearest in time.
    for tr in tracks:
        if tr["id"] in track_identity:
            continue
        def gap(ident):
            return min(max(o["first_t"] - tr["last_t"], tr["first_t"] - o["last_t"], 0.0) for o in ident["tracks"])
        near = min(identities, key=gap) if identities else None
        track_identity[tr["id"]] = {"person": None, "status": "unidentified",
                                    "possibly_same_as": near["id"] if near else None,
                                    "reason": "too brief / partial to describe appearance"}
    return {
        "method": f"HSV colour histograms (upper/lower body), confirm >= {REID_CONFIRM}, margin {REID_MARGIN}",
        "identities": [{"id": i["id"], "tracks": [t["id"] for t in i["tracks"]],
                        "first_t": i["tracks"][0]["first_t"], "last_t": max(t["last_t"] for t in i["tracks"])}
                       for i in identities],
        "track_identity": {str(k): v for k, v in track_identity.items()},
    }


def add_person_identities(video_path, doc, out_path=None):
    """Compute person identities for a track document (adds doc['person_identities'])."""
    doc["person_identities"] = assign_person_identities(doc, person_appearance(video_path, doc))
    if out_path:
        tmp = out_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(doc, f, separators=(",", ":"))
        os.replace(tmp, out_path)
    return doc


def load_tracks(path):
    try:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
        return doc if doc.get("version") == TRACKS_VERSION else None
    except (OSError, ValueError):
        return None


if __name__ == "__main__":
    import sys
    video = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.splitext(video)[0] + "_tracks.json"
    doc = track_video(video, out, progress=lambda d, n: print(f"  {d}/{n} frames", flush=True))
    print(f"{len(doc['tracks'])} tracks, {len(doc['events'])} events -> {out}")
    for tr in doc["tracks"]:
        print(f"  {tr['label']} {tr['n']}: {tr['first_t']}-{tr['last_t']}s samples={tr['samples']} max_conf={tr['max_conf']}")
