"""Online, frame-by-frame detection + tracking and track-lifecycle events.

Three parts:
  VideoFrameSource  reads a prerecorded video; video_t_s = frame_index / fps (decision 3).
                    Can simulate camera gaps (frames delivered with image=None) for testing.
  OnlineTracker     YOLO-World (test_assets/yolo_world_ego.pt) + ByteTrack, one frame at a time
                    (object_tracker.track_video does the same but only for a whole video, offline).
  TrackLifecycle    pure logic (no model): confirms tracks (-> object_appeared) and decides
                    disappearances with the confirmed rules of decision 5.

The offline rules in webapp/analysis.py (track_exits, track_really_ended, _camera_shift) look into the
future of the whole video; TrackLifecycle applies the same ideas online by waiting a 4 s grace period
in video time before deciding. Constants below are taken from webapp/analysis.py and object_tracker.py.
"""
import math
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Optional

import cv2

import object_tracker  # reuse VOCABULARY labels, DEFAULTS and the box post-processing helpers
from perception import DEFAULT_WEIGHTS
from perception.adapters import CLASSES, PERSON, display_label

# From object_tracker.DEFAULTS (offline track filtering), applied online as a confirmation gate.
MIN_CONFIRM_SAMPLES = object_tracker.DEFAULTS["min_track_samples"]   # 6 samples (~0.6 s at stride 3)
MIN_CONFIRM_CONF = object_tracker.DEFAULTS["min_track_conf"]         # 0.35
MIN_PERSON_CONF = object_tracker.DEFAULTS["min_person_conf"]         # 0.40
# Decision 5.
GRACE_S = 4.0                # = webapp/analysis.py REAPPEAR_WINDOW_S
MIN_DISAPPEAR_SAMPLES = 10   # = webapp/analysis.py track_exits() minimum
# From webapp/analysis.py (measured on the demo videos).
REAPPEAR_DIST = 0.15
EDGE_MARGIN = 0.03
PAN_SHIFT = 0.06
REACH_GAP = 0.06
NEAR_PERSON_WINDOW_S = 1.0   # track_exits looks at the last 1.0 s of a track for a nearby person
SCENE_IN_VIEW_S = 1.0
HISTORY_S = 12.0             # box history kept per track (enough for grace + pan window)
# Labels the detector confuses on the same physical object (object_tracker._suppress_cross_class exists for
# exactly this: "book vs notebook"). Used ONLY by the disappearance-cancel rules; emitted classes are unchanged.
CONFUSABLE = {"notebook": "book"}


def same_family(a, b):
    return CONFUSABLE.get(a, a) == CONFUSABLE.get(b, b)


# ------------------------------------------------------------------ video
@dataclass
class Frame:
    index: int
    t: float                 # seconds on the session timeline: video_t_s for video; monotonic s since start (live)
    image: Optional[object]  # BGR ndarray, or None while the camera is unavailable (gap)
    capture: Optional[dict] = None  # contract capture-time fields for messages about this frame

    def __post_init__(self):
        if self.capture is None:  # prerecorded video: video_t_s only (decision 3)
            self.capture = {"video_t_s": self.t}


class VideoFrameSource:
    """Iterates every frame of a prerecorded video with its video time."""

    def __init__(self, path, gaps=(), max_seconds=None):
        self.path = path
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open video: {path}")
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        if not fps or math.isnan(fps) or fps <= 0:
            self.cap.release()
            raise RuntimeError(f"Video reports no frame rate; refusing to guess timestamps: {path}")
        self.fps = float(fps)
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.gaps = [(float(a), float(b)) for a, b in gaps]
        self.max_seconds = max_seconds

    def time_of(self, index):
        return round(index / self.fps, 4)

    def in_gap(self, t):
        return any(a <= t < b for a, b in self.gaps)

    def __iter__(self):
        idx = 0
        try:
            while True:
                t = self.time_of(idx)
                if self.max_seconds is not None and t > self.max_seconds:
                    break
                ok, img = self.cap.read()
                if not ok or img is None:
                    break  # end of the prerecorded video
                yield Frame(idx, t, None if self.in_gap(t) else img)
                idx += 1
        finally:
            self.cap.release()


# ------------------------------------------------------------------ detection + tracking
@dataclass
class Det:
    track_id: int
    label: str
    conf: float
    box: list  # normalised [x1, y1, x2, y2]


class OnlineTracker:
    """YOLO-World + ByteTrack, one frame per call. Returns (object detections, person boxes)."""

    def __init__(self, weights=DEFAULT_WEIGHTS, imgsz=object_tracker.DEFAULTS["imgsz"],
                 conf=object_tracker.DEFAULTS["det_conf"], device="cpu", model=None):
        if model is None:
            from ultralytics import YOLO
            model = YOLO(weights)  # own instance: ByteTrack state belongs to this model (one session)
        self.model = model
        self.model_name = weights.replace("\\", "/").rsplit("/", 1)[-1]
        self.imgsz, self.conf, self.device = imgsz, conf, device

    def step(self, image):
        h, w = image.shape[:2]
        res = self.model.track(image, persist=True, tracker="bytetrack.yaml", imgsz=self.imgsz,
                               conf=self.conf, device=self.device, verbose=False)[0]
        raw = []
        if res.boxes is not None and len(res.boxes):
            ids = res.boxes.id.tolist() if res.boxes.id is not None else [None] * len(res.boxes)
            for tid, cls, conf, xyxy in zip(ids, res.boxes.cls.tolist(), res.boxes.conf.tolist(),
                                            res.boxes.xyxy.tolist()):
                raw.append({"id": int(tid) if tid is not None else None,
                            "label": display_label(res.names[int(cls)]),
                            "conf": float(conf), "box": tuple(float(v) for v in xyxy)})
        # Same post-processing as the offline tracker: one box per person, no cross-class duplicates.
        raw = object_tracker._suppress_cross_class(object_tracker._merge_person_boxes(raw, h))
        return to_dets(raw, w, h)


def to_dets(raw, width, height):
    """Raw tracker boxes -> (Det list for the 12 classes, person boxes). Untracked boxes are dropped."""
    from perception.adapters import norm_bbox
    dets, persons = [], []
    for d in raw:
        box = norm_bbox(d["box"], width, height)
        if box is None or d["id"] is None:
            continue
        if d["label"] == PERSON:
            if d["conf"] >= MIN_PERSON_CONF:
                persons.append(box)
        elif d["label"] in CLASSES:
            dets.append(Det(int(d["id"]), d["label"], float(d["conf"]), box))
    return dets, persons


# ------------------------------------------------------------------ geometry helpers
def _center(b):
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def _box_gap(a, b):
    """Edge-to-edge gap between two boxes (0 when they overlap)."""
    dx = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
    return max(dx, dy)


def _touches_edge(b):
    return b[0] <= EDGE_MARGIN or b[1] <= EDGE_MARGIN or b[2] >= 1 - EDGE_MARGIN or b[3] >= 1 - EDGE_MARGIN


# ------------------------------------------------------------------ track lifecycle
@dataclass
class Track:
    id: int
    first_t: float
    first_frame: int
    first_capture: dict = None         # contract capture fields of the first sample
    votes: Counter = field(default_factory=Counter)
    samples: int = 0
    max_conf: float = 0.0
    last_t: float = 0.0
    last_frame: int = 0
    last_capture: dict = None          # contract capture fields of the latest sample
    last_box: list = None
    last_conf: float = 0.0
    last_image: object = None          # frame image where it was last seen (for a VLM look)
    history: deque = field(default_factory=deque)  # (t, box)
    near_person_t: Optional[float] = None
    missing_s: float = 0.0
    confirmed: bool = False
    closed: bool = False
    end: Optional[str] = None          # why it closed: "disappeared" (event sent) or "cancelled" (nothing sent)
    episode: int = 1                   # 2, 3, ... when the same ByteTrack id returns after a disappeared event
    reopened: int = 0                  # times a cancelled disappearance was undone because the id came back

    @property
    def label(self):
        return self.votes.most_common(1)[0][0]  # confidence-weighted majority, like object_tracker


class TrackLifecycle:
    """
    Feed one tracked sample at a time: update(t, frame, dets, persons, image).
    Returns a list of outcomes:
      {"type": "appeared", "track": Track}
      {"type": "disappeared", "track": Track, "evidence": {...}, "priority": float, "t": decided_t, "frame": ...}
      {"type": "cancelled", "track": Track, "reason": str}   (local log only; no message)
      {"type": "reopened", "track": Track}   a cancelled track's id came back: same object, no new event
    A ByteTrack id can come back after this lifecycle closed it (ByteTrack keeps lost tracks for 30 processed
    frames, ~7 s at a live ~4 fps, longer than the 4 s grace). If the disappearance had been CANCELLED, nothing
    was sent, so the track is reopened silently. If an object_disappeared event WAS sent, the return is a new
    appearance (a new episode of that id) and gets a new object_appeared.
    Missing time only counts while the camera is available: call pause() at a gap and update() resumes.
    """

    def __init__(self, grace_s=GRACE_S, min_disappear_samples=MIN_DISAPPEAR_SAMPLES,
                 min_confirm_samples=MIN_CONFIRM_SAMPLES, min_confirm_conf=MIN_CONFIRM_CONF):
        self.grace_s = grace_s
        self.min_disappear_samples = min_disappear_samples
        self.min_confirm_samples = min_confirm_samples
        self.min_confirm_conf = min_confirm_conf
        self.tracks = {}
        self.prev_t = None
        self.paused = False
        self.now_t = None
        self.now_capture = None

    # -- gaps
    def pause(self):
        """Camera unavailable: missing-time counters stop (a gap is not evidence of disappearance)."""
        self.paused = True

    # -- main step
    def update(self, t, frame_idx, dets, persons=(), image=None, capture=None):
        """t: seconds on the session timeline. capture: contract capture fields of this sample
        (default {"video_t_s": t}; live sources pass t_capture_mono_ns + t_capture_wall)."""
        capture = capture if capture is not None else {"video_t_s": t}
        dt = 0.0 if (self.prev_t is None or self.paused) else max(0.0, t - self.prev_t)
        self.prev_t, self.paused, self.now_t, self.now_capture = t, False, t, capture
        out = []
        seen = set()
        for d in dets:
            tr = self.tracks.get(d.track_id)
            if tr is not None and tr.closed and tr.end == "cancelled":
                tr.closed, tr.end, tr.missing_s = False, None, 0.0  # same object back: memory was never told
                tr.reopened += 1
                out.append({"type": "reopened", "track": tr})
            elif tr is None or tr.closed:
                episode = tr.episode + 1 if tr is not None else 1
                tr = Track(d.track_id, first_t=t, first_frame=frame_idx, first_capture=capture, episode=episode)
                self.tracks[d.track_id] = tr
            seen.add(tr.id)
            tr.votes[d.label] += d.conf
            tr.samples += 1
            tr.max_conf = max(tr.max_conf, d.conf)
            tr.last_t, tr.last_frame, tr.last_box, tr.last_conf, tr.last_image = t, frame_idx, d.box, d.conf, image
            tr.last_capture = capture
            tr.missing_s = 0.0
            tr.history.append((t, d.box))
            while tr.history and tr.history[0][0] < t - HISTORY_S:
                tr.history.popleft()
            if any(_box_gap(d.box, p) <= REACH_GAP for p in persons):
                tr.near_person_t = t
            if not tr.confirmed and tr.samples >= self.min_confirm_samples and tr.max_conf >= self.min_confirm_conf:
                tr.confirmed = True
                out.append({"type": "appeared", "track": tr})

        for tr in list(self.tracks.values()):
            if tr.id in seen or tr.closed:
                continue
            tr.missing_s += dt
            if tr.missing_s < self.grace_s:
                continue
            if not tr.confirmed:
                del self.tracks[tr.id]  # flicker that never became a real track: forget silently
                continue
            out.append(self._decide(tr, t, frame_idx, seen))
            tr.closed = True  # the caller may still use tr.last_image (VLM look), then clears it
            tr.end = out[-1]["type"]  # "disappeared" or "cancelled"
        return out

    def visible(self):
        """Confirmed tracks seen in the latest sample (for the detector observation)."""
        return [tr for tr in self.tracks.values()
                if tr.confirmed and not tr.closed and tr.last_t == self.now_t]

    def finish(self, reason="end_of_video"):
        """End of video / live session: cancel every pending disappearance (a visibility gap, not evidence)."""
        out = []
        for tr in self.tracks.values():
            if tr.confirmed and not tr.closed and tr.missing_s > 0:
                out.append({"type": "cancelled", "track": tr, "reason": reason})
                tr.closed, tr.end = True, "cancelled"
        return out

    # -- decision
    def _decide(self, tr, t, frame_idx, seen):
        if tr.samples < self.min_disappear_samples:
            return {"type": "cancelled", "track": tr, "reason": "too_few_samples"}
        others = [o for o in self.tracks.values() if o.id != tr.id]
        if any(o.id in seen and o.confirmed and same_family(o.label, tr.label) for o in others):
            return {"type": "cancelled", "track": tr, "reason": "same_class_still_visible"}
        lx, ly = _center(tr.last_box)
        for o in others:
            if not same_family(o.label, tr.label) or not (tr.last_t < o.first_t <= tr.last_t + self.grace_s) \
                    or not o.history:
                continue
            dx, dy = self._camera_shift(tr.last_t, o.first_t, exclude={tr.id, o.id})
            ox, oy = _center(o.history[0][1])
            if math.hypot(ox - dx - lx, oy - dy - ly) <= REAPPEAR_DIST:
                return {"type": "cancelled", "track": tr, "reason": "reappeared_nearby"}
        near_person = tr.near_person_t is not None and tr.last_t - tr.near_person_t <= NEAR_PERSON_WINDOW_S
        at_edge = _touches_edge(tr.last_box)
        dx, dy = self._camera_shift(tr.last_t - 0.5, tr.last_t + 0.5, exclude={tr.id})
        shift = math.hypot(dx, dy)
        if at_edge and shift >= PAN_SHIFT and not near_person:
            return {"type": "cancelled", "track": tr, "reason": "camera_pan"}
        scene_in_view = any(o.id in seen and o.confirmed and o.first_t <= tr.last_t - SCENE_IN_VIEW_S
                            for o in others)
        kind = "carried_out_of_view" if (near_person and scene_in_view) else "uncertain_disappearance"
        return {
            "type": "disappeared", "track": tr, "t": t, "frame": frame_idx,
            "priority": 0.8 if kind == "carried_out_of_view" else 0.5,
            "evidence": {
                "track_id": tr.id, "track_end": kind, "near_person": near_person, "at_edge": at_edge,
                "scene_in_view": scene_in_view, "camera_shift": round(shift, 3), "track_samples": tr.samples,
                **self._timing_evidence(tr, t),
            },
        }

    def _timing_evidence(self, tr, t):
        """Video: missing_video_s + decided_at_video_t_s (unchanged). Live: missing_s + decided_at_mono_ns."""
        cap = self.now_capture or {"video_t_s": t}
        if "video_t_s" in cap:
            return {"missing_video_s": round(tr.missing_s, 3), "last_seen_frame": tr.last_frame,
                    "decided_at_video_t_s": round(t, 4)}
        return {"missing_s": round(tr.missing_s, 3), "last_seen_frame": tr.last_frame,
                "decided_at_mono_ns": cap["t_capture_mono_ns"]}

    def _camera_shift(self, t0, t1, exclude=()):
        """Median movement of other object tracks between t0 and t1 (handheld camera motion); (0, 0) if unknown."""
        def at(hist, t):
            best = min(hist, key=lambda s: abs(s[0] - t))
            return best[1] if abs(best[0] - t) <= 0.35 else None
        shifts = []
        for o in self.tracks.values():
            if o.id in exclude or not o.history:
                continue
            b0, b1 = at(o.history, t0), at(o.history, t1)
            if b0 and b1:
                (x0, y0), (x1, y1) = _center(b0), _center(b1)
                shifts.append((x1 - x0, y1 - y0))
        if not shifts:
            return 0.0, 0.0
        xs, ys = sorted(s[0] for s in shifts), sorted(s[1] for s in shifts)
        return xs[len(xs) // 2], ys[len(ys) // 2]
