"""V1 message contract between perception (Person A) and memory (Person B).

Four message types travel from perception to memory:

    observation    "I saw these objects in this frame"         (detector now, VLM later)
    event          "something happened"                        (appeared, disappeared, ...)
    sensor_status  "how the camera / VLM are doing"            (diagnostic only)
    error          "something failed"                          (diagnostic only)

Rules (see shared/README.md for the beginner explanation):
- Unknown fields are rejected (extra="forbid"), so typos fail loudly.
- An invalid message is dropped whole; it is never partly applied.
- Time: video_t_s (prerecorded video) and/or t_capture_mono_ns (same session only)
  and/or t_capture_wall (real clock, never invented). At least one capture time is required.
- Identity: track_id is temporary (one session); object_id is a candidate, not a guarantee.
- Evidence: perception sends only "observed" (detector/tracker) or "vlm_interpreted" (VLM).
  "inferred" and "hypothesis" are created inside memory and are refused here.
- Detector and VLM confidences are different kinds of number and are labelled as such.

Validation library: pydantic v2 (already installed in the project's .venv).
Use parse_message(...) to validate anything received, and to_json(...) to send.
"""
from __future__ import annotations

import json
from datetime import datetime
from typing import Annotated, Any, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator, model_validator

SCHEMA_VERSION = "1.0"

# ------------------------------------------------------------------ vocabulary
MsgType = Literal["observation", "event", "sensor_status", "error"]
DIAGNOSTIC_TYPES = ("sensor_status", "error")  # never create sightings or movement events

Provenance = Literal["observed", "vlm_interpreted"]  # the only tiers perception may send
ObjectState = Literal["visible", "occluded", "held", "lost", "out_of_frame", "unknown"]
Relation = Literal["ON", "IN", "UNDER", "NEAR", "HELD", "UNKNOWN"]
LocationBasis = Literal["detector_geometry", "vlm_text", "manual", "unknown"]
UNKNOWN_LOCATION = "unknown"

ConfidenceKind = Literal[
    "detector_score",   # raw detector class score (e.g. YOLO conf)
    "tracker_score",    # tracker / identity matching score
    "vlm_self_report",  # number the VLM wrote about itself; NOT calibrated, NOT comparable to detector_score
    "heuristic",        # hand-written rule (e.g. histogram similarity)
]
DETECTOR_KINDS = ("detector_score", "tracker_score", "heuristic")

EventType = Literal[
    "object_appeared",
    "object_disappeared",
    "object_moved",
    "scene_change",
    "expected_object_missing",
]
Component = Literal["detector", "tracker", "event_engine", "vlm", "monitor", "capture"]
Severity = Literal["info", "warning", "critical"]
ErrorCode = Literal[
    "VLM_TIMEOUT", "VLM_BAD_JSON", "VLM_UNAVAILABLE",
    "CAMERA_DISCONNECTED", "DETECTOR_FAILED", "QUEUE_FULL", "INTERNAL",
]

Unit = Annotated[float, Field(ge=0.0, le=1.0)]
NonEmpty = Annotated[str, Field(min_length=1)]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


def _check_iso_wall(v: Optional[str]) -> Optional[str]:
    """Wall times must be real ISO 8601 with a timezone (e.g. ...Z or +05:30)."""
    if v is None:
        return v
    try:
        parsed = datetime.fromisoformat(v.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"not an ISO 8601 time: {v!r}") from exc
    if parsed.tzinfo is None:
        raise ValueError("wall time must include a timezone, e.g. 'Z' or '+05:30'")
    return v


# ------------------------------------------------------------------ small parts
class Confidence(Strict):
    """A score plus what kind of score it is. Kinds are never mixed or compared."""
    value: Unit
    kind: ConfidenceKind
    method: Optional[str] = None  # free detail, e.g. "yolo26n conf"


class Source(Strict):
    module: Literal["perception"]
    component: Component
    model: Optional[str] = None  # e.g. "yolo26n.pt", "qwen2.5vl:3b"


class FrameRef(Strict):
    frame_id: Optional[int] = Field(default=None, ge=0)  # frame number in the video / stream
    image_uri: Optional[str] = None  # saved frame or crop, if any


class Location(Strict):
    """Where an object is. 'unknown' is always allowed and is the honest default."""
    location_id: NonEmpty = UNKNOWN_LOCATION  # e.g. "loc_table_1", or "unknown"
    relation: Relation = "UNKNOWN"
    basis: LocationBasis = "unknown"  # what evidence supports this location
    text: Optional[str] = None  # free text, e.g. VLM's "on the wooden table"

    @model_validator(mode="after")
    def _honest_unknown(self):
        if self.basis == "unknown":
            # Nothing supports a location: say so plainly.
            if self.location_id != UNKNOWN_LOCATION or self.relation != "UNKNOWN" or self.text:
                raise ValueError("basis 'unknown' requires location_id 'unknown', relation UNKNOWN and no text")
        if self.basis == "vlm_text" and not self.text:
            raise ValueError("basis 'vlm_text' requires the VLM's text")
        # location_id may stay 'unknown' with VLM text ("on the wooden table") when no anchor id applies.
        return self


def _check_bbox(b: list[float]) -> list[float]:
    if len(b) != 4:
        raise ValueError("bbox must be [x1, y1, x2, y2]")
    if not all(0.0 <= v <= 1.0 for v in b):
        raise ValueError("bbox values must be fractions of the image, 0-1")
    x1, y1, x2, y2 = b
    if not (x1 < x2 and y1 < y2):
        raise ValueError("bbox must have x1 < x2 and y1 < y2")
    return b


class ObservedObject(Strict):
    track_id: Optional[int] = Field(default=None, ge=0)  # temporary; only meaningful in this session
    object_id: Optional[str] = Field(default=None, min_length=1)  # candidate identity, not a guarantee
    identity_confidence: Optional[Confidence] = None
    class_: NonEmpty = Field(alias="class")  # e.g. "bottle"
    bbox: Optional[list[float]] = None  # [x1, y1, x2, y2] fractions 0-1
    confidence: Optional[Confidence] = None  # None = no score available (allowed for VLM)
    state: ObjectState
    location: Location = Field(default_factory=Location)
    description: Optional[str] = None  # e.g. "black water bottle" (usually from the VLM)

    @field_validator("bbox")
    @classmethod
    def _bbox(cls, v):
        return None if v is None else _check_bbox(v)

    @model_validator(mode="after")
    def _identity_present(self):
        if self.track_id is None and self.object_id is None:
            raise ValueError("an object needs a track_id, an object_id, or both")
        return self


# ------------------------------------------------------------------ envelope
class Envelope(Strict):
    schema_version: Literal["1.0"]
    msg_id: NonEmpty  # unique per message; memory uses it to drop duplicates
    session_id: NonEmpty  # one perception run
    source: Source

    # Capture time = when the evidence happened in the world. At least one is required.
    video_t_s: Optional[float] = Field(default=None, ge=0)  # seconds into a prerecorded video
    t_capture_mono_ns: Optional[int] = Field(default=None, ge=0)  # compare only within one session_id
    t_capture_wall: Optional[str] = None  # real clock only; never invented

    # Processing time = when perception sent it (for measuring delay only).
    t_sent_wall: Optional[str] = None

    _wall = field_validator("t_capture_wall", "t_sent_wall")(classmethod(lambda cls, v: _check_iso_wall(v)))

    @model_validator(mode="after")
    def _has_capture_time(self):
        if self.video_t_s is None and self.t_capture_mono_ns is None and self.t_capture_wall is None:
            raise ValueError("need at least one capture time: video_t_s, t_capture_mono_ns or t_capture_wall")
        return self


# ------------------------------------------------------------------ the four messages
class Observation(Envelope):
    msg_type: Literal["observation"]
    provenance: Provenance
    frame_ref: FrameRef = Field(default_factory=FrameRef)
    request_ref: Optional[str] = Field(default=None, min_length=1)  # VLM: msg_id of the event that asked
    objects: list[ObservedObject] = Field(default_factory=list)  # empty = looked, saw nothing listed

    @model_validator(mode="after")
    def _evidence_rules(self):
        is_vlm = self.source.component == "vlm"
        if is_vlm:
            if self.provenance != "vlm_interpreted":
                raise ValueError("VLM observations must have provenance 'vlm_interpreted'")
            if not self.request_ref:
                raise ValueError("VLM observations must carry request_ref (the event that asked)")
            for o in self.objects:
                for c in (o.confidence, o.identity_confidence):
                    if c is not None and c.kind == "detector_score":
                        raise ValueError("a VLM observation cannot carry a detector_score confidence")
        else:
            if self.source.component not in ("detector", "tracker"):
                raise ValueError("observations come from detector, tracker or vlm")
            if self.provenance != "observed":
                raise ValueError("detector/tracker observations must have provenance 'observed'")
            for o in self.objects:
                if o.confidence is None:
                    raise ValueError("detector/tracker objects need a confidence")
                if o.confidence.kind not in DETECTOR_KINDS:
                    raise ValueError("detector/tracker confidence must be detector_score, tracker_score or heuristic")
                if o.state in ("visible", "held", "occluded") and o.bbox is None:
                    raise ValueError(f"detector object in state {o.state!r} needs a bbox")
        return self


class Event(Envelope):
    msg_type: Literal["event"]
    event_type: EventType
    dedup_key: NonEmpty  # e.g. "obj_bottle_01|object_disappeared|loc_table_1"
    objects: list[str] = Field(default_factory=list)  # object_ids or "track:<n>"; may be empty
    priority: Unit = 0.5
    from_location: Optional[Location] = None
    to_location: Optional[Location] = None
    frame_refs: list[FrameRef] = Field(default_factory=list)
    evidence: dict[str, Any] = Field(default_factory=dict)  # free-form detail
    vlm_requested: bool = False


class CameraStatus(Strict):
    state: Literal["ok", "degraded", "disconnected"]
    fps: Optional[float] = Field(default=None, ge=0)
    dropped_frames: Optional[int] = Field(default=None, ge=0)


class VlmStatus(Strict):
    state: Literal["idle", "busy", "down", "disabled"]
    queue_depth: Optional[int] = Field(default=None, ge=0)
    last_latency_ms: Optional[int] = Field(default=None, ge=0)


class SensorStatus(Envelope):
    """Diagnostic only. A disconnected camera is a visibility gap, not proof an object left."""
    msg_type: Literal["sensor_status"]
    camera: CameraStatus
    vlm: Optional[VlmStatus] = None
    cpu_pct: Optional[float] = Field(default=None, ge=0)
    ram_mb: Optional[float] = Field(default=None, ge=0)


class Error(Envelope):
    """Diagnostic only. Never creates sightings or movement events."""
    msg_type: Literal["error"]
    code: ErrorCode
    severity: Severity
    recoverable: bool
    related_msg_id: Optional[str] = None
    detail: Optional[str] = None


# ------------------------------------------------------------------ parse / send
Message = Annotated[Union[Observation, Event, SensorStatus, Error], Field(discriminator="msg_type")]
_adapter = TypeAdapter(Message)


def parse_message(data: Union[dict, str, bytes]) -> Union[Observation, Event, SensorStatus, Error]:
    """Validate one message. Returns the typed model or raises pydantic.ValidationError."""
    if isinstance(data, (str, bytes)):
        data = json.loads(data)
    return _adapter.validate_python(data)


def to_json(msg: BaseModel) -> str:
    """Serialize with contract field names ('class', not 'class_'), dropping empty optionals."""
    return msg.model_dump_json(by_alias=True, exclude_none=True)


def is_diagnostic(msg: BaseModel) -> bool:
    """True for sensor_status and error: memory must not create sightings from these."""
    return getattr(msg, "msg_type", None) in DIAGNOSTIC_TYPES


__all__ = [
    "SCHEMA_VERSION", "DIAGNOSTIC_TYPES", "UNKNOWN_LOCATION",
    "Confidence", "Source", "FrameRef", "Location", "ObservedObject",
    "Observation", "Event", "CameraStatus", "VlmStatus", "SensorStatus", "Error",
    "parse_message", "to_json", "is_diagnostic",
]
