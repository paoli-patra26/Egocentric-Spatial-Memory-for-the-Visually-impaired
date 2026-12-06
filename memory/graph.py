"""Milestone 2: in-memory graph data structures.

Stage 2.1 built the structures; Stage 2.2 added what the message builder (memory/build_graph.py) needs:
VLM answer nodes, raw message metadata on evidence nodes, "seen" detector states, a new-instance call for
reused track ids, and transactions. Stage 2.3 added memory-level objects (ObjectKey / ObjectNode, INSTANCE_OF)
and duplicate-report edges (EVENT_DUPLICATE_OF, ANSWER_DUPLICATE_OF). Stage 2.4 added place anchors
(PlaceKey / PlaceNode, AT_PLACE, EVENT_FROM_PLACE, EVENT_TO_PLACE) and evidence-checked spatial relations
between track instances (SpatialRelationKey / SpatialRelationNode, INVOLVES). This module still handles no
messages itself; memory/objects.py decides identities and memory/spatial.py decides spatial relations.

What lives here
- Keys: SessionKey, TrackKey (session_id, track_id, instance), SightingKey, LocationClaimKey, EventKey,
  VlmAnswerKey (session_id, msg_id), ObjectKey (session_id, track_id, instance of its founding track
  instance), PlaceKey (session_id, location_id), SpatialRelationKey (session_id, relation, a, b, place).
  The structured fields ARE the identity; str(key) is only for display.
- Nodes: SessionNode, TrackNode, SightingNode, LocationClaimNode, EventNode, VlmAnswerNode, ObjectNode,
  PlaceNode, SpatialRelationNode (frozen
  dataclasses whose nested data is frozen too: dicts become read-only mappings, lists become tuples).
- Edges: a fixed set of types, each allowed only between specific node kinds and never across sessions.
  SEEN_IN, IN_SESSION, CLAIMS_LOCATION and IN_ANSWER are structural: the graph creates them itself.
  ANSWERS goes from a VLM answer node to exactly the event its request_ref names.
  POSSIBLY_SAME_AS is undirected and stored once, in a canonical direction.
  INSTANCE_OF (track instance -> memory object) is structural, created by add_object only.
  EVENT_DUPLICATE_OF / ANSWER_DUPLICATE_OF mark a report whose content equals an earlier one (only the msg_id
  and send time differ); the graph checks the content and that each duplicate points at a first report.
  AT_PLACE links a location claim to the place its location_id names; EVENT_FROM_PLACE / EVENT_TO_PLACE link
  an event to the place its from_location / to_location names (checked against the stored values).
  INVOLVES (spatial relation -> each of its two track instances) is structural, created by
  add_spatial_relation only.
- MemoryGraph: the container. All changes go through its methods. Nothing is ever removed.
  transaction() groups several changes so they apply completely or not at all.
- GraphConfig: identity-link settings, stored for Stage 2.5 and not used yet.

Rules kept on purpose
- Object status (visible / not_currently_visible / possibly_carried) and camera coverage (gaps on the
  Session) are separate. Recording a gap never touches any track.
- A tracker track_id is only meaningful inside one session; a track_id reused after its track was
  closed becomes a new instance (#2, #3, ...). A closed track takes no new detector evidence; it only
  accepts delayed VLM evidence about a moment at or before it was last seen. start_new_instance() starts
  a new instance while the newest one is still open (only for evidence that the tracker reused the id);
  the old instance is left exactly as it was.
- Detector sightings in a SEEN state (visible, held, occluded: the states the contract requires a bbox for)
  are the only source of a track's first_seen / last_seen (updated by add_sighting). Detector sightings in
  the lost / out_of_frame / unknown states are stored but move no times. VLM sightings never move them.
- A VLM observation message is ONE VlmAnswerNode, also when it lists zero objects: an empty answer is a
  real answer, not a missing one. Its sightings need that node first and are linked to it by IN_ANSWER.
- The current status comes from the chronologically latest status entry, not from the latest call.
  A track can only be closed once its current status is no longer 'visible'.
- Every time is a CAPTURE time (video_t_s or t_capture_mono_ns of the evidence), never a send time.
  Each session must declare its time basis explicitly (memory.ingest's session_time_basis gives it):
  video_t_s times are finite seconds >= 0, stored as floats; t_capture_mono_ns times must be integers
  >= 0 and stay integers (no precision loss). Units are never guessed from a value's size.
- Identifiers (session_id, msg_id, cause_msg_id, source_component, request_ref) are non-empty strings;
  free text (description, location text) is a string or None. Nothing is converted silently.
- Location claims keep the contract's relation, text, basis and location_id exactly as received, and must
  satisfy the contract's own rules (basis 'unknown' means everything unknown; 'vlm_text' needs its text).
- A place is only ever a location_id perception sent (never 'unknown', never invented). A spatial relation
  is checked against its evidence: the graph computes its times and support from the evidence nodes, so a
  relation cannot claim more than its evidence shows.
- meta (on sightings, events and VLM answers) keeps raw message fields the graph does not interpret
  (frame references, send time, model names, ...), deep-frozen, finite numbers only.
- to_dict() is deterministic: the same content gives the same output whatever the insertion order.

Not a security boundary
- Python cannot truly hide attributes: code can still reach MemoryGraph._nodes or call
  object.__setattr__ on a frozen node. Those are not supported. Callers must use the public methods;
  the invariants above are guaranteed only for changes made through them.

Never imports torch, sqlite3, perception or the old prototype modules, and does no file I/O.
"""
from __future__ import annotations

import json
import math
from contextlib import contextmanager
from dataclasses import dataclass, field, fields, replace
from types import MappingProxyType
from typing import Any, Mapping, Optional, Union, get_args

from shared.schemas.messages import (
    ConfidenceKind, EventType, LocationBasis, ObjectState, Provenance, Relation,
)

TRACK_STATUSES = ("visible", "not_currently_visible", "possibly_carried")
# Stage 2.3: why the track instances of one memory object are one object
OBJECT_BASES = ("single_instance", "perception_object_id")
# Stage 2.4: spatial relation -> its status. co_visible: both instances detected (visible / held / occluded)
# in the same detector frame (see detector_frame); it says nothing about distance. same_place: both instances
# claimed at the same known place anchor while both claims held; inferred by memory from those claims.
SPATIAL_RELATIONS = MappingProxyType({"co_visible": "observed", "same_place": "inferred"})
UNKNOWN_LOCATION = "unknown"  # the contract's "no anchor" location_id
# Tie-break for status entries with the same capture time: the later item in this tuple wins, so a
# disappearance decided for the last-seen moment outranks the sighting at that same moment.
_STATUS_RANK = {s: i for i, s in enumerate(TRACK_STATUSES)}
TIME_BASES = ("video_t_s", "t_capture_mono_ns")
# Detector states meaning "detected in this frame" (the contract requires a bbox exactly for these). Only
# detector sightings in these states move a track's first_seen / last_seen.
SEEN_STATES = ("visible", "held", "occluded")
RELATIONS = get_args(Relation)
LOCATION_BASES = get_args(LocationBasis)
PROVENANCES = get_args(Provenance)
OBJECT_STATES = get_args(ObjectState)
CONFIDENCE_KINDS = get_args(ConfidenceKind)
EVENT_TYPES = get_args(EventType)
# Class-vote weights are stored as integer nano-units (precision 1e-9), so sums are exact and never depend
# on insertion order. A positive weight smaller than half a nano-unit would round to 0 and is rejected.
_VOTE_SCALE = 10 ** 9
# Which source component may report which provenance (mirrors the contract's Observation rules).
COMPONENTS_FOR_PROVENANCE = MappingProxyType({"observed": ("detector", "tracker"), "vlm_interpreted": ("vlm",)})


class GraphError(ValueError):
    """A change that would make the graph inconsistent (duplicate node, bad edge, invalid time...)."""


# ------------------------------------------------------------------ validation helpers
def _ident(name: str, v) -> str:
    """An identifier: a non-empty string (never converted from another type)."""
    if not isinstance(v, str) or not v:
        raise GraphError(f"{name} must be a non-empty string, got {v!r}")
    return v


def _opt_ident(name: str, v) -> Optional[str]:
    return None if v is None else _ident(name, v)


def _opt_text(name: str, v) -> Optional[str]:
    """Free text: a string or None."""
    if v is not None and not isinstance(v, str):
        raise GraphError(f"{name} must be a string or None, got {type(v).__name__}")
    return v


def _capture_time(basis: str, name: str, v) -> Union[int, float]:
    """Validate and normalise a capture time for a session's time basis.

    video_t_s: int or float, finite and >= 0, stored as float (so 1 and 1.0 are identical). No upper bound.
    t_capture_mono_ns: int >= 0 only, stored as int (a float could already have lost nanosecond precision).
    """
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise GraphError(f"{name} must be a number, got {type(v).__name__}")
    if basis == "t_capture_mono_ns":
        if not isinstance(v, int) or v < 0:
            raise GraphError(f"{name} must be an integer >= 0 in a t_capture_mono_ns session, got {v!r}")
        return v
    if not math.isfinite(v) or v < 0:
        raise GraphError(f"{name} must be finite and >= 0, got {v!r}")
    return float(v)


def _time(name: str, v) -> Union[int, float]:
    """A plain duration/time setting: a real number, finite and >= 0 (bool is not a number here)."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise GraphError(f"{name} must be a number, got {type(v).__name__}")
    if not math.isfinite(v) or v < 0:
        raise GraphError(f"{name} must be finite and >= 0, got {v!r}")
    return v


def _unit(name: str, v) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0.0 <= v <= 1.0:
        raise GraphError(f"{name} must be a number between 0 and 1, got {v!r}")
    return float(v)


def _freeze(v, path="value"):
    """Deep, read-only copy: dicts -> read-only mappings (str keys), lists/tuples -> tuples."""
    if v is None or isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, float):
        if not math.isfinite(v):
            raise GraphError(f"{path} must be finite, got {v!r}")
        return v
    if isinstance(v, Mapping):
        out = {}
        for k, x in v.items():
            if not isinstance(k, str):
                raise GraphError(f"{path} keys must be strings, got {type(k).__name__}")
            out[k] = _freeze(x, f"{path}.{k}")
        return MappingProxyType(out)
    if isinstance(v, (list, tuple)):
        return tuple(_freeze(x, f"{path}[{i}]") for i, x in enumerate(v))
    raise GraphError(f"{path}: unsupported type {type(v).__name__} (use dict, list, str, number, bool, None)")


def _meta(meta) -> Mapping[str, Any]:
    """Raw message fields kept as received: a mapping (or None), deep-frozen, finite numbers only."""
    if meta is None:
        return MappingProxyType({})
    if not isinstance(meta, Mapping):
        raise GraphError("meta must be a mapping")
    return _freeze(meta, "meta")


# ------------------------------------------------------------------ configuration
@dataclass(frozen=True)
class GraphConfig:
    """Identity-link settings for Stage 2.5. Stored only; nothing reads them yet."""
    link_threshold: float = 0.7
    link_window_s: float = 6.0

    def __post_init__(self):
        _unit("link_threshold", self.link_threshold)
        if _time("link_window_s", self.link_window_s) <= 0:
            raise GraphError("link_window_s must be > 0")


# ------------------------------------------------------------------ keys
@dataclass(frozen=True, order=True)
class SessionKey:
    session_id: str

    def __post_init__(self):
        _ident("session_id", self.session_id)

    def __str__(self):
        return f"ses:{self.session_id}"


@dataclass(frozen=True, order=True)
class TrackKey:
    session_id: str
    track_id: int
    instance: int  # 1 for the first track with this id in the session; +1 each time the id is reused

    def __post_init__(self):
        _ident("session_id", self.session_id)
        for name in ("track_id", "instance"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int) or v < (1 if name == "instance" else 0):
                raise GraphError(f"{name} must be an int >= {1 if name == 'instance' else 0}, got {v!r}")

    def __str__(self):
        return f"trk:{self.session_id}:{self.track_id}#{self.instance}"


@dataclass(frozen=True, order=True)
class SightingKey:
    session_id: str
    msg_id: str
    track: TrackKey  # one observation message can hold several objects

    def __post_init__(self):
        _check_evidence_key(self)

    def __str__(self):
        return f"sig:{self.session_id}:{self.msg_id}:{self.track.track_id}#{self.track.instance}"


@dataclass(frozen=True, order=True)
class LocationClaimKey:
    session_id: str
    msg_id: str
    track: TrackKey

    def __post_init__(self):
        _check_evidence_key(self)

    def __str__(self):
        return f"loc:{self.session_id}:{self.msg_id}:{self.track.track_id}#{self.track.instance}"


@dataclass(frozen=True, order=True)
class EventKey:
    session_id: str
    msg_id: str

    def __post_init__(self):
        _ident("session_id", self.session_id)
        _ident("msg_id", self.msg_id)

    def __str__(self):
        return f"evt:{self.session_id}:{self.msg_id}"


@dataclass(frozen=True, order=True)
class VlmAnswerKey:
    """One VLM observation message (the VLM's reply to one request), whatever number of objects it lists."""
    session_id: str
    msg_id: str

    def __post_init__(self):
        _ident("session_id", self.session_id)
        _ident("msg_id", self.msg_id)

    def __str__(self):
        return f"ans:{self.session_id}:{self.msg_id}"


@dataclass(frozen=True, order=True)
class ObjectKey:
    """A memory-level object (Stage 2.3) inside one session, named after its founding track instance (the
    chronologically first member), so the same input always gives the same id. Not a tracker id."""
    session_id: str
    track_id: int
    instance: int

    def __post_init__(self):
        TrackKey(self.session_id, self.track_id, self.instance)  # same rules as the founding instance

    @property
    def founder(self) -> TrackKey:
        return TrackKey(self.session_id, self.track_id, self.instance)

    def __str__(self):
        return f"obj:{self.session_id}:{self.track_id}#{self.instance}"


@dataclass(frozen=True, order=True)
class PlaceKey:
    """Stage 2.4: a place anchor perception named (a location_id other than 'unknown'), inside one session.
    Anchor ids are not compared across sessions."""
    session_id: str
    location_id: str

    def __post_init__(self):
        _ident("session_id", self.session_id)
        _ident("location_id", self.location_id)
        if self.location_id == UNKNOWN_LOCATION:
            raise GraphError("'unknown' is not a place: it means no anchor applies")

    def __str__(self):
        return f"plc:{self.session_id}:{self.location_id}"


@dataclass(frozen=True, order=True)
class SpatialRelationKey:
    """Stage 2.4: one spatial relation between two track instances of one session. Both relations are
    symmetric, so a < b always. place: the location_id for same_place, "" for co_visible."""
    session_id: str
    relation: str
    a: TrackKey
    b: TrackKey
    place: str = ""

    def __post_init__(self):
        _ident("session_id", self.session_id)
        if self.relation not in SPATIAL_RELATIONS:
            raise GraphError(f"unknown spatial relation {self.relation!r}; allowed: {tuple(SPATIAL_RELATIONS)}")
        for name in ("a", "b"):
            k = getattr(self, name)
            if not isinstance(k, TrackKey):
                raise GraphError(f"{name} must be a TrackKey, got {type(k).__name__}")
            if k.session_id != self.session_id:
                raise GraphError(f"{name} {k} is not in session {self.session_id}")
        if not self.a < self.b:
            raise GraphError(f"a must sort before b and differ from it ({self.a}, {self.b})")
        if not isinstance(self.place, str):
            raise GraphError("place must be a string")
        if self.relation == "same_place":
            PlaceKey(self.session_id, self.place)  # a real anchor id
        elif self.place != "":
            raise GraphError(f"{self.relation} has no place")

    def __str__(self):
        pair = f"{self.a.track_id}#{self.a.instance}~{self.b.track_id}#{self.b.instance}"
        return f"spr:{self.session_id}:{self.relation}:{pair}" + (f"@{self.place}" if self.place else "")


def _check_evidence_key(key):
    _ident("session_id", key.session_id)
    _ident("msg_id", key.msg_id)
    if not isinstance(key.track, TrackKey):
        raise GraphError(f"track must be a TrackKey, got {type(key.track).__name__}")
    if key.track.session_id != key.session_id:
        raise GraphError(f"key session {key.session_id} differs from its track's session {key.track.session_id}")


NodeKey = Union[SessionKey, TrackKey, SightingKey, LocationClaimKey, EventKey, VlmAnswerKey, ObjectKey, PlaceKey,
                SpatialRelationKey]
_KIND_ORDER = {SessionKey: 0, TrackKey: 1, SightingKey: 2, LocationClaimKey: 3, EventKey: 4, VlmAnswerKey: 5,
               ObjectKey: 6, PlaceKey: 7, SpatialRelationKey: 8}


def _flat(key) -> tuple:
    out = []
    for f in fields(key):
        v = getattr(key, f.name)
        out.extend(_flat(v) if isinstance(v, TrackKey) else (v,))
    return tuple(out)


def _sort_key(key) -> tuple:
    return (_KIND_ORDER[type(key)], _flat(key))


# ------------------------------------------------------------------ nodes
@dataclass(frozen=True)
class CoverageGap:
    """A stretch of time the camera could not observe anything. Not a statement about any object."""
    start: Union[int, float]
    end: Optional[Union[int, float]]  # None = still open when the input ended
    time_basis: str  # one of TIME_BASES
    cause_msg_id: Optional[str] = None


@dataclass(frozen=True)
class SessionNode:
    key: SessionKey
    time_basis: str  # one of TIME_BASES (required); every capture time in this session uses it
    coverage_gaps: tuple[CoverageGap, ...] = ()  # sorted by start, never overlapping


@dataclass(frozen=True)
class StatusChange:
    t: Union[int, float]
    status: str
    cause_msg_id: Optional[str] = None

    def order(self) -> tuple:
        # Equal times: status rank, then "no cause" before any cause, then the cause text. cause_msg_id is
        # None or a non-empty string, so no two different entries share an order key.
        no_cause = self.cause_msg_id is None
        return (self.t, _STATUS_RANK[self.status], 0 if no_cause else 1, self.cause_msg_id or "")


@dataclass(frozen=True)
class TrackNode:
    """One tracker track instance. Change it only through MemoryGraph methods."""
    key: TrackKey
    class_vote_units: tuple[tuple[str, int], ...] = ()  # sorted (class, summed weight in nano-units)
    first_seen: Optional[Union[int, float]] = None
    last_seen: Optional[Union[int, float]] = None
    status_history: tuple[StatusChange, ...] = ()  # chronological (see StatusChange.order)
    closed: bool = False

    @property
    def class_votes(self) -> tuple[tuple[str, float], ...]:
        """(class, summed weight), sorted by class. Exact sums, so the result never depends on order."""
        return tuple((c, u / _VOTE_SCALE) for c, u in self.class_vote_units)

    @property
    def label(self) -> Optional[str]:
        """Class with the highest vote; ties broken alphabetically (deterministic)."""
        if not self.class_vote_units:
            return None
        return sorted(self.class_vote_units, key=lambda cu: (-cu[1], cu[0]))[0][0]

    @property
    def status(self) -> Optional[str]:
        """Status of the chronologically latest entry; None until something sets one."""
        return self.status_history[-1].status if self.status_history else None


@dataclass(frozen=True)
class SightingNode:
    key: SightingKey
    t: Union[int, float]  # capture time of the frame, never the send time
    provenance: str
    cls: str
    state: str
    source_component: str
    confidence_value: Optional[float] = None
    confidence_kind: Optional[str] = None
    bbox: Optional[tuple[float, float, float, float]] = None
    description: Optional[str] = None
    meta: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))  # raw fields, deeply read-only


@dataclass(frozen=True)
class LocationClaimNode:
    key: LocationClaimKey
    t: Union[int, float]
    relation: str
    basis: str
    location_id: str = "unknown"  # as received; memory never invents one
    text: Optional[str] = None


@dataclass(frozen=True)
class EventNode:
    key: EventKey
    event_type: str
    t: Union[int, float]
    priority: float = 0.5
    vlm_requested: bool = False
    decided_at: Optional[Union[int, float]] = None
    evidence: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))  # deeply read-only
    meta: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))  # raw fields, deeply read-only


@dataclass(frozen=True)
class VlmAnswerNode:
    """One VLM observation message. object_count == 0 is a real, empty answer ("looked, listed nothing"),
    which is different from a request that never got an answer (no node at all)."""
    key: VlmAnswerKey
    t: Union[int, float]  # capture time of the frame the VLM looked at (not when the answer arrived)
    request_ref: str  # msg_id of the event that asked; ANSWERS may only point at that event
    object_count: int  # number of objects the VLM listed
    meta: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))  # raw fields, deeply read-only
    provenance: str = field(default="vlm_interpreted", init=False)  # always: perception's VLM tier


@dataclass(frozen=True)
class ObjectNode:
    """Stage 2.3: one memory-level object, i.e. the track instances the evidence says are one physical object
    (each also linked by INSTANCE_OF). It holds identity only; times, status and locations stay on the
    instances and their evidence, so nothing is copied or overwritten (see memory/objects.py for views)."""
    key: ObjectKey
    basis: str  # one of OBJECT_BASES
    members: tuple[TrackKey, ...]  # chronological (by first detection); members[0] is the founder
    object_ids: tuple[str, ...] = ()  # perception's candidate object_ids seen on the members (sorted)
    evidence: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))  # why, deeply read-only


@dataclass(frozen=True)
class PlaceNode:
    """Stage 2.4: a place anchor perception named. Claims and events point at it (AT_PLACE, EVENT_*_PLACE)."""
    key: PlaceKey


@dataclass(frozen=True)
class SpatialRelationNode:
    """Stage 2.4: a spatial relation with the evidence it rests on. status, first_t, last_t and support are
    computed by the graph from the evidence (see MemoryGraph.add_spatial_relation), never given."""
    key: SpatialRelationKey
    status: str  # SPATIAL_RELATIONS[relation]: observed / inferred
    first_t: Union[int, float]
    last_t: Union[int, float]
    support: int  # co_visible: shared frames; same_place: claims
    evidence: tuple  # sorted SightingKeys (co_visible) or LocationClaimKeys (same_place)
    detail: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))  # why / caveats, read-only


Node = Union[SessionNode, TrackNode, SightingNode, LocationClaimNode, EventNode, VlmAnswerNode, ObjectNode,
             PlaceNode, SpatialRelationNode]


# ------------------------------------------------------------------ edges
# edge type -> (allowed source key type, allowed target key type). Read-only.
EDGE_TYPES = MappingProxyType({
    "IN_SESSION": (TrackKey, SessionKey),
    "SEEN_IN": (SightingKey, TrackKey),
    "CLAIMS_LOCATION": (SightingKey, LocationClaimKey),
    "IN_ANSWER": (SightingKey, VlmAnswerKey),  # a VLM sighting -> the answer message it belongs to
    "ABOUT": (EventKey, TrackKey),
    "ANSWERS": (VlmAnswerKey, EventKey),  # an answer -> the event its request_ref names
    "POSSIBLY_SAME_AS": (TrackKey, TrackKey),
    "INSTANCE_OF": (TrackKey, ObjectKey),  # Stage 2.3: a track instance -> its memory object
    "EVENT_DUPLICATE_OF": (EventKey, EventKey),  # a repeated report -> the first report of the same content
    "ANSWER_DUPLICATE_OF": (VlmAnswerKey, VlmAnswerKey),
    "AT_PLACE": (LocationClaimKey, PlaceKey),  # Stage 2.4: a claim -> the anchor its location_id names
    "EVENT_FROM_PLACE": (EventKey, PlaceKey),  # an event -> the anchor its from_location names
    "EVENT_TO_PLACE": (EventKey, PlaceKey),  # an event -> the anchor its to_location names
    "INVOLVES": (SpatialRelationKey, TrackKey),  # a spatial relation -> each of its two track instances
})
# created by the graph only
STRUCTURAL_EDGE_TYPES = frozenset({"IN_SESSION", "SEEN_IN", "CLAIMS_LOCATION", "IN_ANSWER", "INSTANCE_OF",
                                   "INVOLVES"})
PLACE_EDGE_TYPES = MappingProxyType({"EVENT_FROM_PLACE": "from_location", "EVENT_TO_PLACE": "to_location"})
DUPLICATE_EDGE_TYPES = frozenset({"EVENT_DUPLICATE_OF", "ANSWER_DUPLICATE_OF"})
UNDIRECTED_EDGE_TYPES = frozenset({"POSSIBLY_SAME_AS"})  # stored once, smaller key first


@dataclass(frozen=True)
class Edge:
    type: str
    source: NodeKey
    target: NodeKey
    props: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))  # deeply read-only

    def sort_key(self) -> tuple:
        return (self.type, _sort_key(self.source), _sort_key(self.target))

    def touches(self, key) -> bool:
        return self.source == key or self.target == key


def _same_report(a, b) -> bool:
    """Two event or answer nodes report the same content: every field equal except the key (msg_id) and the
    send time in meta."""
    if type(a) is not type(b):
        return False
    for f in fields(a):
        if f.name not in ("key", "meta") and getattr(a, f.name) != getattr(b, f.name):
            return False
    return ({k: v for k, v in a.meta.items() if k != "t_sent_wall"}
            == {k: v for k, v in b.meta.items() if k != "t_sent_wall"})


def _plain(v):
    """Convert keys, nodes and read-only mappings to plain JSON-friendly values (sorted dict keys)."""
    if isinstance(v, tuple(_KIND_ORDER)):
        return str(v)
    if isinstance(v, Mapping):
        return {str(k): _plain(x) for k, x in sorted(v.items(), key=lambda kv: str(kv[0]))}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if hasattr(v, "__dataclass_fields__"):
        out = {f.name: _plain(getattr(v, f.name)) for f in fields(v)}
        if isinstance(v, TrackNode):
            out.update(class_votes=_plain(v.class_votes), label=v.label, status=v.status)
        return out
    return v


FRAME_IDENTITIES = ("frame_id", "same_message")  # how detector_frame() identified a sighting's frame


def frame_sender(node: SightingNode) -> str:
    """The sender of a sighting's message, as the contract names it: source.component and source.model (None
    when not sent), as a canonical JSON string. The contract numbers frames "in the video / stream" without
    saying whose counter that is, and allows two detector-provenance components (detector, tracker) in one
    session, so a frame_id is only comparable between messages of the same sender."""
    return json.dumps([node.source_component, node.meta.get("source_model")], default=str)


def detector_frame(node: SightingNode) -> tuple:
    """The detector frame a sighting comes from, as a sortable key (capture time first).

    - (t, "frame_id", sender, n): the message's frame_ref.frame_id n (kept in the sighting's meta by
      build_graph), scoped to its sender (frame_sender). Two sightings are in one frame only if they have the
      same capture time, the same sender AND the same frame_id: different frame_ids at one timestamp are
      different frames, and equal frame_ids from different senders are never assumed to be one frame (the
      contract does not promise one frame numbering shared by all senders).
    - (t, "same_message", msg_id): no frame_id was sent. One observation message reports one frame, so only
      sightings of that same message are known to share it; sightings of different messages without a
      frame_id are never assumed to be one frame, even at the same capture time. No frame identity is invented.
    A frame_id that is not a non-negative int (impossible for contract messages) counts as absent."""
    fid = node.meta.get("frame_id")
    if isinstance(fid, int) and not isinstance(fid, bool) and fid >= 0:
        return (node.t, "frame_id", frame_sender(node), fid)
    return (node.t, "same_message", node.key.msg_id)


# ------------------------------------------------------------------ the graph
class MemoryGraph:
    """
    In-memory graph. Nodes and edges can be added and tracks updated; nothing is ever removed.

    Use only the public methods. Attributes starting with "_" are internal: Python does not stop
    anyone from touching them, but doing so can break the graph's invariants.
    Every public method either succeeds completely or raises GraphError and changes nothing.
    """

    def __init__(self, config: Optional[GraphConfig] = None):
        if config is not None and not isinstance(config, GraphConfig):
            raise GraphError("config must be a GraphConfig")
        self._config = config or GraphConfig()
        self._nodes: dict[NodeKey, Node] = {}
        self._edges: dict[tuple, Edge] = {}
        self._latest_instance: dict[tuple[str, int], int] = {}  # (session_id, track_id) -> newest instance
        self._object_of: dict[TrackKey, ObjectKey] = {}  # Stage 2.3: track instance -> its memory object
        self._in_transaction = False

    @property
    def config(self) -> GraphConfig:
        return self._config

    # ---- transactions
    @contextmanager
    def transaction(self):
        """Group several changes so they apply completely or not at all:

            with graph.transaction():
                graph.open_track(...)
                graph.add_sighting(...)

        If anything inside the block raises (GraphError or any other exception), every change made inside
        it is undone (nodes, edges, track instance counters, session gaps, track state, object membership)
        and the exception is re-raised. Nested transactions are refused with GraphError.

        How: the four internal tables (_nodes, _edges, _latest_instance, _object_of) are copied on entry and
        put back on failure. A shallow copy is a complete snapshot here because nothing stored in them can change
        in place: keys and nodes are frozen dataclasses, their nested values are tuples, scalars or
        read-only mappings over private copies, and the instance counters are ints. Every change replaces
        a table entry; none edits a stored value. Cost: one copy of the tables per transaction.
        """
        if self._in_transaction:
            raise GraphError("nested transactions are not supported")
        tables = (self._nodes, self._edges, self._latest_instance, self._object_of)
        saved = tuple(dict(t) for t in tables)
        self._in_transaction = True
        try:
            yield self
        except BaseException:
            for table, copy in zip(tables, saved):
                table.clear()
                table.update(copy)
            raise
        finally:
            self._in_transaction = False

    # ---- generic
    def __contains__(self, key) -> bool:
        return isinstance(key, tuple(_KIND_ORDER)) and key in self._nodes

    def get(self, key: NodeKey) -> Node:
        if not isinstance(key, tuple(_KIND_ORDER)) or key not in self._nodes:
            raise GraphError(f"no node {key!r}")
        return self._nodes[key]

    def _add(self, node: Node) -> Node:
        if node.key in self._nodes:
            raise GraphError(f"node already exists: {node.key}")
        self._nodes[node.key] = node
        return node

    @staticmethod
    def _check_kind(key, kind):
        if not isinstance(key, kind):
            raise GraphError(f"expected {kind.__name__}, got {type(key).__name__}")

    def _require(self, key, kind):
        """The key must be of this kind AND already be in the graph."""
        self._check_kind(key, kind)
        return self.get(key)

    def _t(self, session_id: str, name: str, v):
        """A capture time validated against the session's own time basis."""
        return _capture_time(self.get(SessionKey(session_id)).time_basis, name, v)

    # ---- sessions
    def add_session(self, session_id: str, time_basis: str) -> SessionNode:
        """Add a session. time_basis is REQUIRED: the contract capture-time field every time in this session
        uses ("video_t_s" or "t_capture_mono_ns"), normally IngestResult.session_time_basis(session_id).
        A session ingestion marks unsupported (None) is refused."""
        key = SessionKey(session_id)  # validates the id
        if time_basis is None:
            raise GraphError(f"session {session_id} has no graph time basis (unsupported by ingestion); "
                             f"allowed: {TIME_BASES}")
        if time_basis not in TIME_BASES:
            raise GraphError(f"unknown time basis {time_basis!r}; allowed: {TIME_BASES}")
        return self._add(SessionNode(key, time_basis))

    def add_coverage_gap(self, session_id: str, start, end, time_basis: str,
                         cause_msg_id: Optional[str] = None) -> SessionNode:
        """Record that the camera could not observe. Changes the Session only, never a Track.

        start: >= 0. end: >= start, or None for a gap still open at the end of input. time_basis must be the
        session's. Gaps may not repeat or overlap; touching gaps (a.end == b.start) are allowed, but a
        zero-length gap may not sit on or inside another gap's range (including its boundaries).
        """
        key = SessionKey(session_id)
        node = self._require(key, SessionKey)
        if time_basis not in TIME_BASES:
            raise GraphError(f"unknown time basis {time_basis!r}; allowed: {TIME_BASES}")
        if time_basis != node.time_basis:
            raise GraphError(f"session {session_id} uses {node.time_basis!r}, not {time_basis!r}")
        cause_msg_id = _opt_ident("cause_msg_id", cause_msg_id)
        start = self._t(session_id, "gap start", start)
        if end is not None:
            end = self._t(session_id, "gap end", end)
            if end < start:
                raise GraphError(f"gap end {end} is before its start {start}")
        inf = math.inf
        n_end = inf if end is None else end
        for g in node.coverage_gaps:
            g_end = inf if g.end is None else g.end
            if (g.start, g.end) == (start, end):
                raise GraphError(f"duplicate gap {start}..{end} in session {session_id}")
            overlap = g.start < n_end and start < g_end  # half-open intervals: touching is fine
            point_new = start == n_end and g.start <= start <= g_end  # new zero-length gap on/in g
            point_old = g.start == g_end and start <= g.start <= n_end  # g is zero-length, on/in the new gap
            if overlap or point_new or point_old:
                raise GraphError(f"gap {start}..{end} overlaps existing gap {g.start}..{g.end}")
        gaps = tuple(sorted(node.coverage_gaps + (CoverageGap(start, end, time_basis, cause_msg_id),),
                            key=lambda g: (g.start, inf if g.end is None else g.end)))
        self._nodes[key] = replace(node, coverage_gaps=gaps)
        return self._nodes[key]

    # ---- tracks (all changes go through these methods)
    def open_track(self, session_id: str, track_id: int) -> TrackNode:
        """Return the newest instance of this track id if it is open, or create the next instance (and its
        IN_SESSION edge)."""
        n = self._newest_instance(session_id, track_id)
        if n is not None:
            current = self._nodes[TrackKey(session_id, track_id, n)]
            if not current.closed:
                return current
        return self._create_instance(session_id, track_id, (n or 0) + 1)

    def start_new_instance(self, session_id: str, track_id: int) -> TrackNode:
        """Create the next instance of a track id although its newest instance is still OPEN.

        Use only with explicit lifecycle evidence that the tracker started a NEW track under a reused id. An
        object_appeared event alone is not such evidence (the contract does not guarantee one per tracker
        track), so the Stage 2.2 builder never calls this. The previous instance is left exactly as it is:
        still open, with its last known status and times. Nothing is inferred about that earlier object (no
        disappearance, no removal). From now on open_track() returns the new instance. When the newest
        instance is closed, use open_track(), which already starts a new one."""
        n = self._newest_instance(session_id, track_id)
        if n is None:
            raise GraphError(f"track {track_id} has no instance in session {session_id} yet; use open_track")
        if self._nodes[TrackKey(session_id, track_id, n)].closed:
            raise GraphError(f"the newest instance of track {track_id} is closed; use open_track")
        return self._create_instance(session_id, track_id, n + 1)

    def _newest_instance(self, session_id: str, track_id: int) -> Optional[int]:
        self._require(SessionKey(session_id), SessionKey)
        if isinstance(track_id, bool) or not isinstance(track_id, int) or track_id < 0:
            raise GraphError(f"track_id must be an int >= 0, got {track_id!r}")
        return self._latest_instance.get((session_id, track_id))

    def _create_instance(self, session_id: str, track_id: int, instance: int) -> TrackNode:
        key = TrackKey(session_id, track_id, instance)
        node = self._add(TrackNode(key))
        self._latest_instance[(session_id, track_id)] = key.instance
        self._link("IN_SESSION", key, SessionKey(session_id))
        return node

    def _open_track_node(self, key: TrackKey) -> TrackNode:
        node = self._require(key, TrackKey)
        if node.closed:
            raise GraphError(f"track is closed: {key}")
        return node

    def add_class_vote(self, key: TrackKey, cls: str, weight: float = 1.0) -> TrackNode:
        """Add weight (> 0, precision 1e-9) to a class for an open track."""
        node = self._open_track_node(key)
        _ident("class", cls)
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) \
                or weight <= 0:
            raise GraphError(f"vote weight must be finite and > 0, got {weight!r}")
        units = round(weight * _VOTE_SCALE)
        if units < 1:
            raise GraphError(f"vote weight {weight!r} is below the supported precision of 1e-9")
        votes = dict(node.class_vote_units)
        votes[cls] = votes.get(cls, 0) + units
        self._nodes[key] = replace(node, class_vote_units=tuple(sorted(votes.items())))
        return self._nodes[key]

    @staticmethod
    def _widen_seen(node: TrackNode, t) -> TrackNode:
        """Internal: the track with first_seen / last_seen widened to include detector time t."""
        first = t if node.first_seen is None else min(node.first_seen, t)
        last = t if node.last_seen is None else max(node.last_seen, t)
        return replace(node, first_seen=first, last_seen=last)

    def set_track_status(self, key: TrackKey, status: str, t, cause_msg_id: Optional[str] = None) -> TrackNode:
        """Add a status entry at capture time t. The history stays chronological; the current status is the
        latest entry (equal times: visible < not_currently_visible < possibly_carried, then no cause before a
        cause, then cause_msg_id).

        A closed track needs a cause_msg_id (the evidence) and can never end up 'visible' again.
        """
        node = self._require(key, TrackKey)
        if status not in TRACK_STATUSES:
            raise GraphError(f"unknown track status {status!r}; allowed: {TRACK_STATUSES}")
        t = self._t(key.session_id, "t", t)
        cause_msg_id = _opt_ident("cause_msg_id", cause_msg_id)
        change = StatusChange(t, status, cause_msg_id)
        if change in node.status_history:
            raise GraphError(f"duplicate status entry for {key}: {status} at {t}")
        if node.closed:
            if cause_msg_id is None:
                raise GraphError(f"a status change on closed track {key} needs the cause_msg_id of its evidence")
            if status == "visible":
                raise GraphError(f"closed track {key} cannot become visible again")
        history = tuple(sorted(node.status_history + (change,), key=StatusChange.order))
        if node.closed and history[-1].status == "visible":
            raise GraphError(f"closed track {key}: this entry is older than a 'visible' entry, so the "
                             "track would still read as visible")
        self._nodes[key] = replace(node, status_history=history)
        return self._nodes[key]

    def close_track(self, key: TrackKey) -> TrackNode:
        """Close an open track. Refused while its current status is 'visible': record the non-visible status
        (with its evidence) first, so a closed track never reads as visible."""
        node = self._open_track_node(key)
        if node.status == "visible":
            raise GraphError(f"track {key} is still 'visible'; set not_currently_visible or possibly_carried "
                             "(with its cause_msg_id) before closing it")
        self._nodes[key] = replace(node, closed=True)
        return self._nodes[key]

    def tracks_in(self, session_id: str) -> list[TrackNode]:
        return [self._nodes[k] for k in sorted(
            (k for k in self._nodes if isinstance(k, TrackKey) and k.session_id == session_id), key=_sort_key)]

    # ---- evidence nodes
    def add_sighting(self, key: SightingKey, t, provenance: str, cls: str, state: str,
                     source_component: str, confidence_value: Optional[float] = None,
                     confidence_kind: Optional[str] = None, bbox=None,
                     description: Optional[str] = None, meta: Optional[Mapping] = None) -> SightingNode:
        """Add one object sighting (and its SEEN_IN edge). t is the frame's CAPTURE time, not the send time.

        A detector sighting ('observed') in a SEEN state (visible, held, occluded) also widens the track's
        first_seen / last_seen; other detector states and VLM sightings never do. On a closed track only a VLM
        sighting with first_seen <= t <= last_seen is accepted.
        A VLM sighting ('vlm_interpreted') needs the VlmAnswerNode of its message (same session and msg_id,
        same capture time) first; the graph links them with IN_ANSWER.
        meta: raw message fields kept as received (see _meta). All or nothing: a refused sighting leaves the
        graph unchanged.
        """
        self._check_kind(key, SightingKey)
        track = self._require(key.track, TrackKey)
        t = self._t(key.session_id, "t", t)
        if provenance not in PROVENANCES:
            raise GraphError(f"unknown provenance {provenance!r}")
        if state not in OBJECT_STATES:
            raise GraphError(f"unknown object state {state!r}")
        _ident("class", cls)
        _ident("source_component", source_component)
        if source_component not in COMPONENTS_FOR_PROVENANCE[provenance]:
            raise GraphError(f"provenance {provenance!r} must come from {COMPONENTS_FOR_PROVENANCE[provenance]}, "
                             f"not {source_component!r}")
        description = _opt_text("description", description)
        if confidence_value is not None:
            confidence_value = _unit("confidence_value", confidence_value)
        if confidence_kind is not None:
            if confidence_kind not in CONFIDENCE_KINDS:
                raise GraphError(f"unknown confidence kind {confidence_kind!r}")
            if provenance == "vlm_interpreted" and confidence_kind == "detector_score":
                raise GraphError("a VLM sighting cannot carry a detector_score")
            if provenance == "observed" and confidence_kind == "vlm_self_report":
                raise GraphError("a detector sighting cannot carry a vlm_self_report")
        if bbox is not None:
            if not isinstance(bbox, (list, tuple)):
                raise GraphError("bbox must be a list or tuple of 4 numbers")
            bbox = tuple(float(v) if _is_unit(v) else v for v in bbox)
            if len(bbox) != 4 or not all(_is_unit(v) for v in bbox) \
                    or not (bbox[0] < bbox[2] and bbox[1] < bbox[3]):
                raise GraphError(f"bbox must be [x1, y1, x2, y2] fractions 0-1 with x1<x2, y1<y2, got {bbox}")
        if track.closed:
            if provenance != "vlm_interpreted":
                raise GraphError(f"track {key.track} is closed: new detector evidence belongs to a new instance")
            if track.first_seen is None or not track.first_seen <= t <= track.last_seen:
                raise GraphError(f"track {key.track} is closed: VLM evidence at {t} is outside its observed "
                                 f"lifetime {track.first_seen}..{track.last_seen}")
        answer_key = None
        if provenance == "vlm_interpreted":
            answer_key = VlmAnswerKey(key.session_id, key.msg_id)
            answer = self._nodes.get(answer_key)
            if answer is None:
                raise GraphError(f"VLM sighting {key} needs its answer node {answer_key} first (add_vlm_answer)")
            if answer.t != t:
                raise GraphError(f"VLM sighting time {t} differs from its answer's capture time {answer.t}")
        meta = _meta(meta)
        if key in self._nodes:
            raise GraphError(f"node already exists: {key}")
        node = SightingNode(key, t, provenance, cls, state, source_component, confidence_value,
                            confidence_kind, bbox, description, meta)
        widen = provenance == "observed" and state in SEEN_STATES
        new_track = self._widen_seen(track, t) if widen else track
        if widen and key.track in self._object_of:  # Stage 2.3: members of one object never overlap in time
            for other in self._nodes[self._object_of[key.track]].members:
                o = self._nodes[other]
                if other != key.track and not (new_track.last_seen < o.first_seen
                                               or o.last_seen < new_track.first_seen):
                    raise GraphError(f"detection at {t} would make {key.track} overlap {other}, another instance "
                                     f"of the same memory object {self._object_of[key.track]}")
        # Everything is validated: commit the sighting, its edges and the track times together.
        self._nodes[key] = node
        added = []
        try:
            added.append(self._link("SEEN_IN", key, key.track))
            if answer_key is not None:
                added.append(self._link("IN_ANSWER", key, answer_key))
        except GraphError:
            for e in added:
                del self._edges[(e.type, e.source, e.target)]
            del self._nodes[key]
            raise
        self._nodes[key.track] = new_track
        return node

    def add_location_claim(self, key: LocationClaimKey, t, relation: str, basis: str,
                           location_id: str = "unknown", text: Optional[str] = None) -> LocationClaimNode:
        """Add the location a sighting reported (and its CLAIMS_LOCATION edge from that sighting).

        The sighting with the same session, msg_id and track must already exist, at the same capture time.
        """
        self._check_kind(key, LocationClaimKey)
        sighting_key = SightingKey(key.session_id, key.msg_id, key.track)
        if sighting_key not in self._nodes:
            raise GraphError(f"location claim {key} needs its sighting {sighting_key} first")
        t = self._t(key.session_id, "t", t)
        if t != self._nodes[sighting_key].t:
            raise GraphError(f"location claim time {t} differs from its sighting's time {self._nodes[sighting_key].t}")
        if relation not in RELATIONS:
            raise GraphError(f"unknown relation {relation!r}")
        if basis not in LOCATION_BASES:
            raise GraphError(f"unknown location basis {basis!r}")
        _ident("location_id", location_id)
        text = _opt_text("text", text)
        # the contract's own rules (Stage 2.4): malformed spatial evidence is refused, never repaired
        if basis == "unknown" and (location_id != UNKNOWN_LOCATION or relation != "UNKNOWN" or text):
            raise GraphError("basis 'unknown' requires location_id 'unknown', relation UNKNOWN and no text")
        if basis == "vlm_text" and not text:
            raise GraphError("basis 'vlm_text' requires the VLM's text")
        if key in self._nodes:
            raise GraphError(f"node already exists: {key}")
        node = self._add(LocationClaimNode(key, t, relation, basis, location_id, text))
        self._link("CLAIMS_LOCATION", sighting_key, key)
        return node

    def add_event(self, key: EventKey, event_type: str, t, priority: float = 0.5,
                  vlm_requested: bool = False, decided_at=None, evidence: Optional[Mapping] = None,
                  meta: Optional[Mapping] = None) -> EventNode:
        """Add an event as perception reported it. decided_at (when perception decided, e.g. a disappearance
        decided seconds after the last sighting) must be >= t. evidence and meta are stored deep-frozen."""
        self._check_kind(key, EventKey)
        self._require(SessionKey(key.session_id), SessionKey)
        if event_type not in EVENT_TYPES:
            raise GraphError(f"unknown event type {event_type!r}; allowed: {EVENT_TYPES}")
        t = self._t(key.session_id, "t", t)
        priority = _unit("priority", priority)
        if not isinstance(vlm_requested, bool):
            raise GraphError("vlm_requested must be True or False")
        if decided_at is not None:
            decided_at = self._t(key.session_id, "decided_at", decided_at)
            if decided_at < t:
                raise GraphError(f"decided_at {decided_at} is before the event time {t}")
        if evidence is not None and not isinstance(evidence, Mapping):
            raise GraphError("evidence must be a mapping")
        evidence = _freeze(evidence or {}, "evidence")
        return self._add(EventNode(key, event_type, t, priority, vlm_requested, decided_at, evidence, _meta(meta)))

    def add_vlm_answer(self, key: VlmAnswerKey, t, request_ref: str, object_count: int,
                       meta: Optional[Mapping] = None) -> VlmAnswerNode:
        """Add one VLM observation message as an answer node, at the capture time of the frame it describes.

        object_count: how many objects the VLM listed; 0 is a real, empty answer. request_ref: msg_id of the
        event that asked. The ANSWERS edge to that event is added separately (add_edge), once the event
        exists. The message's VLM sightings need this node first. A repeated answer msg_id is refused.
        """
        self._check_kind(key, VlmAnswerKey)
        self._require(SessionKey(key.session_id), SessionKey)
        t = self._t(key.session_id, "t", t)
        _ident("request_ref", request_ref)
        if isinstance(object_count, bool) or not isinstance(object_count, int) or object_count < 0:
            raise GraphError(f"object_count must be an int >= 0, got {object_count!r}")
        return self._add(VlmAnswerNode(key, t, request_ref, object_count, _meta(meta)))

    # ---- edges
    def add_edge(self, edge_type: str, source: NodeKey, target: NodeKey, props: Optional[Mapping] = None) -> Edge:
        """Add an ABOUT, ANSWERS, POSSIBLY_SAME_AS, EVENT_DUPLICATE_OF or ANSWER_DUPLICATE_OF edge. Structural
        edges are created by the graph itself.

        ANSWERS: from a VlmAnswerNode to the event whose msg_id is that answer's request_ref (same session),
        and only if that event requested a VLM look. One answer can therefore answer exactly one event.
        *_DUPLICATE_OF: from a repeated report to the first report with the same content (only msg_id and send
        time may differ). A report is marked duplicate at most once, and never of another duplicate."""
        if edge_type in STRUCTURAL_EDGE_TYPES:
            raise GraphError(f"{edge_type} edges are created by the graph itself, not through add_edge")
        return self._link(edge_type, source, target, props)

    def _link(self, edge_type: str, source: NodeKey, target: NodeKey, props: Optional[Mapping] = None) -> Edge:
        if edge_type not in EDGE_TYPES:
            raise GraphError(f"unknown edge type {edge_type!r}")
        src_kind, dst_kind = EDGE_TYPES[edge_type]
        if not isinstance(source, src_kind) or not isinstance(target, dst_kind):
            raise GraphError(f"{edge_type} must go from {src_kind.__name__} to {dst_kind.__name__}")
        src_node = self.get(source)
        dst_node = self.get(target)
        if source == target:
            raise GraphError(f"{edge_type}: a node cannot link to itself ({source})")
        if source.session_id != target.session_id:
            raise GraphError(f"{edge_type} cannot connect two sessions ({source} -> {target})")
        if edge_type == "SEEN_IN" and target != source.track:
            raise GraphError(f"SEEN_IN must point at the sighting's own track {source.track}")
        if edge_type == "CLAIMS_LOCATION" and source != SightingKey(target.session_id, target.msg_id, target.track):
            raise GraphError("CLAIMS_LOCATION must come from the sighting with the claim's msg_id and track")
        if edge_type == "IN_ANSWER" and (src_node.provenance != "vlm_interpreted" or source.msg_id != target.msg_id):
            raise GraphError("IN_ANSWER must link a VLM sighting to the answer node of its own message")
        if edge_type == "ANSWERS":
            if target.msg_id != src_node.request_ref:  # exact request_ref only, so one answer -> one event
                raise GraphError(f"answer {source} names request_ref {src_node.request_ref!r}; "
                                 f"it cannot answer {target}")
            if not dst_node.vlm_requested:
                raise GraphError(f"ANSWERS target {target} did not request a VLM look (vlm_requested is False)")
        if edge_type in DUPLICATE_EDGE_TYPES:
            if not _same_report(src_node, dst_node):
                raise GraphError(f"{edge_type}: {source} and {target} do not report the same content")
            for e in self._edges.values():
                if e.type == edge_type and e.source == source:
                    raise GraphError(f"{source} is already marked as a duplicate of {e.target}")
                if e.type == edge_type and e.source == target:
                    raise GraphError(f"{target} is itself a duplicate of {e.target}; link to the first report")
                if e.type == edge_type and e.target == source:
                    raise GraphError(f"{source} already has duplicates; it cannot become a duplicate itself")
        if edge_type == "AT_PLACE" and src_node.location_id != target.location_id:
            raise GraphError(f"AT_PLACE: claim {source} names {src_node.location_id!r}, not {target.location_id!r}")
        if edge_type in PLACE_EDGE_TYPES:
            loc = src_node.meta.get(PLACE_EDGE_TYPES[edge_type])
            if not isinstance(loc, Mapping) or loc.get("location_id") != target.location_id:
                raise GraphError(f"{edge_type}: event {source} has no {PLACE_EDGE_TYPES[edge_type]} naming "
                                 f"{target.location_id!r}")
        if edge_type == "INVOLVES" and target not in (source.a, source.b):
            raise GraphError(f"INVOLVES must point at one of the relation's own instances ({source.a}, {source.b})")
        if edge_type in UNDIRECTED_EDGE_TYPES and _sort_key(target) < _sort_key(source):
            source, target = target, source  # one canonical direction
        ident = (edge_type, source, target)
        if ident in self._edges:
            raise GraphError(f"edge already exists: {edge_type} {source} -> {target}")
        edge = Edge(edge_type, source, target, _freeze(props or {}, "props"))
        self._edges[ident] = edge
        return edge

    def edges_from(self, key: NodeKey, edge_type: Optional[str] = None) -> list[Edge]:
        """Edges leaving key. An undirected edge (POSSIBLY_SAME_AS) has no direction: it is listed here from
        EITHER endpoint and never by edges_to, so combining edges_from and edges_to never counts it twice."""
        return sorted((e for e in self._edges.values() if (edge_type is None or e.type == edge_type)
                       and (e.source == key or (e.type in UNDIRECTED_EDGE_TYPES and e.target == key))),
                      key=Edge.sort_key)

    def edges_to(self, key: NodeKey, edge_type: Optional[str] = None) -> list[Edge]:
        """Directed edges arriving at key (undirected edges are listed by edges_from only)."""
        return sorted((e for e in self._edges.values() if (edge_type is None or e.type == edge_type)
                       and e.type not in UNDIRECTED_EDGE_TYPES and e.target == key),
                      key=Edge.sort_key)

    # ---- memory objects (Stage 2.3)
    def add_object(self, members, basis: str = "single_instance", object_ids=(),
                   evidence: Optional[Mapping] = None) -> ObjectNode:
        """Create a memory-level object from track instances of ONE session, with an INSTANCE_OF edge from each.
        Its key is named after the chronologically first member (earliest first_seen; never-detected
        instances last; ties by key). All or nothing.

        basis 'single_instance': exactly one member, the default identity of a track instance.
        basis 'perception_object_id': two or more members merged because perception gave them the same
        candidate object_id (object_ids is required). The graph checks what it can: the members exist, are
        distinct, share one session, belong to no other object, and (when there are several) were each
        detected, in windows that do not overlap: one physical object is never two simultaneous track
        instances. Whether the evidence is strong enough is the caller's decision, recorded in evidence."""
        if basis not in OBJECT_BASES:
            raise GraphError(f"unknown object basis {basis!r}; allowed: {OBJECT_BASES}")
        if not isinstance(members, (list, tuple)) or not members:
            raise GraphError("members must be a non-empty list of TrackKeys")
        members = tuple(members)
        nodes = {k: self._require(k, TrackKey) for k in members}
        if len(nodes) != len(members):
            raise GraphError("a track instance is listed twice in members")
        if len({k.session_id for k in members}) != 1:
            raise GraphError("the members of one object must be in one session")
        for k in members:
            if k in self._object_of:
                raise GraphError(f"{k} already belongs to {self._object_of[k]}")
        if isinstance(object_ids, (str, bytes)) or not isinstance(object_ids, (list, tuple)):
            raise GraphError("object_ids must be a list of strings")
        ids = tuple(sorted({_ident("object_id", x) for x in object_ids}))
        if basis == "single_instance" and len(members) != 1:
            raise GraphError("basis 'single_instance' needs exactly one member")
        order = sorted(members, key=lambda k: (nodes[k].first_seen is None, nodes[k].first_seen or 0, _sort_key(k)))
        if basis == "perception_object_id":
            if len(members) < 2:
                raise GraphError("basis 'perception_object_id' needs two or more members")
            if not ids:
                raise GraphError("basis 'perception_object_id' needs the object_ids it is based on")
            for k in order:
                if nodes[k].first_seen is None:
                    raise GraphError(f"{k} was never detected: its time window is unknown, so it cannot be merged")
            for a, b in zip(order, order[1:]):
                if not nodes[a].last_seen < nodes[b].first_seen:
                    raise GraphError(f"{a} ({nodes[a].first_seen}..{nodes[a].last_seen}) overlaps {b} "
                                     f"({nodes[b].first_seen}..{nodes[b].last_seen}): one object cannot be two "
                                     "simultaneous track instances")
        key = ObjectKey(order[0].session_id, order[0].track_id, order[0].instance)
        if key in self._nodes:
            raise GraphError(f"node already exists: {key}")
        node = ObjectNode(key, basis, tuple(order), ids, _freeze(evidence or {}, "evidence"))
        self._nodes[key] = node
        added = []
        try:
            for k in order:
                added.append(self._link("INSTANCE_OF", k, key))
        except GraphError:
            for e in added:
                del self._edges[(e.type, e.source, e.target)]
            del self._nodes[key]
            raise
        for k in order:
            self._object_of[k] = key
        return node

    def object_of(self, key: TrackKey) -> Optional[ObjectNode]:
        """The memory object a track instance belongs to, or None before identities are resolved."""
        self._require(key, TrackKey)
        obj = self._object_of.get(key)
        return None if obj is None else self._nodes[obj]

    def objects_in(self, session_id: str) -> list[ObjectNode]:
        return [self._nodes[k] for k in sorted(
            (k for k in self._nodes if isinstance(k, ObjectKey) and k.session_id == session_id), key=_sort_key)]

    # ---- places and spatial relations (Stage 2.4)
    def add_place(self, session_id: str, location_id: str) -> PlaceNode:
        """Add a place anchor named by perception (a location_id other than 'unknown')."""
        key = PlaceKey(session_id, location_id)
        self._require(SessionKey(session_id), SessionKey)
        return self._add(PlaceNode(key))

    def add_spatial_relation(self, key: SpatialRelationKey, evidence,
                             detail: Optional[Mapping] = None) -> SpatialRelationNode:
        """Add a spatial relation and its INVOLVES edges. All or nothing.

        The graph checks the evidence and derives everything countable from it:
        - co_visible: detector sightings ('observed', state visible / held / occluded) of a and b only; in every
          detector frame in the evidence (detector_frame: capture time plus the sender's frame_id, or the same
          message when no frame_id was sent) both a and b were detected. support = number of shared frames.
        - same_place: location claims of a and b only, every one naming key.place (whose PlaceNode must
          exist), at least one of each. support = number of claims. Whether the claims held at the same time
          is the caller's decision (memory/spatial.py), recorded in detail.
        first_t / last_t are the earliest / latest evidence time. detail: deeply frozen caveats and reasons."""
        self._check_kind(key, SpatialRelationKey)
        self._require(SessionKey(key.session_id), SessionKey)
        for k in (key.a, key.b):
            self._require(k, TrackKey)
        if not isinstance(evidence, (list, tuple)) or not evidence:
            raise GraphError("evidence must be a non-empty list of node keys")
        kind = SightingKey if key.relation == "co_visible" else LocationClaimKey
        for k in evidence:
            self._check_kind(k, kind)
        ev = tuple(sorted(set(evidence), key=_sort_key))
        if len(ev) != len(evidence):
            raise GraphError("evidence lists a node twice")
        nodes = [self._require(k, kind) for k in ev]
        for k in ev:
            if k.track not in (key.a, key.b):
                raise GraphError(f"evidence {k} is about {k.track}, not {key.a} or {key.b}")
        if key.relation == "co_visible":
            frames: dict = {}
            for n in nodes:
                if n.provenance != "observed" or n.state not in SEEN_STATES:
                    raise GraphError(f"co_visible evidence must be detector sightings in a seen state, not {n.key} "
                                     f"({n.provenance}, {n.state})")
                frames.setdefault(detector_frame(n), set()).add(n.key.track)
            missing = [f for f, tracks in frames.items() if tracks != {key.a, key.b}]
            if missing:
                raise GraphError(f"co_visible: in frame(s) {sorted(missing)} only one of {key.a}, {key.b} was "
                                 "detected")
            support, times = len(frames), sorted(f[0] for f in frames)
        else:
            self._require(PlaceKey(key.session_id, key.place), PlaceKey)
            for n in nodes:
                if n.location_id != key.place:
                    raise GraphError(f"same_place evidence {n.key} names {n.location_id!r}, not {key.place!r}")
            if {k.track for k in ev} != {key.a, key.b}:
                raise GraphError(f"same_place needs a claim of {key.a} and a claim of {key.b}")
            support, times = len(ev), sorted(n.t for n in nodes)
        if key in self._nodes:
            raise GraphError(f"node already exists: {key}")
        node = SpatialRelationNode(key, SPATIAL_RELATIONS[key.relation], times[0], times[-1], support, ev,
                                   _freeze(detail or {}, "detail"))
        self._nodes[key] = node
        added = []
        try:
            for k in (key.a, key.b):
                added.append(self._link("INVOLVES", key, k))
        except GraphError:
            for e in added:
                del self._edges[(e.type, e.source, e.target)]
            del self._nodes[key]
            raise
        return node

    def places_in(self, session_id: str) -> list[PlaceNode]:
        return [self._nodes[k] for k in sorted(
            (k for k in self._nodes if isinstance(k, PlaceKey) and k.session_id == session_id), key=_sort_key)]

    def spatial_relations_in(self, session_id: str, relation: Optional[str] = None) -> list[SpatialRelationNode]:
        return [self._nodes[k] for k in sorted(
            (k for k in self._nodes if isinstance(k, SpatialRelationKey) and k.session_id == session_id
             and (relation is None or k.relation == relation)), key=_sort_key)]

    # ---- export
    def nodes(self) -> list[Node]:
        return [self._nodes[k] for k in sorted(self._nodes, key=_sort_key)]

    def edges(self) -> list[Edge]:
        return sorted(self._edges.values(), key=Edge.sort_key)

    def to_dict(self) -> dict:
        """Deterministic plain-data export (same content -> same dict, whatever the insertion order)."""
        return {
            "config": _plain(self._config),
            "nodes": [{"kind": type(n).__name__, **_plain(n)} for n in self.nodes()],
            "edges": [{"type": e.type, "source": str(e.source), "target": str(e.target), "props": _plain(e.props)}
                      for e in self.edges()],
        }


def _is_unit(v) -> bool:
    return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v) and 0.0 <= v <= 1.0
