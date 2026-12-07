"""Stage 3: retrieval over the memory graph (the retrieval half of GraphRAG).

    messages.jsonl -> ingest -> build_graph -> resolve_objects -> Retriever -> RetrievalResult -> Stage 4

    from memory.ingest import ingest_file
    from memory.objects import build_memory
    from memory.retrieval import Retriever, RetrievalQuery

    retriever = Retriever.from_memory(build_memory(ingest_file("runs/<session>/messages.jsonl")))
    result = retriever.ask("where is my book?")           # natural language (rule-based parser)
    result = retriever.retrieve(RetrievalQuery("where_is", classes=("book",)))   # structured
    result.status, result.objects, result.events, result.flags
    result.to_dict()          # deterministic, JSON-ready
    result.context_lines()    # one cited line per evidence item, for a Stage 4 prompt

What retrieval does
- Reads a graph that already has the Stage 2.3 object layer (ObjectNodes). It never changes the graph; it
  builds a read-only index of it for every call, so it always reflects the graph as it is.
- Resolves object references (a class word, synonyms, descriptive words matched against VLM text) to memory
  objects, per session, and says how each candidate matched. Several equally good candidates are an
  AMBIGUOUS result, never a silent pick.
- Returns the evidence behind every statement as EvidenceRefs: session, msg_id, graph node, capture time
  and the session's time basis, provenance (observed / vlm_interpreted / perception_event / sensor_status /
  memory_derived), source component and model, frame id, image uri and send time (labelled as such).
- Presence over time comes from memory.objects.object_state and histories from object_history (Stage 2.3);
  they are not re-implemented here.
- Caveats are explicit Flags (FLAG_CODES): absence is not proof, VLM text is uncalibrated, a location claim
  may be older than the last detection, a reported disappearance is not removal, a camera gap hides
  everything, counts are memory objects and not verified physical objects, and so on.

What retrieval never does
- Compare or order times of different sessions (independent clocks): results are kept per session.
- Convert time units: natural-language seconds are only used in video_t_s sessions.
- Infer movement from camera gaps, from differing location claims or from disappearances: only an
  object_moved event is movement evidence.
- Invent identities (it reports POSSIBLY_SAME_AS links and identity-ambiguous objects but never merges),
  locations (an "unknown" location stays unknown) or relationships.
- Generate answers (Stage 4).

Locations and spatial relations (Stage 2.4)
Location status comes from memory.spatial.location_at (unknown / latest / stale / conflicting, stale reasons,
latest anchored and latest described claims), read in one place, _location_evidence(). Spatial relations are
the graph's SpatialRelationNodes (built by memory.spatial.resolve_spatial): co_visible (observed: detected in
the same detector frame; NOT proximity) and same_place (inferred: claimed at one anchor while both claims
held). They are reported per object with their evidence, limited to evidence at or before the time asked.
Retrieval reimplements neither; a graph without the spatial layer simply has no relations.

Never imports torch, sqlite3, perception or the prototype modules; no file I/O except the command line.
"""
from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass, field, fields, replace
from types import MappingProxyType
from typing import Any, Mapping, Optional, Union

from memory.build_graph import BuildReport
from memory.graph import (
    SEEN_STATES, EventKey, EventNode, LocationClaimKey, LocationClaimNode, MemoryGraph, ObjectKey, ObjectNode,
    PlaceKey, SessionKey, SessionNode, SightingKey, SightingNode, SpatialRelationKey, SpatialRelationNode, TrackKey,
    TrackNode, VlmAnswerKey, VlmAnswerNode, detector_frame,
)
from memory.objects import ObjectResult, object_history, object_state
from memory.spatial import SpatialResult, location_at

INTENTS = (
    "where_is",             # an object's state and location as of a time (default: the session end)
    "last_seen",            # when an object was last detected (at or before a time)
    "first_seen",           # when an object was first detected
    "object_history",       # an object's dated evidence
    "events",               # events, filtered by type, object and time window
    "visible_at",           # objects detected in the latest frame at or before a time
    "list_objects",         # memory objects (optionally of some classes / seen in a window); counts
    "objects_at_location",  # objects whose location claims match a place (and relation)
    "movement",             # movement evidence for an object (object_moved events only)
    "unsupported",          # the parser recognised no question type (status: unsupported)
)
OBJECT_INTENTS = frozenset({"where_is", "last_seen", "first_seen", "object_history", "movement"})
STATUSES = (
    "found",          # the evidence answers the query; every object reference resolved to one object
    "partial",        # some object references resolved, others matched nothing
    "ambiguous",      # a reference matches several objects (or objects in several sessions)
    "not_found",      # nothing in memory matches (absence is not proof: see flags)
    "unsupported",    # the graph cannot answer this kind of question (see flags)
    "invalid_query",  # unknown session, invalid time, ...
)
RELATIONS = ("ON", "IN", "UNDER", "NEAR", "HELD", "UNKNOWN")
EVENT_TYPES = ("object_appeared", "object_disappeared", "object_moved", "scene_change",
               "expected_object_missing")
EVIDENCE_PROVENANCES = ("observed", "vlm_interpreted", "perception_event", "sensor_status", "memory_derived")
EVENT_AT_TOLERANCE_S = 1.0  # "what happened at 11 s": events within +-1 s (video_t_s sessions only; flagged)
MATCH_TIERS = ("label", "class_history", "vlm_class")  # lower index = stronger class match

# code -> meaning. Every flag Stage 4 may meet; it must not answer past them.
FLAG_CODES = MappingProxyType({
    "absence_not_proof": "nothing in memory matches; not having recorded something is not evidence that it is "
                         "absent (detector vocabulary, recall and camera coverage are limited)",
    "term_not_in_memory": "the reference names a class never recorded in the searched session(s)",
    "no_object_reference": "the question needs an object, but none was recognised",
    "ambiguous_reference": "several memory objects match equally well; do not pick one silently",
    "multiple_sessions": "results come from several sessions; their clocks are independent and cannot be "
                         "ordered against each other",
    "possibly_same_as": "linked POSSIBLY_SAME_AS to another object: a hypothesis with reasons, not one object",
    "identity_ambiguous": "the object rests on a track instance that may hold more than one physical object",
    "conflicting_class": "the object was reported under more than one class (detector or VLM)",
    "matched_on_vlm_description": "the reference matched words in VLM free text (uncalibrated)",
    "attribute_not_matched": "a descriptive word matched no evidence and was ignored",
    "location_unknown": "no location claim for this object at or before the time asked",
    "location_vlm_text_only": "the location is VLM free text without a location anchor id (uncalibrated)",
    "location_claim_stale": "newer evidence since the latest location claim (detections without a location, a "
                            "reported disappearance or a camera gap: Stage 2.4 'stale'); it may no longer hold",
    "conflicting_location_claims": "location claims name different known location anchors (at one time or over "
                                   "time); a different anchor later is not movement",
    "location_conflict": "the latest claims, made at one capture time, name different anchors (Stage 2.4 "
                         "'conflicting'); no location is chosen",
    "co_visible_not_proximity": "co_visible means detected in the same detector frame; it says nothing about "
                                "distance, proximity or direction",
    "same_place_inferred": "same_place is inferred by memory from two claims at one anchor while both held; not "
                           "directly observed",
    "reported_disappeared": "perception reported the object left the view; this is not proof of removal",
    "possibly_carried": "perception reported the object was carried out of view; not proof of removal",
    "unobserved": "not shown by later detector frames, but not reported gone",
    "visible_means_latest_frame": "'visible' means detected in the latest frame that reported anything",
    "camera_gap_since_last_seen": "a camera coverage gap lies between the last detection and the time asked",
    "in_camera_gap": "the time asked lies inside a camera coverage gap: nothing could be observed",
    "as_of_session_end": "'now' means the last evidence time of the session, not the current wall-clock time",
    "at_after_session_end": "the time asked is after the session's last evidence; evaluated at the session end",
    "at_before_session_start": "the time asked is before the session's first evidence",
    "not_yet_seen_at_time": "some matching objects were first detected after the time asked; left out",
    "time_reference_unsupported": "a time in seconds was given for a session whose clock is t_capture_mono_ns; "
                                  "units are never converted",
    "time_required": "this question needs a time",
    "time_tolerance_applied": "an event time 'at T' was read as T +- EVENT_AT_TOLERANCE_S seconds",
    "no_movement_evidence": "no object_moved event; camera gaps, disappearances and differing location claims "
                            "are not movement evidence",
    "location_claims_differ": "the object's location claims differ over time; this alone is not movement",
    "vlm_unanswered": "a VLM look was requested but no answer is in memory",
    "vlm_failed": "a VLM look was requested and perception reported a VLM failure",
    "empty_vlm_answer": "the VLM answered but listed no objects",
    "duplicate_reports_folded": "exact re-sent reports were left out (marked *_DUPLICATE_OF in the graph)",
    "count_is_memory_objects": "counts are memory objects; one physical object may be several track objects "
                               "and identities are not verified",
    "build_incomplete": "the graph build lost information; retrieval rests on incomplete evidence",
    "unknown_session": "the session is not in the graph",
    "unknown_object": "no such memory object in the searched sessions",
    "invalid_time": "the time is not valid for the session's time basis",
    "unsupported_question": "the question type is not recognised",
    "no_location_reference": "the question needs a place, but none was recognised",
    "relation_mismatch": "a location claim names the place but with a different relation",
    "latest_frame": "the latest detector frame at or before the time asked; 'visible' means in that frame",
    "candidates_truncated": "more candidates matched than max_candidates; the rest are left out",
})

# Query words -> perception display classes (perception/adapters.py CLASSES). Query interpretation only;
# classes actually present in the graph are always added as themselves. Whole words: 'notebook' != 'book'.
QUERY_PHRASES = (
    ("water bottle", "bottle"), ("trash can", "dustbin"), ("garbage can", "dustbin"), ("waste bin", "dustbin"),
    ("cell phone", "cell phone"), ("mobile phone", "cell phone"), ("remote control", "remote"),
)
QUERY_WORDS = MappingProxyType({
    "bottle": "bottle", "thermos": "bottle", "flask": "bottle",
    "dustbin": "dustbin", "bin": "dustbin", "trashcan": "dustbin", "wastebasket": "dustbin",
    "shoe": "shoe", "sneaker": "shoe", "slipper": "shoe",
    "notebook": "notebook", "book": "book", "laptop": "laptop", "backpack": "backpack",
    "remote": "remote", "key": "keys", "keys": "keys", "keychain": "keys",
    "phone": "cell phone", "smartphone": "cell phone", "cellphone": "cell phone", "mobile": "cell phone",
    "cup": "cup", "mug": "cup", "handbag": "handbag", "purse": "handbag",
})
_STOP = frozenset("""
a an the my your our his her their its it it's this that these those is are was were be been being am do does
did done have has had i you we me us he she they them what where when which who whom why how many much any some
all every there here now currently still last first latest recently ever seen see saw seeing notice noticed find
found look looking put left leave keep kept placed place lie lying sitting sit on in at of to for from with by
near under inside beside next onto into about and or not no yes please can could would should will tell show
give list happened happen happening history timeline time times event events object objects thing things item
items s sec secs second seconds minute minutes before after between since during around until than then
move moved moving visible view frame screen appear appeared disappear disappeared gone missing changed change
scene scenes camera room picture image video session
""".split())
_TIME_UNIT = r"(s|sec|secs|second|seconds|min|mins|minute|minutes)\b"
_NUM = r"(\d+(?:\.\d+)?)"


class RetrievalError(ValueError):
    """Misuse of the retrieval API (wrong types, a graph without memory objects)."""


# ------------------------------------------------------------------ query
@dataclass(frozen=True)
class RetrievalQuery:
    """A structured query. Times are in the session's own time basis (video_t_s seconds, or integer
    t_capture_mono_ns) unless time_unit is "s" (seconds from text: video_t_s sessions only)."""
    intent: str
    classes: tuple[str, ...] = ()          # object classes, already normalised (e.g. "cell phone")
    terms: tuple[str, ...] = ()            # the words the user used for each class / unknown object
    unknown_terms: tuple[str, ...] = ()    # object words that map to no known class
    attributes: tuple[str, ...] = ()       # descriptive words, matched against VLM text
    object_key: Optional[str] = None       # a specific memory object, e.g. "obj:<session>:25#1"
    session_id: Optional[str] = None       # None: every session in the graph, kept apart
    at: Any = None                         # None: the session end
    start: Any = None
    end: Any = None
    last_s: Any = None                     # "in the last N seconds" (from each session's end)
    time_unit: Optional[str] = None        # None: session basis; "s": seconds (video_t_s only)
    at_is_now: bool = False                # the question said now / still / currently
    event_types: tuple[str, ...] = ()
    event_at_tolerance: Any = None         # events with |t - at| <= tolerance (only with `at`)
    location_terms: tuple[str, ...] = ()   # place words, e.g. ("table",) or ("loc_table_1",)
    relation: Optional[str] = None         # ON / IN / UNDER / NEAR / HELD
    include_duplicates: bool = False
    max_candidates: int = 20
    text: Optional[str] = None             # the original question, if any
    notes: tuple[str, ...] = ()            # how the parser read the question

    def __post_init__(self):
        if self.intent not in INTENTS:
            raise RetrievalError(f"unknown intent {self.intent!r}; allowed: {INTENTS}")
        for name in ("classes", "terms", "unknown_terms", "attributes", "event_types", "location_terms", "notes"):
            v = getattr(self, name)
            if isinstance(v, (str, bytes)) or not isinstance(v, (tuple, list)) \
                    or not all(isinstance(x, str) and x for x in v):
                raise RetrievalError(f"{name} must be a tuple of non-empty strings, got {v!r}")
            object.__setattr__(self, name, tuple(v))
        for et in self.event_types:
            if et not in EVENT_TYPES:
                raise RetrievalError(f"unknown event type {et!r}; allowed: {EVENT_TYPES}")
        if self.relation is not None and self.relation not in RELATIONS:
            raise RetrievalError(f"unknown relation {self.relation!r}; allowed: {RELATIONS}")
        if self.time_unit not in (None, "s"):
            raise RetrievalError("time_unit must be None (session basis) or 's'")
        for name in ("session_id", "object_key", "text"):
            v = getattr(self, name)
            if v is not None and (not isinstance(v, str) or not v):
                raise RetrievalError(f"{name} must be a non-empty string or None")
        if isinstance(self.max_candidates, bool) or not isinstance(self.max_candidates, int) \
                or self.max_candidates < 1:
            raise RetrievalError("max_candidates must be an int >= 1")
        if not isinstance(self.include_duplicates, bool) or not isinstance(self.at_is_now, bool):
            raise RetrievalError("include_duplicates and at_is_now must be True or False")


# ------------------------------------------------------------------ results
@dataclass(frozen=True)
class Flag:
    code: str  # a key of FLAG_CODES
    subject: Optional[str]  # object, event, session or term concerned
    detail: str


@dataclass(frozen=True)
class EvidenceRef:
    """One piece of graph evidence, with everything needed to cite it."""
    kind: str  # detection, detector_state, vlm_sighting, location_claim, event, vlm_answer, status, camera_gap
    session_id: str
    msg_id: Optional[str]  # the source message (None only for derived entries without a cause)
    node: Optional[str]  # graph node key
    t: Any  # CAPTURE time in the session's time basis
    time_basis: str
    provenance: str  # one of EVIDENCE_PROVENANCES
    source_component: Optional[str] = None
    source_model: Optional[str] = None
    frame_id: Optional[int] = None
    image_uri: Optional[str] = None
    t_sent_wall: Optional[str] = None  # when perception SENT it (wall clock); never a capture time
    instance: Optional[str] = None  # the track instance it is about
    detail: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))


@dataclass(frozen=True)
class LocationEvidence:
    """Where the evidence says an object is, as of `at`. status: known_anchor (location_id given),
    vlm_text_only (free text, location_id unknown) or unknown (no claim)."""
    status: str
    location_id: Optional[str]
    relation: Optional[str]
    basis: Optional[str]
    text: Optional[str]
    t: Any  # capture time of the latest claim
    age: Any  # at - t
    stale: bool  # the object was detected after this claim
    claims: tuple[EvidenceRef, ...]  # every claim at or before `at`, oldest first
    event_locations: tuple[EvidenceRef, ...]  # events with a from/to_location other than unknown
    # Stage 2.4 (memory.spatial.location_at)
    spatial_status: Optional[str] = None  # unknown / latest / stale / conflicting
    stale_reasons: tuple[str, ...] = ()
    anchors: tuple[str, ...] = ()  # distinct anchors among the latest claims (two or more: conflicting)
    source: Optional[str] = None  # sighting / event_from / event_to: what the latest claim comes from
    latest_anchored: Optional[EvidenceRef] = None  # absolute: latest anchored claim at or before `at`
    latest_described: Optional[EvidenceRef] = None  # relative: latest free-text / relation-only claim


@dataclass(frozen=True)
class RelationRef:
    """A Stage 2.4 spatial relation of an object, limited to its evidence at or before `at`."""
    relation: str  # co_visible / same_place
    status: str  # observed (co_visible) / inferred (same_place)
    node: str  # the SpatialRelationNode key
    session_id: str
    time_basis: str
    instance: str  # this object's track instance in the relation
    other_instance: str
    other_object: Optional[str]  # the other instance's memory object
    other_label: Optional[str]
    place: Optional[str]  # same_place: the anchor id
    first_t: Any  # earliest evidence at or before `at`
    last_t: Any  # latest evidence at or before `at`
    support: int  # co_visible: shared frames; same_place: claims (at or before `at`)
    support_total: int  # the same over all the relation's evidence
    evidence: tuple[EvidenceRef, ...]  # co_visible: both sightings of the first and last shared frame;
    #                                    same_place: every claim at or before `at`
    detail: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))  # Stage 2.4 caveats


@dataclass(frozen=True)
class ObjectMatch:
    object_key: str
    session_id: str
    time_basis: str
    label: Optional[str]  # the latest member's class-vote winner
    classes: tuple[str, ...]  # every class the detector reported for it
    vlm_classes: tuple[str, ...]  # classes the VLM reported for it
    members: tuple[str, ...]  # track instances, chronological
    track_ids: tuple[int, ...]
    basis: str  # single_instance / perception_object_id
    matched_term: Optional[str]  # the class it was matched for (None when listed, not matched)
    match: tuple[str, ...]  # how: label / class_history / vlm_class / vlm_description:<word>
    rank: int  # 0 = best; candidates with rank 0 are the best equal candidates
    first_seen: Any
    last_seen: Any  # last detection at or before `at`
    at: Any  # the time the state is evaluated at (session basis)
    presence: Optional[str]  # memory.objects PRESENCES at `at`
    since_last_seen: Any
    in_camera_gap: bool
    camera_gap_since_last_seen: bool
    disappearance: Optional[Mapping[str, Any]]
    location: LocationEvidence
    identity_ambiguous: bool
    possibly_same_as: tuple[str, ...]
    evidence: tuple[EvidenceRef, ...]  # the key evidence, oldest first
    history: tuple[EvidenceRef, ...]  # full history (object_history intent only)
    flags: tuple[Flag, ...]
    relations: tuple[RelationRef, ...] = ()  # Stage 2.4 spatial relations (empty without the spatial layer)


@dataclass(frozen=True)
class EventMatch:
    event: EvidenceRef
    event_type: str
    objects: tuple[str, ...]  # memory objects the event is ABOUT
    instances: tuple[str, ...]
    vlm_answers: tuple[EvidenceRef, ...]  # linked answers and their sightings
    duplicate_of: Optional[str]
    flags: tuple[Flag, ...]


@dataclass(frozen=True)
class LocationHit:
    object_key: str
    session_id: str
    claim: EvidenceRef
    relation_match: bool
    latest_claim: bool  # this is the object's latest claim at or before `at`
    presence: Optional[str]
    flags: tuple[Flag, ...]


@dataclass(frozen=True)
class Reference:
    """How one object reference of the query resolved, per the whole set of searched sessions."""
    term: str
    cls: Optional[str]  # None: the word maps to no known class
    status: str  # found / ambiguous / not_found
    candidates: tuple[str, ...]  # object keys, best first
    best: tuple[str, ...]  # the equally best candidates (one per session at most when found)


@dataclass(frozen=True)
class RetrievalResult:
    query: RetrievalQuery
    status: str  # one of STATUSES
    sessions: tuple[str, ...]  # sessions searched
    time_bases: Mapping[str, str]  # session -> time basis
    session_bounds: Mapping[str, tuple]  # session -> (first evidence time, last evidence time)
    references: tuple[Reference, ...]
    objects: tuple[ObjectMatch, ...]
    events: tuple[EventMatch, ...]
    locations: tuple[LocationHit, ...]
    count: Optional[int]  # list_objects: number of memory objects listed
    flags: tuple[Flag, ...]
    subgraph_nodes: tuple[str, ...]  # graph nodes the result rests on
    subgraph_edges: tuple[tuple[str, str, str], ...]  # (type, source, target) among those nodes

    def flag_codes(self) -> tuple[str, ...]:
        codes = [f.code for f in self.flags]
        for o in self.objects:
            codes += [f.code for f in o.flags]
        for e in self.events:
            codes += [f.code for f in e.flags]
        for h in self.locations:
            codes += [f.code for f in h.flags]
        return tuple(sorted(set(codes)))

    def evidence(self) -> tuple[EvidenceRef, ...]:
        """Every cited evidence item once, in (session, capture time, kind, msg_id) order."""
        seen, out = set(), []
        items = [r for o in self.objects for r in o.evidence + o.history + o.location.claims
                 + o.location.event_locations + tuple(x for rel in o.relations for x in rel.evidence)]
        items += [r for e in self.events for r in (e.event,) + e.vlm_answers]
        items += [h.claim for h in self.locations]
        for r in items:
            ident = (r.kind, r.node, r.msg_id, r.t, r.instance)
            if ident not in seen:
                seen.add(ident)
                out.append(r)
        return tuple(sorted(out, key=_ev_order))

    def to_dict(self) -> dict:
        return {f.name: _plain(getattr(self, f.name)) for f in fields(self)}

    def context_lines(self) -> list[str]:
        """Plain-text evidence for a Stage 4 prompt: the status, flags, then one cited line per item."""
        lines = [f"status: {self.status}; intent: {self.query.intent}; sessions: {', '.join(self.sessions)}"]
        for f in self.flags:
            lines.append(f"flag {f.code}" + (f" ({f.subject})" if f.subject else "") + f": {f.detail}")
        for o in self.objects:
            lines.append(f"object {o.object_key} label={o.label} presence={o.presence} at={o.at} "
                         f"first_seen={o.first_seen} last_seen={o.last_seen} location={o.location.status}"
                         + (f" '{o.location.text}'" if o.location.text else "")
                         + (f" flags={','.join(sorted({f.code for f in o.flags}))}" if o.flags else ""))
        for h in self.locations:
            lines.append(f"location_hit {h.object_key} relation_match={h.relation_match} "
                         f"latest_claim={h.latest_claim} presence={h.presence}")
        for r in self.evidence():
            d = ", ".join(f"{k}={_short(v)}" for k, v in sorted(r.detail.items()) if v is not None)
            lines.append(f"[{r.session_id} | {r.msg_id} | {r.time_basis}={r.t} | {r.provenance}] {r.kind}"
                         + (f" {r.instance}" if r.instance else "") + (f": {d}" if d else ""))
        return lines


def _short(v, n=200):
    s = str(_plain(v))
    return s if len(s) <= n else s[:n] + "..."


def _ev_order(r: EvidenceRef):
    return (r.session_id, r.t if r.t is not None else -1, r.kind, r.msg_id or "", r.instance or "")


def _plain(v):
    if isinstance(v, (SessionKey, TrackKey, ObjectKey, EventKey, VlmAnswerKey, SightingKey, LocationClaimKey,
                      PlaceKey, SpatialRelationKey)):
        return str(v)
    if hasattr(v, "__dataclass_fields__"):
        return {f.name: _plain(getattr(v, f.name)) for f in fields(v)}
    if isinstance(v, Mapping):
        return {str(k): _plain(x) for k, x in sorted(v.items(), key=lambda kv: str(kv[0]))}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return v


def _ro(d: Mapping) -> Mapping:
    return MappingProxyType(dict(d))


# ------------------------------------------------------------------ question parser
def parse_question(text: str, session_id: Optional[str] = None, known_classes=()) -> RetrievalQuery:
    """Rule-based reading of an English question into a RetrievalQuery. Deterministic; no model.

    known_classes: classes present in the graph (Retriever.ask passes them), recognised as themselves in
    addition to QUERY_PHRASES / QUERY_WORDS. Times are read in seconds or minutes only and are marked
    time_unit="s" (usable in video_t_s sessions only). The parser never decides anything about the graph."""
    if not isinstance(text, str) or not text.strip():
        raise RetrievalError("question must be a non-empty string")
    raw = text
    t = " " + re.sub(r"[^a-z0-9_.' ]+", " ", text.lower().replace("’", "'")) + " "
    t = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", t)  # keep decimal points only
    notes: list[str] = []
    at = start = end = last_s = None
    unit = None

    def secs(num, u):
        v = float(num)
        return v * 60 if u.startswith("min") else v

    m = re.search(rf"\bbetween\s+{_NUM}\s*(?:{_TIME_UNIT})?\s+and\s+{_NUM}\s*{_TIME_UNIT}", t)
    if m:
        start, end = sorted((secs(m.group(1), m.group(4) if m.group(2) is None else m.group(2)),
                             secs(m.group(3), m.group(4))))
        t = t.replace(m.group(0), " ")
    m = re.search(rf"\b(?:in\s+)?the\s+first\s+{_NUM}\s*{_TIME_UNIT}", t)
    if m:
        start, end = 0.0, secs(m.group(1), m.group(2))
        t = t.replace(m.group(0), " ")
    m = re.search(rf"\b(?:in\s+)?the\s+last\s+{_NUM}\s*{_TIME_UNIT}", t)
    if m:
        last_s = secs(m.group(1), m.group(2))
        t = t.replace(m.group(0), " ")
    m = re.search(rf"\b(?:after|since)\s+{_NUM}\s*{_TIME_UNIT}", t)
    if m:
        start = secs(m.group(1), m.group(2))
        t = t.replace(m.group(0), " ")
    m = re.search(rf"\b(?:before|until|by)\s+{_NUM}\s*{_TIME_UNIT}", t)
    if m:
        end = secs(m.group(1), m.group(2))
        t = t.replace(m.group(0), " ")
    m = re.search(rf"\b(?:at|around|about)\s+{_NUM}\s*{_TIME_UNIT}", t)
    if m:
        at = secs(m.group(1), m.group(2))
        t = t.replace(m.group(0), " ")
    if any(x is not None for x in (at, start, end, last_s)):
        unit = "s"
        notes.append("time read in seconds (video_t_s sessions only)")
    now = bool(re.search(r"\b(now|currently|still|right now|at the moment)\b", t))

    # object classes (phrases first, whole words, simple plurals)
    vocab = dict(QUERY_WORDS)
    for c in known_classes:
        vocab.setdefault(c.lower(), c)
    phrases = list(QUERY_PHRASES) + [(c.lower(), c) for c in known_classes if " " in c]
    classes, terms, used = [], [], set()
    for phrase, cls in sorted(phrases, key=lambda pc: -len(pc[0])):
        for mm in re.finditer(rf"\b{re.escape(phrase)}s?\b", t):
            span = range(mm.start(), mm.end())
            if not used.intersection(span):
                used.update(span)
                if cls not in classes:
                    classes.append(cls)
                    terms.append(mm.group(0).strip())
    words = []
    for mm in re.finditer(r"[a-z_][a-z0-9_']*", t):
        if used.intersection(range(mm.start(), mm.end())):
            continue
        w = mm.group(0)
        w = w[:-2] if w.endswith("'s") else w
        base = w[:-1] if w.endswith("s") and w[:-1] in vocab else w
        if w in vocab or base in vocab:
            cls = vocab.get(w, vocab.get(base))
            if cls not in classes:
                classes.append(cls)
                terms.append(w)
        else:
            words.append(w)

    # place (objects_at_location): "what is on the table", "what did I leave on the desk"
    relation, location_terms = None, ()
    lm = re.search(r"\b(on top of|on|inside|in|under|beneath|below|near|next to|beside|by)\s+"
                   r"(?:the\s+|my\s+|a\s+|an\s+)?([a-z_][a-z0-9_ ]*?)\s*$", t.strip() + " ")
    place_q = re.search(r"\bwhat(?:'s|\s+is|\s+was|\s+are|\s+were|\s+did\s+(?:i|you)\s+\w+|\s+have\s+i\s+\w+)?"
                        r"\s+(?:on top of|on|inside|in|under|beneath|below|near|next to|beside|by)\b", t)
    rel_map = {"on": "ON", "on top of": "ON", "in": "IN", "inside": "IN", "under": "UNDER", "beneath": "UNDER",
               "below": "UNDER", "near": "NEAR", "next to": "NEAR", "beside": "NEAR", "by": "NEAR"}
    if place_q and lm:
        relation = rel_map[lm.group(1)]
        place = [w for w in lm.group(2).split() if w not in _STOP]
        location_terms = tuple(place[-1:])  # the head noun
    # descriptive words (colours, materials, ...) and unknown object nouns
    attrs = [w for w in words if w not in _STOP and not w.isdigit() and w not in location_terms
             and not re.fullmatch(r"\d+(\.\d+)?", w)]
    unknown = ()
    if not classes:
        nm = list(re.finditer(r"\b(?:my|the|a|an|your|our)\s+([a-z][a-z0-9_]*)", t))
        nouns = [x.group(1) for x in nm if x.group(1) not in _STOP and x.group(1) not in location_terms]
        if nouns:
            unknown = (nouns[-1],)
            attrs = [w for w in attrs if w != nouns[-1]]

    has_obj = bool(classes or unknown)
    event_types = []
    for pattern, et in ((r"\b(appear\w*|new|arriv\w*|show(ed|n)? up)\b", "object_appeared"),
                        (r"\b(disappear\w*|vanish\w*|gone|left the view|went away|lost)\b", "object_disappeared"),
                        (r"\b(missing)\b", "expected_object_missing"),
                        (r"\b(move|moved|moving|relocat\w*)\b", "object_moved"),
                        (r"\b(scene|view changed|scene change\w*)\b", "scene_change")):
        if re.search(pattern, t):
            event_types.append(et)
    see_words = r"\b(visible|in view|in the frame|on screen|did (?:i|you) see|could (?:i|you) see|was there|" \
                r"were there|what did (?:i|you) see|what was in front)\b"
    if re.search(r"\bwhere\b", t):
        intent = "where_is"
    elif has_obj and re.search(r"\bfirst\b", t) and re.search(r"\b(see|saw|seen|notic\w*|appear\w*|detect\w*)\b", t):
        intent = "first_seen"
    elif has_obj and re.search(r"\b(history|happened to|tell me about|timeline|what about)\b", t):
        intent = "object_history"
    elif has_obj and re.search(r"\b(move|moved|moving|relocat\w*|shift\w*)\b", t):
        intent = "movement"
    elif has_obj and re.search(r"\b(when|last|seen|see|saw|notic\w*)\b", t) and not re.search(r"\bhow many\b", t):
        intent = "last_seen"
    elif place_q and location_terms:
        intent = "objects_at_location"
    elif at is not None and re.search(see_words, t):
        intent = "visible_at"
    elif re.search(r"\bhow many\b|\b(list|which objects|what objects|what things|what items)\b|"
                   r"\bwhat (?:have|did) (?:i|you) (?:seen|see)\b|\bwhat do you remember\b", t):
        intent = "list_objects"
    elif event_types or re.search(r"\b(happen\w*|events?|chang\w*)\b", t):
        intent = "events"
    elif classes:
        intent = "where_is"
        notes.append("no question word recognised; read as a where-is question about the object")
    else:
        intent = None
    if intent is None:
        intent = "unsupported"
        notes.append("no supported question type recognised")
    tol = None
    if intent == "events" and at is not None:
        tol = EVENT_AT_TOLERANCE_S
    if intent == "events" and "object_moved" in event_types and len(event_types) > 1:
        event_types = [e for e in event_types if e != "object_moved"] if not re.search(r"\bmov", t) else event_types
    if now:
        notes.append("'now' read as the session end")
    return RetrievalQuery(intent=intent, classes=tuple(classes), terms=tuple(terms), unknown_terms=unknown,
                          attributes=tuple(dict.fromkeys(attrs)) if has_obj else (), session_id=session_id,
                          at=at, start=start, end=end, last_s=last_s, time_unit=unit, at_is_now=now,
                          event_types=tuple(event_types) if intent == "events" else (),
                          event_at_tolerance=tol, location_terms=location_terms, relation=relation,
                          text=raw, notes=tuple(notes))


# ------------------------------------------------------------------ read-only graph index
class _Index:
    """One snapshot of the graph, indexed for retrieval. Built per retrieve() call; never changes the graph."""

    def __init__(self, graph: MemoryGraph):
        self.graph = graph
        self.sessions: dict[str, SessionNode] = {}
        self.tracks: dict[TrackKey, TrackNode] = {}
        self.sightings: dict[TrackKey, list[SightingNode]] = defaultdict(list)
        self.sighting: dict[SightingKey, SightingNode] = {}
        self.claims: dict[TrackKey, list[LocationClaimNode]] = defaultdict(list)
        self.events: dict[EventKey, EventNode] = {}
        self.answers: dict[VlmAnswerKey, VlmAnswerNode] = {}
        self.objects: dict[ObjectKey, ObjectNode] = {}
        self.object_of: dict[TrackKey, ObjectKey] = {}
        self.about: dict[EventKey, list[TrackKey]] = defaultdict(list)
        self.events_about: dict[TrackKey, list[EventKey]] = defaultdict(list)
        self.answers_to: dict[EventKey, list[VlmAnswerKey]] = defaultdict(list)
        self.answer_sightings: dict[VlmAnswerKey, list[SightingKey]] = defaultdict(list)
        self.duplicate_of: dict[Any, Any] = {}
        self.same_as: dict[ObjectKey, set[ObjectKey]] = defaultdict(set)
        self.relations: dict[TrackKey, list[SpatialRelationNode]] = defaultdict(list)  # Stage 2.4
        self.edges: list[tuple[str, str, str]] = []
        times: dict[str, list] = defaultdict(list)
        same = []
        for n in graph.nodes():
            k = n.key
            if isinstance(n, SessionNode):
                self.sessions[k.session_id] = n
            elif isinstance(n, TrackNode):
                self.tracks[k] = n
            elif isinstance(n, SightingNode):
                self.sightings[k.track].append(n)
                self.sighting[k] = n
                times[k.session_id].append(n.t)
            elif isinstance(n, LocationClaimNode):
                self.claims[k.track].append(n)
            elif isinstance(n, EventNode):
                self.events[k] = n
                times[k.session_id].append(n.t)
            elif isinstance(n, VlmAnswerNode):
                self.answers[k] = n
                times[k.session_id].append(n.t)
            elif isinstance(n, ObjectNode):
                self.objects[k] = n
            elif isinstance(n, SpatialRelationNode):
                self.relations[k.a].append(n)
                self.relations[k.b].append(n)
        for e in graph.edges():
            self.edges.append((e.type, str(e.source), str(e.target)))
            if e.type == "INSTANCE_OF":
                self.object_of[e.source] = e.target
            elif e.type == "ABOUT":
                self.about[e.source].append(e.target)
                self.events_about[e.target].append(e.source)
            elif e.type == "ANSWERS":
                self.answers_to[e.target].append(e.source)
            elif e.type == "IN_ANSWER":
                self.answer_sightings[e.target].append(e.source)
            elif e.type in ("EVENT_DUPLICATE_OF", "ANSWER_DUPLICATE_OF"):
                self.duplicate_of[e.source] = e.target
            elif e.type == "POSSIBLY_SAME_AS":
                same.append(e)
        for e in same:
            a, b = self.object_of.get(e.source), self.object_of.get(e.target)
            if a is not None and b is not None and a != b:
                self.same_as[a].add(b)
                self.same_as[b].add(a)
        for lst in list(self.sightings.values()) + list(self.claims.values()):
            lst.sort(key=lambda n: (n.t, str(n.key)))
        for sid, s in self.sessions.items():
            for g in s.coverage_gaps:
                times[sid].extend(x for x in (g.start, g.end) if x is not None)
        self.bounds = {sid: (min(times[sid]), max(times[sid])) if times[sid] else (None, None)
                       for sid in self.sessions}

    def basis(self, sid: str) -> str:
        return self.sessions[sid].time_basis

    def claim_node(self, key: LocationClaimKey) -> LocationClaimNode:
        return self.graph.get(key)

    def detections(self, okey: ObjectKey, at=None) -> list[SightingNode]:
        return sorted((s for m in self.objects[okey].members for s in self.sightings[m]
                       if s.provenance == "observed" and s.state in SEEN_STATES and (at is None or s.t <= at)),
                      key=lambda s: (s.t, str(s.key)))

    def all_sightings(self, okey: ObjectKey, at=None) -> list[SightingNode]:
        return sorted((s for m in self.objects[okey].members for s in self.sightings[m]
                       if at is None or s.t <= at), key=lambda s: (s.t, str(s.key)))


# ------------------------------------------------------------------ evidence builders
def _sighting_ref(ix: _Index, s: SightingNode) -> EvidenceRef:
    if s.provenance == "vlm_interpreted":
        kind = "vlm_sighting"
    else:
        kind = "detection" if s.state in SEEN_STATES else "detector_state"
    detail = {"class": s.cls, "state": s.state, "confidence": s.confidence_value,
              "confidence_kind": s.confidence_kind, "bbox": s.bbox, "description": s.description,
              "object_id": s.meta.get("object_id"), "capture_times": s.meta.get("capture_times")}
    return EvidenceRef(kind, s.key.session_id, s.key.msg_id, str(s.key), s.t, ix.basis(s.key.session_id),
                       s.provenance, s.source_component, s.meta.get("source_model"), s.meta.get("frame_id"),
                       s.meta.get("image_uri"), s.meta.get("t_sent_wall"), str(s.key.track),
                       _ro({k: v for k, v in detail.items() if v is not None}))


def _claim_ref(ix: _Index, c: LocationClaimNode) -> EvidenceRef:
    s = ix.sighting.get(SightingKey(c.key.session_id, c.key.msg_id, c.key.track))
    prov = s.provenance if s is not None else ("vlm_interpreted" if c.basis == "vlm_text" else "observed")
    return EvidenceRef("location_claim", c.key.session_id, c.key.msg_id, str(c.key), c.t,
                       ix.basis(c.key.session_id), prov, s.source_component if s else None,
                       s.meta.get("source_model") if s else None, s.meta.get("frame_id") if s else None,
                       s.meta.get("image_uri") if s else None, s.meta.get("t_sent_wall") if s else None,
                       str(c.key.track), _ro({"location_id": c.location_id, "relation": c.relation,
                                              "basis": c.basis, "text": c.text}))


def _event_ref(ix: _Index, ev: EventNode) -> EvidenceRef:
    frames = ev.meta.get("frame_refs") or ()
    detail = {"event_type": ev.event_type, "priority": ev.priority, "vlm_requested": ev.vlm_requested,
              "decided_at": ev.decided_at, "evidence": ev.evidence, "dedup_key": ev.meta.get("dedup_key"),
              "objects": ev.meta.get("objects"), "frame_refs": frames,
              "from_location": ev.meta.get("from_location"), "to_location": ev.meta.get("to_location"),
              "capture_times": ev.meta.get("capture_times")}
    fid = frames[0].get("frame_id") if frames else None
    return EvidenceRef("event", ev.key.session_id, ev.key.msg_id, str(ev.key), ev.t, ix.basis(ev.key.session_id),
                       "perception_event", ev.meta.get("source_component"), ev.meta.get("source_model"), fid, None,
                       ev.meta.get("t_sent_wall"), None, _ro({k: v for k, v in detail.items() if v is not None}))


def _answer_ref(ix: _Index, a: VlmAnswerNode) -> EvidenceRef:
    return EvidenceRef("vlm_answer", a.key.session_id, a.key.msg_id, str(a.key), a.t, ix.basis(a.key.session_id),
                       "vlm_interpreted", a.meta.get("source_component"), a.meta.get("source_model"),
                       a.meta.get("frame_id"), a.meta.get("image_uri"), a.meta.get("t_sent_wall"), None,
                       _ro({"request_ref": a.request_ref, "object_count": a.object_count,
                            "capture_times": a.meta.get("capture_times")}))


def _history_ref(ix: _Index, sid: str, h) -> EvidenceRef:
    prov = {"camera_gap": "sensor_status", "status": "memory_derived", "event": "perception_event",
            "vlm_sighting": "vlm_interpreted"}.get(h.kind, "observed")
    if h.kind == "location_claim":
        prov = "vlm_interpreted" if h.detail.get("basis") == "vlm_text" else "observed"
    node = None
    if h.kind == "event" and h.msg_id:
        node = str(EventKey(sid, h.msg_id))
    return EvidenceRef(h.kind, sid, h.msg_id, node, h.t, ix.basis(sid), prov, None, None, None, None, None,
                       h.instance, _ro(dict(h.detail)))


# ------------------------------------------------------------------ locations (Stage 2.4 seam)
def _location_evidence(ix: _Index, okey: ObjectKey, at, last_seen) -> tuple[LocationEvidence, list[Flag]]:
    """The single place retrieval reads locations: memory.spatial.location_at (Stage 2.4) for the status, plus
    every claim and event location at or before `at` as cited evidence. last_seen is kept for the signature."""
    obj = ix.objects[okey]
    claims = sorted((c for m in obj.members for c in ix.claims[m] if at is None or c.t <= at),
                    key=lambda c: (c.t, str(c.key)))
    refs = tuple(_claim_ref(ix, c) for c in claims)
    ev_locs = []
    for m in obj.members:
        for ek in ix.events_about[m]:
            ev = ix.events[ek]
            if at is not None and ev.t > at:
                continue
            if any(isinstance(ev.meta.get(n), Mapping) and ev.meta[n].get("basis", "unknown") != "unknown"
                   for n in ("from_location", "to_location")):
                ev_locs.append(_event_ref(ix, ev))
    ev_locs = tuple(sorted(ev_locs, key=_ev_order))
    by_node = {r.node: r for r in refs + ev_locs}
    st = location_at(ix.graph, okey, at)
    flags = []
    if st.status == "unknown":
        flags.append(Flag("location_unknown", str(okey), "no location claim at or before the time asked"))
        return LocationEvidence("unknown", None, None, None, None, None, None, False, refs, ev_locs,
                                spatial_status="unknown"), flags
    group = list(st.claims)
    primary = next((r for r in group if r.kind == "anchored" and r.source != "event_from"), None) \
        or next((r for r in group if r.kind == "anchored"), None) or group[0]
    if st.status == "conflicting":
        status, location_id = "conflicting", None
        flags.append(Flag("location_conflict", str(okey), f"claims at {primary.t} name anchors {list(st.anchors)}"))
    elif primary.kind == "anchored":
        status, location_id = "known_anchor", primary.location_id
    elif primary.kind == "described":
        status, location_id = "vlm_text_only", primary.location_id
        flags.append(Flag("location_vlm_text_only", str(okey),
                          f"latest claim is free text {primary.text!r} with location_id 'unknown'"))
    else:
        status, location_id = "relation_only", primary.location_id
    stale = st.status == "stale"
    if stale:
        flags.append(Flag("location_claim_stale", str(okey), "; ".join(st.stale_reasons)))
    anchors = sorted({x.location_id for x in claims if x.location_id != "unknown"})
    if len(anchors) > 1:
        flags.append(Flag("conflicting_location_claims", str(okey), f"claims name anchors {anchors}"))
    la = by_node.get(st.latest_anchored.evidence) if st.latest_anchored else None
    ld = by_node.get(st.latest_described.evidence) if st.latest_described else None
    return LocationEvidence(status, location_id, primary.relation, primary.basis, primary.text, primary.t, st.age,
                            stale, refs, ev_locs, st.status, tuple(st.stale_reasons), tuple(st.anchors),
                            primary.source, la, ld), flags


def _relation_evidence(ix: _Index, okey: ObjectKey, at) -> list[RelationRef]:
    """The object's Stage 2.4 spatial relations, each limited to its evidence at or before `at`."""
    out = []
    members = set(ix.objects[okey].members)
    for m in sorted(members):
        for rel in sorted(ix.relations[m], key=lambda r: str(r.key)):
            k = rel.key
            other = k.b if k.a == m else k.a
            if other in members:
                continue
            if k.relation == "co_visible":
                nodes = [ix.sighting[x] for x in rel.evidence]
                frames: dict = defaultdict(list)
                for n in nodes:
                    if at is None or n.t <= at:
                        frames[detector_frame(n)].append(n)
                if not frames:
                    continue
                order = sorted(frames)
                picked = frames[order[0]] + (frames[order[-1]] if len(order) > 1 else [])
                ev = tuple(_sighting_ref(ix, n) for n in sorted(picked, key=lambda n: (n.t, str(n.key))))
                times = [f[0] for f in order]
                support = len(order)
            else:
                cl = [c for c in (ix.claim_node(x) for x in rel.evidence) if at is None or c.t <= at]
                if {c.key.track for c in cl} != {k.a, k.b}:
                    continue  # one side's claim is later than `at`: the inference did not hold yet
                ev = tuple(_claim_ref(ix, c) for c in sorted(cl, key=lambda c: (c.t, str(c.key))))
                times = sorted(c.t for c in cl)
                support = len(cl)
            other_obj = ix.object_of.get(other)
            out.append(RelationRef(k.relation, rel.status, str(k), k.session_id, ix.basis(k.session_id), str(m),
                                   str(other), None if other_obj is None else str(other_obj),
                                   ix.tracks[other].label, k.place or None, times[0], times[-1], support,
                                   rel.support, ev, _ro(rel.detail)))
    return sorted(out, key=lambda r: (r.relation, r.first_t, r.other_instance))


# ------------------------------------------------------------------ the retriever
class Retriever:
    """Read-only retrieval over a MemoryGraph with the Stage 2.3 object layer.

    build: optional BuildReport, used for VLM failure details and the build_incomplete flag."""

    def __init__(self, graph: MemoryGraph, build: Optional[BuildReport] = None):
        if not isinstance(graph, MemoryGraph):
            raise RetrievalError(f"graph must be a MemoryGraph, got {type(graph).__name__}")
        if build is not None and not isinstance(build, BuildReport):
            raise RetrievalError(f"build must be a BuildReport, got {type(build).__name__}")
        tracks = [n for n in graph.nodes() if isinstance(n, TrackNode)]
        if tracks and not any(isinstance(n, ObjectNode) for n in graph.nodes()):
            raise RetrievalError("the graph has no memory objects; build it with memory.objects.build_memory "
                                 "(or resolve_objects) first")
        self.graph = graph
        self.build = build

    @classmethod
    def from_memory(cls, result: Union[ObjectResult, SpatialResult]) -> "Retriever":
        """From build_memory() (Stage 2.3) or build_spatial_memory() (Stage 2.4, adds spatial relations)."""
        if not isinstance(result, (ObjectResult, SpatialResult)):
            raise RetrievalError(f"from_memory needs an ObjectResult or SpatialResult, got {type(result).__name__}")
        return cls(result.graph, result.build)

    # ---- entry points
    def ask(self, question: str, session_id: Optional[str] = None) -> RetrievalResult:
        """Parse an English question (parse_question) and retrieve."""
        ix = _Index(self.graph)
        known = sorted({s.cls for lst in ix.sightings.values() for s in lst})
        return self._retrieve(ix, parse_question(question, session_id, known))

    def retrieve(self, query: RetrievalQuery) -> RetrievalResult:
        if not isinstance(query, RetrievalQuery):
            raise RetrievalError(f"query must be a RetrievalQuery, got {type(query).__name__}")
        return self._retrieve(_Index(self.graph), query)

    # convenience wrappers (structured, session time basis)
    def where_is(self, cls: str, session_id=None, at=None, attributes=()) -> RetrievalResult:
        return self.retrieve(RetrievalQuery("where_is", classes=(cls,), terms=(cls,), attributes=tuple(attributes),
                                            session_id=session_id, at=at))

    def last_seen(self, cls: str, session_id=None, at=None) -> RetrievalResult:
        return self.retrieve(RetrievalQuery("last_seen", classes=(cls,), terms=(cls,), session_id=session_id, at=at))

    def history(self, object_key: str) -> RetrievalResult:
        return self.retrieve(RetrievalQuery("object_history", object_key=object_key))

    def events(self, session_id=None, event_types=(), classes=(), start=None, end=None) -> RetrievalResult:
        return self.retrieve(RetrievalQuery("events", classes=tuple(classes), terms=tuple(classes),
                                            event_types=tuple(event_types), session_id=session_id,
                                            start=start, end=end))

    def visible_at(self, at, session_id=None) -> RetrievalResult:
        return self.retrieve(RetrievalQuery("visible_at", session_id=session_id, at=at))

    # ---- core
    def _retrieve(self, ix: _Index, q: RetrievalQuery) -> RetrievalResult:
        r = _Run(self, ix, q)
        return r.run()


class _Run:
    """One retrieval: resolves the query against one index. Pure."""

    def __init__(self, retriever: Retriever, ix: _Index, q: RetrievalQuery):
        self.rt, self.ix, self.q = retriever, ix, q
        self.flags: list[Flag] = []
        self.objects: list[ObjectMatch] = []
        self.events: list[EventMatch] = []
        self.locations: list[LocationHit] = []
        self.references: list[Reference] = []
        self.count = None
        self.nodes: set[str] = set()
        self.sessions: list[str] = []
        self.times: dict[str, dict] = {}  # session -> resolved times (at, start, end) or None if unusable

    def flag(self, code, subject, detail):
        f = Flag(code, None if subject is None else str(subject), detail)
        if f not in self.flags:
            self.flags.append(f)

    # ---- time
    def _check(self, basis, name, v):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"{name} must be a number, got {type(v).__name__}")
        if basis == "t_capture_mono_ns":
            if not isinstance(v, int) or v < 0:
                raise ValueError(f"{name} must be an integer >= 0 in a t_capture_mono_ns session, got {v!r}")
            return v
        if not math.isfinite(v) or v < 0:
            raise ValueError(f"{name} must be finite and >= 0, got {v!r}")
        return float(v)

    def _resolve_times(self, sid) -> Optional[dict]:
        q, basis = self.q, self.ix.basis(sid)
        first, last = self.ix.bounds[sid]
        given = [x for x in (q.at, q.start, q.end, q.last_s) if x is not None]
        if given and q.time_unit == "s" and basis != "video_t_s":
            self.flag("time_reference_unsupported", sid, f"session {sid} uses {basis}; seconds are not converted")
            return None
        out = {}
        try:
            for name in ("at", "start", "end"):
                v = getattr(q, name)
                out[name] = None if v is None else self._check(basis, name, v)
            if q.last_s is not None:
                n = self._check(basis, "last_s", q.last_s)
                if last is not None:
                    out["start"] = max(0.0, last - n) if basis == "video_t_s" else max(0, last - n)
                    out["end"] = last
            if q.event_at_tolerance is not None and out["at"] is not None:
                tol = self._check(basis, "event_at_tolerance", q.event_at_tolerance)
                out["start"], out["end"] = max(0.0, out["at"] - tol), out["at"] + tol
                self.flag("time_tolerance_applied", sid, f"events between {out['start']} and {out['end']}")
        except ValueError as exc:
            self.flag("invalid_time", sid, str(exc))
            return None
        if out["start"] is not None and out["end"] is not None and out["start"] > out["end"]:
            self.flag("invalid_time", sid, f"start {out['start']} is after end {out['end']}")
            return None
        at = out["at"]
        out["at_requested"] = at
        if at is None:
            out["at_eval"] = last
            if q.at_is_now or q.intent in ("where_is", "list_objects"):
                self.flag("as_of_session_end", sid, f"evaluated at the session's last evidence time {last}")
        elif last is not None and at > last:
            self.flag("at_after_session_end", sid, f"{at} is after the last evidence time {last}")
            out["at_eval"] = last
        else:
            if first is not None and at < first:
                self.flag("at_before_session_start", sid, f"{at} is before the first evidence time {first}")
            out["at_eval"] = at
        return out

    # ---- run
    def run(self) -> RetrievalResult:
        q, ix = self.q, self.ix
        status = None
        if q.session_id is not None:
            if q.session_id not in ix.sessions:
                self.flag("unknown_session", q.session_id, "no such session in the graph")
                status = "invalid_query"
            else:
                self.sessions = [q.session_id]
        else:
            self.sessions = sorted(ix.sessions)
        if q.object_key is not None and status is None:
            okey = self._object_key(q.object_key)
            if okey is None:
                self.flag("unknown_object", q.object_key, FLAG_CODES["unknown_object"])
                status = "invalid_query"
            else:
                self.sessions = [okey.session_id]
        if self.rt.build is not None and not self.rt.build.complete:
            self.flag("build_incomplete", None, ", ".join(f"{c} x{n}" for c, n in
                                                         self.rt.build.incomplete_reasons.items()))
        if status is None:
            for sid in self.sessions:
                self.times[sid] = self._resolve_times(sid)
            usable = [s for s in self.sessions if self.times[s] is not None]
            if not usable:
                status = "unsupported" if any(f.code == "time_reference_unsupported" for f in self.flags) \
                    else ("invalid_query" if self.sessions else "not_found")
                if not self.sessions:
                    self.flag("absence_not_proof", None, "the graph has no sessions")
            else:
                status = getattr(self, "_" + q.intent)(usable)
        for sid in self.sessions:
            self.nodes.add(str(SessionKey(sid)))
        bounds = {s: ix.bounds[s] for s in self.sessions}
        edges = tuple(sorted(e for e in ix.edges if e[1] in self.nodes and e[2] in self.nodes))
        return RetrievalResult(q, status, tuple(self.sessions), _ro({s: ix.basis(s) for s in self.sessions}),
                               _ro(bounds), tuple(self.references), tuple(self.objects), tuple(self.events),
                               tuple(self.locations), self.count, tuple(self.flags), tuple(sorted(self.nodes)),
                               edges)

    def _object_key(self, text) -> Optional[ObjectKey]:
        for k in self.ix.objects:
            if str(k) == text and (self.q.session_id is None or k.session_id == self.q.session_id):
                return k
        return None

    # ---- object matching
    def _class_tier(self, okey, cls) -> Optional[tuple[int, str]]:
        obj = self.ix.objects[okey]
        label = self.ix.tracks[obj.members[-1]].label
        reported = {s.cls for s in self.ix.all_sightings(okey) if s.provenance == "observed"}
        vlm = {s.cls for s in self.ix.all_sightings(okey) if s.provenance == "vlm_interpreted"}
        if label == cls:
            return 0, "label"
        if cls in reported:
            return 1, "class_history"
        if cls in vlm:
            return 2, "vlm_class"
        return None

    def _texts(self, okey) -> list[str]:
        out = [s.description for s in self.ix.all_sightings(okey) if s.description]
        out += [c.text for m in self.ix.objects[okey].members for c in self.ix.claims[m] if c.text]
        return out

    def _resolve(self, sids) -> list[tuple[Reference, list[tuple[ObjectKey, tuple, int]]]]:
        """Each object reference -> (Reference, [(object, match, rank)]) over the usable sessions."""
        q, ix = self.q, self.ix
        out = []
        terms = q.terms if len(q.terms) == len(q.classes) else q.classes
        refs = list(zip(terms, q.classes)) + [(u, None) for u in q.unknown_terms]
        attrs_used = set()
        for term, cls in refs:
            if cls is None:
                self.flag("term_not_in_memory", term, f"{term!r} names no class known to memory")
                self.flag("absence_not_proof", term, FLAG_CODES["absence_not_proof"])
                out.append((Reference(term, None, "not_found", (), ()), []))
                continue
            cands = []
            excluded = 0
            for sid in sids:
                at = self.times[sid]["at_requested"]
                for okey in (k for k in sorted(ix.objects) if k.session_id == sid):
                    tier = self._class_tier(okey, cls)
                    if tier is None:
                        continue
                    first = min((s.t for s in ix.detections(okey)), default=None)
                    if at is not None and q.intent != "first_seen" and (first is None or first > at):
                        excluded += 1
                        continue
                    texts = " ".join(self._texts(okey)).lower()
                    hits = [a for a in q.attributes if re.search(rf"\b{re.escape(a)}\b", texts)]
                    attrs_used.update(hits)
                    last = max((s.t for s in ix.detections(okey, self.times[sid]["at_eval"])), default=None)
                    match = (tier[1],) + tuple(f"vlm_description:{a}" for a in hits)
                    cands.append((okey, match, (-len(hits), tier[0]), last))
            if excluded:
                self.flag("not_yet_seen_at_time", term, f"{excluded} matching object(s) first detected after the "
                                                        "time asked")
            cands.sort(key=lambda c: (c[2], -(c[3] if c[3] is not None else -1), c[0]))
            if not cands:
                present = any(self._class_tier(k, cls) for k in ix.objects if k.session_id in sids)
                if not present:
                    self.flag("term_not_in_memory", term, f"no object of class {cls!r} in the searched session(s)")
                self.flag("absence_not_proof", term, FLAG_CODES["absence_not_proof"])
                out.append((Reference(term, cls, "not_found", (), ()), []))
                continue
            best_sort = cands[0][2]
            best = [c for c in cands if c[2] == best_sort]
            ranked = [(c[0], c[1], 0 if c[2] == best_sort else 1 + i) for i, c in enumerate(cands)]
            sessions_best = {c[0].session_id for c in best}
            if len(sessions_best) > 1:
                self.flag("multiple_sessions", term, f"{term!r} matches objects in sessions {sorted(sessions_best)}")
            if len(best) > 1 and q.intent not in ("list_objects", "events"):
                self.flag("ambiguous_reference", term, f"{len(best)} equally good objects match {term!r}: "
                          + ", ".join(str(c[0]) for c in best))
            status = "found" if len(best) == 1 else "ambiguous"
            out.append((Reference(term, cls, status, tuple(str(c[0]) for c in cands),
                                  tuple(str(c[0]) for c in best)), ranked))
        for a in q.attributes:
            if a not in attrs_used:
                self.flag("attribute_not_matched", a, f"{a!r} matched no evidence text; ignored")
        return out

    def _ref_status(self, resolved) -> str:
        sts = [r.status for r, _ in resolved]
        if not sts:
            self.flag("no_object_reference", None, "the question names no object")
            return "unsupported"
        if "ambiguous" in sts:
            return "ambiguous"
        if all(s == "found" for s in sts):
            return "found"
        if all(s == "not_found" for s in sts):
            return "not_found"
        return "partial"

    # ---- object view
    def _match(self, okey: ObjectKey, term, match, rank, with_history=False) -> ObjectMatch:
        ix, sid = self.ix, okey.session_id
        times = self.times[sid]
        at = times["at_eval"]
        obj = ix.objects[okey]
        flags = []
        st = object_state(ix.graph, okey, at) if at is not None else None
        dets = ix.detections(okey, at)
        last_seen = dets[-1].t if dets else None
        loc, lflags = _location_evidence(ix, okey, at, last_seen)
        flags += lflags
        evidence = []
        if dets:
            evidence.append(_sighting_ref(ix, dets[0]))
            if dets[-1] is not dets[0]:
                evidence.append(_sighting_ref(ix, dets[-1]))
        vlm = [s for s in ix.all_sightings(okey, at) if s.provenance == "vlm_interpreted"]
        evidence += [_sighting_ref(ix, s) for s in vlm]
        for m in obj.members:
            for ek in ix.events_about[m]:
                ev = ix.events[ek]
                if (at is None or ev.t <= at) and (self.q.include_duplicates or ek not in ix.duplicate_of):
                    evidence.append(_event_ref(ix, ev))
        reported = sorted({s.cls for s in ix.all_sightings(okey) if s.provenance == "observed"})
        vlm_classes = sorted({s.cls for s in ix.all_sightings(okey) if s.provenance == "vlm_interpreted"})
        label = ix.tracks[obj.members[-1]].label
        if len(reported) > 1 or any(c != label for c in vlm_classes):
            flags.append(Flag("conflicting_class", str(okey), f"detector classes {reported}, VLM classes "
                                                              f"{vlm_classes}, label {label!r}"))
        if any(x.startswith("vlm_description:") for x in match):
            flags.append(Flag("matched_on_vlm_description", str(okey), ", ".join(match)))
        amb = bool(obj.evidence.get("identity_ambiguous", False))
        if amb:
            flags.append(Flag("identity_ambiguous", str(okey), FLAG_CODES["identity_ambiguous"]))
        same = tuple(sorted(str(o) for o in ix.same_as[okey]))
        if same:
            flags.append(Flag("possibly_same_as", str(okey), f"linked to {', '.join(same)}"))
        presence = st.presence if st else None
        if presence in ("reported_disappeared", "possibly_carried", "unobserved"):
            flags.append(Flag(presence, str(okey), FLAG_CODES[presence]))
        if presence == "visible":
            flags.append(Flag("visible_means_latest_frame", str(okey), FLAG_CODES["visible_means_latest_frame"]))
        if st and st.in_camera_gap:
            flags.append(Flag("in_camera_gap", str(okey), FLAG_CODES["in_camera_gap"]))
        if st and st.camera_gap_since_last_seen:
            flags.append(Flag("camera_gap_since_last_seen", str(okey), FLAG_CODES["camera_gap_since_last_seen"]))
        history = ()
        if with_history:
            history = tuple(_history_ref(ix, sid, h) for h in object_history(ix.graph, okey))
        refs = sorted(
            {(r.kind, r.node, r.msg_id): r for r in evidence}.values(), key=_ev_order)
        self.nodes.update({str(okey)} | {str(m) for m in obj.members}
                          | {r.node for r in refs + list(loc.claims) + list(loc.event_locations) if r.node})
        for r in refs:
            if r.kind == "vlm_sighting":
                self.nodes.add(str(VlmAnswerKey(sid, r.msg_id)))
        rels = _relation_evidence(ix, okey, at)
        if any(r.relation == "co_visible" for r in rels):
            flags.append(Flag("co_visible_not_proximity", str(okey), FLAG_CODES["co_visible_not_proximity"]))
        if any(r.relation == "same_place" for r in rels):
            flags.append(Flag("same_place_inferred", str(okey), FLAG_CODES["same_place_inferred"]))
        for r in rels:
            self.nodes.update({r.node, r.instance, r.other_instance} | ({r.other_object} if r.other_object else set())
                              | {x.node for x in r.evidence if x.node})
            if r.place and PlaceKey(sid, r.place) in ix.graph:
                self.nodes.add(str(PlaceKey(sid, r.place)))
        for c in loc.claims:  # the anchor node exists only when the spatial layer was resolved
            if c.detail.get("location_id", "unknown") != "unknown" and PlaceKey(sid, c.detail["location_id"]) in ix.graph:
                self.nodes.add(str(PlaceKey(sid, c.detail["location_id"])))
        first = min((s.t for s in ix.detections(okey)), default=None)
        return ObjectMatch(
            str(okey), sid, ix.basis(sid), label, tuple(reported), tuple(vlm_classes),
            tuple(str(m) for m in obj.members), tuple(m.track_id for m in obj.members), obj.basis, term,
            tuple(match), rank, first, last_seen, at, presence, st.since_last_seen if st else None,
            bool(st and st.in_camera_gap), bool(st and st.camera_gap_since_last_seen),
            _ro(st.disappearance) if st and st.disappearance else None, loc, amb, same, tuple(refs), history,
            tuple(flags), tuple(rels))

    def _object_intent(self, sids, with_history=False) -> str:
        q = self.q
        if q.object_key is not None:
            okey = self._object_key(q.object_key)
            self.references.append(Reference(q.object_key, None, "found", (q.object_key,), (q.object_key,)))
            self.objects.append(self._match(okey, None, ("object_key",), 0, with_history))
            return "found"
        resolved = self._resolve(sids)
        for ref, ranked in resolved:
            self.references.append(ref)
            if len(ranked) > q.max_candidates:
                self.flag("candidates_truncated", ref.term, f"{len(ranked)} candidates, {q.max_candidates} kept")
            for okey, match, rank in ranked[:q.max_candidates]:
                if not any(o.object_key == str(okey) and o.matched_term == ref.cls for o in self.objects):
                    self.objects.append(self._match(okey, ref.cls, match, rank,
                                                    with_history and ref.status == "found"))
        return self._ref_status(resolved)

    def _unsupported(self, sids):
        self.flag("unsupported_question", None, self.q.text or "no question type")
        return "unsupported"

    def _where_is(self, sids):
        return self._object_intent(sids)

    def _last_seen(self, sids):
        return self._object_intent(sids)

    def _first_seen(self, sids):
        return self._object_intent(sids)

    def _object_history(self, sids):
        return self._object_intent(sids, with_history=True)

    def _movement(self, sids):
        status = self._object_intent(sids)
        for o in list(self.objects):
            okey = next(k for k in self.ix.objects if str(k) == o.object_key)
            moved = [e for e in o.evidence if e.kind == "event" and e.detail.get("event_type") == "object_moved"]
            extra = []
            if not moved:
                extra.append(Flag("no_movement_evidence", o.object_key, FLAG_CODES["no_movement_evidence"]))
            texts = {(c.detail.get("location_id"), c.detail.get("text")) for c in o.location.claims}
            if len(texts) > 1:
                extra.append(Flag("location_claims_differ", o.object_key, FLAG_CODES["location_claims_differ"]))
            for e in moved:
                self.events.append(self._event_match(EventKey(okey.session_id, e.msg_id)))
            if extra:
                i = self.objects.index(o)
                self.objects[i] = _replace_flags(o, o.flags + tuple(extra))
        return status

    # ---- events
    def _event_match(self, ek: EventKey) -> EventMatch:
        ix = self.ix
        ev = ix.events[ek]
        flags = []
        insts = ix.about[ek]
        objs = tuple(sorted({str(ix.object_of[t]) for t in insts if t in ix.object_of}))
        answers = []
        for ak in sorted(ix.answers_to[ek]):
            a = ix.answers[ak]
            answers.append(_answer_ref(ix, a))
            if a.object_count == 0:
                flags.append(Flag("empty_vlm_answer", str(ak), FLAG_CODES["empty_vlm_answer"]))
            for sk in sorted(ix.answer_sightings[ak]):
                answers.append(_sighting_ref(ix, ix.sighting[sk]))
                self.nodes.add(str(sk))
            self.nodes.add(str(ak))
        if ev.vlm_requested and not ix.answers_to[ek]:
            failed = False
            if self.rt.build is not None:
                failed = any(r.event_msg_id == ek.msg_id and r.session_id == ek.session_id and r.status == "failed"
                             for r in self.rt.build.vlm_requests)
            code = "vlm_failed" if failed else "vlm_unanswered"
            flags.append(Flag(code, str(ek), FLAG_CODES[code]))
        if ev.event_type == "object_disappeared":
            code = "possibly_carried" if ev.evidence.get("track_end") == "carried_out_of_view" \
                else "reported_disappeared"
            flags.append(Flag(code, str(ek), FLAG_CODES[code]))
        dup = ix.duplicate_of.get(ek)
        self.nodes.update({str(ek)} | {str(t) for t in insts} | set(objs))
        return EventMatch(_event_ref(ix, ev), ev.event_type, objs, tuple(str(t) for t in insts), tuple(answers),
                          None if dup is None else str(dup), tuple(flags))

    def _events(self, sids):
        q, ix = self.q, self.ix
        resolved = self._resolve(sids) if (q.classes or q.unknown_terms) else []
        wanted_tracks = None
        if resolved:
            wanted_tracks = set()
            for ref, ranked in resolved:
                self.references.append(ref)
                for okey, _, _ in ranked:
                    wanted_tracks.update(ix.objects[okey].members)
        folded = 0
        for sid in sids:
            tm = self.times[sid]
            for ek in sorted(k for k in ix.events if k.session_id == sid):
                ev = ix.events[ek]
                if q.event_types and ev.event_type not in q.event_types:
                    continue
                if tm["start"] is not None and ev.t < tm["start"]:
                    continue
                if tm["end"] is not None and ev.t > tm["end"]:
                    continue
                if q.event_at_tolerance is None and tm["at_requested"] is not None and ev.t > tm["at_requested"]:
                    continue
                if wanted_tracks is not None and not wanted_tracks.intersection(ix.about[ek]):
                    continue
                if ek in ix.duplicate_of and not q.include_duplicates:
                    folded += 1
                    continue
                self.events.append(self._event_match(ek))
        self.events.sort(key=lambda e: (e.event.session_id, e.event.t, e.event.msg_id))
        if folded:
            self.flag("duplicate_reports_folded", None, f"{folded} re-sent event report(s) left out")
        if len({e.event.session_id for e in self.events}) > 1:
            self.flag("multiple_sessions", None, FLAG_CODES["multiple_sessions"])
        if resolved and all(r.status == "not_found" for r, _ in resolved):
            return "not_found"
        if not self.events:
            self.flag("absence_not_proof", None, "no matching event in memory")
            return "not_found"
        if resolved and any(r.status == "ambiguous" for r, _ in resolved):
            return "ambiguous"
        return "found"

    # ---- time-wide views
    def _visible_at(self, sids):
        if all(self.times[s]["at_requested"] is None for s in sids):
            self.flag("time_required", None, "say at what time, e.g. 'at 12 seconds'")
            return "unsupported"
        for sid in sids:
            at = self.times[sid]["at_eval"]
            if at is None:
                continue
            frames = sorted({s.t for lst in self.ix.sightings.values() for s in lst
                             if s.key.session_id == sid and s.provenance == "observed" and s.t <= at})
            if frames:
                self.flag("latest_frame", sid, f"latest detector frame at or before {at}: {frames[-1]} "
                                               f"({at - frames[-1]} earlier)")
            for okey in sorted(k for k in self.ix.objects if k.session_id == sid):
                st = object_state(self.ix.graph, okey, at)
                if st.in_camera_gap:
                    self.flag("in_camera_gap", sid, f"{at} lies inside a camera coverage gap")
                if st.presence == "visible":
                    self.objects.append(self._match(okey, None, ("visible_at",), 0))
        self.count = len(self.objects)
        if len({o.session_id for o in self.objects}) > 1:
            self.flag("multiple_sessions", None, FLAG_CODES["multiple_sessions"])
        if not self.objects:
            self.flag("absence_not_proof", None, "no object was detected in the latest frame at that time")
            return "not_found"
        return "found"

    def _list_objects(self, sids):
        q, ix = self.q, self.ix
        wanted = None
        if q.classes or q.unknown_terms:
            wanted = {}
            for ref, ranked in self._resolve(sids):
                self.references.append(ref)
                for okey, match, _ in ranked:
                    wanted.setdefault(okey, (ref.cls, match))
        for sid in sids:
            tm = self.times[sid]
            for okey in sorted(k for k in ix.objects if k.session_id == sid):
                if wanted is not None and okey not in wanted:
                    continue
                dets = ix.detections(okey)
                if tm["start"] is not None or tm["end"] is not None:
                    lo = tm["start"] if tm["start"] is not None else -math.inf
                    hi = tm["end"] if tm["end"] is not None else math.inf
                    if not any(lo <= s.t <= hi for s in dets):
                        continue
                if tm["at_requested"] is not None and not any(s.t <= tm["at_requested"] for s in dets):
                    continue
                term, match = wanted[okey] if wanted is not None else (None, ("listed",))
                self.objects.append(self._match(okey, term, match, 0))
        self.count = len(self.objects)
        self.flag("count_is_memory_objects", None, FLAG_CODES["count_is_memory_objects"])
        if len({o.session_id for o in self.objects}) > 1:
            self.flag("multiple_sessions", None, FLAG_CODES["multiple_sessions"])
        if not self.objects:
            self.flag("absence_not_proof", None, FLAG_CODES["absence_not_proof"])
            return "not_found"
        return "found"

    def _objects_at_location(self, sids):
        q, ix = self.q, self.ix
        if not q.location_terms:
            self.flag("no_location_reference", None, FLAG_CODES["no_location_reference"])
            return "unsupported"
        words = [w.lower() for w in q.location_terms]
        any_rel = False
        for sid in sids:
            at = self.times[sid]["at_eval"]
            for okey in sorted(k for k in ix.objects if k.session_id == sid):
                claims = sorted((c for m in ix.objects[okey].members for c in ix.claims[m]
                                 if at is None or c.t <= at), key=lambda c: (c.t, str(c.key)))
                if not claims:
                    continue
                latest = claims[-1]
                st = object_state(ix.graph, okey, at) if at is not None else None
                for c in claims:
                    hay = f"{c.location_id} {c.text or ''}".lower()
                    if not all(re.search(rf"\b{re.escape(w)}\b", hay) or w == c.location_id.lower() for w in words):
                        continue
                    rel_ok = q.relation is None or c.relation == q.relation
                    any_rel = any_rel or rel_ok
                    flags = []
                    if c.location_id == "unknown":
                        flags.append(Flag("location_vlm_text_only", str(okey), f"claim text {c.text!r}"))
                    if not rel_ok:
                        flags.append(Flag("relation_mismatch", str(okey), f"claim relation {c.relation}, asked "
                                                                          f"{q.relation}"))
                    if c is not latest:
                        flags.append(Flag("location_claims_differ", str(okey),
                                          f"a later claim at {latest.t} names {latest.location_id!r} "
                                          f"{latest.text!r}"))
                    if st and st.presence in ("reported_disappeared", "possibly_carried", "unobserved"):
                        flags.append(Flag(st.presence, str(okey), FLAG_CODES[st.presence]))
                    self.locations.append(LocationHit(str(okey), sid, _claim_ref(ix, c), rel_ok, c is latest,
                                                      st.presence if st else None, tuple(flags)))
                    self.nodes.update({str(okey), str(c.key)})
        hit_objects = sorted({h.object_key for h in self.locations})
        for okey in (k for k in sorted(ix.objects) if str(k) in hit_objects):
            self.objects.append(self._match(okey, None, ("location_claim",), 0))
        self.count = len(hit_objects)
        if len({h.session_id for h in self.locations}) > 1:
            self.flag("multiple_sessions", None, FLAG_CODES["multiple_sessions"])
        if not self.locations:
            self.flag("absence_not_proof", " ".join(words), "no location claim names this place")
            return "not_found"
        return "found" if any_rel else "partial"


def _replace_flags(o: ObjectMatch, flags) -> ObjectMatch:
    return replace(o, flags=tuple(flags))


# ------------------------------------------------------------------ command line
def main(argv=None) -> int:
    """python -m memory.retrieval runs/<session>/messages.jsonl "where is the book?" [--session ID] [--context]

    Prints the retrieval result as JSON (or, with --context, the cited context lines). Exit code 0, or 2 for a
    usage error."""
    import json
    import sys

    from memory.ingest import ingest_file
    from memory.objects import build_memory

    args = list(sys.argv[1:] if argv is None else argv)
    context = "--context" in args
    args = [a for a in args if a != "--context"]
    session = None
    if "--session" in args:
        i = args.index("--session")
        if i + 1 >= len(args):
            print("--session needs a value", file=sys.stderr)
            return 2
        session = args[i + 1]
        del args[i:i + 2]
    if len(args) != 2:
        print('usage: python -m memory.retrieval <messages.jsonl> "<question>" [--session ID] [--context]',
              file=sys.stderr)
        return 2
    res = Retriever.from_memory(build_memory(ingest_file(args[0]))).ask(args[1], session)
    if context:
        print("\n".join(res.context_lines()))
    else:
        print(json.dumps(res.to_dict(), indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
