"""Stage 2.4: location and spatial reasoning over a built graph.

Perception reports locations in the shared V1 contract's Location: a location_id (an agreed anchor such as
"loc_table_1", or "unknown"), a relation (ON, IN, UNDER, NEAR, HELD, UNKNOWN), a basis (detector_geometry,
vlm_text, manual, unknown) and free text. build_graph() stores every location that is not 'unknown' as a
LocationClaimNode exactly as received, and keeps event from_location / to_location in the event's meta.
This module reads that evidence; it never changes or repairs it.

Location evidence (one LocationReport per claim; LOCATION_KINDS)
- anchored: names a place anchor (location_id other than "unknown"): an absolute location in the anchor set.
- described: no anchor, only a free-text description (e.g. the VLM's "on the wooden table"): a relative
  description, kept verbatim. It is never parsed, never matched to an anchor or to other objects.
- relation_only: no anchor and no text, only a relation (e.g. detector_geometry NEAR): incomplete.
- unknown: nothing supports a location (the contract's honest default). Not a claim; counted per sighting.
Sources: a sighting's claim (detector or VLM), or an event's from_location / to_location (perception's
event engine). Nothing is ever invented: no coordinates, anchors, distances, directions or movement.

Spatial layer (resolve_spatial: one graph transaction; a refused change rolls all of it back)
- PlaceNode per anchor id perception sent, inside its session; AT_PLACE from each anchored claim,
  EVENT_FROM_PLACE / EVENT_TO_PLACE from events whose from_location / to_location name an anchor.
- SpatialRelationNode between two track instances (the graph re-checks the evidence and computes times and
  support from it):
    co_visible (observed): both detected (visible / held / occluded) in the same detector frame. It means
      "in view at the same moment", not near each other; no distance or direction is derived from boxes.
      A frame is identified by graph.detector_frame: capture time plus frame_ref.frame_id, scoped to the
      message's sender (source component and model: the contract does not promise one frame numbering for
      all senders); when no frame_id was sent, only the objects of one observation message share a frame.
      Different frame_ids, equal frame_ids from different senders, or different messages without a frame_id
      are never treated as one frame. detail.frame_identity says which rule identified the shared frames.
    same_place (inferred): both claimed at the same anchor while both claims held. A claim holds from its
      capture time until the next location evidence about that instance, its reported disappearance, or the
      start of a camera gap (after a gap nothing is known, so nothing is assumed). Claims made at one capture
      time give basis "same_capture_time"; otherwise "overlapping_validity". Claims in conflict (one
      instance, one time, different anchors) are not used. Two instances of one memory object are not paired.
- Relations are between track instances (evidence level), so they do not depend on identity decisions;
  memory objects (Stage 2.3) are only used to name subjects in views and facts.

Views (read-only; capture times only, in the session's time basis)
- location_at(graph, key, at): latest location evidence about a track instance or memory object at `at`,
  with status (LOCATION_STATUSES): unknown / latest / stale / conflicting, the reasons a claim is stale (seen
  since without a location, reported disappeared, camera gap), its age, and the latest anchored and latest
  described claims kept apart. A gap or a missing observation never moves an object.
- location_history(graph, key): every location claim about it, oldest first; a different anchor than the
  previous one is marked, never called movement.
- spatial_facts(graph): plain subject / predicate / object facts with status, times and evidence keys, for
  later retrieval stages.

Not here: geometry from boxes, depth, coordinates, distances, directions, text parsing, retrieval, answers.
Never imports torch, sqlite3, perception or the old prototype modules; no file I/O except the command line.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, fields
from itertools import combinations
from types import MappingProxyType
from typing import Any, Mapping, Optional

from pydantic import ValidationError

from memory.build_graph import BuildReport, BuildResult
from memory.graph import (
    SEEN_STATES, UNKNOWN_LOCATION, EventKey, EventNode, GraphConfig, GraphError, LocationClaimKey, LocationClaimNode,
    MemoryGraph, ObjectKey, ObjectNode, PlaceKey, PlaceNode, SessionKey, SightingKey, SightingNode,
    SpatialRelationKey, SpatialRelationNode, TrackKey, TrackNode, VlmAnswerNode, _capture_time, detector_frame,
)
from memory.ingest import IngestResult
from memory.objects import ObjectReport, ObjectResult, build_memory
from shared.schemas.messages import Location

LOCATION_KINDS = ("anchored", "described", "relation_only", "unknown")
LOCATION_STATUSES = (
    "unknown",  # no location claim at or before `at`
    "latest",  # the latest claim is also the latest evidence about the object
    "stale",  # newer evidence (detections without a location, a disappearance report, a camera gap) since
    "conflicting",  # the latest claims, made at one capture time, name different anchors
)
SOURCES = ("event_from", "sighting", "event_to")  # also the order of reports made at one capture time
_SOURCE_RANK = {s: i for i, s in enumerate(SOURCES)}
EVENT_ROLES = MappingProxyType({"from_location": "event_from", "to_location": "event_to"})
SEVERITIES = ("info", "warning", "error")

# code -> (severity, meaning)
SPATIAL_ISSUE_CODES = MappingProxyType({
    "location_conflict": ("warning", "claims about one track instance at one capture time name different anchors; "
                                     "all are kept, none is chosen, and none supports same_place"),
    "relation_differs": ("info", "claims about one track instance at one capture time name the same anchor with "
                                 "different relations"),
    "anchor_changed": ("info", "a later claim about the same track instance names another anchor; both are kept. "
                               "This is not treated as proof of movement"),
    "malformed_event_location": ("warning", "an event's from_location / to_location is not a valid contract "
                                            "Location; it is ignored"),
    "relation_with_ambiguous_identity": ("info", "a spatial relation involves a track instance that may hold more "
                                                 "than one physical object (track_identity_ambiguous)"),
    "build_incomplete": ("warning", "the graph build lost information, so spatial evidence may be incomplete"),
    "spatial_layer_failure": ("error", "the graph refused the spatial layer; every spatial change was rolled back"),
})


def location_kind(location_id: str, relation: str, basis: str, text: Optional[str]) -> str:
    """Classify one contract Location (see LOCATION_KINDS)."""
    if basis == "unknown":
        return "unknown"
    if location_id != UNKNOWN_LOCATION:
        return "anchored"
    if text:
        return "described"
    return "relation_only" if relation != "UNKNOWN" else "unknown"


# ------------------------------------------------------------------ records
@dataclass(frozen=True)
class LocationReport:
    """One piece of location evidence about one track instance, exactly as received."""
    t: Any  # capture time of the sighting or event
    instance: str  # track instance
    source: str  # one of SOURCES
    msg_id: str
    kind: str  # one of LOCATION_KINDS
    location_id: str
    relation: str
    basis: str
    text: Optional[str]
    provenance: str  # observed / vlm_interpreted (sighting claims) or event
    component: Optional[str]  # detector / tracker / vlm / event_engine
    evidence: str  # the LocationClaimKey or EventKey it comes from
    event_type: Optional[str] = None


@dataclass(frozen=True)
class LocationState:
    """Where the evidence places a track instance or memory object at capture time `at`."""
    key: str
    at: Any
    status: str  # one of LOCATION_STATUSES
    claims: tuple[LocationReport, ...]  # the latest claims (one capture time)
    anchors: tuple[str, ...]  # distinct anchors among them (two or more: conflicting)
    relation_differs: bool  # the latest claims name one anchor with different relations
    latest_anchored: Optional[LocationReport]  # absolute: latest anchored claim at or before `at`
    latest_described: Optional[LocationReport]  # relative: latest described / relation_only claim
    age: Any  # at - time of the latest claims
    stale_reasons: tuple[str, ...]
    detections_since: int  # sightings after the latest claims without a location
    disappeared_since: Optional[str]  # msg_id of an object_disappeared at or after the latest claims
    camera_gaps_since: int
    unknown_reports: int  # sightings / event locations at or before `at` that reported no location


@dataclass(frozen=True)
class SpatialIssue:
    code: str
    severity: str
    session_id: Optional[str]
    subject: Optional[str]
    detail: str


@dataclass(frozen=True)
class PlaceRecord:
    key: str
    session_id: str
    location_id: str
    claims: int  # anchored sighting claims naming it
    instances: tuple[str, ...]
    events: tuple[str, ...]  # events whose from_location / to_location name it


@dataclass(frozen=True)
class RelationRecord:
    key: str
    session_id: str
    relation: str
    status: str
    a: str
    b: str
    subjects: tuple[str, str]  # memory objects of a and b when resolved, else the instances
    place: Optional[str]
    first_t: Any
    last_t: Any
    support: int
    detail: Mapping[str, Any]


@dataclass(frozen=True)
class SpatialFact:
    """A plain fact for later retrieval: subject, predicate, object, with status, times and evidence."""
    session_id: str
    subject: str  # memory object if resolved, else track instance
    instance: str  # the track instance the evidence is about (relations: instance a)
    predicate: str  # located_at / described_location / location_relation / event_from_location /
    #                 event_to_location / co_visible_with / same_place_as
    object: Optional[str]  # anchor id, or the other subject for relations
    relation: Optional[str]  # contract relation (ON, NEAR, ...)
    status: str  # claimed / observed / inferred
    t_first: Any
    t_last: Any
    provenance: str
    basis: Optional[str]
    text: Optional[str]  # verbatim description
    evidence: tuple[str, ...]


@dataclass(frozen=True)
class SpatialReport:
    sessions: tuple[str, ...]
    places: tuple[PlaceRecord, ...]
    relations: tuple[RelationRecord, ...]
    location_counts: Mapping[str, Any]
    conflicts: tuple[tuple[str, Any, tuple[str, ...]], ...]  # (instance, t, anchors)
    anchor_changes: tuple[tuple[str, Any, str, Any, str], ...]  # (instance, t1, anchor1, t2, anchor2)
    issues: tuple[SpatialIssue, ...]
    applied: bool
    build_complete: bool
    graph_counts: Mapping[str, Any]

    @property
    def ok(self) -> bool:
        return not any(i.severity == "error" for i in self.issues)

    @property
    def complete(self) -> bool:
        return self.applied and self.build_complete

    def summary(self) -> dict:
        rel = Counter(r.relation for r in self.relations)
        return {
            "sessions": len(self.sessions),
            "places": len(self.places),
            "relations": {k: rel.get(k, 0) for k in ("co_visible", "same_place")},
            "co_visible_frames": sum(r.support for r in self.relations if r.relation == "co_visible"),
            "location_evidence": _plain(self.location_counts),
            "conflicts": len(self.conflicts),
            "anchor_changes": len(self.anchor_changes),
            "issues": {sev: sum(1 for i in self.issues if i.severity == sev) for sev in SEVERITIES},
            "issue_codes": dict(sorted(Counter(i.code for i in self.issues).items())),
            "graph": {"nodes": self.graph_counts["nodes"], "edges": self.graph_counts["edges"]},
            "applied": self.applied,
            "build_complete": self.build_complete,
            "ok": self.ok,
            "complete": self.complete,
        }

    def to_dict(self) -> dict:
        return {f.name: _plain(getattr(self, f.name)) for f in fields(self)}


@dataclass(frozen=True)
class SpatialResult:
    graph: MemoryGraph
    build: BuildReport
    objects: Optional[ObjectReport]  # None when identities were not resolved
    report: SpatialReport


def _plain(v):
    if hasattr(v, "__dataclass_fields__"):
        return {f.name: _plain(getattr(v, f.name)) for f in fields(v)}
    if isinstance(v, Mapping):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return v


def _freeze(d: dict) -> Mapping[str, Any]:
    return MappingProxyType(dict(d))


# ------------------------------------------------------------------ one session's location evidence
class _Evidence:
    """Read-only index of one session's location evidence. Never changes the graph."""

    def __init__(self, graph: MemoryGraph, session_id: str):
        self.graph = graph
        self.sid = session_id
        self.session = graph.get(SessionKey(session_id))
        self.basis = self.session.time_basis
        self.tracks: dict[TrackKey, TrackNode] = {}
        self.sightings: dict[TrackKey, list[SightingNode]] = defaultdict(list)
        self.claims: dict[TrackKey, list[LocationClaimNode]] = defaultdict(list)
        self.events: dict[TrackKey, list[EventNode]] = defaultdict(list)
        self.object_of: dict[TrackKey, ObjectKey] = {}
        self.objects: dict[ObjectKey, ObjectNode] = {}
        times = []
        for n in graph.nodes():
            k = n.key
            if k.session_id != session_id:
                continue
            if isinstance(n, TrackNode):
                self.tracks[k] = n
            elif isinstance(n, SightingNode):
                self.sightings[k.track].append(n)
                times.append(n.t)
            elif isinstance(n, LocationClaimNode):
                self.claims[k.track].append(n)
            elif isinstance(n, (EventNode, VlmAnswerNode)):
                times.append(n.t)
            elif isinstance(n, ObjectNode):
                self.objects[k] = n
        for e in graph.edges():
            if e.source.session_id != session_id:
                continue
            if e.type == "ABOUT":
                self.events[e.target].append(graph.get(e.source))
            elif e.type == "INSTANCE_OF":
                self.object_of[e.source] = e.target
        for table in (self.sightings, self.claims, self.events):
            for k in table:
                table[k].sort(key=lambda n: (n.t, str(n.key)))
        for g in self.session.coverage_gaps:
            times.extend(x for x in (g.start, g.end) if x is not None)
        self.end = max(times) if times else None
        self.malformed: dict[tuple[str, str], str] = {}  # (event msg_id, role) -> why
        self.reports: dict[TrackKey, list[LocationReport]] = {k: self._reports(k) for k in self.tracks}

    def _reports(self, k: TrackKey) -> list[LocationReport]:
        out = []
        for c in self.claims[k]:
            s = self.graph.get(SightingKey(self.sid, c.key.msg_id, k))
            out.append(LocationReport(c.t, str(k), "sighting", c.key.msg_id,
                                      location_kind(c.location_id, c.relation, c.basis, c.text), c.location_id,
                                      c.relation, c.basis, c.text, s.provenance, s.source_component, str(c.key)))
        for ev in self.events[k]:
            for role, source in EVENT_ROLES.items():
                raw = ev.meta.get(role)
                if raw is None:
                    continue
                loc = self._event_location(ev, role, raw)
                if loc is None:
                    continue
                out.append(LocationReport(ev.t, str(k), source, ev.key.msg_id,
                                          location_kind(loc.location_id, loc.relation, loc.basis, loc.text),
                                          loc.location_id, loc.relation, loc.basis, loc.text, "event",
                                          ev.meta.get("source_component"), str(ev.key), ev.event_type))
        return sorted(out, key=_report_order)

    def _event_location(self, ev: EventNode, role: str, raw) -> Optional[Location]:
        try:
            if not isinstance(raw, Mapping):
                raise TypeError(f"{role} is a {type(raw).__name__}, not a Location")
            return Location.model_validate(dict(raw))
        except (TypeError, ValidationError) as exc:
            self.malformed[(ev.key.msg_id, role)] = str(exc).splitlines()[0]
            return None

    def check_at(self, at):
        return self.end if at is None else _capture_time(self.basis, "at", at)

    def claimed(self, s: SightingNode) -> bool:
        return LocationClaimKey(self.sid, s.key.msg_id, s.key.track) in self.graph


def _report_order(r: LocationReport) -> tuple:
    return (r.t, _SOURCE_RANK[r.source], r.msg_id, r.instance)


def _latest_group(reports: list[LocationReport]) -> list[LocationReport]:
    """The reports at the latest capture time; an event's from_location there only if nothing else is."""
    t = reports[-1].t
    group = [r for r in reports if r.t == t]
    current = [r for r in group if r.source != "event_from"]
    return current or group


def _state(ev: _Evidence, key, members: tuple[TrackKey, ...], at) -> LocationState:
    reports = sorted((r for m in members for r in ev.reports[m] if r.t <= at), key=_report_order) \
        if at is not None else []
    unknown = sum(1 for m in members for s in ev.sightings[m] if at is not None and s.t <= at and not ev.claimed(s))
    unknown += sum(1 for r in reports if r.kind == "unknown")
    claims = [r for r in reports if r.kind != "unknown"]
    if not claims:
        return LocationState(str(key), at, "unknown", (), (), False, None, None, None, (), 0, None, 0, unknown)
    group = _latest_group(claims)
    t = group[0].t
    anchors = tuple(sorted({r.location_id for r in group if r.kind == "anchored"}))
    relation_differs = any(len({r.relation for r in group if r.kind == "anchored" and r.location_id == a}) > 1
                           for a in anchors)
    anchored = [r for r in claims if r.kind == "anchored" and r.source != "event_from"] or \
        [r for r in claims if r.kind == "anchored"]
    described = [r for r in claims if r.kind in ("described", "relation_only")]
    since = sum(1 for m in members for s in ev.sightings[m] if t < s.t <= at and s.state in SEEN_STATES)
    gone = [e for m in members for e in ev.events[m] if e.event_type == "object_disappeared" and t <= e.t <= at]
    gone.sort(key=lambda e: (e.t, e.key.msg_id))
    gaps = sum(1 for g in ev.session.coverage_gaps if t <= g.start <= at)
    reasons = []
    if since:
        reasons.append(f"detected {since} time(s) since {t} without a location")
    if gone:
        reasons.append(f"reported disappeared by {gone[0].key.msg_id} at {gone[0].t}")
    if gaps:
        reasons.append(f"{gaps} camera gap(s) since {t}: nothing was observed then")
    status = "conflicting" if len(anchors) > 1 else ("stale" if reasons else "latest")
    return LocationState(str(key), at, status, tuple(group), anchors, relation_differs,
                         anchored[-1] if anchored else None, described[-1] if described else None, at - t,
                         tuple(reasons), since, gone[0].key.msg_id if gone else None, gaps, unknown)


def _members(graph: MemoryGraph, key) -> tuple[TrackKey, ...]:
    if not isinstance(graph, MemoryGraph):
        raise TypeError(f"graph must be a MemoryGraph, got {type(graph).__name__}")
    if isinstance(key, TrackKey):
        graph.get(key)  # GraphError when unknown
        return (key,)
    if isinstance(key, ObjectKey):
        node = graph.get(key)
        if not isinstance(node, ObjectNode):
            raise GraphError(f"{key} is not a memory object")
        return node.members
    raise TypeError(f"key must be a TrackKey or an ObjectKey, got {type(key).__name__}")


def location_at(graph: MemoryGraph, key, at=None) -> LocationState:
    """Latest location evidence about a track instance or memory object at capture time `at` (session time
    basis; default: the session's last evidence time). See LOCATION_STATUSES."""
    members = _members(graph, key)
    ev = _Evidence(graph, key.session_id)
    return _state(ev, key, members, ev.check_at(at))


def location_history(graph: MemoryGraph, key) -> tuple[tuple[LocationReport, Optional[str]], ...]:
    """Every location claim (not 'unknown') about it, oldest first, each with the previous anchor when this
    claim names a different one (None otherwise). A different anchor is a different claim, not movement."""
    members = _members(graph, key)
    ev = _Evidence(graph, key.session_id)
    out, prev = [], None
    for r in sorted((r for m in members for r in ev.reports[m] if r.kind != "unknown"), key=_report_order):
        changed = None
        if r.kind == "anchored" and r.source != "event_from":
            if prev is not None and prev != r.location_id:
                changed = prev
            prev = r.location_id
        out.append((r, changed))
    return tuple(out)


# ------------------------------------------------------------------ spatial decisions (pure)
class _Planner:
    def __init__(self, ev: _Evidence, ambiguous: set[TrackKey]):
        self.ev = ev
        self.ambiguous = ambiguous
        self.issues: list[SpatialIssue] = []
        self.places: set[str] = set()
        self.claim_places: list[LocationClaimKey] = []
        self.event_places: set[tuple[str, str, str]] = set()  # (event msg_id, edge type, location_id)
        self.relations: list[tuple[SpatialRelationKey, list, dict]] = []
        self.conflicts: list[tuple[str, Any, tuple[str, ...]]] = []
        self.anchor_changes: list[tuple[str, Any, str, Any, str]] = []
        self.counts: Counter = Counter()

    def issue(self, code, subject, detail):
        self.issues.append(SpatialIssue(code, SPATIAL_ISSUE_CODES[code][0], self.ev.sid,
                                        None if subject is None else str(subject), detail))

    def run(self) -> None:
        ev = self.ev
        conflicted: set[tuple[TrackKey, Any]] = set()
        for k in sorted(ev.tracks):
            reports = ev.reports[k]
            for r in reports:
                self.counts[f"{r.source}:{r.kind}"] += 1
                if r.kind == "anchored":
                    self.places.add(r.location_id)
                    if r.source == "sighting":
                        self.claim_places.append(LocationClaimKey(ev.sid, r.msg_id, k))
                    else:
                        edge = "EVENT_FROM_PLACE" if r.source == "event_from" else "EVENT_TO_PLACE"
                        self.event_places.add((r.msg_id, edge, r.location_id))
            self.counts["sighting:unknown"] += sum(1 for s in ev.sightings[k] if not ev.claimed(s))
            position = [r for r in reports if r.kind == "anchored" and r.source != "event_from"]
            for t in sorted({r.t for r in position}):
                at_t = [r for r in position if r.t == t]
                ids = tuple(sorted({r.location_id for r in at_t}))
                if len(ids) > 1:
                    conflicted.add((k, t))
                    self.conflicts.append((str(k), t, ids))
                    self.issue("location_conflict", k, f"at {t}: {', '.join(ids)} ("
                               + ", ".join(f"{r.msg_id}:{r.location_id}" for r in at_t) + ")")
                for a in ids:
                    rels = sorted({r.relation for r in at_t if r.location_id == a})
                    if len(rels) > 1:
                        self.issue("relation_differs", k, f"at {t}: {a} with relations {rels}")
            prev = None
            for r in position:
                if prev is not None and r.t > prev.t and r.location_id != prev.location_id \
                        and (k, r.t) not in conflicted and (k, prev.t) not in conflicted:
                    self.anchor_changes.append((str(k), prev.t, prev.location_id, r.t, r.location_id))
                    how = f" ({r.event_type} {r.msg_id})" if r.source == "event_to" else ""
                    self.issue("anchor_changed", k, f"{prev.location_id} ({prev.msg_id} at {prev.t}) then "
                                                    f"{r.location_id} ({r.msg_id} at {r.t}){how}")
                prev = r
        for (msg, role), why in sorted(ev.malformed.items()):
            self.counts["event:malformed"] += 1
            self.issue("malformed_event_location", msg, f"{role}: {why}")
        self.co_visible()
        self.same_place(conflicted)

    def co_visible(self) -> None:
        frames: dict[Any, dict[TrackKey, list[SightingKey]]] = defaultdict(lambda: defaultdict(list))
        for k, sightings in self.ev.sightings.items():
            for s in sightings:
                if s.provenance == "observed" and s.state in SEEN_STATES:
                    frames[detector_frame(s)][k].append(s.key)
        pairs: dict[tuple[TrackKey, TrackKey], list[SightingKey]] = defaultdict(list)
        identity: dict[tuple[TrackKey, TrackKey], set[str]] = defaultdict(set)
        for frame in sorted(frames):
            tracks = frames[frame]
            for a, b in combinations(sorted(tracks), 2):
                pairs[(a, b)] += tracks[a] + tracks[b]
                identity[(a, b)].add(frame[1])
        for (a, b), evidence in sorted(pairs.items()):
            self.relations.append((SpatialRelationKey(self.ev.sid, "co_visible", a, b), evidence,
                                   self.caveats(a, b, {"frame_identity": tuple(sorted(identity[(a, b)]))})))

    def validity_end(self, k: TrackKey, t) -> Any:
        """Until when a claim about k made at t holds: the next location evidence about k, its reported
        disappearance, or the start of a camera gap, whichever comes first (inf if none)."""
        ends = [r.t for r in self.ev.reports[k] if r.t > t]
        ends += [e.t for e in self.ev.events[k] if e.event_type == "object_disappeared" and e.t >= t]
        ends += [g.start for g in self.ev.session.coverage_gaps if g.start >= t]
        return min(ends) if ends else math.inf

    def same_place(self, conflicted: set) -> None:
        by_place: dict[str, dict[TrackKey, list[LocationReport]]] = defaultdict(lambda: defaultdict(list))
        for k in sorted(self.ev.tracks):
            for r in self.ev.reports[k]:
                if r.source == "sighting" and r.kind == "anchored" and (k, r.t) not in conflicted:
                    by_place[r.location_id][k].append(r)
        for place in sorted(by_place):
            holders = by_place[place]
            for a, b in combinations(sorted(holders), 2):
                oa, ob = self.ev.object_of.get(a), self.ev.object_of.get(b)
                if oa is not None and oa == ob:
                    continue  # two instances of one memory object: not a relation between objects
                matched, same_time, apart = {}, False, []
                for ra in holders[a]:
                    for rb in holders[b]:
                        ea, eb = self.validity_end(a, ra.t), self.validity_end(b, rb.t)
                        if ra.t == rb.t or max(ra.t, rb.t) < min(ea, eb):
                            matched[LocationClaimKey(self.ev.sid, ra.msg_id, a)] = ra
                            matched[LocationClaimKey(self.ev.sid, rb.msg_id, b)] = rb
                            same_time = same_time or ra.t == rb.t
                            apart.append(abs(ra.t - rb.t))
                if not matched:
                    continue
                evidence = sorted(matched, key=lambda c: (_report_order(matched[c]), str(c)))
                matched = matched.values()
                detail = {"basis": "same_capture_time" if same_time else "overlapping_validity",
                          "claim_pairs": len(apart), "closest_claims_apart": min(apart),
                          "claim_bases": sorted({r.basis for r in matched}),
                          "relations": sorted({r.relation for r in matched})}
                self.relations.append((SpatialRelationKey(self.ev.sid, "same_place", a, b, place), evidence,
                                       self.caveats(a, b, detail)))

    def caveats(self, a: TrackKey, b: TrackKey, detail: dict) -> dict:
        amb = [str(k) for k in (a, b) if k in self.ambiguous]
        if amb:
            detail = dict(detail, identity_ambiguous=amb)
        return detail


# ------------------------------------------------------------------ public entry points
def resolve_spatial(result) -> SpatialResult:
    """Add the spatial layer (Stage 2.4) to a graph from build_graph() (BuildResult) or build_memory()
    (ObjectResult), in ONE graph transaction: if the graph refuses any part, all of it is rolled back and
    reported (spatial_layer_failure); nothing raises for bad data. The graph is changed in place (places,
    relations and their edges are only added). Same input -> identical result. Refuses (ValueError) a graph
    that already has places or spatial relations (a graph with no spatial evidence gains nothing either way)."""
    if isinstance(result, ObjectResult):
        graph, build, objects = result.graph, result.build, result.report
    elif isinstance(result, BuildResult):
        graph, build, objects = result.graph, result.report, None
    else:
        raise TypeError(f"resolve_spatial needs a BuildResult or ObjectResult, got {type(result).__name__}")
    if any(isinstance(n, (PlaceNode, SpatialRelationNode)) for n in graph.nodes()):
        raise ValueError("this graph already has a spatial layer; it is resolved once per build")
    ambiguous = {t.key for t in build.tracks if t.identity_ambiguous}
    sessions = tuple(s.session_id for s in build.sessions if SessionKey(s.session_id) in graph)
    planners = []
    for sid in sessions:
        ev = _Evidence(graph, sid)
        p = _Planner(ev, {k for k in ev.tracks if str(k) in ambiguous})
        p.run()
        planners.append(p)
    issues: list[SpatialIssue] = []
    if not build.complete:
        issues.append(SpatialIssue("build_incomplete", "warning", None, None, "build lost information: " + ", ".join(
            f"{c} x{n}" for c, n in build.incomplete_reasons.items())))
    applied = True
    try:
        with graph.transaction():
            for p in planners:
                sid = p.ev.sid
                for loc in sorted(p.places):
                    graph.add_place(sid, loc)
                for ck in sorted(p.claim_places):
                    graph.add_edge("AT_PLACE", ck, PlaceKey(sid, graph.get(ck).location_id))
                for msg, edge, loc in sorted(p.event_places):
                    graph.add_edge(edge, EventKey(sid, msg), PlaceKey(sid, loc))
                for key, evidence, detail in p.relations:
                    graph.add_spatial_relation(key, evidence, detail)
    except GraphError as exc:
        applied = False
        issues.append(SpatialIssue("spatial_layer_failure", "error", None, None, str(exc)))
    places, relations, conflicts, changes = [], [], [], []
    counts: Counter = Counter()
    if applied:
        for p in planners:
            issues += p.issues
            counts.update(p.counts)
            conflicts += p.conflicts
            changes += p.anchor_changes
            ev = _Evidence(graph, p.ev.sid)
            subject = {k: str(ev.object_of.get(k, k)) for k in ev.tracks}
            for place in graph.places_in(p.ev.sid):
                claims = [e.source for e in graph.edges_to(place.key, "AT_PLACE")]
                events = sorted({e.source.msg_id for t in ("EVENT_FROM_PLACE", "EVENT_TO_PLACE")
                                 for e in graph.edges_to(place.key, t)})
                places.append(PlaceRecord(str(place.key), p.ev.sid, place.key.location_id, len(claims),
                                          tuple(sorted({str(c.track) for c in claims})), tuple(events)))
            for rel in graph.spatial_relations_in(p.ev.sid):
                k = rel.key
                relations.append(RelationRecord(str(k), p.ev.sid, k.relation, rel.status, str(k.a), str(k.b),
                                                (subject[k.a], subject[k.b]), k.place or None, rel.first_t,
                                                rel.last_t, rel.support, rel.detail))
                if "identity_ambiguous" in rel.detail:
                    issues.append(SpatialIssue("relation_with_ambiguous_identity", "info", p.ev.sid, str(k),
                                               f"{', '.join(rel.detail['identity_ambiguous'])} may hold more than "
                                               "one physical object"))
    nodes = Counter(type(n).__name__ for n in graph.nodes())
    edges = Counter(e.type for e in graph.edges())
    graph_counts = MappingProxyType({"nodes": sum(nodes.values()), "edges": sum(edges.values()),
                                     "nodes_by_kind": MappingProxyType(dict(sorted(nodes.items()))),
                                     "edges_by_type": MappingProxyType(dict(sorted(edges.items())))})
    report = SpatialReport(sessions, tuple(places), tuple(relations), MappingProxyType(dict(sorted(counts.items()))),
                           tuple(conflicts), tuple(changes), tuple(issues), applied, build.complete, graph_counts)
    return SpatialResult(graph, build, objects, report)


def build_spatial_memory(result: IngestResult, config: Optional[GraphConfig] = None) -> SpatialResult:
    """build_graph() -> resolve_objects() -> resolve_spatial(): evidence, identities, spatial layer."""
    return resolve_spatial(build_memory(result, config))


def spatial_facts(graph: MemoryGraph, session_id: Optional[str] = None) -> tuple[SpatialFact, ...]:
    """Every location claim and spatial relation as a plain fact (sessions in id order, facts sorted).
    Relations are symmetric and listed once (subject = instance a). 'unknown' locations are not facts."""
    if not isinstance(graph, MemoryGraph):
        raise TypeError(f"graph must be a MemoryGraph, got {type(graph).__name__}")
    sids = sorted(n.key.session_id for n in graph.nodes() if isinstance(n.key, SessionKey)
                  and (session_id is None or n.key.session_id == session_id))
    out = []
    for sid in sids:
        ev = _Evidence(graph, sid)
        subject = {k: str(ev.object_of.get(k, k)) for k in ev.tracks}
        for k in sorted(ev.tracks):
            for r in ev.reports[k]:
                if r.kind == "unknown":
                    continue
                if r.source == "sighting":
                    predicate = {"anchored": "located_at", "described": "described_location",
                                 "relation_only": "location_relation"}[r.kind]
                else:
                    predicate = "event_from_location" if r.source == "event_from" else "event_to_location"
                out.append(SpatialFact(sid, subject[k], str(k), predicate,
                                       r.location_id if r.kind == "anchored" else None, r.relation, "claimed",
                                       r.t, r.t, r.provenance, r.basis, r.text, (r.evidence,)))
        for rel in graph.spatial_relations_in(sid):
            k = rel.key
            predicate = "co_visible_with" if k.relation == "co_visible" else "same_place_as"
            out.append(SpatialFact(sid, subject[k.a], str(k.a), predicate, subject[k.b], None, rel.status,
                                   rel.first_t, rel.last_t, "memory" if rel.status == "inferred" else "observed",
                                   k.place or None, None, (str(k),)))
    return tuple(out)


# ------------------------------------------------------------------ command line
def main(argv=None) -> int:
    """python -m memory.spatial runs/<session_id>/messages.jsonl [--relations]

    Prints the spatial report summary (JSON) on stdout; with --relations, one line per relation and place.
    Exit code: 0 complete and no errors; 1 an error (build, object or spatial layer refused);
    3 incomplete without errors (the build lost information); 2 usage error."""
    import json
    import sys

    from memory.ingest import ingest_file

    args = list(sys.argv[1:] if argv is None else argv)
    show = "--relations" in args
    paths = [x for x in args if x != "--relations"]
    if len(paths) != 1:
        print("usage: python -m memory.spatial <messages.jsonl> [--relations]", file=sys.stderr)
        return 2
    res = build_spatial_memory(ingest_file(paths[0]))
    report = res.report
    print(json.dumps({"build": {"ok": res.build.ok, "complete": res.build.complete},
                      "objects": {"ok": res.objects.ok, "complete": res.objects.complete},
                      "spatial": report.summary()}, indent=2))
    if show:
        for pl in report.places:
            print(f"PLACE {pl.key} claims={pl.claims} instances={','.join(pl.instances)}")
        for r in report.relations:
            print(f"{r.relation:11} {r.subjects[0]} ~ {r.subjects[1]} {r.status} support={r.support} "
                  f"{r.first_t}..{r.last_t}" + (f" @{r.place}" if r.place else "")
                  + (f" {dict(r.detail)}" if r.detail else ""))
    if not (res.build.ok and res.objects.ok and report.ok):
        return 1
    return 0 if report.complete and res.objects.complete else 3


if __name__ == "__main__":
    raise SystemExit(main())
