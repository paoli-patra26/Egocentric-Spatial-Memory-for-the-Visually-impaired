"""Stage 2.3: memory-level object identity and temporal views over a built graph.

A track instance (TrackKey: session, tracker track_id, instance) is the tracker's TEMPORARY identity: a
tracker can lose an object and give it a new number, or reuse a number for something else. resolve_objects()
adds the MEMORY-level identity on top of a graph from memory/build_graph.py: one ObjectNode per physical
object the evidence supports, with an INSTANCE_OF edge from each of its track instances. Nothing in the
build is changed or removed; the object layer only adds nodes and edges, in one graph transaction.

Identity rules (per session; when in doubt, keep apart and say why)
- Every track instance belongs to exactly one memory object. By default that object is the instance alone
  (basis "single_instance").
- Instances are merged into one object (basis "perception_object_id") only when perception gave them the
  same candidate object_id AND nothing contradicts it: no holder of that object_id carries another
  object_id, none is identity-ambiguous (track_identity_ambiguous in the build), each was detected, their
  detection windows do not overlap (one object is never two simultaneous track instances), and they have
  the same, known label. If anything contradicts, nothing is merged for that object_id: each pair of
  holders gets a POSSIBLY_SAME_AS link with the reasons for and against (merge_blocked).
- Other hints never merge. They add POSSIBLY_SAME_AS links, which are hypotheses with reasons, not
  identities:
    * a track_id reused after its previous instance was closed (#k -> #k+1): a tracker number is not an
      identity, so this is only a link;
    * the same known location anchor (location_id other than "unknown") as the last location of one
      instance and the first location of a later one, with the same label and no time overlap.
  A matching class is never a reason on its own; it only supports another reason.
- Sessions are never linked: their clocks are independent and the graph forbids cross-session edges. An
  object_id seen in several sessions is reported (ObjectReport.cross_session), not merged.

Temporal views (read-only; capture times only, so the arrival order of messages does not matter)
- object_state(graph, key, at): the object as of capture time `at` (default: the session's last evidence
  time): presence (PRESENCES), the member instance in effect, last detection, time since it, camera gaps,
  the disappearance report and the latest location claim, all from evidence dated at or before `at`.
- object_history(graph, key): the object's dated evidence, oldest first (detections, class changes, VLM
  sightings, location claims, events, status changes, camera gaps). Nothing is ever overwritten: state at
  any time is derived from this evidence.

Not here: live / incremental updates, visual re-identification, similarity scores (GraphConfig stays
unused), identity across sessions, retrieval, answers.

Never imports torch, sqlite3, perception or the old prototype modules; no file I/O except the command line.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, fields
from itertools import combinations
from types import MappingProxyType
from typing import Any, Mapping, Optional

from memory.build_graph import BuildReport, BuildResult, build_graph
from memory.graph import (
    SEEN_STATES, EventNode, GraphConfig, GraphError, LocationClaimNode, MemoryGraph, ObjectKey, ObjectNode,
    SessionKey, SightingNode, TrackKey, TrackNode, VlmAnswerNode, _capture_time,
)
from memory.ingest import IngestResult

# presence of an object at a time `at` (see object_state)
PRESENCES = (
    "not_yet_seen",  # no member detected at or before `at`
    "visible",  # detected in the latest detector frame at or before `at`
    "unobserved",  # not reported gone, but later detector frames do not show it (or report it lost)
    "unobserved_camera_gap",  # `at` is inside a camera coverage gap: nothing could be observed
    "reported_disappeared",  # perception's object_disappeared closed the member (not proof of removal)
    "possibly_carried",  # the same, with track_end carried_out_of_view
)
_GONE = MappingProxyType({"not_currently_visible": "reported_disappeared", "possibly_carried": "possibly_carried"})
SEVERITIES = ("info", "warning", "error")
LINK_RULES = ("shared_object_id", "track_id_reuse", "same_location_anchor")
_VOTE_SCALE = 10 ** 9  # the graph's class-vote precision

# code -> (severity, meaning)
OBJECT_ISSUE_CODES = MappingProxyType({
    "objects_merged": ("info", "track instances merged into one memory object: perception gave them the same "
                               "object_id and no evidence contradicts it"),
    "merge_blocked": ("warning", "track instances share a perception object_id, but other evidence contradicts "
                                 "one object; kept apart and linked POSSIBLY_SAME_AS with the reasons"),
    "several_object_ids": ("warning", "a track instance carried more than one perception object_id; it is never "
                                      "merged"),
    "possible_same_object": ("info", "two memory objects may be one physical object; linked POSSIBLY_SAME_AS "
                                     "(a hypothesis with reasons, not a merge)"),
    "identity_ambiguous_object": ("warning", "the object rests on a track instance that may hold more than one "
                                             "physical object (track_identity_ambiguous); it is never merged"),
    "object_id_in_several_sessions": ("info", "the same perception object_id appears in several sessions; "
                                              "sessions are never linked (independent clocks)"),
    "build_incomplete": ("warning", "the graph build lost information, so identities rest on incomplete "
                                    "evidence"),
    "object_layer_failure": ("error", "the graph refused the object layer; every object change was rolled back"),
})


# ------------------------------------------------------------------ records
@dataclass(frozen=True)
class ObjectIssue:
    code: str  # a key of OBJECT_ISSUE_CODES
    severity: str
    session_id: Optional[str]
    subject: Optional[str]  # the object, track instance or object_id concerned
    detail: str


@dataclass(frozen=True)
class IdentityLink:
    """A POSSIBLY_SAME_AS hypothesis between two track instances of different memory objects."""
    session_id: str
    a: str  # track instance (the smaller key)
    b: str
    objects: tuple[str, str]  # the memory objects of a and b
    rules: tuple[str, ...]  # LINK_RULES that proposed it
    reasons_for: tuple[str, ...]
    reasons_against: tuple[str, ...]


@dataclass(frozen=True)
class ObjectState:
    """An object as of capture time `at`, from evidence dated at or before `at` only."""
    key: str
    at: Any
    presence: str  # one of PRESENCES
    instance: Optional[str]  # the member track instance in effect at `at`
    label: Optional[str]  # its class-vote winner over detections up to `at`
    last_seen: Any  # latest detection (visible / held / occluded) at or before `at`
    since_last_seen: Any  # at - last_seen
    in_camera_gap: bool  # `at` lies inside a coverage gap
    camera_gap_since_last_seen: bool  # a coverage gap overlaps (last_seen, at]: something may have been missed
    disappearance: Optional[Mapping[str, Any]]  # the report that closed the member, if dated at or before `at`
    location: Optional[Mapping[str, Any]]  # latest location claim at or before `at`


@dataclass(frozen=True)
class HistoryEntry:
    t: Any  # capture time
    kind: str  # one of HISTORY_KINDS
    instance: Optional[str]
    msg_id: Optional[str]
    detail: Mapping[str, Any]


HISTORY_KINDS = ("camera_gap", "detected_first", "class_change", "detector_state", "vlm_sighting",
                 "location_claim", "event", "status", "detected_last")
_KIND_RANK = {k: i for i, k in enumerate(HISTORY_KINDS)}


@dataclass(frozen=True)
class ObjectRecord:
    key: str
    session_id: str
    basis: str  # single_instance / perception_object_id
    members: tuple[str, ...]  # chronological; members[0] is the founder the key is named after
    object_ids: tuple[str, ...]  # perception's candidate ids seen on the members
    label: Optional[str]  # the latest member's label
    labels: tuple[Optional[str], ...]  # each member's label, in member order
    first_seen: Any
    last_seen: Any
    identity_ambiguous: bool
    possibly_same_as: tuple[str, ...]  # other objects linked by POSSIBLY_SAME_AS
    end_state: ObjectState  # object_state at the session's last evidence time


@dataclass(frozen=True)
class ObjectReport:
    sessions: tuple[str, ...]  # sessions with a graph (supported sessions)
    objects: tuple[ObjectRecord, ...]
    links: tuple[IdentityLink, ...]
    cross_session: tuple[tuple[str, tuple[str, ...]], ...]  # (object_id, objects in several sessions)
    issues: tuple[ObjectIssue, ...]
    applied: bool  # the object layer is in the graph
    build_complete: bool  # the build lost nothing (BuildReport.complete)
    graph_counts: Mapping[str, Any]

    @property
    def ok(self) -> bool:
        """No error: the graph accepted the object layer."""
        return not any(i.severity == "error" for i in self.issues)

    @property
    def complete(self) -> bool:
        """Every built track instance has a memory object, and the build itself was complete."""
        return self.applied and self.build_complete

    @property
    def merged_objects(self) -> list[ObjectRecord]:
        return [o for o in self.objects if len(o.members) > 1]

    @property
    def ambiguous_objects(self) -> list[ObjectRecord]:
        return [o for o in self.objects if o.identity_ambiguous]

    def summary(self) -> dict:
        return {
            "sessions": len(self.sessions),
            "objects": len(self.objects),
            "track_instances": sum(len(o.members) for o in self.objects),
            "by_basis": dict(sorted(Counter(o.basis for o in self.objects).items())),
            "merged_objects": len(self.merged_objects),
            "identity_ambiguous_objects": len(self.ambiguous_objects),
            "possibly_same_as_links": len(self.links),
            "links_by_rule": dict(sorted(Counter(r for li in self.links for r in li.rules).items())),
            "cross_session_object_ids": len(self.cross_session),
            "presence_at_end": dict(sorted(Counter(o.end_state.presence for o in self.objects).items())),
            "issues": {sev: sum(1 for i in self.issues if i.severity == sev) for sev in SEVERITIES},
            "issue_codes": dict(sorted(Counter(i.code for i in self.issues).items())),
            "graph": {"nodes": self.graph_counts["nodes"], "edges": self.graph_counts["edges"]},
            "applied": self.applied,
            "build_complete": self.build_complete,
            "ok": self.ok,
            "complete": self.complete,
        }

    def to_dict(self) -> dict:
        """Deterministic plain-data export."""
        return {f.name: _plain(getattr(self, f.name)) for f in fields(self)}


@dataclass(frozen=True)
class ObjectResult:
    graph: MemoryGraph  # the built graph, now with the object layer (if applied)
    build: BuildReport  # unchanged: it describes build_graph's output
    report: ObjectReport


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


# ------------------------------------------------------------------ one session's evidence, indexed
class _View:
    """Read-only index of one session's evidence. Built once per use; never changes the graph."""

    def __init__(self, graph: MemoryGraph, session_id: str):
        self.graph = graph
        self.sid = session_id
        self.session = graph.get(SessionKey(session_id))
        self.basis = self.session.time_basis
        self.tracks: dict[TrackKey, TrackNode] = {}
        self.sightings: dict[TrackKey, list[SightingNode]] = defaultdict(list)
        self.claims: dict[TrackKey, list[LocationClaimNode]] = defaultdict(list)
        self.events: dict[TrackKey, list[EventNode]] = defaultdict(list)
        self.objects: dict[ObjectKey, ObjectNode] = {}
        frames, times = set(), []
        for n in graph.nodes():
            k = n.key
            if k.session_id != session_id:
                continue
            if isinstance(n, TrackNode):
                self.tracks[k] = n
            elif isinstance(n, SightingNode):
                self.sightings[k.track].append(n)
                times.append(n.t)
                if n.provenance == "observed":
                    frames.add(n.t)
            elif isinstance(n, LocationClaimNode):
                self.claims[k.track].append(n)
                times.append(n.t)
            elif isinstance(n, (EventNode, VlmAnswerNode)):
                times.append(n.t)
            elif isinstance(n, ObjectNode):
                self.objects[k] = n
        for e in graph.edges():
            if e.type == "ABOUT" and e.source.session_id == session_id:
                self.events[e.target].append(graph.get(e.source))
        for lst in (self.sightings, self.claims, self.events):
            for k in lst:
                lst[k].sort(key=lambda n: (n.t, str(n.key)))
        self.frames = sorted(frames)  # capture times of detector frames that reported anything
        for g in self.session.coverage_gaps:
            times.extend(x for x in (g.start, g.end) if x is not None)
        self.end = max(times) if times else None  # the session's last evidence time

    # ---- per instance
    def chrono(self, k: TrackKey) -> tuple:
        n = self.tracks[k]
        return (n.first_seen is None, n.first_seen if n.first_seen is not None else 0, k.track_id, k.instance)

    def detections(self, k: TrackKey, at=None) -> list[SightingNode]:
        return [s for s in self.sightings[k] if s.provenance == "observed" and s.state in SEEN_STATES
                and (at is None or s.t <= at)]

    def object_ids(self, k: TrackKey) -> list[str]:
        return sorted({s.meta["object_id"] for s in self.sightings[k] if "object_id" in s.meta})

    def closing(self, k: TrackKey) -> Optional[dict]:
        """The disappearance report that closed instance k (None while it is open)."""
        node = self.tracks[k]
        if not node.closed:
            return None
        causes = {c.cause_msg_id: c for c in node.status_history if c.status != "visible" and c.cause_msg_id}
        for ev in self.events[k]:
            if ev.event_type == "object_disappeared" and ev.key.msg_id in causes:
                c = causes[ev.key.msg_id]
                track_end = ev.evidence.get("track_end")
                return {"event": ev.key.msg_id, "t": c.t, "decided_at": ev.decided_at, "status": c.status,
                        "track_end": track_end if isinstance(track_end, str) else None}
        last = node.status_history[-1] if node.status_history else None  # closed without an event (graph API)
        if last is None or last.status == "visible":
            return {"event": None, "t": node.last_seen, "decided_at": None, "status": "not_currently_visible",
                    "track_end": None}
        return {"event": last.cause_msg_id, "t": last.t, "decided_at": None, "status": last.status,
                "track_end": None}

    def location(self, k: TrackKey, first: bool) -> Optional[LocationClaimNode]:
        claims = self.claims[k]
        return (claims[0] if first else claims[-1]) if claims else None

    # ---- time helpers
    def check_at(self, at):
        if at is None:
            return self.end
        return _capture_time(self.basis, "at", at)

    def in_gap(self, at) -> bool:
        for g in self.session.coverage_gaps:
            if g.start <= at and (g.end is None or at < g.end or g.start == g.end == at):
                return True
        return False

    def gap_between(self, after, until) -> bool:
        """A coverage gap overlaps (after, until]."""
        return any(g.start <= until and (g.end is None or g.end > after) for g in self.session.coverage_gaps)

    # ---- views
    def state(self, key: ObjectKey, at) -> ObjectState:
        obj = self.objects[key]
        started = [k for k in obj.members if self.tracks[k].first_seen is not None
                   and self.tracks[k].first_seen <= at] if at is not None else []
        if not started:
            return ObjectState(str(key), at, "not_yet_seen", None, None, None, None,
                               at is not None and self.in_gap(at), False, None, None)
        cur = started[-1]
        dets = self.detections(cur, at)
        last_seen = dets[-1].t
        units = Counter()
        for s in dets:
            if s.confidence_value is not None and s.confidence_value > 0:
                units[s.cls] += round(s.confidence_value * _VOTE_SCALE)
        label = sorted(units.items(), key=lambda cu: (-cu[1], cu[0]))[0][0] if units else None
        claims = [c for m in obj.members for c in self.claims[m] if c.t <= at]
        loc = None
        if claims:
            c = max(claims, key=lambda c: (c.t, str(c.key)))
            loc = _freeze({"t": c.t, "instance": str(c.key.track), "msg_id": c.key.msg_id,
                           "location_id": c.location_id, "relation": c.relation, "basis": c.basis, "text": c.text})
        closing = self.closing(cur)
        gone = closing is not None and closing["t"] is not None and closing["t"] <= at
        in_gap = self.in_gap(at)
        if gone:
            presence = _GONE.get(closing["status"], "reported_disappeared")
        elif in_gap:
            presence = "unobserved_camera_gap"
        else:
            frame = max(f for f in self.frames if f <= at)  # exists: cur was detected at or before `at`
            here = [s for s in self.sightings[cur] if s.provenance == "observed" and s.t == frame]
            presence = "visible" if any(s.state in SEEN_STATES for s in here) else "unobserved"
        return ObjectState(str(key), at, presence, str(cur), label, last_seen, at - last_seen, in_gap,
                           self.gap_between(last_seen, at), _freeze(closing) if gone else None, loc)

    def history(self, key: ObjectKey) -> tuple[HistoryEntry, ...]:
        obj = self.objects[key]
        out = []

        def add(t, kind, inst, msg_id, **detail):
            out.append(HistoryEntry(t, kind, None if inst is None else str(inst), msg_id, _freeze(detail)))

        for m in obj.members:
            dets = self.detections(m)
            if dets:
                add(dets[0].t, "detected_first", m, dets[0].key.msg_id, cls=dets[0].cls)
                prev = dets[0].cls
                for s in dets[1:]:
                    if s.cls != prev:
                        add(s.t, "class_change", m, s.key.msg_id, cls=s.cls, previous=prev)
                        prev = s.cls
                add(dets[-1].t, "detected_last", m, dets[-1].key.msg_id, cls=dets[-1].cls, detections=len(dets))
            for s in self.sightings[m]:
                if s.provenance == "observed" and s.state not in SEEN_STATES:
                    add(s.t, "detector_state", m, s.key.msg_id, state=s.state, cls=s.cls)
                elif s.provenance == "vlm_interpreted":
                    add(s.t, "vlm_sighting", m, s.key.msg_id, cls=s.cls, state=s.state, description=s.description)
            for c in self.claims[m]:
                add(c.t, "location_claim", m, c.key.msg_id, location_id=c.location_id, relation=c.relation,
                    basis=c.basis, text=c.text)
            for ev in self.events[m]:
                add(ev.t, "event", m, ev.key.msg_id, event_type=ev.event_type, decided_at=ev.decided_at,
                    track_end=ev.evidence.get("track_end"))
            for c in self.tracks[m].status_history:
                add(c.t, "status", m, c.cause_msg_id, status=c.status)
        start = min((e.t for e in out), default=None)
        for g in self.session.coverage_gaps:
            if start is not None and (g.end is None or g.end >= start):
                add(g.start, "camera_gap", None, g.cause_msg_id, end=g.end)
        return tuple(sorted(out, key=lambda e: (e.t, _KIND_RANK[e.kind], e.instance or "", e.msg_id or "")))


def _view_for(graph: MemoryGraph, key) -> _View:
    if not isinstance(graph, MemoryGraph):
        raise TypeError(f"graph must be a MemoryGraph, got {type(graph).__name__}")
    if not isinstance(key, ObjectKey):
        raise TypeError(f"key must be an ObjectKey, got {type(key).__name__}")
    if not isinstance(graph.get(key), ObjectNode):  # raises GraphError for an unknown key
        raise GraphError(f"{key} is not a memory object")
    return _View(graph, key.session_id)


def object_state(graph: MemoryGraph, key: ObjectKey, at=None) -> ObjectState:
    """The object as of capture time `at` (in the session's time basis; default: the session's last evidence
    time), from evidence dated at or before `at` only. A disappearance counts from its capture time even if
    perception decided it later (decided_at is kept in `disappearance`). See PRESENCES."""
    view = _view_for(graph, key)
    return view.state(key, view.check_at(at))


def object_history(graph: MemoryGraph, key: ObjectKey) -> tuple[HistoryEntry, ...]:
    """The object's dated evidence, oldest first (equal times: HISTORY_KINDS order, then instance, msg_id)."""
    return _view_for(graph, key).history(key)


# ------------------------------------------------------------------ identity decisions
class _Decider:
    """Decides one session's objects and links from its evidence. Pure: changes nothing."""

    def __init__(self, view: _View, ambiguous: set[TrackKey]):
        self.v = view
        self.ambiguous = ambiguous
        self.insts = sorted(view.tracks, key=view.chrono)
        self.ids = {k: view.object_ids(k) for k in self.insts}
        self.issues: list[ObjectIssue] = []
        self.merges: list[tuple[str, list[TrackKey], dict]] = []
        self.links: dict[tuple[TrackKey, TrackKey], dict] = {}
        self.object_of: dict[TrackKey, TrackKey] = {}  # instance -> founder

    def issue(self, code: str, subject, detail: str) -> None:
        self.issues.append(ObjectIssue(code, OBJECT_ISSUE_CODES[code][0], self.v.sid,
                                       None if subject is None else str(subject), detail))

    def label(self, k: TrackKey) -> Optional[str]:
        return self.v.tracks[k].label

    def pair_problems(self, a: TrackKey, b: TrackKey) -> list[str]:
        out = []
        for k in (a, b):
            if len(self.ids[k]) > 1:
                out.append(f"{k} carries several object_ids {self.ids[k]}")
            if k in self.ambiguous:
                out.append(f"{k} is identity-ambiguous")
            if self.v.tracks[k].first_seen is None:
                out.append(f"{k} was never detected")
            elif self.label(k) is None:
                out.append(f"{k} has no class label")
        na, nb = self.v.tracks[a], self.v.tracks[b]
        if na.first_seen is not None and nb.first_seen is not None \
                and not (na.last_seen < nb.first_seen or nb.last_seen < na.first_seen):
            out.append(f"{a} ({na.first_seen}..{na.last_seen}) and {b} ({nb.first_seen}..{nb.last_seen}) were "
                       "tracked at the same time")
        la, lb = self.label(a), self.label(b)
        if la is not None and lb is not None and la != lb:
            out.append(f"labels differ: {la!r} vs {lb!r}")
        return out

    def run(self) -> None:
        for k in self.insts:
            if len(self.ids[k]) > 1:
                self.issue("several_object_ids", k, f"{k} carried object_ids {self.ids[k]}; it is never merged")
        holders: dict[str, list[TrackKey]] = defaultdict(list)
        for k in self.insts:
            for x in self.ids[k]:
                holders[x].append(k)
        blocked = []
        for x in sorted(holders):
            hs = holders[x]
            if len(hs) < 2:
                continue
            problems = []
            for a, b in combinations(hs, 2):
                problems += [p for p in self.pair_problems(a, b) if p not in problems]
            if problems:
                self.issue("merge_blocked", x, f"object_id {x!r} on {', '.join(map(str, hs))}: "
                                               + "; ".join(problems))
                blocked.append((x, hs))
                continue
            label = self.label(hs[0])
            evidence = {"rule": "perception_object_id", "object_id": x, "label": label,
                        "checks": ["each holder carries only this object_id", "no holder is identity-ambiguous",
                                   "every holder was detected", "detection windows do not overlap",
                                   f"all labelled {label!r}"],
                        "sightings_with_object_id": {str(k): sum(1 for s in self.v.sightings[k]
                                                                 if s.meta.get("object_id") == x) for k in hs}}
            self.merges.append((x, hs, evidence))
            for k in hs:
                self.object_of[k] = hs[0]
            self.issue("objects_merged", ObjectKey(hs[0].session_id, hs[0].track_id, hs[0].instance),
                       f"object_id {x!r}: {', '.join(map(str, hs))} are one object ({label})")
        for k in self.insts:
            self.object_of.setdefault(k, k)
        # links: a blocked shared object_id, a track_id reused after a close, the same location anchor
        for x, hs in blocked:
            for a, b in combinations(hs, 2):
                self.link(a, b, "shared_object_id", [f"same perception object_id {x!r}"],
                          self.pair_problems(a, b) or ["another holder of this object_id contradicts it"])
        by_tid: dict[int, list[TrackKey]] = defaultdict(list)
        for k in sorted(self.insts):
            by_tid[k.track_id].append(k)
        for tid, ks in sorted(by_tid.items()):
            for prev, nxt in zip(ks, ks[1:]):
                if not self.v.tracks[prev].closed:
                    continue
                pro, con = [f"track_id {tid} reused after {prev} was closed"], []
                la, lb = self.label(prev), self.label(nxt)
                if la is not None and la == lb:
                    pro.append(f"same label {la!r}")
                elif la is not None and lb is not None:
                    con.append(f"labels differ: {la!r} vs {lb!r}")
                con += [f"{k} is identity-ambiguous" for k in (prev, nxt) if k in self.ambiguous]
                self.link(prev, nxt, "track_id_reuse", pro, con)
        for b in self.insts:
            start = self.v.location(b, first=True)
            nb = self.v.tracks[b]
            if start is None or start.location_id == "unknown" or nb.first_seen is None or self.label(b) is None:
                continue
            cands = []
            for a in self.insts:
                na, end = self.v.tracks[a], self.v.location(a, first=False)
                if a != b and end is not None and end.location_id == start.location_id \
                        and self.label(a) == self.label(b) and na.last_seen is not None \
                        and na.last_seen < nb.first_seen:
                    cands.append(a)
            if cands:
                a = max(cands, key=lambda k: (self.v.tracks[k].last_seen, k.track_id, k.instance))
                self.link(a, b, "same_location_anchor",
                          [f"{a} was last located at {start.location_id!r} and {b} first located there",
                           f"same label {self.label(b)!r}",
                           f"{a} was last seen ({self.v.tracks[a].last_seen}) before {b} was first seen "
                           f"({nb.first_seen})"],
                          [f"{k} is identity-ambiguous" for k in (a, b) if k in self.ambiguous])

    def link(self, a: TrackKey, b: TrackKey, rule: str, pro: list[str], con: list[str]) -> None:
        if self.object_of[a] == self.object_of[b]:
            return  # already one object
        a, b = sorted((a, b))
        rec = self.links.setdefault((a, b), {"rules": [], "for": [], "against": []})
        for name, items in (("rules", [rule]), ("for", pro), ("against", con)):
            rec[name] += [x for x in items if x not in rec[name]]


# ------------------------------------------------------------------ public entry points
def resolve_objects(built: BuildResult) -> ObjectResult:
    """Add the memory-object layer (Stage 2.3) to a graph from build_graph(), in ONE graph transaction: if the
    graph refuses any part, all of it is rolled back and reported (object_layer_failure); nothing raises for
    bad data. The graph is changed in place (objects and links are only added); built.report is unchanged.
    Same input -> identical result. Refuses (ValueError) a graph that already has memory objects."""
    if not isinstance(built, BuildResult):
        raise TypeError(f"resolve_objects needs a BuildResult, got {type(built).__name__}")
    graph, build = built.graph, built.report
    if any(isinstance(n, ObjectNode) for n in graph.nodes()):
        raise ValueError("this graph already has memory objects; identities are resolved once per build")
    ambiguous = {t.key for t in build.tracks if t.identity_ambiguous}
    sessions = tuple(s.session_id for s in build.sessions if SessionKey(s.session_id) in graph)
    deciders = []
    for sid in sessions:
        view = _View(graph, sid)
        d = _Decider(view, {k for k in view.tracks if str(k) in ambiguous})
        d.run()
        deciders.append(d)
    issues: list[ObjectIssue] = []
    if not build.complete:
        issues.append(ObjectIssue("build_incomplete", OBJECT_ISSUE_CODES["build_incomplete"][0], None, None,
                                  "build lost information: " + ", ".join(f"{c} x{n}" for c, n in
                                                                         build.incomplete_reasons.items())))
    applied = True
    try:
        with graph.transaction():
            for d in deciders:
                for x, hs, evidence in d.merges:
                    graph.add_object(hs, "perception_object_id", [x], evidence)
                merged = {k for _, hs, _ in d.merges for k in hs}
                for k in d.insts:
                    if k not in merged:
                        graph.add_object([k], "single_instance", d.ids[k],
                                         {"rule": "single_instance", "identity_ambiguous": k in d.ambiguous})
                for (a, b), rec in sorted(d.links.items()):
                    graph.add_edge("POSSIBLY_SAME_AS", a, b, {"rules": rec["rules"], "reasons_for": rec["for"],
                                                              "reasons_against": rec["against"]})
    except GraphError as exc:
        applied = False
        issues.append(ObjectIssue("object_layer_failure", OBJECT_ISSUE_CODES["object_layer_failure"][0], None,
                                  None, str(exc)))
    objects, links = [], []
    if applied:
        for d in deciders:
            issues += d.issues
            view = _View(graph, d.v.sid)
            linked: dict[ObjectKey, set[ObjectKey]] = defaultdict(set)
            for (a, b), rec in sorted(d.links.items()):
                oa, ob = graph.object_of(a).key, graph.object_of(b).key
                linked[oa].add(ob)
                linked[ob].add(oa)
                links.append(IdentityLink(d.v.sid, str(a), str(b), (str(oa), str(ob)), tuple(rec["rules"]),
                                          tuple(rec["for"]), tuple(rec["against"])))
                issues.append(ObjectIssue("possible_same_object", "info", d.v.sid, f"{oa} ~ {ob}",
                                          f"{a} ~ {b} ({', '.join(rec['rules'])}); for: {'; '.join(rec['for'])}"
                                          + (f"; against: {'; '.join(rec['against'])}" if rec["against"] else "")))
            for key, obj in sorted(view.objects.items()):
                nodes = [view.tracks[m] for m in obj.members]
                amb = any(m in d.ambiguous for m in obj.members)
                if amb:
                    which = ", ".join(str(m) for m in obj.members if m in d.ambiguous)
                    issues.append(ObjectIssue("identity_ambiguous_object", "warning", d.v.sid, str(key),
                                              f"{key} rests on {which}, which may hold more than one physical "
                                              "object"))
                seen = [n for n in nodes if n.first_seen is not None]
                objects.append(ObjectRecord(
                    str(key), d.v.sid, obj.basis, tuple(str(m) for m in obj.members), obj.object_ids,
                    nodes[-1].label, tuple(n.label for n in nodes),
                    min((n.first_seen for n in seen), default=None), max((n.last_seen for n in seen), default=None),
                    amb, tuple(sorted(str(o) for o in linked[key])), view.state(key, view.end)))
    cross = []
    if applied:
        by_id: dict[str, set[str]] = defaultdict(set)
        for o in objects:
            for x in o.object_ids:
                by_id[x].add(o.session_id)
        for x in sorted(by_id):
            if len(by_id[x]) > 1:
                keys = tuple(sorted(o.key for o in objects if x in o.object_ids))
                cross.append((x, keys))
                issues.append(ObjectIssue("object_id_in_several_sessions", "info", None, x,
                                          f"object_id {x!r} in sessions {sorted(by_id[x])}: {', '.join(keys)}"))
    nodes = Counter(type(n).__name__ for n in graph.nodes())
    edges = Counter(e.type for e in graph.edges())
    counts = MappingProxyType({"nodes": sum(nodes.values()), "edges": sum(edges.values()),
                               "nodes_by_kind": MappingProxyType(dict(sorted(nodes.items()))),
                               "edges_by_type": MappingProxyType(dict(sorted(edges.items())))})
    report = ObjectReport(sessions, tuple(objects), tuple(links), tuple(cross), tuple(issues), applied,
                          build.complete, counts)
    return ObjectResult(graph, build, report)


def build_memory(result: IngestResult, config: Optional[GraphConfig] = None) -> ObjectResult:
    """build_graph() followed by resolve_objects(): evidence graph plus memory-object layer."""
    return resolve_objects(build_graph(result, config))


# ------------------------------------------------------------------ command line
def main(argv=None) -> int:
    """python -m memory.objects runs/<session_id>/messages.jsonl [--objects]

    Prints the object report summary (JSON) on stdout; with --objects, one line per object and per link.
    Exit code: 0 complete and no errors; 1 an error (the build or the object layer was refused);
    3 incomplete without errors (the build lost information); 2 usage error."""
    import json
    import sys

    from memory.ingest import ingest_file

    args = list(sys.argv[1:] if argv is None else argv)
    show = "--objects" in args
    paths = [x for x in args if x != "--objects"]
    if len(paths) != 1:
        print("usage: python -m memory.objects <messages.jsonl> [--objects]", file=sys.stderr)
        return 2
    res = build_memory(ingest_file(paths[0]))
    report = res.report
    print(json.dumps({"build": {"ok": res.build.ok, "complete": res.build.complete},
                      "objects": report.summary()}, indent=2))
    if show:
        for o in report.objects:
            s = o.end_state
            print(f"{o.key:45} {o.basis:21} {str(o.label):12} members={len(o.members)} "
                  f"{s.presence:22} last_seen={o.last_seen}"
                  + (" AMBIGUOUS" if o.identity_ambiguous else "")
                  + (f" possibly_same_as={','.join(o.possibly_same_as)}" if o.possibly_same_as else ""))
        for li in report.links:
            print(f"LINK {li.a} ~ {li.b} {','.join(li.rules)}: for {li.reasons_for}; against {li.reasons_against}")
    if not (res.build.ok and report.ok):
        return 1
    return 0 if report.complete else 3


if __name__ == "__main__":
    raise SystemExit(main())
