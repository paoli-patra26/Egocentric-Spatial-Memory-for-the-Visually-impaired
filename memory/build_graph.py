"""Stage 2.2: build the in-memory graph from an ingestion result (batch construction).

    messages.jsonl -> memory.ingest -> IngestResult -> build_graph() -> MemoryGraph + BuildReport

    from memory.ingest import ingest_file
    from memory.build_graph import build_graph
    result = build_graph(ingest_file("runs/<session_id>/messages.jsonl"))
    result.graph          # memory.graph.MemoryGraph
    result.report.summary()

What it does
- Builds every session that ingestion gave a graph time basis ("video_t_s" or "t_capture_mono_ns"). A
  session without one (wall_time_only / mixed_time_fields) is skipped and reported; it never stops the
  other sessions. Times are taken from that basis only: never converted, never guessed.
- Walks each session in IngestResult.in_capture_order() (capture time, ties in send order). No other sort
  is introduced. One extra pass runs at the end: VLM answers are linked to the events that asked for them
  (ANSWERS), so a request and its answer may appear in any order.
- Message mapping:
  * detector / tracker observation: one sighting per object on the track instance of its track_id (the
    open one, or a new one). Only these create tracks, move first_seen / last_seen (seen states only),
    add class votes (weight = confidence) and set the 'visible' status.
  * VLM observation: one VlmAnswerNode per message (also for zero objects), plus one VLM sighting per object
    on the existing instance that covers the answer's capture time. A VLM object never creates a track,
    never moves times, never votes and never changes a status.
  * event: one EventNode, an ABOUT edge per resolvable "track:<n>" reference (a repeated reference is linked
    once). object_appeared opens the first instance, or a new one after a closed instance; for an open
    instance it is always linked to that instance, whatever its time. object_disappeared sets
    not_currently_visible (possibly_carried when evidence.track_end is carried_out_of_view) and closes the
    instance. Disappearing from view is not treated as proof of removal. Other event types are stored and
    linked, but change nothing.
- Track identity: a track_id is a temporary tracker handle. A new instance follows only a closed one
  (object_disappeared): the builder never splits an open instance, not on a class change, not on elapsed
  time and not on another object_appeared (the contract does not guarantee one per tracker track). When
  the evidence is suspicious (the detector reports a new class under one instance, or an object_appeared,
  first or repeated, comes after an open instance's last detection) it reports track_identity_ambiguous and
  flags the instance (TrackRecord.identity_ambiguous). The observations stay where they are: the graph then
  does not claim they are one physical object. A track_id reused without either signal cannot be detected.
  * sensor_status / error: diagnostics. No nodes; listed in the report. Camera gaps come from ingestion
    and are recorded on the session only; they never change a track.
- Deduplication (Stage 2.3): a message that repeats an earlier, fully represented one exactly (same session,
  type and content; only msg_id and send time differ) adds no second memory record. A repeated event or VLM
  answer is stored as its own node marked EVENT_DUPLICATE_OF / ANSWER_DUPLICATE_OF the first report, and its
  references, state changes and objects are not applied again. A repeated detector object (same capture
  time, frame, component, track_id and content) adds no second sighting or class vote. Messages that only
  look similar are kept: a different report for the same frame, component and track is stored too
  (conflicting_observation). An equal dedup_key alone is not treated as the same happening (Person A's keys
  are "track:<n>|<type>|<location>", and track ids are reused); such events are kept and counted in
  counts["event_dedup_key_repeated_kept"]. Identities are resolved later, in memory/objects.py.
- Every change for one object, event reference or answer link runs in a graph transaction, so a failure
  leaves nothing half-applied. Only GraphError is caught (reported as build_failure, and counted in
  report.uncommitted); any other exception is a programming error and propagates. Field counters
  (uninterpreted_fields) are committed only after their unit succeeded.

What the report guarantees
- Every accepted message gets exactly one outcome: full, partial (something not represented), none
  (nothing represented) or diagnostic (by design no node; kept in report.diagnostics). Every object and every
  event reference is either represented or carries at least one issue. Issue codes are listed in ISSUE_CODES.
- report.complete: no accepted information is missing from the graph (no issue with data_lost=True).
  report.ok: the graph refused no change (no error-level issue). ok does NOT imply complete: an unsupported
  session or an object without a track_id loses information without any error.

Not here: live / incremental updates, retrieval, answers. Memory-level object identities across track
instances are added by memory/objects.py (Stage 2.3), not by build_graph(). No database, no SQLite, no
prototype modules, no torch; does no file I/O except in the CLI.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, fields
from types import MappingProxyType
from typing import Any, Mapping, Optional

from memory.graph import (
    SEEN_STATES, EventKey, GraphConfig, GraphError, LocationClaimKey, MemoryGraph, SightingKey, TrackKey,
    VlmAnswerKey,
)
from memory.ingest import QUEUE_FULL_CODE, VLM_FAILURE_CODES, Accepted, IngestResult
from shared.schemas import Error, Event, Observation, SensorStatus

CAPTURE_FIELDS = ("video_t_s", "t_capture_mono_ns", "t_capture_wall")
TRACK_REF = re.compile(r"track:(\d+)")  # the only event object reference the graph can resolve (fullmatch)
DECIDED_AT_KEY = "decided_at_video_t_s"  # Person A's decision time; a video time, so video_t_s sessions only
# evidence.track_end of object_disappeared -> the track status it supports. Anything else (or nothing):
# not_currently_visible, the weakest claim, plus an unknown_track_end warning.
TRACK_END_STATUS = MappingProxyType({
    "uncertain_disappearance": "not_currently_visible",
    "carried_out_of_view": "possibly_carried",
})
OUTCOMES = ("full", "partial", "none", "diagnostic")
SEVERITIES = ("info", "warning", "error")

# code -> (severity, data_lost, meaning). data_lost=True: some accepted information is NOT in the graph,
# so the message becomes "partial" (or "none" if nothing of it was stored).
ISSUE_CODES = MappingProxyType({
    # sessions
    "session_unsupported": ("warning", True, "the session has no single graph time basis; none of its "
                                             "messages is in the graph"),
    "camera_gaps_unavailable": ("warning", True, "camera disconnections in an unsupported session cannot be "
                                                 "placed in time"),
    "capture_clocks_disagree": ("warning", False, "messages carrying both video_t_s and t_capture_mono_ns are "
                                                  "ordered differently by the two clocks; the session basis is used"),
    # observation objects
    "empty_detector_observation": ("info", True, "the detector looked and listed no object; the graph has no node "
                                                 "for a detector frame, so this negative evidence is not stored"),
    "object_without_track_id": ("warning", True, "an object with no track_id (object_id only) has no track to "
                                                 "attach to"),
    "duplicate_track_in_message": ("warning", True, "the same track_id appears more than once in one "
                                                    "observation; none of the copies is stored"),
    "zero_confidence_no_class_vote": ("info", False, "confidence 0 is stored on the sighting but adds no class vote"),
    "detector_state_not_seen": ("info", False, "a lost / out_of_frame / unknown detector object is stored as a "
                                               "sighting but moves no time, status or vote"),
    "vlm_object_unresolved": ("warning", True, "no detector track instance covers the VLM object's track_id at "
                                               "that capture time; VLM evidence never creates a track"),
    "vlm_object_ambiguous": ("warning", True, "several track instances could be meant by the VLM object"),
    "empty_vlm_answer": ("info", False, "the VLM answered with zero objects; kept as an answer node"),
    "duplicate_observation": ("info", False, "a detector object identical to one already stored for the same "
                                             "capture time, frame, component and track_id (only msg_id / send time "
                                             "differ); represented by that sighting: no second sighting or vote"),
    "conflicting_observation": ("warning", False, "another report for the same capture time, frame, component and "
                                                  "track_id differs from this one; both are kept"),
    "duplicate_event": ("info", False, "an event identical to an earlier one except msg_id and send time: stored "
                                       "and marked EVENT_DUPLICATE_OF it; its references and state changes are not "
                                       "applied again"),
    "duplicate_vlm_answer": ("info", False, "a VLM answer identical to an earlier one except msg_id and send time: "
                                            "stored and marked ANSWER_DUPLICATE_OF it; its objects are represented "
                                            "by the first answer's sightings"),
    # tracks
    "track_id_reused_after_close": ("info", False, "a track_id came back after its instance was closed; a new "
                                                   "instance was started"),
    "track_identity_ambiguous": ("warning", False, "the evidence cannot tell whether one track instance holds one "
                                                   "physical object or several (a new detector class without an "
                                                   "object_appeared, or an object_appeared, first or repeated, "
                                                   "after the open instance's last detection: possible track_id "
                                                   "reuse); every observation is kept on that instance and nothing "
                                                   "is split"),
    "appeared_after_detection": ("info", False, "object_appeared dated after the instance's first detection (and "
                                                "not after its last one); linked to that instance"),
    "detection_before_disappearance_decision": ("warning", False, "a detection of the track_id falls between a "
                                                                  "disappearance and the moment it was decided"),
    # events
    "evidence_value_dropped": ("warning", True, "a non-finite number in event evidence cannot be stored"),
    "decided_at_invalid": ("warning", False, "decided_at_video_t_s is not a finite time at or after the event; "
                                             "kept in evidence, not used"),
    "decided_at_unavailable": ("info", False, "no usable decision time for this event"),
    "track_ref_unsupported": ("warning", True, "event object reference is not 'track:<n>'"),
    "track_ref_unresolved": ("warning", True, "no track instance matches the reference at the event time"),
    "track_ref_ambiguous": ("warning", True, "several track instances match the reference at the event time"),
    "repeated_appeared_event": ("warning", False, "another object_appeared for an open track instance that already "
                                                  "had one, dated at or before its last detection; linked to it, "
                                                  "no new instance"),
    "repeated_disappearance": ("info", False, "object_disappeared for an instance already closed; linked only"),
    "unknown_track_end": ("warning", False, "evidence.track_end missing or unknown; not_currently_visible used"),
    "disappearance_during_gap": ("warning", False, "the disappearance overlaps a camera coverage gap"),
    "event_semantics_not_applied": ("info", False, "this event type is stored and linked but changes no status "
                                                   "or location"),
    "duplicate_event_ref": ("warning", False, "the event lists the same object reference more than once "
                                              "(track:<n> compared by number); it is represented once"),
    # VLM answers
    "request_ref_unknown": ("warning", True, "request_ref names no message in this session"),
    "request_ref_not_event": ("warning", True, "request_ref names a message that is not an event"),
    "request_ref_other_session": ("warning", True, "request_ref names an event of another session; sessions are "
                                                   "never linked"),
    "request_ref_not_requested": ("warning", True, "request_ref names an event that did not request a VLM look"),
    "request_ref_event_missing": ("warning", True, "the requesting event could not be added to the graph"),
    "repeated_vlm_answer": ("info", False, "an earlier answer to the same request was already received (send "
                                           "order); both answers are kept and linked"),
    "vlm_answer_after_failure": ("info", False, "the request had a reported VLM failure before this answer (send "
                                                "order) and no earlier answer; the failure stays on record"),
    "answer_time_differs": ("info", False, "the answer's capture time differs from the requesting event's time"),
    # diagnostics
    "vlm_request_failed": ("info", False, "perception reported a VLM failure for a request"),
    "vlm_failure_unlinked": ("warning", False, "a VLM failure code whose related_msg_id is not a VLM request"),
    "vlm_queue_full": ("info", False, "the VLM queue was full; the event never asked the VLM"),
    "camera_error_without_gap": ("warning", False, "CAMERA_DISCONNECTED reported where no coverage gap was "
                                                   "detected from sensor_status"),
    "camera_degraded": ("info", False, "camera reported a degraded state (not a coverage gap)"),
    "perception_error": ("warning", False, "DETECTOR_FAILED, or INTERNAL not tied to a VLM request"),
    # failures
    "build_failure": ("error", True, "the graph refused a change; that unit was rolled back"),
})


# ------------------------------------------------------------------ report records
@dataclass(frozen=True)
class Issue:
    code: str  # a key of ISSUE_CODES
    severity: str  # info / warning / error
    data_lost: bool  # True: some accepted information is not in the graph
    session_id: Optional[str]
    msg_id: Optional[str]  # None for a session-level issue
    line_no: Optional[int]  # input line (send order)
    ref: Optional[str]  # where inside the message, e.g. "objects[2]" or "evidence.x"
    detail: str


@dataclass(frozen=True)
class MessageOutcome:
    session_id: str
    msg_id: str
    line_no: int
    msg_type: str
    component: str  # source.component
    outcome: str  # full / partial / none / diagnostic
    issues: tuple[str, ...]  # issue codes attached to this message, in order


@dataclass(frozen=True)
class ItemOutcome:
    """One object of an observation, or one reference in an event's objects list."""
    session_id: str
    msg_id: str
    kind: str  # "object" or "event_ref"
    index: int  # position in the message's objects list
    ref: str  # "track:<n>", "object_id:<id>" or the raw event reference
    represented: bool
    target: Optional[str]  # sighting key (objects) or track key (event refs) when represented
    issues: tuple[str, ...]


@dataclass(frozen=True)
class VlmRequestRecord:
    session_id: str
    event_msg_id: str
    status: str  # answered / failed / unanswered / not_built
    answers: tuple[str, ...]  # linked answer msg_ids
    empty_answers: tuple[str, ...]  # the linked answers with zero objects
    failures: tuple[tuple[str, str], ...]  # (error msg_id, code)


@dataclass(frozen=True)
class VlmAnswerRecord:
    session_id: str
    msg_id: str
    request_ref: str
    t: Any  # capture time in the session basis (None if the session is unsupported)
    object_count: int
    in_graph: bool  # an answer node exists
    linked: bool  # an ANSWERS edge exists
    repeated: bool  # a duplicate: an earlier answer (send order) to the same VLM request exists
    after_failure: bool  # not a duplicate, but a VLM failure for the same request was reported before it
    issue: Optional[str]  # why it is not linked


@dataclass(frozen=True)
class GapRecord:
    session_id: str
    start: Any
    end: Any  # None = still open at the end of input
    time_basis: str
    cause_msg_id: Optional[str]  # the sensor_status that reported 'disconnected'
    recorded: bool


@dataclass(frozen=True)
class DiagnosticRecord:
    session_id: str
    msg_id: str
    line_no: int
    msg_type: str  # sensor_status / error
    component: str
    t: Any  # capture time in the session basis (None if the session is unsupported)
    details: Mapping[str, Any]


@dataclass(frozen=True)
class TrackRecord:
    key: str
    session_id: str
    track_id: int
    instance: int
    first_seen: Any
    last_seen: Any
    status: Optional[str]
    label: Optional[str]
    closed: bool
    closed_by: Optional[str]  # msg_id of the object_disappeared event that closed it
    superseded_by: Optional[str]  # always None: no instance is started while the previous one is still open
    identity_ambiguous: bool  # track_identity_ambiguous was reported: may hold more than one physical object


@dataclass(frozen=True)
class SessionReport:
    session_id: str
    time_basis: Optional[str]
    supported: bool
    unsupported_reason: Optional[str]
    messages: Mapping[str, int]  # accepted messages by type
    outcomes: Mapping[str, int]  # full / partial / none / diagnostic
    track_instances: int
    open_tracks: int
    closed_tracks: int
    coverage_gaps: int


@dataclass(frozen=True)
class BuildReport:
    sessions: tuple[SessionReport, ...]
    messages: tuple[MessageOutcome, ...]  # every accepted message, sessions in id order, capture order inside
    objects: tuple[ItemOutcome, ...]
    event_refs: tuple[ItemOutcome, ...]
    issues: tuple[Issue, ...]
    vlm_requests: tuple[VlmRequestRecord, ...]
    vlm_answers: tuple[VlmAnswerRecord, ...]
    camera_gaps: tuple[GapRecord, ...]
    camera_gaps_unavailable: Mapping[str, str]
    diagnostics: tuple[DiagnosticRecord, ...]
    tracks: tuple[TrackRecord, ...]
    unsupported_fields: Mapping[str, int]  # field -> times its value has no faithful place in the graph
    uninterpreted_fields: Mapping[str, int]  # field -> times it was committed to node meta but not interpreted
    uncommitted: Mapping[str, int]  # unit kind / meta field -> times the graph refused it (build_failure)
    counts: Mapping[str, int]  # other tallies (unknown locations, ...)
    graph_counts: Mapping[str, Any]  # nodes by kind, edges by type
    ingest: Mapping[str, Any]  # IngestResult.summary(), passed through

    # ---- message accounting
    @property
    def accepted(self) -> int:
        return len(self.messages)

    def _outcome_count(self, outcome: str) -> int:
        return sum(1 for m in self.messages if m.outcome == outcome)

    @property
    def represented(self) -> int:
        return self._outcome_count("full")

    @property
    def partial(self) -> int:
        return self._outcome_count("partial")

    @property
    def unrepresented(self) -> int:
        return self._outcome_count("none")

    @property
    def diagnostic(self) -> int:
        return self._outcome_count("diagnostic")

    @property
    def unsupported_sessions(self) -> dict[str, str]:
        return {s.session_id: s.unsupported_reason for s in self.sessions if not s.supported}

    # ---- issues
    def issues_with(self, *codes: str) -> list[Issue]:
        return [i for i in self.issues if i.code in codes]

    @property
    def graph_failures(self) -> list[Issue]:
        return self.issues_with("build_failure")

    @property
    def track_id_reuse(self) -> list[Issue]:
        return self.issues_with("track_id_reused_after_close")

    @property
    def warning_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == "warning")

    @property
    def error_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == "error")

    @property
    def ok(self) -> bool:
        """Validity only: the graph refused no change (no error-level issue). Says nothing about lost
        information: an unsupported session or an unresolvable object loses data with ok still True.
        Use `complete` for that."""
        return self.error_count == 0

    @property
    def incomplete_reasons(self) -> dict[str, int]:
        """Issue code -> count, for every issue meaning accepted information is not in the graph."""
        return dict(sorted(Counter(i.code for i in self.issues if i.data_lost).items()))

    @property
    def complete(self) -> bool:
        """True when every accepted piece of information is in the graph (diagnostics excepted: by design
        they live in the report). False after any issue with data_lost=True: unsupported sessions, objects
        or references that could not be stored, values that had to be dropped, failed graph units.
        Informational notes and warnings that lose nothing (e.g. track_identity_ambiguous) keep it True."""
        return not self.incomplete_reasons

    # ---- tracks and VLM
    @property
    def open_tracks(self) -> list[TrackRecord]:
        return [t for t in self.tracks if not t.closed]

    @property
    def closed_tracks(self) -> list[TrackRecord]:
        return [t for t in self.tracks if t.closed]

    @property
    def linked_vlm_answers(self) -> list[VlmAnswerRecord]:
        return [a for a in self.vlm_answers if a.linked]

    @property
    def empty_vlm_answers(self) -> list[VlmAnswerRecord]:
        return [a for a in self.vlm_answers if a.object_count == 0]

    @property
    def unmatched_vlm_answers(self) -> list[VlmAnswerRecord]:
        return [a for a in self.vlm_answers if not a.linked]

    @property
    def duplicate_vlm_answers(self) -> list[VlmAnswerRecord]:
        """Answers with an earlier answer to the same request (an answer after a failure is not one)."""
        return [a for a in self.vlm_answers if a.repeated]

    @property
    def vlm_answers_after_failure(self) -> list[VlmAnswerRecord]:
        return [a for a in self.vlm_answers if a.after_failure]

    @property
    def ambiguous_tracks(self) -> list[TrackRecord]:
        return [t for t in self.tracks if t.identity_ambiguous]

    @property
    def unanswered_vlm_requests(self) -> list[VlmRequestRecord]:
        return [r for r in self.vlm_requests if r.status == "unanswered"]

    def summary(self) -> dict:
        codes = Counter(i.code for i in self.issues)
        return {
            "accepted": self.accepted,
            "outcomes": {o: self._outcome_count(o) for o in OUTCOMES},
            "sessions": {s.session_id: {"time_basis": s.time_basis, "supported": s.supported,
                                        "unsupported_reason": s.unsupported_reason} for s in self.sessions},
            "unsupported_sessions": self.unsupported_sessions,
            "objects": {"total": len(self.objects), "represented": sum(o.represented for o in self.objects)},
            "event_refs": {"total": len(self.event_refs),
                           "represented": sum(r.represented for r in self.event_refs)},
            "graph": _plain(self.graph_counts),
            "tracks": {"instances": len(self.tracks), "open": len(self.open_tracks),
                       "closed": len(self.closed_tracks), "identity_ambiguous": len(self.ambiguous_tracks)},
            "vlm": {
                "requests": len(self.vlm_requests),
                "requests_by_status": dict(sorted(Counter(r.status for r in self.vlm_requests).items())),
                "answers": len(self.vlm_answers), "linked": len(self.linked_vlm_answers),
                "empty": len(self.empty_vlm_answers), "unmatched": len(self.unmatched_vlm_answers),
                "duplicates": len(self.duplicate_vlm_answers),
                "after_failure": len(self.vlm_answers_after_failure),
            },
            "camera_gaps": len(self.camera_gaps),
            "camera_gaps_unavailable": dict(self.camera_gaps_unavailable),
            "diagnostics": len(self.diagnostics),
            "issues": {sev: sum(1 for i in self.issues if i.severity == sev) for sev in SEVERITIES},
            "issue_codes": dict(sorted(codes.items())),
            "track_id_reuse": len(self.track_id_reuse),
            "duplicates": {k: codes.get(c, 0) for k, c in (
                ("observations", "duplicate_observation"), ("events", "duplicate_event"),
                ("vlm_answers", "duplicate_vlm_answer"), ("conflicting_observations", "conflicting_observation"))},
            "graph_failures": len(self.graph_failures),
            "unsupported_fields": dict(self.unsupported_fields),
            "uninterpreted_fields": dict(self.uninterpreted_fields),
            "uncommitted": dict(self.uncommitted),
            "counts": dict(self.counts),
            "ok": self.ok,
            "complete": self.complete,
            "incomplete_reasons": self.incomplete_reasons,
        }

    def to_dict(self) -> dict:
        """Deterministic plain-data export of the whole report."""
        return {f.name: _plain(getattr(self, f.name)) for f in fields(self)}


@dataclass(frozen=True)
class BuildResult:
    graph: MemoryGraph
    report: BuildReport


def _plain(v):
    if hasattr(v, "__dataclass_fields__"):
        return {f.name: _plain(getattr(v, f.name)) for f in fields(v)}
    if isinstance(v, Mapping):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return v


def _frozen_map(d: Mapping) -> Mapping:
    return MappingProxyType(dict(sorted(d.items())))


# ------------------------------------------------------------------ public entry point
def build_graph(result: IngestResult, config: Optional[GraphConfig] = None) -> BuildResult:
    """Build a MemoryGraph from an IngestResult. Never changes `result`; never raises for bad data (it is
    reported). Same input -> identical graph.to_dict() and report.to_dict()."""
    if not isinstance(result, IngestResult):
        raise TypeError(f"build_graph needs an IngestResult, got {type(result).__name__}")
    builder = _Builder(result, config)
    return BuildResult(builder.graph, builder.run())


# ------------------------------------------------------------------ helpers
_DROP = object()


def _drop_non_finite(value, path: str):
    """A copy of value without non-finite floats, plus [(path, repr)] of what was dropped."""
    dropped = []

    def walk(v, p):
        if isinstance(v, float) and not math.isfinite(v):
            return _DROP
        if isinstance(v, Mapping):
            out = {}
            for k, x in v.items():
                r = walk(x, f"{p}.{k}")
                if r is _DROP:
                    dropped.append((f"{p}.{k}", repr(x)))
                else:
                    out[k] = r
            return out
        if isinstance(v, (list, tuple)):
            out = []
            for i, x in enumerate(v):
                r = walk(x, f"{p}[{i}]")
                if r is _DROP:
                    dropped.append((f"{p}[{i}]", repr(x)))
                else:
                    out.append(r)
            return out
        return v

    return walk(value, path), dropped


def _capture_times(m) -> dict:
    return {f: getattr(m, f) for f in CAPTURE_FIELDS if getattr(m, f) is not None}


def _fingerprint(m) -> str:
    """A message's content without its msg_id and send time. Equal fingerprints (same session and type) mean
    an exact re-send of the same report."""
    return json.dumps(m.model_dump(mode="json", by_alias=True, exclude={"msg_id", "t_sent_wall"}), sort_keys=True)


def _object_fingerprint(m, o) -> str:
    """One detector object with what identifies its frame report (provenance, source, frame)."""
    return json.dumps({"object": o.model_dump(mode="json", by_alias=True), "provenance": m.provenance,
                       "source": m.source.model_dump(mode="json"), "frame_ref": m.frame_ref.model_dump(mode="json")},
                      sort_keys=True)


def _object_ref(o) -> str:
    if o.track_id is not None:
        return f"track:{o.track_id}"
    return f"object_id:{o.object_id}"


class _Msg:
    """Mutable bookkeeping for one accepted message while building."""
    __slots__ = ("acc", "wrote", "lost", "codes", "diagnostic")

    def __init__(self, acc: Accepted):
        self.acc = acc
        self.wrote = False
        self.lost = False
        self.codes: list[str] = []
        self.diagnostic = isinstance(acc.msg, (SensorStatus, Error))

    @property
    def outcome(self) -> str:
        if self.diagnostic:
            return "diagnostic"
        if not self.wrote:
            return "none"
        return "partial" if self.lost else "full"


# ------------------------------------------------------------------ the builder
class _Builder:
    def __init__(self, result: IngestResult, config: Optional[GraphConfig]):
        self.result = result
        self.graph = MemoryGraph(config)
        self.issues: list[Issue] = []
        self.msgs: dict[tuple[str, str], _Msg] = {}
        self.objects: list[ItemOutcome] = []
        self.event_refs: list[ItemOutcome] = []
        self.diagnostics: list[DiagnosticRecord] = []
        self.gaps: list[GapRecord] = []
        self.counts: Counter = Counter()
        self.unsupported_fields: Counter = Counter()
        self.uninterpreted: Counter = Counter()  # committed only after the unit succeeded
        self.uncommitted: Counter = Counter()  # what failed units would have stored
        self.bases: dict[str, Optional[str]] = {}
        # builder-side indexes; updated only after a graph transaction succeeded
        self.instances: dict[tuple[str, int], list[TrackKey]] = {}  # creation order
        self.appeared: set[TrackKey] = set()  # instances with an ABOUT from object_appeared
        self.opened_at: dict[TrackKey, Any] = {}  # instance -> time of the object_appeared that opened it
        self.closed_by: dict[TrackKey, tuple] = {}  # instance -> (event msg_id, t, decided_at)
        self.det_classes: dict[TrackKey, Counter] = {}  # classes the detector reported under each instance
        self.ambiguous: set[TrackKey] = set()  # instances with track_identity_ambiguous
        self.events: dict[tuple[str, str], EventKey] = {}  # events that are in the graph
        self.answers: list[tuple[Accepted, VlmAnswerKey]] = []  # answer nodes in the graph
        self.answer_links: dict[tuple[str, str], tuple[bool, Optional[str]]] = {}  # (sid, msg) -> (linked, why)
        self.failures: dict[tuple[str, str], list[tuple[str, str]]] = {}  # request -> [(msg_id, code)]
        self.session_gaps: dict[str, list[tuple[Any, Any]]] = {}
        self.requests: dict[str, set[str]] = {}  # sid -> msg_ids of events with vlm_requested
        # Stage 2.3 deduplication: first fully represented report of each content, and stored detector slots
        self.first_reports: dict[tuple, tuple[str, Any]] = {}  # (sid, kind, fingerprint) -> (msg_id, node key)
        # (sid, component, capture time, frame_id, track_id) -> [(instance, sighting, fingerprint)] stored there
        self.slots: dict[tuple, list[tuple[TrackKey, SightingKey, str]]] = {}
        self.dedup_keys: set[tuple[str, str]] = set()  # (sid, dedup_key) of events stored as new reports

    # ---- bookkeeping
    def _issue(self, code: str, acc: Optional[Accepted] = None, ref: Optional[str] = None, detail: str = "",
               session_id: Optional[str] = None) -> str:
        severity, lost, meaning = ISSUE_CODES[code]
        m = acc.msg if acc is not None else None
        sid = m.session_id if m is not None else session_id
        self.issues.append(Issue(code, severity, lost, sid, m.msg_id if m is not None else None,
                                 acc.line_no if acc is not None else None, ref, detail or meaning))
        if acc is not None:
            rec = self.msgs[(sid, m.msg_id)]
            rec.codes.append(code)
            rec.lost = rec.lost or lost
        return code

    def _unit(self, acc: Accepted, ref: Optional[str], fn, unit: str, fields=()):
        """Run fn in one graph transaction. Returns (result, True), or (None, False) after a GraphError,
        which is rolled back and reported as build_failure. Other exceptions are bugs and propagate.

        unit: what this unit stores (object, vlm_object, vlm_answer, event, event_ref, answers_link).
        fields: uninterpreted meta fields it carries. They are counted in uninterpreted_fields only after the
        transaction committed; after a failure the unit and its fields are counted in uncommitted instead."""
        try:
            with self.graph.transaction():
                out = fn()
        except GraphError as exc:
            self._issue("build_failure", acc, ref, str(exc))
            self.uncommitted[unit] += 1
            for f in fields:
                self.uncommitted[f] += 1
            return None, False
        self.msgs[acc.key].wrote = True
        for f in fields:
            self.uninterpreted[f] += 1
        return out, True

    def _item(self, kind: str, acc: Accepted, index: int, ref: str, target, codes) -> None:
        m = acc.msg
        item = ItemOutcome(m.session_id, m.msg_id, kind, index, ref, target is not None,
                           None if target is None else str(target), tuple(codes))
        (self.objects if kind == "object" else self.event_refs).append(item)

    # ---- main loop
    def run(self) -> BuildReport:
        for sid in self.result.sessions:
            items = self.result.in_capture_order(sid)
            for a in items:
                self.msgs[a.key] = _Msg(a)
            basis = self.result.session_time_basis(sid)
            self.bases[sid] = basis
            self.requests[sid] = {a.msg.msg_id for a in items if isinstance(a.msg, Event) and a.msg.vlm_requested}
            if basis is None:
                self._unsupported_session(sid, items)
            else:
                self._session(sid, basis, items)
        self._link_answers()
        report = self._report()
        self._check_accounting(report)
        return report

    def _unsupported_session(self, sid: str, items: list[Accepted]) -> None:
        reason = self.result.time_basis_problems.get(sid, "no graph time basis")
        self._issue("session_unsupported", session_id=sid,
                    detail=f"{reason}: no capture-time field (video_t_s or t_capture_mono_ns) is on every message; "
                           f"{len(items)} accepted messages are not in the graph")
        for a in items:
            m = a.msg
            if isinstance(m, (SensorStatus, Error)):
                self._diagnostic(a, sid, None)
                continue
            rec = self.msgs[a.key]
            rec.codes.append("session_unsupported")
            rec.lost = True
            refs = [_object_ref(o) for o in m.objects] if isinstance(m, Observation) else list(m.objects)
            kind = "object" if isinstance(m, Observation) else "event_ref"
            for i, ref in enumerate(refs):
                self._item(kind, a, i, ref, None, ["session_unsupported"])
        if sid in self.result.camera_gaps_unavailable:
            self._issue("camera_gaps_unavailable", session_id=sid,
                        detail=f"{self.result.camera_gaps_unavailable[sid]}: camera disconnections were reported "
                               "but cannot be placed in time")

    def _session(self, sid: str, basis: str, items: list[Accepted]) -> None:
        try:
            with self.graph.transaction():
                self.graph.add_session(sid, basis)
        except GraphError as exc:  # not expected for ingested data; still never silent
            self._issue("build_failure", session_id=sid, ref="session", detail=str(exc))
            self.uncommitted["session"] += 1
            for a in items:
                if isinstance(a.msg, (SensorStatus, Error)):
                    self._diagnostic(a, sid, None)
                else:
                    self.msgs[a.key].codes.append("build_failure")
                    self.msgs[a.key].lost = True
                    m = a.msg
                    refs = [_object_ref(o) for o in m.objects] if isinstance(m, Observation) else list(m.objects)
                    for i, ref in enumerate(refs):
                        self._item("object" if isinstance(m, Observation) else "event_ref", a, i, ref, None,
                                   ["build_failure"])
            return
        self.session_gaps[sid] = []
        self._camera_gaps(sid, basis, items)
        self._check_clocks(sid, basis, items)
        for a in items:
            m = a.msg
            t = getattr(m, basis)
            if isinstance(m, Observation):
                if m.source.component == "vlm":
                    self._vlm_observation(a, sid, t)
                else:
                    self._detector_observation(a, sid, t)
            elif isinstance(m, Event):
                self._event(a, sid, basis, t)
            else:
                self._diagnostic(a, sid, basis)
                continue
            # the other capture clocks are kept in node meta (capture_times): count them once per message, and
            # only when something of the message was committed
            if self.msgs[a.key].wrote:
                for f in CAPTURE_FIELDS:
                    if f != basis and getattr(m, f) is not None:
                        self.uninterpreted[f"capture_times.{f}"] += 1

    def _camera_gaps(self, sid: str, basis: str, items: list[Accepted]) -> None:
        for gap in self.result.camera_gaps:
            if gap.session_id != sid:
                continue
            cause = next((a.msg.msg_id for a in items if isinstance(a.msg, SensorStatus)
                          and a.msg.camera.state == "disconnected" and getattr(a.msg, basis) == gap.start), None)
            try:
                with self.graph.transaction():
                    self.graph.add_coverage_gap(sid, gap.start, gap.end, gap.time_basis, cause)
                recorded = True
                self.session_gaps[sid].append((gap.start, gap.end))
            except GraphError as exc:
                self._issue("build_failure", session_id=sid, ref="camera_gap", detail=str(exc))
                self.uncommitted["camera_gap"] += 1
                recorded = False
            self.gaps.append(GapRecord(sid, gap.start, gap.end, gap.time_basis, cause, recorded))

    def _check_clocks(self, sid: str, basis: str, items: list[Accepted]) -> None:
        other = "t_capture_mono_ns" if basis == "video_t_s" else "video_t_s"
        pairs = sorted((getattr(a.msg, basis), getattr(a.msg, other)) for a in items
                       if getattr(a.msg, other) is not None)
        # sorted by (basis, other): any drop in the other clock means two messages it orders differently
        inversions = sum(1 for p, q in zip(pairs, pairs[1:]) if q[1] < p[1])
        if inversions:
            self._issue("capture_clocks_disagree", session_id=sid,
                        detail=f"{inversions} order inversion(s) between {basis} and {other}; {basis} is used")

    # ---- observations
    def _observation_meta(self, m: Observation) -> dict:
        meta = {"capture_times": _capture_times(m), "source_component": m.source.component}
        if m.source.model is not None:
            meta["source_model"] = m.source.model
        if m.t_sent_wall is not None:
            meta["t_sent_wall"] = m.t_sent_wall
        if m.frame_ref.frame_id is not None:
            meta["frame_id"] = m.frame_ref.frame_id
        if m.frame_ref.image_uri is not None:
            meta["image_uri"] = m.frame_ref.image_uri
        return meta

    @staticmethod
    def _object_meta(base: dict, index: int, o) -> tuple[dict, tuple[str, ...]]:
        """The sighting meta, and the uninterpreted fields it carries (counted only once committed)."""
        meta = dict(base, object_index=index)
        fields_ = []
        if o.confidence is not None and o.confidence.method is not None:
            meta["confidence_method"] = o.confidence.method
        if o.object_id is not None:
            meta["object_id"] = o.object_id  # a candidate identity only; memory/objects.py weighs it (Stage 2.3)
            fields_.append("object.object_id")
        if o.identity_confidence is not None:
            meta["identity_confidence"] = o.identity_confidence.model_dump(exclude_none=True)
            fields_.append("object.identity_confidence")
        return meta, tuple(fields_)

    def _screen_objects(self, a: Accepted) -> list[int]:
        """Indexes of objects that can be stored; reports the others (no track_id, duplicated track_id)."""
        objs = a.msg.objects
        counts = Counter(o.track_id for o in objs if o.track_id is not None)
        ok = []
        for i, o in enumerate(objs):
            pos = f"objects[{i}]"
            if o.track_id is None:
                code = self._issue("object_without_track_id", a, pos,
                                   f"object_id {o.object_id!r} ({o.class_}) has no track_id; the graph keeps "
                                   "objects only on session track instances")
                self.unsupported_fields["object.object_id (no track_id)"] += 1
                self._item("object", a, i, _object_ref(o), None, [code])
            elif counts[o.track_id] > 1:
                code = self._issue("duplicate_track_in_message", a, pos,
                                   f"track_id {o.track_id} appears {counts[o.track_id]} times in this message; "
                                   "it is not known which copy is right")
                self.unsupported_fields["object.track_id (duplicated in one message)"] += 1
                self._item("object", a, i, _object_ref(o), None, [code])
            else:
                ok.append(i)
        return ok

    def _latest(self, sid: str, tid: int) -> Optional[TrackKey]:
        keys = self.instances.get((sid, tid))
        return keys[-1] if keys else None

    def _register_instance(self, key: TrackKey) -> bool:
        keys = self.instances.setdefault((key.session_id, key.track_id), [])
        if key in keys:
            return False
        keys.append(key)
        return True

    def _detector_observation(self, a: Accepted, sid: str, t) -> None:
        m = a.msg
        if not m.objects:
            self._issue("empty_detector_observation", a)
            return
        base = self._observation_meta(m)
        for i in self._screen_objects(a):
            o = m.objects[i]
            pos = f"objects[{i}]"
            slot = (sid, m.source.component, t, m.frame_ref.frame_id, o.track_id)
            fp = _object_fingerprint(m, o)
            stored = self.slots.get(slot, [])
            same = next((x for x in stored if x[2] == fp), None)
            if same is not None:  # an exact re-send: the sighting is already in the graph
                code = self._issue("duplicate_observation", a, pos, f"same as {same[1]}; not stored again")
                self.msgs[a.key].wrote = True
                self._item("object", a, i, _object_ref(o), same[1], [code])
                continue
            conflict = None
            if stored:
                conflict = self._issue("conflicting_observation", a, pos,
                                       f"{stored[0][1]} reported the same frame, component and track "
                                       "differently; both are kept")
            prev = self._latest(sid, o.track_id)
            prev_closed = prev is not None and self.graph.get(prev).closed
            meta, meta_fields = self._object_meta(base, i, o)
            is_seen = o.state in SEEN_STATES
            vote = is_seen and o.confidence.value > 0
            loc = o.location if o.location.basis != "unknown" else None

            def apply(o=o, meta=meta, is_seen=is_seen, vote=vote, loc=loc):
                tr = self.graph.open_track(sid, o.track_id)
                sk = SightingKey(sid, m.msg_id, tr.key)
                self.graph.add_sighting(sk, t, "observed", o.class_, o.state, m.source.component,
                                        confidence_value=o.confidence.value, confidence_kind=o.confidence.kind,
                                        bbox=o.bbox, description=o.description, meta=meta)
                if vote:
                    self.graph.add_class_vote(tr.key, o.class_, o.confidence.value)
                if is_seen and self.graph.get(tr.key).status != "visible":
                    self.graph.set_track_status(tr.key, "visible", t, m.msg_id)
                if loc is not None:
                    self.graph.add_location_claim(LocationClaimKey(sid, m.msg_id, tr.key), t, loc.relation,
                                                  loc.basis, loc.location_id, loc.text)
                return tr.key, sk

            out, ok = self._unit(a, pos, apply, "object", meta_fields)
            if not ok:
                self._item("object", a, i, _object_ref(o), None, ["build_failure"])
                continue
            tk, sk = out
            codes = [] if conflict is None else [conflict]
            self.slots.setdefault(slot, []).append((tk, sk, fp))
            classes = self.det_classes.setdefault(tk, Counter())
            if classes and o.class_ not in classes:
                # No lifecycle evidence marks a new object, so nothing is split; but nothing proves these are one
                # object either (a relabel, an identity switch, or a track_id reused after a silent end).
                known = ", ".join(f"{c} x{n}" for c, n in sorted(classes.items()))
                codes.append(self._issue(
                    "track_identity_ambiguous", a, pos,
                    f"{tk} was reported as {known} and now as {o.class_!r} at {t}, with no object_appeared for a "
                    "new object: one object relabelled, or different objects under one track_id. All observations "
                    "stay on this instance; nothing was split."))
                self.ambiguous.add(tk)
            classes[o.class_] += 1
            if self._register_instance(tk) and prev_closed:
                codes.append(self._issue("track_id_reused_after_close", a, pos,
                                         f"{prev} is closed; this detection starts {tk}"))
                closing = self.closed_by.get(prev)
                if closing and closing[2] is not None and closing[1] <= t <= closing[2]:
                    codes.append(self._issue(
                        "detection_before_disappearance_decision", a, pos,
                        f"track {o.track_id} detected at {t}, after its disappearance at {closing[1]} "
                        f"({closing[0]}) but before that was decided at {closing[2]}"))
            if not is_seen:
                codes.append(self._issue("detector_state_not_seen", a, pos, f"state {o.state!r}"))
            elif not vote:
                codes.append(self._issue("zero_confidence_no_class_vote", a, pos))
            if loc is None:
                self.counts["location_unknown_not_claimed"] += 1
            self._item("object", a, i, _object_ref(o), sk, codes)

    def _candidates(self, sid: str, tid: int, t) -> list[TrackKey]:
        """Track instances of tid that the evidence at time t can be about: an instance whose detected window
        [first_seen, last_seen] contains t, or the newest instance while it is open and started by t."""
        keys = self.instances.get((sid, tid), [])
        out = []
        for k in keys:
            n = self.graph.get(k)
            if n.first_seen is not None and n.first_seen <= t <= n.last_seen:
                out.append(k)
            elif k == keys[-1] and not n.closed:
                start = n.first_seen if n.first_seen is not None else self.opened_at.get(k)
                if start is None or start <= t:
                    out.append(k)
        return out

    def _vlm_observation(self, a: Accepted, sid: str, t) -> None:
        m = a.msg
        akey = VlmAnswerKey(sid, m.msg_id)
        base = self._observation_meta(m)
        fp = (sid, "vlm_answer", _fingerprint(m))
        if fp in self.first_reports:
            self._duplicate_answer(a, sid, t, akey, base, *self.first_reports[fp])
            return
        self._vlm_answer(a, sid, t, akey, base)
        rec = self.msgs[a.key]
        mine = [it for it in self.objects if (it.session_id, it.msg_id) == a.key]
        if rec.outcome == "full" and all(it.represented for it in mine) and len(mine) == len(m.objects):
            self.first_reports.setdefault(fp, (m.msg_id, akey))

    def _duplicate_answer(self, a: Accepted, sid: str, t, akey: VlmAnswerKey, base: dict, first_msg: str,
                          first_key: VlmAnswerKey) -> None:
        """An exact re-send of an answer already in the graph: its own answer node, marked duplicate, and its
        objects represented by the first answer's sightings (no second sighting or location claim)."""
        m = a.msg

        def apply():
            self.graph.add_vlm_answer(akey, t, m.request_ref, len(m.objects), meta=base)
            self.graph.add_edge("ANSWER_DUPLICATE_OF", akey, first_key)

        _, ok = self._unit(a, None, apply, "vlm_answer")
        if not ok:
            for i, o in enumerate(m.objects):
                self._item("object", a, i, _object_ref(o), None, ["build_failure"])
            return
        self.answers.append((a, akey))
        code = self._issue("duplicate_vlm_answer", a, detail=f"same content as {first_msg}; stored and marked "
                                                              "ANSWER_DUPLICATE_OF it, objects not stored again")
        for it in sorted((it for it in self.objects if (it.session_id, it.msg_id) == (sid, first_msg)),
                         key=lambda it: it.index):
            self._item("object", a, it.index, it.ref, it.target, [code])

    def _vlm_answer(self, a: Accepted, sid: str, t, akey: VlmAnswerKey, base: dict) -> None:
        m = a.msg
        _, ok = self._unit(a, None, lambda: self.graph.add_vlm_answer(akey, t, m.request_ref, len(m.objects),
                                                                       meta=base), "vlm_answer")
        if not ok:
            for i, o in enumerate(m.objects):
                self._item("object", a, i, _object_ref(o), None, ["build_failure"])
            return
        self.answers.append((a, akey))
        if not m.objects:
            self._issue("empty_vlm_answer", a, detail=f"the VLM answered request {m.request_ref} with zero objects")
            return
        for i in self._screen_objects(a):
            o = m.objects[i]
            pos = f"objects[{i}]"
            cands = self._candidates(sid, o.track_id, t)
            if len(cands) != 1:
                if cands:
                    code = self._issue("vlm_object_ambiguous", a, pos,
                                       f"track {o.track_id} at {t}: {', '.join(map(str, cands))}")
                else:
                    code = self._issue("vlm_object_unresolved", a, pos,
                                       f"no instance of track {o.track_id} covers {t}; no track is created from "
                                       "VLM evidence")
                self._item("object", a, i, _object_ref(o), None, [code])
                continue
            key = cands[0]
            meta, meta_fields = self._object_meta(base, i, o)
            loc = o.location if o.location.basis != "unknown" else None
            conf = o.confidence

            def apply(o=o, key=key, meta=meta, loc=loc, conf=conf):
                sk = SightingKey(sid, m.msg_id, key)
                self.graph.add_sighting(sk, t, "vlm_interpreted", o.class_, o.state, m.source.component,
                                        confidence_value=None if conf is None else conf.value,
                                        confidence_kind=None if conf is None else conf.kind,
                                        bbox=o.bbox, description=o.description, meta=meta)
                if loc is not None:
                    self.graph.add_location_claim(LocationClaimKey(sid, m.msg_id, key), t, loc.relation,
                                                  loc.basis, loc.location_id, loc.text)
                return sk

            sk, ok = self._unit(a, pos, apply, "vlm_object", meta_fields)
            if loc is None and ok:
                self.counts["location_unknown_not_claimed"] += 1
            self._item("object", a, i, _object_ref(o), sk if ok else None, [] if ok else ["build_failure"])

    # ---- events
    @staticmethod
    def _event_meta(m: Event) -> tuple[dict, tuple[str, ...]]:
        """The event meta, and the uninterpreted fields it carries (counted only once committed)."""
        fields_ = []
        meta = {"capture_times": _capture_times(m), "source_component": m.source.component,
                "dedup_key": m.dedup_key, "objects": list(m.objects),
                "frame_refs": [fr.model_dump(exclude_none=True) for fr in m.frame_refs]}
        if m.source.model is not None:
            meta["source_model"] = m.source.model
        if m.t_sent_wall is not None:
            meta["t_sent_wall"] = m.t_sent_wall
        for name in ("from_location", "to_location"):
            loc = getattr(m, name)
            if loc is not None:
                meta[name] = loc.model_dump(exclude_none=True)
                if loc.basis != "unknown":
                    fields_.append(f"event.{name}")
        return meta, tuple(fields_)

    def _decided_at(self, a: Accepted, basis: str, t):
        m = a.msg
        if DECIDED_AT_KEY not in m.evidence:
            if m.event_type == "object_disappeared":
                self._issue("decided_at_unavailable", a, f"evidence.{DECIDED_AT_KEY}", "the evidence has no "
                            "decision time")
            return None
        raw = m.evidence[DECIDED_AT_KEY]
        if basis != "video_t_s":
            self._issue("decided_at_unavailable", a, f"evidence.{DECIDED_AT_KEY}",
                        f"a video time cannot be used in a {basis} session")
            return None
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw) or raw < t:
            self._issue("decided_at_invalid", a, f"evidence.{DECIDED_AT_KEY}",
                        f"{raw!r} is not a finite time at or after the event time {t}")
            self.unsupported_fields[f"event.evidence.{DECIDED_AT_KEY} (invalid, not used)"] += 1
            return None
        return raw

    def _event(self, a: Accepted, sid: str, basis: str, t) -> None:
        m = a.msg
        ekey = EventKey(sid, m.msg_id)
        fp = (sid, "event", _fingerprint(m))
        if fp in self.first_reports:
            self._duplicate_event(a, sid, ekey, *self.first_reports[fp])
            return
        if (sid, m.dedup_key) in self.dedup_keys:  # same key, different content: kept as its own report
            self.counts["event_dedup_key_repeated_kept"] += 1
        self._new_event(a, sid, basis, t, ekey)
        if (sid, m.msg_id) in self.events:
            self.dedup_keys.add((sid, m.dedup_key))
        rec = self.msgs[a.key]
        mine = [it for it in self.event_refs if (it.session_id, it.msg_id) == a.key]
        if (rec.outcome == "full" and (sid, m.msg_id) in self.events and all(it.represented for it in mine)
                and len(mine) == len(m.objects)):
            self.first_reports.setdefault(fp, (m.msg_id, ekey))

    def _duplicate_event(self, a: Accepted, sid: str, ekey: EventKey, first_msg: str, first_key: EventKey) -> None:
        """An exact re-send of an event already in the graph: its own event node (a VLM answer may name its
        msg_id), marked EVENT_DUPLICATE_OF the first report. No ABOUT edge, no status change, no close."""
        m = a.msg
        first = self.graph.get(first_key)
        meta, meta_fields = self._event_meta(m)

        def apply():
            self.graph.add_event(ekey, first.event_type, first.t, priority=first.priority,
                                 vlm_requested=first.vlm_requested, decided_at=first.decided_at,
                                 evidence=first.evidence, meta=meta)
            self.graph.add_edge("EVENT_DUPLICATE_OF", ekey, first_key)

        _, ok = self._unit(a, None, apply, "event", meta_fields)
        if not ok:
            for i, ref in enumerate(m.objects):
                self._item("event_ref", a, i, ref, None, ["build_failure"])
            return
        self.events[(sid, m.msg_id)] = ekey
        code = self._issue("duplicate_event", a, detail=f"same content as {first_msg}; stored and marked "
                                                         "EVENT_DUPLICATE_OF it, references and state changes not "
                                                         "applied again")
        for it in sorted((it for it in self.event_refs if (it.session_id, it.msg_id) == (sid, first_msg)),
                         key=lambda it: it.index):
            self._item("event_ref", a, it.index, it.ref, it.target, [code])

    def _new_event(self, a: Accepted, sid: str, basis: str, t, ekey: EventKey) -> None:
        m = a.msg
        evidence, dropped = _drop_non_finite(m.evidence, "evidence")
        for path, raw in dropped:
            self._issue("evidence_value_dropped", a, path, f"{raw} is not a finite number")
            self.unsupported_fields["event.evidence (non-finite number)"] += 1
        decided_at = self._decided_at(a, basis, t)
        meta, meta_fields = self._event_meta(m)
        _, ok = self._unit(a, None, lambda: self.graph.add_event(
            ekey, m.event_type, t, priority=m.priority, vlm_requested=m.vlm_requested, decided_at=decided_at,
            evidence=evidence, meta=meta), "event", meta_fields)
        if not ok:
            for i, ref in enumerate(m.objects):
                self._item("event_ref", a, i, ref, None, ["build_failure"])
            return
        self.events[(sid, m.msg_id)] = ekey
        if m.event_type in ("object_moved", "expected_object_missing"):
            self._issue("event_semantics_not_applied", a, detail=f"{m.event_type} is stored and linked only")
        first: dict[tuple, tuple[int, ItemOutcome]] = {}  # reference -> (index, outcome) of its first listing
        for i, ref in enumerate(m.objects):
            match = TRACK_REF.fullmatch(ref)
            same = ("track", int(match.group(1))) if match else ("ref", ref)
            if same in first:  # listed again: represent it once (no second ABOUT, no second state change)
                j, prev = first[same]
                code = self._issue("duplicate_event_ref", a, f"objects[{i}]",
                                   f"{ref!r} repeats objects[{j}] ({m.objects[j]!r}); represented once")
                self._item("event_ref", a, i, ref, prev.target, [code])
                continue
            self._event_ref(a, sid, ekey, t, decided_at, i, ref)
            first[same] = (i, self.event_refs[-1])

    def _event_ref(self, a: Accepted, sid: str, ekey: EventKey, t, decided_at, i: int, ref: str) -> None:
        m = a.msg
        pos = f"objects[{i}]"
        match = TRACK_REF.fullmatch(ref)
        if match is None:
            code = self._issue("track_ref_unsupported", a, pos, f"{ref!r} is not 'track:<n>'")
            self.unsupported_fields["event.objects[] (not track:<n>)"] += 1
            self._item("event_ref", a, i, ref, None, [code])
            return
        tid = int(match.group(1))
        if m.event_type == "object_appeared":
            self._appeared_ref(a, sid, ekey, t, i, ref, tid)
            return
        cands = self._candidates(sid, tid, t)
        if len(cands) != 1:
            if cands:
                code = self._issue("track_ref_ambiguous", a, pos, f"{ref} at {t}: {', '.join(map(str, cands))}")
            else:
                code = self._issue("track_ref_unresolved", a, pos, f"no instance of track {tid} matches time {t}")
            self._item("event_ref", a, i, ref, None, [code])
            return
        key = cands[0]
        if m.event_type == "object_disappeared":
            self._disappeared_ref(a, sid, ekey, t, decided_at, i, ref, key)
            return
        _, ok = self._unit(a, pos, lambda: self.graph.add_edge("ABOUT", ekey, key), "event_ref")
        self._item("event_ref", a, i, ref, key if ok else None, [] if ok else ["build_failure"])

    def _appeared_ref(self, a: Accepted, sid: str, ekey: EventKey, t, i: int, ref: str, tid: int) -> None:
        """object_appeared for track tid at t. A new instance is started only when the track_id has no instance
        yet or its newest instance was closed (object_disappeared). An object_appeared for an open instance
        always belongs to it, whatever its time: the contract does not guarantee exactly one object_appeared
        per tracker track, so a later one is not proof that the id was reused, and a detector observation can
        create the instance before its object_appeared is processed. Doubtful cases are reported, never split."""
        pos = f"objects[{i}]"
        latest = self._latest(sid, tid)
        node = self.graph.get(latest) if latest is not None else None
        codes = []
        if node is None or node.closed:

            def apply():
                tr = self.graph.open_track(sid, tid)
                self.graph.add_edge("ABOUT", ekey, tr.key)
                return tr.key

            key, ok = self._unit(a, pos, apply, "event_ref")
            if ok:
                self._register_instance(key)
                self.opened_at[key] = t
                if node is not None:
                    codes.append(self._issue("track_id_reused_after_close", a, pos,
                                             f"{latest} is closed; object_appeared starts {key}"))
        else:  # the newest instance is open: this object_appeared is about it, never a new instance
            key = latest
            _, ok = self._unit(a, pos, lambda: self.graph.add_edge("ABOUT", ekey, latest), "event_ref")
            after_last = node.first_seen is not None and t > node.last_seen
            if ok and after_last:  # possible track_id reuse: one warning, on the instance, nothing split
                if latest in self.appeared:
                    why = (f"another object_appeared at {t} for {latest}, which already had one and was last "
                           f"detected at {node.last_seen}: a repeated object_appeared for the same object, or a "
                           "new object reusing the track_id while the instance is still open")
                else:
                    why = (f"object_appeared at {t} for {latest}, which was detected from {node.first_seen} to "
                           f"{node.last_seen} without one: a late object_appeared for the same object, or a new "
                           "object reusing the track_id")
                codes.append(self._issue("track_identity_ambiguous", a, pos,
                                         f"{why}. Linked to {latest}; no new instance was started."))
                self.ambiguous.add(latest)
            elif ok and latest in self.appeared:
                seen = "not detected yet" if node.first_seen is None else f"last detected at {node.last_seen}"
                codes.append(self._issue("repeated_appeared_event", a, pos,
                                         f"{latest} already had an object_appeared ({seen}); linked to it, no new "
                                         "instance"))
            elif ok and node.first_seen is not None and t > node.first_seen:
                codes.append(self._issue("appeared_after_detection", a, pos,
                                         f"object_appeared at {t}; {latest} was first detected at {node.first_seen}"))
        if ok:
            self.appeared.add(key)
            self._item("event_ref", a, i, ref, key, codes)
        else:
            self._item("event_ref", a, i, ref, None, codes + ["build_failure"])

    def _disappeared_ref(self, a: Accepted, sid: str, ekey: EventKey, t, decided_at, i: int, ref: str,
                         key: TrackKey) -> None:
        m = a.msg
        pos = f"objects[{i}]"
        codes = []
        if self.graph.get(key).closed:
            _, ok = self._unit(a, pos, lambda: self.graph.add_edge("ABOUT", ekey, key), "event_ref")
            if ok:
                closer = self.closed_by.get(key, ("?",))[0]
                codes.append(self._issue("repeated_disappearance", a, pos, f"{key} was already closed by {closer}"))
            self._item("event_ref", a, i, ref, key if ok else None, codes if ok else codes + ["build_failure"])
            return
        track_end = m.evidence.get("track_end")
        status = TRACK_END_STATUS.get(track_end) if isinstance(track_end, str) else None
        known_end = status is not None
        status = status or "not_currently_visible"

        def apply():
            self.graph.add_edge("ABOUT", ekey, key)
            self.graph.set_track_status(key, status, t, m.msg_id)
            self.graph.close_track(key)

        _, ok = self._unit(a, pos, apply, "event_ref")
        if not ok:
            self._item("event_ref", a, i, ref, None, ["build_failure"])
            return
        self.closed_by[key] = (m.msg_id, t, decided_at)
        if not known_end:
            codes.append(self._issue("unknown_track_end", a, "evidence.track_end",
                                     f"track_end {track_end!r}; status not_currently_visible used"))
        end = decided_at if decided_at is not None else t
        for g_start, g_end in self.session_gaps.get(sid, []):
            if g_start <= end and (g_end is None or t <= g_end):
                codes.append(self._issue("disappearance_during_gap", a, pos,
                                         f"{t}..{end} overlaps the coverage gap {g_start}..{g_end}"))
                break
        self._item("event_ref", a, i, ref, key, codes)

    # ---- diagnostics
    def _diagnostic(self, a: Accepted, sid: str, basis: Optional[str]) -> None:
        m = a.msg
        t = getattr(m, basis) if basis is not None else None
        if isinstance(m, SensorStatus):
            details = m.model_dump(include={"camera", "vlm", "cpu_pct", "ram_mb"}, exclude_none=True)
            if m.camera.state == "degraded":
                self._issue("camera_degraded", a)
        else:
            details = m.model_dump(include={"code", "severity", "recoverable", "related_msg_id", "detail"},
                                   exclude_none=True)
            self._classify_error(a, sid, basis, t)
        details["capture_times"] = _capture_times(m)
        self.diagnostics.append(DiagnosticRecord(sid, m.msg_id, a.line_no, m.msg_type, m.source.component, t,
                                                 MappingProxyType(details)))

    def _classify_error(self, a: Accepted, sid: str, basis: Optional[str], t) -> None:
        m = a.msg
        related = m.related_msg_id
        if m.code == QUEUE_FULL_CODE:
            self._issue("vlm_queue_full", a, detail=f"related event {related!r} never asked the VLM")
        elif m.code in VLM_FAILURE_CODES and related in self.requests.get(sid, ()):
            self.failures.setdefault((sid, related), []).append((m.msg_id, m.code))
            self._issue("vlm_request_failed", a, detail=f"{m.code} for request {related}")
        elif m.code in VLM_FAILURE_CODES and m.code != "INTERNAL":
            self._issue("vlm_failure_unlinked", a, detail=f"{m.code}: related_msg_id {related!r} is not a VLM "
                                                          "request of this session")
        elif m.code == "CAMERA_DISCONNECTED":
            if basis is not None and not any(g_start <= t and (g_end is None or t <= g_end)
                                             for g_start, g_end in self.session_gaps.get(sid, [])):
                self._issue("camera_error_without_gap", a, detail=f"at {t}")
        else:  # DETECTOR_FAILED, or INTERNAL not tied to a VLM request
            self._issue("perception_error", a, detail=f"{m.code} ({m.severity}): {m.detail or ''}".rstrip(": "))

    # ---- final pass: ANSWERS
    def _link_answers(self) -> None:
        kinds = {a.key: a.msg.msg_type for a in self.result.accepted}
        event_sessions: dict[str, set[str]] = {}
        for a in self.result.accepted:
            if isinstance(a.msg, Event):
                event_sessions.setdefault(a.msg.msg_id, set()).add(a.msg.session_id)
        order = self._answer_order()
        for a, akey in self.answers:
            m = a.msg
            sid, ref = m.session_id, m.request_ref
            ekey = self.events.get((sid, ref))
            why = None
            if ekey is not None and self.graph.get(ekey).vlm_requested:
                _, ok = self._unit(a, "request_ref", lambda: self.graph.add_edge("ANSWERS", akey, ekey),
                                   "answers_link")
                if ok:
                    earlier_answer, earlier_failure = order[a.key]
                    if earlier_answer:
                        self._issue("repeated_vlm_answer", a, "request_ref",
                                    f"request {ref} already had the answer {earlier_answer}")
                    elif earlier_failure:
                        self._issue("vlm_answer_after_failure", a, "request_ref",
                                    f"request {ref} had the VLM failure {earlier_failure} before this answer")
                    event_t = self.graph.get(ekey).t
                    if event_t != self.graph.get(akey).t:
                        self._issue("answer_time_differs", a, "request_ref",
                                    f"answer at {self.graph.get(akey).t}, request {ref} at {event_t}")
                else:
                    why = "build_failure"
            elif ekey is not None:
                why = self._issue("request_ref_not_requested", a, "request_ref", f"{ref} has vlm_requested=false")
            elif kinds.get((sid, ref)) == "event":
                why = self._issue("request_ref_event_missing", a, "request_ref", f"{ref} is not in the graph")
            elif (sid, ref) in kinds:
                why = self._issue("request_ref_not_event", a, "request_ref", f"{ref} is a {kinds[(sid, ref)]}")
            elif event_sessions.get(ref, set()) - {sid}:
                why = self._issue("request_ref_other_session", a, "request_ref",
                                  f"{ref} exists only in {sorted(event_sessions[ref] - {sid})}")
            else:
                why = self._issue("request_ref_unknown", a, "request_ref", f"{ref} is not a message of {sid}")
            self.answer_links[a.key] = (why is None, why)

    def _answer_order(self) -> dict[tuple[str, str], tuple[Optional[str], Optional[str]]]:
        """For every VLM answer to a VLM request: (msg_id of an earlier answer to the same request, msg_id of an
        earlier VLM failure for it), in send order (input line). A duplicate needs an earlier ANSWER; a failure
        before the first answer does not make that answer a duplicate."""
        requests = {a.key for a in self.result.accepted if isinstance(a.msg, Event) and a.msg.vlm_requested}
        first_answer: dict[tuple[str, str], Accepted] = {}
        first_failure: dict[tuple[str, str], Accepted] = {}
        out = {}
        for a in sorted(self.result.accepted, key=lambda x: x.line_no):
            m = a.msg
            if isinstance(m, Observation) and m.source.component == "vlm":
                req = (m.session_id, m.request_ref)
                if req not in requests:
                    continue
                prev_a, prev_f = first_answer.get(req), first_failure.get(req)
                out[a.key] = (prev_a.msg.msg_id if prev_a else None, prev_f.msg.msg_id if prev_f else None)
                first_answer.setdefault(req, a)
            elif isinstance(m, Error) and m.code in VLM_FAILURE_CODES and m.related_msg_id:
                req = (m.session_id, m.related_msg_id)
                if req in requests:
                    first_failure.setdefault(req, a)
        return out

    # ---- report
    def _report(self) -> BuildReport:
        messages = tuple(MessageOutcome(r.acc.msg.session_id, r.acc.msg.msg_id, r.acc.line_no,
                                        r.acc.msg.msg_type, r.acc.msg.source.component, r.outcome, tuple(r.codes))
                         for r in self.msgs.values())
        position = {(m.session_id, m.msg_id): n for n, m in enumerate(messages)}

        def in_order(items):  # message order, then the index inside the message
            return tuple(sorted(items, key=lambda it: (position[(it.session_id, it.msg_id)], it.index)))

        tracks = []
        for (sid, tid), keys in sorted(self.instances.items()):
            for k in keys:
                n = self.graph.get(k)
                closing = self.closed_by.get(k)
                tracks.append(TrackRecord(str(k), sid, tid, k.instance, n.first_seen, n.last_seen, n.status,
                                          n.label, n.closed, closing[0] if closing else None, None,
                                          k in self.ambiguous))
        sessions = []
        for sid in self.result.sessions:
            basis = self.bases[sid]
            mine = [m for m in messages if m.session_id == sid]
            st = [t for t in tracks if t.session_id == sid]
            sessions.append(SessionReport(
                sid, basis, basis is not None, self.result.time_basis_problems.get(sid),
                _frozen_map(Counter(m.msg_type for m in mine)),
                MappingProxyType({o: sum(1 for m in mine if m.outcome == o) for o in OUTCOMES}),
                len(st), sum(1 for t in st if not t.closed), sum(1 for t in st if t.closed),
                sum(1 for g in self.gaps if g.session_id == sid and g.recorded)))
        return BuildReport(
            sessions=tuple(sessions), messages=messages, objects=in_order(self.objects),
            event_refs=in_order(self.event_refs), issues=tuple(self.issues),
            vlm_requests=self._vlm_requests(), vlm_answers=self._vlm_answers(), camera_gaps=tuple(self.gaps),
            camera_gaps_unavailable=_frozen_map(self.result.camera_gaps_unavailable),
            diagnostics=tuple(self.diagnostics), tracks=tuple(tracks),
            unsupported_fields=_frozen_map(self.unsupported_fields),
            uninterpreted_fields=_frozen_map(self.uninterpreted), uncommitted=_frozen_map(self.uncommitted),
            counts=_frozen_map(self.counts),
            graph_counts=self._graph_counts(), ingest=MappingProxyType(self.result.summary()))

    def _vlm_requests(self) -> tuple[VlmRequestRecord, ...]:
        linked: dict[tuple[str, str], list[tuple[str, int]]] = {}
        for a, akey in self.answers:
            if self.answer_links.get(a.key, (False, None))[0]:
                linked.setdefault((a.msg.session_id, a.msg.request_ref), []).append(
                    (a.msg.msg_id, len(a.msg.objects)))
        out = []
        for a in self.result.accepted:
            m = a.msg
            if not (isinstance(m, Event) and m.vlm_requested):
                continue
            key = (m.session_id, m.msg_id)
            answers = linked.get(key, [])
            failures = tuple(self.failures.get(key, []))
            if key not in self.events:
                status = "not_built"
            elif answers:
                status = "answered"
            elif failures:
                status = "failed"
            else:
                status = "unanswered"
            out.append(VlmRequestRecord(m.session_id, m.msg_id, status, tuple(x for x, _ in answers),
                                        tuple(x for x, n in answers if n == 0), failures))
        return tuple(sorted(out, key=lambda r: (r.session_id, r.event_msg_id)))

    def _vlm_answers(self) -> tuple[VlmAnswerRecord, ...]:
        order = self._answer_order()
        in_graph = {a.key for a, _ in self.answers}
        out = []
        for rec in self.msgs.values():
            a, m = rec.acc, rec.acc.msg
            if not (isinstance(m, Observation) and m.source.component == "vlm"):
                continue
            basis = self.bases.get(m.session_id)
            linked, why = self.answer_links.get(a.key, (False, None))
            if a.key not in in_graph:
                why = rec.codes[0] if rec.codes else None
            earlier_answer, earlier_failure = order.get(a.key, (None, None))
            out.append(VlmAnswerRecord(m.session_id, m.msg_id, m.request_ref,
                                       getattr(m, basis) if basis else None, len(m.objects), a.key in in_graph,
                                       linked, earlier_answer is not None,
                                       earlier_answer is None and earlier_failure is not None, why))
        return tuple(out)

    def _graph_counts(self) -> Mapping[str, Any]:
        nodes = Counter(type(n).__name__ for n in self.graph.nodes())
        edges = Counter(e.type for e in self.graph.edges())
        return MappingProxyType({"nodes": sum(nodes.values()), "edges": sum(edges.values()),
                                 "nodes_by_kind": _frozen_map(nodes), "edges_by_type": _frozen_map(edges)})

    def _check_accounting(self, report: BuildReport) -> None:
        """Nothing may leave the builder silently. A violation is a builder bug, so it raises."""
        n_objects = sum(len(a.msg.objects) for a in self.result.accepted if isinstance(a.msg, Observation))
        n_refs = sum(len(a.msg.objects) for a in self.result.accepted if isinstance(a.msg, Event))
        problems = []
        if len(report.messages) != len(self.result.accepted):
            problems.append(f"{len(report.messages)} outcomes for {len(self.result.accepted)} accepted messages")
        if (len(report.objects), len(report.event_refs)) != (n_objects, n_refs):
            problems.append(f"items: {len(report.objects)}/{n_objects} objects, {len(report.event_refs)}/{n_refs} refs")
        problems += [f"message {m.msg_id} has outcome 'none' and no issue" for m in report.messages
                     if m.outcome == "none" and not m.issues]
        problems += [f"{i.kind} {i.msg_id}[{i.index}] is not represented and has no issue"
                     for i in report.objects + report.event_refs if not i.represented and not i.issues]
        for kind, items in (("object", report.objects), ("event reference", report.event_refs)):
            seen = Counter((i.session_id, i.msg_id, i.index) for i in items)
            problems += [f"{kind} {k[1]}[{k[2]}] has {n} outcomes" for k, n in sorted(seen.items()) if n != 1]
        # completeness must follow from the issues: anything not in the graph carries a data_lost issue
        lost = {c for c, (_, data_lost, _) in ISSUE_CODES.items() if data_lost}
        msg_lost = {(m.session_id, m.msg_id) for m in report.messages if lost.intersection(m.issues)}
        problems += [f"message {m.msg_id} is {m.outcome} without a data_lost issue" for m in report.messages
                     if m.outcome in ("partial", "none") and (m.session_id, m.msg_id) not in msg_lost]
        problems += [f"{i.kind} {i.msg_id}[{i.index}] is not represented without a data_lost issue"
                     for i in report.objects + report.event_refs if not i.represented
                     and not lost.intersection(i.issues)
                     and not ("duplicate_event_ref" in i.issues and (i.session_id, i.msg_id) in msg_lost)]
        if problems:
            raise RuntimeError("build_graph accounting error (a bug): " + "; ".join(problems))


# ------------------------------------------------------------------ command line
def main(argv=None) -> int:
    """python -m memory.build_graph runs/<session_id>/messages.jsonl [--issues]

    Prints the report summary (JSON) on stdout; with --issues, every issue too. Exit code:
      0  complete: every accepted piece of information is in the graph, and no error
      1  errors: the graph refused at least one change (build_failure); the build is also incomplete
      3  incomplete without errors: information was lost (unsupported session, unresolvable object, ...)
      2  usage error
    When the build is not complete, stderr says why (each data-losing issue code, with its count)."""
    import json
    import sys

    from memory.ingest import ingest_file

    args = list(sys.argv[1:] if argv is None else argv)
    show_issues = "--issues" in args
    paths = [x for x in args if x != "--issues"]
    if len(paths) != 1:
        print("usage: python -m memory.build_graph <messages.jsonl> [--issues]", file=sys.stderr)
        return 2
    report = build_graph(ingest_file(paths[0])).report
    print(json.dumps(report.summary(), indent=2))
    if show_issues:
        for i in report.issues:
            where = " ".join(x for x in (i.session_id, i.msg_id, i.ref) if x)
            print(f"{i.severity.upper():7} {i.code:40} {where}: {i.detail}")
    if report.complete:
        return 0
    print(f"INCOMPLETE: accepted information is missing from the graph "
          f"({'with' if not report.ok else 'no'} error-level issues):", file=sys.stderr)
    for code, n in report.incomplete_reasons.items():
        print(f"  {code} x{n}: {ISSUE_CODES[code][2]}", file=sys.stderr)
    return 1 if not report.ok else 3


if __name__ == "__main__":
    raise SystemExit(main())
