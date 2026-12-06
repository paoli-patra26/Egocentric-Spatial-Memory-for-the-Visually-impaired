"""Milestone 1: read and validate perception messages (no database writes).

Input: a JSONL file written by perception (runs/<session_id>/messages.jsonl), one V1 contract
message per line, or any iterable of lines.

What this module does
- Validates every line with the shared contract (shared.schemas.parse_message).
  A bad line is rejected whole, recorded with its line number and reason, and never crashes the run.
- Drops exact duplicates by (session_id, msg_id). A different message reusing the same key is
  rejected as a conflict (the first one wins), because msg_id counters restart every session.
- Rejects capture times that are not finite numbers (Infinity, -Infinity, NaN) with reason
  "non_finite_time". JSON readers accept these tokens, and the contract alone does not stop Infinity.
- Decides ONE graph time basis per session from the contract's capture-time fields
  (see session_time_basis): "video_t_s" if every message of the session has video_t_s (also when
  they all carry t_capture_mono_ns too: for prerecorded video the video position is the capture time),
  otherwise "t_capture_mono_ns" if every message has it, otherwise the session is UNSUPPORTED for the
  graph: "wall_time_only" (only t_capture_wall) or "mixed_time_fields" (no single field on every
  message). Units are never guessed from a value's size, and no timestamp is invented.
- Orders messages by CAPTURE time inside each session, using that basis (file order is send order, and
  delayed VLM answers arrive late). An unsupported session keeps send order. Times are never compared
  across sessions.
- Links delayed VLM observations to the event that asked for them (request_ref) and reports
  requests that never got an answer, answers with no known request, and requests answered twice.
  An error answers a request only when its code is a VLM failure code (including INTERNAL, which
  perception's VLM worker sends for an unexpected crash) AND related_msg_id names a VLM request.
- Reports QUEUE_FULL errors separately: the VLM queue had no room, so the event was sent with
  vlm_requested=false and no VLM look ever happened. That is a capacity diagnostic, not an answer.
- Finds camera gaps from sensor_status (disconnected ... ok), in the session's time basis. A gap means
  "not visible", never "object gone". In an unsupported session gaps are not computed; the session is
  listed in camera_gaps_unavailable with the reason instead (no silent fallback to video time).

What it does NOT do (later milestones): graph updates, identity linking, spatial reasoning, answers.
It never opens SQLite and never imports torch.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Union

from pydantic import ValidationError

from shared.schemas import Error, Event, Observation, SensorStatus, is_diagnostic, parse_message

Message = Union[Observation, Event, SensorStatus, Error]
# Errors that can answer a VLM request (with related_msg_id = the event that asked).
VLM_FAILURE_CODES = ("VLM_TIMEOUT", "VLM_BAD_JSON", "VLM_UNAVAILABLE", "INTERNAL")
# The request was never queued (event has vlm_requested=false): reported apart, never as an answer.
QUEUE_FULL_CODE = "QUEUE_FULL"
# Capture-time fields the graph can use as a session time basis, in order of preference.
GRAPH_TIME_BASES = ("video_t_s", "t_capture_mono_ns")
# Reasons a session has no graph time basis.
WALL_TIME_ONLY = "wall_time_only"
MIXED_TIME_FIELDS = "mixed_time_fields"
_SNIPPET = 160


# ------------------------------------------------------------------ result records
@dataclass(frozen=True)
class Rejected:
    line_no: int
    reason: str  # "invalid_json", "not_an_object", "non_finite_time", "schema", "conflicting_duplicate"
    detail: str  # human-readable explanation
    snippet: str  # start of the raw line, for logs


@dataclass(frozen=True)
class Accepted:
    line_no: int  # position in the input (send order)
    msg: Message

    @property
    def key(self) -> tuple[str, str]:
        return (self.msg.session_id, self.msg.msg_id)


@dataclass(frozen=True)
class CameraGap:
    session_id: str
    start: Optional[float]  # capture time of the 'disconnected' status (same unit as order_key)
    end: Optional[float]  # capture time of the next 'ok' status; None = still open at end of input
    time_basis: str  # "video_t_s" or "t_capture_mono_ns"


@dataclass
class IngestResult:
    accepted: list[Accepted] = field(default_factory=list)  # file order, valid, de-duplicated
    rejected: list[Rejected] = field(default_factory=list)
    duplicates: list[int] = field(default_factory=list)  # line numbers of exact repeats (ignored)
    blank_lines: int = 0
    # VLM request bookkeeping, keyed by (session_id, event msg_id)
    vlm_answers: dict[tuple[str, str], Accepted] = field(default_factory=dict)
    vlm_failures: dict[tuple[str, str], Accepted] = field(default_factory=dict)
    unanswered_requests: list[tuple[str, str]] = field(default_factory=list)
    orphan_vlm_answers: list[Accepted] = field(default_factory=list)  # request_ref unknown
    repeated_vlm_answers: list[Accepted] = field(default_factory=list)  # second answer to one request
    queue_full: list[Accepted] = field(default_factory=list)  # QUEUE_FULL errors (VLM never asked)
    camera_gaps: list[CameraGap] = field(default_factory=list)
    # session_id -> graph time basis ("video_t_s" / "t_capture_mono_ns"), or None when unsupported
    time_bases: dict[str, Optional[str]] = field(default_factory=dict)
    time_basis_problems: dict[str, str] = field(default_factory=dict)  # session_id -> why unsupported
    camera_gaps_unavailable: dict[str, str] = field(default_factory=dict)  # session_id -> why no gaps
    out_of_order: int = 0  # accepted messages whose capture time is earlier than one sent before them

    # ---- convenient views
    @property
    def sessions(self) -> list[str]:
        return sorted({a.msg.session_id for a in self.accepted})

    def session_time_basis(self, session_id: str) -> Optional[str]:
        """The graph time basis of a session: "video_t_s", "t_capture_mono_ns", or None when the session
        cannot be represented with one basis (see time_basis_problems). KeyError for an unknown session."""
        return self.time_bases[session_id]

    def unsupported_sessions(self) -> dict[str, str]:
        """session_id -> reason ("wall_time_only" or "mixed_time_fields") for sessions with no graph basis."""
        return dict(sorted(self.time_basis_problems.items()))

    def in_capture_order(self, session_id: str) -> list[Accepted]:
        """One session's messages sorted by capture time; ties keep send order."""
        items = [a for a in self.accepted if a.msg.session_id == session_id]
        basis = self.time_bases.get(session_id)
        if basis is None:  # no single capture-time field: cannot order safely, keep send order
            return items
        return sorted(items, key=lambda a: (_capture_value(a.msg, basis), a.line_no))

    def evidence(self, session_id: Optional[str] = None) -> list[Accepted]:
        """Observations and events only (diagnostics never become sightings)."""
        sids = [session_id] if session_id else self.sessions
        return [a for s in sids for a in self.in_capture_order(s) if not is_diagnostic(a.msg)]

    def diagnostics(self) -> list[Accepted]:
        return [a for a in self.accepted if is_diagnostic(a.msg)]

    def summary(self) -> dict:
        counts: dict[str, int] = {}
        for a in self.accepted:
            counts[a.msg.msg_type] = counts.get(a.msg.msg_type, 0) + 1
        return {
            "accepted": len(self.accepted),
            "by_type": counts,
            "rejected": len(self.rejected),
            "rejected_reasons": sorted({r.reason for r in self.rejected}),
            "duplicates": len(self.duplicates),
            "blank_lines": self.blank_lines,
            "sessions": self.sessions,
            "out_of_order": self.out_of_order,
            "vlm_answered": len(self.vlm_answers),
            "vlm_failed": len(self.vlm_failures),
            "vlm_unanswered": len(self.unanswered_requests),
            "vlm_orphans": len(self.orphan_vlm_answers),
            "vlm_queue_full": len(self.queue_full),
            "camera_gaps": len(self.camera_gaps),
            "time_bases": dict(sorted(self.time_bases.items())),
            "unsupported_sessions": self.unsupported_sessions(),
            "camera_gaps_unavailable": dict(sorted(self.camera_gaps_unavailable.items())),
        }


# ------------------------------------------------------------------ capture time helpers
def _capture_value(msg, basis: str):
    return getattr(msg, basis)


def _time_basis(items: list[Accepted]) -> tuple[Optional[str], Optional[str]]:
    """(basis, problem) for one session's messages: the first field of GRAPH_TIME_BASES that EVERY
    message has. t_capture_wall is never a graph basis. Exactly one of the two values is None."""
    for basis in GRAPH_TIME_BASES:
        if items and all(getattr(a.msg, basis) is not None for a in items):
            return basis, None
    if items and all(all(getattr(a.msg, b) is None for b in GRAPH_TIME_BASES) for a in items):
        return None, WALL_TIME_ONLY
    return None, MIXED_TIME_FIELDS


def _non_finite_time(data: dict) -> Optional[str]:
    """Name of a numeric capture-time field holding Infinity / -Infinity / NaN, else None."""
    for name in GRAPH_TIME_BASES:
        v = data.get(name)
        if isinstance(v, float) and not math.isfinite(v):
            return name
    return None


# ------------------------------------------------------------------ main entry points
def ingest_lines(lines: Iterable[Union[str, bytes]]) -> IngestResult:
    """Validate an iterable of JSONL lines. Never raises for bad lines."""
    res = IngestResult()
    seen: dict[tuple[str, str], str] = {}  # key -> canonical JSON of the first copy

    for line_no, raw in enumerate(lines, start=1):
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", errors="replace")
        text = raw.lstrip("﻿").strip()
        if not text:
            res.blank_lines += 1
            continue
        snippet = text[:_SNIPPET]
        try:
            data = json.loads(text)
        except ValueError as exc:
            res.rejected.append(Rejected(line_no, "invalid_json", str(exc), snippet))
            continue
        if not isinstance(data, dict):
            res.rejected.append(Rejected(line_no, "not_an_object", type(data).__name__, snippet))
            continue
        bad_time = _non_finite_time(data)
        if bad_time:
            res.rejected.append(Rejected(line_no, "non_finite_time",
                                         f"{bad_time}: {data[bad_time]!r} is not a finite number", snippet))
            continue
        try:
            msg = parse_message(data)
        except ValidationError as exc:
            first = exc.errors()[0]
            where = ".".join(str(p) for p in first.get("loc", ())) or "message"
            res.rejected.append(Rejected(line_no, "schema", f"{where}: {first.get('msg')}", snippet))
            continue

        key = (msg.session_id, msg.msg_id)
        canonical = json.dumps(data, sort_keys=True)
        if key in seen:
            if seen[key] == canonical:
                res.duplicates.append(line_no)
            else:
                res.rejected.append(Rejected(
                    line_no, "conflicting_duplicate",
                    f"msg_id {msg.msg_id} already used in session {msg.session_id} with different content",
                    snippet))
            continue
        seen[key] = canonical
        res.accepted.append(Accepted(line_no, msg))

    _assign_time_bases(res)
    _count_out_of_order(res)
    _link_vlm(res)
    _find_camera_gaps(res)
    return res


def ingest_file(path: Union[str, Path]) -> IngestResult:
    """Validate a messages.jsonl file. A missing file raises FileNotFoundError (caller's mistake)."""
    with open(path, "r", encoding="utf-8", errors="replace", newline="") as fh:
        return ingest_lines(fh)


# ------------------------------------------------------------------ analysis passes
def _assign_time_bases(res: IngestResult) -> None:
    for sid in res.sessions:
        basis, problem = _time_basis([a for a in res.accepted if a.msg.session_id == sid])
        res.time_bases[sid] = basis
        if problem:
            res.time_basis_problems[sid] = problem


def _count_out_of_order(res: IngestResult) -> None:
    for sid in res.sessions:
        items = [a for a in res.accepted if a.msg.session_id == sid]
        basis = res.time_bases[sid]
        if basis is None:
            continue
        latest = None
        for a in items:
            v = _capture_value(a.msg, basis)
            if latest is not None and v < latest:
                res.out_of_order += 1
            latest = v if latest is None else max(latest, v)


def _link_vlm(res: IngestResult) -> None:
    requests = {a.key for a in res.accepted if isinstance(a.msg, Event) and a.msg.vlm_requested}
    for a in res.accepted:
        m = a.msg
        if isinstance(m, Observation) and m.source.component == "vlm":
            req = (m.session_id, m.request_ref)
            if req not in requests:
                res.orphan_vlm_answers.append(a)
            elif req in res.vlm_answers or req in res.vlm_failures:
                res.repeated_vlm_answers.append(a)
            else:
                res.vlm_answers[req] = a
        elif isinstance(m, Error) and m.code == QUEUE_FULL_CODE:
            res.queue_full.append(a)  # capacity diagnostic; the event never asked the VLM
        elif isinstance(m, Error) and m.code in VLM_FAILURE_CODES and m.related_msg_id:
            req = (m.session_id, m.related_msg_id)
            if req in requests and req not in res.vlm_answers and req not in res.vlm_failures:
                res.vlm_failures[req] = a
    res.unanswered_requests = sorted(
        r for r in requests if r not in res.vlm_answers and r not in res.vlm_failures)


def _find_camera_gaps(res: IngestResult) -> None:
    for sid in res.sessions:
        statuses = [a for a in res.in_capture_order(sid) if isinstance(a.msg, SensorStatus)]
        basis = res.time_bases[sid]
        if basis is None:  # no silent fallback: we cannot place the gap in time
            if any(a.msg.camera.state == "disconnected" for a in statuses):
                res.camera_gaps_unavailable[sid] = res.time_basis_problems[sid]
            continue
        start = None
        for a in statuses:
            t = getattr(a.msg, basis)
            if a.msg.camera.state == "disconnected":
                if start is None:
                    start = (t,)
            elif a.msg.camera.state == "ok" and start is not None:
                res.camera_gaps.append(CameraGap(sid, start[0], t, basis))
                start = None
        if start is not None:
            res.camera_gaps.append(CameraGap(sid, start[0], None, basis))


if __name__ == "__main__":  # python -m memory.ingest runs/<session_id>/messages.jsonl
    import sys

    if len(sys.argv) != 2:
        sys.exit("usage: python -m memory.ingest <messages.jsonl>")
    result = ingest_file(sys.argv[1])
    print(json.dumps(result.summary(), indent=2))
    for r in result.rejected[:20]:
        print(f"REJECTED line {r.line_no} [{r.reason}] {r.detail}")
