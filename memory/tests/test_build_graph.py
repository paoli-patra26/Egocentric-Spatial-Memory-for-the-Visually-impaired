"""Stage 2.2 tests: IngestResult -> MemoryGraph + BuildReport (memory/build_graph.py).

Synthetic messages in Person A's real V1 format, plus a read-only regression run on the real handoff when
that private folder is present. No database is opened or created.

Run from the repository root:
    .venv\\Scripts\\python.exe -m unittest discover -s memory/tests -v
"""
import contextlib
import copy
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from memory.build_graph import ISSUE_CODES, OUTCOMES, build_graph, main  # noqa: E402
from memory.graph import (  # noqa: E402
    CoverageGap, EventKey, GraphError, LocationClaimKey, MemoryGraph, SessionKey, SightingKey, TrackKey,
    VlmAnswerKey,
)
from memory.ingest import ingest_file, ingest_lines  # noqa: E402

SID = "run-20261205-testvideo-02"
SID2 = "run-20261205-testvideo-03"
WALL = "2026-12-05T10:00:00.000Z"
INF = float("inf")


# ------------------------------------------------------------------ message builders (Person A's format)
def det(track, cls="bottle", conf=0.8, state="visible", bbox=(0.4, 0.5, 0.5, 0.7), **extra):
    o = {"class": cls, "state": state,
         "confidence": {"value": conf, "kind": "detector_score", "method": "YOLO-World class score"}}
    if track is not None:
        o["track_id"] = track
    if bbox is not None:
        o["bbox"] = list(bbox)
    o.update(extra)
    return o


def obs(n, t, *objects, sid=SID, component="tracker"):
    return {"schema_version": "1.0", "msg_id": f"obs-{n:06d}", "msg_type": "observation", "session_id": sid,
            "source": {"module": "perception", "component": component, "model": "yolo_world_ego.pt"},
            "video_t_s": t, "t_sent_wall": WALL, "provenance": "observed",
            "frame_ref": {"frame_id": int(round(t * 30))}, "objects": list(objects)}


def vobj(track, cls="bottle", text="on the desk", **extra):
    o = {"class": cls, "state": "visible", "description": f"a {cls}",
         "location": {"location_id": "unknown", "relation": "ON", "basis": "vlm_text", "text": text}}
    if track is not None:
        o["track_id"] = track
    o.update(extra)
    return o


def vlm(n, t, request, *objects, sid=SID):
    return {"schema_version": "1.0", "msg_id": f"obs-{n:06d}", "msg_type": "observation", "session_id": sid,
            "source": {"module": "perception", "component": "vlm", "model": "qwen2.5vl:3b"},
            "video_t_s": t, "t_sent_wall": WALL, "provenance": "vlm_interpreted",
            "frame_ref": {"frame_id": int(round(t * 30)), "image_uri": f"frames/f{n:06d}.jpg"},
            "request_ref": request, "objects": list(objects)}


def event(n, t, etype, *refs, vlm_requested=False, evidence=None, sid=SID, priority=0.5, **extra):
    d = {"schema_version": "1.0", "msg_id": f"ev-{n:06d}", "msg_type": "event", "session_id": sid,
         "source": {"module": "perception", "component": "event_engine"}, "video_t_s": t, "t_sent_wall": WALL,
         "event_type": etype, "dedup_key": f"{refs[0] if refs else 'scene'}|{etype}|unknown",
         "objects": list(refs), "priority": priority, "vlm_requested": vlm_requested,
         "frame_refs": [{"frame_id": int(round(t * 30))}], "evidence": evidence if evidence is not None else {}}
    d.update(extra)
    return d


def appeared(n, t, track, sid=SID):
    return event(n, t, "object_appeared", f"track:{track}", sid=sid,
                 to_location={"location_id": "unknown", "relation": "UNKNOWN", "basis": "unknown"})


def gone(n, t, track, decided=None, vlm_requested=False, end="uncertain_disappearance", sid=SID):
    ev = {} if end is None else {"track_end": end}
    if decided is not None:
        ev["decided_at_video_t_s"] = decided
    return event(n, t, "object_disappeared", f"track:{track}", vlm_requested=vlm_requested, evidence=ev,
                 sid=sid, priority=0.5)


def scene(n, t, vlm_requested=True, sid=SID):
    return event(n, t, "scene_change", vlm_requested=vlm_requested, sid=sid,
                 evidence={"trigger_reason": "settled", "peak_change_score": 0.31})


def status(n, t, state, sid=SID):
    return {"schema_version": "1.0", "msg_id": f"st-{n:06d}", "msg_type": "sensor_status", "session_id": sid,
            "source": {"module": "perception", "component": "capture"}, "video_t_s": t,
            "camera": {"state": state, "fps": 30.0, "dropped_frames": 0}}


def error(n, t, code, related=None, sid=SID, component="vlm", detail=None):
    d = {"schema_version": "1.0", "msg_id": f"err-{n:06d}", "msg_type": "error", "session_id": sid,
         "source": {"module": "perception", "component": component}, "video_t_s": t,
         "code": code, "severity": "warning", "recoverable": True}
    if related is not None:
        d["related_msg_id"] = related
    if detail is not None:
        d["detail"] = detail
    return d


def resent(d, n, wall="2026-12-05T10:00:09.000Z"):
    """An exact re-send of message d: same content under a new msg_id (same prefix, number n) and a later send
    time. Stage 2.3 deduplication treats it as the same report."""
    d = copy.deepcopy(d)
    d["msg_id"] = f"{d['msg_id'].split('-')[0]}-{n:06d}"
    if "t_sent_wall" in d:
        d["t_sent_wall"] = wall
    return d


def differ(d, **changes):
    """A copy of message d with some top-level fields changed (a similar, but different, report)."""
    d = copy.deepcopy(d)
    d.update(changes)
    return d


DUPLICATE_CODES = ("duplicate_observation", "duplicate_vlm_answer", "duplicate_event")


def times(d, **capture):
    """Replace a message's capture time(s); None removes nothing extra (video_t_s is always removed first)."""
    d = copy.deepcopy(d)
    d.pop("video_t_s", None)
    d.update({k: v for k, v in capture.items() if v is not None})
    return d


def run(*msgs):
    res = ingest_lines(json.dumps(m) for m in msgs)
    assert not res.rejected, res.rejected
    return res, build_graph(res)


def tk(track, instance=1, sid=SID):
    return TrackKey(sid, track, instance)


def codes(report, msg_id=None):
    return [i.code for i in report.issues if msg_id is None or i.msg_id == msg_id]


def outcome(report, msg_id):
    return [m.outcome for m in report.messages if m.msg_id == msg_id][0]


class Base(unittest.TestCase):
    def assert_accounting(self, res, report):
        """Every accepted message exactly once with one outcome; every item represented or explained."""
        self.assertEqual(sorted((m.session_id, m.msg_id) for m in report.messages),
                         sorted(a.key for a in res.accepted))
        self.assertEqual(sum(report.summary()["outcomes"].values()), len(res.accepted))
        for m in report.messages:
            self.assertIn(m.outcome, OUTCOMES)
            if m.outcome == "none":
                self.assertTrue(m.issues, m)
            if m.outcome == "partial":
                self.assertTrue(any(ISSUE_CODES[c][1] for c in m.issues), m)
        for item in report.objects + report.event_refs:
            self.assertTrue(item.represented or item.issues, item)
        n_obj = sum(len(a.msg.objects) for a in res.accepted if a.msg.msg_type == "observation")
        n_ref = sum(len(a.msg.objects) for a in res.accepted if a.msg.msg_type == "event")
        self.assertEqual((len(report.objects), len(report.event_refs)), (n_obj, n_ref))
        position = {(m.session_id, m.msg_id): n for n, m in enumerate(report.messages)}
        for items in (report.objects, report.event_refs):
            ids = [(position[(i.session_id, i.msg_id)], i.index) for i in items]
            self.assertEqual(ids, sorted(set(ids)), "one outcome per item, in message order")

    def assert_report_matches_graph(self, graph, report):
        """Every report counter agrees with what is actually in the graph."""
        nodes = Counter(type(n).__name__ for n in graph.nodes())
        edges = Counter(e.type for e in graph.edges())
        sightings = [n for n in graph.nodes() if isinstance(n.key, SightingKey)]
        self.assertEqual(dict(report.graph_counts["nodes_by_kind"]), dict(nodes))
        self.assertEqual(dict(report.graph_counts["edges_by_type"]), dict(edges))
        # a repeated report (Stage 2.3 deduplication) is represented by the first report's sighting / track
        first = [o for o in report.objects if o.represented and not set(DUPLICATE_CODES) & set(o.issues)]
        self.assertEqual(len(first), nodes["SightingNode"])
        self.assertEqual({o.target for o in report.objects if o.represented}, {str(n.key) for n in sightings})
        self.assertEqual(len({(r.msg_id, r.target) for r in report.event_refs
                              if r.represented and "duplicate_event" not in r.issues}), edges["ABOUT"])
        self.assertEqual(edges["EVENT_DUPLICATE_OF"], sum("duplicate_event" in m.issues for m in report.messages))
        self.assertEqual(edges["ANSWER_DUPLICATE_OF"],
                         sum("duplicate_vlm_answer" in m.issues for m in report.messages))
        self.assertEqual([t.key for t in report.tracks],
                         [str(n.key) for n in graph.nodes() if isinstance(n.key, TrackKey)])
        self.assertEqual(sum(a.in_graph for a in report.vlm_answers), nodes["VlmAnswerNode"])
        self.assertEqual(len(report.linked_vlm_answers), edges["ANSWERS"])
        self.assertEqual(edges["IN_ANSWER"], sum(n.provenance == "vlm_interpreted" for n in sightings))
        self.assertEqual(nodes["EventNode"], sum(1 for m in report.messages if m.msg_type == "event"
                                                 and m.outcome in ("full", "partial")))
        expected_complete = (all(m.outcome in ("full", "diagnostic") for m in report.messages)
                             and all(i.represented for i in report.objects + report.event_refs)
                             and not any(i.data_lost and i.msg_id is None for i in report.issues))
        self.assertEqual(report.complete, expected_complete)
        self.assertEqual(report.complete, not report.incomplete_reasons)
        self.assertEqual(report.ok, report.error_count == 0)

    def assert_graph_integrity(self, graph):
        idents = [(e.type, e.source, e.target) for e in graph.edges()]
        self.assertEqual(len(idents), len(set(idents)), "duplicate relationship")
        keys = [n.key for n in graph.nodes()]
        self.assertEqual(len(keys), len(set(keys)), "duplicate node id")
        for e in graph.edges():
            self.assertEqual(e.source.session_id, e.target.session_id, f"cross-session edge {e}")
            if e.type == "ANSWERS":
                answer, ev = graph.get(e.source), graph.get(e.target)
                self.assertEqual(e.target.msg_id, answer.request_ref)
                self.assertTrue(ev.vlm_requested)
            if e.type == "IN_ANSWER":
                self.assertEqual(e.source.msg_id, e.target.msg_id)
                self.assertEqual(graph.get(e.source).provenance, "vlm_interpreted")
            if e.type in ("EVENT_DUPLICATE_OF", "ANSWER_DUPLICATE_OF"):
                self.assertEqual(graph.edges_from(e.target, e.type), [], "a duplicate of a duplicate")
                self.assertEqual(graph.edges_from(e.source, "ABOUT"), [], "a duplicate event applied again")


# ------------------------------------------------------------------ basic mapping
class ObservationMappingTests(Base):
    def test_one_observation_one_object(self):
        res, b = run(obs(1, 1.0, det(7)))
        g, r = b.graph, b.report
        tr = g.get(tk(7))
        self.assertEqual((tr.first_seen, tr.last_seen, tr.status, tr.label, tr.closed),
                         (1.0, 1.0, "visible", "bottle", False))
        self.assertEqual([(c.t, c.status, c.cause_msg_id) for c in tr.status_history], [(1.0, "visible", "obs-000001")])
        self.assertEqual(tr.class_votes, (("bottle", 0.8),))
        s = g.get(SightingKey(SID, "obs-000001", tk(7)))
        self.assertEqual((s.t, s.provenance, s.cls, s.state, s.source_component, s.confidence_value,
                          s.confidence_kind, s.bbox),
                         (1.0, "observed", "bottle", "visible", "tracker", 0.8, "detector_score", (0.4, 0.5, 0.5, 0.7)))
        self.assertEqual(dict(s.meta), {
            "capture_times": {"video_t_s": 1.0}, "source_component": "tracker", "source_model": "yolo_world_ego.pt",
            "t_sent_wall": WALL, "frame_id": 30, "object_index": 0, "confidence_method": "YOLO-World class score"})
        self.assertEqual(outcome(r, "obs-000001"), "full")
        self.assertEqual(r.objects[0].target, str(SightingKey(SID, "obs-000001", tk(7))))
        self.assertEqual(r.issues, ())
        self.assertEqual(r.counts["location_unknown_not_claimed"], 1)
        self.assert_accounting(res, r)

    def test_multiple_objects_in_one_observation_are_independent(self):
        res, b = run(obs(1, 1.0, det(1, "dustbin"), det(2, "notebook"), det(3, "book")))
        g = b.graph
        self.assertEqual([t.key for t in g.tracks_in(SID)], [tk(1), tk(2), tk(3)])
        self.assertEqual([g.get(tk(i)).label for i in (1, 2, 3)], ["dustbin", "notebook", "book"])
        self.assertEqual([g.get(SightingKey(SID, "obs-000001", tk(i))).meta["object_index"] for i in (1, 2, 3)],
                         [0, 1, 2])
        self.assertEqual(outcome(b.report, "obs-000001"), "full")

    def test_empty_detector_observation_is_reported(self):
        res, b = run(obs(1, 1.0))
        self.assertEqual(outcome(b.report, "obs-000001"), "none")
        self.assertEqual(codes(b.report), ["empty_detector_observation"])
        self.assertEqual(len(b.graph.nodes()), 1)  # the session only
        # the negative evidence ("looked, saw nothing") has no node, so the build is not complete
        self.assertEqual((b.report.ok, b.report.complete, b.report.incomplete_reasons),
                         (True, False, {"empty_detector_observation": 1}))
        self.assert_accounting(res, b.report)

    def test_zero_confidence_is_kept_but_does_not_vote(self):
        res, b = run(obs(1, 1.0, det(7, conf=0.0)), obs(2, 2.0, det(7, conf=0.6)))
        s = b.graph.get(SightingKey(SID, "obs-000001", tk(7)))
        self.assertEqual(s.confidence_value, 0.0)
        self.assertEqual(b.graph.get(tk(7)).class_votes, (("bottle", 0.6),))
        self.assertEqual(b.graph.get(tk(7)).first_seen, 1.0)  # still a detection
        self.assertEqual(codes(b.report), ["zero_confidence_no_class_vote"])
        self.assertEqual(outcome(b.report, "obs-000001"), "full")

    def test_object_without_track_id_is_reported_and_others_kept(self):
        res, b = run(obs(1, 1.0, det(7), det(None, "keys", object_id="obj_keys_01"), det(8)))
        r = b.report
        self.assertEqual(outcome(r, "obs-000001"), "partial")
        bad = [i for i in r.issues if i.code == "object_without_track_id"]
        self.assertEqual([(i.msg_id, i.ref, i.severity) for i in bad], [("obs-000001", "objects[1]", "warning")])
        self.assertEqual([o.represented for o in r.objects], [True, False, True])
        self.assertEqual(r.objects[1].ref, "object_id:obj_keys_01")
        self.assertEqual({t.key.track_id for t in b.graph.tracks_in(SID)}, {7, 8})
        self.assertEqual(r.unsupported_fields["object.object_id (no track_id)"], 1)
        res2, b2 = run(obs(1, 1.0, det(None, object_id="obj_keys_01")))
        self.assertEqual(outcome(b2.report, "obs-000001"), "none")
        self.assert_accounting(res, r)

    def test_duplicate_track_ids_in_one_observation(self):
        res, b = run(obs(1, 1.0, det(7, "bottle"), det(8), det(7, "cup")))
        r = b.report
        self.assertEqual(codes(r), ["duplicate_track_in_message", "duplicate_track_in_message"])
        self.assertEqual([o.represented for o in r.objects], [False, True, False])
        self.assertNotIn(tk(7), b.graph)  # neither copy is trusted
        self.assertIn(SightingKey(SID, "obs-000001", tk(8)), b.graph)
        self.assertEqual(outcome(r, "obs-000001"), "partial")

    def test_unknown_class_is_kept_verbatim(self):
        res, b = run(obs(1, 1.0, det(7, "mystery_gadget")))
        self.assertEqual(b.graph.get(tk(7)).label, "mystery_gadget")
        self.assertEqual(b.report.issues, ())

    def test_detector_location_claim_and_unknown_location(self):
        loc = {"location_id": "loc_table_1", "relation": "ON", "basis": "detector_geometry"}
        res, b = run(obs(1, 1.0, det(7, location=loc), det(8)))
        c = b.graph.get(LocationClaimKey(SID, "obs-000001", tk(7)))
        self.assertEqual((c.location_id, c.relation, c.basis, c.text), ("loc_table_1", "ON", "detector_geometry", None))
        self.assertNotIn(LocationClaimKey(SID, "obs-000001", tk(8)), b.graph)
        self.assertEqual(b.report.counts["location_unknown_not_claimed"], 1)

    def test_not_seen_detector_states_move_nothing(self):
        res, b = run(obs(1, 1.0, det(7)), obs(2, 4.0, det(7, state="lost", bbox=None)))
        tr = b.graph.get(tk(7))
        self.assertEqual((tr.first_seen, tr.last_seen, len(tr.status_history)), (1.0, 1.0, 1))
        self.assertEqual(tr.class_votes, (("bottle", 0.8),))
        self.assertEqual(b.graph.get(SightingKey(SID, "obs-000002", tk(7))).state, "lost")
        self.assertEqual(codes(b.report), ["detector_state_not_seen"])

    def test_each_message_type(self):
        res, b = run(appeared(1, 0.5, 7), obs(1, 1.0, det(7)), scene(2, 2.0), vlm(2, 2.0, "ev-000002", vobj(7)),
                     status(1, 2.5, "ok"), error(1, 3.0, "DETECTOR_FAILED", component="detector"))
        r = b.report
        self.assertEqual({m.msg_id: m.outcome for m in r.messages}, {
            "ev-000001": "full", "obs-000001": "full", "ev-000002": "full", "obs-000002": "full",
            "st-000001": "diagnostic", "err-000001": "diagnostic"})
        self.assertEqual((r.accepted, r.represented, r.partial, r.unrepresented, r.diagnostic), (6, 4, 0, 0, 2))
        self.assert_accounting(res, r)
        self.assert_graph_integrity(b.graph)

    def test_candidate_identity_is_kept_but_never_merges_tracks(self):
        ident = {"value": 0.7, "kind": "heuristic", "method": "appearance match"}
        res, b = run(obs(1, 1.0, det(7, object_id="obj_keys_01", identity_confidence=ident),
                         det(9, object_id="obj_keys_01")))
        g, r = b.graph, b.report
        self.assertEqual([t.key for t in g.tracks_in(SID)], [tk(7), tk(9)])  # same object_id, two tracks
        meta = g.get(SightingKey(SID, "obs-000001", tk(7))).meta
        self.assertEqual((meta["object_id"], dict(meta["identity_confidence"])), ("obj_keys_01", ident))
        self.assertEqual((r.uninterpreted_fields["object.object_id"],
                          r.uninterpreted_fields["object.identity_confidence"]), (2, 1))
        self.assertEqual(outcome(r, "obs-000001"), "full")

    def test_detector_and_vlm_sightings_of_one_frame_stay_separate(self):
        res, b = run(obs(1, 2.0, det(7)), scene(1, 2.0), vlm(2, 2.0, "ev-000001", vobj(7, "cup")))
        seen_in = [e.source for e in b.graph.edges_to(tk(7), "SEEN_IN")]
        self.assertEqual(seen_in, [SightingKey(SID, "obs-000001", tk(7)), SightingKey(SID, "obs-000002", tk(7))])
        self.assertEqual([b.graph.get(k).provenance for k in seen_in], ["observed", "vlm_interpreted"])
        self.assertEqual(b.graph.get(tk(7)).class_votes, (("bottle", 0.8),))  # the VLM's "cup" never votes


# ------------------------------------------------------------------ sessions and time bases
class SessionTests(Base):
    def test_supported_and_unsupported_sessions_together(self):
        wall_only = times(obs(1, 0.0, det(7), sid=SID2), t_capture_wall=WALL)
        s3 = "run-mixed"
        mixed = [times(obs(1, 0.0, det(7), sid=s3), video_t_s=1.0),
                 times(gone(1, 0.0, 7, sid=s3), t_capture_mono_ns=5)]
        res, b = run(obs(1, 1.0, det(7)), wall_only, *mixed, times(status(1, 0.0, "disconnected", sid=SID2),
                                                                   t_capture_wall=WALL))
        r = b.report
        self.assertEqual(r.unsupported_sessions, {SID2: "wall_time_only", s3: "mixed_time_fields"})
        self.assertEqual(r.unsupported_sessions, res.unsupported_sessions())
        self.assertEqual([n.key for n in b.graph.nodes() if isinstance(n.key, SessionKey)], [SessionKey(SID)])
        self.assertIn(tk(7), b.graph)  # the valid session was built
        for m in r.messages:
            if m.session_id != SID and m.msg_type != "sensor_status":
                self.assertEqual((m.outcome, m.issues), ("none", ("session_unsupported",)))
        self.assertEqual(outcome(r, "st-000001"), "diagnostic")
        self.assertEqual([i.represented for i in r.objects if i.session_id != SID], [False, False])
        self.assertEqual([i.issues for i in r.event_refs], [("session_unsupported",)])
        self.assertEqual(sorted(i.session_id for i in r.issues if i.code == "session_unsupported"),
                         sorted([s3, SID2]))
        self.assertEqual(r.camera_gaps_unavailable, {SID2: "wall_time_only"})
        self.assertIn("camera_gaps_unavailable", codes(r))
        self.assert_accounting(res, r)

    def test_video_session(self):
        res, b = run(obs(1, 1.5, det(7)))
        self.assertEqual(b.graph.get(SessionKey(SID)).time_basis, "video_t_s")
        self.assertEqual(b.report.sessions[0].time_basis, "video_t_s")

    def test_monotonic_session_keeps_integer_nanoseconds(self):
        res, b = run(times(obs(1, 0.0, det(7)), t_capture_mono_ns=1_000_000_001),
                     times(obs(2, 0.0, det(7)), t_capture_mono_ns=2_000_000_003),
                     times(gone(1, 0.0, 7, decided=9.0), t_capture_mono_ns=2_000_000_003))
        g = b.graph
        self.assertEqual(g.get(SessionKey(SID)).time_basis, "t_capture_mono_ns")
        tr = g.get(tk(7))
        self.assertEqual((tr.first_seen, tr.last_seen, tr.closed), (1_000_000_001, 2_000_000_003, True))
        self.assertIsInstance(tr.last_seen, int)
        self.assertIsNone(g.get(EventKey(SID, "ev-000001")).decided_at)  # a video time is never used here
        self.assertEqual(codes(b.report), ["decided_at_unavailable"])

    def test_both_capture_fields_use_the_session_basis_and_keep_the_other(self):
        res, b = run(times(obs(1, 0.0, det(7)), video_t_s=1.0, t_capture_mono_ns=5_000),
                     times(obs(2, 0.0, det(7)), video_t_s=2.0, t_capture_mono_ns=6_000))
        s = b.graph.get(SightingKey(SID, "obs-000002", tk(7)))
        self.assertEqual(s.t, 2.0)
        self.assertEqual(dict(s.meta["capture_times"]), {"video_t_s": 2.0, "t_capture_mono_ns": 6_000})
        self.assertEqual(b.report.uninterpreted_fields["capture_times.t_capture_mono_ns"], 2)
        self.assertEqual(b.report.issues, ())

    def test_disagreeing_capture_clocks_are_reported(self):
        res, b = run(times(obs(1, 0.0, det(7)), video_t_s=1.0, t_capture_mono_ns=9_000),
                     times(obs(2, 0.0, det(7)), video_t_s=2.0, t_capture_mono_ns=5_000))
        self.assertEqual(codes(b.report), ["capture_clocks_disagree"])
        self.assertEqual(b.graph.get(tk(7)).last_seen, 2.0)  # the session basis decides

    def test_same_ids_in_two_sessions_never_link(self):
        res, b = run(obs(1, 1.0, det(7)), obs(1, 1.0, det(7), sid=SID2), gone(1, 1.0, 7, vlm_requested=True),
                     scene(1, 1.0, sid=SID2), vlm(2, 1.0, "ev-000001", vobj(7), sid=SID2))
        g = b.graph
        self.assertTrue(g.get(tk(7)).closed)
        self.assertFalse(g.get(tk(7, sid=SID2)).closed)
        self.assertEqual([e.target for e in g.edges_from(VlmAnswerKey(SID2, "obs-000002"), "ANSWERS")],
                         [EventKey(SID2, "ev-000001")])
        self.assertIn(SightingKey(SID2, "obs-000002", tk(7, sid=SID2)), g)
        self.assert_graph_integrity(g)


# ------------------------------------------------------------------ VLM
class VlmTests(Base):
    def closed_track_with_answer(self):
        # the VLM answer is sent last but describes the frame at 2.0 (the disappearance's last-seen moment)
        return run(obs(1, 1.0, det(7)), obs(2, 2.0, det(7)), gone(1, 2.0, 7, decided=6.0, vlm_requested=True),
                   obs(3, 3.0, det(8)), vlm(4, 2.0, "ev-000001", vobj(7, "cup", text="on the wooden table")))

    def test_answer_to_a_closed_track_is_linked_to_its_exact_request(self):
        res, b = self.closed_track_with_answer()
        g, r = b.graph, b.report
        akey = VlmAnswerKey(SID, "obs-000004")
        a = g.get(akey)
        self.assertEqual((a.t, a.request_ref, a.object_count, a.provenance), (2.0, "ev-000001", 1, "vlm_interpreted"))
        self.assertEqual((a.meta["image_uri"], a.meta["t_sent_wall"], a.meta["source_model"]),
                         ("frames/f000004.jpg", WALL, "qwen2.5vl:3b"))
        sk = SightingKey(SID, "obs-000004", tk(7))
        s = g.get(sk)
        self.assertEqual((s.t, s.provenance, s.cls, s.description), (2.0, "vlm_interpreted", "cup", "a cup"))
        self.assertEqual([e.target for e in g.edges_from(sk, "IN_ANSWER")], [akey])
        self.assertEqual([e.target for e in g.edges_from(akey, "ANSWERS")], [EventKey(SID, "ev-000001")])
        claim = g.get(LocationClaimKey(SID, "obs-000004", tk(7)))
        self.assertEqual((claim.basis, claim.relation, claim.text), ("vlm_text", "ON", "on the wooden table"))
        tr = g.get(tk(7))
        self.assertEqual((tr.closed, tr.last_seen, tr.status, tr.class_votes),
                         (True, 2.0, "not_currently_visible", (("bottle", 1.6),)))
        self.assertEqual([(q.status, q.answers) for q in r.vlm_requests], [("answered", ("obs-000004",))])
        self.assertEqual(outcome(r, "obs-000004"), "full")
        self.assertEqual(codes(r), [])
        self.assert_graph_integrity(g)

    def test_delayed_answer_is_processed_at_its_capture_time(self):
        res, b = self.closed_track_with_answer()
        self.assertGreaterEqual(res.out_of_order, 1)
        order = [m.msg_id for m in b.report.messages]
        self.assertEqual(order, [a.msg.msg_id for a in res.in_capture_order(SID)])
        self.assertLess(order.index("obs-000004"), order.index("obs-000003"))

    def test_empty_answer_is_an_answer_not_an_unanswered_request(self):
        res, b = run(obs(1, 1.0, det(7)), scene(1, 7.0718), vlm(98, 7.0718, "ev-000001"))
        r = b.report
        a = b.graph.get(VlmAnswerKey(SID, "obs-000098"))
        self.assertEqual(a.object_count, 0)
        self.assertEqual([e.target for e in b.graph.edges_from(a.key, "ANSWERS")], [EventKey(SID, "ev-000001")])
        self.assertEqual([(q.status, q.answers, q.empty_answers) for q in r.vlm_requests],
                         [("answered", ("obs-000098",), ("obs-000098",))])
        self.assertEqual(r.unanswered_vlm_requests, [])
        self.assertEqual([x.msg_id for x in r.empty_vlm_answers], ["obs-000098"])
        self.assertEqual(outcome(r, "obs-000098"), "full")
        self.assertEqual(codes(r), ["empty_vlm_answer"])

    def test_late_answer_never_changes_newer_detector_state(self):
        res, b = run(obs(1, 1.0, det(7)), obs(2, 2.0, det(7)), obs(3, 5.0, det(7)), scene(1, 1.5), scene(2, 9.0),
                     vlm(4, 9.0, "ev-000002", vobj(7, "cup")), vlm(5, 1.5, "ev-000001", vobj(7, "cup")))
        tr = b.graph.get(tk(7))
        self.assertEqual((tr.first_seen, tr.last_seen), (1.0, 5.0))
        self.assertEqual([(c.t, c.status) for c in tr.status_history], [(1.0, "visible")])
        self.assertEqual([c for c, _ in tr.class_votes], ["bottle"])  # the VLM's "cup" never votes
        self.assertAlmostEqual(tr.class_votes[0][1], 2.4)  # three detector votes only
        for msg, t in (("obs-000005", 1.5), ("obs-000004", 9.0)):
            self.assertEqual(b.graph.get(SightingKey(SID, msg, tk(7))).t, t)

    def test_answer_outside_a_closed_track_window_is_not_attached(self):
        res, b = run(obs(1, 1.0, det(7)), obs(2, 2.0, det(7)), gone(1, 2.0, 7), scene(2, 4.0),
                     vlm(3, 4.0, "ev-000002", vobj(7)))
        self.assertNotIn(SightingKey(SID, "obs-000003", tk(7)), b.graph)
        self.assertEqual(codes(b.report, "obs-000003"), ["vlm_object_unresolved"])
        self.assertEqual(b.graph.get(tk(7)).last_seen, 2.0)
        self.assertEqual(outcome(b.report, "obs-000003"), "partial")

    def test_vlm_object_without_a_detector_track_creates_no_track(self):
        res, b = run(scene(1, 1.0), vlm(1, 1.0, "ev-000001", vobj(99)))
        self.assertEqual(b.graph.tracks_in(SID), [])
        self.assertIn(VlmAnswerKey(SID, "obs-000001"), b.graph)
        self.assertEqual(len(b.graph.edges_from(VlmAnswerKey(SID, "obs-000001"), "ANSWERS")), 1)
        self.assertEqual(codes(b.report), ["vlm_object_unresolved"])
        self.assertEqual(outcome(b.report, "obs-000001"), "partial")
        self.assert_accounting(res, b.report)

    def test_answer_links_only_to_the_exact_request_ref(self):
        res, b = run(scene(1, 3.0), scene(2, 3.0), vlm(1, 3.0, "ev-000002"))
        self.assertEqual([e.target for e in b.graph.edges_from(VlmAnswerKey(SID, "obs-000001"), "ANSWERS")],
                         [EventKey(SID, "ev-000002")])
        self.assertEqual({q.event_msg_id: q.status for q in b.report.vlm_requests},
                         {"ev-000001": "unanswered", "ev-000002": "answered"})

    def test_invalid_request_refs(self):
        res, b = run(obs(1, 1.0, det(7)), scene(1, 1.0, vlm_requested=False), scene(50, 1.0, sid=SID2),
                     vlm(2, 1.0, "ev-999999"), vlm(3, 1.0, "obs-000001"), vlm(4, 1.0, "ev-000001"),
                     vlm(5, 1.0, "ev-000050"))
        r = b.report
        self.assertEqual({a.msg_id: a.issue for a in r.unmatched_vlm_answers}, {
            "obs-000002": "request_ref_unknown", "obs-000003": "request_ref_not_event",
            "obs-000004": "request_ref_not_requested", "obs-000005": "request_ref_other_session"})
        self.assertEqual([e for e in b.graph.edges() if e.type == "ANSWERS"], [])
        self.assertEqual({a.msg_id for a in r.unmatched_vlm_answers}, {a.msg.msg_id for a in res.orphan_vlm_answers})
        for m in ("obs-000002", "obs-000003", "obs-000004", "obs-000005"):
            self.assertEqual(outcome(r, m), "partial")  # the answer node is stored, the link is not
            self.assertIn(VlmAnswerKey(SID, m), b.graph)
        self.assert_accounting(res, r)

    def test_duplicate_answers_are_both_kept_and_flagged(self):
        res, b = run(obs(1, 1.0, det(7)), scene(1, 1.0), vlm(2, 1.0, "ev-000001", vobj(7)),
                     vlm(3, 1.0, "ev-000001", vobj(7, "cup")))
        r = b.report
        self.assertEqual(len(b.graph.edges_to(EventKey(SID, "ev-000001"), "ANSWERS")), 2)
        self.assertEqual([(a.msg_id, a.linked, a.repeated) for a in r.vlm_answers],
                         [("obs-000002", True, False), ("obs-000003", True, True)])
        self.assertEqual([a.msg_id for a in r.duplicate_vlm_answers], [a.msg.msg_id for a in res.repeated_vlm_answers])
        self.assertEqual(codes(r), ["repeated_vlm_answer"])

    def test_failed_unanswered_and_answered_after_failure(self):
        res, b = run(scene(1, 1.0), scene(2, 2.0), scene(3, 3.0),
                     error(1, 1.0, "VLM_TIMEOUT", "ev-000001"), error(2, 3.0, "VLM_BAD_JSON", "ev-000003"),
                     vlm(1, 3.0, "ev-000003"))
        r = b.report
        by = {q.event_msg_id: q for q in r.vlm_requests}
        self.assertEqual((by["ev-000001"].status, by["ev-000001"].failures), ("failed", (("err-000001", "VLM_TIMEOUT"),)))
        self.assertEqual(by["ev-000002"].status, "unanswered")
        self.assertEqual((by["ev-000003"].status, by["ev-000003"].answers, by["ev-000003"].failures),
                         ("answered", ("obs-000001",), (("err-000002", "VLM_BAD_JSON"),)))
        self.assertEqual([(q.session_id, q.event_msg_id) for q in r.unanswered_vlm_requests], res.unanswered_requests)
        self.assertEqual(codes(r, "err-000001"), ["vlm_request_failed"])
        # the only answer to ev-000003 came after its failure: accounted separately, not as a duplicate
        self.assertEqual([(a.msg_id, a.repeated, a.after_failure) for a in r.vlm_answers],
                         [("obs-000001", False, True)])
        self.assertEqual(codes(r, "obs-000001"), ["empty_vlm_answer", "vlm_answer_after_failure"])

    def test_answer_to_an_event_that_failed_to_build(self):
        original = MemoryGraph.add_event

        def failing(graph, key, *args, **kwargs):
            if key.msg_id == "ev-000001":
                raise GraphError("injected failure")
            return original(graph, key, *args, **kwargs)

        with mock.patch.object(MemoryGraph, "add_event", failing):
            res, b = run(scene(1, 1.0), vlm(1, 1.0, "ev-000001"))
        r = b.report
        self.assertNotIn(EventKey(SID, "ev-000001"), b.graph)
        self.assertIn(VlmAnswerKey(SID, "obs-000001"), b.graph)  # the answer itself is still stored
        self.assertEqual(codes(r, "obs-000001"), ["empty_vlm_answer", "request_ref_event_missing"])
        self.assertEqual([(q.status, q.answers) for q in r.vlm_requests], [("not_built", ())])  # nothing linked
        self.assertEqual([(a.in_graph, a.linked, a.issue) for a in r.vlm_answers],
                         [(True, False, "request_ref_event_missing")])
        self.assertEqual((outcome(r, "ev-000001"), outcome(r, "obs-000001")), ("none", "partial"))
        self.assertEqual([i.code for i in r.graph_failures], ["build_failure"])
        self.assert_accounting(res, r)

    def test_graph_answers_match_ingestion_links(self):
        res, b = run(obs(1, 1.0, det(7)), scene(1, 1.0), scene(2, 2.0), vlm(2, 1.0, "ev-000001", vobj(7)),
                     vlm(3, 1.0, "ev-000001"), vlm(4, 2.0, "ev-000002"), vlm(5, 2.0, "ev-404"))
        linked = {(e.source.session_id, e.source.msg_id) for e in b.graph.edges() if e.type == "ANSWERS"}
        expected = {a.key for a in res.vlm_answers.values()} | {a.key for a in res.repeated_vlm_answers}
        self.assertEqual(linked, expected)


# ------------------------------------------------------------------ events
class EventTests(Base):
    def test_object_appeared(self):
        res, b = run(appeared(1, 0.0, 7), obs(1, 0.5004, det(7)))
        g = b.graph
        ev = g.get(EventKey(SID, "ev-000001"))
        self.assertEqual((ev.event_type, ev.t, ev.priority, ev.vlm_requested, ev.decided_at),
                         ("object_appeared", 0.0, 0.5, False, None))
        self.assertEqual((ev.meta["dedup_key"], ev.meta["t_sent_wall"], tuple(ev.meta["objects"])),
                         ("track:7|object_appeared|unknown", WALL, ("track:7",)))
        self.assertEqual(dict(ev.meta["to_location"]), {"location_id": "unknown", "relation": "UNKNOWN",
                                                        "basis": "unknown"})
        self.assertEqual([e.target for e in g.edges_from(ev.key, "ABOUT")], [tk(7)])
        self.assertEqual(g.get(tk(7)).first_seen, 0.5004)  # appearance time stays on the event
        self.assertEqual(codes(b.report), [])
        self.assertEqual(b.report.event_refs[0].target, str(tk(7)))

    def test_object_disappeared(self):
        res, b = run(obs(1, 1.0, det(7)), obs(2, 2.0, det(7)), gone(1, 2.0, 7, decided=6.0))
        tr = b.graph.get(tk(7))
        self.assertTrue(tr.closed)
        self.assertEqual([(c.t, c.status, c.cause_msg_id) for c in tr.status_history],
                         [(1.0, "visible", "obs-000001"), (2.0, "not_currently_visible", "ev-000001")])
        ev = b.graph.get(EventKey(SID, "ev-000001"))
        self.assertEqual((ev.decided_at, ev.evidence["track_end"]), (6.0, "uncertain_disappearance"))
        self.assertEqual([e.target for e in b.graph.edges_from(ev.key, "ABOUT")], [tk(7)])
        self.assertEqual([(t.key, t.closed_by) for t in b.report.closed_tracks], [(str(tk(7)), "ev-000001")])
        self.assertEqual(codes(b.report), [])

    def test_carried_out_of_view_and_unknown_track_end(self):
        res, b = run(obs(1, 1.0, det(7), det(8)), gone(1, 1.0, 7, decided=5.0, end="carried_out_of_view"),
                     gone(2, 1.0, 8, end=None))
        self.assertEqual(b.graph.get(tk(7)).status, "possibly_carried")
        self.assertEqual(b.graph.get(tk(8)).status, "not_currently_visible")
        self.assertEqual(codes(b.report, "ev-000002"), ["decided_at_unavailable", "unknown_track_end"])
        self.assertEqual(outcome(b.report, "ev-000002"), "full")

    def test_scene_change(self):
        res, b = run(scene(1, 2.0))
        ev = b.graph.get(EventKey(SID, "ev-000001"))
        self.assertEqual((ev.event_type, ev.vlm_requested, ev.evidence["trigger_reason"]),
                         ("scene_change", True, "settled"))
        self.assertEqual(b.graph.edges_from(ev.key), [])
        self.assertEqual(outcome(b.report, "ev-000001"), "full")

    def test_unknown_track_reference_keeps_the_event(self):
        res, b = run(gone(1, 2.0, 99, decided=6.0))
        self.assertIn(EventKey(SID, "ev-000001"), b.graph)
        self.assertEqual(b.graph.get(EventKey(SID, "ev-000001")).decided_at, 6.0)
        self.assertEqual(b.graph.tracks_in(SID), [])
        self.assertEqual(codes(b.report), ["track_ref_unresolved"])
        self.assertEqual(outcome(b.report, "ev-000001"), "partial")

    def test_unsupported_reference_and_event_types_without_rules(self):
        loc = {"location_id": "loc_table_1", "relation": "ON", "basis": "manual"}
        res, b = run(obs(1, 1.0, det(7)), event(1, 1.5, "object_moved", "track:7", from_location=loc),
                     event(2, 1.6, "expected_object_missing", "obj_keys_01"))
        g = b.graph
        self.assertEqual([e.target for e in g.edges_from(EventKey(SID, "ev-000001"), "ABOUT")], [tk(7)])
        self.assertEqual(g.get(tk(7)).status, "visible")  # no rule applied
        self.assertEqual(dict(g.get(EventKey(SID, "ev-000001")).meta["from_location"]), loc)
        self.assertEqual(codes(b.report, "ev-000001"), ["event_semantics_not_applied"])
        self.assertEqual(codes(b.report, "ev-000002"), ["event_semantics_not_applied", "track_ref_unsupported"])
        self.assertEqual(b.report.uninterpreted_fields["event.from_location"], 1)
        self.assertEqual(b.report.unsupported_fields["event.objects[] (not track:<n>)"], 1)

    def test_ambiguous_track_instance(self):
        # the event at 5.0 is sent before the detection at 5.0, so #1 closes and #2 starts at the same moment.
        # obs-000003 reports the same frame differently (Stage 2.3: an exact re-send would add nothing)
        res, b = run(obs(1, 1.0, det(7)), obs(2, 5.0, det(7)), gone(1, 5.0, 7, decided=9.0),
                     obs(3, 5.0, det(7, conf=0.7)), event(2, 5.0, "object_moved", "track:7"), scene(3, 5.0),
                     vlm(4, 5.0, "ev-000003", vobj(7)))
        r = b.report
        self.assertIn(tk(7, 2), b.graph)
        self.assertEqual(codes(r, "obs-000003"), ["conflicting_observation", "track_id_reused_after_close",
                                                  "detection_before_disappearance_decision"])
        self.assertEqual(codes(r, "ev-000002"), ["event_semantics_not_applied", "track_ref_ambiguous"])
        self.assertEqual(codes(r, "obs-000004"), ["vlm_object_ambiguous"])
        self.assertEqual(b.graph.edges_from(EventKey(SID, "ev-000002"), "ABOUT"), [])
        self.assert_accounting(res, r)

    def test_track_id_reuse_after_closure(self):
        res, b = run(obs(1, 1.0, det(7)), gone(1, 1.0, 7, decided=5.0), appeared(2, 7.0, 7),
                     obs(2, 7.5, det(7, "cup")))
        g = b.graph
        old, new = g.get(tk(7)), g.get(tk(7, 2))
        self.assertEqual((old.closed, old.label, old.last_seen), (True, "bottle", 1.0))
        self.assertEqual((new.closed, new.label, new.first_seen), (False, "cup", 7.5))
        self.assertEqual([e.target for e in g.edges_from(EventKey(SID, "ev-000002"), "ABOUT")], [tk(7, 2)])
        self.assertEqual(codes(b.report), ["track_id_reused_after_close"])
        self.assertEqual(len(b.report.track_id_reuse), 1)

    def test_repeated_appeared_and_repeated_disappearance(self):
        res, b = run(appeared(1, 0.0, 7), appeared(2, 0.1, 7), obs(1, 0.5, det(7)), gone(3, 0.5, 7),
                     differ(gone(4, 0.5, 7), priority=0.6))  # not a re-send: the priority differs
        self.assertEqual([t.key for t in b.graph.tracks_in(SID)], [tk(7)])
        self.assertEqual(codes(b.report, "ev-000002"), ["repeated_appeared_event"])
        self.assertEqual(codes(b.report, "ev-000004"), ["decided_at_unavailable", "repeated_disappearance"])
        self.assertEqual(len(b.graph.edges_to(tk(7), "ABOUT")), 4)

    def test_invalid_decided_at(self):
        res, b = run(obs(1, 2.0, det(1), det(2), det(3), det(4)), gone(1, 2.0, 1, decided="soon"),
                     gone(2, 2.0, 2, decided=1.0), gone(3, 2.0, 3, decided=INF), gone(4, 2.0, 4, decided=True))
        g, r = b.graph, b.report
        for n in (1, 2, 3, 4):
            self.assertIsNone(g.get(EventKey(SID, f"ev-{n:06d}")).decided_at)
            self.assertIn("decided_at_invalid", codes(r, f"ev-{n:06d}"))
            self.assertTrue(g.get(tk(n)).closed)  # the rest of the event is still applied
        self.assertEqual(g.get(EventKey(SID, "ev-000001")).evidence["decided_at_video_t_s"], "soon")  # kept raw
        self.assertNotIn("decided_at_video_t_s", g.get(EventKey(SID, "ev-000003")).evidence)  # non-finite: dropped
        self.assertEqual(outcome(r, "ev-000001"), "full")
        self.assertEqual(outcome(r, "ev-000003"), "partial")

    def test_non_finite_evidence_values_are_dropped_individually(self):
        ev = {"a": INF, "b": [1, float("nan"), 2], "c": {"d": -INF, "e": 1.5}, "ok": "x"}
        res, b = run(event(1, 1.0, "scene_change", evidence=ev))
        exported = {n["key"]: n for n in b.graph.to_dict()["nodes"]}[str(EventKey(SID, "ev-000001"))]
        self.assertEqual(exported["evidence"], {"b": [1, 2], "c": {"e": 1.5}, "ok": "x"})
        dropped = [i for i in b.report.issues if i.code == "evidence_value_dropped"]
        self.assertEqual([i.ref for i in dropped], ["evidence.a", "evidence.b[1]", "evidence.c.d"])
        self.assertEqual(outcome(b.report, "ev-000001"), "partial")
        self.assertEqual(b.report.unsupported_fields["event.evidence (non-finite number)"], 3)

    def test_detection_between_disappearance_and_decision(self):
        res, b = run(obs(1, 1.0, det(7)), obs(2, 2.0, det(7)), gone(1, 2.0, 7, decided=6.0), obs(3, 4.0, det(7)))
        self.assertEqual(b.graph.get(tk(7, 2)).first_seen, 4.0)
        self.assertEqual(codes(b.report, "obs-000003"),
                         ["track_id_reused_after_close", "detection_before_disappearance_decision"])


# ------------------------------------------------------------------ time, ordering, camera
class TimeAndCameraTests(Base):
    def test_same_timestamp_follows_ingestion_order(self):
        normal = run(obs(1, 1.0, det(7)), obs(2, 2.0, det(7)), gone(1, 2.0, 7, decided=6.0))[1]
        self.assertEqual([t.key for t in normal.graph.tracks_in(SID)], [tk(7)])
        self.assertEqual(normal.graph.get(tk(7)).last_seen, 2.0)
        # the event is SENT before the detection with the same capture time: send order breaks the tie, no
        # message-type sort is applied, and the contradiction is reported
        res, b = run(obs(1, 1.0, det(7)), gone(1, 2.0, 7, decided=6.0), obs(2, 2.0, det(7)))
        self.assertEqual([m.msg_id for m in b.report.messages], [a.msg.msg_id for a in res.in_capture_order(SID)])
        self.assertEqual([t.key for t in b.graph.tracks_in(SID)], [tk(7), tk(7, 2)])
        self.assertIn("detection_before_disappearance_decision", codes(b.report, "obs-000002"))

    def test_camera_gap_is_recorded_and_closes_nothing(self):
        res, b = run(obs(1, 1.0, det(7)), status(1, 3.0, "disconnected"),
                     error(1, 3.5, "CAMERA_DISCONNECTED", component="capture"), status(2, 6.0, "ok"),
                     obs(2, 7.0, det(7)), error(2, 8.0, "CAMERA_DISCONNECTED", component="capture"),
                     status(3, 9.0, "disconnected"))
        g, r = b.graph, b.report
        self.assertEqual(g.get(SessionKey(SID)).coverage_gaps,
                         (CoverageGap(3.0, 6.0, "video_t_s", "st-000001"), CoverageGap(9.0, None, "video_t_s", "st-000003")))
        tr = g.get(tk(7))
        self.assertEqual((tr.closed, tr.first_seen, tr.last_seen, len(tr.status_history), tr.status),
                         (False, 1.0, 7.0, 1, "visible"))
        self.assertEqual([t.key for t in g.tracks_in(SID)], [tk(7)])
        self.assertEqual([(x.start, x.end, x.cause_msg_id, x.recorded) for x in r.camera_gaps],
                         [(3.0, 6.0, "st-000001", True), (9.0, None, "st-000003", True)])
        self.assertEqual(codes(r), ["camera_error_without_gap"])  # err-000002 at 8.0 is outside every gap
        self.assertEqual([i.msg_id for i in r.issues], ["err-000002"])
        self.assertEqual([e for e in g.nodes() if isinstance(e.key, EventKey)], [])  # no event invented

    def test_disappearance_during_a_gap_is_flagged(self):
        res, b = run(obs(1, 1.0, det(7)), obs(2, 2.0, det(7)), status(1, 3.0, "disconnected"),
                     gone(1, 2.0, 7, decided=6.0), status(2, 8.0, "ok"))
        self.assertTrue(b.graph.get(tk(7)).closed)
        self.assertEqual(codes(b.report), ["disappearance_during_gap"])

    def test_gap_in_a_monotonic_session(self):
        res, b = run(times(obs(1, 0.0, det(7)), t_capture_mono_ns=10),
                     times(status(1, 0.0, "disconnected"), t_capture_mono_ns=20),
                     times(status(2, 0.0, "ok"), t_capture_mono_ns=35))
        self.assertEqual(b.graph.get(SessionKey(SID)).coverage_gaps, (CoverageGap(20, 35, "t_capture_mono_ns", "st-000001"),))


# ------------------------------------------------------------------ diagnostics
class DiagnosticsTests(Base):
    def test_sensor_status_and_errors_are_diagnostics_with_details(self):
        res, b = run(scene(1, 0.5), status(1, 0.0, "ok"), status(2, 1.0, "degraded"),
                     error(1, 1.0, "QUEUE_FULL", "ev-000009"),
                     error(2, 1.5, "DETECTOR_FAILED", component="detector", detail="cuda out of memory"),
                     error(3, 2.0, "INTERNAL", "ev-000001"), error(4, 2.5, "INTERNAL", component="tracker"),
                     error(5, 3.0, "VLM_BAD_JSON", "ev-777"))
        r = b.report
        self.assertEqual({m.msg_id: m.outcome for m in r.messages if m.msg_type != "event"},
                         {k: "diagnostic" for k in ("st-000001", "st-000002", "err-000001", "err-000002",
                                                    "err-000003", "err-000004", "err-000005")})
        self.assertEqual({m: codes(r, m) for m in ("st-000002", "err-000001", "err-000002", "err-000003",
                                                   "err-000004", "err-000005")}, {
            "st-000002": ["camera_degraded"], "err-000001": ["vlm_queue_full"], "err-000002": ["perception_error"],
            "err-000003": ["vlm_request_failed"], "err-000004": ["perception_error"],
            "err-000005": ["vlm_failure_unlinked"]})
        self.assertEqual(len(r.diagnostics), 7)
        d = {x.msg_id: x for x in r.diagnostics}
        self.assertEqual(d["err-000002"].details["detail"], "cuda out of memory")
        self.assertEqual(d["st-000002"].details["camera"]["state"], "degraded")
        self.assertEqual(d["st-000001"].t, 0.0)
        self.assertEqual([q.status for q in r.vlm_requests], ["failed"])
        self.assertEqual([type(n).__name__ for n in b.graph.nodes()], ["SessionNode", "EventNode"])
        self.assert_accounting(res, r)

    def test_summary_counts_and_report_export(self):
        res, b = run(obs(1, 1.0, det(7), det(None, object_id="x")), gone(1, 1.0, 7, vlm_requested=True),
                     vlm(2, 1.0, "ev-000001", vobj(7)), status(1, 1.0, "ok"))
        s = b.report.summary()
        self.assertEqual(s["outcomes"], {"full": 2, "partial": 1, "none": 0, "diagnostic": 1})
        self.assertEqual(s["graph"]["nodes_by_kind"]["VlmAnswerNode"], 1)
        self.assertEqual(s["issues"]["warning"], b.report.warning_count)
        self.assertTrue(s["ok"])
        self.assertEqual(json.loads(json.dumps(b.report.to_dict())), b.report.to_dict())


# ------------------------------------------------------------------ integrity, failures, determinism
class IntegrityTests(Base):
    def scenario(self):
        return (obs(1, 1.0, det(7), det(8)), appeared(1, 0.5, 7), obs(2, 2.0, det(7), det(8)),
                gone(2, 2.0, 7, decided=6.0, vlm_requested=True), gone(3, 2.0, 8, decided=6.0),
                status(1, 3.0, "disconnected"), status(2, 4.0, "ok"), scene(4, 4.5),
                obs(3, 5.0, det(7, "cup")), vlm(4, 2.0, "ev-000002", vobj(7)), vlm(5, 4.5, "ev-000004"),
                error(1, 5.0, "VLM_TIMEOUT", "ev-000004"), obs(6, 6.0, det(9), sid=SID2))

    def test_scenario_integrity_and_accounting(self):
        res, b = run(*self.scenario())
        self.assert_graph_integrity(b.graph)
        self.assert_accounting(res, b.report)
        self.assert_report_matches_graph(b.graph, b.report)
        self.assertEqual((b.report.ok, b.report.complete), (True, True))

    def test_failed_unit_is_rolled_back_and_isolated(self):
        original = MemoryGraph.close_track

        def failing(graph, key):
            if key.track_id == 7:
                raise GraphError("injected failure")
            return original(graph, key)

        with mock.patch.object(MemoryGraph, "close_track", failing):
            res, b = run(*self.scenario())
        g, r = b.graph, b.report
        tr7 = g.get(tk(7))
        self.assertEqual((tr7.closed, tr7.status, len(tr7.status_history)), (False, "visible", 1))  # all undone
        self.assertEqual([e.source for e in g.edges_to(tk(7), "ABOUT")], [EventKey(SID, "ev-000001")])
        self.assertIn(EventKey(SID, "ev-000002"), g)  # the event node itself was a separate unit
        self.assertTrue(g.get(tk(8)).closed)  # the other disappearance is unaffected
        self.assertEqual([(i.code, i.severity, i.msg_id) for i in r.graph_failures],
                         [("build_failure", "error", "ev-000002")])
        self.assertEqual(outcome(r, "ev-000002"), "partial")
        self.assertFalse(r.ok)
        self.assertEqual(r.error_count, 1)
        self.assertEqual((r.complete, r.incomplete_reasons), (False, {"build_failure": 1}))
        self.assertEqual(dict(r.uncommitted), {"event_ref": 1})
        self.assert_accounting(res, r)
        self.assert_report_matches_graph(g, r)

    def test_failure_in_one_session_does_not_affect_another(self):
        original = MemoryGraph.add_sighting

        def failing(graph, key, *args, **kwargs):
            if key.session_id == SID2:
                raise GraphError("injected failure")
            return original(graph, key, *args, **kwargs)

        with mock.patch.object(MemoryGraph, "add_sighting", failing):
            res, b = run(*self.scenario())
        self.assertEqual(b.graph.tracks_in(SID2), [])  # open_track inside the failed unit was undone too
        self.assertEqual(outcome(b.report, "obs-000006"), "none")
        self.assertEqual([t.key for t in b.graph.tracks_in(SID)], [tk(7), tk(7, 2), tk(8)])
        self.assert_accounting(res, b.report)

    def test_programming_errors_are_not_hidden(self):
        with mock.patch.object(MemoryGraph, "add_event", side_effect=RuntimeError("bug")):
            with self.assertRaises(RuntimeError):
                run(*self.scenario())
        with self.assertRaises(TypeError):
            build_graph([json.dumps(obs(1, 1.0, det(7)))])

    def test_build_is_deterministic(self):
        res, b1 = run(*self.scenario())
        b2 = build_graph(res)
        b3 = run(*self.scenario())[1]
        for other in (b2, b3):
            self.assertEqual(json.dumps(b1.graph.to_dict()), json.dumps(other.graph.to_dict()))
            self.assertEqual(json.dumps(b1.report.to_dict()), json.dumps(other.report.to_dict()))

    def test_input_is_not_modified(self):
        res = ingest_lines(json.dumps(m) for m in self.scenario())
        before = copy.deepcopy(res)
        dumps = [a.msg.model_dump() for a in res.accepted]
        build_graph(res)
        self.assertEqual(res, before)
        self.assertEqual([a.msg.model_dump() for a in res.accepted], dumps)

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "messages.jsonl"
            path.write_text("\n".join(json.dumps(m) for m in self.scenario()) + "\n", encoding="utf-8")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = main([str(path), "--issues"])
            self.assertEqual(code, 0)
            text = out.getvalue()
            summary = json.loads(text[:text.index("\n}\n") + 2])
            self.assertEqual(summary["accepted"], len(self.scenario()))
            self.assertIn("vlm_request_failed", text)
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main([]), 2)

    def test_no_forbidden_imports_and_no_files_created(self):
        code = (
            "import sys, json; sys.path.insert(0, sys.argv[1]); from memory.ingest import ingest_lines; "
            "from memory.build_graph import build_graph; "
            "m = {'schema_version': '1.0', 'msg_id': 'obs-1', 'msg_type': 'observation', 'session_id': 's', "
            "'source': {'module': 'perception', 'component': 'tracker'}, 'video_t_s': 1.0, 'provenance': 'observed', "
            "'objects': [{'track_id': 1, 'class': 'cup', 'bbox': [0.1, 0.1, 0.2, 0.2], "
            "'confidence': {'value': 0.5, 'kind': 'detector_score'}, 'state': 'visible'}]}; "
            "b = build_graph(ingest_lines([json.dumps(m)])); assert b.report.ok; "
            "bad = [x for x in ('torch', 'ultralytics', 'sqlite3', '_sqlite3', 'graph_memory', 'memory_db', "
            "'recall', 'perception', 'langchain', 'neo4j') if x in sys.modules]; print(','.join(bad))"
        )
        before = {p.name for p in ROOT.iterdir()}
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
            out = subprocess.run([sys.executable, "-c", code, str(ROOT)], cwd=tmp, env=env,
                                 capture_output=True, text=True, timeout=60)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertEqual(out.stdout.strip(), "")
            self.assertEqual(os.listdir(tmp), [])
        self.assertEqual({p.name for p in ROOT.iterdir()}, before)


# ------------------------------------------------------------------ Stage 2.2 review decisions
def cli_file(path, *flags):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main([str(path), *flags])
    text = out.getvalue()
    return code, json.loads(text[:text.index("\n}\n") + 2]), err.getvalue()


def cli(msgs, *flags):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "messages.jsonl"
        path.write_text("\n".join(json.dumps(m) for m in msgs) + "\n", encoding="utf-8")
        return cli_file(path, *flags)


class TrackIdentityTests(Base):
    """Decision 1: different objects under one track_id without object_appeared are flagged, never split."""

    def test_two_classes_under_one_track_id_without_appeared_event(self):
        res, b = run(obs(1, 1.0, det(7, "bottle")), obs(2, 2.0, det(7, "bottle")), obs(3, 30.0, det(7, "laptop")),
                     obs(4, 31.0, det(7, "laptop")))
        g, r = b.graph, b.report
        self.assertEqual([t.key for t in g.tracks_in(SID)], [tk(7)])  # nothing split
        tr = g.get(tk(7))
        self.assertEqual((tr.first_seen, tr.last_seen, tr.closed, tr.status), (1.0, 31.0, False, "visible"))
        self.assertEqual(tr.class_votes, (("bottle", 1.6), ("laptop", 1.6)))  # both kept, neither discarded
        self.assertEqual([e.source.msg_id for e in g.edges_to(tk(7), "SEEN_IN")],
                         ["obs-000001", "obs-000002", "obs-000003", "obs-000004"])
        amb = [i for i in r.issues if i.code == "track_identity_ambiguous"]
        self.assertEqual([(i.msg_id, i.ref, i.severity, i.data_lost) for i in amb],
                         [("obs-000003", "objects[0]", "warning", False)])  # once, where the conflict starts
        self.assertIn("bottle x2", amb[0].detail)
        self.assertIn("nothing was split", amb[0].detail)
        self.assertEqual([(t.key, t.identity_ambiguous) for t in r.tracks], [(str(tk(7)), True)])
        self.assertEqual(r.summary()["tracks"]["identity_ambiguous"], 1)
        self.assertEqual([n for n in g.nodes() if isinstance(n.key, EventKey)], [])  # no disappearance invented
        self.assertEqual((r.ok, r.complete), (True, True))  # an ambiguity loses no information
        self.assertEqual(outcome(r, "obs-000003"), "full")
        self.assert_report_matches_graph(g, r)

    def test_each_new_class_is_reported_once(self):
        res, b = run(obs(1, 1.0, det(7, "cup")), obs(2, 1.1, det(7, "mug")), obs(3, 1.2, det(7, "cup")),
                     obs(4, 1.3, det(7, "mug")), obs(5, 1.4, det(7, "bottle")))
        self.assertEqual([(i.msg_id, i.code) for i in b.report.issues],
                         [("obs-000002", "track_identity_ambiguous"), ("obs-000005", "track_identity_ambiguous")])
        self.assertEqual(len(b.graph.tracks_in(SID)), 1)

    def test_class_conflict_after_an_appeared_event(self):
        res, b = run(appeared(1, 0.5, 7), obs(1, 1.0, det(7, "bottle")), obs(2, 2.0, det(7, "laptop")))
        self.assertEqual(codes(b.report), ["track_identity_ambiguous"])
        self.assertEqual([t.key for t in b.graph.tracks_in(SID)], [tk(7)])

    def test_vlm_classes_never_count(self):
        res, b = run(obs(1, 1.0, det(7, "bottle")), scene(1, 1.0), vlm(2, 1.0, "ev-000001", vobj(7, "cup")),
                     obs(3, 2.0, det(7, "bottle")))
        self.assertEqual(codes(b.report), [])
        self.assertFalse(b.report.tracks[0].identity_ambiguous)

    def test_same_class_reuse_without_lifecycle_evidence_is_not_detectable(self):
        # documented limitation: another bottle under the same id, with no object_appeared, stays merged
        res, b = run(obs(1, 1.0, det(7)), obs(2, 30.0, det(7)))
        self.assertEqual([t.key for t in b.graph.tracks_in(SID)], [tk(7)])
        self.assertEqual(b.report.issues, ())


class AppearedAssociationTests(Base):
    """Decision 2: object_appeared starts a new instance only on lifecycle evidence."""

    def test_detector_observation_followed_by_its_appeared_event(self):
        # the detection is sent first; its object_appeared has the same capture time
        res, b = run(obs(1, 1.0, det(7)), appeared(1, 1.0, 7), obs(2, 2.0, det(7)))
        g = b.graph
        self.assertEqual([t.key for t in g.tracks_in(SID)], [tk(7)])  # no #2
        self.assertEqual([e.target for e in g.edges_from(EventKey(SID, "ev-000001"), "ABOUT")], [tk(7)])
        self.assertEqual((g.get(tk(7)).first_seen, g.get(tk(7)).last_seen), (1.0, 2.0))
        self.assertEqual(codes(b.report), [])
        self.assertEqual(b.report.event_refs[0].target, str(tk(7)))
        self.assert_report_matches_graph(g, b.report)

    def test_appeared_event_dated_after_the_first_detection(self):
        res, b = run(obs(1, 1.0, det(7)), obs(2, 1.5, det(7)), appeared(1, 1.5, 7), obs(3, 2.0, det(7)))
        self.assertEqual([t.key for t in b.graph.tracks_in(SID)], [tk(7)])
        self.assertEqual([(i.code, i.severity) for i in b.report.issues], [("appeared_after_detection", "info")])

    def test_late_appeared_event_is_ambiguous_not_a_new_instance(self):
        res, b = run(obs(1, 1.0, det(7)), obs(2, 2.0, det(7)), appeared(1, 5.0, 7), obs(3, 5.5, det(7)))
        g, r = b.graph, b.report
        self.assertEqual([t.key for t in g.tracks_in(SID)], [tk(7)])
        self.assertEqual([e.target for e in g.edges_from(EventKey(SID, "ev-000001"), "ABOUT")], [tk(7)])
        self.assertEqual((g.get(tk(7)).first_seen, g.get(tk(7)).last_seen, g.get(tk(7)).closed), (1.0, 5.5, False))
        self.assertEqual([(i.code, i.msg_id) for i in r.issues], [("track_identity_ambiguous", "ev-000001")])
        self.assertTrue(r.tracks[0].identity_ambiguous)
        self.assertEqual([n.key for n in g.nodes() if isinstance(n.key, EventKey)], [EventKey(SID, "ev-000001")])
        self.assertTrue(r.complete)

    def test_closed_track_followed_by_a_new_appeared_event(self):
        res, b = run(appeared(1, 0.5, 7), obs(1, 1.0, det(7)), gone(2, 1.0, 7, decided=5.0), appeared(3, 7.0, 7),
                     obs(2, 7.5, det(7, "cup")))
        g, r = b.graph, b.report
        self.assertEqual([t.key for t in g.tracks_in(SID)], [tk(7), tk(7, 2)])
        old, new = g.get(tk(7)), g.get(tk(7, 2))
        self.assertEqual((old.closed, old.label, old.last_seen), (True, "bottle", 1.0))
        self.assertEqual((new.closed, new.label, new.first_seen), (False, "cup", 7.5))  # separate lifecycle
        self.assertEqual([e.target for e in g.edges_from(EventKey(SID, "ev-000003"), "ABOUT")], [tk(7, 2)])
        self.assertEqual(codes(r), ["track_id_reused_after_close"])
        self.assertEqual([t.identity_ambiguous for t in r.tracks], [False, False])  # cup belongs to #2 only

    def test_repeated_appeared_event(self):
        res, b = run(appeared(1, 0.5, 7), obs(1, 1.0, det(7)), obs(2, 2.0, det(7)), appeared(2, 2.0, 7),
                     obs(3, 3.0, det(7)))
        g = b.graph
        self.assertEqual([t.key for t in g.tracks_in(SID)], [tk(7)])  # no new instance
        self.assertEqual([e.source.msg_id for e in g.edges_to(tk(7), "ABOUT")], ["ev-000001", "ev-000002"])
        self.assertEqual([(i.code, i.msg_id, i.severity) for i in b.report.issues],
                         [("repeated_appeared_event", "ev-000002", "warning")])
        self.assertEqual(g.get(tk(7)).last_seen, 3.0)

    def test_ambiguous_reuse_while_the_previous_instance_remains_open(self):
        # #1 had its own object_appeared; a second one after #1's last detection may be a new tracker track under
        # the reused id, or a repeated event for the same object. The contract does not guarantee one
        # object_appeared per tracker track, so nothing is split: the event and every detection (including the
        # later cup) stay on #1, which is flagged; no disappearance is invented
        res, b = run(appeared(1, 0.5, 7), obs(1, 1.0, det(7)), obs(2, 3.0, det(7)), scene(2, 2.0),
                     appeared(3, 6.0, 7), obs(3, 6.5, det(7, "cup")), vlm(4, 2.0, "ev-000002", vobj(7)))
        g, r = b.graph, b.report
        self.assertEqual([t.key for t in g.tracks_in(SID)], [tk(7)])  # no #2
        tr = g.get(tk(7))
        self.assertEqual((tr.closed, tr.status, tr.first_seen, tr.last_seen), (False, "visible", 1.0, 6.5))
        self.assertEqual([e.target for e in g.edges_from(EventKey(SID, "ev-000003"), "ABOUT")], [tk(7)])
        self.assertEqual(sorted(e.source.msg_id for e in g.edges_to(tk(7), "ABOUT")), ["ev-000001", "ev-000003"])
        self.assertEqual(sorted(e.source.msg_id for e in g.edges_to(tk(7), "SEEN_IN")),
                         ["obs-000001", "obs-000002", "obs-000003", "obs-000004"])  # VLM at 2.0 too
        self.assertEqual([(i.code, i.severity, i.msg_id) for i in r.issues],
                         [("track_identity_ambiguous", "warning", "ev-000003"),  # possible reuse
                          ("track_identity_ambiguous", "warning", "obs-000003")])  # bottle -> cup
        self.assertIn("another object_appeared", r.issues[0].detail)
        self.assertIn("no new instance was started", r.issues[0].detail)
        self.assertEqual([(t.key, t.superseded_by, t.identity_ambiguous) for t in r.tracks],
                         [(str(tk(7)), None, True)])
        self.assertNotIn("track_id_reused_while_open", ISSUE_CODES)
        self.assertEqual(len([n for n in g.nodes() if isinstance(n.key, EventKey)]), 3)  # no event invented
        self.assertEqual((outcome(r, "ev-000003"), r.complete, r.ok), ("full", True, True))
        self.assert_accounting(res, r)
        self.assert_report_matches_graph(g, r)


class OpenInstanceAppearedTests(Base):
    """Identity review, case 4: an object_appeared never splits an open instance, whatever its time."""

    def check_one_instance(self, res, b, track=7):
        g, r = b.graph, b.report
        self.assertEqual([t.key for t in g.tracks_in(SID)], [tk(track)], "an open instance was split")
        self.assertEqual([t.superseded_by for t in r.tracks], [None])
        detector = sum(1 for a in res.accepted if a.msg.msg_type == "observation"
                       for o in a.msg.objects if o.track_id == track)
        self.assertEqual(len(g.edges_to(tk(track), "SEEN_IN")), detector)  # every observation kept on it
        refs = sum(1 for a in res.accepted if a.msg.msg_type == "event" for ref in a.msg.objects)
        self.assertEqual(len(g.edges_to(tk(track), "ABOUT")), refs)  # every event kept and linked
        self.assertTrue(all(o.represented for o in r.objects + r.event_refs))
        self.assertEqual((r.ok, r.complete), (True, True))
        self.assert_accounting(res, r)
        self.assert_report_matches_graph(g, r)
        self.assert_graph_integrity(g)
        return g, r

    def test_same_class_same_box_second_appeared_after_last_detection(self):
        first, second = appeared(1, 0.5, 7), appeared(2, 5.0, 7)
        self.assertEqual(first["dedup_key"], second["dedup_key"])  # not used for identity either way
        res, b = run(first, obs(1, 1.0, det(7)), obs(2, 2.0, det(7)), second, obs(3, 5.5, det(7)),
                     obs(4, 6.0, det(7)))
        g, r = self.check_one_instance(res, b)
        self.assertEqual((g.get(tk(7)).first_seen, g.get(tk(7)).last_seen), (1.0, 6.0))
        self.assertEqual([(i.code, i.severity, i.data_lost, i.msg_id, i.ref) for i in r.issues],
                         [("track_identity_ambiguous", "warning", False, "ev-000002", "objects[0]")])
        self.assertEqual([(o.msg_id, o.target, o.issues) for o in r.event_refs],
                         [("ev-000001", str(tk(7)), ()), ("ev-000002", str(tk(7)), ("track_identity_ambiguous",))])
        self.assertEqual([t.key for t in r.ambiguous_tracks], [str(tk(7))])

    def test_different_class_second_appeared_after_last_detection(self):
        res, b = run(appeared(1, 0.5, 7), obs(1, 1.0, det(7, "bottle")), obs(2, 2.0, det(7, "bottle")),
                     appeared(2, 5.0, 7), obs(3, 5.5, det(7, "laptop")), obs(4, 6.0, det(7, "laptop")))
        g, r = self.check_one_instance(res, b)
        self.assertEqual(g.get(tk(7)).class_votes, (("bottle", 1.6), ("laptop", 1.6)))  # both kept
        # two pieces of evidence, two warnings, one flagged instance
        self.assertEqual([(i.code, i.msg_id) for i in r.issues],
                         [("track_identity_ambiguous", "ev-000002"), ("track_identity_ambiguous", "obs-000003")])
        self.assertIn("bottle x2", r.issues[1].detail)
        self.assertEqual((r.warning_count, r.summary()["tracks"]["identity_ambiguous"]), (2, 1))
        self.assertEqual([o.issues for o in r.objects if o.msg_id == "obs-000004"], [()])  # laptop now known

    def test_second_appeared_at_the_time_of_the_last_detection(self):
        start = (appeared(1, 0.5, 7), obs(1, 1.0, det(7)))
        for name, msgs, expected in [
            ("detection sent first", start + (obs(2, 2.0, det(7)), appeared(2, 2.0, 7)),
             "repeated_appeared_event"),
            # same capture time, but the event is processed first (send order), after the 1.0 detection only
            ("event sent first", start + (appeared(2, 2.0, 7), obs(2, 2.0, det(7))), "track_identity_ambiguous"),
        ]:
            with self.subTest(name):
                res, b = run(*msgs)
                g, r = self.check_one_instance(res, b)
                self.assertEqual(g.get(tk(7)).last_seen, 2.0)
                self.assertEqual([(i.code, i.msg_id) for i in r.issues], [(expected, "ev-000002")])

    def test_second_appeared_between_detector_observations(self):
        res, b = run(appeared(1, 0.5, 7), obs(1, 1.0, det(7)), obs(2, 1.1, det(7)), appeared(2, 1.15, 7),
                     obs(3, 1.2, det(7)), obs(4, 1.3, det(7)))
        g, r = self.check_one_instance(res, b)
        self.assertEqual((g.get(tk(7)).first_seen, g.get(tk(7)).last_seen), (1.0, 1.3))
        self.assertEqual([(i.code, i.msg_id) for i in r.issues], [("track_identity_ambiguous", "ev-000002")])
        self.assertTrue(r.tracks[0].identity_ambiguous)

    def test_repeated_appeared_at_or_before_the_last_detection(self):
        for name, msgs in [
            ("before any detection", (appeared(1, 0.5, 7), appeared(2, 0.7, 7), obs(1, 1.0, det(7)))),
            ("at the last detection", (appeared(1, 0.5, 7), obs(1, 1.0, det(7)), obs(2, 2.0, det(7)),
                                       appeared(2, 2.0, 7), obs(3, 3.0, det(7)))),
        ]:
            with self.subTest(name):
                res, b = run(*msgs)
                g, r = self.check_one_instance(res, b)
                self.assertEqual([(i.code, i.severity, i.msg_id) for i in r.issues],
                                 [("repeated_appeared_event", "warning", "ev-000002")])
                self.assertFalse(r.tracks[0].identity_ambiguous)  # repeated, not a possible reuse

    def test_appeared_after_a_closed_instance_still_starts_the_next_one(self):
        res, b = run(appeared(1, 0.5, 7), obs(1, 1.0, det(7)), gone(2, 2.0, 7), appeared(3, 4.0, 7),
                     obs(2, 4.5, det(7, "cup")), appeared(4, 8.0, 7), obs(3, 8.5, det(7, "cup")))
        g, r = b.graph, b.report
        self.assertEqual([t.key for t in g.tracks_in(SID)], [tk(7), tk(7, 2)])
        self.assertEqual((g.get(tk(7)).closed, g.get(tk(7, 2)).closed), (True, False))
        self.assertEqual([e.target for e in g.edges_from(EventKey(SID, "ev-000003"), "ABOUT")], [tk(7, 2)])
        # the later object_appeared belongs to the open #2 (flagged), not to closed #1 and not to a new #3
        self.assertEqual([e.target for e in g.edges_from(EventKey(SID, "ev-000004"), "ABOUT")], [tk(7, 2)])
        self.assertEqual([(i.code, i.msg_id) for i in r.issues if i.code != "decided_at_unavailable"],
                         [("track_id_reused_after_close", "ev-000003"), ("track_identity_ambiguous", "ev-000004")])
        self.assertEqual([(t.key, t.superseded_by, t.identity_ambiguous) for t in r.tracks],
                         [(str(tk(7)), None, False), (str(tk(7, 2)), None, True)])
        self.assertEqual((r.ok, r.complete), (True, True))
        self.assert_accounting(res, r)
        self.assert_report_matches_graph(g, r)

    def test_nothing_is_lost_when_appeared_events_repeat(self):
        # the repeats differ in priority, so they are separate reports (exact re-sends: DeduplicationTests)
        res, b = run(obs(1, 1.0, det(7)), appeared(1, 1.0, 7), differ(appeared(2, 1.0, 7), priority=0.6),
                     obs(2, 2.0, det(7)), scene(3, 2.0), appeared(4, 3.0, 7), vlm(3, 2.0, "ev-000003", vobj(7, "cup")),
                     obs(4, 3.5, det(7, "cup")), appeared(5, 4.0, 7), differ(appeared(6, 4.0, 7), priority=0.6),
                     obs(5, 4.5, det(7)))
        g, r = b.graph, b.report
        self.assertEqual([t.key for t in g.tracks_in(SID)], [tk(7)])
        self.assertEqual(len(g.edges_to(tk(7), "SEEN_IN")), 5)  # 4 detector objects + 1 VLM object
        self.assertEqual(sorted(e.source.msg_id for e in g.edges_to(tk(7), "ABOUT")),
                         ["ev-000001", "ev-000002", "ev-000004", "ev-000005", "ev-000006"])
        self.assertEqual([(i.code, i.msg_id) for i in r.issues],
                         [("repeated_appeared_event", "ev-000002"), ("track_identity_ambiguous", "ev-000004"),
                          ("track_identity_ambiguous", "obs-000004"), ("track_identity_ambiguous", "ev-000005"),
                          ("track_identity_ambiguous", "ev-000006")])
        self.assertEqual([m.outcome for m in r.messages], ["full"] * len(res.accepted))
        self.assertEqual([t.superseded_by for t in r.tracks], [None])
        self.assertTrue(all(not i.data_lost for i in r.issues))
        self.assertEqual((r.ok, r.complete), (True, True))
        self.assert_accounting(res, r)
        self.assert_report_matches_graph(g, r)

    def test_no_stream_without_a_disappearance_splits_an_open_instance(self):
        import random
        for seed in range(300):
            rnd = random.Random(seed)
            msgs, t, n_obs, n_ev = [], 0.0, 0, 0
            for _ in range(rnd.randint(1, 14)):
                t = round(t + rnd.choice([0.0, 0.0, 0.1, 0.5, 3.0]), 3)
                tid = rnd.choice([3, 7])
                if rnd.random() < 0.45:
                    n_ev += 1
                    msgs.append(appeared(n_ev, t, tid))
                else:
                    n_obs += 1
                    msgs.append(obs(n_obs, t, det(tid, rnd.choice(["cup", "cup", "bottle"]))))
            with self.subTest(seed=seed):
                res, b = run(*msgs)
                g, r = b.graph, b.report
                for tid in {3, 7}:
                    self.assertLessEqual(len([k for k in g.tracks_in(SID) if k.key.track_id == tid]), 1)
                self.assertTrue(all(t.superseded_by is None for t in r.tracks))
                self.assertTrue(all(o.represented for o in r.objects + r.event_refs))
                self.assertEqual((r.ok, r.complete), (True, True))
                self.assert_accounting(res, r)


class CompletenessTests(Base):
    """Decision 3: report.complete and the command-line exit code."""

    def test_informational_notes_keep_the_build_complete(self):
        msgs = (obs(1, 1.0, det(7, conf=0.0), det(8, state="lost", bbox=None)), scene(1, 1.0),
                vlm(2, 1.0, "ev-000001"), status(1, 1.0, "ok"))
        res, b = run(*msgs)
        r = b.report
        self.assertEqual(sorted(codes(r)), ["detector_state_not_seen", "empty_vlm_answer",
                                            "zero_confidence_no_class_vote"])
        self.assertEqual((r.ok, r.complete, r.incomplete_reasons), (True, True, {}))
        code, summary, err = cli(msgs)
        self.assertEqual((code, summary["ok"], summary["complete"], err), (0, True, True, ""))

    def test_wall_clock_only_session_cannot_exit_complete(self):
        msgs = (times(obs(1, 0.0, det(7)), t_capture_wall=WALL), times(scene(1, 0.0), t_capture_wall=WALL))
        res, b = run(*msgs)
        r = b.report
        self.assertEqual((r.ok, r.complete, r.incomplete_reasons), (True, False, {"session_unsupported": 1}))
        self.assert_report_matches_graph(b.graph, r)
        code, summary, err = cli(msgs)
        self.assertEqual((code, summary["ok"], summary["complete"]), (3, True, False))
        self.assertEqual(summary["incomplete_reasons"], {"session_unsupported": 1})
        self.assertIn("INCOMPLETE", err)
        self.assertIn("no error-level issues", err)
        self.assertIn("session_unsupported x1", err)

    def test_unresolvable_objects_cannot_exit_complete(self):
        msgs = (obs(1, 1.0, det(7), det(None, object_id="obj_keys")), scene(1, 1.0),
                vlm(2, 1.0, "ev-000001", vobj(99)), event(2, 1.0, "object_moved", "track:42"))
        res, b = run(*msgs)
        r = b.report
        expected = {"object_without_track_id": 1, "track_ref_unresolved": 1, "vlm_object_unresolved": 1}
        self.assertEqual((r.ok, r.complete, r.incomplete_reasons), (True, False, expected))
        self.assert_report_matches_graph(b.graph, r)
        code, summary, err = cli(msgs)
        self.assertEqual((code, summary["complete"], summary["incomplete_reasons"]), (3, False, expected))
        for c in expected:
            self.assertIn(f"{c} x1", err)

    def test_graph_failure_is_neither_ok_nor_complete(self):
        msgs = (obs(1, 1.0, det(7)), gone(1, 1.0, 7, decided=5.0))
        with mock.patch.object(MemoryGraph, "close_track", side_effect=GraphError("injected failure")):
            res, b = run(*msgs)
            code, summary, err = cli(msgs)
        r = b.report
        self.assertEqual((r.ok, r.complete, r.incomplete_reasons), (False, False, {"build_failure": 1}))
        self.assertEqual((code, summary["ok"], summary["complete"]), (1, False, False))
        self.assertIn("with error-level issues", err)

    def test_warnings_alone_do_not_make_it_incomplete(self):
        res, b = run(obs(1, 1.0, det(7, "cup")), obs(2, 2.0, det(7, "mug")), gone(1, 2.0, 7, end="left_view"))
        r = b.report
        self.assertEqual(sorted({(i.code, i.severity, i.data_lost) for i in r.issues}),
                         [("decided_at_unavailable", "info", False), ("track_identity_ambiguous", "warning", False),
                          ("unknown_track_end", "warning", False)])
        self.assertEqual((r.warning_count, r.ok, r.complete), (2, True, True))


class VlmFailureAccountingTests(Base):
    """Decision 4: an answer after a VLM failure is not a duplicate."""

    def test_failure_followed_by_one_answer(self):
        res, b = run(scene(1, 1.0), error(1, 1.0, "VLM_TIMEOUT", "ev-000001"), vlm(1, 1.0, "ev-000001"))
        g, r = b.graph, b.report
        self.assertEqual([(a.msg_id, a.linked, a.repeated, a.after_failure) for a in r.vlm_answers],
                         [("obs-000001", True, False, True)])
        self.assertEqual((r.duplicate_vlm_answers, [a.msg_id for a in r.vlm_answers_after_failure]),
                         ([], ["obs-000001"]))
        self.assertEqual((r.summary()["vlm"]["duplicates"], r.summary()["vlm"]["after_failure"]), (0, 1))
        self.assertEqual([(q.status, q.answers, q.failures) for q in r.vlm_requests],
                         [("answered", ("obs-000001",), (("err-000001", "VLM_TIMEOUT"),))])  # failure kept
        self.assertEqual(codes(r, "obs-000001"), ["empty_vlm_answer", "vlm_answer_after_failure"])
        self.assertEqual(codes(r, "err-000001"), ["vlm_request_failed"])
        self.assertEqual(len(g.edges_to(EventKey(SID, "ev-000001"), "ANSWERS")), 1)
        self.assertTrue(r.complete)

    def test_failure_followed_by_two_answers(self):
        res, b = run(scene(1, 1.0), error(1, 1.0, "VLM_BAD_JSON", "ev-000001"), vlm(1, 1.0, "ev-000001"),
                     vlm(2, 1.0, "ev-000001"))
        g, r = b.graph, b.report
        self.assertEqual([(a.msg_id, a.linked, a.repeated, a.after_failure) for a in r.vlm_answers],
                         [("obs-000001", True, False, True), ("obs-000002", True, True, False)])
        self.assertEqual((r.summary()["vlm"]["duplicates"], r.summary()["vlm"]["after_failure"]), (1, 1))
        self.assertEqual(codes(r, "obs-000002"), ["empty_vlm_answer", "repeated_vlm_answer"])
        self.assertIn("obs-000001", [i.detail for i in r.issues if i.code == "repeated_vlm_answer"][0])
        answers = [(e.source, e.target) for e in g.edges() if e.type == "ANSWERS"]
        self.assertEqual(answers, [(VlmAnswerKey(SID, "obs-000001"), EventKey(SID, "ev-000001")),
                                   (VlmAnswerKey(SID, "obs-000002"), EventKey(SID, "ev-000001"))])  # one each
        self.assertEqual(r.vlm_requests[0].failures, (("err-000001", "VLM_BAD_JSON"),))

    def test_failure_after_the_answer_does_not_mark_it(self):
        res, b = run(scene(1, 1.0), vlm(1, 1.0, "ev-000001"), error(1, 1.0, "VLM_TIMEOUT", "ev-000001"))
        r = b.report
        self.assertEqual([(a.repeated, a.after_failure) for a in r.vlm_answers], [(False, False)])
        self.assertEqual([(q.status, q.failures) for q in r.vlm_requests],
                         [("answered", (("err-000001", "VLM_TIMEOUT"),))])


class FieldAccountingTests(Base):
    """Decision 5: field counters are committed only with their unit."""

    def test_failed_object_unit_does_not_count_its_fields(self):
        ident = {"value": 0.5, "kind": "heuristic"}
        original = MemoryGraph.add_sighting

        def failing(graph, key, *args, **kwargs):
            if key.track.track_id == 7:
                raise GraphError("injected failure")
            return original(graph, key, *args, **kwargs)

        msgs = (times(obs(1, 0.0, det(7, object_id="obj_a", identity_confidence=ident)), video_t_s=1.0,
                      t_capture_mono_ns=5), obs(2, 2.0, det(8, object_id="obj_b")))
        with mock.patch.object(MemoryGraph, "add_sighting", failing):
            res, b = run(*msgs)
        r = b.report
        self.assertNotIn(tk(7), b.graph)
        self.assertEqual(dict(r.uninterpreted_fields), {"object.object_id": 1})  # obj_b only
        self.assertEqual(dict(r.uncommitted), {"object": 1, "object.identity_confidence": 1, "object.object_id": 1})
        self.assertEqual(dict(r.unsupported_fields), {})  # not "unsupported": the graph refused it
        self.assertEqual((r.ok, r.complete, r.incomplete_reasons), (False, False, {"build_failure": 1}))
        self.assert_report_matches_graph(b.graph, r)

    def test_failed_event_unit_does_not_count_its_location_fields(self):
        loc = {"location_id": "loc_table_1", "relation": "ON", "basis": "manual"}
        with mock.patch.object(MemoryGraph, "add_event", side_effect=GraphError("injected failure")):
            res, b = run(event(1, 1.0, "object_moved", from_location=loc))
        r = b.report
        self.assertEqual((dict(r.uninterpreted_fields), dict(r.uncommitted)),
                         ({}, {"event": 1, "event.from_location": 1}))
        res, b = run(event(1, 1.0, "object_moved", from_location=loc))  # the same event, committed
        self.assertEqual((dict(b.report.uninterpreted_fields), dict(b.report.uncommitted)),
                         ({"event.from_location": 1}, {}))


class DuplicateEventRefTests(Base):
    """Decision 6: a reference listed twice is a warning, represented once, and the event is kept."""

    def test_event_listing_the_same_track_more_than_once(self):
        res, b = run(obs(1, 1.0, det(7)), event(1, 1.0, "object_moved", "track:7", "track:7", "track:07"))
        g, r = b.graph, b.report
        ekey = EventKey(SID, "ev-000001")
        self.assertEqual([e.target for e in g.edges_from(ekey, "ABOUT")], [tk(7)])  # one relationship
        self.assertEqual(tuple(g.get(ekey).meta["objects"]), ("track:7", "track:7", "track:07"))  # kept verbatim
        self.assertEqual([(i.ref, i.severity, i.data_lost) for i in r.issues if i.code == "duplicate_event_ref"],
                         [("objects[1]", "warning", False), ("objects[2]", "warning", False)])
        self.assertEqual([(x.index, x.represented, x.target, x.issues) for x in r.event_refs],
                         [(0, True, str(tk(7)), ()), (1, True, str(tk(7)), ("duplicate_event_ref",)),
                          (2, True, str(tk(7)), ("duplicate_event_ref",))])
        self.assertEqual((outcome(r, "ev-000001"), r.error_count, r.ok, r.complete), ("full", 0, True, True))
        self.assert_accounting(res, r)
        self.assert_report_matches_graph(g, r)

    def test_disappearance_listing_the_track_twice_closes_it_once(self):
        res, b = run(obs(1, 1.0, det(7)), gone(1, 1.0, 7, decided=5.0) | {"objects": ["track:7", "track:7"]})
        g, r = b.graph, b.report
        self.assertTrue(g.get(tk(7)).closed)
        self.assertEqual([(c.status, c.cause_msg_id) for c in g.get(tk(7)).status_history],
                         [("visible", "obs-000001"), ("not_currently_visible", "ev-000001")])
        self.assertEqual(len(g.edges_to(tk(7), "ABOUT")), 1)
        self.assertEqual(codes(r), ["duplicate_event_ref"])  # no repeated_disappearance, no build_failure
        self.assertEqual((outcome(r, "ev-000001"), r.ok), ("full", True))

    def test_duplicate_of_an_unresolved_reference(self):
        res, b = run(event(1, 1.0, "object_moved", "track:9", "track:9"))
        r = b.report
        self.assertEqual([(x.represented, x.issues) for x in r.event_refs],
                         [(False, ("track_ref_unresolved",)), (False, ("duplicate_event_ref",))])
        self.assertEqual(r.incomplete_reasons, {"track_ref_unresolved": 1})  # the loss is counted once
        self.assert_accounting(res, r)


# ------------------------------------------------------------------ real handoff (read only)
HANDOFF = ROOT / "handoff-person-b-20261206" / "messages.jsonl"
HANDOFF_SHA256 = "39cc6d2e4af328bd9c6b1c1c889d66295e7fba8dc4afbf9510c8f4546b42e341"


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class DeduplicationTests(Base):
    """Stage 2.3: a repeated message adds no second memory record; a similar but different one is kept."""

    def check(self, res, b):
        self.assert_accounting(res, b.report)
        self.assert_report_matches_graph(b.graph, b.report)
        self.assert_graph_integrity(b.graph)

    def test_repeated_detector_message_adds_no_second_sighting_or_vote(self):
        once = run(obs(1, 1.0, det(7), det(9, "cup")), obs(2, 2.0, det(7)))[1]
        res, b = run(obs(1, 1.0, det(7), det(9, "cup")), resent(obs(1, 1.0, det(7), det(9, "cup")), 3),
                     obs(2, 2.0, det(7)))
        g, r = b.graph, b.report
        self.assertEqual(codes(r, "obs-000003"), ["duplicate_observation"] * 2)
        self.assertEqual(outcome(r, "obs-000003"), "full")
        self.assertEqual([o.target for o in r.objects if o.msg_id == "obs-000003"],
                         [o.target for o in r.objects if o.msg_id == "obs-000001"])
        for k in (tk(7), tk(9)):
            self.assertEqual(g.get(k), once.graph.get(k))  # times, class votes and status unchanged
        self.assertEqual(len(g.nodes()), len(once.graph.nodes()))
        self.assertEqual(r.summary()["duplicates"]["observations"], 2)
        self.assertEqual((r.ok, r.complete), (True, True))
        self.check(res, b)

    def test_delayed_resend_after_later_messages(self):
        first = obs(1, 1.0, det(7))
        res, b = run(first, obs(2, 2.0, det(7)), gone(1, 2.0, 7, decided=4.0), obs(3, 6.0, det(7)),
                     resent(first, 4))  # arrives last; its capture time is still 1.0
        g, r = b.graph, b.report
        self.assertEqual(codes(r, "obs-000004"), ["duplicate_observation"])
        self.assertEqual([t.key for t in g.tracks_in(SID)], [tk(7), tk(7, 2)])
        self.assertEqual((g.get(tk(7)).first_seen, g.get(tk(7)).last_seen), (1.0, 2.0))
        self.assertEqual(len(g.edges_to(tk(7), "SEEN_IN")), 2)
        self.check(res, b)

    def test_similar_but_different_detections_are_kept(self):
        res, b = run(obs(1, 1.0, det(7)), obs(2, 1.0, det(7, conf=0.6)),  # same frame, different report
                     obs(3, 1.0, det(7), component="detector"),  # same frame, other component
                     obs(4, 1.0, det(9)),  # same frame, other track
                     obs(5, 1.1, det(7)))  # same content, next frame
        g, r = b.graph, b.report
        self.assertEqual(len(g.edges_to(tk(7), "SEEN_IN")), 4)
        self.assertEqual(len(g.edges_to(tk(9), "SEEN_IN")), 1)
        self.assertEqual(codes(r), ["conflicting_observation"])
        self.assertEqual([i.msg_id for i in r.issues], ["obs-000002"])
        self.assertEqual((r.ok, r.complete), (True, True))
        self.check(res, b)

    def test_a_resent_conflicting_report_is_still_a_duplicate(self):
        first, other = obs(1, 1.0, det(7)), obs(2, 1.0, det(7, conf=0.6))
        res, b = run(first, other, resent(other, 3), resent(first, 4))
        r = b.report
        self.assertEqual(codes(r, "obs-000002"), ["conflicting_observation"])
        self.assertEqual(codes(r, "obs-000003") + codes(r, "obs-000004"), ["duplicate_observation"] * 2)
        self.assertEqual([o.target for o in r.objects if o.msg_id in ("obs-000003", "obs-000004")],
                         [str(SightingKey(SID, "obs-000002", tk(7))), str(SightingKey(SID, "obs-000001", tk(7)))])
        self.assertEqual(len(b.graph.edges_to(tk(7), "SEEN_IN")), 2)
        self.check(res, b)

    def test_an_equal_dedup_key_alone_is_not_the_same_happening(self):
        # Person A's key is "track:<n>|<type>|<location>": a reused track id repeats it for a new happening
        res, b = run(obs(1, 1.0, det(7)), gone(1, 1.0, 7, decided=2.0), appeared(2, 5.0, 7), obs(2, 5.5, det(7)),
                     gone(3, 6.0, 7, decided=7.0))
        g, r = b.graph, b.report
        self.assertEqual([t.key for t in g.tracks_in(SID)], [tk(7), tk(7, 2)])
        self.assertTrue(g.get(tk(7, 2)).closed)
        self.assertEqual([e.source.msg_id for e in g.edges_to(tk(7, 2), "ABOUT")], ["ev-000002", "ev-000003"])
        self.assertEqual(r.counts["event_dedup_key_repeated_kept"], 1)
        self.assertNotIn("duplicate_event", codes(r))
        self.check(res, b)

    def test_repeated_event_is_kept_and_marked_but_not_applied_again(self):
        ev = gone(1, 2.0, 7, decided=3.0)
        res, b = run(obs(1, 1.0, det(7)), obs(2, 2.0, det(7)), ev, resent(ev, 2))
        g, r = b.graph, b.report
        dup, first = EventKey(SID, "ev-000002"), EventKey(SID, "ev-000001")
        self.assertIn(dup, g)
        self.assertEqual([e.target for e in g.edges_from(dup, "EVENT_DUPLICATE_OF")], [first])
        self.assertEqual(g.edges_from(dup, "ABOUT"), [])
        self.assertEqual([e.source for e in g.edges_to(tk(7), "ABOUT")], [first])
        self.assertEqual([c.cause_msg_id for c in g.get(tk(7)).status_history][-1], "ev-000001")
        self.assertEqual([t.closed_by for t in r.tracks], ["ev-000001"])
        self.assertEqual(codes(r, "ev-000002"), ["duplicate_event"])
        self.assertEqual([(i.represented, i.target) for i in r.event_refs if i.msg_id == "ev-000002"],
                         [(True, str(tk(7)))])
        self.assertEqual(g.get(dup).meta["t_sent_wall"], "2026-12-05T10:00:09.000Z")  # its own send time
        self.assertEqual(r.summary()["duplicates"]["events"], 1)
        self.assertEqual((r.ok, r.complete), (True, True))
        self.check(res, b)

    def test_repeated_appeared_event_never_opens_an_instance(self):
        ev = appeared(2, 5.0, 7)
        res, b = run(obs(1, 1.0, det(7)), gone(1, 1.0, 7, decided=2.0), ev, resent(ev, 3), obs(2, 5.5, det(7)),
                     resent(ev, 4, wall="2026-12-05T10:00:30.000Z"))
        g, r = b.graph, b.report
        self.assertEqual([t.key for t in g.tracks_in(SID)], [tk(7), tk(7, 2)])
        self.assertEqual(codes(r, "ev-000003") + codes(r, "ev-000004"), ["duplicate_event"] * 2)
        self.assertEqual(sorted(e.source.msg_id for e in g.edges_to(EventKey(SID, "ev-000002"),
                                                                    "EVENT_DUPLICATE_OF")),
                         ["ev-000003", "ev-000004"])
        self.check(res, b)

    def test_similar_events_are_not_merged(self):
        res, b = run(obs(1, 1.0, det(7)), event(1, 2.0, "object_moved", "track:7"),
                     event(2, 2.0, "object_moved", "track:7", priority=0.9),  # different priority
                     event(3, 2.5, "object_moved", "track:7"),  # different time
                     event(4, 2.0, "object_moved", "track:7", evidence={"dx": 0.1}))  # different evidence
        g, r = b.graph, b.report
        self.assertEqual(len(g.edges_to(tk(7), "ABOUT")), 4)
        self.assertFalse(any(e.type == "EVENT_DUPLICATE_OF" for e in g.edges()))
        self.assertNotIn("duplicate_event", codes(r))
        self.check(res, b)

    def test_a_resent_vlm_answer_is_linked_but_adds_no_second_sighting(self):
        answer = vlm(2, 2.0, "ev-000001", vobj(7, "cup"), vobj(9, "mug"))
        res, b = run(obs(1, 1.0, det(7)), scene(1, 2.0), obs(3, 2.0, det(7), det(9)), answer, obs(4, 3.0, det(7)),
                     resent(answer, 5))  # the delayed copy arrives last
        g, r = b.graph, b.report
        dup, first = VlmAnswerKey(SID, "obs-000005"), VlmAnswerKey(SID, "obs-000002")
        self.assertEqual([e.target for e in g.edges_from(dup, "ANSWER_DUPLICATE_OF")], [first])
        self.assertEqual(sorted(e.source.msg_id for e in g.edges_to(EventKey(SID, "ev-000001"), "ANSWERS")),
                         ["obs-000002", "obs-000005"])
        self.assertEqual(sum(n.provenance == "vlm_interpreted" for n in g.nodes() if isinstance(n.key, SightingKey)),
                         2)  # the first answer's two objects, nothing from the copy
        self.assertEqual(len([n for n in g.nodes() if isinstance(n.key, LocationClaimKey)]), 2)
        self.assertEqual(g.edges_to(dup, "IN_ANSWER"), [])
        self.assertEqual(codes(r, "obs-000005")[0], "duplicate_vlm_answer")
        self.assertIn("repeated_vlm_answer", codes(r, "obs-000005"))  # Stage 2.2 still notes the second answer
        mine = [(o.index, o.represented, o.target) for o in r.objects if o.msg_id == "obs-000005"]
        self.assertEqual(mine, [(o.index, o.represented, o.target) for o in r.objects if o.msg_id == "obs-000002"])
        self.assertEqual([q.answers for q in r.vlm_requests], [("obs-000002", "obs-000005")])
        self.assertEqual(r.summary()["duplicates"]["vlm_answers"], 1)
        self.check(res, b)

    def test_similar_vlm_answers_are_kept(self):
        a = vlm(2, 2.0, "ev-000001", vobj(7, "cup"))
        res, b = run(obs(1, 2.0, det(7)), scene(1, 2.0), scene(2, 2.0), a,
                     differ(resent(a, 3), request_ref="ev-000002"),  # same objects, another request
                     differ(resent(a, 4), objects=[vobj(7, "mug")]))  # same request, another answer
        g, r = b.graph, b.report
        self.assertFalse(any(e.type == "ANSWER_DUPLICATE_OF" for e in g.edges()))
        self.assertEqual(sum(n.provenance == "vlm_interpreted" for n in g.nodes() if isinstance(n.key, SightingKey)),
                         3)
        self.assertNotIn("duplicate_vlm_answer", codes(r))
        self.check(res, b)

    def test_a_copy_of_an_incompletely_stored_report_is_processed_again(self):
        ev = event(1, 1.0, "object_moved", "object_id:cup-1")  # the graph cannot resolve object ids
        res, b = run(obs(1, 1.0, det(7)), ev, resent(ev, 2))
        g, r = b.graph, b.report
        self.assertEqual(codes(r, "ev-000002"), codes(r, "ev-000001"))
        self.assertNotIn("duplicate_event", codes(r))
        self.assertFalse(any(e.type == "EVENT_DUPLICATE_OF" for e in g.edges()))
        self.check(res, b)

    def test_duplicates_in_any_arrival_order_give_the_same_memory(self):
        import random
        base = [obs(1, 1.0, det(7), det(9, "cup")), obs(2, 2.0, det(7)), gone(1, 3.0, 9, decided=4.0),
                scene(2, 5.0), vlm(3, 5.0, "ev-000002", vobj(7, "cup")), obs(4, 6.0, det(9, "cup"))]
        stream = base + [resent(base[0], 10), resent(base[2], 11), resent(base[4], 12), resent(base[0], 13)]

        def memory(msgs):
            res, b = run(*msgs)
            g = b.graph
            self.check(res, b)
            tracks = [(str(t.key), t.first_seen, t.last_seen, t.label, t.status, t.closed) for t in g.tracks_in(SID)]
            counts = Counter(type(n).__name__ for n in g.nodes()), Counter(e.type for e in g.edges())
            return tracks, counts, b.report.summary()["duplicates"]

        expected = memory(stream)
        self.assertEqual(expected[2], {"observations": 4, "events": 1, "vlm_answers": 1,
                                       "conflicting_observations": 0})
        for seed in range(25):
            msgs = list(stream)
            random.Random(seed).shuffle(msgs)
            with self.subTest(seed=seed):
                self.assertEqual(memory(msgs), expected)


@unittest.skipUnless(HANDOFF.exists(), "private Person A handoff folder not present on this machine")
class HandoffRegressionTests(Base):
    def test_real_handoff_builds_completely(self):
        self.assertEqual(_sha256(HANDOFF), HANDOFF_SHA256)
        res = ingest_file(HANDOFF)
        s = res.summary()
        self.assertEqual((s["accepted"], s["rejected"], s["by_type"], s["vlm_answered"], s["vlm_unanswered"],
                          s["out_of_order"], s["camera_gaps"], s["time_bases"]),
                         (236, 0, {"sensor_status": 9, "observation": 192, "event": 35}, 7, 0, 30, 0,
                          {"run-20261205-testvideo-02": "video_t_s"}))
        b = build_graph(res)
        g, r = b.graph, b.report
        self.assertEqual(dict(r.graph_counts["nodes_by_kind"]), {
            "EventNode": 35, "LocationClaimNode": 6, "SessionNode": 1, "SightingNode": 405, "TrackNode": 18,
            "VlmAnswerNode": 7})
        self.assertEqual(dict(r.graph_counts["edges_by_type"]), {
            "ABOUT": 23, "ANSWERS": 7, "CLAIMS_LOCATION": 6, "IN_ANSWER": 6, "IN_SESSION": 18, "SEEN_IN": 405})
        self.assertEqual((len(g.nodes()), len(g.edges())), (472, 465))
        self.assertEqual((len(r.tracks), len(r.closed_tracks), len(r.open_tracks)), (18, 5, 13))
        self.assertEqual(sorted(t.track_id for t in r.closed_tracks), [25, 65, 115, 199, 214])
        self.assertEqual(r.summary()["outcomes"], {"full": 227, "partial": 0, "none": 0, "diagnostic": 9})
        # Stage 2.2 review, decision 1: track 25 is reported as notebook (20 detections) and then as book at
        # 6.0044 s (obs-000057), with no object_appeared in between. The box is continuous across the switch, so
        # it is most likely one notebook/book relabelled; but class alone cannot prove one physical object, so
        # the instance is flagged, not split. This is the only warning; nothing is lost.
        self.assertEqual((r.error_count, r.warning_count), (0, 1))
        self.assertEqual([(i.code, i.severity, i.msg_id, i.ref) for i in r.issues],
                         [("track_identity_ambiguous", "warning", "obs-000057", "objects[1]"),
                          ("empty_vlm_answer", "info", "obs-000098", None)])
        self.assertEqual([t.key for t in r.ambiguous_tracks], ["trk:run-20261205-testvideo-02:25#1"])
        self.assertIn("notebook x20", r.issues[0].detail)
        self.assertEqual([t.superseded_by for t in r.tracks], [None] * 18)
        self.assertEqual((r.ok, r.complete, r.incomplete_reasons), (True, True, {}))
        self.assertEqual((dict(r.uncommitted), dict(r.unsupported_fields), dict(r.uninterpreted_fields)), ({}, {}, {}))
        self.assertEqual((len(r.duplicate_vlm_answers), len(r.vlm_answers_after_failure)), (0, 0))
        self.assertEqual(r.summary()["duplicates"], {"observations": 0, "events": 0, "vlm_answers": 0,
                                                     "conflicting_observations": 0})  # Stage 2.3
        self.assertEqual([(q.event_msg_id, q.status) for q in r.vlm_requests if q.empty_answers],
                         [("ev-000008", "answered")])
        self.assertEqual([e.target for e in g.edges_from(VlmAnswerKey(SID, "obs-000098"), "ANSWERS")],
                         [EventKey(SID, "ev-000008")])
        self.assertEqual(len(r.linked_vlm_answers), 7)
        for n in g.nodes():  # every VLM sighting lies inside its track's detector window
            if isinstance(n.key, SightingKey) and n.provenance == "vlm_interpreted":
                tr = g.get(n.key.track)
                self.assertTrue(tr.first_seen <= n.t <= tr.last_seen, n.key)
        self.assert_graph_integrity(g)
        self.assert_accounting(res, r)
        self.assert_report_matches_graph(g, r)
        code, summary, err = cli_file(HANDOFF)
        self.assertEqual((code, summary["complete"], summary["ok"], err), (0, True, True, ""))
        again = build_graph(ingest_file(HANDOFF))
        self.assertEqual(json.dumps(g.to_dict()), json.dumps(again.graph.to_dict()))
        self.assertEqual(json.dumps(r.to_dict()), json.dumps(again.report.to_dict()))
        self.assertEqual(_sha256(HANDOFF), HANDOFF_SHA256)  # read only


if __name__ == "__main__":
    unittest.main()
