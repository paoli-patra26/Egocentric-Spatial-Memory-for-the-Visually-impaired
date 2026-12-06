"""Milestone 1 tests: message ingestion and validation (memory/ingest.py).

Synthetic fixtures only, built from shared/examples and the formats in Person A's handoff.
No database is opened or created; temporary files live in a TemporaryDirectory.

Run from the repository root:
    python -m unittest discover -s memory/tests -v
"""
import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from memory.ingest import ingest_file, ingest_lines  # noqa: E402

EXAMPLES = REPO_ROOT / "shared" / "examples"
SID = "run-20261205-testvideo-02"


def example(name):
    with open(EXAMPLES / name, encoding="utf-8") as fh:
        return json.load(fh)


def line(d):
    return json.dumps(d)


# ---- builders in Person A's real format (video_t_s only, msg_id counters per session)
def obs(n, t, track=7, cls="bottle", sid=SID, conf=0.8):
    return {
        "schema_version": "1.0", "msg_id": f"obs-{n:06d}", "msg_type": "observation", "session_id": sid,
        "source": {"module": "perception", "component": "tracker", "model": "yolo_world_ego.pt"},
        "video_t_s": t, "t_sent_wall": "2026-12-05T10:00:00.000Z", "provenance": "observed",
        "frame_ref": {"frame_id": int(t * 30)},
        "objects": [{"track_id": track, "class": cls, "bbox": [0.4, 0.5, 0.5, 0.7],
                     "confidence": {"value": conf, "kind": "detector_score"}, "state": "visible"}],
    }


def event(n, t, etype="object_disappeared", track=7, vlm=False, sid=SID):
    objs = [] if etype == "scene_change" else [f"track:{track}"]
    return {
        "schema_version": "1.0", "msg_id": f"ev-{n:06d}", "msg_type": "event", "session_id": sid,
        "source": {"module": "perception", "component": "event_engine"},
        "video_t_s": t, "event_type": etype, "dedup_key": f"track:{track}|{etype}|unknown",
        "objects": objs, "priority": 0.5, "vlm_requested": vlm,
        "evidence": {"track_end": "uncertain_disappearance"} if etype == "object_disappeared" else {},
    }


def vlm_obs(n, t, request, track=7, sid=SID):
    return {
        "schema_version": "1.0", "msg_id": f"obs-{n:06d}", "msg_type": "observation", "session_id": sid,
        "source": {"module": "perception", "component": "vlm", "model": "qwen2.5vl:3b"},
        "video_t_s": t, "t_sent_wall": "2026-12-05T10:00:28.000Z", "provenance": "vlm_interpreted",
        "request_ref": request,
        "objects": [{"track_id": track, "class": "bottle", "state": "visible",
                     "location": {"location_id": "unknown", "relation": "ON", "basis": "vlm_text",
                                  "text": "on the grey shelving unit"},
                     "description": "black water bottle"}],
    }


def status(n, t, state, sid=SID):
    return {
        "schema_version": "1.0", "msg_id": f"st-{n:06d}", "msg_type": "sensor_status", "session_id": sid,
        "source": {"module": "perception", "component": "capture"}, "video_t_s": t,
        "camera": {"state": state},
    }


def error(n, t, code, related, sid=SID):
    return {
        "schema_version": "1.0", "msg_id": f"err-{n:06d}", "msg_type": "error", "session_id": sid,
        "source": {"module": "perception", "component": "vlm"}, "video_t_s": t,
        "code": code, "severity": "warning", "recoverable": True, "related_msg_id": related,
    }


WALL = "2026-12-05T10:00:00.000Z"


def times(d, **capture):
    """Replace a message's capture time(s): video_t_s / t_capture_mono_ns / t_capture_wall (None = remove)."""
    d = copy.deepcopy(d)
    d.pop("video_t_s", None)
    d.update({k: v for k, v in capture.items() if v is not None})
    return d


# ------------------------------------------------------------------ tests
class FourTypesTests(unittest.TestCase):
    def test_all_seven_shared_examples_are_accepted(self):
        names = sorted(p.name for p in EXAMPLES.glob("*.json"))
        res = ingest_lines(line(example(n)) for n in names)
        self.assertEqual(len(res.accepted), 7)
        self.assertEqual(res.rejected, [])
        self.assertEqual(res.summary()["by_type"],
                         {"error": 1, "event": 2, "observation": 2, "sensor_status": 2})

    def test_diagnostics_are_separated_from_evidence(self):
        res = ingest_lines([line(obs(1, 1.0)), line(status(1, 1.5, "ok")),
                            line(error(1, 2.0, "INTERNAL", None)), line(event(1, 3.0, "scene_change"))])
        self.assertEqual({a.msg.msg_type for a in res.evidence()}, {"observation", "event"})
        self.assertEqual({a.msg.msg_type for a in res.diagnostics()}, {"sensor_status", "error"})


class MalformedTests(unittest.TestCase):
    def test_bad_lines_are_rejected_without_stopping(self):
        bad_schema = obs(2, 2.0)
        bad_schema["objects"][0]["confidence"]["value"] = 1.7
        lines = [
            line(obs(1, 1.0)),
            "{not json",
            "[1, 2, 3]",
            line(bad_schema),
            line({"msg_type": "observation"}),
            line(obs(3, 3.0)),
        ]
        res = ingest_lines(lines)
        self.assertEqual([a.line_no for a in res.accepted], [1, 6])
        self.assertEqual([(r.line_no, r.reason) for r in res.rejected],
                         [(2, "invalid_json"), (3, "not_an_object"), (4, "schema"), (5, "schema")])
        self.assertIn("1", res.rejected[2].detail)  # names the failing field
        self.assertTrue(all(r.snippet for r in res.rejected))

    def test_inferred_provenance_from_perception_is_rejected(self):
        d = obs(1, 1.0)
        d["provenance"] = "inferred"
        res = ingest_lines([line(d)])
        self.assertEqual(res.accepted, [])
        self.assertEqual(res.rejected[0].reason, "schema")

    def test_blank_lines_bom_and_bytes_are_handled(self):
        res = ingest_lines(["﻿" + line(obs(1, 1.0)), "", "   ", line(obs(2, 2.0)).encode("utf-8")])
        self.assertEqual(len(res.accepted), 2)
        self.assertEqual(res.blank_lines, 2)


class DuplicateTests(unittest.TestCase):
    def test_exact_duplicate_is_ignored_once(self):
        res = ingest_lines([line(obs(1, 1.0)), line(obs(1, 1.0)), line(obs(2, 2.0))])
        self.assertEqual(len(res.accepted), 2)
        self.assertEqual(res.duplicates, [2])
        self.assertEqual(res.rejected, [])

    def test_same_msg_id_different_content_is_a_conflict(self):
        res = ingest_lines([line(obs(1, 1.0)), line(obs(1, 9.0, track=99))])
        self.assertEqual(len(res.accepted), 1)
        self.assertEqual(res.accepted[0].msg.video_t_s, 1.0)  # first one wins
        self.assertEqual(res.rejected[0].reason, "conflicting_duplicate")

    def test_same_msg_id_in_two_sessions_is_not_a_duplicate(self):
        res = ingest_lines([line(obs(1, 1.0)), line(obs(1, 1.0, sid="run-20261205-testvideo-03"))])
        self.assertEqual(len(res.accepted), 2)
        self.assertEqual(res.duplicates, [])
        self.assertEqual(len(res.sessions), 2)


class OrderTests(unittest.TestCase):
    def test_capture_order_differs_from_send_order(self):
        # disappearance is decided ~4 s later but carries the last-seen time; VLM arrives later still
        lines = [line(obs(1, 18.2)), line(obs(2, 19.0, track=8, cls="book")),
                 line(event(1, 18.2133, vlm=True)), line(obs(3, 23.0, track=8, cls="book")),
                 line(vlm_obs(4, 18.2133, "ev-000001"))]
        res = ingest_lines(lines)
        ordered = [a.msg.msg_id for a in res.in_capture_order(SID)]
        self.assertEqual(ordered, ["obs-000001", "ev-000001", "obs-000004", "obs-000002", "obs-000003"])
        self.assertEqual(res.out_of_order, 2)

    def test_ties_keep_send_order(self):
        res = ingest_lines([line(obs(1, 5.0)), line(event(1, 5.0, "scene_change"))])
        self.assertEqual([a.line_no for a in res.in_capture_order(SID)], [1, 2])

    def test_mixed_time_bases_keep_send_order(self):
        a = obs(1, 5.0)
        b = obs(2, 1.0)
        b.pop("video_t_s")
        b["t_capture_mono_ns"] = 10
        res = ingest_lines([line(a), line(b)])
        self.assertEqual([x.line_no for x in res.in_capture_order(SID)], [1, 2])
        self.assertEqual(res.out_of_order, 0)

    def test_sessions_are_never_ordered_against_each_other(self):
        other = "run-20261205-webcam-01"
        res = ingest_lines([line(obs(1, 50.0)), line(obs(1, 1.0, sid=other))])
        self.assertEqual(res.out_of_order, 0)
        self.assertEqual([a.msg.video_t_s for a in res.in_capture_order(other)], [1.0])


class DelayedVlmTests(unittest.TestCase):
    def test_answer_linked_to_its_request(self):
        res = ingest_lines([line(event(1, 18.2, vlm=True)), line(vlm_obs(5, 18.2, "ev-000001"))])
        ans = res.vlm_answers[(SID, "ev-000001")]
        self.assertEqual(ans.msg.msg_id, "obs-000005")
        self.assertEqual(ans.msg.objects[0].location.text, "on the grey shelving unit")
        self.assertEqual(res.unanswered_requests, [])

    def test_failure_error_counts_as_the_answer(self):
        res = ingest_lines([line(event(1, 3.0, vlm=True)), line(error(1, 3.0, "VLM_TIMEOUT", "ev-000001"))])
        self.assertIn((SID, "ev-000001"), res.vlm_failures)
        self.assertEqual(res.unanswered_requests, [])

    def test_unanswered_orphan_and_repeated(self):
        res = ingest_lines([
            line(event(1, 1.0, vlm=True)),                 # never answered
            line(event(2, 2.0, vlm=True, track=8)),
            line(vlm_obs(1, 2.0, "ev-000002", track=8)),
            line(vlm_obs(2, 2.0, "ev-000002", track=8)),   # second answer to the same request
            line(vlm_obs(3, 4.0, "ev-000099")),            # no such request
            line(event(3, 5.0, vlm=False)),                # did not ask: no bookkeeping
        ])
        self.assertEqual(res.unanswered_requests, [(SID, "ev-000001")])
        self.assertEqual([a.msg.msg_id for a in res.repeated_vlm_answers], ["obs-000002"])
        self.assertEqual([a.msg.msg_id for a in res.orphan_vlm_answers], ["obs-000003"])

    def test_vlm_answer_without_objects_is_kept(self):
        d = vlm_obs(1, 6.0, "ev-000001")
        d["objects"] = []
        res = ingest_lines([line(event(1, 6.0, vlm=True)), line(d)])
        self.assertEqual(res.vlm_answers[(SID, "ev-000001")].msg.objects, [])

    def test_internal_error_answers_its_request(self):
        # Person A's vlm_worker.classify_error returns INTERNAL for an unexpected VLM crash.
        res = ingest_lines([line(event(1, 4.0, "scene_change", vlm=True)),
                            line(error(1, 4.0, "INTERNAL", "ev-000001"))])
        self.assertEqual(res.vlm_failures[(SID, "ev-000001")].msg.code, "INTERNAL")
        self.assertEqual(res.unanswered_requests, [])
        self.assertEqual(res.vlm_answers, {})
        self.assertEqual(res.summary()["vlm_failed"], 1)
        self.assertFalse(any(a.msg.msg_type == "observation" for a in res.evidence()))

    def test_internal_error_unrelated_to_a_request_is_only_a_diagnostic(self):
        res = ingest_lines([line(event(1, 4.0, vlm=False)), line(error(1, 4.0, "INTERNAL", "ev-000001")),
                            line(error(2, 5.0, "INTERNAL", None))])
        self.assertEqual(res.vlm_failures, {})
        self.assertEqual(res.unanswered_requests, [])
        self.assertEqual(len(res.diagnostics()), 2)

    def test_queue_full_is_a_capacity_diagnostic_not_an_answer(self):
        # Person A: the event goes out with vlm_requested=false, then QUEUE_FULL with related_msg_id.
        res = ingest_lines([line(event(1, 3.0, "scene_change", vlm=False)),
                            line(error(1, 3.0, "QUEUE_FULL", "ev-000001"))])
        self.assertEqual([a.msg.related_msg_id for a in res.queue_full], ["ev-000001"])
        self.assertEqual(res.vlm_failures, {})
        self.assertEqual(res.vlm_answers, {})
        self.assertEqual(res.unanswered_requests, [])
        self.assertEqual(res.orphan_vlm_answers, [])
        self.assertEqual(res.summary()["vlm_queue_full"], 1)
        self.assertEqual(res.summary()["vlm_failed"], 0)
        self.assertEqual([a.msg.msg_type for a in res.evidence()], ["event"])

    def test_queue_full_does_not_disturb_other_requests(self):
        res = ingest_lines([line(event(1, 1.0, vlm=True)),
                            line(event(2, 2.0, "scene_change", vlm=False)),
                            line(error(1, 2.0, "QUEUE_FULL", "ev-000002")),
                            line(vlm_obs(1, 1.0, "ev-000001"))])
        self.assertIn((SID, "ev-000001"), res.vlm_answers)
        self.assertEqual(len(res.queue_full), 1)
        self.assertEqual(res.unanswered_requests, [])


class UncertainDisappearanceTests(unittest.TestCase):
    def test_disappearance_is_accepted_as_evidence_not_altered(self):
        res = ingest_lines([line(obs(1, 1.0)), line(event(1, 1.0))])
        ev = [a.msg for a in res.evidence() if a.msg.msg_type == "event"][0]
        self.assertEqual(ev.evidence["track_end"], "uncertain_disappearance")
        self.assertEqual(ev.to_location, None)  # ingestion invents no destination


class CameraGapTests(unittest.TestCase):
    def test_closed_and_open_gaps(self):
        res = ingest_lines([line(status(1, 10.0, "ok")), line(status(2, 12.0, "disconnected")),
                            line(status(3, 15.0, "disconnected")), line(status(4, 18.0, "ok")),
                            line(status(5, 30.0, "disconnected"))])
        self.assertEqual([(g.start, g.end) for g in res.camera_gaps], [(12.0, 18.0), (30.0, None)])

    def test_mono_session_gaps_use_nanoseconds(self):
        res = ingest_lines([line(times(status(1, 0, "disconnected"), t_capture_mono_ns=1_000)),
                            line(times(status(2, 0, "ok"), t_capture_mono_ns=3_000))])
        self.assertEqual([(g.start, g.end, g.time_basis) for g in res.camera_gaps],
                         [(1_000, 3_000, "t_capture_mono_ns")])

    def test_no_silent_video_fallback_for_gaps(self):
        # statuses carry only mono time, the observation only video time: no single basis for the session
        res = ingest_lines([line(obs(1, 1.0)),
                            line(times(status(1, 0, "disconnected"), t_capture_mono_ns=1_000)),
                            line(times(status(2, 0, "ok"), t_capture_mono_ns=3_000))])
        self.assertEqual(res.camera_gaps, [])
        self.assertEqual(res.camera_gaps_unavailable, {SID: "mixed_time_fields"})
        self.assertEqual(res.summary()["camera_gaps_unavailable"], {SID: "mixed_time_fields"})

    def test_wall_only_gaps_are_reported_unavailable(self):
        res = ingest_lines([line(times(status(1, 0, "disconnected"), t_capture_wall=WALL))])
        self.assertEqual((res.camera_gaps, res.camera_gaps_unavailable), ([], {SID: "wall_time_only"}))

    def test_unsupported_session_without_disconnects_reports_no_gap_problem(self):
        res = ingest_lines([line(times(status(1, 0, "ok"), t_capture_wall=WALL))])
        self.assertEqual(res.camera_gaps_unavailable, {})

    def test_gap_creates_no_evidence(self):
        res = ingest_lines([line(status(1, 12.0, "disconnected")),
                            line(error(1, 12.0, "CAMERA_DISCONNECTED", None))])
        self.assertEqual(res.evidence(), [])


class SessionTimeBasisTests(unittest.TestCase):
    def test_video_session(self):
        res = ingest_lines([line(obs(1, 1.0)), line(event(1, 2.0)), line(status(1, 3.0, "ok"))])
        self.assertEqual(res.session_time_basis(SID), "video_t_s")
        self.assertEqual(res.unsupported_sessions(), {})
        self.assertEqual(res.summary()["time_bases"], {SID: "video_t_s"})

    def test_mono_session_is_ordered_by_nanoseconds(self):
        res = ingest_lines([line(times(obs(1, 0), t_capture_mono_ns=2_000)),
                            line(times(obs(2, 0), t_capture_mono_ns=1_000))])
        self.assertEqual(res.session_time_basis(SID), "t_capture_mono_ns")
        self.assertEqual([a.msg.msg_id for a in res.in_capture_order(SID)], ["obs-000002", "obs-000001"])

    def test_wall_time_only_session_is_unsupported(self):
        res = ingest_lines([line(times(obs(1, 0), t_capture_wall=WALL)),
                            line(times(obs(2, 0), t_capture_wall=WALL))])
        self.assertEqual(len(res.accepted), 2)  # still valid contract messages, kept
        self.assertIsNone(res.session_time_basis(SID))
        self.assertEqual(res.unsupported_sessions(), {SID: "wall_time_only"})
        self.assertEqual([a.line_no for a in res.in_capture_order(SID)], [1, 2])  # send order kept

    def test_mixed_time_fields_are_unsupported(self):
        res = ingest_lines([line(obs(1, 1.0)), line(times(obs(2, 0), t_capture_mono_ns=5)),
                            line(times(obs(3, 0), t_capture_wall=WALL))])
        self.assertIsNone(res.session_time_basis(SID))
        self.assertEqual(res.unsupported_sessions(), {SID: "mixed_time_fields"})
        self.assertEqual(res.out_of_order, 0)

    def test_both_fields_on_every_message_selects_video(self):  # documented rule: video_t_s first
        res = ingest_lines([line(times(obs(1, 0), video_t_s=2.0, t_capture_mono_ns=100)),
                            line(times(obs(2, 0), video_t_s=1.0, t_capture_mono_ns=200))])
        self.assertEqual(res.session_time_basis(SID), "video_t_s")
        self.assertEqual([a.msg.msg_id for a in res.in_capture_order(SID)], ["obs-000002", "obs-000001"])

    def test_mono_on_every_message_but_video_on_some_selects_mono(self):
        res = ingest_lines([line(times(obs(1, 0), video_t_s=2.0, t_capture_mono_ns=100)),
                            line(times(obs(2, 0), t_capture_mono_ns=200))])
        self.assertEqual(res.session_time_basis(SID), "t_capture_mono_ns")

    def test_each_session_gets_its_own_basis(self):
        other = "run-20261205-webcam-01"
        res = ingest_lines([line(obs(1, 1.0)), line(times(obs(1, 0, sid=other), t_capture_mono_ns=9))])
        self.assertEqual(res.summary()["time_bases"], {SID: "video_t_s", other: "t_capture_mono_ns"})
        with self.assertRaises(KeyError):
            res.session_time_basis("no-such-session")

    def test_large_video_time_is_valid(self):
        res = ingest_lines([line(obs(1, 20_000_000.0))])
        self.assertEqual((len(res.accepted), res.session_time_basis(SID)), (1, "video_t_s"))


class NonFiniteTimeTests(unittest.TestCase):
    def test_infinity_and_nan_are_rejected_and_later_lines_continue(self):
        lines = [line(obs(1, 0.0))]
        for i, v in enumerate((float("inf"), float("-inf"), float("nan")), start=2):
            lines.append(line(times(obs(i, 0), video_t_s=v)))  # json.dumps writes Infinity / -Infinity / NaN
        lines.append(line(times(obs(5, 0), t_capture_mono_ns=float("inf"))))
        lines.append(line(obs(6, 3.5)))
        res = ingest_lines(lines)
        self.assertIn("Infinity", lines[1])
        self.assertEqual([a.line_no for a in res.accepted], [1, 6])
        self.assertEqual([(r.line_no, r.reason) for r in res.rejected],
                         [(2, "non_finite_time"), (3, "non_finite_time"), (4, "non_finite_time"),
                          (5, "non_finite_time")])
        self.assertIn("video_t_s", res.rejected[0].detail)
        self.assertEqual(res.accepted[0].msg.video_t_s, 0.0)  # zero stays valid, unchanged


class EmptyInputTests(unittest.TestCase):
    def test_empty_iterable(self):
        res = ingest_lines([])
        self.assertEqual(res.summary()["accepted"], 0)
        self.assertEqual(res.sessions, [])
        self.assertEqual(res.evidence(), [])

    def test_empty_and_whitespace_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "messages.jsonl"
            p.write_text("\n  \n", encoding="utf-8")
            res = ingest_file(p)
        self.assertEqual((len(res.accepted), res.blank_lines), (0, 2))

    def test_session_with_no_observations(self):
        res = ingest_lines([line(status(1, 0.0, "ok")), line(event(1, 2.0, "scene_change"))])
        self.assertEqual([a.msg.msg_type for a in res.evidence()], ["event"])

    def test_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            ingest_file(REPO_ROOT / "memory" / "tests" / "no_such_messages.jsonl")

    def test_file_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "messages.jsonl"
            p.write_text("\n".join([line(obs(1, 1.0)), "garbage", line(event(1, 2.0))]) + "\n", encoding="utf-8")
            res = ingest_file(p)
        self.assertEqual((len(res.accepted), len(res.rejected)), (2, 1))


class GraphAgreementTests(unittest.TestCase):
    def test_graph_accepts_exactly_the_sessions_ingest_supports(self):
        from memory.graph import GraphError, MemoryGraph, TIME_BASES
        from memory.ingest import GRAPH_TIME_BASES
        self.assertEqual(GRAPH_TIME_BASES, TIME_BASES)
        sids = {"video": "run-a-01", "mono": "run-b-01", "wall": "run-c-01", "mixed": "run-d-01"}
        res = ingest_lines([
            line(obs(1, 1.0, sid=sids["video"])), line(status(1, 2.0, "disconnected", sid=sids["video"])),
            line(status(2, 4.0, "ok", sid=sids["video"])),
            line(times(obs(1, 0, sid=sids["mono"]), t_capture_mono_ns=7)),
            line(times(obs(1, 0, sid=sids["wall"]), t_capture_wall=WALL)),
            line(obs(1, 1.0, sid=sids["mixed"])), line(times(obs(2, 0, sid=sids["mixed"]), t_capture_mono_ns=7)),
        ])
        g = MemoryGraph()
        for sid in res.sessions:
            basis = res.session_time_basis(sid)
            if basis is None:
                with self.assertRaises(GraphError):
                    g.add_session(sid, basis)
            else:
                self.assertEqual(g.add_session(sid, basis).time_basis, basis)
        self.assertEqual(sorted(k.session_id for k in (n.key for n in g.nodes())), [sids["video"], sids["mono"]])
        for gap in res.camera_gaps:  # ingest gaps fit the graph session they belong to
            g.add_coverage_gap(gap.session_id, gap.start, gap.end, gap.time_basis)
        self.assertEqual(len(g.to_dict()["nodes"]), 2)


class IsolationTests(unittest.TestCase):
    def test_ingest_does_not_import_torch_or_open_sqlite(self):
        code = ("import sys; sys.path.insert(0, r'%s'); import memory.ingest; "
                "bad = [m for m in ('torch', 'ultralytics', 'sqlite3', 'graph_memory', 'perception') "
                "if m in sys.modules]; print(','.join(bad))" % REPO_ROOT)
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        self.assertEqual(out.stdout.strip(), "")


if __name__ == "__main__":
    unittest.main()
