"""Graph tests (Stage 2.1 structures plus the Stage 2.2 additions): no message handling, no database.

Run from the repository root:
    .venv\\Scripts\\python.exe -m unittest discover -s memory/tests -v
"""
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from memory.graph import (  # noqa: E402
    DUPLICATE_EDGE_TYPES, EDGE_TYPES, OBJECT_BASES, SEEN_STATES, SPATIAL_RELATIONS, STRUCTURAL_EDGE_TYPES, EventKey,
    GraphConfig, GraphError, LocationClaimKey, MemoryGraph, ObjectKey, ObjectNode, PlaceKey, PlaceNode, SessionKey,
    SightingKey, SpatialRelationKey, SpatialRelationNode, TrackKey, VlmAnswerKey, detector_frame,
    FRAME_IDENTITIES,
)

S1 = "run-20261205-testvideo-02"
S2 = "run-20261205-testvideo-03"
VIDEO = "video_t_s"
MONO = "t_capture_mono_ns"
BAD_TIMES = (float("nan"), float("inf"), -float("inf"), -0.5, "1.0", None, True)


def det_sighting(g, msg_id, track_key, t, cls="bottle"):
    return g.add_sighting(SightingKey(track_key.session_id, msg_id, track_key), t, "observed", cls, "visible",
                          "tracker", confidence_value=0.8, confidence_kind="detector_score",
                          bbox=[0.4, 0.5, 0.5, 0.7])


def vlm_answer(g, msg_id, session_id, t, request_ref="ev-000001", count=1):
    """The answer node of a VLM message (created once per msg_id)."""
    key = VlmAnswerKey(session_id, msg_id)
    if key not in g:
        g.add_vlm_answer(key, t, request_ref, count)
    return key


def vlm_sighting(g, msg_id, track_key, t, cls="bottle"):
    vlm_answer(g, msg_id, track_key.session_id, t)
    return g.add_sighting(SightingKey(track_key.session_id, msg_id, track_key), t, "vlm_interpreted", cls,
                          "visible", "vlm", description="black water bottle")


def seen(g, msg_id, track_key, t):
    """A detector sighting (it updates the track's first_seen / last_seen by itself)."""
    return det_sighting(g, msg_id, track_key, t)


def hide(g, track_key, t, cause="ev-hide"):
    """Make a track non-visible so it may be closed."""
    g.set_track_status(track_key, "not_currently_visible", t, cause)


# ------------------------------------------------------------------ track instances
class TrackInstanceTests(unittest.TestCase):
    def setUp(self):
        self.g = MemoryGraph()
        self.g.add_session(S1, VIDEO)

    def test_open_returns_same_instance_while_open(self):
        a = self.g.open_track(S1, 7)
        b = self.g.open_track(S1, 7)
        self.assertEqual(a.key, TrackKey(S1, 7, 1))
        self.assertEqual(a.key, b.key)
        self.assertEqual(len(self.g.tracks_in(S1)), 1)

    def test_reused_track_id_after_close_is_a_new_instance(self):
        first = self.g.open_track(S1, 7).key
        self.g.close_track(first)
        second = self.g.open_track(S1, 7).key
        self.g.close_track(second)
        third = self.g.open_track(S1, 7).key
        self.assertEqual([k.instance for k in (first, second, third)], [1, 2, 3])
        self.assertTrue(self.g.get(first).closed)
        self.assertFalse(self.g.get(third).closed)
        self.assertEqual(str(second), f"trk:{S1}:7#2")

    def test_closed_track_is_never_reopened(self):
        k = self.g.open_track(S1, 7).key
        self.g.close_track(k)
        with self.assertRaises(GraphError):
            self.g.close_track(k)
        self.assertNotEqual(self.g.open_track(S1, 7).key, k)
        self.assertTrue(self.g.get(k).closed)

    def test_identity_is_the_structured_fields_not_the_string(self):
        k = self.g.open_track(S1, 7).key
        self.assertEqual(self.g.get(TrackKey(S1, 7, 1)).key, k)
        with self.assertRaises(GraphError):
            self.g.get(str(k))  # display string is not a key

    def test_open_track_creates_in_session_edge(self):
        k = self.g.open_track(S1, 7).key
        self.assertEqual([(e.type, e.target) for e in self.g.edges_from(k)], [("IN_SESSION", SessionKey(S1))])

    def test_track_needs_known_session_and_valid_id(self):
        for bad in ("7", -1, True, 1.0):
            with self.assertRaises(GraphError):
                self.g.open_track(S1, bad)
        with self.assertRaises(GraphError):
            self.g.open_track("no-such-session", 1)


class SessionSeparationTests(unittest.TestCase):
    def test_same_track_id_in_two_sessions_gives_two_keys(self):
        g = MemoryGraph()
        g.add_session(S1, VIDEO)
        g.add_session(S2, VIDEO)
        a = g.open_track(S1, 7).key
        b = g.open_track(S2, 7).key
        self.assertNotEqual(a, b)
        self.assertEqual([t.key for t in g.tracks_in(S1)], [a])
        self.assertEqual([t.key for t in g.tracks_in(S2)], [b])
        self.assertEqual(b.instance, 1)


# ------------------------------------------------------------------ track updates
class TrackUpdateTests(unittest.TestCase):
    def setUp(self):
        self.g = MemoryGraph()
        self.g.add_session(S1, VIDEO)
        self.k = self.g.open_track(S1, 7).key

    def test_class_votes_and_label(self):
        self.g.add_class_vote(self.k, "book", 0.6)
        self.g.add_class_vote(self.k, "notebook", 0.5)
        self.g.add_class_vote(self.k, "notebook", 0.3)
        node = self.g.get(self.k)
        self.assertEqual(node.class_votes, (("book", 0.6), ("notebook", 0.8)))
        self.assertEqual(node.label, "notebook")

    def test_label_tie_is_deterministic(self):
        self.g.add_class_vote(self.k, "notebook", 1.0)
        self.g.add_class_vote(self.k, "book", 1.0)
        self.assertEqual(self.g.get(self.k).label, "book")

    def test_vote_sums_do_not_depend_on_order(self):  # I4 regression
        g2 = MemoryGraph()
        g2.add_session(S1, VIDEO)
        k2 = g2.open_track(S1, 7).key
        for w in (0.1, 0.2, 0.3):
            self.g.add_class_vote(self.k, "bottle", w)
        for w in (0.3, 0.2, 0.1):
            g2.add_class_vote(k2, "bottle", w)
        self.assertEqual(self.g.get(self.k).class_votes, (("bottle", 0.6),))
        self.assertEqual(self.g.get(self.k).class_votes, g2.get(k2).class_votes)
        self.assertEqual(self.g.to_dict(), g2.to_dict())

    def test_bad_votes_are_rejected(self):
        for bad in (float("nan"), float("inf"), -0.1, "1", True, 0, 0.0, 1e-12, 4e-10):
            with self.subTest(weight=bad), self.assertRaises(GraphError):
                self.g.add_class_vote(self.k, "bottle", bad)
        for bad_cls in ("", 5, None, ["bottle"]):
            with self.assertRaises(GraphError):
                self.g.add_class_vote(self.k, bad_cls, 1.0)
        self.assertEqual(self.g.get(self.k).class_votes, ())

    def test_vote_precision_is_one_nano_unit(self):
        self.g.add_class_vote(self.k, "cup", 1e-9)
        self.g.add_class_vote(self.k, "cup", 6e-10)  # rounds to 1 nano-unit, not to 0
        self.assertEqual(self.g.get(self.k).class_vote_units, (("cup", 2),))

    def test_closed_track_rejects_votes(self):
        self.g.close_track(self.k)
        with self.assertRaises(GraphError):
            self.g.add_class_vote(self.k, "bottle")

    def test_record_track_seen_is_no_longer_public(self):
        self.assertFalse(hasattr(MemoryGraph, "record_track_seen"))

    def test_nodes_are_immutable_outside_the_graph(self):
        node = self.g.get(self.k)
        with self.assertRaises(Exception):
            node.closed = True


# ------------------------------------------------------------------ status chronology (I1, I2)
class StatusTests(unittest.TestCase):
    def setUp(self):
        self.g = MemoryGraph()
        self.g.add_session(S1, VIDEO)
        self.k = self.g.open_track(S1, 7).key

    def test_current_status_is_the_latest_in_time_not_the_last_call(self):
        self.g.set_track_status(self.k, "visible", 5.0, "obs-000005")
        self.g.set_track_status(self.k, "not_currently_visible", 2.0, "ev-000001")  # older evidence
        node = self.g.get(self.k)
        self.assertEqual(node.status, "visible")
        self.assertEqual([c.t for c in node.status_history], [2.0, 5.0])

    def test_history_order_does_not_depend_on_call_order(self):
        entries = [("visible", 1.0, "obs-1"), ("not_currently_visible", 3.0, "ev-2"), ("visible", 2.0, "obs-2")]
        g2 = MemoryGraph()
        g2.add_session(S1, VIDEO)
        k2 = g2.open_track(S1, 7).key
        for s, t, c in entries:
            self.g.set_track_status(self.k, s, t, c)
        for s, t, c in reversed(entries):
            g2.set_track_status(k2, s, t, c)
        self.assertEqual(self.g.get(self.k).status_history, g2.get(k2).status_history)
        self.assertEqual(self.g.get(self.k).status, "not_currently_visible")

    def test_equal_times_have_a_fixed_tie_break(self):
        # The disappearance is dated at the last-seen moment, the same time as the last sighting.
        self.g.set_track_status(self.k, "not_currently_visible", 18.2, "ev-000022")
        self.g.set_track_status(self.k, "visible", 18.2, "obs-000150")
        self.assertEqual(self.g.get(self.k).status, "not_currently_visible")
        self.g.set_track_status(self.k, "possibly_carried", 18.2, "ev-000023")
        self.assertEqual(self.g.get(self.k).status, "possibly_carried")

    def test_duplicate_entry_and_unknown_status_rejected(self):
        self.g.set_track_status(self.k, "visible", 1.0, "obs-1")
        with self.assertRaises(GraphError):
            self.g.set_track_status(self.k, "visible", 1.0, "obs-1")
        for bad in ("unknown_gap", "removed", "lost", ""):
            with self.assertRaises(GraphError):
                self.g.set_track_status(self.k, bad, 2.0)

    def test_closed_track_never_becomes_visible_again(self):
        self.g.set_track_status(self.k, "visible", 5.0, "obs-5")
        self.g.set_track_status(self.k, "not_currently_visible", 5.0, "ev-2")
        self.g.close_track(self.k)
        with self.assertRaises(GraphError):
            self.g.set_track_status(self.k, "visible", 9.0, "obs-9")
        with self.assertRaises(GraphError):  # needs its evidence
            self.g.set_track_status(self.k, "not_currently_visible", 5.0)
        self.g.set_track_status(self.k, "not_currently_visible", 4.0, "ev-1")  # older: history only
        self.assertEqual(self.g.get(self.k).status, "not_currently_visible")
        self.g.set_track_status(self.k, "possibly_carried", 6.0, "ev-3")
        self.assertEqual(self.g.get(self.k).status, "possibly_carried")
        self.assertEqual(len(self.g.get(self.k).status_history), 4)  # failed calls left nothing behind

    def test_none_cause_is_ordered_before_any_cause_and_empty_cause_rejected(self):
        self.g.set_track_status(self.k, "visible", 1.0, "obs-1")
        self.g.set_track_status(self.k, "visible", 1.0)
        self.assertEqual([c.cause_msg_id for c in self.g.get(self.k).status_history], [None, "obs-1"])
        for bad in ("", 5, ["obs"], {"m": 1}):
            with self.subTest(cause=bad), self.assertRaises(GraphError):
                self.g.set_track_status(self.k, "visible", 2.0, bad)

    def test_status_with_and_without_cause_exports_the_same_in_any_order(self):
        def build(order):
            g = MemoryGraph()
            g.add_session(S1, VIDEO)
            k = g.open_track(S1, 7).key
            for c in ((None, "obs-1") if order else ("obs-1", None)):
                g.set_track_status(k, "visible", 1.0, c)
            return json.dumps(g.to_dict())
        self.assertEqual(build(0), build(1))


class CloseTrackTests(unittest.TestCase):
    def setUp(self):
        self.g = MemoryGraph()
        self.g.add_session(S1, VIDEO)
        self.k = self.g.open_track(S1, 7).key
        seen(self.g, "obs-1", self.k, 5.0)
        self.g.set_track_status(self.k, "visible", 5.0, "obs-1")

    def test_visible_track_cannot_be_closed(self):  # adversarial repro: visible, then close
        with self.assertRaises(GraphError):
            self.g.close_track(self.k)
        self.assertFalse(self.g.get(self.k).closed)

    def test_track_closes_after_a_non_visible_status(self):
        for status in ("not_currently_visible", "possibly_carried"):
            g = MemoryGraph()
            g.add_session(S1, VIDEO)
            k = g.open_track(S1, 7).key
            g.set_track_status(k, "visible", 5.0, "obs-1")
            g.set_track_status(k, status, 5.0, "ev-1")  # same moment: the decision outranks the sighting
            self.assertTrue(g.close_track(k).closed)
            self.assertEqual(g.get(k).status, status)

    def test_track_without_any_status_can_be_closed(self):
        k = self.g.open_track(S1, 8).key
        self.assertTrue(self.g.close_track(k).closed)


# ------------------------------------------------------------------ times (I6)
class TimeValidationTests(unittest.TestCase):
    def setUp(self):
        self.g = MemoryGraph()
        self.g.add_session(S1, VIDEO)
        self.k = self.g.open_track(S1, 7).key

    def test_bad_times_rejected_everywhere_and_leave_no_trace(self):
        for i, bad in enumerate(BAD_TIMES):
            with self.subTest(bad=bad):
                with self.assertRaises(GraphError):
                    self.g.set_track_status(self.k, "visible", bad, "obs-1")
                with self.assertRaises(GraphError):
                    det_sighting(self.g, f"obs-{i:06d}", self.k, bad)
                with self.assertRaises(GraphError):
                    self.g.add_event(EventKey(S1, f"ev-{i:06d}"), "object_appeared", bad)
                with self.assertRaises(GraphError):
                    self.g.add_coverage_gap(S1, bad, None, "video_t_s")
        node = self.g.get(self.k)
        self.assertEqual((node.first_seen, node.last_seen, node.status_history), (None, None, ()))
        self.assertEqual(len(self.g.nodes()), 2)  # session + track only
        self.assertEqual(self.g.get(SessionKey(S1)).coverage_gaps, ())

    def test_int_and_float_times_export_identically(self):  # adversarial repro: 1 vs 1.0
        def build(order):
            g = MemoryGraph()
            g.add_session(S1, VIDEO)
            k = g.open_track(S1, 7).key
            for i, t in enumerate((1, 1.0) if order else (1.0, 1)):
                seen(g, f"obs-{i}", k, t)
            g.set_track_status(k, "visible", 1 if order else 1.0, "obs-0")
            g.add_coverage_gap(S1, 2 if order else 2.0, 3.0 if order else 3, "video_t_s")
            g.add_event(EventKey(S1, "ev-1"), "object_disappeared", 1 if order else 1.0, decided_at=5)
            return json.dumps(g.to_dict())
        self.assertEqual(build(0), build(1))
        self.assertIn('"first_seen": 1.0', build(0))

    def test_mono_session_keeps_integer_nanoseconds(self):
        g = MemoryGraph()
        g.add_session(S2, time_basis="t_capture_mono_ns")
        k = g.open_track(S2, 1).key
        big = 123_456_789_012_345_679  # not exactly representable as a float
        seen(g, "obs-1", k, big)
        self.assertEqual(g.get(k).last_seen, big)
        self.assertIsInstance(g.get(k).last_seen, int)
        for bad in (1.5, 1e9, float(big)):  # floats are refused, never truncated
            with self.subTest(t=bad), self.assertRaises(GraphError):
                g.set_track_status(k, "visible", bad, "obs-1")

    def test_large_video_times_are_valid(self):  # no magnitude ceiling: 20,000,000 s is a valid video_t_s
        seen(self.g, "obs-1", self.k, 20_000_000)
        self.g.set_track_status(self.k, "visible", 20_000_000.5, "obs-1")
        self.g.add_coverage_gap(S1, 30_000_000, None, VIDEO)
        node = self.g.get(self.k)
        self.assertEqual((node.last_seen, node.status), (20_000_000.0, "visible"))
        self.assertIsInstance(node.last_seen, float)
        self.assertFalse(hasattr(__import__("memory.graph").graph, "MAX_VIDEO_T_S"))


class SessionBasisTests(unittest.TestCase):
    def test_add_session_requires_an_explicit_basis(self):
        g = MemoryGraph()
        with self.assertRaises(TypeError):  # no default any more
            g.add_session(S1)
        for bad in (None, "", "t_capture_wall", "video", "seconds", 5):
            with self.subTest(basis=bad), self.assertRaises(GraphError):
                g.add_session(S1, bad)
        self.assertNotIn(SessionKey(S1), g)

    def test_explicit_video_session(self):
        g = MemoryGraph()
        g.add_session(S1, VIDEO)
        k = g.open_track(S1, 1).key
        seen(g, "obs-1", k, 3)
        self.assertEqual(g.get(SessionKey(S1)).time_basis, VIDEO)
        self.assertEqual(g.get(k).last_seen, 3.0)

    def test_explicit_mono_session(self):
        g = MemoryGraph()
        g.add_session(S2, MONO)
        k = g.open_track(S2, 1).key
        seen(g, "obs-1", k, 5_000_000)  # a small nanosecond value stays an int, never read as seconds
        self.assertEqual(g.get(SessionKey(S2)).time_basis, MONO)
        self.assertEqual(g.get(k).last_seen, 5_000_000)
        self.assertIsInstance(g.get(k).last_seen, int)
        with self.assertRaises(GraphError):
            g.add_coverage_gap(S2, 1, 2, VIDEO)  # gap basis must match the session

    def test_graph_and_ingest_agree_on_bases(self):
        from memory.graph import TIME_BASES
        from memory.ingest import GRAPH_TIME_BASES
        self.assertEqual(TIME_BASES, GRAPH_TIME_BASES)


# ------------------------------------------------------------------ sightings and closed tracks (C3)
class SightingTests(unittest.TestCase):
    def setUp(self):
        self.g = MemoryGraph()
        self.g.add_session(S1, VIDEO)
        self.k = self.g.open_track(S1, 115).key
        seen(self.g, "obs-000150", self.k, 18.2133)

    def test_sighting_creates_seen_in_edge(self):
        s = SightingKey(S1, "obs-000150", self.k)
        self.assertEqual([(e.type, e.target) for e in self.g.edges_from(s)], [("SEEN_IN", self.k)])
        self.assertEqual(self.g.get(s).bbox, (0.4, 0.5, 0.5, 0.7))

    def test_first_detector_sighting_sets_first_and_last_seen(self):
        node = self.g.get(self.k)
        self.assertEqual((node.first_seen, node.last_seen), (18.2133, 18.2133))

    def test_later_and_earlier_detector_sightings_widen_the_range(self):
        seen(self.g, "obs-000160", self.k, 19.0)
        seen(self.g, "obs-000140", self.k, 17.5)  # capture order, not call order, decides
        node = self.g.get(self.k)
        self.assertEqual((node.first_seen, node.last_seen), (17.5, 19.0))

    def test_vlm_sightings_never_change_seen_times(self):
        vlm_sighting(self.g, "obs-000188", self.k, 25.0)  # open track, later moment
        vlm_sighting(self.g, "obs-000189", self.k, 3.0)   # open track, earlier moment
        node = self.g.get(self.k)
        self.assertEqual((node.first_seen, node.last_seen), (18.2133, 18.2133))

    def test_delayed_vlm_at_last_seen_is_accepted_on_closed_track(self):
        seen(self.g, "obs-000100", self.k, 17.0)
        hide(self.g, self.k, 18.2133, "ev-000022")
        self.g.close_track(self.k)
        s = vlm_sighting(self.g, "obs-000188", self.k, 18.2133)  # real handoff: same capture time, sent later
        self.assertEqual(s.provenance, "vlm_interpreted")
        vlm_sighting(self.g, "obs-000189", self.k, 17.0)  # first_seen boundary: also fine
        self.assertEqual(self.g.get(self.k).last_seen, 18.2133)

    def test_sighting_without_record_call_still_allows_delayed_vlm(self):  # adversarial repro (K1)
        k = self.g.open_track(S1, 1).key
        det_sighting(self.g, "obs-1", k, 10.0)
        self.g.close_track(k)  # no status was ever set, so closing is allowed
        vlm_sighting(self.g, "obs-2", k, 10.0)

    def test_closed_track_rejects_detector_and_out_of_lifetime_vlm(self):
        seen(self.g, "obs-000100", self.k, 17.0)
        hide(self.g, self.k, 18.2133)
        self.g.close_track(self.k)
        with self.assertRaises(GraphError):
            det_sighting(self.g, "obs-000200", self.k, 18.0)  # even inside the lifetime
        with self.assertRaises(GraphError):
            vlm_sighting(self.g, "obs-000201", self.k, 18.3)  # after last_seen
        with self.assertRaises(GraphError):
            vlm_sighting(self.g, "obs-000202", self.k, 16.9)  # before first_seen
        for m in ("obs-000200", "obs-000201", "obs-000202"):
            self.assertNotIn(SightingKey(S1, m, self.k), self.g)

    def test_closed_track_never_seen_rejects_vlm(self):
        k = self.g.open_track(S1, 9).key
        self.g.close_track(k)
        with self.assertRaises(GraphError):
            vlm_sighting(self.g, "obs-000300", k, 0.0)

    def test_failed_insertion_changes_nothing(self):
        before = (self.g.to_dict(), self.g.get(self.k))
        failures = [
            lambda: det_sighting(self.g, "obs-000150", self.k, 30.0),  # duplicate key, later time
            lambda: self.g.add_sighting(SightingKey(S1, "obs-1", self.k), 30.0, "observed", "bottle", "visible",
                                        "tracker", bbox=[0.5, 0.5, 0.4, 0.4]),
            lambda: self.g.add_sighting(SightingKey(S1, "obs-2", self.k), 30.0, "observed", "bottle", "visible",
                                        "tracker", description=["mutable"]),
            lambda: self.g.add_sighting(SightingKey(S1, "obs-3", self.k), 30.0, "observed", "bottle", "visible",
                                        "vlm"),
        ]
        for f in failures:
            with self.assertRaises(GraphError):
                f()
        self.assertEqual(self.g.to_dict(), before[0])
        self.assertIs(self.g.get(self.k), before[1])

    def test_text_fields_must_be_strings(self):  # adversarial repro: description=["d"] could be mutated
        for i, over in enumerate((dict(description=["d"]), dict(description={"a": 1}), dict(description=5),
                                  dict(source_component=["tracker"]), dict(source_component=""),
                                  dict(source_component="detector-2"))):
            args = dict(description=None, source_component="tracker")
            args.update(over)
            with self.subTest(case=over), self.assertRaises(GraphError):
                self.g.add_sighting(SightingKey(S1, f"obs-8{i:05d}", self.k), 1.0, "observed", "bottle", "visible",
                                    args["source_component"], description=args["description"])
        s = self.g.add_sighting(SightingKey(S1, "obs-899999", self.k), 1.0, "observed", "bottle", "visible",
                                "detector", description="")
        self.assertEqual(s.description, "")

    def test_sighting_values_are_checked(self):
        cases = [
            dict(provenance="inferred"), dict(state="gone"), dict(cls=""), dict(confidence_value=1.5),
            dict(confidence_value=float("nan")), dict(confidence_kind="guess"),
            dict(provenance="observed", confidence_kind="vlm_self_report"),
            dict(provenance="vlm_interpreted", confidence_kind="detector_score"),
            dict(bbox=[0.5, 0.5, 0.4, 0.7]), dict(bbox=[0.1, 0.1, 1.2, 0.2]), dict(bbox=[0.1, 0.2, 0.3]),
        ]
        for i, over in enumerate(cases):
            args = dict(provenance="observed", cls="bottle", state="visible", confidence_value=0.5,
                        confidence_kind=None, bbox=None)
            args.update(over)
            with self.subTest(case=over), self.assertRaises(GraphError):
                self.g.add_sighting(SightingKey(S1, f"obs-9{i:05d}", self.k), 1.0, args["provenance"], args["cls"],
                                    args["state"], "tracker", confidence_value=args["confidence_value"],
                                    confidence_kind=args["confidence_kind"], bbox=args["bbox"])

    def test_missing_track_and_mismatched_session_rejected(self):
        with self.assertRaises(GraphError):
            det_sighting(self.g, "obs-000400", TrackKey(S1, 99, 1), 2.0)
        self.g.add_session(S2, VIDEO)
        with self.assertRaises(GraphError):  # key says S2 but the track is in S1: refused when the key is built
            SightingKey(S2, "obs-000401", self.k)


# ------------------------------------------------------------------ nodes, immutability (C1)
class NodeRulesTests(unittest.TestCase):
    def setUp(self):
        self.g = MemoryGraph()
        self.g.add_session(S1, VIDEO)
        self.k = self.g.open_track(S1, 7).key

    def test_duplicate_node_is_rejected(self):
        det_sighting(self.g, "obs-000001", self.k, 1.0)
        with self.assertRaises(GraphError):
            det_sighting(self.g, "obs-000001", self.k, 1.0)
        with self.assertRaises(GraphError):
            self.g.add_session(S1, VIDEO)

    def test_there_is_no_way_to_remove(self):
        names = [n for n in dir(MemoryGraph) if not n.startswith("_")]
        self.assertFalse([n for n in names if any(w in n for w in ("remove", "delete", "drop", "clear", "prune"))])

    def test_event_evidence_is_deeply_read_only(self):
        ev = {"track_end": "uncertain_disappearance", "nested": {"a": 1, "l": [1, {"b": 2}]}}
        node = self.g.add_event(EventKey(S1, "ev-000001"), "object_disappeared", 18.2, decided_at=22.3,
                                vlm_requested=True, evidence=ev)
        ev["track_end"] = "changed"
        ev["nested"]["a"] = 99
        ev["nested"]["l"].append(3)
        stored = self.g.get(node.key).evidence
        self.assertEqual(stored["track_end"], "uncertain_disappearance")
        self.assertEqual(stored["nested"]["a"], 1)
        self.assertEqual(stored["nested"]["l"], (1, {"b": 2}))
        with self.assertRaises(TypeError):
            stored["x"] = 1
        with self.assertRaises(TypeError):
            stored["nested"]["a"] = 2
        with self.assertRaises(TypeError):
            stored["nested"]["l"][1]["b"] = 3
        with self.assertRaises(AttributeError):
            stored["nested"]["l"].append(4)

    def test_unsupported_or_non_finite_evidence_rejected(self):
        for i, bad in enumerate(({"s": {1, 2}}, {1: "x"}, {"f": float("nan")}, {"o": object()})):
            with self.assertRaises(GraphError):
                self.g.add_event(EventKey(S1, f"ev-9{i}"), "scene_change", 1.0, evidence=bad)

    def test_export_cannot_change_the_graph(self):
        self.g.add_event(EventKey(S1, "ev-000001"), "scene_change", 1.0, evidence={"l": [1]})
        d = self.g.to_dict()
        d["nodes"][-1]["evidence"]["l"].append(2)
        self.assertEqual(self.g.to_dict()["nodes"][-1]["evidence"]["l"], [1])


class EventTests(unittest.TestCase):  # M2
    def setUp(self):
        self.g = MemoryGraph()
        self.g.add_session(S1, VIDEO)

    def test_event_fields_follow_the_contract(self):
        e = self.g.add_event(EventKey(S1, "ev-1"), "object_disappeared", 11.0, priority=0.5, vlm_requested=True,
                             decided_at=15.0, evidence={"track_end": "uncertain_disappearance"})
        self.assertEqual((e.event_type, e.decided_at, e.priority), ("object_disappeared", 15.0, 0.5))

    def test_bad_event_fields_rejected(self):
        cases = [dict(event_type="banana"), dict(priority=1.5), dict(priority=-0.1), dict(priority=float("nan")),
                 dict(decided_at=10.0), dict(vlm_requested="yes"), dict(evidence=[1, 2])]
        for i, over in enumerate(cases):
            args = dict(event_type="object_disappeared", priority=0.5, decided_at=None, vlm_requested=False,
                        evidence=None)
            args.update(over)
            with self.subTest(case=over), self.assertRaises(GraphError):
                self.g.add_event(EventKey(S1, f"ev-{i}"), args["event_type"], 11.0, priority=args["priority"],
                                 vlm_requested=args["vlm_requested"], decided_at=args["decided_at"],
                                 evidence=args["evidence"])
        with self.assertRaises(GraphError):
            self.g.add_event(EventKey(S2, "ev-1"), "scene_change", 1.0)  # unknown session


# ------------------------------------------------------------------ edges (C2, I5, M3, M4)
class EdgeTests(unittest.TestCase):
    def setUp(self):
        self.g = MemoryGraph()
        self.g.add_session(S1, VIDEO)
        self.a = self.g.open_track(S1, 7).key
        self.b = self.g.open_track(S1, 40).key
        seen(self.g, "obs-000002", self.b, 1.0)
        seen(self.g, "obs-000001", self.a, 1.0)
        self.sig = SightingKey(S1, "obs-000001", self.a)
        self.vlm = vlm_sighting(self.g, "obs-000009", self.a, 1.0).key  # its answer names ev-000001
        self.ans = VlmAnswerKey(S1, "obs-000009")
        self.ev = self.g.add_event(EventKey(S1, "ev-000001"), "object_disappeared", 1.0, vlm_requested=True).key
        self.loc = self.g.add_location_claim(LocationClaimKey(S1, "obs-000009", self.a), 1.0, "ON", "vlm_text",
                                             text="on the shelf").key

    def test_every_edge_type_exists_with_the_right_endpoints(self):
        self.g.add_edge("ABOUT", self.ev, self.a)
        self.g.add_edge("ANSWERS", self.ans, self.ev)
        self.g.add_edge("POSSIBLY_SAME_AS", self.a, self.b, {"score": 0.4, "reasons": ["same_class"]})
        self.g.add_object([self.a])  # INSTANCE_OF
        ev2 = self.g.add_event(EventKey(S1, "ev-000002"), "object_disappeared", 1.0, vlm_requested=True).key
        self.g.add_edge("EVENT_DUPLICATE_OF", ev2, self.ev)
        ans2 = self.g.add_vlm_answer(VlmAnswerKey(S1, "obs-000010"), 1.0, "ev-000001", 1).key
        self.g.add_edge("ANSWER_DUPLICATE_OF", ans2, self.ans)
        place = self.g.add_place(S1, "loc_table_1").key  # Stage 2.4
        vlm_sighting(self.g, "obs-000011", self.b, 1.0)
        claim = self.g.add_location_claim(LocationClaimKey(S1, "obs-000011", self.b), 1.0, "ON", "vlm_text",
                                          location_id="loc_table_1", text="on the table").key
        self.g.add_edge("AT_PLACE", claim, place)
        anchor = {"location_id": "loc_table_1", "relation": "ON", "basis": "manual"}
        moved = self.g.add_event(EventKey(S1, "ev-000003"), "object_moved", 1.0,
                                 meta={"from_location": anchor, "to_location": anchor}).key
        self.g.add_edge("EVENT_FROM_PLACE", moved, place)
        self.g.add_edge("EVENT_TO_PLACE", moved, place)
        shared = [self.g.add_sighting(SightingKey(S1, "obs-000020", k), 1.0, "observed", "bottle", "visible",
                                      "tracker", bbox=[0.4, 0.5, 0.5, 0.7], meta={"frame_id": 30}).key
                  for k in (self.a, self.b)]  # one detector frame reporting both
        self.g.add_spatial_relation(SpatialRelationKey(S1, "co_visible", self.a, self.b), shared)  # INVOLVES
        self.assertEqual({e.type for e in self.g.edges()}, set(EDGE_TYPES))
        for e in self.g.edges():
            src_kind, dst_kind = EDGE_TYPES[e.type]
            self.assertIsInstance(e.source, src_kind)
            self.assertIsInstance(e.target, dst_kind)

    def test_structural_edges_cannot_be_added_by_hand(self):
        for etype, s, t in (("SEEN_IN", self.sig, self.b), ("IN_SESSION", self.a, SessionKey(S1)),
                            ("CLAIMS_LOCATION", self.vlm, self.loc), ("IN_ANSWER", self.sig, self.ans),
                            ("INSTANCE_OF", self.a, ObjectKey(S1, 7, 1)),
                            ("INVOLVES", SpatialRelationKey(S1, "co_visible", self.a, self.b), self.a)):
            with self.subTest(etype=etype), self.assertRaises(GraphError):
                self.g.add_edge(etype, s, t)
        self.assertEqual(STRUCTURAL_EDGE_TYPES,
                         {"SEEN_IN", "IN_SESSION", "CLAIMS_LOCATION", "IN_ANSWER", "INSTANCE_OF", "INVOLVES"})
        self.assertEqual(DUPLICATE_EDGE_TYPES, {"EVENT_DUPLICATE_OF", "ANSWER_DUPLICATE_OF"})

    def test_structural_edges_match_their_keys(self):
        self.assertEqual([e.target for e in self.g.edges_from(self.sig, "SEEN_IN")], [self.a])
        self.assertEqual([e.target for e in self.g.edges_from(self.a, "IN_SESSION")], [SessionKey(S1)])
        self.assertEqual([e.source for e in self.g.edges_to(self.loc, "CLAIMS_LOCATION")], [self.vlm])
        self.assertEqual([e.target for e in self.g.edges_from(self.vlm, "IN_ANSWER")], [self.ans])
        self.assertEqual(self.g.edges_from(self.sig, "IN_ANSWER"), [])  # detector sightings have no answer

    def test_edges_never_cross_sessions(self):
        self.g.add_session(S2, VIDEO)
        c = self.g.open_track(S2, 7).key
        seen(self.g, "obs-000001", c, 1.0)
        vlm_sighting(self.g, "obs-000002", c, 1.0)
        other_ans = VlmAnswerKey(S2, "obs-000002")  # also names ev-000001, but in S2
        other_ev = self.g.add_event(EventKey(S2, "ev-000001"), "scene_change", 1.0, vlm_requested=True).key
        for etype, s, t in (("POSSIBLY_SAME_AS", self.a, c), ("ANSWERS", self.ans, other_ev),
                            ("ANSWERS", other_ans, self.ev), ("ABOUT", self.ev, c)):
            with self.subTest(etype=etype, s=str(s)), self.assertRaises(GraphError):
                self.g.add_edge(etype, s, t)

    def test_answers_must_come_from_an_answer_node(self):
        for source in (self.sig, self.vlm):  # a detector or VLM sighting is not an answer
            with self.subTest(source=str(source)), self.assertRaises(GraphError):
                self.g.add_edge("ANSWERS", source, self.ev)

    def test_unknown_type_wrong_kinds_missing_node_self_link_and_duplicates(self):
        with self.assertRaises(GraphError):
            self.g.add_edge("NEXT_TO", self.a, self.b)
        with self.assertRaises(GraphError):
            self.g.add_edge("ABOUT", self.a, self.ev)  # reversed direction
        with self.assertRaises(GraphError):
            self.g.add_edge("POSSIBLY_SAME_AS", self.a, TrackKey(S1, 999, 1))
        with self.assertRaises(GraphError):
            self.g.add_edge("POSSIBLY_SAME_AS", self.a, self.a)
        self.g.add_edge("ABOUT", self.ev, self.a)
        with self.assertRaises(GraphError):
            self.g.add_edge("ABOUT", self.ev, self.a)

    def test_possibly_same_as_is_undirected_and_stored_once(self):
        e = self.g.add_edge("POSSIBLY_SAME_AS", self.b, self.a, {"score": 0.4})
        self.assertEqual((e.source, e.target), (self.a, self.b))  # canonical: smaller key first
        with self.assertRaises(GraphError):
            self.g.add_edge("POSSIBLY_SAME_AS", self.a, self.b)  # the reverse is the same edge
        self.assertEqual(len(self.g.edges_from(self.a, "POSSIBLY_SAME_AS")), 1)
        self.assertEqual(len(self.g.edges_from(self.b, "POSSIBLY_SAME_AS")), 1)
        self.assertEqual([x for x in self.g.edges() if x.type == "POSSIBLY_SAME_AS"], [e])

    def test_undirected_edge_is_not_double_counted(self):  # adversarial repro: listed in both from and to
        self.g.add_edge("POSSIBLY_SAME_AS", self.b, self.a)
        for k in (self.a, self.b):
            both = self.g.edges_from(k, "POSSIBLY_SAME_AS") + self.g.edges_to(k, "POSSIBLY_SAME_AS")
            self.assertEqual(len(both), 1)

    def test_valid_answer(self):
        e = self.g.add_edge("ANSWERS", self.ans, self.ev)
        self.assertEqual((e.source, e.target), (self.ans, self.ev))

    def test_answers_needs_a_vlm_request(self):  # adversarial repro: vlm_requested=False accepted
        no_req = self.g.add_event(EventKey(S1, "ev-000002"), "scene_change", 1.0, vlm_requested=False).key
        ans = vlm_answer(self.g, "obs-000010", S1, 1.0, request_ref="ev-000002", count=0)
        with self.assertRaises(GraphError):
            self.g.add_edge("ANSWERS", ans, no_req)

    def test_answer_links_only_to_its_exact_request_ref(self):  # one answer answers exactly one event
        other = self.g.add_event(EventKey(S1, "ev-000003"), "scene_change", 1.0, vlm_requested=True).key
        with self.assertRaises(GraphError):  # same session, same time, requested a look: still not its request
            self.g.add_edge("ANSWERS", self.ans, other)
        self.g.add_edge("ANSWERS", self.ans, self.ev)
        with self.assertRaises(GraphError):
            self.g.add_edge("ANSWERS", self.ans, self.ev)  # duplicate relationship
        vlm_sighting(self.g, "obs-000009", self.b, 1.0)  # same VLM message, another object: same answer node
        self.assertEqual([e.target for e in self.g.edges_from(self.ans, "ANSWERS")], [self.ev])
        self.assertEqual(len(self.g.edges_to(self.ans, "IN_ANSWER")), 2)
        second = vlm_answer(self.g, "obs-000011", S1, 1.0, request_ref="ev-000001", count=0)
        self.g.add_edge("ANSWERS", second, self.ev)  # a second answer to the same request is allowed
        self.assertEqual(len(self.g.edges_to(self.ev, "ANSWERS")), 2)

    def test_lookups_in_both_directions_are_stable(self):
        self.g.add_edge("ANSWERS", self.ans, self.ev)
        self.assertEqual([e.type for e in self.g.edges_from(self.vlm)], ["CLAIMS_LOCATION", "IN_ANSWER", "SEEN_IN"])
        self.assertEqual([e.source for e in self.g.edges_to(self.a, "SEEN_IN")], [self.sig, self.vlm])
        self.assertEqual([e.source for e in self.g.edges_to(self.ev)], [self.ans])

    def test_edge_props_are_deeply_read_only(self):
        props = {"score": 0.4, "reasons": ["same_class", {"gap_s": 1.2}]}
        e = self.g.add_edge("POSSIBLY_SAME_AS", self.a, self.b, props)
        props["score"] = 1.0
        props["reasons"].append("x")
        stored = self.g.edges_from(self.a, "POSSIBLY_SAME_AS")[0].props
        self.assertEqual(stored["score"], 0.4)
        self.assertEqual(stored["reasons"], ("same_class", {"gap_s": 1.2}))
        with self.assertRaises(TypeError):
            e.props["score"] = 0.9
        with self.assertRaises(AttributeError):
            e.props["reasons"].append("y")
        with self.assertRaises(TypeError):
            e.props["reasons"][1]["gap_s"] = 9

    def test_edge_type_keyword_and_read_only_tables(self):
        self.g.add_edge(edge_type="ABOUT", source=self.ev, target=self.a)
        with self.assertRaises(TypeError):
            EDGE_TYPES["X"] = (TrackKey, TrackKey)
        with self.assertRaises(AttributeError):
            self.g.config = GraphConfig()


# ------------------------------------------------------------------ location claims (M1)
class LocationClaimTests(unittest.TestCase):
    def setUp(self):
        self.g = MemoryGraph()
        self.g.add_session(S1, VIDEO)
        self.k = self.g.open_track(S1, 7).key
        seen(self.g, "obs-000001", self.k, 18.2)

    def claim(self, msg, relation="ON", basis="vlm_text", text="on the grey shelving unit", t=18.2):
        if SightingKey(S1, msg, self.k) not in self.g:
            vlm_sighting(self.g, msg, self.k, t)
        return self.g.add_location_claim(LocationClaimKey(S1, msg, self.k), t, relation, basis, text=text)

    def test_claim_is_stored_as_received_with_its_edge(self):
        c = self.claim("obs-000009")
        self.assertEqual((c.relation, c.basis, c.location_id, c.text),
                         ("ON", "vlm_text", "unknown", "on the grey shelving unit"))
        self.assertEqual([e.source for e in self.g.edges_to(c.key, "CLAIMS_LOCATION")],
                         [SightingKey(S1, "obs-000009", self.k)])

    def test_two_conflicting_claims_are_both_kept(self):
        self.claim("obs-000009", text="on the wooden table")
        self.claim("obs-000010", relation="NEAR", text="next to the laptop", t=18.0)
        texts = sorted(n.text for n in self.g.nodes() if hasattr(n, "relation"))
        self.assertEqual(texts, ["next to the laptop", "on the wooden table"])

    def test_all_contract_relations_accepted_and_others_rejected(self):
        for i, rel in enumerate(("ON", "IN", "UNDER", "NEAR", "HELD", "UNKNOWN")):
            self.claim(f"obs-1{i:05d}", relation=rel)
        with self.assertRaises(GraphError):
            self.claim("obs-000100", relation="BESIDE")
        with self.assertRaises(GraphError):
            self.claim("obs-000101", basis="guess")

    def test_claim_text_must_be_a_string(self):
        vlm_sighting(self.g, "obs-000030", self.k, 18.2)
        for bad in (["on", "table"], {"t": 1}, 5):
            with self.subTest(text=bad), self.assertRaises(GraphError):
                self.g.add_location_claim(LocationClaimKey(S1, "obs-000030", self.k), 18.2, "ON", "vlm_text", text=bad)
        for bad_id in ("", 5, None):
            with self.assertRaises(GraphError):
                self.g.add_location_claim(LocationClaimKey(S1, "obs-000030", self.k), 18.2, "ON", "vlm_text",
                                          location_id=bad_id, text="x")

    def test_claim_needs_its_sighting_at_the_same_time(self):
        with self.assertRaises(GraphError):
            self.g.add_location_claim(LocationClaimKey(S1, "obs-777777", self.k), 18.2, "ON", "vlm_text", text="x")
        vlm_sighting(self.g, "obs-000020", self.k, 18.2)
        with self.assertRaises(GraphError):
            self.g.add_location_claim(LocationClaimKey(S1, "obs-000020", self.k), 18.0, "ON", "vlm_text", text="x")


# ------------------------------------------------------------------ camera coverage (I3)
class CoverageTests(unittest.TestCase):
    def setUp(self):
        self.g = MemoryGraph()
        self.g.add_session(S1, VIDEO)
        self.k = self.g.open_track(S1, 7).key
        self.g.set_track_status(self.k, "visible", 1.0, "obs-000001")

    def test_coverage_gap_does_not_touch_tracks(self):
        before = self.g.get(self.k)
        self.g.add_coverage_gap(S1, 30.0, None, "video_t_s", "st-000004")
        self.g.add_coverage_gap(S1, 12.0, 18.0, "video_t_s", "st-000002")
        self.assertIs(self.g.get(self.k), before)
        gaps = self.g.get(SessionKey(S1)).coverage_gaps
        self.assertEqual([(x.start, x.end) for x in gaps], [(12.0, 18.0), (30.0, None)])  # sorted by start

    def test_touching_gaps_are_allowed(self):
        self.g.add_coverage_gap(S1, 12.0, 18.0, "video_t_s")
        self.g.add_coverage_gap(S1, 18.0, 20.0, "video_t_s")
        self.assertEqual(len(self.g.get(SessionKey(S1)).coverage_gaps), 2)

    def test_invalid_gaps_are_rejected(self):
        self.g.add_coverage_gap(S1, 12.0, 18.0, "video_t_s")
        self.g.add_coverage_gap(S1, 30.0, None, "video_t_s")
        cases = [
            (18.0, 12.0, "video_t_s"),       # reversed
            (12.0, 18.0, "video_t_s"),       # duplicate
            (15.0, 20.0, "video_t_s"),       # overlaps 12..18
            (10.0, 13.0, "video_t_s"),       # overlaps 12..18
            (40.0, 45.0, "video_t_s"),       # inside the open gap 30..
            (25.0, None, "video_t_s"),       # open gap overlapping 30..
            (1.0, 2.0, "banana"),            # unknown basis
            (1.0, 2.0, "t_capture_mono_ns"),  # mixed basis in one session
            (None, 5.0, "video_t_s"),        # no start
            (1.0, float("inf"), "video_t_s"),
        ]
        for start, end, basis in cases:
            with self.subTest(start=start, end=end, basis=basis), self.assertRaises(GraphError):
                self.g.add_coverage_gap(S1, start, end, basis)
        self.assertEqual(len(self.g.get(SessionKey(S1)).coverage_gaps), 2)
        with self.assertRaises(GraphError):
            self.g.add_coverage_gap("no-such-session", 1.0, 2.0, "video_t_s")
        for bad in ("", 5, ["st"]):
            with self.assertRaises(GraphError):
                self.g.add_coverage_gap(S1, 50.0, 51.0, "video_t_s", bad)

    def test_zero_length_gaps_on_a_boundary_are_rejected(self):  # adversarial repros
        g = MemoryGraph()
        g.add_session(S1, VIDEO)
        g.add_coverage_gap(S1, 5, 5, "video_t_s")
        with self.assertRaises(GraphError):
            g.add_coverage_gap(S1, 5, None, "video_t_s")  # open gap starting on the point
        g.add_coverage_gap(S1, 12, 18, "video_t_s")
        for start, end in ((18, 18), (12, 12), (15, 15), (4, 6)):
            with self.subTest(start=start, end=end), self.assertRaises(GraphError):
                g.add_coverage_gap(S1, start, end, "video_t_s")
        g.add_coverage_gap(S1, 20, 20, "video_t_s")  # an isolated point is fine
        g.add_coverage_gap(S1, 18, 19, "video_t_s")  # touching non-zero gaps stay valid
        self.assertEqual([(x.start, x.end) for x in g.get(SessionKey(S1)).coverage_gaps],
                         [(5.0, 5.0), (12.0, 18.0), (18.0, 19.0), (20.0, 20.0)])


# ------------------------------------------------------------------ determinism (I4)
class DeterminismTests(unittest.TestCase):
    @staticmethod
    def build(order):
        g = MemoryGraph()
        for sid in (S1, S2) if order == 0 else (S2, S1):
            g.add_session(sid, VIDEO)
        tracks = {}
        for sid, tid in ([(S1, 7), (S1, 40), (S2, 7)] if order == 0 else [(S2, 7), (S1, 40), (S1, 7)]):
            tracks[(sid, tid)] = g.open_track(sid, tid).key
        items = [("obs-000001", (S1, 7), 1.0), ("obs-000002", (S1, 40), 2.0), ("obs-000001", (S2, 7), 0.5)]
        for msg, tk, t in (items if order == 0 else list(reversed(items))):
            seen(g, msg, tracks[tk], t)
        weights = [0.1, 0.2, 0.3] if order == 0 else [0.3, 0.2, 0.1]
        for w in weights:
            g.add_class_vote(tracks[(S1, 7)], "bottle", w)
        statuses = [("visible", 1.0, "obs-000001"), ("not_currently_visible", 1.0, "ev-000002")]
        for s, t, c in (statuses if order == 0 else list(reversed(statuses))):
            g.set_track_status(tracks[(S1, 7)], s, t, c)
        gaps = [(12.0, 18.0), (20.0, None)]
        for a, b in (gaps if order == 0 else list(reversed(gaps))):
            g.add_coverage_gap(S1, a, b, "video_t_s")
        g.add_event(EventKey(S1, "ev-000001"), "object_appeared", 1.0,
                    evidence={"b": 2, "a": 1, "nested": {"z": [1, 2], "y": "x"}} if order == 0
                    else {"nested": {"y": "x", "z": [1, 2]}, "a": 1, "b": 2})
        g.add_edge("ABOUT", EventKey(S1, "ev-000001"), tracks[(S1, 7)])
        pair = (tracks[(S1, 7)], tracks[(S1, 40)]) if order == 0 else (tracks[(S1, 40)], tracks[(S1, 7)])
        g.add_edge("POSSIBLY_SAME_AS", *pair, props={"reasons": ["same_class"], "score": 0.4})
        return g

    def test_same_content_in_different_order_gives_identical_export(self):
        a, b = self.build(0).to_dict(), self.build(1).to_dict()
        self.assertEqual(json.dumps(a, sort_keys=False), json.dumps(b, sort_keys=False))  # order too
        self.assertEqual(a, self.build(0).to_dict())

    def test_export_is_plain_data(self):
        d = self.build(0).to_dict()
        self.assertEqual(json.loads(json.dumps(d)), d)
        self.assertEqual(d["nodes"][0]["kind"], "SessionNode")
        track = [n for n in d["nodes"] if n["kind"] == "TrackNode"][0]
        self.assertEqual(track["class_votes"], [["bottle", 0.6]])
        self.assertEqual(track["status"], "not_currently_visible")


class ConfigTests(unittest.TestCase):
    def test_defaults_override_and_validation(self):
        self.assertEqual((MemoryGraph().config.link_threshold, MemoryGraph().config.link_window_s), (0.7, 6.0))
        g = MemoryGraph(GraphConfig(link_threshold=0.8, link_window_s=4.0))
        self.assertEqual((g.config.link_threshold, g.config.link_window_s), (0.8, 4.0))
        for bad in (dict(link_threshold=1.5), dict(link_window_s=-1.0), dict(link_window_s=math.nan),
                    dict(link_window_s=0)):
            with self.assertRaises(GraphError):
                GraphConfig(**bad)


class KeyValidationTests(unittest.TestCase):
    BAD_IDS = (5, "", None, ["x"], {"a": 1}, 1.5, True)

    def test_every_key_rejects_bad_identifiers(self):
        t = TrackKey(S1, 7, 1)
        for bad in self.BAD_IDS:
            with self.subTest(bad=bad):
                for make in (lambda: SessionKey(bad), lambda: TrackKey(bad, 7, 1), lambda: EventKey(S1, bad),
                             lambda: EventKey(bad, "ev-1"), lambda: SightingKey(S1, bad, t),
                             lambda: SightingKey(bad, "obs-1", t), lambda: LocationClaimKey(S1, bad, t)):
                    with self.assertRaises(GraphError):
                        make()
        for bad_num in (-1, True, "7", 1.0, None):
            with self.assertRaises(GraphError):
                TrackKey(S1, bad_num, 1)
        for bad_inst in (0, -1, True, "1", None):
            with self.assertRaises(GraphError):
                TrackKey(S1, 7, bad_inst)
        with self.assertRaises(GraphError):
            SightingKey(S1, "obs-1", ("not", "a", "key"))

    def test_insertion_methods_reject_bad_identifiers(self):
        g = MemoryGraph()
        for bad in self.BAD_IDS:
            with self.subTest(bad=bad), self.assertRaises(GraphError):
                g.add_session(bad, VIDEO)
        g.add_session(S1, VIDEO)
        with self.assertRaises(GraphError):
            g.add_event(("s", "ev-1"), "scene_change", 1.0)
        with self.assertRaises(GraphError):
            g.open_track(5, 1)

    def test_mixed_type_ids_can_no_longer_break_the_export(self):  # adversarial repro: msg_id 5 next to "ev-1"
        g = MemoryGraph()
        g.add_session(S1, VIDEO)
        with self.assertRaises(GraphError):
            g.add_event(EventKey(S1, 5), "scene_change", 1.0)
        g.add_event(EventKey(S1, "ev-1"), "scene_change", 1.0)
        self.assertEqual(len(g.to_dict()["nodes"]), 2)

    def test_contains_returns_false_for_unsupported_keys(self):
        g = MemoryGraph()
        g.add_session(S1, VIDEO)
        for odd in ([1], {"a": 1}, "ses:x", 5, None, S1):
            self.assertNotIn(odd, g)
        self.assertIn(SessionKey(S1), g)
        with self.assertRaises(GraphError):
            g.get([1])


# ------------------------------------------------------------------ Stage 2.2 additions
class VlmAnswerTests(unittest.TestCase):
    def setUp(self):
        self.g = MemoryGraph()
        self.g.add_session(S1, VIDEO)
        self.k = self.g.open_track(S1, 25).key
        seen(self.g, "obs-000120", self.k, 11.0081)

    def test_empty_answer_is_a_real_answer_node(self):  # real handoff: obs-000098 answered ev-000008 with []
        ev = self.g.add_event(EventKey(S1, "ev-000008"), "scene_change", 7.0718, vlm_requested=True).key
        a = self.g.add_vlm_answer(VlmAnswerKey(S1, "obs-000098"), 7.0718, "ev-000008", 0,
                                  meta={"frame_id": 212, "image_uri": "frames/f000212.jpg"})
        self.assertEqual((a.object_count, a.request_ref, a.provenance, a.t), (0, "ev-000008", "vlm_interpreted", 7.0718))
        self.g.add_edge("ANSWERS", a.key, ev)
        self.assertEqual([e.source for e in self.g.edges_to(ev, "ANSWERS")], [a.key])
        self.assertEqual(self.g.edges_to(a.key, "IN_ANSWER"), [])
        self.assertEqual(self.g.get(a.key).meta["image_uri"], "frames/f000212.jpg")

    def test_answer_validation(self):
        key = VlmAnswerKey(S1, "obs-000128")
        for bad in (dict(request_ref=""), dict(request_ref=None), dict(request_ref=5), dict(object_count=-1),
                    dict(object_count=True), dict(object_count=1.0), dict(t=float("nan")), dict(t=-1.0),
                    dict(meta=[1]), dict(meta={"x": float("inf")})):
            args = dict(t=11.0, request_ref="ev-000013", object_count=1, meta=None)
            args.update(bad)
            with self.subTest(bad=bad), self.assertRaises(GraphError):
                self.g.add_vlm_answer(key, args["t"], args["request_ref"], args["object_count"], meta=args["meta"])
        self.assertNotIn(key, self.g)
        with self.assertRaises(GraphError):
            self.g.add_vlm_answer(VlmAnswerKey(S2, "obs-1"), 1.0, "ev-1", 0)  # unknown session
        with self.assertRaises(GraphError):
            self.g.add_vlm_answer(EventKey(S1, "obs-1"), 1.0, "ev-1", 0)  # wrong key kind
        for bad_id in ("", 5, None):
            with self.assertRaises(GraphError):
                VlmAnswerKey(S1, bad_id)

    def test_duplicate_answer_id_is_refused(self):
        self.g.add_vlm_answer(VlmAnswerKey(S1, "obs-000128"), 11.0081, "ev-000013", 1)
        with self.assertRaises(GraphError):
            self.g.add_vlm_answer(VlmAnswerKey(S1, "obs-000128"), 11.0081, "ev-000014", 1)
        self.assertEqual(self.g.get(VlmAnswerKey(S1, "obs-000128")).request_ref, "ev-000013")

    def test_vlm_sighting_needs_its_answer_at_the_same_time(self):
        sk = SightingKey(S1, "obs-000128", self.k)
        with self.assertRaises(GraphError):  # no answer node yet
            self.g.add_sighting(sk, 11.0081, "vlm_interpreted", "book", "visible", "vlm")
        self.g.add_vlm_answer(VlmAnswerKey(S1, "obs-000128"), 11.0081, "ev-000013", 1)
        with self.assertRaises(GraphError):  # same message, different capture time
            self.g.add_sighting(sk, 11.5, "vlm_interpreted", "book", "visible", "vlm")
        self.assertNotIn(sk, self.g)
        self.g.add_sighting(sk, 11.0081, "vlm_interpreted", "book", "visible", "vlm")
        self.assertEqual([e.target for e in self.g.edges_from(sk, "IN_ANSWER")], [VlmAnswerKey(S1, "obs-000128")])

    def test_detector_sighting_never_links_to_an_answer(self):
        self.g.add_vlm_answer(VlmAnswerKey(S1, "obs-000121"), 11.5, "ev-000013", 1)
        s = seen(self.g, "obs-000121", self.k, 11.5)  # same msg_id as an answer (not possible in real data)
        self.assertEqual(self.g.edges_from(s.key, "IN_ANSWER"), [])

    def test_answer_in_mono_session_keeps_integer_time(self):
        g = MemoryGraph()
        g.add_session(S1, MONO)
        a = g.add_vlm_answer(VlmAnswerKey(S1, "obs-1"), 1_000_000_007, "ev-1", 0)
        self.assertEqual(a.t, 1_000_000_007)
        with self.assertRaises(GraphError):
            g.add_vlm_answer(VlmAnswerKey(S1, "obs-2"), 1.5, "ev-1", 0)


class SeenStateTests(unittest.TestCase):
    def setUp(self):
        self.g = MemoryGraph()
        self.g.add_session(S1, VIDEO)
        self.k = self.g.open_track(S1, 7).key

    def detector(self, msg, t, state, bbox=None):
        return self.g.add_sighting(SightingKey(S1, msg, self.k), t, "observed", "bottle", state, "tracker",
                                   confidence_value=0.5, confidence_kind="tracker_score", bbox=bbox)

    def test_only_seen_states_move_first_and_last_seen(self):
        self.assertEqual(SEEN_STATES, ("visible", "held", "occluded"))
        self.detector("obs-1", 1.0, "visible", [0.1, 0.1, 0.2, 0.2])
        for i, state in enumerate(("lost", "out_of_frame", "unknown")):
            self.detector(f"obs-x{i}", 9.0 + i, state)  # stored, but no time moves
            self.detector(f"obs-y{i}", 0.1 + i / 100, state)
        node = self.g.get(self.k)
        self.assertEqual((node.first_seen, node.last_seen), (1.0, 1.0))
        self.detector("obs-2", 2.0, "held", [0.1, 0.1, 0.2, 0.2])
        self.detector("obs-3", 3.0, "occluded", [0.1, 0.1, 0.2, 0.2])
        node = self.g.get(self.k)
        self.assertEqual((node.first_seen, node.last_seen), (1.0, 3.0))
        self.assertEqual(self.g.get(SightingKey(S1, "obs-x0", self.k)).state, "lost")

    def test_track_seen_only_as_lost_has_no_times(self):
        self.detector("obs-1", 5.0, "lost")
        self.assertEqual((self.g.get(self.k).first_seen, self.g.get(self.k).last_seen), (None, None))


class MetaTests(unittest.TestCase):
    def setUp(self):
        self.g = MemoryGraph()
        self.g.add_session(S1, VIDEO)
        self.k = self.g.open_track(S1, 7).key

    def test_meta_is_stored_deep_frozen_and_exported(self):
        raw = {"frame_id": 15, "t_sent_wall": "2026-12-04T19:08:48.643Z", "capture_times": {"video_t_s": 0.5},
               "frame_refs": [{"frame_id": 1}]}
        s = self.g.add_sighting(SightingKey(S1, "obs-1", self.k), 0.5, "observed", "bottle", "visible", "tracker",
                                bbox=[0.1, 0.1, 0.2, 0.2], meta=raw)
        e = self.g.add_event(EventKey(S1, "ev-1"), "scene_change", 0.5, meta=raw)
        raw["frame_id"] = 99
        raw["frame_refs"].append({"frame_id": 2})
        for node in (s, e):
            self.assertEqual(node.meta["frame_id"], 15)
            self.assertEqual(node.meta["frame_refs"], ({"frame_id": 1},))
            with self.assertRaises(TypeError):
                node.meta["frame_id"] = 1
        exported = [n for n in self.g.to_dict()["nodes"] if n["kind"] == "SightingNode"][0]
        self.assertEqual(exported["meta"]["capture_times"], {"video_t_s": 0.5})
        self.assertEqual(self.g.get(self.k).first_seen, 0.5)

    def test_bad_meta_is_refused_and_leaves_no_trace(self):
        before = self.g.to_dict()
        for i, bad in enumerate(([1, 2], "x", {"v": float("nan")}, {"s": {1}}, {3: "x"})):
            with self.subTest(bad=bad):
                with self.assertRaises(GraphError):
                    self.g.add_sighting(SightingKey(S1, f"obs-{i}", self.k), 0.5, "observed", "bottle", "visible",
                                        "tracker", bbox=[0.1, 0.1, 0.2, 0.2], meta=bad)
                with self.assertRaises(GraphError):
                    self.g.add_event(EventKey(S1, f"ev-{i}"), "scene_change", 0.5, meta=bad)
        self.assertEqual(self.g.to_dict(), before)


class StartNewInstanceTests(unittest.TestCase):
    def setUp(self):
        self.g = MemoryGraph()
        self.g.add_session(S1, VIDEO)
        self.old = self.g.open_track(S1, 7).key
        seen(self.g, "obs-1", self.old, 1.0)
        self.g.set_track_status(self.old, "visible", 1.0, "obs-1")

    def test_new_instance_while_open_leaves_the_old_one_untouched(self):
        before = self.g.get(self.old)
        new = self.g.start_new_instance(S1, 7).key
        self.assertEqual(new, TrackKey(S1, 7, 2))
        self.assertIs(self.g.get(self.old), before)  # still open, still 'visible' as of 1.0, no inference
        self.assertFalse(self.g.get(self.old).closed)
        self.assertEqual(self.g.open_track(S1, 7).key, new)  # the newest instance takes new detections
        self.assertEqual([e.target for e in self.g.edges_from(new, "IN_SESSION")], [SessionKey(S1)])

    def test_refused_without_an_open_newest_instance(self):
        with self.assertRaises(GraphError):
            self.g.start_new_instance(S1, 99)  # no instance at all
        hide(self.g, self.old, 2.0)
        self.g.close_track(self.old)
        with self.assertRaises(GraphError):
            self.g.start_new_instance(S1, 7)  # closed: open_track already starts a new one
        for bad in (-1, True, "7"):
            with self.assertRaises(GraphError):
                self.g.start_new_instance(S1, bad)
        with self.assertRaises(GraphError):
            self.g.start_new_instance("no-such-session", 7)


def _assert_deeply_immutable(test, value, path="value"):
    """Everything stored in the graph must be impossible to change in place (the transaction snapshot
    relies on this)."""
    from dataclasses import FrozenInstanceError, fields as dc_fields
    from types import MappingProxyType
    if value is None or isinstance(value, (bool, int, float, str)):
        return
    if isinstance(value, MappingProxyType):
        for k, v in value.items():
            _assert_deeply_immutable(test, v, f"{path}.{k}")
        return
    if isinstance(value, tuple):
        for i, v in enumerate(value):
            _assert_deeply_immutable(test, v, f"{path}[{i}]")
        return
    if hasattr(value, "__dataclass_fields__"):
        first = dc_fields(value)[0].name
        with test.assertRaises(FrozenInstanceError, msg=path):
            setattr(value, first, getattr(value, first))
        for f in dc_fields(value):
            _assert_deeply_immutable(test, getattr(value, f.name), f"{path}.{f.name}")
        return
    test.fail(f"{path} holds a mutable or unexpected {type(value).__name__}")


class TransactionTests(unittest.TestCase):
    def setUp(self):
        self.g = MemoryGraph()
        self.g.add_session(S1, VIDEO)
        self.k = self.g.open_track(S1, 7).key
        seen(self.g, "obs-1", self.k, 1.0)
        self.g.set_track_status(self.k, "visible", 1.0, "obs-1")
        self.g.add_event(EventKey(S1, "ev-9"), "object_disappeared", 9.0, vlm_requested=True)

    def snapshot(self):
        return (self.g.to_dict(), dict(self.g._nodes), dict(self.g._edges), dict(self.g._latest_instance),
                dict(self.g._object_of))

    def every_kind_of_change(self):
        """Touch every mutable table and every kind of state, then fail halfway."""
        g = self.g
        g.add_session(S2, VIDEO)
        g.add_coverage_gap(S1, 5.0, 6.0, VIDEO, "st-1")
        other = g.open_track(S1, 40).key
        seen(g, "obs-2", self.k, 3.0)  # moves last_seen of an existing track
        g.add_class_vote(self.k, "cup", 0.5)
        g.set_track_status(self.k, "not_currently_visible", 3.0, "ev-2")
        g.close_track(self.k)
        g.open_track(S1, 7)  # new instance #2: changes the instance counter
        g.start_new_instance(S1, 7)  # #3 while #2 is open
        a = vlm_answer(g, "obs-3", S1, 2.0, request_ref="ev-9")
        vlm_sighting(g, "obs-3", self.k, 2.0)
        g.add_location_claim(LocationClaimKey(S1, "obs-3", self.k), 2.0, "ON", "vlm_text", text="on the desk")
        g.add_edge("ANSWERS", a, EventKey(S1, "ev-9"))
        g.add_edge("ABOUT", EventKey(S1, "ev-9"), other)
        g.add_edge("POSSIBLY_SAME_AS", self.k, other)
        g.add_event(EventKey(S1, "ev-10"), "scene_change", 4.0, evidence={"x": [1, 2]}, meta={"m": 1})
        g.add_event(EventKey(S1, "ev-11"), "scene_change", 4.0, evidence={"x": [1, 2]}, meta={"m": 1})
        g.add_edge("EVENT_DUPLICATE_OF", EventKey(S1, "ev-11"), EventKey(S1, "ev-10"))
        g.add_object([self.k])  # object membership (Stage 2.3)
        g.add_object([other], evidence={"why": ["x"]})
        g.add_event(EventKey(S1, "ev-10"), "scene_change", 4.0)  # duplicate: GraphError halfway through

    def test_failure_halfway_restores_everything_exactly(self):
        before = self.snapshot()
        with self.assertRaises(GraphError):
            with self.g.transaction():
                self.every_kind_of_change()
        self.assertEqual(self.snapshot(), before)
        self.assertEqual(self.g.open_track(S1, 7).key, self.k)  # counter restored: #1 is still the open one
        self.assertNotIn(SessionKey(S2), self.g)
        self.assertIsNone(self.g.object_of(self.k))  # membership restored too
        self.assertEqual(self.g.objects_in(S1), [])

    def test_any_exception_rolls_back_and_is_re_raised(self):
        before = self.snapshot()
        with self.assertRaises(ZeroDivisionError):
            with self.g.transaction():
                seen(self.g, "obs-2", self.k, 3.0)
                1 / 0
        self.assertEqual(self.snapshot(), before)

    def test_success_keeps_all_changes(self):
        with self.g.transaction():
            seen(self.g, "obs-2", self.k, 3.0)
            self.g.add_class_vote(self.k, "bottle", 1.0)
        self.assertEqual(self.g.get(self.k).last_seen, 3.0)
        self.assertEqual(self.g.get(self.k).label, "bottle")

    def test_nested_transactions_are_refused_and_flag_is_reset(self):
        before = self.snapshot()
        with self.assertRaises(GraphError):
            with self.g.transaction():
                seen(self.g, "obs-2", self.k, 3.0)
                with self.g.transaction():
                    pass
        self.assertEqual(self.snapshot(), before)  # the outer block was rolled back too
        with self.g.transaction():  # usable again after a failure
            seen(self.g, "obs-2", self.k, 3.0)
        self.assertEqual(self.g.get(self.k).last_seen, 3.0)

    def test_everything_stored_is_deeply_immutable(self):
        g = self.g  # every node kind, nested evidence / meta / props, gaps, votes and status history
        g.add_edge("POSSIBLY_SAME_AS", self.k, g.open_track(S1, 40).key, {"reasons": ["same_class", {"g": 1}]})
        g.add_coverage_gap(S1, 5.0, None, VIDEO, "st-1")
        a = vlm_answer(g, "obs-3", S1, 1.0, request_ref="ev-9")
        vlm_sighting(g, "obs-3", self.k, 1.0)
        g.add_location_claim(LocationClaimKey(S1, "obs-3", self.k), 1.0, "ON", "vlm_text", text="on the desk")
        g.add_edge("ANSWERS", a, EventKey(S1, "ev-9"))
        g.add_event(EventKey(S1, "ev-10"), "scene_change", 4.0, evidence={"x": [1, {"y": 2}]}, meta={"m": [1]})
        g.add_class_vote(self.k, "cup", 0.5)
        g.add_object([self.k], evidence={"reasons": [{"code": "x", "detail": ["y"]}]})
        for key, node in g._nodes.items():
            _assert_deeply_immutable(self, key, str(key))
            _assert_deeply_immutable(self, node, str(key))
        for ident, edge in g._edges.items():
            _assert_deeply_immutable(self, ident, str(ident))
            _assert_deeply_immutable(self, edge, edge.type)
        for k, v in g._latest_instance.items():
            self.assertIsInstance(v, int)
            _assert_deeply_immutable(self, k)
        for mutable in ([1], {"a": 1}, {1}):  # the checker itself does catch mutable values
            with self.assertRaises(AssertionError):
                _assert_deeply_immutable(self, mutable)

    def test_answer_nodes_export_deterministically(self):
        def build(order):
            g = MemoryGraph()
            g.add_session(S1, VIDEO)
            k = g.open_track(S1, 7).key
            seen(g, "obs-1", k, 1.0)
            g.add_event(EventKey(S1, "ev-1"), "scene_change", 1.0, vlm_requested=True, meta={"b": 1, "a": 2})
            msgs = [("obs-2", 0), ("obs-3", 1)] if order == 0 else [("obs-3", 1), ("obs-2", 0)]
            for msg, count in msgs:
                g.add_vlm_answer(VlmAnswerKey(S1, msg), 1.0, "ev-1", count, meta={"z": 1, "y": [2]})
                if count:
                    g.add_sighting(SightingKey(S1, msg, k), 1.0, "vlm_interpreted", "cup", "visible", "vlm")
                g.add_edge("ANSWERS", VlmAnswerKey(S1, msg), EventKey(S1, "ev-1"))
            return g.to_dict()
        self.assertEqual(json.dumps(build(0)), json.dumps(build(1)))
        kinds = [n["kind"] for n in build(0)["nodes"]]
        self.assertEqual(kinds[-2:], ["VlmAnswerNode", "VlmAnswerNode"])


# ------------------------------------------------------------------ Stage 2.3: memory objects
def detected(g, track_id, *ts, sid=S1, close=False):
    """A track instance detected at the given times; optionally hidden and closed afterwards."""
    k = g.open_track(sid, track_id).key
    for n, t in enumerate(ts):
        seen(g, f"obs-{track_id}-{k.instance}-{n}", k, t)
    if close:
        hide(g, k, ts[-1])
        g.close_track(k)
    return k


class ObjectTests(unittest.TestCase):
    def setUp(self):
        self.g = MemoryGraph()
        self.g.add_session(S1, VIDEO)
        self.a = detected(self.g, 7, 1.0, 2.0, close=True)  # 7#1: 1..2, closed
        self.b = detected(self.g, 7, 5.0, 6.0)  # 7#2: 5..6
        self.c = detected(self.g, 40, 1.5)  # overlaps 7#1

    def test_single_instance_object(self):
        o = self.g.add_object([self.b])
        self.assertIsInstance(o, ObjectNode)
        self.assertEqual((o.key, o.basis, o.members, o.object_ids), (ObjectKey(S1, 7, 2), "single_instance",
                                                                     (self.b,), ()))
        self.assertEqual(o.key.founder, self.b)
        self.assertEqual(str(o.key), f"obj:{S1}:7#2")
        self.assertEqual(self.g.object_of(self.b), o)
        self.assertIsNone(self.g.object_of(self.a))
        self.assertEqual([(e.source, e.target) for e in self.g.edges_to(o.key, "INSTANCE_OF")], [(self.b, o.key)])

    def test_merge_is_chronological_and_named_after_the_founder(self):
        o = self.g.add_object([self.b, self.a], "perception_object_id", ["obj-cup-1"], {"reasons": ["same id"]})
        self.assertEqual(o.members, (self.a, self.b))
        self.assertEqual(o.key, ObjectKey(S1, 7, 1))
        self.assertEqual(o.object_ids, ("obj-cup-1",))
        self.assertEqual(o.evidence["reasons"], ("same id",))
        self.assertEqual(self.g.object_of(self.a), self.g.object_of(self.b))
        self.assertEqual(self.g.objects_in(S1), [o])
        self.assertEqual(self.g.objects_in(S2), [])

    def test_merge_refused_when_windows_overlap_or_are_unknown(self):
        for members in ([self.a, self.c], [self.c, self.b, self.a]):
            with self.subTest(members=members), self.assertRaises(GraphError):
                self.g.add_object(members, "perception_object_id", ["x"])
        undetected = self.g.open_track(S1, 41).key
        with self.assertRaises(GraphError):
            self.g.add_object([self.b, undetected], "perception_object_id", ["x"])
        touching = detected(self.g, 42, 2.0)  # last_seen of 7#1 == first_seen: same moment, two instances
        with self.assertRaises(GraphError):
            self.g.add_object([self.a, touching], "perception_object_id", ["x"])
        self.assertEqual(self.g.objects_in(S1), [])
        self.assertEqual(self.g.edges(), sorted(self.g.edges(), key=lambda e: e.sort_key()))
        self.assertFalse(any(e.type == "INSTANCE_OF" for e in self.g.edges()))

    def test_invalid_requests_change_nothing(self):
        self.g.add_session(S2, VIDEO)
        s2 = detected(self.g, 7, 9.0, sid=S2)
        bad = [
            (([self.a],), {"basis": "same_class"}),  # unknown basis
            (([],), {}), ((self.a,), {}), (("7#1",), {}),  # members must be a non-empty list of keys
            (([self.a, self.a],), {"basis": "perception_object_id", "object_ids": ["x"]}),
            (([self.a, self.b],), {}),  # single_instance takes one member
            (([self.a],), {"basis": "perception_object_id", "object_ids": ["x"]}),  # a merge needs two
            (([self.a, self.b],), {"basis": "perception_object_id"}),  # a merge needs its object_ids
            (([self.a, self.b],), {"basis": "perception_object_id", "object_ids": "x"}),
            (([self.a, self.b],), {"basis": "perception_object_id", "object_ids": [""]}),
            (([self.a, s2],), {"basis": "perception_object_id", "object_ids": ["x"]}),  # two sessions
            (([TrackKey(S1, 99, 1)],), {}),  # unknown track
            (([TrackKey(S1, 7, 3)],), {}),  # an instance that does not exist yet
            (([self.a],), {"evidence": {"x": float("nan")}}),
        ]
        before = self.g.to_dict()
        for args, kw in bad:
            with self.subTest(args=args, kw=kw), self.assertRaises(GraphError):
                self.g.add_object(*args, **kw)
        self.assertEqual(self.g.to_dict(), before)

    def test_a_track_instance_belongs_to_one_object(self):
        self.g.add_object([self.a])
        for members, basis in (([self.a], "single_instance"), ([self.a, self.b], "perception_object_id")):
            with self.subTest(basis=basis), self.assertRaises(GraphError):
                self.g.add_object(members, basis, ["x"] if basis != "single_instance" else ())
        self.assertIsNone(self.g.object_of(self.b))

    def test_later_detection_cannot_make_merged_members_overlap(self):
        g = MemoryGraph()
        g.add_session(S1, VIDEO)
        a = detected(g, 7, 1.0, 2.0)  # still open
        b = detected(g, 40, 5.0, 6.0)
        g.add_object([a, b], "perception_object_id", ["obj-1"])
        before = g.to_dict()
        with self.assertRaises(GraphError):
            seen(g, "obs-late", a, 5.5)  # 7#1 would now overlap 40#1
        self.assertEqual(g.to_dict(), before)
        seen(g, "obs-ok", a, 3.0)  # still before 40#1 starts
        self.assertEqual(g.get(a).last_seen, 3.0)

    def test_unknown_track_for_object_of(self):
        with self.assertRaises(GraphError):
            self.g.object_of(TrackKey(S1, 99, 1))

    def test_object_key_rules(self):
        self.assertEqual(OBJECT_BASES, ("single_instance", "perception_object_id"))
        for args in (("", 7, 1), (S1, -1, 1), (S1, 7, 0), (S1, True, 1)):
            with self.subTest(args=args), self.assertRaises(GraphError):
                ObjectKey(*args)
        self.g.add_object([self.a])
        kinds = [n["kind"] for n in self.g.to_dict()["nodes"]]
        self.assertEqual(kinds[-1], "ObjectNode")  # objects export after every evidence kind

    def test_export_is_independent_of_insertion_order(self):
        def build(order):
            g = MemoryGraph()
            g.add_session(S1, VIDEO)
            keys = [detected(g, 7, 1.0, close=True), detected(g, 7, 3.0), detected(g, 9, 2.0)]
            g.add_object([keys[2]])
            pair = [keys[0], keys[1]] if order else [keys[1], keys[0]]
            g.add_object(pair, "perception_object_id", ["b", "a", "a"], {"z": 1, "a": [1]})
            return json.dumps(g.to_dict())
        self.assertEqual(build(0), build(1))
        self.assertIn('"object_ids": ["a", "b"]', build(0))


class DuplicateEdgeTests(unittest.TestCase):
    def setUp(self):
        self.g = MemoryGraph()
        self.g.add_session(S1, VIDEO)
        ev = dict(priority=0.5, vlm_requested=True, evidence={"track_end": "lost"})
        self.e1 = self.g.add_event(EventKey(S1, "ev-1"), "object_disappeared", 2.0, meta={"t_sent_wall": "a"},
                                   **ev).key
        self.e2 = self.g.add_event(EventKey(S1, "ev-2"), "object_disappeared", 2.0, meta={"t_sent_wall": "b"},
                                   **ev).key
        self.e3 = self.g.add_event(EventKey(S1, "ev-3"), "object_disappeared", 2.0, **ev).key
        self.other = self.g.add_event(EventKey(S1, "ev-4"), "object_disappeared", 2.0, priority=0.6,
                                      vlm_requested=True, evidence={"track_end": "lost"}).key

    def test_duplicate_needs_the_same_content(self):
        self.g.add_edge("EVENT_DUPLICATE_OF", self.e2, self.e1)  # only the send time differs
        before = self.g.to_dict()
        with self.assertRaises(GraphError):
            self.g.add_edge("EVENT_DUPLICATE_OF", self.other, self.e1)  # a different priority
        a1 = self.g.add_vlm_answer(VlmAnswerKey(S1, "obs-1"), 2.0, "ev-1", 1).key
        a2 = self.g.add_vlm_answer(VlmAnswerKey(S1, "obs-2"), 2.0, "ev-1", 2).key
        with self.assertRaises(GraphError):
            self.g.add_edge("ANSWER_DUPLICATE_OF", a2, a1)  # a different object count
        with self.assertRaises(GraphError):
            self.g.add_edge("EVENT_DUPLICATE_OF", a2, a1)  # wrong node kinds
        self.assertEqual([e.type for e in self.g.edges()], ["EVENT_DUPLICATE_OF"])
        self.assertEqual({k: v for k, v in self.g.to_dict().items() if k != "nodes"},
                         {k: v for k, v in before.items() if k != "nodes"})

    def test_chains_and_double_marking_are_refused(self):
        self.g.add_edge("EVENT_DUPLICATE_OF", self.e2, self.e1)
        for src, dst in ((self.e3, self.e2),  # pointing at a duplicate
                         (self.e2, self.e3),  # marked twice
                         (self.e1, self.e3)):  # a first report with duplicates cannot become one
            with self.subTest(src=str(src), dst=str(dst)), self.assertRaises(GraphError):
                self.g.add_edge("EVENT_DUPLICATE_OF", src, dst)
        with self.assertRaises(GraphError):
            self.g.add_edge("EVENT_DUPLICATE_OF", self.e1, self.e1)
        self.g.add_edge("EVENT_DUPLICATE_OF", self.e3, self.e1)  # several duplicates of one first report
        self.assertEqual(sorted(str(e.source) for e in self.g.edges_to(self.e1, "EVENT_DUPLICATE_OF")),
                         [str(self.e2), str(self.e3)])

    def test_duplicates_never_cross_sessions(self):
        self.g.add_session(S2, VIDEO)
        far = self.g.add_event(EventKey(S2, "ev-1"), "object_disappeared", 2.0, priority=0.5, vlm_requested=True,
                               evidence={"track_end": "lost"}).key
        with self.assertRaises(GraphError):
            self.g.add_edge("EVENT_DUPLICATE_OF", far, self.e1)


# ------------------------------------------------------------------ places and spatial relations (Stage 2.4)
class SpatialGraphTests(unittest.TestCase):
    def setUp(self):
        self.g = MemoryGraph()
        self.g.add_session(S1, VIDEO)
        self.a = self.g.open_track(S1, 7).key
        self.b = self.g.open_track(S1, 40).key
        self.c = self.g.open_track(S1, 41).key
        for k in (self.a, self.b, self.c):  # one shared frame (frame_id 30) for all three, sent per track
            self.framed(f"obs-1{k.track_id:05d}", k, 1.0, 30)
        self.framed("obs-200007", self.a, 2.0, 60)  # a alone in this frame

    def sig(self, k, t=1.0):
        return SightingKey(S1, f"obs-1{k.track_id:05d}" if t == 1.0 else f"obs-2{k.track_id:05d}", k)

    def claim(self, k, msg, location_id="loc_table_1", t=1.0, relation="ON"):
        vlm_sighting(self.g, msg, k, t)
        return self.g.add_location_claim(LocationClaimKey(S1, msg, k), t, relation, "vlm_text",
                                         location_id=location_id, text="on the table").key

    def test_place_key_rules(self):
        self.assertEqual(str(PlaceKey(S1, "loc_table_1")), f"plc:{S1}:loc_table_1")
        for bad in ("unknown", "", 5, None):
            with self.subTest(location_id=bad), self.assertRaises(GraphError):
                PlaceKey(S1, bad)
        with self.assertRaises(GraphError):
            self.g.add_place(S2, "loc_table_1")  # no such session
        self.assertIsInstance(self.g.add_place(S1, "loc_table_1"), PlaceNode)
        with self.assertRaises(GraphError):
            self.g.add_place(S1, "loc_table_1")  # once
        self.assertEqual([n.key for n in self.g.places_in(S1)], [PlaceKey(S1, "loc_table_1")])

    def test_relation_key_rules(self):
        key = SpatialRelationKey(S1, "co_visible", self.a, self.b)
        self.assertEqual(str(key), f"spr:{S1}:co_visible:7#1~40#1")
        bad = [("co_visible", self.b, self.a, ""), ("co_visible", self.a, self.a, ""),
               ("near", self.a, self.b, ""), ("co_visible", self.a, self.b, "loc_table_1"),
               ("same_place", self.a, self.b, ""), ("same_place", self.a, self.b, "unknown"),
               ("co_visible", self.a, TrackKey(S2, 40, 1), "")]
        for relation, a, b, place in bad:
            with self.subTest(relation=relation, a=a, b=b, place=place), self.assertRaises(GraphError):
                SpatialRelationKey(S1, relation, a, b, place)
        self.assertEqual(dict(SPATIAL_RELATIONS), {"co_visible": "observed", "same_place": "inferred"})

    def test_co_visible_is_derived_from_shared_frames(self):
        rel = self.g.add_spatial_relation(SpatialRelationKey(S1, "co_visible", self.a, self.b),
                                          [self.sig(self.b), self.sig(self.a)], {"note": ["x"]})
        self.assertIsInstance(rel, SpatialRelationNode)
        self.assertEqual((rel.status, rel.first_t, rel.last_t, rel.support), ("observed", 1.0, 1.0, 1))
        self.assertEqual(rel.evidence, (self.sig(self.a), self.sig(self.b)))  # sorted
        self.assertEqual(sorted(e.target for e in self.g.edges_from(rel.key, "INVOLVES")), [self.a, self.b])
        with self.assertRaises(TypeError):
            rel.detail["note"] = 1  # frozen
        self.assertEqual(self.g.spatial_relations_in(S1, "same_place"), [])
        self.assertEqual([n.key for n in self.g.spatial_relations_in(S1)], [rel.key])

    def test_co_visible_evidence_is_refused_unless_it_proves_a_shared_frame(self):
        key = SpatialRelationKey(S1, "co_visible", self.a, self.b)
        vlm_sighting(self.g, "obs-000009", self.b, 2.0)
        claim = self.claim(self.a, "obs-000010")
        before = (len(self.g.nodes()), len(self.g.edges()))
        bad = {"a alone at 2.0": [self.sig(self.a), self.sig(self.b), self.sig(self.a, 2.0)],
               "vlm sighting": [self.sig(self.a, 2.0), SightingKey(S1, "obs-000009", self.b)],
               "third track": [self.sig(self.a), self.sig(self.b), self.sig(self.c)],
               "claim key": [claim], "missing node": [SightingKey(S1, "obs-999999", self.a)],
               "duplicate": [self.sig(self.a), self.sig(self.a), self.sig(self.b)],
               "empty": [], "not a list": self.sig(self.a)}
        for why, evidence in bad.items():
            with self.subTest(why), self.assertRaises(GraphError):
                self.g.add_spatial_relation(key, evidence)
        self.assertEqual((len(self.g.nodes()), len(self.g.edges())), before)  # nothing half-added
        self.g.add_spatial_relation(key, [self.sig(self.a), self.sig(self.b)])
        with self.assertRaises(GraphError):
            self.g.add_spatial_relation(key, [self.sig(self.a), self.sig(self.b)])  # once

    def test_co_visible_refuses_non_seen_states(self):
        k = self.g.open_track(S1, 50).key
        self.g.add_sighting(SightingKey(S1, "obs-100050", k), 1.0, "observed", "cup", "out_of_frame", "tracker")
        with self.assertRaises(GraphError):
            self.g.add_spatial_relation(SpatialRelationKey(S1, "co_visible", self.a, k),
                                        [self.sig(self.a), SightingKey(S1, "obs-100050", k)])

    def test_same_place_needs_the_place_and_claims_of_both_naming_it(self):
        ca, cb = self.claim(self.a, "obs-000010"), self.claim(self.b, "obs-000011", t=1.0)
        other = self.claim(self.c, "obs-000012", location_id="loc_shelf_2")
        elsewhere = self.claim(self.b, "obs-000013", location_id="loc_shelf_2", t=2.0)
        key = SpatialRelationKey(S1, "same_place", self.a, self.b, "loc_table_1")
        with self.assertRaises(GraphError):
            self.g.add_spatial_relation(key, [ca, cb])  # the place does not exist yet
        self.g.add_place(S1, "loc_table_1")
        for evidence in ([ca], [ca, other], [ca, self.sig(self.b)], [ca, elsewhere], [ca, cb, elsewhere]):
            with self.subTest(evidence=evidence), self.assertRaises(GraphError):
                self.g.add_spatial_relation(key, evidence)
        rel = self.g.add_spatial_relation(key, [cb, ca], {"basis": "same_capture_time"})
        self.assertEqual((rel.status, rel.support, rel.evidence), ("inferred", 2, (ca, cb)))
        self.assertEqual(rel.detail["basis"], "same_capture_time")

    def test_place_edges_must_match_the_named_anchor(self):
        place = self.g.add_place(S1, "loc_table_1").key
        shelf = self.claim(self.a, "obs-000010", location_id="loc_shelf_2")
        vlm_sighting(self.g, "obs-000011", self.b, 1.0)
        described = self.g.add_location_claim(LocationClaimKey(S1, "obs-000011", self.b), 1.0, "ON", "vlm_text",
                                              text="on a table").key
        for claim in (shelf, described):
            with self.subTest(claim=claim), self.assertRaises(GraphError):
                self.g.add_edge("AT_PLACE", claim, place)
        unknown = {"location_id": "unknown", "relation": "UNKNOWN", "basis": "unknown"}
        ev = self.g.add_event(EventKey(S1, "ev-000001"), "object_appeared", 1.0, meta={"to_location": unknown}).key
        for edge in ("EVENT_TO_PLACE", "EVENT_FROM_PLACE"):  # names no anchor / has no from_location
            with self.subTest(edge=edge), self.assertRaises(GraphError):
                self.g.add_edge(edge, ev, place)
        rel = self.g.add_spatial_relation(SpatialRelationKey(S1, "co_visible", self.a, self.b),
                                          [self.sig(self.a), self.sig(self.b)])
        with self.assertRaises(GraphError):  # INVOLVES is structural: the graph adds it itself
            self.g.add_edge("INVOLVES", rel.key, self.c)

    def test_location_claims_follow_the_contract_rules(self):
        vlm_sighting(self.g, "obs-000020", self.a, 1.0)
        key = LocationClaimKey(S1, "obs-000020", self.a)
        bad = [("UNKNOWN", "unknown", "loc_table_1", None), ("ON", "unknown", "unknown", None),
               ("UNKNOWN", "unknown", "unknown", "somewhere"), ("ON", "vlm_text", "unknown", None),
               ("ON", "vlm_text", "unknown", "")]
        for relation, basis, location_id, text in bad:
            with self.subTest(relation=relation, basis=basis, location_id=location_id, text=text), \
                    self.assertRaises(GraphError):
                self.g.add_location_claim(key, 1.0, relation, basis, location_id=location_id, text=text)
        c = self.g.add_location_claim(key, 1.0, "NEAR", "detector_geometry")  # relation only: allowed
        self.assertEqual((c.location_id, c.relation, c.text), ("unknown", "NEAR", None))

    def framed(self, msg, k, t, frame_id="absent", component="tracker", model=None):
        meta = {} if frame_id == "absent" else {"frame_id": frame_id}
        if model is not None:
            meta["source_model"] = model
        return self.g.add_sighting(SightingKey(S1, msg, k), t, "observed", "cup", "visible", component,
                                   bbox=[0.4, 0.5, 0.5, 0.7], meta=meta).key

    def test_detector_frame_identity(self):
        tracker = '["tracker", null]'
        cases = {30: (3.0, "frame_id", tracker, 30), 0: (3.0, "frame_id", tracker, 0),
                 "absent": (3.0, "same_message", "obs-300001"),
                 None: (3.0, "same_message", "obs-300001"), "30": (3.0, "same_message", "obs-300001"),
                 True: (3.0, "same_message", "obs-300001"), -1: (3.0, "same_message", "obs-300001")}
        for i, (fid, expected) in enumerate(cases.items()):
            with self.subTest(frame_id=fid):
                k = self.g.open_track(S1, 100 + i).key
                node = self.g.get(self.framed("obs-300001", k, 3.0, fid))
                self.assertEqual(detector_frame(node), expected)
                self.assertIn(detector_frame(node)[1], FRAME_IDENTITIES)

    def test_frame_ids_are_only_compared_within_one_sender(self):
        f = self.framed
        key = SpatialRelationKey(S1, "co_visible", self.a, self.b)
        senders = {"detector vs tracker": (("detector", None), ("tracker", None)),
                   "different models": (("tracker", "yolo_world_ego.pt"), ("tracker", "yolo26n.pt")),
                   "model absent vs empty": (("tracker", None), ("tracker", ""))}
        for i, (why, (sa, sb)) in enumerate(senders.items()):
            with self.subTest(why):
                evidence = [f(f"obs-40{i}001", self.a, 8.0 + i, 240, *sa),
                            f(f"obs-40{i}002", self.b, 8.0 + i, 240, *sb)]
                nodes = [self.g.get(k) for k in evidence]
                self.assertNotEqual(detector_frame(nodes[0]), detector_frame(nodes[1]))
                with self.assertRaises(GraphError):  # equal frame_id and time, but two senders' counters
                    self.g.add_spatial_relation(key, evidence)
        same = [f("obs-409001", self.a, 12.0, 360, "detector", "m.pt"),
                f("obs-409002", self.b, 12.0, 360, "detector", "m.pt")]
        self.assertEqual(self.g.add_spatial_relation(key, same).support, 1)  # one sender, split over two messages

    def test_co_visible_needs_the_same_frame_not_just_the_same_time(self):
        key = SpatialRelationKey(S1, "co_visible", self.a, self.b)
        f = self.framed
        ids = {"different frame_ids": [f("obs-300001", self.a, 3.0, 90), f("obs-300002", self.b, 3.0, 91)],
               "one frame_id missing": [f("obs-300003", self.a, 4.0, 120), f("obs-300004", self.b, 4.0)],
               "two messages, no frame_id": [f("obs-300005", self.a, 5.0), f("obs-300006", self.b, 5.0)]}
        for why, evidence in ids.items():
            with self.subTest(why), self.assertRaises(GraphError):
                self.g.add_spatial_relation(key, evidence)
        same_id = [self.framed("obs-300007", self.a, 6.0, 180), self.framed("obs-300008", self.b, 6.0, 180)]
        same_msg = [self.framed("obs-300009", self.a, 7.0), self.framed("obs-300009", self.b, 7.0)]
        rel = self.g.add_spatial_relation(key, same_id + same_msg)
        self.assertEqual((rel.support, rel.first_t, rel.last_t), (2, 6.0, 7.0))

    def test_spatial_relation_cannot_cross_sessions(self):
        self.g.add_session(S2, VIDEO)
        far = self.g.open_track(S2, 7).key
        seen(self.g, "obs-100007", far, 1.0)
        with self.assertRaises(GraphError):
            SpatialRelationKey(S1, "co_visible", self.a, far)
        with self.assertRaises(GraphError):
            self.g.add_spatial_relation(SpatialRelationKey(S2, "co_visible", far, TrackKey(S2, 40, 1)),
                                        [SightingKey(S2, "obs-100007", far)])


class IsolationTests(unittest.TestCase):
    def test_no_forbidden_imports_and_no_files_created(self):
        code = (
            "import sys; sys.path.insert(0, sys.argv[1]); import memory.graph as m; "
            "g = m.MemoryGraph(); g.add_session('s', 'video_t_s'); g.open_track('s', 1); g.to_dict(); "
            "bad = [x for x in ('torch', 'ultralytics', 'sqlite3', '_sqlite3', 'graph_memory', 'memory_db', "
            "'recall', 'perception') if x in sys.modules]; print(','.join(bad))"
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


if __name__ == "__main__":
    unittest.main()
