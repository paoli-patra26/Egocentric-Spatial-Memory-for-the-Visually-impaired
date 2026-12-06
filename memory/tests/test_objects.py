"""Stage 2.3 tests: memory-level objects, identity links and temporal views (memory/objects.py).

Synthetic messages in Person A's V1 format (builders shared with test_build_graph), adversarial identity
cases, rollback, determinism, plus a read-only regression run on the real handoff when that private folder
is present. No database is opened or created.

Run from the repository root:
    .venv\\Scripts\\python.exe -m unittest discover -s memory/tests -v
"""
import contextlib
import io
import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import test_build_graph as B  # noqa: E402  (message builders; imported as a module so its tests are not re-run)
from memory.build_graph import build_graph  # noqa: E402
from memory.graph import (  # noqa: E402
    GraphError, MemoryGraph, ObjectKey, ObjectNode, TrackKey, TrackNode,
)
from memory.ingest import ingest_file, ingest_lines  # noqa: E402
from memory.objects import (  # noqa: E402
    HISTORY_KINDS, OBJECT_ISSUE_CODES, PRESENCES, build_memory, main, object_history, object_state,
    resolve_objects,
)

SID, SID2 = B.SID, B.SID2
det, obs, vobj, vlm, event, appeared, gone, scene, status = (B.det, B.obs, B.vobj, B.vlm, B.event, B.appeared,
                                                             B.gone, B.scene, B.status)
tk, resent, differ, times = B.tk, B.resent, B.differ, B.times


def ok(track, n, cls="cup", **extra):
    """A detector object carrying perception's candidate object_id n."""
    return det(track, cls, object_id=n, **extra)


def ok_(track, inst=1, sid=SID):
    return ObjectKey(sid, track, inst)


def memory(*msgs):
    res = ingest_lines(json.dumps(m) for m in msgs)
    assert not res.rejected, res.rejected
    return build_memory(res)


def codes(report, subject=None):
    return [i.code for i in report.issues if subject is None or i.subject == subject]


def anchor(location_id, text="on the table"):
    return {"location_id": location_id, "relation": "ON", "basis": "vlm_text", "text": text}


class Base(unittest.TestCase):
    def check(self, out):
        """Invariants of every object layer."""
        g, r = out.graph, out.report
        tracks = [n for n in g.nodes() if isinstance(n, TrackNode)]
        objects = [n for n in g.nodes() if isinstance(n, ObjectNode)]
        if not r.applied:
            self.assertEqual(objects, [])
            return
        self.assertEqual(sorted(str(t.key) for t in tracks), sorted(m for o in r.objects for m in o.members))
        for t in tracks:  # every instance in exactly one object
            self.assertEqual(len(g.edges_from(t.key, "INSTANCE_OF")), 1, t.key)
            self.assertIn(t.key, g.object_of(t.key).members)
        for o in objects:
            self.assertEqual(o.key.founder, o.members[0])
            self.assertEqual(len({m.session_id for m in o.members}), 1)
            if len(o.members) > 1:  # a merge: consistent evidence only
                nodes = [g.get(m) for m in o.members]
                self.assertEqual(o.basis, "perception_object_id")
                self.assertEqual(len({n.label for n in nodes}), 1)
                self.assertTrue(all(n.label for n in nodes))
                for a, b in zip(nodes, nodes[1:]):
                    self.assertLess(a.last_seen, b.first_seen)
                self.assertFalse(any(str(m) in {t.key for t in out.build.ambiguous_tracks} for m in o.members))
        for e in g.edges():
            if e.type == "POSSIBLY_SAME_AS":
                self.assertNotEqual(g.object_of(e.source).key, g.object_of(e.target).key)
                self.assertTrue(e.props["reasons_for"])
        for o in r.objects:
            self.assertIn(o.end_state.presence, PRESENCES)
        for i in r.issues:
            self.assertEqual(i.severity, OBJECT_ISSUE_CODES[i.code][0])
        self.assertEqual(r.ok, not any(i.severity == "error" for i in r.issues))
        json.dumps(r.to_dict())  # plain data


# ------------------------------------------------------------------ identity
class IdentityTests(Base):
    def test_one_object_per_track_instance_by_default(self):
        out = memory(obs(1, 1.0, det(7), det(9, "cup")))
        g, r = out.graph, out.report
        self.assertEqual([(o.key, o.basis, o.members) for o in r.objects],
                         [(str(ok_(7)), "single_instance", (str(tk(7)),)),
                          (str(ok_(9)), "single_instance", (str(tk(9)),))])
        self.assertEqual(g.object_of(tk(7)).key, ok_(7))
        self.assertEqual((r.links, r.issues, r.ok, r.complete), ((), (), True, True))
        self.check(out)

    def test_same_object_id_after_disappearance_merges(self):
        out = memory(obs(1, 1.0, ok(7, "cup-1")), obs(2, 2.0, ok(7, "cup-1")), gone(1, 2.0, 7, decided=3.0),
                     obs(3, 5.0, ok(12, "cup-1")), obs(4, 6.0, ok(12, "cup-1")))
        g, r = out.graph, out.report
        o = g.object_of(tk(12))
        self.assertEqual((o.key, o.basis, o.members, o.object_ids),
                         (ok_(7), "perception_object_id", (tk(7), tk(12)), ("cup-1",)))
        self.assertEqual(o.evidence["object_id"], "cup-1")
        self.assertEqual(dict(o.evidence["sightings_with_object_id"]), {str(tk(7)): 2, str(tk(12)): 2})
        self.assertEqual(codes(r), ["objects_merged"])
        self.assertEqual(len(r.objects), 1)
        rec = r.objects[0]
        self.assertEqual((rec.first_seen, rec.last_seen, rec.labels), (1.0, 6.0, ("cup", "cup")))
        self.assertEqual(r.links, ())
        self.check(out)

    def test_same_object_id_without_a_close_merges_when_nothing_contradicts(self):
        # the tracker lost 7 without a disappearance; perception re-identified it as 12 (disjoint windows)
        out = memory(obs(1, 1.0, ok(7, "cup-1")), obs(2, 3.0, ok(12, "cup-1")))
        self.assertEqual(out.graph.object_of(tk(7)).members, (tk(7), tk(12)))
        self.check(out)

    def test_overlapping_holders_are_never_merged(self):
        out = memory(obs(1, 1.0, ok(7, "cup-1"), ok(12, "cup-1")), obs(2, 2.0, ok(7, "cup-1")))
        g, r = out.graph, out.report
        self.assertNotEqual(g.object_of(tk(7)).key, g.object_of(tk(12)).key)
        self.assertEqual(codes(r), ["merge_blocked", "possible_same_object"])
        (link,) = r.links
        self.assertEqual((link.a, link.b, link.rules), (str(tk(7)), str(tk(12)), ("shared_object_id",)))
        self.assertIn("same perception object_id 'cup-1'", link.reasons_for)
        self.assertTrue(any("tracked at the same time" in x for x in link.reasons_against))
        edge = g.edges_from(tk(7), "POSSIBLY_SAME_AS")[0]
        self.assertEqual(list(edge.props["reasons_against"]), list(link.reasons_against))
        self.check(out)

    def test_class_change_blocks_a_merge(self):
        out = memory(obs(1, 1.0, ok(7, "cup-1")), gone(1, 1.0, 7, decided=2.0), obs(2, 5.0, ok(12, "cup-1", "mug")))
        g, r = out.graph, out.report
        self.assertEqual([o.basis for o in r.objects], ["single_instance"] * 2)
        self.assertIn("labels differ: 'cup' vs 'mug'", r.links[0].reasons_against)
        self.check(out)

    def test_identity_ambiguous_instance_is_never_merged(self):
        out = memory(obs(1, 1.0, ok(7, "cup-1")), obs(2, 2.0, ok(7, "cup-1", "bottle")),
                     obs(3, 3.0, ok(7, "cup-1")), obs(4, 9.0, ok(12, "cup-1")))
        g, r = out.graph, out.report
        self.assertEqual([t.key for t in out.build.ambiguous_tracks], [str(tk(7))])
        self.assertEqual(len(r.objects), 2)
        self.assertEqual(sorted(codes(r)), ["identity_ambiguous_object", "merge_blocked", "possible_same_object"])
        self.assertEqual([o.key for o in r.ambiguous_objects], [str(ok_(7))])
        self.assertIn(f"{tk(7)} is identity-ambiguous", r.links[0].reasons_against)
        self.check(out)

    def test_an_instance_with_several_object_ids_is_never_merged(self):
        out = memory(obs(1, 1.0, ok(7, "cup-1")), obs(2, 2.0, ok(7, "cup-2")), obs(3, 5.0, ok(12, "cup-1")),
                     obs(4, 6.0, ok(13, "cup-2")))
        r = out.report
        self.assertEqual(len(r.objects), 3)
        self.assertEqual(codes(r, str(tk(7))), ["several_object_ids"])
        self.assertEqual(sorted(codes(r, x) for x in ("cup-1", "cup-2")), [["merge_blocked"], ["merge_blocked"]])
        self.assertEqual(sorted((li.a, li.b) for li in r.links),
                         [(str(tk(7)), str(tk(12))), (str(tk(7)), str(tk(13)))])
        self.assertEqual(r.objects[0].object_ids, ("cup-1", "cup-2"))
        self.check(out)

    def test_one_contradiction_blocks_the_whole_object_id(self):
        # 12 and 13 overlap: perception's cup-1 is unreliable, so 7 is not merged with either
        out = memory(obs(1, 1.0, ok(7, "cup-1")), obs(2, 4.0, ok(12, "cup-1"), ok(13, "cup-1")),
                     obs(3, 5.0, ok(12, "cup-1")))
        r = out.report
        self.assertEqual([o.basis for o in r.objects], ["single_instance"] * 3)
        self.assertEqual(len(r.links), 3)
        clean = [li for li in r.links if (li.a, li.b) == (str(tk(7)), str(tk(12)))][0]
        self.assertEqual(clean.reasons_against, ("another holder of this object_id contradicts it",))
        self.check(out)

    def test_matching_class_alone_never_links_or_merges(self):
        msgs, t = [], 0.0
        for n, track in enumerate((3, 8, 11, 20, 31)):  # five cups, one after another, same box, no object_id
            t += 2.0
            msgs.append(obs(n + 1, t, det(track, "cup")))
        out = memory(*msgs)
        self.assertEqual([o.basis for o in out.report.objects], ["single_instance"] * 5)
        self.assertEqual((out.report.links, out.report.issues), ((), ()))
        self.check(out)

    def test_track_id_reuse_is_a_link_not_a_merge(self):
        out = memory(obs(1, 1.0, det(7, "cup")), gone(1, 1.0, 7, decided=2.0), obs(2, 5.0, det(7, "cup")))
        g, r = out.graph, out.report
        self.assertEqual([o.key for o in r.objects], [str(ok_(7)), str(ok_(7, 2))])
        (link,) = r.links
        self.assertEqual((link.rules, link.reasons_against), (("track_id_reuse",), ()))
        self.assertEqual(link.reasons_for, (f"track_id 7 reused after {tk(7)} was closed", "same label 'cup'"))
        self.assertEqual(r.objects[0].possibly_same_as, (str(ok_(7, 2)),))
        self.assertEqual(codes(r), ["possible_same_object"])
        other = memory(obs(1, 1.0, det(7, "cup")), gone(1, 1.0, 7, decided=2.0), obs(2, 5.0, det(7, "laptop")))
        self.assertEqual(other.report.links[0].reasons_against, ("labels differ: 'cup' vs 'laptop'",))
        self.check(out)
        self.check(other)

    def test_same_object_id_and_track_reuse_merge_without_a_link(self):
        out = memory(obs(1, 1.0, ok(7, "cup-1")), gone(1, 1.0, 7, decided=2.0), obs(2, 5.0, ok(7, "cup-1")))
        self.assertEqual(out.graph.object_of(tk(7, 2)).members, (tk(7), tk(7, 2)))
        self.assertEqual(out.report.links, ())
        self.check(out)

    def test_same_location_anchor_links_with_the_same_label(self):
        def stream(cls2="cup", loc2="loc_table_1"):
            return (obs(1, 1.0, det(7, "cup")), scene(1, 2.0), obs(2, 2.0, det(7, "cup")),
                    vlm(3, 2.0, "ev-000001", vobj(7, "cup", location=anchor("loc_table_1"))),
                    obs(4, 6.0, det(12, cls2)), scene(2, 6.0),
                    vlm(5, 6.0, "ev-000002", vobj(12, cls2, location=anchor(loc2))))
        out = memory(*stream())
        (link,) = out.report.links
        self.assertEqual(link.rules, ("same_location_anchor",))
        self.assertIn("same label 'cup'", link.reasons_for)
        self.assertEqual(len(out.report.objects), 2)
        for variant in (memory(*stream(cls2="laptop")), memory(*stream(loc2="loc_shelf_2")),
                        memory(*stream(loc2="unknown"))):
            self.assertEqual(variant.report.links, ())
            self.check(variant)
        self.check(out)

    def test_sessions_are_never_linked(self):
        out = memory(obs(1, 1.0, ok(7, "cup-1")), obs(2, 1.0, ok(7, "cup-1"), sid=SID2),
                     obs(3, 9.0, ok(12, "cup-1"), sid=SID2))
        g, r = out.graph, out.report
        self.assertEqual(r.sessions, (SID, SID2))
        self.assertEqual(g.object_of(tk(7)).members, (tk(7),))
        self.assertEqual(g.object_of(tk(7, sid=SID2)).members, (tk(7, sid=SID2), tk(12, sid=SID2)))
        self.assertEqual(r.cross_session, (("cup-1", (str(ok_(7)), str(ok_(7, sid=SID2)))),))
        self.assertIn("object_id_in_several_sessions", codes(r))
        self.assertFalse(any(e.source.session_id != e.target.session_id for e in g.edges()))
        self.check(out)

    def test_repeated_messages_add_no_objects(self):
        first = (obs(1, 1.0, ok(7, "cup-1")), gone(1, 1.0, 7, decided=2.0), obs(2, 5.0, ok(12, "cup-1")))
        once = memory(*first)
        twice = memory(*first, resent(first[0], 3), resent(first[1], 2), resent(first[2], 4))
        self.assertEqual(json.dumps(once.report.to_dict()["objects"]), json.dumps(twice.report.to_dict()["objects"]))
        self.assertEqual(twice.build.summary()["duplicates"]["observations"], 2)
        self.check(twice)


# ------------------------------------------------------------------ time
class TemporalTests(Base):
    def stream(self, end="uncertain_disappearance"):
        return (obs(1, 1.0, det(7)), obs(2, 2.0, det(7), det(9, "cup")), obs(3, 3.0, det(9, "cup")),
                gone(1, 4.0, 7, decided=6.0, end=end), obs(4, 5.0, det(9, "cup")))

    def test_presence_over_time(self):
        out = memory(*self.stream())
        g, k = out.graph, ok_(7)
        expect = {0.5: "not_yet_seen", 1.0: "visible", 2.5: "visible", 3.0: "unobserved", 3.9: "unobserved",
                  4.0: "reported_disappeared", 100.0: "reported_disappeared"}
        for at, presence in expect.items():
            with self.subTest(at=at):
                s = object_state(g, k, at)
                self.assertEqual(s.presence, presence)
                if presence != "not_yet_seen":
                    self.assertEqual(s.last_seen, 1.0 if at < 2.0 else 2.0)
                    self.assertEqual(s.instance, str(tk(7)))
        s = object_state(g, k, 4.0)
        self.assertEqual(dict(s.disappearance), {"event": "ev-000001", "t": 4.0, "decided_at": 6.0,
                                                 "status": "not_currently_visible",
                                                 "track_end": "uncertain_disappearance"})
        self.assertIsNone(object_state(g, k, 3.9).disappearance)  # not yet reported at 3.9
        self.assertEqual(object_state(g, k).at, 5.0)  # default: the session's last evidence time
        self.assertEqual(object_state(g, k).since_last_seen, 3.0)
        self.assertEqual(out.report.objects[0].end_state.presence, "reported_disappeared")
        self.assertEqual(object_state(g, ok_(9)).presence, "visible")

    def test_carried_out_of_view(self):
        out = memory(*self.stream(end="carried_out_of_view"))
        self.assertEqual(object_state(out.graph, ok_(7), 4.5).presence, "possibly_carried")

    def test_lost_state_is_unobserved_not_gone(self):
        out = memory(obs(1, 1.0, det(7)), obs(2, 2.0, det(7, state="lost", bbox=None)))
        s = object_state(out.graph, ok_(7), 2.0)
        self.assertEqual((s.presence, s.last_seen), ("unobserved", 1.0))
        self.assertIn("detector_state", [h.kind for h in object_history(out.graph, ok_(7))])

    def test_camera_gap_is_never_a_disappearance(self):
        out = memory(obs(1, 1.0, det(7)), obs(2, 2.0, det(7)), status(1, 3.0, "disconnected"),
                     status(2, 6.0, "ok"), obs(3, 7.0, det(9, "cup")))
        g, k = out.graph, ok_(7)
        gap = object_state(g, k, 4.0)
        self.assertEqual((gap.presence, gap.in_camera_gap, gap.camera_gap_since_last_seen),
                         ("unobserved_camera_gap", True, True))
        after = object_state(g, k, 7.0)
        self.assertEqual((after.presence, after.in_camera_gap, after.camera_gap_since_last_seen),
                         ("unobserved", False, True))
        before = object_state(g, k, 2.5)
        self.assertEqual((before.presence, before.camera_gap_since_last_seen), ("visible", False))
        self.assertNotIn("reported_disappeared", [object_state(g, k, t).presence for t in (3.0, 5.9, 6.0, 7.0)])
        self.assertEqual([h.kind for h in object_history(g, k) if h.kind == "camera_gap"], ["camera_gap"])

    def test_disappearance_and_reappearance_of_one_object(self):
        out = memory(obs(1, 1.0, ok(7, "cup-1")), gone(1, 1.5, 7, decided=2.0), obs(2, 3.0, det(9, "bottle")),
                     obs(3, 5.0, ok(12, "cup-1")))
        g, k = out.graph, ok_(7)
        seq = [(t, object_state(g, k, t).presence, object_state(g, k, t).instance) for t in (1.0, 2.0, 4.0, 5.0)]
        self.assertEqual(seq, [(1.0, "visible", str(tk(7))), (2.0, "reported_disappeared", str(tk(7))),
                               (4.0, "reported_disappeared", str(tk(7))), (5.0, "visible", str(tk(12)))])
        self.assertIsNone(object_state(g, k, 5.0).disappearance)  # the current member is not gone
        self.check(out)

    def test_delayed_vlm_answer_and_location_history(self):
        loc1, loc2 = anchor("loc_table_1"), anchor("loc_shelf_2", "on the shelf")
        msgs = [obs(1, 1.0, det(7)), scene(1, 2.0), obs(2, 2.0, det(7)), obs(3, 4.0, det(7)), scene(2, 4.0),
                obs(5, 5.0, det(7)), vlm(6, 4.0, "ev-000002", vobj(7, location=loc2)),
                vlm(4, 2.0, "ev-000001", vobj(7, location=loc1))]  # both answers arrive late, out of order
        out = memory(*msgs)
        g, k = out.graph, ok_(7)
        self.assertIsNone(object_state(g, k, 1.5).location)
        self.assertEqual(object_state(g, k, 2.0).location["location_id"], "loc_table_1")
        self.assertEqual(object_state(g, k, 3.9).location["location_id"], "loc_table_1")
        self.assertEqual(object_state(g, k, 4.0).location["location_id"], "loc_shelf_2")
        self.assertEqual(object_state(g, k).last_seen, 5.0)  # VLM answers never move detection times
        claims = [(h.t, h.detail["location_id"]) for h in object_history(g, k) if h.kind == "location_claim"]
        self.assertEqual(claims, [(2.0, "loc_table_1"), (4.0, "loc_shelf_2")])  # nothing overwritten

    def test_history_is_chronological_and_complete(self):
        out = memory(obs(1, 1.0, det(7, "notebook")), obs(2, 2.0, det(7, "book")), scene(1, 2.0),
                     vlm(3, 2.0, "ev-000001", vobj(7, "book")), gone(2, 3.0, 7, decided=4.0))
        h = object_history(out.graph, ok_(7))
        self.assertEqual([(x.t, x.kind) for x in h],
                         [(1.0, "detected_first"), (1.0, "status"), (2.0, "class_change"), (2.0, "vlm_sighting"),
                          (2.0, "location_claim"), (2.0, "detected_last"), (3.0, "event"), (3.0, "status")])
        self.assertEqual(dict(h[2].detail), {"cls": "book", "previous": "notebook"})
        self.assertTrue(set(x.kind for x in h) <= set(HISTORY_KINDS))
        self.assertEqual(object_state(out.graph, ok_(7), 1.5).label, "notebook")  # as of 1.5, not hindsight

    def test_out_of_order_arrival_gives_identical_memory(self):
        stream = [obs(1, 1.0, ok(7, "cup-1"), det(9, "bottle")), obs(2, 2.0, ok(7, "cup-1")),
                  gone(1, 2.5, 7, decided=3.0), status(1, 3.2, "disconnected"), status(2, 3.4, "ok"),
                  obs(3, 4.0, det(7, "cup"), det(9, "bottle")), gone(2, 4.5, 7, decided=5.0),
                  obs(4, 6.0, ok(12, "cup-1")), scene(3, 6.5), vlm(5, 6.5, "ev-000003", vobj(12, "cup")),
                  obs(6, 7.0, det(9, "laptop"))]

        def snapshot(msgs):
            out = memory(*msgs)
            self.check(out)
            g = out.graph
            states = [object_state(g, o.key, t) for o in g.objects_in(SID) for t in (1.0, 2.7, 3.3, 5.0, 7.0)]
            return (json.dumps(out.report.to_dict()), json.dumps(g.to_dict()), repr(states),
                    repr([object_history(g, o.key) for o in g.objects_in(SID)]))

        expected = snapshot(stream)
        self.assertIn('"perception_object_id"', expected[0])
        for seed in range(30):
            msgs = list(stream)
            random.Random(seed).shuffle(msgs)
            with self.subTest(seed=seed):
                self.assertEqual(snapshot(msgs), expected)

    def test_capture_mono_ns_sessions(self):
        def mono(d, ns):
            return times(d, t_capture_mono_ns=ns)
        out = memory(mono(obs(1, 0.0, det(7)), 1_000), mono(obs(2, 0.0, det(7)), 2_000),
                     mono(obs(3, 0.0, det(9)), 3_000))
        g = out.graph
        s = object_state(g, ok_(7), 3_500)
        self.assertEqual((s.presence, s.last_seen, s.since_last_seen), ("unobserved", 2_000, 1_500))
        self.assertIsInstance(s.since_last_seen, int)
        for bad in (3.5, "3500", True, -1, float("nan")):
            with self.subTest(at=bad), self.assertRaises(GraphError):
                object_state(g, ok_(7), bad)

    def test_invalid_queries(self):
        out = memory(obs(1, 1.0, det(7)))
        g = out.graph
        for bad in ("1.0", float("nan"), float("inf"), -0.5, True):
            with self.subTest(at=bad), self.assertRaises(GraphError):
                object_state(g, ok_(7), bad)
        with self.assertRaises(TypeError):
            object_state(g, tk(7))
        with self.assertRaises(TypeError):
            object_history("graph", ok_(7))
        with self.assertRaises(GraphError):
            object_state(g, ok_(99))


# ------------------------------------------------------------------ integrity
class IntegrityTests(Base):
    def built(self):
        res = ingest_lines(json.dumps(m) for m in (
            obs(1, 1.0, ok(7, "cup-1")), gone(1, 1.0, 7, decided=2.0), obs(2, 5.0, ok(12, "cup-1")),
            obs(3, 6.0, det(9, "cup")), gone(2, 6.0, 9, decided=7.0), obs(4, 9.0, det(9, "cup"))))
        return build_graph(res)

    def test_failure_rolls_back_the_whole_object_layer(self):
        for target in ("add_edge", "add_object"):
            built = self.built()
            before = json.dumps(built.graph.to_dict())
            real = getattr(built.graph, target)
            calls = []

            def fail_late(*a, real=real, calls=calls, **kw):
                calls.append(1)
                if len(calls) == (1 if target == "add_edge" else 3):
                    raise GraphError("refused for the test")
                return real(*a, **kw)

            with self.subTest(target=target), mock.patch.object(built.graph, target, side_effect=fail_late):
                out = resolve_objects(built)
                r = out.report
                self.assertEqual(json.dumps(out.graph.to_dict()), before)  # nothing half-applied
                self.assertEqual((r.applied, r.ok, r.complete, r.objects, r.links), (False, False, False, (), ()))
                self.assertEqual(codes(r), ["object_layer_failure"])
                self.assertIn("refused for the test", r.issues[0].detail)
                self.check(out)
        again = resolve_objects(built)  # the graph is still usable afterwards
        self.assertTrue(again.report.applied)

    def test_any_exception_rolls_back_and_propagates(self):
        built = self.built()
        before = json.dumps(built.graph.to_dict())
        real = built.graph.add_object
        calls = []

        def boom(*a, **kw):
            calls.append(1)
            if len(calls) == 2:
                raise ZeroDivisionError
            return real(*a, **kw)

        with mock.patch.object(built.graph, "add_object", side_effect=boom), self.assertRaises(ZeroDivisionError):
            resolve_objects(built)
        self.assertEqual(json.dumps(built.graph.to_dict()), before)

    def test_resolved_once_and_build_report_untouched(self):
        built = self.built()
        report_before = json.dumps(built.report.to_dict())
        out = resolve_objects(built)
        self.assertEqual(json.dumps(out.build.to_dict()), report_before)
        after = json.dumps(out.graph.to_dict())
        with self.assertRaises(ValueError):
            resolve_objects(built)
        self.assertEqual(json.dumps(out.graph.to_dict()), after)
        with self.assertRaises(TypeError):
            resolve_objects(built.graph)
        self.assertEqual(out.report.graph_counts["nodes_by_kind"]["ObjectNode"], 3)
        self.assertEqual(out.report.graph_counts["edges_by_type"]["INSTANCE_OF"], 4)

    def test_deterministic(self):
        a, b = resolve_objects(self.built()), resolve_objects(self.built())
        self.assertEqual(json.dumps(a.report.to_dict()), json.dumps(b.report.to_dict()))
        self.assertEqual(json.dumps(a.graph.to_dict()), json.dumps(b.graph.to_dict()))

    def test_incomplete_build_is_flagged(self):
        out = memory(obs(1, 1.0, det(7)), obs(2, 2.0, det(None, object_id="cup-1")))
        r = out.report
        self.assertFalse(out.build.complete)
        self.assertEqual((r.ok, r.complete, r.build_complete), (True, False, False))
        self.assertEqual(codes(r), ["build_incomplete"])
        self.assertIn("object_without_track_id", r.issues[0].detail)

    def test_fuzzed_streams_keep_every_invariant(self):
        for seed in range(120):
            rnd = random.Random(seed)
            msgs, t, no, ne = [], 0.0, 0, 0
            for _ in range(rnd.randint(2, 16)):
                t = round(t + rnd.choice([0.0, 0.5, 2.0]), 3)
                r = rnd.random()
                if r < 0.2:
                    ne += 1
                    msgs.append(gone(ne, t, rnd.choice([3, 7, 12]), decided=t + 1))
                elif r < 0.3:
                    ne += 1
                    msgs.append(appeared(ne, t, rnd.choice([3, 7, 12])))
                else:
                    no += 1
                    objs = {}
                    for track in rnd.sample([3, 7, 12], rnd.randint(1, 2)):
                        extra = {"object_id": rnd.choice(["a", "b"])} if rnd.random() < 0.6 else {}
                        objs[track] = det(track, rnd.choice(["cup", "cup", "mug"]), **extra)
                    msgs.append(obs(no, t, *objs.values()))
                    if rnd.random() < 0.15:
                        msgs.append(resent(msgs[-1], 900 + no))
            with self.subTest(seed=seed):
                out = memory(*msgs)
                self.check(out)
                again = memory(*msgs)
                self.assertEqual(json.dumps(out.report.to_dict()), json.dumps(again.report.to_dict()))


class CommandLineTests(unittest.TestCase):
    def run_cli(self, path, *flags):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main([str(path), *flags])
        return code, out.getvalue(), err.getvalue()

    def test_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            good, bad = Path(tmp) / "good.jsonl", Path(tmp) / "lost.jsonl"
            good.write_text("\n".join(json.dumps(m) for m in (
                obs(1, 1.0, ok(7, "cup-1")), gone(1, 1.0, 7, decided=2.0), obs(2, 5.0, ok(12, "cup-1")))) + "\n",
                encoding="utf-8")
            bad.write_text(json.dumps(obs(1, 1.0, det(None, object_id="x"))) + "\n", encoding="utf-8")
            code, out, _ = self.run_cli(good, "--objects")
            self.assertEqual(code, 0)
            summary = json.loads(out[:out.rindex("}") + 1])
            self.assertEqual((summary["objects"]["objects"], summary["objects"]["merged_objects"]), (1, 1))
            self.assertIn("perception_object_id", out)
            self.assertEqual(self.run_cli(bad)[0], 3)
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(main([]), 2)
        self.assertIn("usage", err.getvalue())


class IsolationTests(unittest.TestCase):
    def test_no_forbidden_imports_and_no_files_created(self):
        code = (
            "import sys; sys.path.insert(0, sys.argv[1]); import memory.objects as m; "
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


@unittest.skipUnless(B.HANDOFF.exists(), "private Person A handoff folder not present on this machine")
class HandoffObjectTests(Base):
    def test_real_handoff_objects(self):
        self.assertEqual(B._sha256(B.HANDOFF), B.HANDOFF_SHA256)
        out = build_memory(ingest_file(B.HANDOFF))
        g, r = out.graph, out.report
        # no object_ids and only 'unknown' location anchors in this handoff: nothing may be merged or linked
        self.assertEqual(r.summary()["by_basis"], {"single_instance": 18})
        self.assertEqual((len(r.objects), len(r.merged_objects), len(r.links), r.cross_session), (18, 0, 0, ()))
        self.assertEqual([o.key for o in r.ambiguous_objects], [f"obj:{SID}:25#1"])
        self.assertEqual([(i.code, i.subject) for i in r.issues], [("identity_ambiguous_object", f"obj:{SID}:25#1")])
        self.assertEqual(r.summary()["presence_at_end"], {"reported_disappeared": 5, "unobserved": 12, "visible": 1})
        self.assertEqual(sorted(int(o.members[0].split(":")[2].split("#")[0]) for o in r.objects
                                if o.end_state.presence == "reported_disappeared"), [25, 65, 115, 199, 214])
        self.assertEqual((r.graph_counts["nodes"], r.graph_counts["edges"]), (490, 483))
        self.assertEqual((out.build.graph_counts["nodes"], out.build.graph_counts["edges"]), (472, 465))
        self.assertEqual((r.ok, r.complete), (True, True))
        k = ObjectKey(SID, 25, 1)
        self.assertEqual(object_state(g, k, 5.0).label, "notebook")  # before the switch to book at 6.0044
        self.assertEqual(object_state(g, k).presence, "reported_disappeared")
        self.assertEqual(sum(h.kind == "class_change" for h in object_history(g, k)), 1)
        self.check(out)
        again = build_memory(ingest_file(B.HANDOFF))
        self.assertEqual(json.dumps(r.to_dict()), json.dumps(again.report.to_dict()))
        self.assertEqual(json.dumps(g.to_dict()), json.dumps(again.graph.to_dict()))
        self.assertEqual(B._sha256(B.HANDOFF), B.HANDOFF_SHA256)  # read only


if __name__ == "__main__":
    unittest.main()
