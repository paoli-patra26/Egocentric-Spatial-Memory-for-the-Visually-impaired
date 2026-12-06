"""Stage 2.4 tests: location evidence and spatial relations (memory/spatial.py).

Synthetic messages in Person A's V1 format (builders shared with test_build_graph): unknown, anchored,
described and relation-only locations, conflicts, stale evidence, capture-time ordering, camera gaps,
identity ambiguity, cross-session isolation, malformed evidence, rollback and determinism, plus a read-only
regression run on the real handoff when that private folder is present. No database is opened or created.

Run from the repository root:
    .venv\\Scripts\\python.exe -m unittest discover -s memory/tests -v
"""
import contextlib
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import test_build_graph as B  # noqa: E402  (message builders; imported as a module so its tests are not re-run)
from test_build_graph import differ  # noqa: E402
from memory.build_graph import build_graph  # noqa: E402
from memory.graph import (  # noqa: E402
    EventKey, EventNode, GraphError, LocationClaimKey, MemoryGraph, ObjectKey, PlaceKey, PlaceNode, SessionKey,
    SpatialRelationNode,
)
from memory.ingest import ingest_file, ingest_lines  # noqa: E402
from memory.objects import build_memory  # noqa: E402
from memory.spatial import (  # noqa: E402
    LOCATION_KINDS, LOCATION_STATUSES, SPATIAL_ISSUE_CODES, build_spatial_memory, location_at, location_history,
    location_kind, main, resolve_spatial, spatial_facts,
)

SID, SID2 = B.SID, B.SID2
det, obs, vobj, vlm, event, appeared, gone, scene, status = (B.det, B.obs, B.vobj, B.vlm, B.event, B.appeared,
                                                             B.gone, B.scene, B.status)
tk, times = B.tk, B.times


def anchor(location_id, text="on the table", relation="ON"):
    """A VLM location naming a place anchor."""
    return {"location_id": location_id, "relation": relation, "basis": "vlm_text", "text": text}


UNKNOWN = {"location_id": "unknown", "relation": "UNKNOWN", "basis": "unknown"}  # the contract's default


def geo(location_id="unknown", relation="ON"):
    """A detector-geometry location (no text)."""
    return {"location_id": location_id, "relation": relation, "basis": "detector_geometry"}


def frame(m, frame_id="absent"):
    """Message m with another frame_ref.frame_id, or with no frame_id at all."""
    return differ(m, frame_ref={} if frame_id == "absent" else {"frame_id": frame_id})


def ingest(*msgs):
    res = ingest_lines(json.dumps(m) for m in msgs)
    assert not res.rejected, res.rejected
    return res


def spatial(*msgs):
    return build_spatial_memory(ingest(*msgs))


def codes(report, subject=None):
    return [i.code for i in report.issues if subject is None or i.subject == subject]


def rels(out, relation=None):
    return [r for r in out.report.relations if relation is None or r.relation == relation]


def told(n, t, *tracks_and_locations, request=None):
    """A scene event asking the VLM (ev-n) and its answer (obs-n) at t, one object per (track, location)."""
    return (scene(n, t), vlm(900 + n, t, request or f"ev-{n:06d}",
                             *(vobj(k, location=loc) for k, loc in tracks_and_locations)))


class Base(unittest.TestCase):
    def check(self, out):
        """Invariants of every spatial layer."""
        g, r = out.graph, out.report
        places = [n for n in g.nodes() if isinstance(n, PlaceNode)]
        relations = [n for n in g.nodes() if isinstance(n, SpatialRelationNode)]
        if not r.applied:
            self.assertEqual((places, relations), ([], []))
            self.assertEqual([e for e in g.edges() if e.type in ("AT_PLACE", "EVENT_FROM_PLACE", "EVENT_TO_PLACE",
                                                                 "INVOLVES")], [])
            return
        self.assertEqual(sorted(str(p.key) for p in places), sorted(p.key for p in r.places))
        self.assertEqual(len(relations), len(r.relations))
        for p in places:
            self.assertNotEqual(p.key.location_id, "unknown")
            self.assertTrue(g.edges_to(p.key), p.key)  # every place is named by some evidence
        for rel in relations:
            self.assertEqual(sorted(e.target for e in g.edges_from(rel.key, "INVOLVES")), [rel.key.a, rel.key.b])
            self.assertLess(rel.key.a, rel.key.b)
            self.assertLessEqual(rel.first_t, rel.last_t)
            self.assertGreaterEqual(rel.support, 1)
        for e in g.edges():  # never a cross-session edge
            self.assertEqual(e.source.session_id, e.target.session_id)
        self.assertEqual(r.graph_counts["nodes"], len(g.nodes()))
        self.assertEqual(r.graph_counts["edges"], len(g.edges()))
        json.dumps(r.to_dict(), default=str)
        self.assertNotIn("moved", json.dumps(r.to_dict(), default=str).replace("object_moved", ""))


# ------------------------------------------------------------------ classification and unknown locations
class LocationKindTests(Base):
    def test_every_contract_combination_has_one_kind(self):
        cases = {("unknown", "UNKNOWN", "unknown", None): "unknown",
                 ("loc_table_1", "ON", "vlm_text", "on the table"): "anchored",
                 ("loc_table_1", "UNKNOWN", "manual", None): "anchored",
                 ("unknown", "ON", "vlm_text", "on the wooden table"): "described",
                 ("unknown", "NEAR", "detector_geometry", None): "relation_only",
                 ("unknown", "UNKNOWN", "detector_geometry", None): "unknown"}
        for args, kind in cases.items():
            with self.subTest(args=args):
                self.assertEqual(location_kind(*args), kind)
                self.assertIn(kind, LOCATION_KINDS)

    def test_unknown_locations_stay_unknown(self):
        out = spatial(obs(1, 1.0, det(7)), appeared(1, 1.0, 7), obs(2, 2.0, det(7)),
                      obs(3, 3.0, det(7, location=UNKNOWN)))
        g, r = out.graph, out.report
        st = location_at(g, tk(7))
        self.assertEqual((st.status, st.claims, st.anchors, st.latest_anchored, st.latest_described, st.age),
                         ("unknown", (), (), None, None, None))
        self.assertEqual(st.unknown_reports, 4)  # three sightings + the appeared event's to_location
        self.assertEqual(dict(r.location_counts), {"event_to:unknown": 1, "sighting:unknown": 3})
        self.assertEqual((r.places, rels(out, "same_place")), ((), []))
        self.assertEqual(location_history(g, tk(7)), ())
        self.assertEqual(spatial_facts(g), ())  # 'unknown' is not a fact
        self.assertEqual((r.ok, r.complete, r.issues), (True, True, ()))
        self.check(out)

    def test_location_at_works_for_objects_and_refuses_bad_keys(self):
        out = spatial(obs(1, 1.0, det(7, location=geo("loc_table_1"))))
        self.assertEqual(location_at(out.graph, ObjectKey(SID, 7, 1)).status, "latest")
        for bad in ("trk:7", None, SessionKey(SID)):
            with self.subTest(key=bad), self.assertRaises(TypeError):
                location_at(out.graph, bad)
        with self.assertRaises(GraphError):
            location_at(out.graph, tk(99))
        with self.assertRaises(TypeError):
            location_at("graph", tk(7))
        with self.assertRaises(GraphError):
            location_at(out.graph, tk(7), "2.0")  # a capture time in the session's basis, not a string
        self.assertEqual(LOCATION_STATUSES, ("unknown", "latest", "stale", "conflicting"))


# ------------------------------------------------------------------ absolute vs relative evidence
class EvidenceKindTests(Base):
    def test_anchored_claim_becomes_a_place_with_provenance(self):
        out = spatial(obs(1, 2.0, det(7)), *told(1, 2.0, (7, anchor("loc_table_1", "on the wooden table"))))
        g, r = out.graph, out.report
        (place,) = r.places
        self.assertEqual((place.key, place.location_id, place.claims, place.instances),
                         (str(PlaceKey(SID, "loc_table_1")), "loc_table_1", 1, (str(tk(7)),)))
        claim = LocationClaimKey(SID, "obs-000901", tk(7))
        self.assertEqual([e.target for e in g.edges_from(claim, "AT_PLACE")], [PlaceKey(SID, "loc_table_1")])
        st = location_at(g, tk(7))
        self.assertEqual((st.status, st.anchors, st.latest_anchored.location_id, st.latest_anchored.text),
                         ("latest", ("loc_table_1",), "loc_table_1", "on the wooden table"))
        self.assertEqual((st.latest_anchored.provenance, st.latest_anchored.component, st.latest_anchored.evidence),
                         ("vlm_interpreted", "vlm", str(claim)))
        (fact,) = spatial_facts(g)
        self.assertEqual((fact.predicate, fact.object, fact.relation, fact.status, fact.text, fact.evidence),
                         ("located_at", "loc_table_1", "ON", "claimed", "on the wooden table", (str(claim),)))
        self.assertEqual(fact.subject, str(ObjectKey(SID, 7, 1)))
        self.check(out)

    def test_described_location_is_kept_verbatim_and_never_becomes_a_place(self):
        out = spatial(obs(1, 2.0, det(7), det(9)),
                      *told(1, 2.0, (7, anchor("unknown", "on the desk")), (9, anchor("unknown", "on the desk"))))
        g, r = out.graph, out.report
        self.assertEqual((r.places, rels(out, "same_place")), ((), []))  # identical text is not a shared place
        st = location_at(g, tk(7))
        self.assertEqual((st.status, st.anchors, st.latest_anchored), ("latest", (), None))
        self.assertEqual((st.latest_described.kind, st.latest_described.text, st.latest_described.relation),
                         ("described", "on the desk", "ON"))
        facts = [f for f in spatial_facts(g) if f.predicate == "described_location"]
        self.assertEqual([(f.instance, f.object, f.text, f.basis) for f in facts],
                         [(str(tk(7)), None, "on the desk", "vlm_text"), (str(tk(9)), None, "on the desk", "vlm_text")])
        self.assertEqual(dict(r.location_counts)["sighting:described"], 2)
        self.check(out)

    def test_relation_only_detector_hint_stays_a_hint(self):
        out = spatial(obs(1, 1.0, det(7, location=geo("unknown", "NEAR"))))
        st = location_at(out.graph, tk(7))
        self.assertEqual((st.status, st.latest_described.kind, st.latest_described.relation, st.latest_anchored),
                         ("latest", "relation_only", "NEAR", None))
        (fact,) = spatial_facts(out.graph)
        self.assertEqual((fact.predicate, fact.object, fact.relation, fact.status, fact.basis),
                         ("location_relation", None, "NEAR", "claimed", "detector_geometry"))
        self.assertEqual(out.report.places, ())
        self.check(out)

    def test_latest_anchored_and_latest_described_are_kept_apart(self):
        out = spatial(obs(1, 1.0, det(7, location=geo("loc_table_1"))), obs(2, 3.0, det(7)),
                      *told(1, 3.0, (7, anchor("unknown", "next to the laptop", "NEAR"))))
        st = location_at(out.graph, tk(7))
        self.assertEqual((st.claims[0].kind, st.latest_anchored.location_id, st.latest_anchored.t,
                          st.latest_described.text), ("described", "loc_table_1", 1.0, "next to the laptop"))
        self.assertEqual(st.anchors, ())  # the latest claims name no anchor: nothing is concluded
        self.check(out)

    def test_event_locations_are_read_through_the_contract(self):
        moved = event(5, 4.0, "object_moved", "track:7", from_location=geo("loc_table_1"),
                      to_location=anchor("loc_shelf_2", "on the shelf"))
        out = spatial(obs(1, 1.0, det(7, location=geo("loc_table_1"))), obs(2, 4.0, det(7)), moved)
        g, r = out.graph, out.report
        self.assertEqual(sorted(p.location_id for p in r.places), ["loc_shelf_2", "loc_table_1"])
        ek = EventKey(SID, "ev-000005")
        self.assertEqual([e.target.location_id for e in g.edges_from(ek, "EVENT_FROM_PLACE")], ["loc_table_1"])
        self.assertEqual([e.target.location_id for e in g.edges_from(ek, "EVENT_TO_PLACE")], ["loc_shelf_2"])
        st = location_at(g, tk(7))
        self.assertEqual((st.status, [c.source for c in st.claims], st.latest_anchored.location_id),
                         ("latest", ["event_to"], "loc_shelf_2"))  # perception's own event, reported as such
        self.assertEqual(codes(r), ["anchor_changed"])
        self.assertIn("object_moved ev-000005", r.issues[0].detail)
        facts = {f.predicate: f for f in spatial_facts(g)}
        self.assertEqual((facts["event_from_location"].object, facts["event_to_location"].object),
                         ("loc_table_1", "loc_shelf_2"))
        self.check(out)


# ------------------------------------------------------------------ conflicts and changes
class ConflictTests(Base):
    def stream(self, second="loc_shelf_2", relation="ON"):
        return (obs(1, 2.0, det(7, location=geo("loc_table_1")), det(9, location=geo("loc_table_1"))),
                *told(1, 2.0, (7, anchor(second, "somewhere", relation))))

    def test_conflicting_claims_at_one_time_are_all_kept_and_none_chosen(self):
        out = self.stream()
        out = spatial(*out)
        g, r = out.graph, out.report
        st = location_at(g, tk(7))
        self.assertEqual((st.status, st.anchors, len(st.claims)), ("conflicting", ("loc_shelf_2", "loc_table_1"), 2))
        self.assertEqual(r.conflicts, ((str(tk(7)), 2.0, ("loc_shelf_2", "loc_table_1")),))
        self.assertEqual(codes(r), ["location_conflict"])
        self.assertEqual(SPATIAL_ISSUE_CODES["location_conflict"][0], "warning")
        self.assertEqual(rels(out, "same_place"), [])  # 7's claims are in conflict: no inference from them
        claimed = [f.object for f in spatial_facts(g) if f.instance == str(tk(7)) and f.predicate == "located_at"]
        self.assertEqual(claimed, ["loc_table_1", "loc_shelf_2"])  # both claims kept, in source order (detector, then VLM)
        self.assertEqual(r.anchor_changes, ())
        self.check(out)

    def test_same_anchor_with_different_relations_is_not_a_conflict(self):
        out = spatial(*self.stream("loc_table_1", "NEAR"))
        st = location_at(out.graph, tk(7))
        self.assertEqual((st.status, st.anchors, st.relation_differs), ("latest", ("loc_table_1",), True))
        self.assertEqual(codes(out.report), ["relation_differs"])
        (sp,) = rels(out, "same_place")
        self.assertEqual((sp.detail["basis"], sp.detail["relations"]), ("same_capture_time", ("NEAR", "ON")))
        self.check(out)

    def test_a_later_different_anchor_is_reported_but_never_called_movement(self):
        out = spatial(obs(1, 1.0, det(7, location=geo("loc_table_1"))),
                      obs(2, 5.0, det(7, location=geo("loc_shelf_2"))))
        g, r = out.graph, out.report
        self.assertEqual(r.anchor_changes, ((str(tk(7)), 1.0, "loc_table_1", 5.0, "loc_shelf_2"),))
        self.assertEqual(codes(r), ["anchor_changed"])
        self.assertEqual([n for n in g.nodes() if isinstance(n, EventNode)], [])  # no object_moved invented
        self.assertEqual(location_at(g, tk(7), 3.0).latest_anchored.location_id, "loc_table_1")
        self.assertEqual(location_at(g, tk(7), 5.0).latest_anchored.location_id, "loc_shelf_2")
        hist = location_history(g, tk(7))
        self.assertEqual([(h.t, h.location_id, prev) for h, prev in hist],
                         [(1.0, "loc_table_1", None), (5.0, "loc_shelf_2", "loc_table_1")])
        self.check(out)


# ------------------------------------------------------------------ stale evidence and gaps
class StaleTests(Base):
    def test_newer_detections_without_a_location_make_a_claim_stale(self):
        out = spatial(obs(1, 1.0, det(7, location=geo("loc_table_1"))), obs(2, 2.0, det(7)), obs(3, 3.0, det(7)))
        g = out.graph
        self.assertEqual(location_at(g, tk(7), 1.5).status, "latest")
        st = location_at(g, tk(7))
        self.assertEqual((st.status, st.detections_since, st.age, st.latest_anchored.location_id),
                         ("stale", 2, 2.0, "loc_table_1"))
        self.assertIn("without a location", st.stale_reasons[0])
        self.assertEqual(location_at(g, tk(7), 0.5).status, "unknown")  # before any claim
        self.check(out)

    def test_reported_disappearance_makes_it_stale_not_moved(self):
        out = spatial(obs(1, 1.0, det(7, location=geo("loc_table_1"))), gone(1, 2.0, 7, decided=4.0))
        st = location_at(out.graph, tk(7))
        self.assertEqual((st.status, st.disappeared_since, st.latest_anchored.location_id),
                         ("stale", "ev-000001", "loc_table_1"))
        self.assertIn("reported disappeared", st.stale_reasons[0])
        self.check(out)

    def test_camera_gap_makes_it_stale_and_moves_nothing(self):
        out = spatial(obs(1, 1.0, det(7, location=geo("loc_table_1"))), status(1, 3.0, "disconnected"),
                      status(2, 6.0, "ok"), obs(2, 7.0, det(9)))
        g = out.graph
        st = location_at(g, tk(7))
        self.assertEqual((st.status, st.camera_gaps_since, st.detections_since), ("stale", 1, 0))
        self.assertIn("camera gap", st.stale_reasons[0])
        self.assertEqual(location_at(g, tk(7), 2.0).status, "latest")
        self.assertEqual(out.report.anchor_changes, ())
        self.check(out)


# ------------------------------------------------------------------ relations
class SamePlaceTests(Base):
    def test_same_capture_time(self):
        out = spatial(obs(1, 2.0, det(7), det(9)),
                      *told(1, 2.0, (7, anchor("loc_table_1")), (9, anchor("loc_table_1", "near the table edge"))))
        (sp,) = rels(out, "same_place")
        self.assertEqual((sp.status, sp.place, sp.support, sp.first_t, sp.last_t),
                         ("inferred", "loc_table_1", 2, 2.0, 2.0))
        self.assertEqual(dict(sp.detail), {"basis": "same_capture_time", "claim_pairs": 1, "closest_claims_apart": 0.0,
                                           "claim_bases": ("vlm_text",), "relations": ("ON",)})
        (fact,) = [f for f in spatial_facts(out.graph) if f.predicate == "same_place_as"]
        self.assertEqual((fact.status, fact.basis, fact.provenance, fact.object),
                         ("inferred", "loc_table_1", "memory", str(ObjectKey(SID, 9, 1))))
        self.check(out)

    def test_overlapping_validity(self):
        out = spatial(obs(1, 2.0, det(7, location=geo("loc_table_1"))),
                      obs(2, 4.0, det(9, location=geo("loc_table_1"))))
        (sp,) = rels(out, "same_place")
        self.assertEqual((sp.detail["basis"], sp.detail["closest_claims_apart"], sp.first_t, sp.last_t),
                         ("overlapping_validity", 2.0, 2.0, 4.0))
        self.check(out)

    def test_validity_ends_at_newer_evidence_disappearance_or_gap(self):
        cases = {
            "newer claim": (obs(1, 2.0, det(7, location=geo("loc_table_1"))),
                            obs(2, 3.0, det(7, location=geo("loc_shelf_2"))),
                            obs(3, 4.0, det(9, location=geo("loc_table_1")))),
            "newer description": (obs(1, 2.0, det(7, location=geo("loc_table_1"))),
                                  obs(2, 3.0, det(7, location=geo("unknown", "NEAR"))),
                                  obs(3, 4.0, det(9, location=geo("loc_table_1")))),
            "disappeared": (obs(1, 2.0, det(7, location=geo("loc_table_1"))), gone(1, 3.0, 7, decided=3.5),
                            obs(3, 4.0, det(9, location=geo("loc_table_1")))),
            "camera gap": (obs(1, 2.0, det(7, location=geo("loc_table_1"))), status(1, 3.0, "disconnected"),
                           status(2, 3.5, "ok"), obs(3, 4.0, det(9, location=geo("loc_table_1")))),
        }
        for why, msgs in cases.items():
            with self.subTest(why):
                out = spatial(*msgs)
                self.assertEqual(rels(out, "same_place"), [])
                self.assertIn("loc_table_1", [p.location_id for p in out.report.places])  # claims stay
                self.check(out)

    def test_two_instances_of_one_memory_object_are_not_paired(self):
        cup = {"object_id": "cup-1"}
        out = spatial(obs(1, 1.0, det(7, "cup", location=geo("loc_table_1"), **cup)),
                      obs(2, 3.0, det(9, "cup", location=geo("loc_table_1"), **cup)))
        self.assertEqual(out.graph.object_of(tk(9)).key, ObjectKey(SID, 7, 1))  # Stage 2.3 merged them
        self.assertEqual(rels(out, "same_place"), [])
        self.check(out)

    def test_without_identity_resolution_it_still_works(self):
        built = build_graph(ingest(obs(1, 2.0, det(7, location=geo("loc_table_1")),
                                       det(9, location=geo("loc_table_1")))))
        out = resolve_spatial(built)
        self.assertIsNone(out.objects)
        (sp,) = rels(out, "same_place")
        self.assertEqual(sp.subjects, (str(tk(7)), str(tk(9))))  # instances name themselves
        self.check(out)


class CoVisibleTests(Base):
    def test_shared_detector_frames_only(self):
        out = spatial(obs(1, 1.0, det(7), det(9), det(11, state="out_of_frame")), obs(2, 2.0, det(7), det(9)),
                      obs(3, 3.0, det(7)), obs(4, 4.0, det(9)), *told(1, 3.0, (9, anchor("unknown", "on the desk"))))
        (cv,) = rels(out, "co_visible")
        self.assertEqual((cv.a, cv.b, cv.status, cv.support, cv.first_t, cv.last_t, dict(cv.detail)),
                         (str(tk(7)), str(tk(9)), "observed", 2, 1.0, 2.0, {"frame_identity": ("frame_id",)}))
        (fact,) = [f for f in spatial_facts(out.graph) if f.predicate == "co_visible_with"]
        self.assertEqual((fact.status, fact.provenance, fact.basis, fact.relation),
                         ("observed", "observed", None, None))
        self.check(out)

    def test_different_frames_at_one_timestamp_are_not_one_frame(self):
        out = spatial(frame(obs(1, 1.0, det(7)), 30), frame(obs(2, 1.0, det(9)), 31))  # regression: grouped by t
        self.assertEqual(rels(out, "co_visible"), [])
        self.assertEqual(len([s for s in out.graph.nodes() if hasattr(s, "provenance")]), 2)  # both still stored
        self.check(out)

    def test_one_frame_reported_in_two_messages_is_one_frame(self):
        out = spatial(frame(obs(1, 1.0, det(7)), 30), frame(obs(2, 1.0, det(9)), 30),
                      frame(obs(3, 2.0, det(7)), 60), frame(obs(4, 2.0, det(9)), 61))
        (cv,) = rels(out, "co_visible")
        self.assertEqual((cv.support, cv.first_t, cv.last_t, cv.detail["frame_identity"]),
                         (1, 1.0, 1.0, ("frame_id",)))  # frame 30 only; frames 60 and 61 are different
        self.check(out)

    def test_equal_frame_ids_from_two_senders_are_not_one_frame(self):
        detector = {"module": "perception", "component": "detector", "model": "yolo26n.pt"}
        other_model = {"module": "perception", "component": "tracker", "model": "yolo26n.pt"}
        for why, source in {"another component": detector, "another model": other_model}.items():
            with self.subTest(why):
                out = spatial(frame(obs(1, 1.0, det(7)), 30),
                              differ(frame(obs(2, 1.0, det(9)), 30), source=source))
                self.assertEqual(rels(out, "co_visible"), [])  # same time and frame_id, but two counters
                self.check(out)
        same = spatial(differ(frame(obs(1, 1.0, det(7)), 30), source=detector),
                       differ(frame(obs(2, 1.0, det(9)), 30), source=detector))
        (cv,) = rels(same, "co_visible")
        self.assertEqual((cv.support, cv.detail["frame_identity"]), (1, ("frame_id",)))
        self.check(same)

    def test_without_frame_id_only_one_message_is_one_frame(self):
        one = spatial(frame(obs(1, 1.0, det(7), det(9))))
        (cv,) = rels(one, "co_visible")
        self.assertEqual((cv.support, cv.detail["frame_identity"]), (1, ("same_message",)))
        self.check(one)
        for why, msgs in {"two messages": (frame(obs(1, 1.0, det(7))), frame(obs(2, 1.0, det(9)))),
                          "one with a frame_id": (frame(obs(1, 1.0, det(7)), 30), frame(obs(2, 1.0, det(9))))}.items():
            with self.subTest(why):
                out = spatial(*msgs)
                self.assertEqual(rels(out, "co_visible"), [])  # never assumed to be one frame
                self.check(out)

    def test_mixed_frame_identities_are_both_recorded(self):
        out = spatial(obs(1, 1.0, det(7), det(9)), frame(obs(2, 2.0, det(7), det(9))))
        (cv,) = rels(out, "co_visible")
        self.assertEqual((cv.support, cv.detail["frame_identity"]), (2, ("frame_id", "same_message")))
        self.check(out)

    def test_held_and_occluded_count_as_seen(self):
        out = spatial(obs(1, 1.0, det(7, state="held"), det(9, state="occluded")))
        self.assertEqual(len(rels(out, "co_visible")), 1)

    def test_ambiguous_identity_is_flagged_not_hidden(self):
        out = spatial(obs(1, 1.0, det(7, "bottle"), det(9)), obs(2, 2.0, det(7, "bottle"), det(9)),
                      obs(3, 30.0, det(7, "laptop"), det(9)), obs(4, 31.0, det(7, "laptop")))
        (cv,) = rels(out, "co_visible")
        self.assertEqual(cv.detail["identity_ambiguous"], (str(tk(7)),))
        self.assertEqual(codes(out.report), ["relation_with_ambiguous_identity"])
        self.assertEqual(out.report.issues[0].subject, cv.key)
        self.check(out)


# ------------------------------------------------------------------ time and sessions
class TimeTests(Base):
    def test_arrival_order_does_not_matter(self):
        msgs = [obs(1, 1.0, det(7)), scene(1, 2.0), obs(2, 2.0, det(7), det(9)), scene(2, 4.0),
                obs(3, 4.0, det(7), det(9)), obs(4, 5.0, det(7))]
        answers = [vlm(901, 2.0, "ev-000001", vobj(7, location=anchor("loc_table_1"))),
                   vlm(902, 4.0, "ev-000002", vobj(7, location=anchor("loc_shelf_2", "on the shelf")),
                       vobj(9, location=anchor("loc_shelf_2", "on the shelf")))]
        in_order = spatial(*msgs[:3], answers[0], *msgs[3:5], answers[1], msgs[5])
        late = spatial(*msgs, *reversed(answers))  # both answers arrive late, the newest first
        self.assertEqual(in_order.report.to_dict(), late.report.to_dict())
        self.assertEqual(spatial_facts(in_order.graph), spatial_facts(late.graph))
        self.assertEqual(location_at(late.graph, tk(7), 3.0).latest_anchored.location_id, "loc_table_1")
        self.assertEqual(location_at(late.graph, tk(7)).latest_anchored.location_id, "loc_shelf_2")
        self.check(late)

    def test_monotonic_session_uses_its_own_clock(self):
        out = spatial(times(obs(1, 0.0, det(7, location=geo("loc_table_1"))), t_capture_mono_ns=100),
                      times(obs(2, 0.0, det(9, location=geo("loc_table_1"))), t_capture_mono_ns=250))
        (sp,) = rels(out, "same_place")
        self.assertEqual((sp.first_t, sp.last_t, sp.detail["closest_claims_apart"]), (100, 250, 150))
        self.assertEqual(location_at(out.graph, tk(7), 200).age, 100)
        with self.assertRaises(GraphError):
            location_at(out.graph, tk(7), 1.5)  # a float is not a monotonic nanosecond time
        self.check(out)


class SessionIsolationTests(Base):
    def test_sessions_never_share_places_or_relations(self):
        out = spatial(obs(1, 1.0, det(7, location=geo("loc_table_1")), det(9)),
                      obs(2, 1.0, det(7, location=geo("loc_table_1")), det(9), sid=SID2))
        g, r = out.graph, out.report
        self.assertEqual(sorted(p.key for p in r.places),
                         sorted(str(PlaceKey(s, "loc_table_1")) for s in (SID, SID2)))
        self.assertEqual(sorted(x.session_id for x in r.relations), [SID, SID2])  # one co_visible each
        self.assertEqual(rels(out, "same_place"), [])
        self.assertEqual({f.session_id for f in spatial_facts(g, SID2)}, {SID2})
        self.assertEqual(spatial_facts(g, "no-such-session"), ())
        self.check(out)


# ------------------------------------------------------------------ malformed evidence, failures, determinism
class IntegrityTests(Base):
    def test_malformed_event_location_is_reported_and_ignored(self):
        built = build_graph(ingest(obs(1, 1.0, det(7))))
        g = built.graph
        bad = {"to_location": {"location_id": "loc_x", "relation": "ON", "basis": "unknown"},
               "from_location": "the table"}
        g.add_event(EventKey(SID, "ev-000077"), "object_moved", 2.0, meta=bad)
        g.add_edge("ABOUT", EventKey(SID, "ev-000077"), tk(7))
        out = resolve_spatial(built)
        self.assertEqual(codes(out.report), ["malformed_event_location", "malformed_event_location"])
        self.assertEqual((out.report.places, out.report.ok), ((), True))
        self.assertEqual(dict(out.report.location_counts)["event:malformed"], 2)
        self.assertEqual(location_at(g, tk(7)).status, "unknown")
        self.check(out)

    def test_refused_change_rolls_back_the_whole_layer(self):
        msgs = (obs(1, 1.0, det(7, location=geo("loc_table_1")), det(9, location=geo("loc_table_1"))),
                obs(2, 2.0, det(7), det(9)))
        built = build_memory(ingest(*msgs))
        before = (built.graph.nodes(), built.graph.edges())
        real = MemoryGraph.add_spatial_relation
        calls = []

        def flaky(self, key, evidence, detail=None):
            calls.append(key)
            if len(calls) == 2:
                raise GraphError("refused for the test")
            return real(self, key, evidence, detail)

        with mock.patch.object(MemoryGraph, "add_spatial_relation", flaky):
            out = resolve_spatial(built)
        self.assertEqual(len(calls), 2)
        self.assertEqual((built.graph.nodes(), built.graph.edges()), before)  # places and relation 1 undone
        r = out.report
        self.assertEqual((r.applied, r.ok, r.complete, codes(r)), (False, False, False, ["spatial_layer_failure"]))
        self.assertEqual((r.places, r.relations), ((), ()))
        self.check(out)
        again = resolve_spatial(built)  # nothing was left behind, so it can run again
        self.assertTrue(again.report.applied)
        self.assertEqual(len(again.report.relations), 2)

    def test_resolves_once_and_only_build_results(self):
        out = spatial(obs(1, 1.0, det(7), det(9)))
        built = build_graph(ingest(obs(1, 1.0, det(7), det(9))))
        resolve_spatial(built)
        with self.assertRaises(ValueError):
            resolve_spatial(built)
        for bad in (out.graph, None, "x"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                resolve_spatial(bad)
        with self.assertRaises(TypeError):
            spatial_facts(None)

    def test_incomplete_build_is_reported(self):
        built = build_graph(ingest(obs(1, 1.0, det(7))))
        with mock.patch.object(type(built.report), "complete", property(lambda s: False)), \
                mock.patch.object(type(built.report), "incomplete_reasons", property(lambda s: {"build_failure": 1})):
            out = resolve_spatial(built)
            self.assertEqual(codes(out.report), ["build_incomplete"])
            self.assertEqual((out.report.ok, out.report.complete), (True, False))

    def test_inputs_and_evidence_are_not_changed(self):
        msgs = (obs(1, 1.0, det(7, location=geo("loc_table_1")), det(9)), obs(2, 3.0, det(7)))
        res = ingest(*msgs)
        built = build_memory(res)
        evidence = [n for n in built.graph.nodes()]
        build_dict = json.dumps(built.build.to_dict(), default=str, sort_keys=True)
        out = resolve_spatial(built)
        self.assertEqual(json.dumps(out.build.to_dict(), default=str, sort_keys=True), build_dict)
        after = {n.key: n for n in out.graph.nodes()}
        for n in evidence:  # every earlier node is still there, unchanged
            self.assertEqual(after[n.key], n)

    def test_same_input_same_result(self):
        msgs = (obs(1, 1.0, det(7, location=geo("loc_table_1")), det(9, location=geo("loc_table_1")), det(11)),
                obs(2, 2.0, det(7, location=geo("loc_shelf_2")), det(11)), gone(3, 3.0, 9, decided=4.0),
                *told(1, 2.0, (11, anchor("unknown", "on the floor"))))
        a, b = spatial(*msgs), spatial(*msgs)
        self.assertEqual(a.report.to_dict(), b.report.to_dict())
        self.assertEqual(a.graph.to_dict(), b.graph.to_dict())
        self.assertEqual(spatial_facts(a.graph), spatial_facts(b.graph))

    def test_same_result_under_any_hash_seed(self):
        stream = [obs(1, 1.0, det(7, location=geo("loc_table_1")), det(9, location=geo("loc_table_1")), det(11)),
                  obs(2, 2.0, det(7), det(11, location=geo("loc_shelf_2")))]
        outs = set()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "messages.jsonl"
            path.write_text("".join(json.dumps(m) + "\n" for m in stream), encoding="utf-8")
            for seed in ("0", "1", "4242"):
                env = dict(os.environ, PYTHONHASHSEED=seed, PYTHONDONTWRITEBYTECODE="1")
                code = ("import sys, json; sys.path.insert(0, sys.argv[1]); "
                        "from memory.ingest import ingest_file; from memory.spatial import *; "
                        "r = build_spatial_memory(ingest_file(sys.argv[2])); "
                        "print(json.dumps([r.report.to_dict(), [str(f) for f in spatial_facts(r.graph)]], "
                        "default=str))")
                p = subprocess.run([sys.executable, "-c", code, str(ROOT), str(path)], capture_output=True, text=True,
                                   timeout=120, env=env)
                self.assertEqual(p.returncode, 0, p.stderr)
                outs.add(p.stdout)
        self.assertEqual(len(outs), 1)


# ------------------------------------------------------------------ command line and isolation
class CommandLineTests(Base):
    def run_cli(self, msgs, *flags):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "messages.jsonl"
            path.write_text("".join(json.dumps(m) + "\n" for m in msgs), encoding="utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = main([str(path), *flags])
        return code, buf.getvalue()

    def test_summary_and_relations(self):
        table = geo("loc_table_1")
        code, out = self.run_cli([obs(1, 1.0, det(7, location=table), det(9, location=table))], "--relations")
        self.assertEqual(code, 0)
        summary = json.loads(out[:out.index("\nPLACE")])
        self.assertEqual(summary["spatial"]["relations"], {"co_visible": 1, "same_place": 1})
        self.assertIn(f"PLACE {PlaceKey(SID, 'loc_table_1')}", out)
        self.assertIn("same_place", out)

    def test_usage(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(main([]), 2)
            self.assertEqual(main(["a", "b"]), 2)
        self.assertIn("usage", err.getvalue())

    def test_no_forbidden_imports_and_no_files_created(self):
        code = ("import sys; sys.path.insert(0, sys.argv[1]); import memory.spatial; "
                "bad = [x for x in ('torch', 'ultralytics', 'sqlite3', '_sqlite3', 'graph_memory', 'memory_db', "
                "'recall', 'perception') if x in sys.modules]; print(','.join(bad))")
        before = {p.name for p in ROOT.iterdir()}
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
            out = subprocess.run([sys.executable, "-c", code, str(ROOT)], cwd=tmp, env=env, capture_output=True,
                                 text=True, timeout=60)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertEqual(out.stdout.strip(), "")
            self.assertEqual(os.listdir(tmp), [])
        self.assertEqual({p.name for p in ROOT.iterdir()}, before)


# ------------------------------------------------------------------ the real handoff (read-only)
@unittest.skipUnless(B.HANDOFF.exists(), "private handoff folder not present")
class HandoffSpatialTests(Base):
    SHA = "39cc6d2e4af328bd9c6b1c1c889d66295e7fba8dc4afbf9510c8f4546b42e341"

    def test_what_the_real_handoff_supports(self):
        self.assertEqual(B._sha256(B.HANDOFF), self.SHA)
        out = build_spatial_memory(ingest_file(B.HANDOFF))
        self.assertEqual(B._sha256(B.HANDOFF), self.SHA)  # read-only
        g, r = out.graph, out.report
        s = r.summary()
        # every location in this handoff is 'unknown' or a free-text VLM description: no anchor at all
        self.assertEqual(s["places"], 0)
        self.assertEqual(s["relations"], {"co_visible": 15, "same_place": 0})
        self.assertEqual(s["co_visible_frames"], 315)
        self.assertEqual(s["location_evidence"], {"event_from:unknown": 5, "event_to:unknown": 23,
                                                  "sighting:described": 6, "sighting:unknown": 399})
        self.assertEqual((s["conflicts"], s["anchor_changes"]), (0, 0))
        self.assertEqual(s["issue_codes"], {"relation_with_ambiguous_identity": 3})
        self.assertEqual((r.ok, r.complete), (True, True))
        facts = spatial_facts(g)
        self.assertEqual(sorted({f.predicate for f in facts}), ["co_visible_with", "described_location"])
        described = [f for f in facts if f.predicate == "described_location"]
        self.assertEqual(len(described), 6)
        self.assertTrue(all(f.object is None and f.text and f.basis == "vlm_text" for f in described))
        self.assertEqual([e for e in g.edges() if e.type in ("AT_PLACE", "EVENT_FROM_PLACE", "EVENT_TO_PLACE")], [])
        self.assertTrue(all(math.isfinite(x.first_t) for x in r.relations))
        self.check(out)


if __name__ == "__main__":
    unittest.main()
