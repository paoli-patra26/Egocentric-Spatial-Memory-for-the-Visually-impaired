"""Stage 3 tests: retrieval over the memory graph (memory/retrieval.py).

Synthetic messages in Person A's V1 format (builders shared with test_build_graph), edge cases for
ambiguity, absence, sessions, time bases, camera gaps, identity and locations, plus a read-only regression
run on the real handoff when that private folder is present. No database is opened or created.

Run from the repository root:
    .venv\\Scripts\\python.exe -m unittest discover -s memory/tests -v
"""
import contextlib
import io
import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import test_build_graph as B  # noqa: E402  (message builders; imported as a module so its tests are not re-run)
from memory.build_graph import build_graph  # noqa: E402
from memory.graph import MemoryGraph  # noqa: E402
from memory.ingest import ingest_file, ingest_lines  # noqa: E402
from memory.objects import build_memory  # noqa: E402
from memory.spatial import build_spatial_memory  # noqa: E402
from memory.retrieval import (  # noqa: E402
    EVIDENCE_PROVENANCES, FLAG_CODES, INTENTS, STATUSES, RetrievalError, RetrievalQuery, Retriever, main,
    parse_question,
)

SID, SID2 = B.SID, B.SID2
det, obs, vobj, vlm, event, appeared, gone, scene, status, error = (B.det, B.obs, B.vobj, B.vlm, B.event,
                                                                    B.appeared, B.gone, B.scene, B.status, B.error)
resent, times = B.resent, B.times


def retriever(*msgs):
    res = ingest_lines(json.dumps(m) for m in msgs)
    assert not res.rejected, res.rejected
    return Retriever.from_memory(build_memory(res))


def ok(cls, track, n, **extra):
    return det(track, cls, object_id=n, **extra)


def anchor(location_id, text="on the table", relation="ON"):
    return {"location_id": location_id, "relation": relation, "basis": "vlm_text", "text": text}


def keys(res):
    return [o.object_key for o in res.objects]


def k(track, inst=1, sid=SID):
    return f"obj:{sid}:{track}#{inst}"


# a small office scene: two books (one purple), a bottle that disappears, a laptop seen once
def scene_msgs():
    return [
        obs(1, 1.0, det(1, "book"), det(2, "bottle")),
        obs(2, 2.0, det(1, "book"), det(2, "bottle"), det(3, "book")),
        scene(1, 2.0),
        vlm(3, 2.0, "ev-000001", vobj(3, "book", text="on the wooden table", description="a purple book")),
        obs(4, 3.0, det(1, "book"), det(3, "book")),
        gone(2, 2.0, 2, decided=6.0, vlm_requested=True),
        vlm(5, 2.0, "ev-000002", vobj(2, "bottle", text="on the grey shelf", description="a black bottle")),
        obs(6, 9.0, det(4, "laptop")),
    ]


class Base(unittest.TestCase):
    def check(self, res):
        """Invariants of every retrieval result."""
        self.assertIn(res.status, STATUSES)
        self.assertIn(res.query.intent, INTENTS)
        for code in res.flag_codes():
            self.assertIn(code, FLAG_CODES)
        for r in res.evidence():
            self.assertIn(r.provenance, EVIDENCE_PROVENANCES)
            self.assertIn(r.session_id, res.sessions)
            self.assertEqual(r.time_basis, res.time_bases[r.session_id])
            if r.kind != "status":
                self.assertTrue(r.msg_id, r)
        for o in res.objects:
            self.assertIn(o.session_id, res.sessions)
            self.assertIn(o.object_key, res.subgraph_nodes)
            for r in o.evidence:  # never evidence from after the time evaluated
                if o.at is not None:
                    self.assertLessEqual(r.t, o.at)
        for typ, a, b in res.subgraph_edges:
            self.assertIn(a, res.subgraph_nodes)
            self.assertIn(b, res.subgraph_nodes)
        json.dumps(res.to_dict())  # plain data
        self.assertEqual(res.to_dict(), res.to_dict())
        self.assertTrue(res.context_lines()[0].startswith("status: "))
        return res


# ------------------------------------------------------------------ parser
class ParserTests(unittest.TestCase):
    def test_intents(self):
        cases = {
            "where is my book?": "where_is",
            "Where are my keys": "where_is",
            "when did I last see the bottle": "last_seen",
            "have you seen my phone?": "last_seen",
            "when did you first see the laptop": "first_seen",
            "what happened to the bottle?": "object_history",
            "did the cup move?": "movement",
            "what is on the table?": "objects_at_location",
            "what was visible at 12 seconds": "visible_at",
            "how many books have you seen": "list_objects",
            "what objects have you seen": "list_objects",
            "what disappeared?": "events",
            "what happened between 2 and 5 seconds?": "events",
            "is the bottle still there": "where_is",
            "tell me a joke": "unsupported",
        }
        for text, intent in cases.items():
            self.assertEqual(parse_question(text).intent, intent, text)

    def test_classes_synonyms_plurals_and_whole_words(self):
        q = parse_question("where are my keys and my mobile phone?")
        self.assertEqual(q.classes, ("cell phone", "keys"))
        self.assertEqual(parse_question("where is the water bottle").classes, ("bottle",))
        self.assertEqual(parse_question("where is my trash can").classes, ("dustbin",))
        self.assertEqual(parse_question("where is my notebook").classes, ("notebook",))  # not 'book'
        self.assertEqual(parse_question("how many books").classes, ("book",))
        self.assertEqual(parse_question("where is my mug").classes, ("cup",))
        self.assertEqual(parse_question("where is my stapler", known_classes=["stapler"]).classes, ("stapler",))

    def test_unknown_noun_and_attributes(self):
        q = parse_question("where is my umbrella?")
        self.assertEqual((q.classes, q.unknown_terms), ((), ("umbrella",)))
        q = parse_question("where is the purple book?")
        self.assertEqual((q.classes, q.attributes), (("book",), ("purple",)))

    def test_times(self):
        q = parse_question("what was visible at 12.5 seconds")
        self.assertEqual((q.at, q.time_unit), (12.5, "s"))
        q = parse_question("what happened between 2 and 5 s")
        self.assertEqual((q.start, q.end), (2.0, 5.0))
        q = parse_question("what happened between 5 and 2 seconds")
        self.assertEqual((q.start, q.end), (2.0, 5.0))
        self.assertEqual(parse_question("what appeared in the first 1 minute").end, 60.0)
        self.assertEqual(parse_question("what appeared in the last 10 seconds").last_s, 10.0)
        self.assertEqual(parse_question("what disappeared after 3 seconds").start, 3.0)
        self.assertEqual(parse_question("what disappeared before 3 seconds").end, 3.0)
        q = parse_question("what happened at 11 seconds")
        self.assertEqual((q.at, q.event_at_tolerance), (11.0, 1.0))
        self.assertTrue(parse_question("is the cup still there").at_is_now)
        self.assertIsNone(parse_question("where is my cup").time_unit)

    def test_location_question(self):
        q = parse_question("what is on the wooden table?")
        self.assertEqual((q.intent, q.relation, q.location_terms), ("objects_at_location", "ON", ("table",)))
        q = parse_question("what is under the desk")
        self.assertEqual((q.relation, q.location_terms), ("UNDER", ("desk",)))
        self.assertEqual(parse_question("what is next to the laptop").relation, "NEAR")

    def test_event_types(self):
        self.assertEqual(parse_question("what disappeared?").event_types, ("object_disappeared",))
        self.assertEqual(parse_question("what appeared").event_types, ("object_appeared",))
        self.assertEqual(parse_question("did the scene change").event_types, ("scene_change",))

    def test_bad_input(self):
        for bad in ("", "   ", None, 3):
            with self.assertRaises(RetrievalError):
                parse_question(bad)

    def test_query_validation(self):
        with self.assertRaises(RetrievalError):
            RetrievalQuery("guess")
        with self.assertRaises(RetrievalError):
            RetrievalQuery("events", event_types=("object_teleported",))
        with self.assertRaises(RetrievalError):
            RetrievalQuery("where_is", classes="book")
        with self.assertRaises(RetrievalError):
            RetrievalQuery("where_is", relation="ABOVE")
        with self.assertRaises(RetrievalError):
            RetrievalQuery("where_is", max_candidates=0)
        with self.assertRaises(RetrievalError):
            RetrievalQuery("where_is", time_unit="ms")

    def test_deterministic(self):
        self.assertEqual(parse_question("where is the purple book at 3 seconds"),
                         parse_question("where is the purple book at 3 seconds"))


# ------------------------------------------------------------------ object lookup
class ObjectLookupTests(Base):
    def setUp(self):
        self.r = retriever(*scene_msgs())

    def test_single_match_found_with_evidence(self):
        res = self.check(self.r.ask("where is my laptop?"))
        self.assertEqual((res.status, keys(res)), ("found", [k(4)]))
        o = res.objects[0]
        self.assertEqual((o.label, o.first_seen, o.last_seen, o.presence, o.at), ("laptop", 9.0, 9.0, "visible", 9.0))
        self.assertEqual(o.location.status, "unknown")
        self.assertIn("location_unknown", res.flag_codes())
        self.assertIn("as_of_session_end", res.flag_codes())
        self.assertIn("visible_means_latest_frame", res.flag_codes())
        det_ref = [r for r in o.evidence if r.kind == "detection"][0]
        self.assertEqual((det_ref.msg_id, det_ref.t, det_ref.time_basis, det_ref.provenance, det_ref.frame_id,
                          det_ref.source_component, det_ref.source_model),
                         ("obs-000006", 9.0, "video_t_s", "observed", 270, "tracker", "yolo_world_ego.pt"))
        self.assertEqual(det_ref.t_sent_wall, B.WALL)

    def test_multiple_matches_are_ambiguous_never_picked(self):
        res = self.check(self.r.ask("where is the book?"))
        self.assertEqual(res.status, "ambiguous")
        self.assertEqual(sorted(res.references[0].best), sorted([k(1), k(3)]))
        self.assertEqual(sorted(o.rank for o in res.objects), [0, 0])
        self.assertIn("ambiguous_reference", res.flag_codes())

    def test_attribute_from_vlm_text_disambiguates(self):
        res = self.check(self.r.ask("where is the purple book?"))
        self.assertEqual((res.status, res.references[0].best), ("found", (k(3),)))
        best = [o for o in res.objects if o.rank == 0][0]
        self.assertIn("vlm_description:purple", best.match)
        self.assertIn("matched_on_vlm_description", res.flag_codes())
        self.assertEqual(len(res.objects), 2)  # the other book stays listed as a weaker candidate
        self.assertEqual(best.location.status, "vlm_text_only")
        self.assertEqual(best.location.text, "on the wooden table")
        self.assertTrue(best.location.stale)  # detected again at 3.0 after the 2.0 claim
        self.assertIn("location_claim_stale", [f.code for f in best.flags])

    def test_unmatched_attribute_is_ignored_and_flagged(self):
        res = self.check(self.r.ask("where is the green laptop?"))
        self.assertEqual(res.status, "found")
        self.assertIn("attribute_not_matched", res.flag_codes())

    def test_missing_object_absence_is_not_proof(self):
        res = self.check(self.r.ask("where are my keys?"))
        self.assertEqual((res.status, res.objects), ("not_found", ()))
        self.assertIn("absence_not_proof", res.flag_codes())
        self.assertIn("term_not_in_memory", res.flag_codes())
        res = self.check(self.r.ask("where is my umbrella?"))
        self.assertEqual((res.status, res.references[0].cls), ("not_found", None))

    def test_partial_when_one_of_two_references_is_missing(self):
        res = self.check(self.r.ask("where are my laptop and my keys?"))
        self.assertEqual(res.status, "partial")
        self.assertEqual([(x.cls, x.status) for x in res.references], [("laptop", "found"), ("keys", "not_found")])

    def test_reported_disappearance_is_not_removal(self):
        res = self.check(self.r.ask("where is the bottle?"))
        o = res.objects[0]
        self.assertEqual((o.presence, o.disappearance["event"], o.disappearance["decided_at"]),
                         ("reported_disappeared", "ev-000002", 6.0))
        self.assertIn("reported_disappeared", res.flag_codes())
        self.assertEqual(o.location.text, "on the grey shelf")  # last claim, kept as a claim

    def test_last_and_first_seen(self):
        res = self.check(self.r.ask("when did I last see the purple book"))
        best = [o for o in res.objects if o.rank == 0][0]
        self.assertEqual((best.object_key, best.last_seen, best.first_seen), (k(3), 3.0, 2.0))
        res = self.check(self.r.retrieve(RetrievalQuery("last_seen", classes=("book",), at=1.5)))
        self.assertEqual((res.status, keys(res)), ("found", [k(1)]))  # book 3 first seen at 2.0: left out
        self.assertEqual(res.objects[0].last_seen, 1.0)
        self.assertIn("not_yet_seen_at_time", res.flag_codes())

    def test_where_at_a_past_time_uses_only_evidence_up_to_then(self):
        res = self.check(self.r.retrieve(RetrievalQuery("where_is", classes=("bottle",), at=1.5)))
        o = res.objects[0]
        self.assertEqual((o.presence, o.last_seen, o.location.status), ("visible", 1.0, "unknown"))
        self.assertFalse(any(r.t > 1.5 for r in o.evidence))

    def test_history(self):
        res = self.check(self.r.ask("what happened to the bottle?"))
        o = res.objects[0]
        kinds = [h.kind for h in o.history]
        self.assertIn("detected_first", kinds)
        self.assertIn("vlm_sighting", kinds)
        self.assertIn("event", kinds)
        self.assertEqual([h.t for h in o.history], sorted(h.t for h in o.history))
        res2 = self.check(self.r.history(k(2)))
        self.assertEqual(res2.objects[0].history, o.history)

    def test_history_by_unknown_object_key(self):
        res = self.check(self.r.history("obj:nope:1#1"))
        self.assertEqual(res.status, "invalid_query")
        self.assertIn("unknown_object", res.flag_codes())

    def test_conflicting_class_and_identity_ambiguity(self):
        r = retriever(obs(1, 1.0, det(5, "notebook")), obs(2, 2.0, det(5, "book")), obs(3, 3.0, det(5, "book")))
        res = self.check(r.ask("where is the notebook?"))
        self.assertEqual((res.status, res.objects[0].match), ("found", ("class_history",)))
        self.assertIn("conflicting_class", res.flag_codes())
        self.assertIn("identity_ambiguous", res.flag_codes())
        self.assertTrue(res.objects[0].identity_ambiguous)
        res = self.check(r.ask("where is the book?"))
        self.assertEqual(res.objects[0].match, ("label",))

    def test_vlm_class_only_match_ranks_below_label(self):
        r = retriever(obs(1, 1.0, det(1, "cup"), det(2, "bottle")), scene(1, 1.0),
                      vlm(2, 1.0, "ev-000001", vobj(2, "cup", text="on the desk")))
        res = self.check(r.ask("where is the cup?"))
        self.assertEqual(res.references[0].best, (k(1),))
        self.assertEqual([(o.object_key, o.match[0]) for o in res.objects], [(k(1), "label"), (k(2), "vlm_class")])
        self.assertIn("conflicting_class", [f.code for f in res.objects[1].flags])

    def test_possibly_same_as_reported_not_merged(self):
        r = retriever(obs(1, 1.0, det(7, "cup")), gone(1, 1.0, 7, decided=3.0), obs(2, 5.0, det(7, "cup")))
        res = self.check(r.ask("where is the cup?"))
        self.assertEqual(res.status, "ambiguous")  # two objects; never merged by retrieval
        self.assertEqual(sorted(keys(res)), [k(7), k(7, 2)])
        self.assertIn("possibly_same_as", res.flag_codes())
        newest = [o for o in res.objects if o.object_key == k(7, 2)][0]
        self.assertEqual(newest.possibly_same_as, (k(7),))

    def test_merged_object_is_one_match(self):
        r = retriever(obs(1, 1.0, ok("cup", 7, "cup-1")), gone(1, 1.0, 7, decided=2.0),
                      obs(2, 5.0, ok("cup", 12, "cup-1")))
        res = self.check(r.ask("where is my cup?"))
        self.assertEqual((res.status, keys(res)), ("found", [k(7)]))
        o = res.objects[0]
        self.assertEqual((o.members, o.track_ids, o.basis, o.presence),
                         ((str(B.tk(7)), str(B.tk(12))), (7, 12), "perception_object_id", "visible"))

    def test_known_anchor_and_conflicting_anchors(self):
        r = retriever(obs(1, 1.0, det(1, "cup", location=anchor("loc_table_1"))),
                      obs(2, 2.0, det(1, "cup", location=anchor("loc_shelf_1", "on the shelf"))))
        res = self.check(r.ask("where is my cup?"))
        loc = res.objects[0].location
        self.assertEqual((loc.status, loc.location_id, loc.relation, len(loc.claims)),
                         ("known_anchor", "loc_shelf_1", "ON", 2))
        self.assertIn("conflicting_location_claims", res.flag_codes())
        self.assertFalse(loc.stale)

    def test_max_candidates(self):
        r = retriever(obs(1, 1.0, *[det(i, "cup") for i in range(1, 6)]))
        res = self.check(r.retrieve(RetrievalQuery("where_is", classes=("cup",), max_candidates=2)))
        self.assertEqual(len(res.objects), 2)
        self.assertIn("candidates_truncated", res.flag_codes())
        self.assertEqual(len(res.references[0].candidates), 5)


# ------------------------------------------------------------------ time, gaps, sessions
class TimeAndSessionTests(Base):
    def test_camera_gap_never_means_moved_or_gone(self):
        r = retriever(obs(1, 1.0, det(1, "cup")), status(1, 2.0, "disconnected"), status(2, 6.0, "ok"),
                      obs(2, 7.0, det(2, "book")))
        res = self.check(r.retrieve(RetrievalQuery("where_is", classes=("cup",), at=4.0)))
        o = res.objects[0]
        self.assertEqual(o.presence, "unobserved_camera_gap")
        self.assertTrue(o.in_camera_gap and o.camera_gap_since_last_seen)
        self.assertIn("in_camera_gap", res.flag_codes())
        res = self.check(r.ask("did the cup move?"))
        self.assertIn("no_movement_evidence", res.flag_codes())
        self.assertEqual(res.events, ())
        res = self.check(r.ask("where is the cup now?"))
        self.assertEqual(res.objects[0].presence, "unobserved")  # not 'gone', not 'moved'
        self.assertIn("camera_gap_since_last_seen", res.flag_codes())

    def test_time_after_session_end_is_clamped_and_flagged(self):
        r = retriever(obs(1, 1.0, det(1, "cup")), obs(2, 2.0, det(1, "cup")))
        res = self.check(r.retrieve(RetrievalQuery("where_is", classes=("cup",), at=500.0)))
        self.assertEqual(res.objects[0].at, 2.0)
        self.assertIn("at_after_session_end", res.flag_codes())

    def test_invalid_times(self):
        r = retriever(obs(1, 1.0, det(1, "cup")))
        for bad in (-1, float("nan"), float("inf"), True, "3"):
            res = self.check(r.retrieve(RetrievalQuery("where_is", classes=("cup",), at=bad)))
            self.assertEqual(res.status, "invalid_query", bad)
            self.assertIn("invalid_time", res.flag_codes())
        res = self.check(r.retrieve(RetrievalQuery("events", start=5.0, end=2.0)))
        self.assertEqual(res.status, "invalid_query")

    def test_mono_session_never_converts_seconds(self):
        msgs = [times(obs(1, 0, det(1, "cup")), t_capture_mono_ns=1_000_000_000),
                times(obs(2, 0, det(1, "cup")), t_capture_mono_ns=2_000_000_000)]
        r = retriever(*msgs)
        res = self.check(r.ask("where was the cup at 1 second?"))
        self.assertEqual(res.status, "unsupported")
        self.assertIn("time_reference_unsupported", res.flag_codes())
        res = self.check(r.retrieve(RetrievalQuery("where_is", classes=("cup",), at=1_500_000_000)))
        self.assertEqual((res.status, res.objects[0].last_seen, res.time_bases[SID]),
                         ("found", 1_000_000_000, "t_capture_mono_ns"))
        self.assertIsInstance(res.objects[0].last_seen, int)
        res = self.check(r.retrieve(RetrievalQuery("where_is", classes=("cup",), at=1.5)))
        self.assertEqual(res.status, "invalid_query")  # a float is not a mono-ns time
        res = self.check(r.ask("where is the cup?"))  # no time given: fine in any basis
        self.assertEqual(res.status, "found")

    def test_sessions_kept_apart(self):
        r = retriever(obs(1, 1.0, det(1, "cup")), obs(1, 50.0, det(1, "cup"), sid=SID2))
        res = self.check(r.ask("where is my cup?"))
        self.assertEqual(res.status, "ambiguous")
        self.assertEqual(sorted(keys(res)), sorted([k(1), k(1, sid=SID2)]))
        self.assertIn("multiple_sessions", res.flag_codes())
        res = self.check(r.ask("where is my cup?", session_id=SID2))
        self.assertEqual((res.status, keys(res), res.sessions), ("found", [k(1, sid=SID2)], (SID2,)))
        self.assertTrue(all(n.startswith(("obj:" + SID2, "trk:" + SID2, "sig:" + SID2, "ses:" + SID2))
                            for n in res.subgraph_nodes))

    def test_unknown_session(self):
        r = retriever(obs(1, 1.0, det(1, "cup")))
        res = self.check(r.ask("where is my cup?", session_id="nope"))
        self.assertEqual(res.status, "invalid_query")
        self.assertIn("unknown_session", res.flag_codes())

    def test_capture_time_order_not_arrival_order(self):
        # the VLM answer arrives last but describes the frame at 1.0; it cannot become the latest evidence
        r = retriever(obs(1, 1.0, det(1, "cup")), scene(1, 1.0), obs(2, 5.0, det(1, "cup")),
                      vlm(3, 1.0, "ev-000001", vobj(1, "cup", text="on the shelf")))
        res = self.check(r.ask("where is the cup?"))
        o = res.objects[0]
        self.assertEqual((o.last_seen, o.location.t, o.location.stale), (5.0, 1.0, True))
        self.assertEqual([x.t for x in o.evidence], sorted(x.t for x in o.evidence))


# ------------------------------------------------------------------ events
class EventTests(Base):
    def setUp(self):
        self.r = retriever(*scene_msgs())

    def test_events_with_vlm_answers(self):
        res = self.check(self.r.ask("what disappeared?"))
        self.assertEqual([e.event.msg_id for e in res.events], ["ev-000002"])
        e = res.events[0]
        self.assertEqual((e.objects, e.event.detail["decided_at"]), ((k(2),), 6.0))
        self.assertEqual([a.kind for a in e.vlm_answers], ["vlm_answer", "vlm_sighting"])
        self.assertEqual(e.vlm_answers[0].image_uri, "frames/f000005.jpg")
        self.assertIn("reported_disappeared", [f.code for f in e.flags])

    def test_events_by_object_and_window(self):
        res = self.check(self.r.events(classes=("bottle",)))
        self.assertEqual([e.event_type for e in res.events], ["object_disappeared"])
        res = self.check(self.r.events(start=0.0, end=1.5))
        self.assertEqual((res.status, res.events), ("not_found", ()))
        res = self.check(self.r.ask("what happened at 2 seconds"))
        self.assertEqual(sorted(e.event_type for e in res.events), ["object_disappeared", "scene_change"])
        self.assertIn("time_tolerance_applied", res.flag_codes())

    def test_unanswered_and_failed_vlm_requests(self):
        msgs = [obs(1, 1.0, det(1, "cup")), scene(1, 1.0), scene(2, 2.0), error(1, 2.0, "VLM_TIMEOUT",
                                                                               related="ev-000002")]
        res = ingest_lines(json.dumps(m) for m in msgs)
        r = Retriever.from_memory(build_memory(res))
        out = self.check(r.ask("did the scene change?"))
        flags = {e.event.msg_id: [f.code for f in e.flags] for e in out.events}
        self.assertIn("vlm_unanswered", flags["ev-000001"])
        self.assertIn("vlm_failed", flags["ev-000002"])

    def test_empty_vlm_answer(self):
        r = retriever(obs(1, 1.0, det(1, "cup")), scene(1, 1.0), vlm(2, 1.0, "ev-000001"))
        res = self.check(r.ask("what happened?"))
        self.assertIn("empty_vlm_answer", res.flag_codes())

    def test_duplicate_events_folded(self):
        g = gone(1, 1.0, 1, decided=3.0)
        r = retriever(obs(1, 1.0, det(1, "cup")), g, resent(g, 9))
        res = self.check(r.ask("what disappeared?"))
        self.assertEqual([e.event.msg_id for e in res.events], ["ev-000001"])
        self.assertIn("duplicate_reports_folded", res.flag_codes())
        res = self.check(r.retrieve(RetrievalQuery("events", include_duplicates=True)))
        self.assertEqual([(e.event.msg_id, e.duplicate_of) for e in res.events],
                         [("ev-000001", None), ("ev-000009", f"evt:{SID}:ev-000001")])

    def test_object_moved_event_is_movement_evidence(self):
        mv = event(5, 3.0, "object_moved", "track:1")
        r = retriever(obs(1, 1.0, det(1, "cup")), obs(2, 3.0, det(1, "cup")), mv)
        res = self.check(r.ask("did the cup move?"))
        self.assertEqual([e.event_type for e in res.events], ["object_moved"])
        self.assertNotIn("no_movement_evidence", res.flag_codes())


# ------------------------------------------------------------------ time-wide and spatial views
class ViewTests(Base):
    def setUp(self):
        self.r = retriever(*scene_msgs())

    def test_visible_at(self):
        res = self.check(self.r.ask("what was visible at 2.5 seconds?"))
        self.assertEqual(sorted(keys(res)), [k(1), k(3)])  # the bottle was reported gone at 2.0
        self.assertIn("latest_frame", res.flag_codes())
        res = self.check(self.r.visible_at(1.0))
        self.assertEqual(sorted(keys(res)), [k(1), k(2)])
        res = self.check(self.r.retrieve(RetrievalQuery("visible_at")))
        self.assertEqual(res.status, "unsupported")
        self.assertIn("time_required", res.flag_codes())

    def test_list_and_count(self):
        res = self.check(self.r.ask("how many books have you seen?"))
        self.assertEqual((res.status, res.count), ("found", 2))
        self.assertIn("count_is_memory_objects", res.flag_codes())
        self.assertNotIn("ambiguous_reference", res.flag_codes())
        res = self.check(self.r.ask("what objects have you seen?"))
        self.assertEqual(res.count, 4)
        res = self.check(self.r.ask("what objects have you seen after 5 seconds"))
        self.assertEqual(keys(res), [k(4)])

    def test_objects_at_location_from_claims_only(self):
        res = self.check(self.r.ask("what is on the table?"))
        self.assertEqual((res.status, [h.object_key for h in res.locations]), ("found", [k(3)]))
        h = res.locations[0]
        self.assertEqual((h.relation_match, h.latest_claim, h.claim.msg_id, h.claim.provenance),
                         (True, True, "obs-000003", "vlm_interpreted"))
        self.assertIn("location_vlm_text_only", res.flag_codes())
        res = self.check(self.r.ask("what is under the table?"))
        self.assertEqual(res.status, "partial")
        self.assertIn("relation_mismatch", res.flag_codes())
        res = self.check(self.r.ask("what is on the sofa?"))
        self.assertEqual(res.status, "not_found")
        self.assertIn("absence_not_proof", res.flag_codes())

    def test_unsupported_question(self):
        res = self.check(self.r.ask("tell me a joke"))
        self.assertEqual(res.status, "unsupported")
        self.assertIn("unsupported_question", res.flag_codes())


# ------------------------------------------------------------------ safety and API
class ApiTests(Base):
    def test_read_only(self):
        mem = build_memory(ingest_lines(json.dumps(m) for m in scene_msgs()))
        before = mem.graph.to_dict()
        r = Retriever.from_memory(mem)
        for q in ("where is the book", "what disappeared", "what was visible at 2 seconds", "what is on the table",
                  "what happened to the bottle", "how many books"):
            r.ask(q)
        self.assertEqual(mem.graph.to_dict(), before)

    def test_needs_object_layer(self):
        res = ingest_lines(json.dumps(m) for m in scene_msgs())
        with self.assertRaises(RetrievalError):
            Retriever(build_graph(res).graph)
        with self.assertRaises(RetrievalError):
            Retriever("graph")
        with self.assertRaises(RetrievalError):
            Retriever.from_memory(build_graph(res))
        with self.assertRaises(RetrievalError):
            Retriever(MemoryGraph()).retrieve("where")

    def test_empty_graph(self):
        res = self.check(Retriever(MemoryGraph()).ask("where is my cup"))
        self.assertEqual(res.status, "not_found")

    def test_deterministic_output(self):
        # two independent builds of the same input give identical results (the builder's own tie rules
        # decide arrival-order questions; retrieval adds no order of its own)
        for q in ("where is the book", "what disappeared", "how many books", "what is on the table"):
            self.assertEqual(retriever(*scene_msgs()).ask(q).to_dict(), retriever(*scene_msgs()).ask(q).to_dict())

    def test_build_incomplete_is_flagged(self):
        r = retriever(obs(1, 1.0, det(None, "cup", object_id="cup-9")), obs(2, 2.0, det(1, "book")))
        res = self.check(r.ask("where is the book"))
        self.assertIn("build_incomplete", res.flag_codes())

    def test_context_lines_cite_messages(self):
        res = retriever(*scene_msgs()).ask("where is the bottle?")
        lines = res.context_lines()
        self.assertTrue(any("obs-000001" in x and "video_t_s=1.0" in x and "observed" in x for x in lines))
        self.assertTrue(any("ev-000002" in x and "perception_event" in x for x in lines))

    def test_cli(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "messages.jsonl"
            p.write_text("\n".join(json.dumps(m) for m in scene_msgs()), encoding="utf-8")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(main([str(p), "where is my laptop?"]), 0)
            self.assertEqual(json.loads(out.getvalue())["status"], "found")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(main([str(p), "where is my laptop?", "--context"]), 0)
            self.assertTrue(out.getvalue().startswith("status: found"))
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main([str(p)]), 2)


# ------------------------------------------------------------------ Stage 2.4 integration
def spatial_retriever(*msgs):
    res = ingest_lines(json.dumps(m) for m in msgs)
    assert not res.rejected, res.rejected
    sp = build_spatial_memory(res)
    assert sp.report.applied, sp.report.issues
    return Retriever.from_memory(sp)


class SpatialIntegrationTests(Base):
    def check(self, res):
        super().check(res)
        r = self.r if hasattr(self, "r") else None
        if r is not None:  # every subgraph node really exists in the graph
            names = {str(n.key) for n in r.graph.nodes()}
            self.assertTrue(set(res.subgraph_nodes) <= names, set(res.subgraph_nodes) - names)
        for o in res.objects:
            for rel in o.relations:
                self.assertLessEqual(rel.last_t, o.at)
                self.assertTrue(rel.evidence)
                for x in rel.evidence:
                    self.assertLessEqual(x.t, o.at)
        return res

    def test_co_visible_relation_with_evidence_and_caveat(self):
        self.r = spatial_retriever(obs(1, 1.0, det(1, "laptop"), det(2, "cup")),
                                   obs(2, 2.0, det(1, "laptop"), det(2, "cup")),
                                   obs(3, 3.0, det(1, "laptop"), det(2, "cup")))
        res = self.check(self.r.ask("where is the laptop?"))
        rel = res.objects[0].relations
        self.assertEqual([(x.relation, x.status, x.other_object, x.other_label, x.support, x.first_t, x.last_t)
                          for x in rel], [("co_visible", "observed", k(2), "cup", 3, 1.0, 3.0)])
        self.assertEqual([(x.msg_id, x.t) for x in rel[0].evidence],
                         [("obs-000001", 1.0), ("obs-000001", 1.0), ("obs-000003", 3.0), ("obs-000003", 3.0)])
        self.assertIn("co_visible_not_proximity", res.flag_codes())
        self.assertIn(rel[0].node, res.subgraph_nodes)
        # limited to evidence at or before the time asked
        res = self.check(self.r.retrieve(RetrievalQuery("where_is", classes=("laptop",), at=2.0)))
        x = res.objects[0].relations[0]
        self.assertEqual((x.support, x.support_total, x.last_t), (2, 3, 2.0))
        res = self.check(self.r.retrieve(RetrievalQuery("where_is", classes=("laptop",), at=1.0)))
        self.assertEqual(res.objects[0].relations[0].support, 1)

    def test_same_place_inferred(self):
        self.r = spatial_retriever(obs(1, 1.0, det(1, "cup", location=anchor("loc_table_1")),
                                       det(2, "book", location=anchor("loc_table_1"))))
        res = self.check(self.r.ask("where is my cup?"))
        o = res.objects[0]
        self.assertEqual((o.location.status, o.location.location_id, o.location.spatial_status),
                         ("known_anchor", "loc_table_1", "latest"))
        same = [x for x in o.relations if x.relation == "same_place"]
        self.assertEqual([(x.status, x.place, x.other_object, x.support) for x in same],
                         [("inferred", "loc_table_1", k(2), 2)])
        self.assertEqual(sorted(x.kind for x in same[0].evidence), ["location_claim", "location_claim"])
        self.assertIn("same_place_inferred", res.flag_codes())
        self.assertIn(f"plc:{SID}:loc_table_1", res.subgraph_nodes)
        self.assertIsNotNone(o.location.latest_anchored)
        self.assertEqual(o.location.latest_anchored.msg_id, "obs-000001")

    def test_same_place_needs_both_claims_by_the_time_asked(self):
        self.r = spatial_retriever(obs(1, 1.0, det(1, "cup", location=anchor("loc_table_1"))),
                                   obs(2, 3.0, det(2, "book", location=anchor("loc_table_1"))))
        res = self.check(self.r.retrieve(RetrievalQuery("where_is", classes=("cup",))))
        self.assertEqual([(x.relation, x.first_t, x.last_t) for x in res.objects[0].relations],
                         [("same_place", 1.0, 3.0)])
        res = self.check(self.r.retrieve(RetrievalQuery("where_is", classes=("cup",), at=2.0)))
        self.assertEqual(res.objects[0].relations, ())  # the book's claim did not exist yet

    def test_stale_location_after_reported_disappearance(self):
        self.r = spatial_retriever(obs(1, 1.0, det(1, "cup", location=anchor("loc_table_1"))),
                                   gone(1, 1.0, 1, decided=4.0), obs(2, 6.0, det(2, "book")))
        res = self.check(self.r.ask("where is my cup?"))
        loc = res.objects[0].location
        self.assertEqual((loc.spatial_status, loc.stale, loc.location_id), ("stale", True, "loc_table_1"))
        self.assertTrue(any("reported disappeared" in r for r in loc.stale_reasons))
        self.assertIn("location_claim_stale", res.flag_codes())

    def test_conflicting_claims_at_one_time_choose_no_location(self):
        self.r = spatial_retriever(obs(1, 1.0, det(1, "cup", location=anchor("loc_table_1"))), scene(1, 1.0),
                                   vlm(2, 1.0, "ev-000001", vobj(1, "cup", location=anchor("loc_shelf_1", "on the shelf"))))
        res = self.check(self.r.ask("where is my cup?"))
        loc = res.objects[0].location
        self.assertEqual((loc.status, loc.location_id, loc.anchors), ("conflicting", None,
                                                                      ("loc_shelf_1", "loc_table_1")))
        self.assertIn("location_conflict", res.flag_codes())
        self.assertFalse([x for x in res.objects[0].relations if x.relation == "same_place"])

    def test_relation_only_location(self):
        loc = {"location_id": "unknown", "relation": "NEAR", "basis": "detector_geometry"}
        self.r = spatial_retriever(obs(1, 1.0, det(1, "cup", location=loc)))
        res = self.check(self.r.ask("where is my cup?"))
        self.assertEqual((res.objects[0].location.status, res.objects[0].location.relation), ("relation_only", "NEAR"))

    def test_without_spatial_layer_no_relations_and_no_missing_nodes(self):
        self.r = retriever(obs(1, 1.0, det(1, "cup", location=anchor("loc_table_1")), det(2, "book")))
        res = self.check(self.r.ask("where is my cup?"))
        self.assertEqual(res.objects[0].relations, ())
        self.assertEqual(res.objects[0].location.status, "known_anchor")
        self.assertFalse(any(n.startswith("plc:") for n in res.subgraph_nodes))

    def test_from_memory_accepts_spatial_result_and_stays_read_only(self):
        res = ingest_lines(json.dumps(m) for m in scene_msgs())
        sp = build_spatial_memory(res)
        before = sp.graph.to_dict()
        r = Retriever.from_memory(sp)
        for q in ("where is the book", "what is on the table", "what was visible at 2 seconds"):
            r.ask(q)
        self.assertEqual(sp.graph.to_dict(), before)


# ------------------------------------------------------------------ real handoff (read only)
HANDOFFS = [ROOT / "handoff-person-b-20261206" / "messages.jsonl",
            ROOT / "runs" / "handoff-person-b-20261206" / "messages.jsonl"]
HANDOFF = next((p for p in HANDOFFS if p.exists()), HANDOFFS[0])


@unittest.skipUnless(HANDOFF.exists(), "private Person A handoff folder not present on this machine")
class RealHandoffTests(Base):
    def test_real_handoff_questions(self):
        self.assertEqual(B._sha256(HANDOFF), B.HANDOFF_SHA256)
        r = Retriever.from_memory(build_memory(ingest_file(HANDOFF)))
        res = self.check(r.ask("where is my laptop?"))
        self.assertEqual((res.status, keys(res)), ("found", [k(262)]))
        self.assertEqual(res.objects[0].presence, "unobserved")
        res = self.check(r.ask("where is the purple book?"))
        self.assertEqual((res.status, res.references[0].best), ("found", (k(199),)))
        best = [o for o in res.objects if o.rank == 0][0]
        self.assertEqual((best.presence, best.location.status), ("reported_disappeared", "vlm_text_only"))
        res = self.check(r.ask("where is the book?"))
        self.assertEqual(res.status, "ambiguous")
        res = self.check(r.ask("where are my keys?"))
        self.assertEqual(res.status, "not_found")
        self.assertIn("absence_not_proof", res.flag_codes())
        res = self.check(r.ask("what disappeared?"))
        self.assertEqual(sorted(e.objects[0] for e in res.events), sorted(k(t) for t in (25, 65, 115, 199, 214)))
        self.assertEqual(sum(len(e.vlm_answers) > 0 for e in res.events), 5)
        res = self.check(r.ask("what was visible at 12 seconds?"))
        self.assertEqual(res.status, "not_found")  # latest frame 11.1081 s: track 65, reported gone then
        self.assertIn("latest_frame", res.flag_codes())
        res = self.check(r.ask("what is on the wooden table?"))
        self.assertEqual(sorted(h.object_key for h in res.locations), sorted(k(t) for t in (65, 199, 214)))
        res = self.check(r.ask("where is the notebook?"))
        self.assertIn("identity_ambiguous", res.flag_codes())  # track 25: notebook, then book
        self.assertEqual(B._sha256(HANDOFF), B.HANDOFF_SHA256)  # read only

    def test_real_handoff_with_spatial_layer(self):
        self.assertEqual(B._sha256(HANDOFF), B.HANDOFF_SHA256)
        r = Retriever.from_memory(build_spatial_memory(ingest_file(HANDOFF)))
        res = self.check(r.ask("where is the purple book?"))
        best = [o for o in res.objects if o.rank == 0][0]
        self.assertEqual((best.object_key, best.location.status, best.location.spatial_status),
                         (k(199), "vlm_text_only", "stale"))
        self.assertEqual(best.location.stale_reasons, ("reported disappeared by ev-000029 at 24.7181",))
        self.assertEqual([(x.relation, x.other_object, x.support) for x in best.relations],
                         [("co_visible", k(200), 13), ("co_visible", k(168), 7)])
        self.assertIn("co_visible_not_proximity", res.flag_codes())
        self.assertNotIn("same_place_inferred", res.flag_codes())  # no anchors in this handoff
        res = self.check(r.ask("where is my laptop?"))
        self.assertEqual((res.objects[0].location.spatial_status, res.objects[0].relations), ("unknown", ()))
        self.assertEqual(B._sha256(HANDOFF), B.HANDOFF_SHA256)


if __name__ == "__main__":
    unittest.main()
