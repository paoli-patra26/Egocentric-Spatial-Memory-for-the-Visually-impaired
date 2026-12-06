"""Stage 4 tests: evidence-grounded question answering (memory/qa.py).

Synthetic messages in Person A's V1 format (builders shared with test_build_graph). Every answer produced in
these tests is passed through grounded(), which checks that each claim has its own valid evidence and that the
wording never states more than the evidence (no 'is now', no 'removed', 'moved' only from an object_moved
event, 'next to' only inside quoted VLM text, every stated time is a time of that claim's evidence). A
read-only regression runs on the real handoff when that private folder is present. No database is opened.

Run from the repository root:
    .venv\\Scripts\\python.exe -m unittest discover -s memory/tests -v
"""
import contextlib
import io
import json
import re
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import test_build_graph as B  # noqa: E402  (message builders; imported as a module so its tests are not re-run)
from memory.ingest import ingest_file, ingest_lines  # noqa: E402
from memory.objects import build_memory  # noqa: E402
from memory.spatial import build_spatial_memory  # noqa: E402
from memory.retrieval import RetrievalError, RetrievalQuery, Retriever  # noqa: E402
from memory import qa as Q  # noqa: E402
from memory.qa import (  # noqa: E402
    ANSWER_STATUSES, CAVEAT_TEXT, CLAIM_KINDS, QA_CATEGORIES, Answer, Caveat, QAEngine, QAError,
    QuestionFrame, Target, assemble_text, interpret, validate_answer,
)

SID, SID2 = B.SID, B.SID2
det, obs, vobj, vlm, event, gone, scene, status = (B.det, B.obs, B.vobj, B.vlm, B.event, B.gone, B.scene,
                                                   B.status)
times = B.times
CLASSES = ("book", "bottle", "cup", "laptop", "notebook", "keys", "cell phone")


def engine(*msgs, spatial=True):
    res = ingest_lines(json.dumps(m) for m in msgs)
    assert not res.rejected, res.rejected
    return QAEngine.from_memory(build_spatial_memory(res) if spatial else build_memory(res))


def k(track, inst=1, sid=SID):
    return f"obj:{sid}:{track}#{inst}"


def anchor(location_id, text="on the table", relation="ON"):
    return {"location_id": location_id, "relation": relation, "basis": "vlm_text", "text": text}


# an office scene: two books (one purple, VLM-located on the table), a bottle that leaves view, a laptop
def scene_msgs():
    return [
        obs(1, 1.0, det(1, "book", conf=0.61), det(2, "bottle")),
        obs(2, 2.0, det(1, "book", conf=0.64), det(2, "bottle"), det(3, "book", conf=0.42)),
        scene(1, 2.0),
        vlm(3, 2.0, "ev-000001", vobj(3, "book", text="on the wooden table", description="a purple book")),
        obs(4, 3.0, det(1, "book"), det(3, "book", conf=0.47)),
        gone(2, 2.0, 2, decided=6.0, vlm_requested=True),
        vlm(5, 2.0, "ev-000002", vobj(2, "bottle", text="on the grey shelf", description="a black bottle")),
        obs(6, 9.0, det(4, "laptop")),
    ]


_QUOTED = re.compile(r"'[^']*'")


class Base(unittest.TestCase):
    def grounded(self, ans: Answer) -> Answer:
        """Invariants of every answer."""
        self.assertIsInstance(ans, Answer)
        self.assertIn(ans.status, ANSWER_STATUSES)
        self.assertEqual(validate_answer(ans), [], ans.text)
        self.assertEqual(ans.text, assemble_text(ans.claims, ans.caveats, ans.clarification))
        if ans.status == "error":
            self.assertEqual(ans.claims, ())
        for c in ans.claims:
            self.assertIn(c.kind, CLAIM_KINDS)
            if c.kind != "no_record":
                self.assertTrue(c.evidence, c.text)
            pool = ans.results[c.result].evidence()
            for r in c.evidence:
                self.assertIn(r, pool)
            plain = _QUOTED.sub("''", c.text)  # VLM text is quoted; QA's own words are checked
            self.assertNotRegex(plain, r"\b(is|are) (currently|now|still)\b")
            self.assertNotRegex(plain, r"\b(removed|taken|stolen|lost)\b")
            if c.kind not in ("perception_reported", "vlm_reported"):  # only a report may say 'near'
                self.assertNotRegex(plain, r"\b(next to|beside|near)\b")
            if re.search(r"\bmoved\b", plain) and not re.search(r"cannot (confirm|tell)", plain):
                self.assertTrue(any(r.kind == "event" and r.detail.get("event_type") == "object_moved"
                                    for r in c.evidence), c.text)
            ts = {r.t for r in c.evidence}
            for m in re.finditer(r"(\d+(?:\.\d+)?) s into the recording|(?:from|to) (\d+\.\d) ", plain):
                said = m.group(1) or m.group(2)
                self.assertTrue(any(isinstance(t, float) and f"{t:.1f}" == said for t in ts), (said, c.text))
            for m in re.finditer(r"capture times? (\d+)", plain):
                self.assertIn(int(m.group(1)), ts, c.text)
            if c.kind == "no_record":
                self.assertTrue(set(c.support_flags) <= Q.NO_RECORD_FLAGS and c.support_flags)
        for v in ans.caveats:
            self.assertEqual(v.text, CAVEAT_TEXT[v.code])
        json.dumps(ans.to_dict(), default=str)  # serialisable
        return ans

    def codes(self, ans):
        return {v.code for v in ans.caveats}


# ------------------------------------------------------------------ interpretation
class InterpretationTests(Base):
    def cat(self, text, classes=CLASSES):
        return interpret(text, classes).category

    def test_categories(self):
        cases = {
            "where is my book?": "object_location",
            "where did I last see my keys?": "object_location",
            "is my laptop still there?": "object_location",
            "have you seen my phone?": "object_location",
            "when did I last see the bottle?": "last_seen_time",
            "when did I first see the laptop?": "first_seen_time",
            "where was the book earlier?": "object_history",
            "what do you know about my laptop?": "object_history",
            "has my laptop moved?": "location_change",
            "is the cup in the same place as before?": "location_change",
            "did the position of the bottle change?": "location_change",
            "was my book on the table?": "object_at_place",
            "what was next to the laptop?": "object_relation",
            "was my cup near the laptop?": "object_relation",
            "where was the book relative to the laptop?": "object_relation",
            "did I see the bottle before or after the laptop?": "temporal_order",
            "did I see the cup before the book?": "temporal_order",
            "what was on the desk?": "scene_at_place",
            "what objects were near the door?": "scene_at_place",
            "what was visible at 12 seconds?": "scene_at_time",
            "what disappeared?": "events",
            "how many books have you seen?": "inventory",
            "what objects have you seen?": "inventory",
            "where is my blue thing?": "needs_clarification",
            "where did I put it?": "needs_clarification",
            "where is this?": "needs_clarification",
            "where was my laptop when I entered the room?": "unsupported",
            "where were my keys at 3:15?": "unsupported",
            "tell me a joke": "unsupported",
        }
        for text, want in cases.items():
            self.assertEqual(self.cat(text), want, text)

    def test_frame_contents(self):
        f = interpret("where did I last see my purple book?", CLASSES)
        self.assertEqual([(t.text, t.cls, t.attributes) for t in f.targets], [("book", "book", ("purple",))])
        self.assertEqual([q.intent for q in f.queries], ["where_is"])
        self.assertEqual(f.queries[0].classes, ("book",))
        self.assertEqual(f.queries[0].attributes, ("purple",))
        f = interpret("was my cup near the laptop?", CLASSES)
        self.assertEqual((f.targets[0].cls, f.reference.cls, f.relation), ("cup", "laptop", "NEAR"))
        self.assertEqual([q.intent for q in f.queries], ["where_is", "where_is", "objects_at_location"])
        self.assertEqual(f.queries[0].classes, ("laptop",))
        f = interpret("was my book on the table?", CLASSES)
        self.assertEqual((f.place, f.relation, f.reference), (("table",), "ON", None))
        f = interpret("where was the book relative to the laptop?", CLASSES)
        self.assertEqual(f.relation, "GEOMETRY")
        f = interpret("did I see the bottle before or after the laptop?", CLASSES)
        self.assertEqual((f.targets[0].cls, f.reference.cls, f.order, f.temporal),
                         ("bottle", "laptop", "before_or_after", "sequence"))
        self.assertEqual(len(f.queries), 2)

    def test_clarification_never_guesses(self):
        f = interpret("where is my blue thing?", CLASSES)
        self.assertEqual((f.targets, f.queries), ((), ()))
        self.assertIn("'blue thing'", f.clarification)
        f = interpret("where did I put it?", CLASSES)
        self.assertTrue(f.clarification.startswith("Which object do you mean"))

    def test_graph_classes_are_recognised(self):
        self.assertEqual(interpret("where is my stapler?", ["stapler"]).targets[0].cls, "stapler")
        self.assertIsNone(interpret("where is my stapler?", []).targets[0].cls)

    def test_deterministic(self):
        for text in ("where is my book?", "what was next to the laptop?", "how many cups?"):
            self.assertEqual(interpret(text, CLASSES), interpret(text, CLASSES))

    def test_frame_validation(self):
        q = RetrievalQuery("where_is", classes=("cup",))
        with self.assertRaises(QAError):
            QuestionFrame("x", "nonsense", "last_known", queries=(q,))
        with self.assertRaises(QAError):
            QuestionFrame("x", "object_location", "whenever", targets=(Target("cup", "cup"),), queries=(q,))
        with self.assertRaises(QAError):
            QuestionFrame("x", "object_location", "last_known", queries=(q,))  # no target
        with self.assertRaises(QAError):
            QuestionFrame("x", "object_location", "last_known", targets=(Target("cup", "cup"),))  # no query
        with self.assertRaises(QAError):
            QuestionFrame("x", "temporal_order", "sequence", targets=(Target("cup", "cup"),), queries=(q,))
        with self.assertRaises(QAError):
            QuestionFrame("x", "needs_clarification", "none")
        with self.assertRaises(QAError):
            QuestionFrame("x", "object_location", "last_known", targets=("cup",), queries=(q,))
        with self.assertRaises(QAError):
            Target("", None)
        with self.assertRaises(QAError):
            interpret("   ")
        self.assertEqual(set(QA_CATEGORIES) >= {"object_location", "needs_clarification"}, True)


# ------------------------------------------------------------------ retrieval integration
class _Spy(Retriever):
    def __init__(self, inner, fail=False):
        super().__init__(inner.graph, inner.build)
        self.calls, self.fail = [], fail

    def retrieve(self, query):
        self.calls.append(query)
        if self.fail:
            raise RetrievalError("boom")
        return super().retrieve(query)


class RetrievalIntegrationTests(Base):
    def test_uses_stage3_retrieve_only(self):
        e = engine(*scene_msgs())
        spy = _Spy(e.retriever)
        ans = self.grounded(QAEngine(spy).answer("was my cup near the laptop?"))
        self.assertEqual([q.intent for q in spy.calls], ["where_is", "where_is", "objects_at_location"])
        self.assertEqual(len(ans.results), 3)

    def test_retrieval_error_fails_closed(self):
        e = engine(*scene_msgs())
        ans = self.grounded(QAEngine(_Spy(e.retriever, fail=True)).answer("where is my laptop?"))
        self.assertEqual((ans.status, ans.claims, ans.text), ("error", (), ""))
        self.assertIn("retrieval failed: boom", ans.problems[0])

    def test_invalid_query_is_an_error_not_a_guess(self):
        e = engine(*scene_msgs())
        frame = QuestionFrame("x", "object_location", "at_time", targets=(Target("cup", "cup"),),
                              queries=(RetrievalQuery("where_is", classes=("cup",), at=-1.0),))
        ans = self.grounded(e.answer_frame(frame))
        self.assertEqual((ans.status, ans.claims), ("error", ()))
        self.assertTrue(any("invalid_time" in p for p in ans.problems))

    def test_type_checks(self):
        with self.assertRaises(QAError):
            QAEngine("not a retriever")
        with self.assertRaises(QAError):
            engine(*scene_msgs()).answer_frame("where is it")

    def test_works_without_spatial_layer(self):
        ans = self.grounded(engine(*scene_msgs(), spatial=False).answer("where did I last see my purple book?"))
        self.assertEqual(ans.status, "qualified")

    def test_read_only(self):
        res = ingest_lines(json.dumps(m) for m in scene_msgs())
        sp = build_spatial_memory(res)
        before = sp.graph.to_dict()
        e = QAEngine.from_memory(sp)
        for q in ("where is my book?", "what was on the table?", "has the bottle moved?", "what disappeared?"):
            e.answer(q)
        self.assertEqual(sp.graph.to_dict(), before)

    def test_deterministic_answers(self):
        a = engine(*scene_msgs()).answer("where did I last see my purple book?").to_dict()
        b = engine(*scene_msgs()).answer("where did I last see my purple book?").to_dict()
        self.assertEqual(a, b)


# ------------------------------------------------------------------ answers and grounding
class AnswerTests(Base):
    def setUp(self):
        self.e = engine(*scene_msgs())

    def test_last_seen_with_vlm_location(self):
        ans = self.grounded(self.e.answer("where did I last see my purple book?"))
        self.assertEqual(ans.status, "qualified")
        seen, where = ans.claims[0], ans.claims[1]
        self.assertEqual(seen.text, "I last saw your purple book at 3.0 s into the recording.")
        self.assertEqual((seen.kind, seen.subjects, seen.times, [r.msg_id for r in seen.evidence]),
                         ("observed", (k(3),), (3.0,), ["obs-000004"]))
        self.assertEqual(dict(seen.detail)["confidence"], 0.47)  # the detector score, passed through
        self.assertEqual(where.kind, "vlm_reported")
        self.assertIn("'on the wooden table'", where.text)
        self.assertEqual([r.msg_id for r in where.evidence], ["obs-000003"])
        self.assertTrue({"last_observed_not_current", "location_vlm_text_only",
                         "matched_on_vlm_description"} <= self.codes(ans))

    def test_ambiguous_lists_candidates_and_asks(self):
        ans = self.grounded(self.e.answer("where is my book?"))
        self.assertEqual(ans.status, "ambiguous")
        self.assertEqual(sorted(s for c in ans.claims for s in c.subjects), [k(1), k(3)])
        self.assertTrue(all(c.text.startswith("One possible book is track") for c in ans.claims))
        self.assertEqual(ans.clarification, "I have 2 records that could be your book. Which one do you mean?")
        self.assertTrue(ans.text.endswith("Which one do you mean?"))

    def test_no_record_is_not_absence(self):
        ans = self.grounded(self.e.answer("where are my keys?"))
        self.assertEqual(ans.status, "no_record")
        self.assertEqual((ans.claims[0].kind, ans.claims[0].evidence, ans.claims[0].support_flags),
                         ("no_record", (), ("absence_not_proof",)))
        self.assertIn("absence_not_proof", self.codes(ans))
        self.assertNotRegex(ans.claims[0].text, r"\b(not there|isn't there|absent|gone)\b")

    def test_unknown_location(self):
        ans = self.grounded(self.e.answer("where is my laptop?"))
        self.assertEqual(ans.status, "insufficient_evidence")
        self.assertEqual([c.kind for c in ans.claims], ["observed", "no_record"])
        self.assertEqual(ans.claims[1].support_flags, ("location_unknown",))
        self.assertIn("I have no recorded location for your laptop.", ans.text)

    def test_disappearance_is_left_view_not_removed(self):
        ans = self.grounded(self.e.answer("where is my bottle?"))
        ev = [c for c in ans.claims if c.kind == "perception_reported" and "camera view" in c.text]
        self.assertEqual(len(ev), 1)
        self.assertEqual(ev[0].text, "Perception reported that it left the camera view at 2.0 s into the "
                                     "recording.")
        self.assertEqual(ev[0].evidence[0].msg_id, "ev-000002")
        self.assertIn("reported_disappeared", self.codes(ans))

    def test_seen_times(self):
        ans = self.grounded(self.e.answer("when did I first see the bottle?"))
        self.assertEqual(ans.claims[0].text, "I first saw your bottle at 1.0 s into the recording.")
        self.assertNotIn("reported_disappeared", self.codes(ans))  # irrelevant to 'first'
        ans = self.grounded(self.e.answer("when did I last see the bottle?"))
        self.assertEqual(ans.claims[0].text, "I last saw your bottle at 2.0 s into the recording.")
        self.assertFalse(self.codes(ans) & Q.LOCATION_FLAGS)

    def test_history(self):
        ans = self.grounded(self.e.answer("where was the purple book earlier?"))
        self.assertEqual([c.kind for c in ans.claims], ["observed", "vlm_reported", "observed"])
        self.assertEqual([c.times for c in ans.claims], [(2.0,), (2.0,), (3.0,)])

    def test_object_at_place(self):
        ans = self.grounded(self.e.answer("was the purple book on the table?"))
        self.assertEqual(ans.status, "qualified")
        self.assertEqual([c.kind for c in ans.claims], ["vlm_reported", "derived"])
        self.assertEqual(ans.claims[1].text, "So a recorded location of your purple book mentions the table.")
        ans = self.grounded(self.e.answer("was the purple book on the shelf?"))
        self.assertEqual(ans.status, "insufficient_evidence")
        self.assertIn("mention the shelf", ans.claims[0].text)
        self.assertIn("absence_not_proof", self.codes(ans))

    def test_scene_at_place(self):
        ans = self.grounded(self.e.answer("what was on the shelf?"))
        self.assertEqual([c.subjects for c in ans.claims], [(k(2),)])
        ans = self.grounded(self.e.answer("what was on the sofa?"))
        self.assertEqual(ans.status, "no_record")

    def test_scene_at_time(self):
        ans = self.grounded(self.e.answer("what was visible at 2 seconds?"))
        # exactly the objects Stage 3 placed in that frame (the bottle was reported gone at 2.0)
        self.assertEqual(sorted(s for c in ans.claims for s in c.subjects),
                         sorted(o.object_key for o in ans.results[0].objects))
        self.assertEqual(sorted(s for c in ans.claims for s in c.subjects), [k(1), k(3)])
        self.assertIn("latest_frame", self.codes(ans))
        self.assertTrue(all(c.times == (2.0,) for c in ans.claims))

    def test_events_and_inventory(self):
        ans = self.grounded(self.e.answer("what disappeared?"))
        self.assertEqual([c.text for c in ans.claims],
                         ["Perception reported that an object left the camera view at 2.0 s into the recording."])
        ans = self.grounded(self.e.answer("how many books have you seen?"))
        self.assertEqual(ans.claims[0].text, "I have 2 recorded object(s) labelled book.")
        self.assertIn("count_is_memory_objects", self.codes(ans))

    def test_unsupported_and_clarification_have_no_claims(self):
        for q, st in (("where was my laptop when I entered the room?", "unsupported"),
                      ("tell me a joke", "unsupported"), ("where did I put it?", "needs_clarification"),
                      ("where is my blue thing?", "needs_clarification")):
            ans = self.grounded(self.e.answer(q))
            self.assertEqual((ans.status, ans.claims, ans.results), (st, (), ()), q)
            self.assertTrue(ans.text)


class TemporalSpatialTests(Base):
    def test_before_after(self):
        ans = self.grounded(engine(*scene_msgs()).answer("did I see the bottle before or after the laptop?"))
        self.assertEqual(ans.status, "qualified")
        d = [c for c in ans.claims if c.kind == "derived"][0]
        self.assertEqual(d.text, "I first saw your bottle before your laptop; the last sighting of the bottle was "
                                 "before the first sighting of the laptop.")
        ans = self.grounded(engine(obs(1, 1.0, det(1, "cup"), det(2, "book")),
                                   obs(2, 2.0, det(1, "cup"), det(2, "book"))).answer(
            "did I see the cup before the book?"))
        self.assertEqual([c.text for c in ans.claims if c.kind == "derived"], ["I first saw both at the same time."])

    def test_never_compares_sessions(self):
        e = engine(obs(1, 1.0, det(1, "cup")), obs(1, 50.0, det(1, "laptop"), sid=SID2))
        ans = self.grounded(e.answer("did I see the cup before the laptop?"))
        self.assertEqual(ans.status, "insufficient_evidence")
        self.assertIn("multiple_sessions", self.codes(ans))
        self.assertFalse([c for c in ans.claims if c.kind == "derived"])

    def test_mono_time_wording_and_no_seconds(self):
        msgs = [times(obs(1, 0, det(1, "cup")), t_capture_mono_ns=1_000_000_000),
                times(obs(2, 0, det(1, "cup")), t_capture_mono_ns=2_000_000_000)]
        e = engine(*msgs)
        ans = self.grounded(e.answer("when did I last see the cup?"))
        self.assertEqual(ans.claims[0].text, "I last saw your cup at monotonic capture time 2000000000 ns.")
        self.assertNotIn(" s into", ans.text)
        ans = self.grounded(e.answer("what was visible at 1 second?"))
        self.assertEqual(ans.status, "unsupported")
        self.assertIn("time_reference_unsupported", self.codes(ans))

    def test_wall_clock_only_when_evidence_has_it(self):
        ans = self.grounded(engine(*scene_msgs()).answer("when did I last see the laptop?"))
        self.assertNotIn("camera clock", ans.text)
        m = times(obs(1, 0, det(1, "cup")), video_t_s=4.0, t_capture_wall="2026-12-05T10:00:04.000Z")
        ans = self.grounded(engine(m).answer("when did I last see the cup?"))
        self.assertEqual(ans.claims[0].text, "I last saw your cup at 4.0 s into the recording (camera clock "
                                             "2026-12-05T10:00:04.000Z).")
        self.assertNotIn(B.WALL, ans.text)  # the send time is never shown as a capture time

    def test_co_visible_is_not_proximity(self):
        e = engine(obs(1, 1.0, det(1, "laptop"), det(2, "cup")), obs(2, 2.0, det(1, "laptop"), det(2, "cup")))
        ans = self.grounded(e.answer("what was next to the laptop?"))
        self.assertEqual(ans.status, "qualified")
        c = ans.claims[0]
        self.assertEqual(c.text, f"Your laptop and a cup ({k(2)}) were seen in the same camera frame 2 time(s), "
                                 "from 1.0 to 2.0 s into the recording.")
        self.assertEqual((c.kind, dict(c.detail)["relation"]), ("observed", "co_visible"))
        self.assertEqual(len(c.evidence), 4)
        self.assertIn("co_visible_not_proximity", self.codes(ans))
        ans = self.grounded(e.answer("was my cup near the laptop?"))
        self.assertEqual(ans.claims[0].subjects, (k(1), k(2)))

    def test_same_place_is_inferred(self):
        e = engine(obs(1, 1.0, det(1, "cup", location=anchor("loc_table_1")),
                       det(2, "book", location=anchor("loc_table_1"))))
        ans = self.grounded(e.answer("what was near the cup?"))
        kinds = {(c.kind, dict(c.detail).get("relation")) for c in ans.claims}
        self.assertIn(("inferred", "same_place"), kinds)
        self.assertIn("same_place_inferred", self.codes(ans))
        ans = self.grounded(e.answer("where is my cup?"))
        self.assertIn("perception reported it on loc_table_1", ans.claims[1].text.replace(
            "the vision-language model", "perception"))

    def test_no_relation_is_qualified(self):
        e = engine(obs(1, 1.0, det(1, "laptop")), obs(2, 5.0, det(2, "cup")))
        ans = self.grounded(e.answer("was my cup near the laptop?"))
        self.assertEqual(ans.status, "insufficient_evidence")
        self.assertIn("I have no record of your cup and your laptop being seen together.", ans.text)
        self.assertIn("absence_not_proof", self.codes(ans))

    def test_geometry_is_not_invented(self):
        e = engine(obs(1, 1.0, det(1, "laptop"), det(2, "cup")))
        ans = self.grounded(e.answer("where was the cup relative to the laptop?"))
        self.assertIn("no_geometry", self.codes(ans))
        self.assertNotRegex(ans.text, r"\b(left|right|front|behind|cm|metres?|meters?)\b")

    def test_moved_only_from_event(self):
        e = engine(obs(1, 1.0, det(1, "cup")), obs(2, 3.0, det(1, "cup")), event(5, 3.0, "object_moved", "track:1"))
        ans = self.grounded(e.answer("did the cup move?"))
        self.assertEqual(ans.claims[0].text, "Perception reported that your cup moved at 3.0 s into the recording.")
        self.assertEqual(ans.status, "answered")

    def test_differing_locations_are_not_movement(self):
        e = engine(obs(1, 1.0, det(1, "cup", location=anchor("loc_table_1"))),
                   obs(2, 2.0, det(1, "cup", location=anchor("loc_shelf_1", "on the shelf"))))
        ans = self.grounded(e.answer("has my cup moved?"))
        self.assertIn("These 2 recorded locations differ, but no movement was reported, so I cannot confirm that it "
                      "moved.", ans.text)
        self.assertTrue({"location_claims_differ", "no_movement_evidence"} <= self.codes(ans))
        e = engine(obs(1, 1.0, det(1, "cup")), status(1, 2.0, "disconnected"), status(2, 6.0, "ok"),
                   obs(2, 7.0, det(2, "book")))
        ans = self.grounded(e.answer("did the cup move?"))
        self.assertEqual(ans.status, "insufficient_evidence")
        self.assertIn("No movement was reported for it.", ans.text)

    def test_stale_conflicting_relation_only(self):
        e = engine(obs(1, 1.0, det(1, "cup", location=anchor("loc_table_1"))), gone(1, 1.0, 1, decided=4.0),
                   obs(2, 6.0, det(2, "book")))
        ans = self.grounded(e.answer("where is my cup?"))
        self.assertIn("location_claim_stale", self.codes(ans))
        e = engine(obs(1, 1.0, det(1, "cup", location=anchor("loc_table_1"))), scene(1, 1.0),
                   vlm(2, 1.0, "ev-000001", vobj(1, "cup", location=anchor("loc_shelf_1", "on the shelf"))))
        ans = self.grounded(e.answer("where is my cup?"))
        self.assertIn("the location reports disagreed (loc_shelf_1, loc_table_1)", ans.text)
        self.assertIn("location_conflict", self.codes(ans))
        e = engine(obs(1, 1.0, det(1, "cup", location={"location_id": "unknown", "relation": "NEAR",
                                                      "basis": "detector_geometry"})))
        ans = self.grounded(e.answer("where is my cup?"))
        self.assertIn("perception reported it near something, without naming a place", ans.text)


class UncertaintyTests(Base):
    def test_candidate_identity(self):
        e = engine(obs(1, 1.0, det(7, "cup")), gone(1, 1.0, 7, decided=3.0), obs(2, 5.0, det(7, "cup")))
        ans = self.grounded(e.answer("where is the cup?"))
        self.assertEqual(ans.status, "ambiguous")
        self.assertIn("possibly_same_as", self.codes(ans))
        self.assertEqual(len(ans.claims), 2)

    def test_single_detection_and_camera_gap(self):
        e = engine(obs(1, 1.0, det(1, "cup")), status(1, 2.0, "disconnected"), status(2, 6.0, "ok"),
                   obs(2, 7.0, det(2, "book")))
        ans = self.grounded(e.answer("where is my cup?"))
        self.assertTrue({"single_detection", "camera_gap_since_last_seen"} <= self.codes(ans))

    def test_weak_scores_are_reported_not_thresholded(self):
        e = engine(obs(1, 1.0, det(1, "cup", conf=0.05)), obs(2, 2.0, det(1, "cup", conf=0.06)))
        ans = self.grounded(e.answer("when did I last see the cup?"))
        self.assertEqual((ans.status, dict(ans.claims[0].detail)["confidence"]), ("answered", 0.06))

    def test_vlm_only_class(self):
        e = engine(obs(1, 1.0, det(1, "notebook")), scene(1, 1.0),
                   vlm(2, 1.0, "ev-000001", vobj(1, "book", text="on the desk")))
        ans = self.grounded(e.answer("where is the book?"))
        self.assertIn("vlm_only_class", self.codes(ans))

    def test_partial_answer(self):
        frame = interpret("where is my laptop?", CLASSES)
        e = engine(*scene_msgs())
        q = replace(frame.queries[0], classes=("laptop", "keys"), terms=("laptop", "keys"))
        frame = replace(frame, targets=(Target("laptop", "laptop"), Target("keys", "keys")), queries=(q,))
        ans = self.grounded(e.answer_frame(frame))
        self.assertEqual(ans.status, "insufficient_evidence")
        e2 = engine(obs(1, 1.0, det(1, "cup", location=anchor("loc_table_1"))))
        q = replace(q, classes=("cup", "keys"), terms=("cup", "keys"))
        frame = replace(frame, targets=(Target("cup", "cup"), Target("keys", "keys")), queries=(q,))
        ans = self.grounded(e2.answer_frame(frame))
        self.assertEqual(ans.status, "partial")
        self.assertIn("I have no record of your keys.", ans.text)

    def test_status_never_claims_an_answer_that_was_not_given(self):
        frame = interpret("where is my laptop?", CLASSES)

        def status(outcomes, caveats=False):
            b = Q._Builder(frame, [])
            b.outcomes = list(outcomes)
            if caveats:
                b.caveat("single_detection")
            return Q._status(b, frame)
        self.assertEqual(status(["answered"]), "answered")
        self.assertEqual(status(["answered"], caveats=True), "qualified")
        self.assertEqual(status(["answered", "no_record"]), "partial")
        self.assertEqual(status(["answered", "ambiguous"]), "partial")
        self.assertEqual(status(["answered", "insufficient"], caveats=True), "qualified")
        self.assertEqual(status(["ambiguous", "no_record"]), "ambiguous")
        self.assertEqual(status(["no_record"]), "no_record")
        self.assertEqual(status(["no_record", "unsupported"]), "insufficient_evidence")
        self.assertEqual(status(["insufficient", "no_record"]), "insufficient_evidence")
        self.assertEqual(status(["unsupported"]), "unsupported")
        self.assertEqual(status([]), "unsupported")
        self.assertEqual(status(["answered", "error"]), "error")


# ------------------------------------------------------------------ validation catches fabrication
class ValidationTests(Base):
    def setUp(self):
        self.ans = self.grounded(engine(*scene_msgs()).answer("where did I last see my purple book?"))

    def problems(self, **change):
        return validate_answer(replace(self.ans, **change))

    def with_claim(self, i, **change):
        claims = list(self.ans.claims)
        claims[i] = replace(claims[i], **change)
        claims = tuple(claims)
        return validate_answer(replace(self.ans, claims=claims,
                                       text=assemble_text(claims, self.ans.caveats, self.ans.clarification)))

    def test_valid(self):
        self.assertEqual(validate_answer(self.ans), [])

    def test_fabricated_evidence(self):
        fake = replace(self.ans.claims[0].evidence[0], msg_id="obs-999999")
        self.assertTrue(any("not in retrieval result" in p for p in self.with_claim(0, evidence=(fake,))))
        fake = replace(self.ans.claims[0].evidence[0], t=99.0)
        self.assertTrue(self.with_claim(0, evidence=(fake,)))

    def test_claim_without_evidence(self):
        self.assertIn("no evidence", " ".join(self.with_claim(0, evidence=())))

    def test_time_not_in_evidence(self):
        self.assertTrue(any("states time" in p for p in self.with_claim(0, times=(7.5,))))

    def test_kind_must_match_provenance(self):
        self.assertTrue(any("rests on" in p for p in self.with_claim(1, kind="observed")))
        self.assertTrue(any("without VLM evidence" in p for p in self.with_claim(0, kind="vlm_reported")))
        self.assertTrue(any("same_place" in p for p in self.with_claim(0, kind="inferred")))
        self.assertTrue(self.with_claim(0, kind="certain"))

    def test_no_record_needs_an_absence_flag(self):
        self.assertTrue(any("no_record" in p for p in self.with_claim(0, kind="no_record")))
        self.assertTrue(self.with_claim(0, kind="no_record", evidence=(), times=(), support_flags=("made_up",)))

    def test_no_record_needs_its_caveat(self):
        ans = self.grounded(engine(*scene_msgs()).answer("where are my keys?"))
        self.assertTrue(validate_answer(replace(ans, caveats=(), text=assemble_text(ans.claims, (), None))))

    def test_unknown_subject(self):
        self.assertTrue(any("subject" in p for p in self.with_claim(0, subjects=(k(99),))))

    def test_text_must_be_assembled(self):
        self.assertTrue(self.problems(text=self.ans.text + " It is definitely on the table."))
        bad = (Caveat("absence_not_proof", "It is gone."),)
        self.assertTrue(validate_answer(replace(self.ans, caveats=bad, text=assemble_text(self.ans.claims, bad, None))))

    def test_result_index(self):
        self.assertTrue(self.with_claim(0, result=5))

    def test_engine_fails_closed(self):
        orig = Q._Builder.last_seen_claim

        def lying(builder, ri, o, first=False):
            builder.claim("I last saw it at 99.0 s into the recording.", "observed", ri,
                          [replace(o.evidence[0], t=99.0)], (o.object_key,), (99.0,))
        Q._Builder.last_seen_claim = lying
        try:
            ans = engine(*scene_msgs()).answer("where is my laptop?")
        finally:
            Q._Builder.last_seen_claim = orig
        self.assertEqual((ans.status, ans.claims, ans.text), ("error", (), ""))
        self.assertTrue(ans.problems)


# ------------------------------------------------------------------ command line
class CliTests(Base):
    def run_cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = Q.main(list(args))
        return code, out.getvalue(), err.getvalue()

    def test_cli(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "messages.jsonl"
            p.write_text("\n".join(json.dumps(m) for m in scene_msgs()) + "\n", encoding="utf-8")
            code, out, _ = self.run_cli(str(p), "where did I last see my purple book?")
            self.assertEqual(code, 0)
            self.assertTrue(out.startswith("[qualified] I last saw your purple book at 3.0 s"))
            self.assertIn("(observed) I last saw your purple book at 3.0 s into the recording.  [obs-000004@3.0]",
                          out)
            code, out, _ = self.run_cli(str(p), "where are my keys?", "--json")
            self.assertEqual((code, json.loads(out)["status"]), (0, "no_record"))
        self.assertEqual(self.run_cli("only-one-arg")[0], 2)
        self.assertEqual(self.run_cli("a", "b", "--session")[0], 2)


# ------------------------------------------------------------------ real handoff (read only)
HANDOFFS = [ROOT / "handoff-person-b-20261206" / "messages.jsonl",
            ROOT / "runs" / "handoff-person-b-20261206" / "messages.jsonl"]
HANDOFF = next((p for p in HANDOFFS if p.exists()), HANDOFFS[0])


@unittest.skipUnless(HANDOFF.exists(), "private Person A handoff folder not present on this machine")
class RealHandoffTests(Base):
    def test_real_handoff_questions(self):
        self.assertEqual(B._sha256(HANDOFF), B.HANDOFF_SHA256)
        e = QAEngine.from_memory(build_spatial_memory(ingest_file(HANDOFF)))
        want = {
            "where did I last see my purple book?": "qualified",
            "where is my laptop?": "insufficient_evidence",
            "where is my book?": "ambiguous",
            "where are my keys?": "no_record",
            "where is my phone?": "no_record",
            "where is my blue thing?": "needs_clarification",
            "where did I put it?": "needs_clarification",
            "what was next to the purple book?": "qualified",
            "has my laptop moved?": "insufficient_evidence",
            "was the purple book on the table?": "qualified",
            "what disappeared?": "qualified",
            "how many books have you seen?": "qualified",
            "did I see the laptop before or after the purple book?": "qualified",
            "where was my laptop when I entered the room?": "unsupported",
        }
        for q, st in want.items():
            ans = self.grounded(e.answer(q))
            self.assertEqual(ans.status, st, (q, ans.text))
        ans = e.answer("where did I last see my purple book?")
        self.assertEqual(ans.claims[0].subjects, (k(199),))
        self.assertEqual(ans.claims[0].text, "I last saw your purple book at 24.7 s into the recording.")
        self.assertTrue({"last_observed_not_current", "location_claim_stale", "reported_disappeared"}
                        <= self.codes(ans))
        ans = e.answer("what was next to the purple book?")
        self.assertEqual([(dict(c.detail)["relation"], c.subjects[1]) for c in ans.claims],
                         [("co_visible", k(200)), ("co_visible", k(168))])
        self.assertEqual(B._sha256(HANDOFF), B.HANDOFF_SHA256)  # read only


if __name__ == "__main__":
    unittest.main()
