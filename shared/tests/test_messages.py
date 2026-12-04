"""Permanent tests for the V1 message contract (shared/schemas/messages.py).

These tests only build and validate messages in memory. They never open,
create or modify any SQLite database or any file outside shared/examples/ (read-only).

Run from the repository root:
    python -m unittest discover -s shared/tests -v
"""
import copy
import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pydantic import ValidationError  # noqa: E402

from shared.schemas import (  # noqa: E402
    SCHEMA_VERSION, Error, Event, Observation, SensorStatus,
    is_diagnostic, parse_message, to_json,
)

EXAMPLES_DIR = REPO_ROOT / "shared" / "examples"
EXPECTED_EXAMPLES = {
    "error_vlm_timeout.json": ("error", Error, True),
    "event_object_disappeared.json": ("event", Event, False),
    "event_scene_change.json": ("event", Event, False),
    "observation_detector.json": ("observation", Observation, False),
    "observation_vlm_delayed.json": ("observation", Observation, False),
    "sensor_status.json": ("sensor_status", SensorStatus, True),
    "sensor_status_camera_disconnected.json": ("sensor_status", SensorStatus, True),
}


def load(name):
    with open(EXAMPLES_DIR / name, encoding="utf-8") as fh:
        return json.load(fh)


class ExampleTests(unittest.TestCase):
    def test_exactly_the_seven_examples_exist(self):
        found = sorted(p.name for p in EXAMPLES_DIR.glob("*.json"))
        self.assertEqual(found, sorted(EXPECTED_EXAMPLES))

    def test_each_example_validates_with_expected_type(self):
        for name, (msg_type, cls, _) in EXPECTED_EXAMPLES.items():
            with self.subTest(example=name):
                msg = parse_message(load(name))
                self.assertIsInstance(msg, cls)
                self.assertEqual(msg.msg_type, msg_type)
                self.assertEqual(msg.schema_version, SCHEMA_VERSION)

    def test_each_example_round_trips_unchanged(self):
        for name in EXPECTED_EXAMPLES:
            with self.subTest(example=name):
                original = load(name)
                text = to_json(parse_message(original))
                self.assertEqual(json.loads(text), original)
                # and parsing the serialized text again gives an equal model
                self.assertEqual(parse_message(text), parse_message(original))

    def test_parse_accepts_dict_str_and_bytes(self):
        d = load("observation_detector.json")
        a = parse_message(d)
        self.assertEqual(parse_message(json.dumps(d)), a)
        self.assertEqual(parse_message(json.dumps(d).encode("utf-8")), a)

    def test_serialized_json_uses_contract_name_class(self):
        text = to_json(parse_message(load("observation_detector.json")))
        self.assertIn('"class"', text)
        self.assertNotIn("class_", text)


class DiagnosticTests(unittest.TestCase):
    def test_is_diagnostic_matches_message_type(self):
        for name, (_, _, diagnostic) in EXPECTED_EXAMPLES.items():
            with self.subTest(example=name):
                self.assertIs(is_diagnostic(parse_message(load(name))), diagnostic)

    def test_camera_disconnect_is_diagnostic_and_carries_no_objects(self):
        msg = parse_message(load("sensor_status_camera_disconnected.json"))
        self.assertTrue(is_diagnostic(msg))
        self.assertEqual(msg.camera.state, "disconnected")
        self.assertFalse(hasattr(msg, "objects"))


class DelayedVlmTests(unittest.TestCase):
    def setUp(self):
        self.det = parse_message(load("observation_detector.json"))
        self.vlm = parse_message(load("observation_vlm_delayed.json"))

    def test_vlm_is_interpreted_and_refers_to_request(self):
        self.assertEqual(self.vlm.source.component, "vlm")
        self.assertEqual(self.vlm.provenance, "vlm_interpreted")
        self.assertEqual(self.vlm.request_ref, "ev-0087")

    def test_vlm_request_ref_points_at_an_event_that_asked_for_vlm(self):
        event = parse_message(load("event_object_disappeared.json"))
        self.assertEqual(event.msg_id, self.vlm.request_ref)
        self.assertTrue(event.vlm_requested)

    def test_vlm_keeps_original_capture_time_and_is_sent_later(self):
        self.assertEqual(self.vlm.video_t_s, self.det.video_t_s)
        self.assertEqual(self.vlm.t_capture_mono_ns, self.det.t_capture_mono_ns)
        self.assertEqual(self.vlm.session_id, self.det.session_id)
        self.assertGreater(self.vlm.t_sent_wall, self.det.t_sent_wall)

    def test_vlm_confidence_is_labelled_self_report(self):
        conf = self.vlm.objects[0].confidence
        self.assertEqual(conf.kind, "vlm_self_report")
        self.assertEqual(self.det.objects[0].confidence.kind, "detector_score")

    def test_vlm_object_without_confidence_or_bbox_is_allowed(self):
        d = load("observation_vlm_delayed.json")
        d["objects"][0].pop("confidence")
        msg = parse_message(d)
        self.assertIsNone(msg.objects[0].confidence)
        self.assertIsNone(msg.objects[0].bbox)

    def test_vlm_location_text_with_unknown_anchor(self):
        loc = self.vlm.objects[0].location
        self.assertEqual(loc.location_id, "unknown")
        self.assertEqual(loc.basis, "vlm_text")
        self.assertEqual(loc.text, "on the wooden table")


class HonestValueTests(unittest.TestCase):
    def test_empty_object_list_allowed_for_scene_change(self):
        msg = parse_message(load("event_scene_change.json"))
        self.assertEqual(msg.objects, [])

    def test_location_defaults_to_unknown(self):
        d = load("observation_detector.json")
        d["objects"][0].pop("location")
        loc = parse_message(d).objects[0].location
        self.assertEqual((loc.location_id, loc.relation, loc.basis), ("unknown", "UNKNOWN", "unknown"))

    def test_capture_wall_time_is_optional(self):
        d = load("observation_detector.json")
        self.assertNotIn("t_capture_wall", d)
        d.pop("t_capture_mono_ns")
        self.assertEqual(parse_message(d).video_t_s, 7.071)

    def test_only_mono_time_is_enough(self):
        d = load("sensor_status_camera_disconnected.json")
        d.pop("t_capture_wall")
        self.assertIsNotNone(parse_message(d).t_capture_mono_ns)


def _mutated(name, mutate):
    d = copy.deepcopy(load(name))
    mutate(d)
    return d


D, V, E = "observation_detector.json", "observation_vlm_delayed.json", "event_object_disappeared.json"

# (label, example, mutation) — each must be rejected by the schema.
REJECTION_CASES = [
    ("no capture time at all", D, lambda d: [d.pop(k) for k in ("video_t_s", "t_capture_mono_ns")]),
    ("unknown msg_type", D, lambda d: d.update(msg_type="audio_event")),
    ("perception sends 'inferred'", D, lambda d: d.update(provenance="inferred")),
    ("VLM result without request_ref", V, lambda d: d.pop("request_ref")),
    ("VLM labelled as observed", V, lambda d: d.update(provenance="observed")),
    ("VLM using detector_score", V, lambda d: d["objects"][0]["confidence"].update(kind="detector_score")),
    ("detector using vlm_self_report", D, lambda d: d["objects"][0]["confidence"].update(kind="vlm_self_report")),
    ("confidence 1.3", D, lambda d: d["objects"][0]["confidence"].update(value=1.3)),
    ("bbox out of 0-1", D, lambda d: d["objects"][0].update(bbox=[0.1, 0.1, 1.4, 0.5])),
    ("bbox x1 > x2", D, lambda d: d["objects"][0].update(bbox=[0.5, 0.1, 0.2, 0.5])),
    ("visible detector object without bbox", D, lambda d: d["objects"][0].pop("bbox")),
    ("bad object state", D, lambda d: d["objects"][0].update(state="gone")),
    ("bad relation", D, lambda d: d["objects"][0]["location"].update(relation="BESIDE")),
    ("unknown basis but anchor id given", D, lambda d: d["objects"][0]["location"].update(location_id="loc_table_1")),
    ("vlm_text basis without text", V, lambda d: d["objects"][0]["location"].pop("text")),
    ("object with neither track_id nor object_id", D, lambda d: d["objects"][1].pop("track_id")),
    ("wall time without timezone", D, lambda d: d.update(t_sent_wall="2026-12-04T16:40:07")),
    ("typo field 'clas'", D, lambda d: d["objects"][0].update(clas="x")),
    ("wrong schema_version", E, lambda d: d.update(schema_version="2.0")),
    ("event type not in V1", E, lambda d: d.update(event_type="object_picked_up")),
]


class RejectionTests(unittest.TestCase):
    def test_there_are_twenty_rejection_cases(self):
        self.assertEqual(len(REJECTION_CASES), 20)

    def test_invalid_messages_are_rejected(self):
        for label, name, mutate in REJECTION_CASES:
            with self.subTest(case=label):
                with self.assertRaises(ValidationError):
                    parse_message(_mutated(name, mutate))

    def test_invalid_json_text_is_rejected(self):
        with self.assertRaises(ValueError):  # json.JSONDecodeError is a ValueError
            parse_message("{not json")


if __name__ == "__main__":
    unittest.main()
