"""Adapters: boxes, labels, VLM class/location mapping, track matching (decision 2), contract validity."""
import unittest

import perception  # noqa: F401
from perception import adapters as A
from shared.schemas import parse_message


def _vlm_msg(objects):
    return parse_message({
        "schema_version": "1.0", "msg_id": "obs-1", "msg_type": "observation", "session_id": "s",
        "source": {"module": "perception", "component": "vlm", "model": "qwen2.5vl:3b"},
        "video_t_s": 7.071, "provenance": "vlm_interpreted", "request_ref": "ev-000001", "objects": objects})


class TestBoxesAndLabels(unittest.TestCase):
    def test_norm_bbox_clamps_and_rounds(self):
        self.assertEqual(A.norm_bbox((-5, 10, 512, 600), 1024, 576), [0.0, 0.0174, 0.5, 1.0])

    def test_norm_bbox_degenerate(self):
        self.assertIsNone(A.norm_bbox((100, 100, 100, 200), 1024, 576))
        self.assertIsNone(A.norm_bbox((1030, 10, 1100, 20), 1024, 576))  # fully outside -> zero width

    def test_display_labels_and_classes(self):
        self.assertEqual(A.display_label("trash can"), "dustbin")
        self.assertEqual(A.display_label("water bottle"), "bottle")
        self.assertEqual(A.display_label("remote control"), "remote")
        self.assertEqual(len(A.CLASSES), 12)
        self.assertNotIn("person", A.CLASSES)

    def test_detector_object_is_contract_valid(self):
        obj = A.detector_object(17, "bottle", 0.812345, [0.41, 0.52, 0.47, 0.70])
        self.assertNotIn("object_id", obj)
        self.assertEqual(obj["confidence"]["kind"], "detector_score")
        msg = parse_message({
            "schema_version": "1.0", "msg_id": "obs-1", "msg_type": "observation", "session_id": "s",
            "source": {"module": "perception", "component": "tracker"}, "video_t_s": 1.0,
            "provenance": "observed", "objects": [obj]})
        self.assertEqual(msg.objects[0].track_id, 17)
        self.assertEqual(A.track_ref(17), "track:17")


class TestVlmMapping(unittest.TestCase):
    def test_vlm_class(self):
        cases = {"black water bottle": "bottle", "green dustbin": "dustbin", "trash can": "dustbin",
                 "open notebook": "notebook", "red book": "book", "small metallic key": "keys",
                 "white sneakers": "shoe", "iPhone cell phone": "cell phone", "coffee mug": "cup",
                 "wooden table": None, "lamp": None, "": None}
        for name, cls in cases.items():
            self.assertEqual(A.vlm_class(name), cls, name)

    def test_vlm_location(self):
        loc, held = A.vlm_location("on the wooden table")
        self.assertEqual((loc["relation"], loc["basis"], loc["text"], loc["location_id"], held),
                         ("ON", "vlm_text", "on the wooden table", "unknown", False))
        self.assertEqual(A.vlm_location("under the desk")[0]["relation"], "UNDER")
        self.assertEqual(A.vlm_location("inside the drawer")[0]["relation"], "IN")
        self.assertEqual(A.vlm_location("next to the laptop")[0]["relation"], "NEAR")
        loc, held = A.vlm_location("held by a person")
        self.assertEqual((loc["relation"], held), ("HELD", True))
        self.assertEqual(A.vlm_location("unknown location")[0], A.UNKNOWN_LOCATION)
        self.assertEqual(A.vlm_location("")[0], A.UNKNOWN_LOCATION)
        loc, _ = A.vlm_location("somewhere on the left")
        self.assertEqual((loc["relation"], loc["basis"]), ("UNKNOWN", "vlm_text"))

    def test_match_track_rules(self):
        visible = [(17, "bottle"), (18, "book"), (19, "book")]
        self.assertEqual(A.match_track("bottle", visible), 17)        # exactly one bottle
        self.assertIsNone(A.match_track("book", visible))             # two books -> ambiguous
        self.assertIsNone(A.match_track("cup", visible))              # no cup track
        self.assertEqual(A.match_track("book", visible, target=(19, "book")), 19)  # targeted
        self.assertIsNone(A.match_track("bottle", [], target=(19, "book")))         # target of other class
        self.assertIsNone(A.match_track(None, visible))

    def test_general_vlm_objects(self):
        result = {"observations": [
            {"object_name": "black water bottle", "location": "on the wooden table", "description": "tall"},
            {"object_name": "notebook", "location": "on the desk", "description": ""},
            {"object_name": "lamp", "location": "on the desk", "description": ""},
            {"object_name": "bottle cap", "location": "on the table", "description": ""},
        ], "worn_items": [{"object_name": "blue jeans", "location": "worn by person"}]}
        objs, unmatched = A.general_vlm_objects(result, [(17, "bottle"), (3, "book")])
        self.assertEqual([(o["track_id"], o["class"]) for o in objs], [(17, "bottle")])
        self.assertEqual(objs[0]["location"]["text"], "on the wooden table")
        self.assertNotIn("confidence", objs[0])
        self.assertNotIn("bbox", objs[0])
        reasons = sorted(u["reason"] for u in unmatched)
        self.assertEqual(reasons, ["already_attached", "no_unique_track_of_class", "not_a_supported_class",
                                   "worn_by_person"])
        _vlm_msg(objs)  # contract-valid

    def test_targeted_vlm_objects(self):
        held = {"valid": True, "visible": True, "object_name": "bottle", "state": "held/carried",
                "location": "in the person's right hand", "evidence": "person holding a black bottle"}
        objs, unmatched = A.targeted_vlm_objects(held, (17, "bottle"))
        self.assertEqual((objs[0]["state"], objs[0]["location"]["relation"], unmatched), ("held", "HELD", []))
        _vlm_msg(objs)
        resting = dict(held, state="resting", location="on the grey shelving unit", evidence="on shelf")
        self.assertEqual(A.targeted_vlm_objects(resting, (17, "bottle"))[0][0]["location"]["relation"], "ON")
        gone = {"valid": True, "visible": False, "object_name": "bottle", "state": "not_visible"}
        objs, unmatched = A.targeted_vlm_objects(gone, (17, "bottle"))
        self.assertEqual((objs, unmatched[0]["reason"]), ([], "targeted_not_visible_or_invalid"))

    def test_scene_change_evidence(self):
        ev = A.scene_change_evidence({"trigger_reason": "motion_settled", "step_change_score": 1.23456,
                                      "baseline_change_score": 2.0, "peak_change_score": 66.5})
        self.assertEqual(ev["peak_change_score"], 66.5)
        self.assertNotIn("changed_pixels_pct", ev)


if __name__ == "__main__":
    unittest.main()
