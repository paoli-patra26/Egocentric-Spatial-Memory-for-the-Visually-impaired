"""Regression tests for the 'keys' class path (detector vocabulary -> tracks -> VLM names).

The live webcam test showed keys held in a hand were not detected: YOLO-World localised them but scored them as
'cell phone' (0.15) and 'keys' below 0.005 (see perception/README.md, Known limitations). These tests make sure
the class itself is never dropped from the pipeline while that recognition problem is worked on.
"""
import os
import unittest

import perception
from perception.adapters import CLASSES, display_label, vlm_class
from perception.online_tracker import to_dets


class TestKeysPath(unittest.TestCase):
    def test_keys_is_a_supported_class(self):
        self.assertIn("keys", CLASSES)
        self.assertEqual(display_label("keys"), "keys")

    def test_tracker_keeps_keys_detections(self):
        raw = [{"id": 3, "label": "keys", "conf": 0.2, "box": (490, 250, 585, 365)}]
        dets, _ = to_dets(raw, 640, 480)
        self.assertEqual([(d.track_id, d.label) for d in dets], [(3, "keys")])

    def test_vlm_names_for_keys(self):
        for name in ("keys", "key", "a set of keys", "bunch of keys", "metal keys", "keychain", "key ring",
                     "house keys", "small metallic key"):
            self.assertEqual(vlm_class(name), "keys", name)

    @unittest.skipUnless(os.path.isfile(perception.DEFAULT_WEIGHTS), "test_assets/yolo_world_ego.pt missing")
    def test_keys_is_in_the_baked_detector_vocabulary(self):
        from ultralytics import YOLO
        names = YOLO(perception.DEFAULT_WEIGHTS).names
        self.assertIn("keys", [display_label(n) for n in names.values()])


if __name__ == "__main__":
    unittest.main()
