"""End-to-end smoke test on test_assets/testvideo.mp4 with the real YOLO-World model and a FAKE VLM.

Skipped when the weights or video are missing. Takes about 30 s on a laptop CPU.
"""
import json
import os
import tempfile
import time
import unittest

import perception
from perception.adapters import CLASSES
from perception.run_video import Pipeline
from shared.schemas import parse_message

HAVE_ASSETS = os.path.isfile(perception.DEFAULT_WEIGHTS) and os.path.isfile(perception.DEFAULT_VIDEO)


def fake_analyze(path):
    time.sleep(0.2)  # a (very fast) "slow" VLM
    return {"observations": [{"object_name": "black water bottle", "location": "on the wooden table",
                              "description": "tall black bottle"}], "worn_items": []}


def fake_verify(path, name):
    return {"valid": True, "visible": True, "object_name": name, "state": "resting",
            "location": "on the wooden table", "evidence": f"a {name} is visible"}


def run_pipeline(tmp, **kw):
    p = Pipeline(runs_dir=tmp, session_id=kw.pop("session_id"), analyze_fn=fake_analyze, verify_fn=fake_verify,
                 log=lambda *a: None, **kw)
    summary = p.run()
    with open(summary["messages_path"], encoding="utf-8") as f:
        msgs = [parse_message(line) for line in f]  # every line must be contract-valid
    return p, summary, msgs


@unittest.skipUnless(HAVE_ASSETS, "test_assets/yolo_world_ego.pt or testvideo.mp4 missing")
class TestTestvideoSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        # 9 s covers the first motion-settled trigger at frame 212 (t = 7.07 s).
        cls.p, cls.summary, cls.msgs = run_pipeline(cls.tmp.name, session_id="run-smoke-01", max_seconds=9.0,
                                                    vlm_on=("object_disappeared", "scene_change"))
        cls.by_id = {m.msg_id: m for m in cls.msgs}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def of(self, msg_type, **match):
        return [m for m in self.msgs if m.msg_type == msg_type
                and all(getattr(m, k) == v for k, v in match.items())]

    def test_all_message_types_and_session(self):
        self.assertTrue(self.of("observation") and self.of("event") and self.of("sensor_status"))
        self.assertEqual({m.session_id for m in self.msgs}, {"run-smoke-01"})
        self.assertEqual(len({m.msg_id for m in self.msgs}), len(self.msgs))

    def test_detector_observations(self):
        fps = self.p.src.fps
        obs = [m for m in self.of("observation") if m.provenance == "observed"]
        self.assertGreater(len(obs), 30)
        for m in obs:
            self.assertEqual(m.source.component, "tracker")
            self.assertEqual(m.source.model, "yolo_world_ego.pt")
            self.assertAlmostEqual(m.video_t_s, round(m.frame_ref.frame_id / fps, 4))  # decision 3
            self.assertIsNone(m.t_capture_wall)
            self.assertIsNone(m.t_capture_mono_ns)
            for o in m.objects:
                self.assertIsInstance(o.track_id, int)
                self.assertIsNone(o.object_id)                 # decision 1
                self.assertIn(o.class_, CLASSES)               # decision 6; never 'person' (decision 4)
                self.assertEqual(o.confidence.kind, "detector_score")
                self.assertEqual(o.location.basis, "unknown")
        classes = {o.class_ for m in obs for o in m.objects}
        self.assertIn("bottle", classes)

    def test_event_triggered_frame_selection(self):
        scenes = self.of("event", event_type="scene_change")
        settled = [e for e in scenes if e.evidence["trigger_reason"] == "motion_settled"]
        self.assertEqual([e.frame_refs[0].frame_id for e in settled], [212])  # same as the prototype's run
        self.assertTrue(all(e.objects == [] for e in scenes))

    def test_only_settled_scenes_ask_the_vlm(self):
        scenes = self.of("event", event_type="scene_change")
        fallback = [e for e in scenes if e.evidence["trigger_reason"] == "continuous_motion_fallback"]
        self.assertTrue(fallback)                                    # still emitted as events ...
        self.assertFalse(any(e.vlm_requested for e in fallback))     # ... but never sent to the VLM
        fallback_ids = {e.msg_id for e in fallback}
        self.assertFalse([m for m in self.of("error") if m.related_msg_id in fallback_ids])  # no QUEUE_FULL
        self.assertTrue(all(e.vlm_requested for e in scenes if e.evidence["trigger_reason"] == "motion_settled"))

    def test_events_use_track_refs(self):
        for e in self.of("event"):
            if e.event_type != "scene_change":
                self.assertTrue(all(ref.startswith("track:") for ref in e.objects))
                self.assertTrue(e.dedup_key.startswith("track:"))

    def test_delayed_vlm_observations_keep_frame_time(self):
        vlm = [m for m in self.of("observation") if m.provenance == "vlm_interpreted"]
        requested = [e for e in self.of("event") if e.vlm_requested]
        self.assertTrue(requested)
        self.assertEqual(len(vlm), len(requested))  # every queued request was answered (fake VLM)
        for m in vlm:
            ev = self.by_id[m.request_ref]
            self.assertTrue(ev.vlm_requested)
            self.assertEqual(m.source.component, "vlm")
            self.assertAlmostEqual(m.video_t_s, round(m.frame_ref.frame_id / self.p.src.fps, 4))
            self.assertTrue(os.path.isfile(os.path.join(self.p.run_dir, m.frame_ref.image_uri)))
            self.assertGreater(m.t_sent_wall, ev.t_sent_wall)
            for o in m.objects:
                self.assertIsNone(o.confidence)

    def test_jsonl_and_summary_files(self):
        with open(os.path.join(self.p.run_dir, "summary.json"), encoding="utf-8") as f:
            s = json.load(f)
        self.assertEqual(s["messages"]["observation"], len(self.of("observation")))
        self.assertTrue(os.path.isfile(os.path.join(self.p.run_dir, "debug.jsonl")))

    def test_nothing_after_end_of_video(self):
        end = self.summary["video_seconds_processed"]
        for e in self.of("event", event_type="object_disappeared"):
            self.assertLessEqual(e.evidence["decided_at_video_t_s"], end)


@unittest.skipUnless(HAVE_ASSETS, "test_assets/yolo_world_ego.pt or testvideo.mp4 missing")
class TestCameraGapSmoke(unittest.TestCase):
    def test_gap_is_reported_and_not_a_disappearance(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, summary, msgs = run_pipeline(tmp, session_id="run-smoke-gap", max_seconds=4.0, gaps=[(1.5, 3.0)],
                                            vlm=False)
        statuses = [(m.video_t_s, m.camera.state) for m in msgs if m.msg_type == "sensor_status"
                    and m.source.component == "capture"]
        self.assertEqual([s for _, s in statuses], ["disconnected", "ok"])
        self.assertAlmostEqual(statuses[0][0], 1.5, places=1)
        self.assertIn("CAMERA_DISCONNECTED", [m.code for m in msgs if m.msg_type == "error"])
        obs_times = [m.video_t_s for m in msgs if m.msg_type == "observation"]
        self.assertFalse([t for t in obs_times if 1.5 <= t < 3.0])  # nothing "seen" during the gap
        self.assertFalse([m for m in msgs if m.msg_type == "event" and m.event_type == "object_disappeared"])
        self.assertEqual(summary["gap_frames"], 45)


if __name__ == "__main__":
    unittest.main()
