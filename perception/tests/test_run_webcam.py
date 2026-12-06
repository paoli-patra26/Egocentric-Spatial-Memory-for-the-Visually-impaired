"""Live pipeline (Pipeline + WebcamSource) with a mocked camera: no physical webcam, no Ollama.

Checks the contract output of a live session: capture times (t_capture_mono_ns + t_capture_wall, never
video_t_s), live evidence fields, events, async VLM answers, disconnects, clean shutdown and JSONL round trip.
"""
import json
import os
import tempfile
import threading
import time
import unittest

import cv2
import numpy as np

import perception
from perception.adapters import CLASSES
from perception.online_tracker import Det, TrackLifecycle
from perception.run_video import Pipeline
from perception.tests.test_webcam import Opener
from perception.webcam import WebcamSource
from shared.schemas import parse_message, to_json

LIVE_KEYS = {"t_capture_mono_ns", "t_capture_wall"}
BOTTLE = [0.40, 0.40, 0.50, 0.60]
CUP = [0.10, 0.60, 0.25, 0.75]


class StillCamera:
    """A camera that delivers a constant grey image every `period_s` (no scene motion); can fail on cue."""

    def __init__(self, period_s=0.02, fail_after=None, fail_for=0):
        self.period_s, self.fail_after, self.fail_for = period_s, fail_after, fail_for
        self.reads, self.released = 0, False

    def isOpened(self):
        return not self.released

    def read(self):
        n = self.reads
        self.reads += 1
        time.sleep(self.period_s)
        if self.fail_after is not None and self.fail_after <= n < self.fail_after + self.fail_for:
            return False, None
        return True, np.full((48, 64, 3), 120, np.uint8)

    def get(self, prop):
        return 0.0

    def release(self):
        self.released = True


class ScriptedTracker:
    """Fake detector+tracker: bottle (track 7) visible for the first `bottle_s` seconds, cup (track 9) always."""
    model_name = "fake-tracker"

    def __init__(self, bottle_s=1.0):
        self.bottle_s, self.t0 = bottle_s, None

    def step(self, image):
        now = time.monotonic()
        self.t0 = self.t0 or now
        dets = [Det(9, "cup", 0.7, CUP)]
        if now - self.t0 < self.bottle_s:
            dets.append(Det(7, "bottle", 0.8, BOTTLE))
        return dets, []


def fake_verify(path, name):
    time.sleep(0.05)
    return {"valid": True, "visible": True, "object_name": name, "state": "resting",
            "location": "on the wooden table", "evidence": f"a {name} is visible"}


def fake_analyze(path):
    return {"observations": [], "worn_items": []}


def short_lifecycle():
    return TrackLifecycle(grace_s=0.6, min_disappear_samples=3, min_confirm_samples=2)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    return lines, [parse_message(line) for line in lines]


def run_live(tmp, camera, max_seconds, source_kw=None, **kw):
    src = WebcamSource(open_fn=Opener([camera] if not isinstance(camera, list) else camera),
                       max_seconds=max_seconds, **(source_kw or {}))
    p = Pipeline(source=src, runs_dir=tmp, session_id=kw.pop("session_id", "run-live-test"), stride=1,
                 log=lambda *a: None, status_every_s=0.5, **kw)
    summary = p.run()
    lines, msgs = read_jsonl(summary["messages_path"])
    return p, summary, lines, msgs


class TestLiveSession(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.cam = StillCamera()
        cls.p, cls.summary, cls.lines, cls.msgs = run_live(
            cls.tmp.name, cls.cam, 2.5, tracker=ScriptedTracker(bottle_s=1.0), lifecycle=short_lifecycle(),
            analyze_fn=fake_analyze, verify_fn=fake_verify, vlm_wait_s=5.0)
        cls.by_id = {m.msg_id: m for m in cls.msgs}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def of(self, msg_type, **match):
        return [m for m in self.msgs if m.msg_type == msg_type and all(getattr(m, k) == v for k, v in match.items())]

    def test_every_message_has_live_capture_time_and_no_video_time(self):
        self.assertTrue(self.msgs)
        for m in self.msgs:
            self.assertIsNone(m.video_t_s, m.msg_id)
            self.assertIsInstance(m.t_capture_mono_ns, int)
            self.assertTrue(m.t_capture_wall and m.t_capture_wall.endswith("Z"))
            self.assertTrue(m.t_sent_wall)

    def test_jsonl_round_trip_is_lossless(self):
        for line, m in zip(self.lines, self.msgs):
            self.assertEqual(json.loads(to_json(m)), json.loads(line))
            self.assertNotIn("video_t_s", json.loads(line))

    def test_detector_observations_and_consistent_track_ids(self):
        obs = [m for m in self.of("observation") if m.provenance == "observed"]
        self.assertGreater(len(obs), 10)
        monos = [m.t_capture_mono_ns for m in obs]
        self.assertEqual(monos, sorted(monos))                     # one camera clock, in capture order
        self.assertEqual({o.track_id for m in obs for o in m.objects}, {7, 9})
        for m in obs:
            for o in m.objects:
                self.assertEqual(o.class_, {7: "bottle", 9: "cup"}[o.track_id])
                self.assertEqual(o.confidence.kind, "detector_score")

    def test_events_with_live_evidence_fields(self):
        appeared = self.of("event", event_type="object_appeared")
        self.assertEqual(sorted(e.objects[0] for e in appeared), ["track:7", "track:9"])
        for e in appeared:
            self.assertIn("confirmed_at_mono_ns", e.evidence)
            self.assertNotIn("confirmed_at_video_t_s", e.evidence)
            self.assertGreaterEqual(e.evidence["confirmed_at_mono_ns"], e.t_capture_mono_ns)  # first seen <= confirmed
        dis = self.of("event", event_type="object_disappeared")
        self.assertEqual([e.objects for e in dis], [["track:7"]])
        ev = dis[0].evidence
        self.assertEqual(ev["track_end"], "uncertain_disappearance")
        self.assertGreaterEqual(ev["missing_s"], 0.6)
        self.assertGreater(ev["decided_at_mono_ns"], dis[0].t_capture_mono_ns)  # decided after last seen
        self.assertFalse({"missing_video_s", "decided_at_video_t_s"} & set(ev))
        # the event's capture time is the last observation that contained track 7
        last_seen = max(m.t_capture_mono_ns for m in self.of("observation", provenance="observed")
                        if any(o.track_id == 7 for o in m.objects))
        self.assertEqual(dis[0].t_capture_mono_ns, last_seen)

    def test_async_vlm_answer_keeps_the_frame_capture_time(self):
        dis = self.of("event", event_type="object_disappeared")[0]
        self.assertTrue(dis.vlm_requested)
        answers = [m for m in self.of("observation") if m.request_ref == dis.msg_id]
        self.assertEqual(len(answers), 1)
        a = answers[0]
        self.assertEqual(a.provenance, "vlm_interpreted")
        self.assertEqual((a.t_capture_mono_ns, a.t_capture_wall), (dis.t_capture_mono_ns, dis.t_capture_wall))
        self.assertGreater(a.t_sent_wall, dis.t_sent_wall)
        self.assertTrue(os.path.isfile(os.path.join(self.p.run_dir, a.frame_ref.image_uri)))

    def test_status_and_measured_metrics(self):
        st = self.of("sensor_status")
        self.assertTrue(st)
        self.assertTrue(all(m.camera.state == "ok" for m in st))
        live = self.summary["live"]
        self.assertGreater(live["frames"]["captured"], 20)
        self.assertEqual(live["frames"]["processed"], self.summary["tracked_samples"])
        self.assertLessEqual(live["buffer"]["max_fill"], 2)
        self.assertGreater(live["capture_fps"], 10)
        self.assertEqual(live["processing_ms"]["n"], live["frames"]["processed"])
        self.assertIsNotNone(live["capture_to_output_latency_ms"]["p95"])
        self.assertEqual(live["vlm"]["requested"], 1)
        self.assertEqual(live["vlm"]["answered"], 1)
        self.assertEqual(live["vlm"]["request_to_answer_ms"]["n"], 1)
        self.assertTrue(self.cam.released)


class TestLiveDisconnect(unittest.TestCase):
    def test_gap_is_reported_and_is_not_a_disappearance(self):
        with tempfile.TemporaryDirectory() as tmp:
            cam1 = StillCamera(fail_after=25, fail_for=10 ** 6)        # unplugged after ~0.5 s
            cam2 = StillCamera()                                        # plugged back in
            p, summary, _, msgs = run_live(
                tmp, [cam1, cam2], 3.5, source_kw=dict(fail_reads=3, stall_timeout_s=0.2,
                                                       reconnect_initial_s=1.2, reconnect_max_s=1.2),
                tracker=ScriptedTracker(bottle_s=10.0), lifecycle=short_lifecycle(), vlm=False)
        cap = [(m.camera.state, m.t_capture_mono_ns) for m in msgs
               if m.msg_type == "sensor_status" and m.source.component == "capture"]
        self.assertEqual([s for s, _ in cap], ["disconnected", "ok"])
        self.assertIn("CAMERA_DISCONNECTED", [m.code for m in msgs if m.msg_type == "error"])
        self.assertFalse([m for m in msgs if m.msg_type == "event" and m.event_type == "object_disappeared"])
        obs_times = [m.t_capture_mono_ns for m in msgs if m.msg_type == "observation"]
        self.assertFalse([t for t in obs_times if cap[0][1] < t < cap[1][1] - 1])  # nothing seen in the gap
        self.assertEqual(summary["live"]["camera_disconnects"], 1)
        self.assertEqual(summary["live"]["camera_reconnects"], 1)
        self.assertTrue(cam1.released and cam2.released)
        self.assertTrue(all(m.video_t_s is None for m in msgs))


class TestLiveShutdown(unittest.TestCase):
    def test_stop_with_pending_vlm_job_is_clean_and_reported(self):
        def slow_verify(path, name):
            time.sleep(3.0)
            return fake_verify(path, name)

        stopper = {}

        def on_frame(pipeline, frame):  # like pressing Q after ~0.8 s
            stopper.setdefault("t0", time.monotonic())
            if time.monotonic() - stopper["t0"] > 0.8:
                pipeline.stop_event.set()

        with tempfile.TemporaryDirectory() as tmp:
            cam = StillCamera()
            t0 = time.monotonic()
            p, summary, _, msgs = run_live(tmp, cam, 30.0, tracker=ScriptedTracker(bottle_s=10.0),
                                           lifecycle=short_lifecycle(), analyze_fn=fake_analyze,
                                           verify_fn=slow_verify, vlm_on=("object_appeared",), vlm_wait_s=0.2,
                                           on_frame=on_frame)
            took = time.monotonic() - t0
            time.sleep(3.2)  # let the slow VLM call finish: its late answer must be dropped, not written
            lines_after, _ = read_jsonl(summary["messages_path"])
        self.assertLess(took, 4.0)
        self.assertTrue(cam.released)
        self.assertFalse(p.src._thread.is_alive())
        appeared = [m for m in msgs if m.msg_type == "event" and m.event_type == "object_appeared"]
        requested = {m.msg_id for m in appeared if m.vlm_requested}
        self.assertTrue(requested)
        timeouts = [m for m in msgs if m.msg_type == "error" and m.code == "VLM_TIMEOUT"]
        self.assertTrue({m.related_msg_id for m in timeouts} <= requested)
        answered = {m.request_ref for m in msgs if m.msg_type == "observation" and m.request_ref}
        self.assertEqual(answered | {m.related_msg_id for m in timeouts}, requested)  # every request answered once
        for m in timeouts:
            ev = next(e for e in appeared if e.msg_id == m.related_msg_id)
            self.assertIsNone(m.video_t_s)
            self.assertIsNotNone(m.t_capture_mono_ns)
            self.assertGreaterEqual(m.t_capture_mono_ns, ev.t_capture_mono_ns)  # the frame that was sent
        self.assertEqual(len(lines_after), len(msgs))


HAVE_ASSETS = os.path.isfile(perception.DEFAULT_WEIGHTS) and os.path.isfile(perception.DEFAULT_VIDEO)


class VideoAsCamera:
    """Feeds test video frames through the webcam interface at ~30 fps (a stand-in for a real camera)."""

    def __init__(self, path, start_s=0.0):
        self.cap = cv2.VideoCapture(path)
        self.cap.set(cv2.CAP_PROP_POS_MSEC, start_s * 1000)
        self.released = False

    def isOpened(self):
        return not self.released

    def read(self):
        time.sleep(1 / 30)
        return self.cap.read()

    def get(self, prop):
        return self.cap.get(prop)

    def release(self):
        self.released = True
        self.cap.release()


@unittest.skipUnless(HAVE_ASSETS, "test_assets/yolo_world_ego.pt or testvideo.mp4 missing")
class TestRealTrackerOnLiveFrames(unittest.TestCase):
    def test_yolo_bytetrack_through_the_live_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            p, summary, lines, msgs = run_live(tmp, VideoAsCamera(perception.DEFAULT_VIDEO, start_s=0.0), 6.0,
                                               imgsz=640, vlm=False)
        obs = [m for m in msgs if m.msg_type == "observation"]
        self.assertTrue(obs)
        self.assertEqual(p.det_src["model"], "yolo_world_ego.pt")
        seq = [{o.track_id for o in m.objects} for m in obs]
        for m in obs:
            self.assertIsNone(m.video_t_s)
            for o in m.objects:
                self.assertIn(o.class_, CLASSES)
        # at least one track id is kept across 3 consecutive observations (ByteTrack state persists)
        self.assertTrue(any(a & b & c for a, b, c in zip(seq, seq[1:], seq[2:])))
        self.assertGreater(summary["live"]["frames"]["dropped_total"], 0)  # CPU YOLO is slower than 30 fps


if __name__ == "__main__":
    unittest.main()
