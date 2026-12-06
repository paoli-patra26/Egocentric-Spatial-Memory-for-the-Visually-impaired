"""Live reliability: VLM priority/throttling, exactly-once terminal results, graceful shutdown (Q, Ctrl+C, errors).

No webcam and no Ollama: fake camera, scripted tracker, scripted scene trigger and fake VLM functions.
"""
import json
import os
import random
import signal
import tempfile
import threading
import time
import unittest
from collections import Counter
from unittest import mock

import perception  # noqa: F401
from perception import run_webcam
from perception.emitter import DebugLog, Emitter, MemorySink
from perception.tests.test_run_webcam import ScriptedTracker, StillCamera, short_lifecycle
from perception.tests.test_vlm_worker import general_fake, verify_fake
from perception.tests.test_webcam import Opener
from perception.vlm_worker import (ACCEPTED, ACCEPTED_PREEMPTING, HIGH, LOW, REJECTED_BUSY, REJECTED_CLOSED,
                                   REJECTED_FULL, VlmJob, VlmWorker)
from perception.webcam import WebcamSource
from shared.schemas import parse_message


# ------------------------------------------------------------------ helpers
def job(ref, mode="general", t=1.0):
    target = (7, "bottle") if mode == "targeted" else None
    return VlmJob(ref, 30, t, "f.jpg", image_uri="frames/f.jpg", mode=mode, target=target)


def terminal_results(messages):
    """request_ref -> number of terminal messages (VLM observation, or error related to the request)."""
    c = Counter()
    for m in messages:
        if m.msg_type == "observation" and m.request_ref:
            c[m.request_ref] += 1
        elif m.msg_type == "error" and m.related_msg_id:
            c[m.related_msg_id] += 1
    return c


class Gate:
    """A VLM function that blocks until released, recording the order of calls."""

    def __init__(self):
        self.release, self.calls, self.started = threading.Event(), [], threading.Event()

    def analyze(self, path):
        self.calls.append(("general", path))
        self.started.set()
        self.release.wait(5)
        return {"observations": [], "worn_items": []}

    def verify(self, path, name):
        self.calls.append(("targeted", path))
        self.started.set()
        self.release.wait(5)
        return verify_fake(path, name)


class WorkerBase(unittest.TestCase):
    def make(self, maxsize=4, priority=True, analyze=None, verify=None):
        self.sink, self.debug = MemorySink(), DebugLog()
        self.em = Emitter("run-test", self.sink)
        self.w = VlmWorker(self.em, self.debug, analyze_fn=analyze or general_fake(), verify_fn=verify or verify_fake,
                           maxsize=maxsize, priority=priority)
        return self.w

    def messages(self):
        return [parse_message(line) for line in self.sink.lines]

    def tearDown(self):
        if hasattr(self, "gate"):
            self.gate.release.set()
        if hasattr(self, "w"):
            self.w.stop(wait_s=2)


# ------------------------------------------------------------------ priority and saturation
class TestPriority(WorkerBase):
    def blocked_worker(self, maxsize=4, priority=True):
        self.gate = Gate()
        w = self.make(maxsize=maxsize, priority=priority, analyze=self.gate.analyze, verify=self.gate.verify)
        w.submit(job("ev-busy", "targeted"), HIGH)  # occupies the VLM
        self.assertTrue(self.gate.started.wait(2))
        return w

    def test_disappearance_is_served_before_a_waiting_scene(self):
        w = self.blocked_worker()
        self.assertEqual(w.admission(LOW), (True, ACCEPTED))       # nothing waiting -> scene accepted
        w.submit(VlmJob("ev-scene", 1, 1.0, "scene.jpg"), LOW)
        self.assertEqual(w.admission(HIGH), (True, ACCEPTED))
        w.submit(VlmJob("ev-gone", 2, 2.0, "gone.jpg", mode="targeted", target=(7, "bottle")), HIGH)
        self.gate.release.set()
        self.assertEqual(w.stop(wait_s=5), [])
        self.assertEqual([p for _, p in self.gate.calls], ["f.jpg", "gone.jpg", "scene.jpg"])

    def test_scene_not_accepted_while_object_work_waits(self):
        w = self.blocked_worker()
        w.submit(job("ev-gone", "targeted"), HIGH)
        self.assertEqual(w.admission(LOW), (False, REJECTED_BUSY))
        self.assertEqual(w.admission(HIGH), (True, ACCEPTED))

    def test_object_event_preempts_waiting_scene_when_full(self):
        w = self.blocked_worker(maxsize=2)
        w.submit(job("ev-scene"), LOW)
        w.submit(job("ev-gone-1", "targeted"), HIGH)
        self.assertEqual(w.admission(HIGH), (True, ACCEPTED_PREEMPTING))
        w.submit(job("ev-gone-2", "targeted"), HIGH)
        self.gate.release.set()
        self.assertEqual(w.stop(wait_s=5), [])
        msgs = self.messages()
        pre = [m for m in msgs if m.msg_type == "error"]
        self.assertEqual([(m.code, m.related_msg_id) for m in pre], [("QUEUE_FULL", "ev-scene")])
        answered = {m.request_ref for m in msgs if m.msg_type == "observation"}
        self.assertEqual(answered, {"ev-busy", "ev-gone-1", "ev-gone-2"})
        self.assertEqual(set(terminal_results(msgs).values()), {1})     # exactly once each
        self.assertEqual(w.preempted, 1)

    def test_queue_saturated_with_object_events_rejects(self):
        w = self.blocked_worker(maxsize=2)
        w.submit(job("ev-1", "targeted"), HIGH)
        w.submit(job("ev-2", "targeted"), HIGH)
        self.assertEqual(w.admission(HIGH), (False, REJECTED_FULL))
        self.assertEqual(w.admission(LOW), (False, REJECTED_BUSY))
        with self.assertRaises(RuntimeError):
            w.submit(job("ev-3", "targeted"), HIGH)
        self.assertEqual(w.max_queue_depth, 2)

    def test_without_priority_the_queue_is_fifo_as_before(self):
        w = self.blocked_worker(priority=False)
        w.submit(VlmJob("ev-scene", 1, 1.0, "scene.jpg"), LOW)
        self.assertEqual(w.admission(LOW), (True, ACCEPTED))          # old behaviour: any free slot
        w.submit(VlmJob("ev-gone", 2, 2.0, "gone.jpg", mode="targeted", target=(7, "bottle")), HIGH)
        self.gate.release.set()
        w.stop(wait_s=5)
        self.assertEqual([p for _, p in self.gate.calls], ["f.jpg", "scene.jpg", "gone.jpg"])


# ------------------------------------------------------------------ shutdown and exactly-once
class TestExactlyOnce(WorkerBase):
    def test_pending_requests_are_returned_at_deadline_and_late_answer_is_dropped(self):
        self.gate = Gate()
        w = self.make(analyze=self.gate.analyze, verify=self.gate.verify)
        w.submit(job("ev-inflight"), LOW)
        self.assertTrue(self.gate.started.wait(2))
        w.submit(job("ev-waiting", "targeted"), HIGH)
        t0 = time.monotonic()
        abandoned = w.stop(wait_s=0.3)
        self.assertLess(time.monotonic() - t0, 2.0)
        self.assertEqual(sorted(j.request_ref for j in abandoned), ["ev-inflight", "ev-waiting"])
        self.assertEqual(w.admission(HIGH), (False, REJECTED_CLOSED))   # no new requests after stop
        self.gate.release.set()                                          # the in-flight answer arrives late
        time.sleep(0.3)
        self.assertEqual(self.sink.lines, [])                            # ... and is never emitted
        self.assertIn("vlm_late_answer_dropped", [e["kind"] for e in self.debug.entries])

    def test_abort_event_ends_the_wait_immediately(self):
        self.gate = Gate()
        w = self.make(analyze=self.gate.analyze, verify=self.gate.verify)
        w.submit(job("ev-1"), LOW)
        abort, ticks = threading.Event(), []
        threading.Timer(0.2, abort.set).start()
        t0 = time.monotonic()
        abandoned = w.stop(wait_s=30, abort=abort, on_tick=lambda n, left: ticks.append(n), tick_s=0.05)
        self.assertLess(time.monotonic() - t0, 2.0)
        self.assertEqual([j.request_ref for j in abandoned], ["ev-1"])
        self.assertTrue(ticks and ticks[0] == 1)

    def test_race_between_answer_and_timeout_never_gives_two_results(self):
        rng = random.Random(7)
        for i in range(25):
            delays = [rng.uniform(0.0, 0.02) for _ in range(4)]
            calls = iter(delays)
            w = self.make(analyze=lambda p: (time.sleep(next(calls, 0.0)), {"observations": []})[1])
            refs = [f"ev-{i}-{k}" for k in range(4)]
            for r in refs:
                w.submit(job(r), HIGH)
            abandoned = w.stop(wait_s=rng.uniform(0.0, 0.05))
            for j in abandoned:  # what the pipeline does with them
                self.em.emit("error", {"component": "vlm"}, j.capture_fields(), code="VLM_TIMEOUT",
                             severity="warning", recoverable=True, related_msg_id=j.request_ref)
            time.sleep(0.05)     # let any late answer try to slip in
            counts = terminal_results(self.messages())
            self.assertEqual({r: counts[r] for r in refs}, {r: 1 for r in refs}, f"iteration {i}")


# ------------------------------------------------------------------ live pipeline
class SceneEvery:
    """Scripted EventTriggerStateMachine: a motion_settled trigger every `period_s` seconds of session time."""

    def __init__(self, period_s):
        self.period_s, self.next_t = period_s, None

    def update(self, image, current_time=None):
        t = current_time
        if self.next_t is None:
            self.next_t = t + self.period_s
        if t >= self.next_t:
            self.next_t = t + self.period_s
            return {"should_trigger": True, "trigger_reason": "motion_settled", "step_change_score": 1.0,
                    "baseline_change_score": 20.0, "peak_change_score": 30.0}
        return {"should_trigger": False}


def live_argv(tmp, *extra):
    return ["--runs-dir", tmp, "--session-id", "run-live-rel", "--no-window", *extra]


def run_built(tmp, argv_extra=(), camera=None, tracker=None, analyze=None, verify=None, controls=None,
              trigger=None, max_seconds=None, source_kw=None):
    source = WebcamSource(open_fn=Opener([camera or StillCamera()]), max_seconds=max_seconds, **(source_kw or {}))
    pipeline, controls = run_webcam.build(live_argv(tmp, *argv_extra), source=source,
                                          tracker=tracker or ScriptedTracker(bottle_s=1.0),
                                          analyze_fn=analyze or general_fake(), verify_fn=verify or verify_fake,
                                          controls=controls)
    pipeline.lifecycle = short_lifecycle()
    pipeline.log = lambda *a, **k: None
    if trigger is not None:
        pipeline.trigger = trigger
    return pipeline, controls


def load(pipeline):
    path = os.path.join(pipeline.run_dir, "messages.jsonl")
    with open(path, encoding="utf-8") as f:
        msgs = [parse_message(line) for line in f]
    with open(os.path.join(pipeline.run_dir, "summary.json"), encoding="utf-8") as f:
        return msgs, json.load(f)


class TestLiveVlmPolicy(unittest.TestCase):
    def test_scene_requests_are_throttled_and_disappearance_still_gets_the_vlm(self):
        slow_scene = general_fake(delay=0.4)
        with tempfile.TemporaryDirectory() as tmp:
            p, _ = run_built(tmp, ["--scene-vlm-interval-s", "1.0", "--vlm-queue", "1"], analyze=slow_scene,
                             trigger=SceneEvery(0.15), max_seconds=3.0)
            p.run()
            msgs, summary = load(p)
            with open(os.path.join(p.run_dir, "debug.jsonl"), encoding="utf-8") as f:
                debug = [json.loads(line) for line in f]
        scenes = [m for m in msgs if m.msg_type == "event" and m.event_type == "scene_change"]
        asked = [m.t_capture_mono_ns for m in scenes if m.vlm_requested]
        self.assertGreater(len(scenes), 8)                                  # all scene events still emitted
        self.assertTrue(asked)
        self.assertTrue(all((b - a) / 1e9 >= 1.0 for a, b in zip(asked, asked[1:])))   # <= 1 per interval
        self.assertGreater(summary["vlm_decisions"].get("scene_throttled", 0), 0)
        dis = [m for m in msgs if m.msg_type == "event" and m.event_type == "object_disappeared"]
        self.assertEqual(len(dis), 1)
        self.assertTrue(dis[0].vlm_requested)                               # object event never starved
        self.assertNotIn(dis[0].msg_id, {m.related_msg_id for m in msgs if m.msg_type == "error"
                                         and m.code == "QUEUE_FULL"})
        kinds = {d.get("decision") for d in debug if d["kind"] == "vlm_admission"}
        self.assertIn("scene_throttled", kinds)
        self.assertTrue(all("queue_depth" in d for d in debug if d["kind"] == "vlm_admission"))
        counts = terminal_results(msgs)
        requested = {m.msg_id for m in msgs if m.msg_type == "event" and m.vlm_requested}
        self.assertEqual({r: counts[r] for r in requested}, {r: 1 for r in requested})


class IdReuseTracker:
    """Replays the live 'track 32' situation, then a real disappearance and a genuine return of the same id."""
    model_name = "fake-tracker"
    OTHER = [0.7, 0.4, 0.8, 0.6]

    def __init__(self):
        self.t0 = None

    def step(self, image):
        from perception.online_tracker import Det
        now = time.monotonic()
        self.t0 = self.t0 or now
        t = now - self.t0
        b32 = Det(32, "bottle", 0.8, [0.40, 0.40, 0.50, 0.60])
        b41 = Det(41, "bottle", 0.8, self.OTHER)
        if t < 0.8:
            return [b32, b41], []
        if t < 1.8:
            return [b41], []          # 32 missing > grace while 41 visible -> cancelled
        if t < 2.5:
            return [b32, b41], []     # ByteTrack returns id 32 -> must be reopened, no 2nd object_appeared
        if t < 3.6:
            return [], []             # both really gone -> object_disappeared for 32 and 41
        return [b32], []              # id 32 genuinely back -> new appearance, episode 2


class TestTrackIdReuse(unittest.TestCase):
    def test_no_duplicate_appearance_and_unique_dedup_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            p, _ = run_built(tmp, ["--no-vlm"], tracker=IdReuseTracker(), max_seconds=4.6)
            p.run()
            msgs, summary = load(p)
            with open(os.path.join(p.run_dir, "debug.jsonl"), encoding="utf-8") as f:
                debug = [json.loads(line) for line in f]
        events = [m for m in msgs if m.msg_type == "event" and m.event_type != "scene_change"]
        keys = [m.dedup_key for m in events]
        self.assertEqual(len(keys), len(set(keys)), keys)            # every happening has its own dedup_key
        seq32 = [(m.event_type, m.dedup_key) for m in events if m.objects == ["track:32"]]
        self.assertEqual(seq32, [
            ("object_appeared", "track:32|object_appeared|unknown"),
            ("object_disappeared", "track:32|object_disappeared|unknown"),
            ("object_appeared", "track:32|object_appeared|unknown|episode:2"),
        ])
        second = [m for m in events if m.dedup_key.endswith("episode:2")][0]
        self.assertEqual(second.evidence["track_episode"], 2)
        self.assertNotIn("track_episode", events[0].evidence)       # first episode: unchanged format
        self.assertIn("track_reopened", [d["kind"] for d in debug])
        self.assertEqual(summary["reopened"], 1)


class TestGracefulShutdown(unittest.TestCase):
    def test_q_key_closes_window_times_out_pending_and_writes_summary(self):
        presses = {"n": 0}

        def key_fn():
            presses["n"] += 1
            return ord("q") if presses["n"] == 25 else -1

        def slow_verify(path, name):
            time.sleep(2.0)
            return verify_fake(path, name)

        controls = run_webcam.Controls(show_window=True, key_fn=key_fn, console_fn=lambda: False,
                                       out=lambda *a, **k: None)
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(run_webcam.cv2, "imshow") as imshow, \
                mock.patch.object(run_webcam.cv2, "destroyWindow") as destroy, \
                mock.patch.object(run_webcam.cv2, "getWindowProperty", return_value=1.0):
            p, _ = run_built(tmp, ["--vlm-wait-s", "0.3", "--vlm-on", "object_appeared"], verify=slow_verify,
                             tracker=ScriptedTracker(bottle_s=60), controls=controls)
            t0 = time.monotonic()
            p.run()
            took = time.monotonic() - t0
            msgs, summary = load(p)
        self.assertTrue(imshow.called)
        destroy.assert_called_once_with(run_webcam.WINDOW)                 # preview closed at once
        self.assertLess(took, 4.0)
        self.assertTrue(p.stop_event.is_set())
        requested = {m.msg_id for m in msgs if m.msg_type == "event" and m.vlm_requested}
        self.assertTrue(requested)
        counts = terminal_results(msgs)
        self.assertEqual({r: counts[r] for r in requested}, {r: 1 for r in requested})
        timeouts = [m for m in msgs if m.msg_type == "error" and m.code == "VLM_TIMEOUT"]
        self.assertEqual(summary["vlm_timeouts"], len(timeouts))
        self.assertGreater(len(timeouts), 0)
        self.assertIsNone(summary["shutdown"]["error"])
        self.assertTrue(p.src.stopped)

    def test_ctrl_c_twice_stops_and_skips_the_vlm_wait(self):
        def slow_verify(path, name):
            time.sleep(3.0)
            return verify_fake(path, name)

        sent = {"n": 0}

        def on_frame_then_ctrl_c(pipeline, frame):
            sent["n"] += 1
            if sent["n"] == 25:
                signal.raise_signal(signal.SIGINT)                          # real Ctrl+C signal

        controls = run_webcam.Controls(show_window=False, console_fn=lambda: False, out=lambda *a, **k: None)
        old = signal.getsignal(signal.SIGINT)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                p, _ = run_built(tmp, ["--vlm-wait-s", "30", "--vlm-on", "object_appeared"], verify=slow_verify,
                                 tracker=ScriptedTracker(bottle_s=60), controls=controls)
                controls.install_sigint(p)
                p.on_frame = on_frame_then_ctrl_c
                p.on_shutdown_tick = lambda pl, n, left: signal.raise_signal(signal.SIGINT)  # 2nd Ctrl+C
                t0 = time.monotonic()
                p.run()                                                     # no KeyboardInterrupt escapes
                took = time.monotonic() - t0
                msgs, summary = load(p)
        finally:
            signal.signal(signal.SIGINT, old)
        self.assertLess(took, 6.0)                                          # did not wait 30 s
        self.assertEqual(controls.quit_requests, 2)
        self.assertTrue(summary["shutdown"]["wait_aborted"])
        requested = {m.msg_id for m in msgs if m.msg_type == "event" and m.vlm_requested}
        counts = terminal_results(msgs)
        self.assertTrue(requested)
        self.assertEqual({r: counts[r] for r in requested}, {r: 1 for r in requested})
        self.assertTrue(all(m.code == "VLM_TIMEOUT" for m in msgs if m.msg_type == "error"))

    def test_error_during_processing_still_writes_summary_and_terminal_results(self):
        class Exploding(ScriptedTracker):
            calls = 0

            def step(self, image):
                Exploding.calls += 1
                if Exploding.calls == 30:
                    raise RuntimeError("detector crashed")
                return super().step(image)

        def slow_verify(path, name):
            time.sleep(2.0)
            return verify_fake(path, name)

        cam = StillCamera()
        with tempfile.TemporaryDirectory() as tmp:
            p, _ = run_built(tmp, ["--vlm-wait-s", "0.2", "--vlm-on", "object_appeared"], camera=cam,
                             tracker=Exploding(bottle_s=60), verify=slow_verify)
            with self.assertRaises(RuntimeError):
                p.run()
            msgs, summary = load(p)
        self.assertIn("detector crashed", summary["shutdown"]["error"])
        internal = [m for m in msgs if m.msg_type == "error" and m.code == "INTERNAL"]
        self.assertEqual(len(internal), 1)
        self.assertIsNone(internal[0].video_t_s)
        requested = {m.msg_id for m in msgs if m.msg_type == "event" and m.vlm_requested}
        counts = terminal_results(msgs)
        self.assertEqual({r: counts[r] for r in requested}, {r: 1 for r in requested})
        self.assertTrue(cam.released)

    def test_messages_are_on_disk_while_running(self):
        seen = []

        def peek(pipeline, frame):
            if len(seen) < 1 and pipeline.em.counts["observation"] >= 3:
                with open(os.path.join(pipeline.run_dir, "messages.jsonl"), encoding="utf-8") as f:
                    lines = f.read().splitlines()
                seen.append(len(lines))
                for line in lines:
                    parse_message(line)                                     # complete, valid lines only
                pipeline.stop_event.set()

        with tempfile.TemporaryDirectory() as tmp:
            p, _ = run_built(tmp, ["--no-vlm"])
            p.on_frame = peek
            p.run()
            msgs, summary = load(p)
        self.assertTrue(seen and seen[0] >= 3)
        self.assertEqual(sum(summary["messages"].values()), len(msgs))

    def test_camera_disconnect_then_quit_is_graceful(self):
        cam = StillCamera(fail_after=20, fail_for=10 ** 6)                  # unplugged, never comes back
        with tempfile.TemporaryDirectory() as tmp:
            p, _ = run_built(tmp, ["--no-vlm"], camera=cam, max_seconds=2.0,
                             source_kw=dict(fail_reads=3, stall_timeout_s=0.2, reconnect_initial_s=0.2,
                                        reconnect_max_s=0.2))
            p.run()
            msgs, summary = load(p)
        self.assertIn("CAMERA_DISCONNECTED", [m.code for m in msgs if m.msg_type == "error"])
        self.assertFalse([m for m in msgs if m.msg_type == "event" and m.event_type == "object_disappeared"])
        self.assertIsNone(summary["shutdown"]["error"])
        self.assertTrue(cam.released)


if __name__ == "__main__":
    unittest.main()
