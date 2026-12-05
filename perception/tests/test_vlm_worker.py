"""VLM worker with fake VLM functions (no Ollama): delayed results keep the frame's time and request_ref."""
import json
import threading
import time
import unittest

import perception  # noqa: F401
from perception.emitter import DebugLog, Emitter, MemorySink
from perception.vlm_worker import VlmJob, VlmWorker, classify_error
from shared.schemas import parse_message


def general_fake(delay=0.0, result=None):
    def fn(path):
        time.sleep(delay)
        return result or {"observations": [
            {"object_name": "black water bottle", "location": "on the wooden table", "description": "tall"},
            {"object_name": "blue mug", "location": "on the desk", "description": ""}], "worn_items": []}
    return fn


def raising(exc):
    def fn(*a):
        raise exc
    return fn


def verify_fake(path, name):
    return {"valid": True, "visible": True, "object_name": name, "state": "held/carried",
            "location": "held by a person", "evidence": "in her right hand"}


class Base(unittest.TestCase):
    def make(self, analyze=None, verify=verify_fake, maxsize=4):
        self.sink, self.debug = MemorySink(), DebugLog()
        self.em = Emitter("run-test", self.sink)
        self.w = VlmWorker(self.em, self.debug, analyze_fn=analyze or general_fake(), verify_fn=verify,
                           maxsize=maxsize)
        return self.w

    def messages(self):
        return [parse_message(line) for line in self.sink.lines]

    def tearDown(self):
        if hasattr(self, "w"):
            self.w.stop(wait_s=2)


class TestDelayedResults(Base):
    def test_general_job_preserves_capture_time_and_request_ref(self):
        w = self.make(analyze=general_fake(delay=0.3))
        sent_before = self.em._clock()
        w.submit(VlmJob("ev-000007", 212, 7.0713, "f212.jpg", image_uri="frames/f000212.jpg",
                        visible_tracks=[(17, "bottle"), (3, "book")]))
        self.assertEqual(self.sink.lines, [])          # not waited for: nothing yet
        self.assertEqual(w.stop(wait_s=5), [])
        (obs,) = self.messages()
        self.assertEqual((obs.msg_type, obs.provenance, obs.source.component), ("observation", "vlm_interpreted", "vlm"))
        self.assertEqual(obs.video_t_s, 7.0713)        # original frame time, not the answer time
        self.assertEqual(obs.request_ref, "ev-000007")
        self.assertEqual(obs.frame_ref.frame_id, 212)
        self.assertEqual(obs.frame_ref.image_uri, "frames/f000212.jpg")
        self.assertGreater(obs.t_sent_wall, sent_before)  # sent later
        self.assertEqual([(o.track_id, o.class_) for o in obs.objects], [(17, "bottle")])
        self.assertIsNone(obs.objects[0].confidence)   # no detector score copied into VLM output
        self.assertIsNone(obs.objects[0].object_id)
        unmatched = [e for e in self.debug.entries if e["kind"] == "vlm_unmatched"]
        self.assertEqual(unmatched[0]["reason"], "no_unique_track_of_class")  # the mug stays local

    def test_targeted_job_held(self):
        w = self.make()
        w.submit(VlmJob("ev-000002", 330, 11.0, "f.jpg", mode="targeted", target=(17, "bottle")))
        w.stop(wait_s=5)
        (obs,) = self.messages()
        o = obs.objects[0]
        self.assertEqual((o.track_id, o.state, o.location.relation, o.location.basis), (17, "held", "HELD", "vlm_text"))

    def test_main_loop_is_not_blocked(self):
        w = self.make(analyze=general_fake(delay=0.5))
        t0 = time.monotonic()
        for i in range(3):
            self.assertTrue(w.has_capacity())
            w.submit(VlmJob(f"ev-{i}", i, float(i), "f.jpg"))
        self.assertLess(time.monotonic() - t0, 0.1)
        self.assertEqual(w.stop(wait_s=5), [])
        self.assertEqual(len(self.messages()), 3)


class TestQueueAndErrors(Base):
    def test_bounded_queue(self):
        gate = threading.Event()
        w = self.make(analyze=lambda p: (gate.wait(5), {"observations": []})[1], maxsize=2)
        w.submit(VlmJob("ev-1", 1, 0.1, "f.jpg"))
        time.sleep(0.2)                                # worker picks job 1 and blocks
        w.submit(VlmJob("ev-2", 2, 0.2, "f.jpg"))
        w.submit(VlmJob("ev-3", 3, 0.3, "f.jpg"))
        self.assertFalse(w.has_capacity())             # queue full -> caller emits QUEUE_FULL instead
        self.assertEqual(w.status()["state"], "busy")
        gate.set()
        self.assertEqual(w.stop(wait_s=5), [])

    def test_abandoned_at_shutdown_and_late_answer_dropped(self):
        gate = threading.Event()
        w = self.make(analyze=lambda p: (gate.wait(5), {"observations": []})[1])
        w.submit(VlmJob("ev-1", 1, 0.1, "f.jpg"))
        abandoned = w.stop(wait_s=0.3)
        self.assertEqual([j.request_ref for j in abandoned], ["ev-1"])
        gate.set()                                     # the slow answer arrives after shutdown
        time.sleep(0.3)
        self.assertEqual(self.sink.lines, [])          # ... and is never emitted
        self.assertIn("vlm_late_answer_dropped", [e["kind"] for e in self.debug.entries])

    def _error_for(self, exc):
        w = self.make(analyze=raising(exc))
        w.submit(VlmJob("ev-000009", 50, 1.668, "f.jpg"))
        w.stop(wait_s=5)
        (err,) = self.messages()
        self.assertEqual((err.msg_type, err.related_msg_id, err.video_t_s, err.recoverable),
                         ("error", "ev-000009", 1.668, True))
        return err.code

    def test_bad_json(self):
        self.assertEqual(self._error_for(ValueError("The VLM did not return valid JSON.")), "VLM_BAD_JSON")

    def test_timeout(self):
        self.assertEqual(self._error_for(TimeoutError("read timed out")), "VLM_TIMEOUT")

    def test_unavailable(self):
        self.assertEqual(self._error_for(ConnectionError("refused")), "VLM_UNAVAILABLE")

    def test_classify_httpx_timeout(self):
        import httpx
        self.assertEqual(classify_error(httpx.ReadTimeout("x")), "VLM_TIMEOUT")
        self.assertEqual(classify_error(httpx.ConnectError("x")), "VLM_UNAVAILABLE")
        self.assertEqual(classify_error(KeyError("x")), "INTERNAL")

    def test_disabled_worker(self):
        self.sink, self.debug = MemorySink(), DebugLog()
        self.w = VlmWorker(Emitter("s", self.sink), self.debug, enabled=False)
        self.assertFalse(self.w.has_capacity())
        self.assertEqual(self.w.status(), {"state": "disabled"})


if __name__ == "__main__":
    unittest.main()
