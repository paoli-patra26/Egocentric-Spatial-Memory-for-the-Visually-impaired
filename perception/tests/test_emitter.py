"""Emitter: every message type is contract-valid, ids are unique, times follow decision 3, JSONL is valid."""
import json
import os
import tempfile
import threading
import unittest

import perception  # noqa: F401  (puts the repo root on sys.path)
from pydantic import ValidationError

from perception import adapters
from perception.emitter import DebugLog, Emitter, JsonlSink, MemorySink, make_session_id
from shared.schemas import parse_message

DET_SRC = {"component": "tracker", "model": "yolo_world_ego.pt"}


def _obs(em, t=7.071, frame=212):
    return em.emit("observation", DET_SRC, {"video_t_s": t}, provenance="observed",
                   frame_ref={"frame_id": frame},
                   objects=[adapters.detector_object(17, "bottle", 0.81, [0.41, 0.52, 0.47, 0.70])])


class TestEmitter(unittest.TestCase):
    def setUp(self):
        self.sink = MemorySink()
        self.em = Emitter("run-20261205-testvideo-01", self.sink)

    def test_all_four_types_are_valid(self):
        _obs(self.em)
        ev_id = self.em.next_id("event")
        self.em.emit("event", {"component": "event_engine", "model": "track-lifecycle-v1"}, {"video_t_s": 12.46},
                     msg_id=ev_id, event_type="object_disappeared",
                     dedup_key="track:17|object_disappeared|unknown", objects=["track:17"],
                     from_location=adapters.UNKNOWN_LOCATION, frame_refs=[{"frame_id": 370}],
                     evidence={"track_id": 17}, vlm_requested=True)
        self.em.emit("sensor_status", {"component": "monitor"}, {"video_t_s": 13.0},
                     camera={"state": "ok", "fps": 4.5, "dropped_frames": 0},
                     vlm={"state": "busy", "queue_depth": 1})
        self.em.emit("error", {"component": "vlm", "model": "qwen2.5vl:3b"}, {"video_t_s": 12.46},
                     code="VLM_TIMEOUT", severity="warning", recoverable=True, related_msg_id=ev_id)
        types = [parse_message(line).msg_type for line in self.sink.lines]
        self.assertEqual(types, ["observation", "event", "sensor_status", "error"])

    def test_video_time_only_and_real_send_time(self):
        _obs(self.em)
        msg = parse_message(self.sink.lines[0])
        self.assertEqual(msg.video_t_s, 7.071)
        self.assertIsNone(msg.t_capture_wall)       # never invented for prerecorded video
        self.assertIsNone(msg.t_capture_mono_ns)    # decode time is not capture time
        self.assertTrue(msg.t_sent_wall.endswith("Z"))
        raw = json.loads(self.sink.lines[0])
        self.assertNotIn("t_capture_wall", raw)
        self.assertNotIn("object_id", raw["objects"][0])  # decision 1
        self.assertEqual(raw["objects"][0]["class"], "bottle")  # alias, not class_

    def test_ids_unique_and_prefixed(self):
        for _ in range(3):
            _obs(self.em)
        reserved = self.em.next_id("event")
        ids = [json.loads(line)["msg_id"] for line in self.sink.lines]
        self.assertEqual(ids, ["obs-000001", "obs-000002", "obs-000003"])
        self.assertEqual(reserved, "ev-000001")

    def test_invalid_message_is_not_written(self):
        with self.assertRaises(ValidationError):
            self.em.emit("observation", {"component": "vlm", "model": "x"}, {"video_t_s": 1.0},
                         provenance="vlm_interpreted", objects=[])  # VLM without request_ref
        with self.assertRaises(ValidationError):
            self.em.emit("observation", DET_SRC, {}, provenance="observed")  # no capture time at all
        self.assertEqual(self.sink.lines, [])

    def test_thread_safe_ids(self):
        threads = [threading.Thread(target=lambda: [_obs(self.em) for _ in range(50)]) for _ in range(4)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        ids = [json.loads(line)["msg_id"] for line in self.sink.lines]
        self.assertEqual(len(ids), 200)
        self.assertEqual(len(set(ids)), 200)


class TestJsonlAndSession(unittest.TestCase):
    def test_jsonl_file_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "s", "messages.jsonl")
            em = Emitter("run-x", JsonlSink(path))
            _obs(em)
            _obs(em, t=7.171, frame=215)
            em.close()
            with open(path, encoding="utf-8") as f:
                lines = f.read().splitlines()
            self.assertEqual(len(lines), 2)
            self.assertEqual([parse_message(x).video_t_s for x in lines], [7.071, 7.171])

    def test_session_id_increments(self):
        with tempfile.TemporaryDirectory() as d:
            sid = make_session_id("C:/v/testvideo.mp4", d, day="20261205")
            self.assertEqual(sid, "run-20261205-testvideo-01")
            os.makedirs(os.path.join(d, sid))
            self.assertEqual(make_session_id("testvideo.mp4", d, day="20261205"), "run-20261205-testvideo-02")

    def test_debug_log_file(self):
        with tempfile.TemporaryDirectory() as d:
            log = DebugLog(os.path.join(d, "debug.jsonl"))
            log.write("vlm_unmatched", item={"object_name": "lamp"})
            with open(log.path, encoding="utf-8") as f:
                self.assertEqual(json.loads(f.readline())["kind"], "vlm_unmatched")


if __name__ == "__main__":
    unittest.main()
