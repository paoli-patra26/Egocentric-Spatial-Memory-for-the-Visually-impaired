"""Frame reading/timestamps and the track-lifecycle rules of decision 5 (no model needed)."""
import os
import tempfile
import unittest

import cv2
import numpy as np

import perception  # noqa: F401
from perception.online_tracker import Det, TrackLifecycle, VideoFrameSource, to_dets

DT = 0.1  # one tracked sample every 0.1 s of video (stride 3 at ~30 fps)
BOTTLE = [0.40, 0.40, 0.50, 0.60]
BOOK = [0.10, 0.60, 0.25, 0.75]


def run(lc, start, end, dets_fn, persons_fn=lambda t: ()):
    """Feed samples for t in [start, end) and collect outcomes."""
    out, n = [], int(round((end - start) / DT))
    for i in range(n):
        t = round(start + i * DT, 4)
        out += lc.update(t, int(round(t * 30)), dets_fn(t), persons_fn(t))
    return out


def types(outcomes):
    return [(o["type"], o["track"].id, o.get("reason") or o.get("evidence", {}).get("track_end")) for o in outcomes]


class TestVideoFrameSource(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.path = os.path.join(cls.tmp.name, "synthetic.avi")
        w = cv2.VideoWriter(cls.path, cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48))
        for i in range(30):
            w.write(np.full((48, 64, 3), i * 8, np.uint8))
        w.release()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_timestamps_are_index_over_fps(self):
        src = VideoFrameSource(self.path)
        frames = list(src)
        self.assertEqual(src.fps, 10.0)
        self.assertEqual(len(frames), 30)
        self.assertEqual([f.index for f in frames[:3]], [0, 1, 2])
        self.assertEqual([f.t for f in frames[:3]], [0.0, 0.1, 0.2])
        self.assertEqual(frames[-1].t, 2.9)

    def test_simulated_gap_and_max_seconds(self):
        frames = list(VideoFrameSource(self.path, gaps=[(1.0, 1.5)], max_seconds=2.0))
        self.assertEqual(frames[-1].t, 2.0)
        missing = [f.t for f in frames if f.image is None]
        self.assertEqual(missing, [1.0, 1.1, 1.2, 1.3, 1.4])

    def test_missing_video_raises(self):
        with self.assertRaises(RuntimeError):
            VideoFrameSource(os.path.join(self.tmp.name, "nope.mp4"))


class TestToDets(unittest.TestCase):
    def test_people_kept_separately_and_untracked_dropped(self):
        raw = [{"id": 1, "label": "person", "conf": 0.9, "box": (0, 0, 50, 100)},
               {"id": 2, "label": "person", "conf": 0.2, "box": (0, 0, 50, 100)},      # weak person
               {"id": 3, "label": "bottle", "conf": 0.5, "box": (40, 40, 50, 60)},
               {"id": None, "label": "bottle", "conf": 0.9, "box": (10, 10, 20, 20)},  # no track id
               {"id": 4, "label": "chair", "conf": 0.9, "box": (10, 10, 20, 20)}]      # not a V1 class
        dets, persons = to_dets(raw, 100, 100)
        self.assertEqual([(d.track_id, d.label) for d in dets], [(3, "bottle")])
        self.assertEqual(persons, [[0.0, 0.0, 0.5, 1.0]])


class TestLifecycle(unittest.TestCase):
    def test_confirmation_emits_appeared_once(self):
        lc = TrackLifecycle()
        out = run(lc, 0.0, 2.0, lambda t: [Det(1, "bottle", 0.6, BOTTLE)])
        self.assertEqual(types(out), [("appeared", 1, None)])
        self.assertEqual(out[0]["track"].first_t, 0.0)
        self.assertEqual([tr.id for tr in lc.visible()], [1])

    def test_weak_or_short_tracks_are_never_confirmed(self):
        lc = TrackLifecycle()
        out = run(lc, 0.0, 2.0, lambda t: [Det(1, "bottle", 0.2, BOTTLE)])   # never reaches 0.35
        out += run(lc, 2.0, 2.3, lambda t: [Det(2, "cup", 0.9, BOOK)])       # only 3 samples
        out += run(lc, 2.3, 8.0, lambda t: [])
        self.assertEqual(out, [])

    def test_disappears_after_grace_period(self):
        lc = TrackLifecycle()
        run(lc, 0.0, 2.0, lambda t: [Det(1, "bottle", 0.6, BOTTLE)])
        out = run(lc, 2.0, 5.9, lambda t: [])
        self.assertEqual(out, [])  # 3.9 s missing: still waiting
        out = run(lc, 5.9, 6.5, lambda t: [])
        self.assertEqual(types(out), [("disappeared", 1, "uncertain_disappearance")])
        ev = out[0]
        self.assertEqual(ev["track"].last_t, 1.9)          # capture time = last seen, not decision time
        self.assertGreaterEqual(ev["evidence"]["missing_video_s"], 4.0)
        self.assertEqual(run(lc, 6.5, 12.0, lambda t: []), [])  # decided only once

    def test_needs_ten_samples(self):
        lc = TrackLifecycle()
        run(lc, 0.0, 0.8, lambda t: [Det(1, "bottle", 0.6, BOTTLE)])  # 8 samples: confirmed, but < 10
        out = run(lc, 0.8, 6.0, lambda t: [])
        self.assertEqual(types(out), [("cancelled", 1, "too_few_samples")])

    def test_occlusion_same_class_reappears_nearby(self):
        lc = TrackLifecycle()
        run(lc, 0.0, 2.0, lambda t: [Det(1, "bottle", 0.6, BOTTLE)])
        run(lc, 2.0, 3.0, lambda t: [])
        moved = [BOTTLE[0] + 0.03, BOTTLE[1], BOTTLE[2] + 0.03, BOTTLE[3]]
        out = run(lc, 3.0, 4.0, lambda t: [Det(9, "bottle", 0.6, moved)])  # new id, same spot
        out += run(lc, 4.0, 7.0, lambda t: [])
        self.assertIn(("cancelled", 1, "reappeared_nearby"), types(out))
        self.assertNotIn("disappeared", [o["type"] for o in out if o["track"].id == 1])

    def test_book_notebook_label_flip_is_not_a_disappearance(self):
        lc = TrackLifecycle()
        run(lc, 0.0, 2.0, lambda t: [Det(2, "notebook", 0.6, BOOK)])
        out = run(lc, 2.0, 7.0, lambda t: [Det(25, "book", 0.6, BOOK)])  # same object, new id, other label
        self.assertNotIn("disappeared", [o["type"] for o in out])
        self.assertIn(("cancelled", 2, "same_class_still_visible"), types(out))

    def test_other_same_class_object_still_visible(self):
        lc = TrackLifecycle()
        other = [0.7, 0.4, 0.8, 0.6]
        run(lc, 0.0, 2.0, lambda t: [Det(1, "bottle", 0.6, BOTTLE), Det(2, "bottle", 0.6, other)])
        out = run(lc, 2.0, 7.0, lambda t: [Det(2, "bottle", 0.6, other)])
        self.assertEqual(types(out), [("cancelled", 1, "same_class_still_visible")])

    def test_camera_pan_is_not_a_disappearance(self):
        lc = TrackLifecycle()

        def scene(t):  # camera pans right from t=1.5: everything slides left; bottle exits at the left edge
            s = max(0.0, t - 1.5) * 0.4
            dets = [Det(2, "book", 0.6, [0.5 - s, 0.6, 0.65 - s, 0.75])]
            if t < 2.0:
                dets.append(Det(1, "bottle", 0.6, [max(0.0, 0.02 - s), 0.4, 0.12 - s, 0.6]))
            return dets
        out = run(lc, 0.0, 7.0, scene)
        self.assertIn(("cancelled", 1, "camera_pan"), types(out))

    def test_carried_out_of_view_with_person(self):
        lc = TrackLifecycle()
        person = [0.45, 0.1, 0.7, 1.0]  # touching the bottle
        run(lc, 0.0, 2.0, lambda t: [Det(1, "bottle", 0.6, BOTTLE), Det(2, "book", 0.6, BOOK)],
            persons_fn=lambda t: [person] if t >= 1.5 else [])
        out = run(lc, 2.0, 6.5, lambda t: [Det(2, "book", 0.6, BOOK)])
        dis = [o for o in out if o["type"] == "disappeared"]
        self.assertEqual(len(dis), 1)
        self.assertEqual(dis[0]["evidence"]["track_end"], "carried_out_of_view")
        self.assertTrue(dis[0]["evidence"]["near_person"])
        self.assertEqual(dis[0]["priority"], 0.8)

    def test_camera_gap_pauses_missing_time(self):
        lc = TrackLifecycle()
        run(lc, 0.0, 2.0, lambda t: [Det(1, "bottle", 0.6, BOTTLE)])
        run(lc, 2.0, 3.0, lambda t: [])   # 1 s missing while the camera works
        lc.pause()                        # camera disconnected from 3.0 to 30.0: no samples at all
        out = run(lc, 30.0, 32.0, lambda t: [])  # +2 s after the gap = 3 s missing in total
        self.assertEqual(out, [])
        out = run(lc, 32.0, 33.5, lambda t: [])
        self.assertEqual(types(out), [("disappeared", 1, "uncertain_disappearance")])
        self.assertLess(out[0]["evidence"]["missing_video_s"], 4.5)

    def test_cancelled_track_that_returns_is_reopened_without_a_second_appearance(self):
        # the live 'track 32' case: two bottles; 32 vanishes while 41 is visible (cancelled), then ByteTrack
        # brings id 32 back -> same object, nothing was sent about it, so no new object_appeared
        lc = TrackLifecycle()
        other = [0.7, 0.4, 0.8, 0.6]
        out = run(lc, 0.0, 2.0, lambda t: [Det(32, "bottle", 0.6, BOTTLE), Det(41, "bottle", 0.6, other)])
        out += run(lc, 2.0, 6.5, lambda t: [Det(41, "bottle", 0.6, other)])
        self.assertIn(("cancelled", 32, "same_class_still_visible"), types(out))
        back = run(lc, 6.5, 8.0, lambda t: [Det(32, "bottle", 0.6, BOTTLE), Det(41, "bottle", 0.6, other)])
        self.assertEqual(types(back), [("reopened", 32, None)])
        appeared = [o for o in out + back if o["type"] == "appeared" and o["track"].id == 32]
        self.assertEqual(len(appeared), 1)                          # never a duplicate object_appeared
        tr = lc.tracks[32]
        self.assertFalse(tr.closed)
        self.assertEqual((tr.episode, tr.reopened, tr.first_t), (1, 1, 0.0))
        self.assertIn(tr, lc.visible())

    def test_reopened_track_can_still_disappear_later(self):
        lc = TrackLifecycle()
        run(lc, 0.0, 2.0, lambda t: [Det(32, "bottle", 0.6, BOTTLE), Det(9, "cup", 0.6, BOOK)])
        run(lc, 2.0, 2.5, lambda t: [Det(9, "cup", 0.6, BOOK)])
        lc.finish()                                                 # e.g. an earlier cancel (end of segment)
        self.assertEqual(lc.tracks[32].end, "cancelled")
        out = run(lc, 2.5, 3.5, lambda t: [Det(32, "bottle", 0.6, BOTTLE), Det(9, "cup", 0.6, BOOK)])
        self.assertEqual(types(out), [("reopened", 32, None)])
        out = run(lc, 3.5, 8.0, lambda t: [Det(9, "cup", 0.6, BOOK)])
        self.assertEqual([(o["type"], o["track"].id) for o in out], [("disappeared", 32)])

    def test_genuine_reappearance_after_a_disappearance_is_a_new_episode(self):
        lc = TrackLifecycle()
        out = run(lc, 0.0, 2.0, lambda t: [Det(7, "bottle", 0.6, BOTTLE)])
        out += run(lc, 2.0, 6.5, lambda t: [])
        self.assertEqual(types(out), [("appeared", 7, None), ("disappeared", 7, "uncertain_disappearance")])
        first = lc.tracks[7]
        self.assertEqual((first.end, first.episode), ("disappeared", 1))
        back = run(lc, 6.5, 8.0, lambda t: [Det(7, "bottle", 0.6, BOTTLE)])
        self.assertEqual(types(back), [("appeared", 7, None)])     # a new appearance IS reported
        second = lc.tracks[7]
        self.assertIsNot(second, first)
        self.assertEqual((second.episode, second.first_t, second.closed), (2, 6.5, False))

    def test_end_of_video_cancels_pending(self):
        lc = TrackLifecycle()
        run(lc, 0.0, 2.0, lambda t: [Det(1, "bottle", 0.6, BOTTLE), Det(2, "book", 0.6, BOOK)])
        run(lc, 2.0, 4.0, lambda t: [Det(2, "book", 0.6, BOOK)])  # bottle missing 2 s when the video ends
        out = lc.finish()
        self.assertEqual(types(out), [("cancelled", 1, "end_of_video")])  # still-visible book: nothing


if __name__ == "__main__":
    unittest.main()
