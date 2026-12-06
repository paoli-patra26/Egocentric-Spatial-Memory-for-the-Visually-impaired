"""WebcamSource with a mocked camera (no physical webcam needed)."""
import threading
import time
import unittest

import numpy as np

import perception  # noqa: F401
from perception.webcam import WebcamSource


class FakeCamera:
    """cv2.VideoCapture stand-in. `script(n)` decides what the n-th read returns: 'ok', 'fail' or 'block'."""

    def __init__(self, script=lambda n: "ok", period_s=0.005, shape=(48, 64, 3)):
        self.script, self.period_s, self.shape = script, period_s, shape
        self.reads = 0
        self.released = False
        self.unblock = threading.Event()

    def isOpened(self):
        return not self.released

    def read(self):
        n = self.reads
        self.reads += 1
        action = self.script(n)
        if action == "block":
            self.unblock.wait(0.5)
            return False, None
        time.sleep(self.period_s)
        if action == "fail":
            return False, None
        img = np.full(self.shape, n % 256, np.uint8)  # pixel value = read number (to check freshness)
        return True, img

    def get(self, prop):
        return {3: 64.0, 4: 48.0, 5: 30.0}.get(prop, 0.0)

    def release(self):
        self.released = True
        self.unblock.set()


class Opener:
    """open_fn that hands out cameras from a list (None = the device cannot be opened)."""

    def __init__(self, cams):
        self.cams, self.calls = list(cams), 0

    def __call__(self, camera):
        self.calls += 1
        return self.cams.pop(0) if self.cams else None


def take(src, n, timeout_s=5.0):
    out, t0 = [], time.monotonic()
    for f in src:
        out.append(f)
        if len(out) >= n or time.monotonic() - t0 > timeout_s:
            break
    return out


class TestCapture(unittest.TestCase):
    def test_frames_carry_live_capture_times_and_no_video_time(self):
        src = WebcamSource(open_fn=Opener([FakeCamera()]))
        frames = take(src, 5)
        self.assertEqual(len(frames), 5)
        for f in frames:
            self.assertIsNotNone(f.image)
            self.assertEqual(set(f.capture), {"t_capture_mono_ns", "t_capture_wall"})
            self.assertNotIn("video_t_s", f.capture)
            self.assertTrue(f.capture["t_capture_wall"].endswith("Z"))
            self.assertAlmostEqual(f.t, (f.capture["t_capture_mono_ns"] - src.mono0) / 1e9, places=3)
        monos = [f.capture["t_capture_mono_ns"] for f in frames]
        self.assertEqual(monos, sorted(monos))
        self.assertEqual([f.index for f in frames], sorted({f.index for f in frames}))
        self.assertTrue(src.stopped)

    def test_timestamp_is_taken_at_read_not_at_processing(self):
        ticks = iter(range(10 ** 9, 10 ** 12, 10 ** 6))  # fake monotonic clock: +1 ms per call
        src = WebcamSource(open_fn=Opener([FakeCamera()]), clock=lambda: next(ticks),
                           wall_fn=lambda: "2026-12-05T10:00:00.000Z")
        f = take(src, 1)[0]
        time.sleep(0.05)  # slow "processing" must not change the stamped capture time
        self.assertLess(f.capture["t_capture_mono_ns"], 10 ** 12)
        self.assertEqual(f.capture["t_capture_wall"], "2026-12-05T10:00:00.000Z")


class TestBoundedBuffer(unittest.TestCase):
    def test_buffer_never_exceeds_capacity_and_slow_consumer_gets_fresh_frames(self):
        cam = FakeCamera(period_s=0.002)
        src = WebcamSource(open_fn=Opener([cam]), buffer_size=3)
        got = []
        for f in src:
            got.append(f)
            time.sleep(0.05)  # processing is ~25x slower than the camera
            if len(got) == 6:
                break
        self.assertLessEqual(src.max_buffer_fill, 3)
        self.assertGreater(src.dropped_frames, 30)
        # every delivered frame was the newest available: the gap between consecutive indices is large
        self.assertTrue(all(b.index - a.index > 5 for a, b in zip(got[2:], got[3:])))
        # accounting: everything captured was delivered, dropped, or still in the buffer at stop
        self.assertLessEqual(src.delivered + src.dropped_frames, src.captured)
        self.assertGreaterEqual(src.delivered + src.dropped_frames, src.captured - 3)

    def test_overflow_and_stale_are_counted_separately(self):
        cam = FakeCamera(period_s=0.001)
        src = WebcamSource(open_fn=Opener([cam]), buffer_size=2).start()
        time.sleep(0.1)  # nobody consumes: the buffer fills and evicts
        item = src._take(1.0)
        src.stop()
        self.assertIsNotNone(item)
        self.assertGreater(src.overflow, 10)
        self.assertEqual(src.stale, 1)  # one older frame was in the buffer next to the newest
        self.assertEqual(src.max_buffer_fill, 2)

    def test_buffer_size_must_be_positive(self):
        with self.assertRaises(ValueError):
            WebcamSource(buffer_size=0)


class TestDisconnect(unittest.TestCase):
    def test_failed_reads_cause_gap_then_reconnect(self):
        cam1 = FakeCamera(script=lambda n: "ok" if n < 5 else "fail")
        cam2 = FakeCamera()
        opener = Opener([cam1, None, cam2])  # first reopen attempt fails, second succeeds
        src = WebcamSource(open_fn=opener, fail_reads=3, stall_timeout_s=0.05,
                           reconnect_initial_s=0.05, reconnect_max_s=0.1)
        frames = take(src, 200, timeout_s=3.0)
        kinds = "".join("I" if f.image is not None else "g" for f in frames)
        self.assertIn("Ig", kinds)                      # frames, then a gap ...
        self.assertIn("gI", kinds)                      # ... then frames again after reconnect
        self.assertEqual(src.disconnects, 1)
        self.assertEqual(src.reconnects, 1)
        self.assertGreaterEqual(opener.calls, 3)
        self.assertTrue(cam1.released)
        gap = next(f for f in frames if f.image is None)
        self.assertEqual(set(gap.capture), {"t_capture_mono_ns", "t_capture_wall"})

    def test_blocked_read_is_reported_as_gap(self):
        cam = FakeCamera(script=lambda n: "ok" if n < 3 else "block")
        src = WebcamSource(open_fn=Opener([cam]), stall_timeout_s=0.1)
        frames = take(src, 5, timeout_s=3.0)
        self.assertEqual([f.image is None for f in frames][-2:], [True, True])

    def test_camera_never_available(self):
        opener = Opener([])
        src = WebcamSource(open_fn=opener, stall_timeout_s=0.05, startup_timeout_s=0.1, reconnect_initial_s=0.01,
                           reconnect_max_s=0.02)
        frames = take(src, 4, timeout_s=2.0)
        self.assertTrue(frames and all(f.image is None for f in frames))
        self.assertGreater(opener.calls, 1)  # keeps retrying
        self.assertEqual(src.captured, 0)


class TestShutdown(unittest.TestCase):
    def test_stop_from_another_thread_ends_iteration_and_releases_camera(self):
        cam = FakeCamera()
        src = WebcamSource(open_fn=Opener([cam]))
        threading.Timer(0.2, src.stop).start()
        t0 = time.monotonic()
        n = sum(1 for _ in src)
        self.assertGreater(n, 0)
        self.assertLess(time.monotonic() - t0, 2.0)
        self.assertTrue(cam.released)
        self.assertFalse(src._thread.is_alive())

    def test_stop_while_read_is_blocked(self):
        cam = FakeCamera(script=lambda n: "block")
        src = WebcamSource(open_fn=Opener([cam]), stall_timeout_s=0.05).start()
        time.sleep(0.1)
        t0 = time.monotonic()
        src.stop()
        self.assertLess(time.monotonic() - t0, 3.5)
        self.assertTrue(cam.released)

    def test_slow_camera_start_is_not_a_gap(self):
        class SlowOpen(Opener):
            def __call__(self, camera):
                time.sleep(0.4)  # like a real integrated camera (~1.5 s)
                return super().__call__(camera)
        src = WebcamSource(open_fn=SlowOpen([FakeCamera()]), stall_timeout_s=0.1)
        frames = take(src, 3)
        self.assertTrue(all(f.image is not None for f in frames))

    def test_max_seconds(self):
        src = WebcamSource(open_fn=Opener([FakeCamera()]), max_seconds=0.3)
        t0 = time.monotonic()
        frames = list(src)
        self.assertTrue(frames)
        self.assertLess(time.monotonic() - t0, 1.5)
        self.assertTrue(src.stopped)


if __name__ == "__main__":
    unittest.main()
