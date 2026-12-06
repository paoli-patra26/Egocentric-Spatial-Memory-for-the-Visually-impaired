"""Live webcam frame source: a capture thread + a small latest-frame buffer.

    WebcamSource(camera=0)  -> iterate it like VideoFrameSource; yields online_tracker.Frame objects.

Design (live streaming, not a video loop):
  * A background thread reads the camera as fast as the camera delivers. It never waits for YOLO or the VLM.
  * Each frame is stamped the moment cv2.VideoCapture.read() returns: t_capture_mono_ns (shared.clock.now_ns)
    and t_capture_wall (shared.clock.wall). No video_t_s is ever produced for live frames (decision 3).
  * Frames go into a bounded buffer (deque, maxlen=buffer_size). When it is full the OLDEST frame is evicted
    ("overflow"). The consumer always takes the NEWEST frame and discards the older ones ("stale").
    Both are counted; nothing can accumulate.
  * Camera loss: `fail_reads` consecutive failed reads (or an exception) -> the camera is released and reopened
    with exponential backoff (reconnect_initial_s .. reconnect_max_s). While no frame arrives for
    `stall_timeout_s`, the iterator yields gap frames (image=None) so the pipeline reports a visibility gap.
    Before the very first frame the wait is `startup_timeout_s` instead: opening a camera takes ~1.5 s on
    Windows, which is not a disconnect.
  * stop() (or max_seconds) ends the iteration; the thread is joined and the camera released.

Frame.t is seconds since the session started on the monotonic clock. It is used only internally
(grace periods, trigger timing) and is never written to a message for live frames.
"""
import collections
import sys
import threading
import time

import cv2

from perception.online_tracker import Frame
from shared.clock import now_ns, wall


def default_open(camera, backend=None, width=None, height=None):
    """Open a cv2.VideoCapture. On Windows DirectShow opens integrated cameras much faster than MSMF."""
    if backend is None:
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(camera, backend)
    if width:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    if height:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # ask the driver not to queue old frames (ignored by some backends)
    except Exception:
        pass
    return cap


class WebcamSource:
    live = True

    def __init__(self, camera=0, buffer_size=2, max_seconds=None, open_fn=None, fail_reads=5,
                 stall_timeout_s=1.0, startup_timeout_s=10.0, reconnect_initial_s=0.5, reconnect_max_s=5.0, clock=now_ns, wall_fn=wall):
        if buffer_size < 1:
            raise ValueError("buffer_size must be >= 1")
        self.camera = camera
        self.path = f"webcam:{camera}"
        self.buffer_size = buffer_size
        self.max_seconds = max_seconds
        self.open_fn = open_fn or default_open
        self.fail_reads = fail_reads
        self.stall_timeout_s = stall_timeout_s
        self.startup_timeout_s = startup_timeout_s
        self.reconnect_initial_s, self.reconnect_max_s = reconnect_initial_s, reconnect_max_s
        self.clock, self.wall_fn = clock, wall_fn

        self._buf = collections.deque(maxlen=buffer_size)
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._thread = None
        self._cap = None
        self._startup_over = False
        self.mono0 = None
        self.connected = False
        self.width = self.height = None
        self.fps = None  # driver-reported fps (informational; real rate is measured)
        self.frame_count = None  # unknown for a live source
        # counters (read by the pipeline for sensor_status / summary)
        self.captured = 0        # frames read successfully
        self.overflow = 0        # evicted from the full buffer before anyone looked at them
        self.stale = 0           # skipped by the consumer because a newer frame was available
        self.delivered = 0       # handed to the pipeline
        self.failed_reads = 0
        self.disconnects = 0
        self.reconnects = 0
        self.max_buffer_fill = 0
        self.first_capture_mono = None
        self.last_capture_mono = None

    # ------------------------------------------------------------------ public
    @property
    def dropped_frames(self):
        """Frames captured but never processed (overflow + stale)."""
        return self.overflow + self.stale

    def capture_fps(self):
        if self.captured < 2 or self.first_capture_mono is None:
            return None
        span = (self.last_capture_mono - self.first_capture_mono) / 1e9
        return (self.captured - 1) / span if span > 0 else None

    def start(self):
        if self._thread is None:
            self.mono0 = self.clock()
            self._thread = threading.Thread(target=self._capture_loop, name="webcam-capture", daemon=True)
            self._thread.start()
        return self

    def stop(self, join_s=3.0):
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=join_s)
        self._release()

    @property
    def stopped(self):
        return self._stop.is_set()

    def capture_now(self):
        """Capture-time fields for a message that describes 'now' (status, gap start)."""
        return {"t_capture_mono_ns": self.clock(), "t_capture_wall": self.wall_fn()}

    def t_of(self, mono_ns):
        return round((mono_ns - self.mono0) / 1e9, 4)

    def __iter__(self):
        self.start()
        try:
            while not self._stop.is_set():
                if self.max_seconds is not None and self.t_of(self.clock()) > self.max_seconds:
                    break
                first = self.delivered == 0 and self.captured == 0 and not self._startup_over
                item = self._take(self.startup_timeout_s if first else self.stall_timeout_s)
                self._startup_over = True
                if self._stop.is_set():
                    break
                if item is None:  # nothing new within stall_timeout_s: visibility gap
                    cap = self.capture_now()
                    yield Frame(self.captured, self.t_of(cap["t_capture_mono_ns"]), None, capture=cap)
                    continue
                seq, mono, wall_txt, img = item
                self.delivered += 1
                yield Frame(seq, self.t_of(mono), img,
                            capture={"t_capture_mono_ns": mono, "t_capture_wall": wall_txt})
        finally:
            self.stop()

    # ------------------------------------------------------------------ consumer side
    def _take(self, timeout):
        """Newest buffered frame (older ones counted as stale), or None after `timeout` seconds."""
        deadline = time.monotonic() + timeout
        with self._cond:
            while not self._buf and not self._stop.is_set():
                left = deadline - time.monotonic()
                if left <= 0:
                    return None
                self._cond.wait(left)
            if not self._buf:
                return None
            item = self._buf.pop()
            self.stale += len(self._buf)
            self._buf.clear()
            return item

    # ------------------------------------------------------------------ capture thread
    def _open(self):
        try:
            cap = self.open_fn(self.camera)
            if cap is not None and cap.isOpened():
                return cap
            if cap is not None:
                cap.release()
        except Exception:
            pass
        return None

    def _release(self):
        cap, self._cap = self._cap, None
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass

    def _sleep(self, s):
        self._stop.wait(s)

    def _capture_loop(self):
        backoff = self.reconnect_initial_s
        ever_connected = False
        fails = 0
        while not self._stop.is_set():
            if self._cap is None:
                self._cap = self._open()
                if self._cap is None:
                    self._sleep(backoff)
                    backoff = min(backoff * 2, self.reconnect_max_s)
                    continue
                if ever_connected:
                    self.reconnects += 1
                ever_connected, self.connected, fails = True, True, 0
                backoff = self.reconnect_initial_s
                self._read_props()
            try:
                ok, img = self._cap.read()
            except Exception:
                ok, img = False, None
            mono, wall_txt = self.clock(), self.wall_fn()  # stamp as soon as read() returns
            if self._stop.is_set():
                break
            if not ok or img is None:
                self.failed_reads += 1
                fails += 1
                if fails >= self.fail_reads:  # camera lost: release and reconnect with backoff
                    self.connected = False
                    self.disconnects += 1
                    self._release()
                    self._sleep(backoff)
                    backoff = min(backoff * 2, self.reconnect_max_s)
                else:
                    self._sleep(0.01)
                continue
            fails = 0
            self.captured += 1
            if self.first_capture_mono is None:
                self.first_capture_mono = mono
            self.last_capture_mono = mono
            with self._cond:
                if len(self._buf) == self._buf.maxlen:
                    self.overflow += 1  # deque(maxlen) evicts the oldest on append
                self._buf.append((self.captured, mono, wall_txt, img))
                self.max_buffer_fill = max(self.max_buffer_fill, len(self._buf))
                self._cond.notify()
        self.connected = False
        self._release()

    def _read_props(self):
        try:
            self.width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or self.width
            self.height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or self.height
            fps = float(self._cap.get(cv2.CAP_PROP_FPS))
            self.fps = fps if fps > 0 else None
        except Exception:
            pass
