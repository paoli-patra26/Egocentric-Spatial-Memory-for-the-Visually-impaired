"""Background Qwen2.5-VL worker with a bounded queue.

The main loop never waits for the VLM (about a minute per call on a laptop CPU). It:
  1. emits the event first (vlm_requested=True only if the queue had room),
  2. submits a VlmJob that carries the ORIGINAL frame's capture time and the event's msg_id.
The worker later emits an observation with provenance 'vlm_interpreted', the same capture time as the frame
(video_t_s for video; t_capture_mono_ns + t_capture_wall for a live camera),
request_ref = the event's msg_id, and a later t_sent_wall. Failures become 'error' messages.

The real VLM calls are vlm_to_memory.analyze_image / verify_object_in_image (unchanged prototype code,
which never touches the database). Tests pass fake functions instead.
"""
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

from perception import adapters

VLM_MODEL = "qwen2.5vl:3b"
SOURCE = {"component": "vlm", "model": VLM_MODEL}


@dataclass
class VlmJob:
    request_ref: str                 # msg_id of the event that asked
    frame_id: int
    video_t_s: Optional[float]       # capture time of the frame the VLM looks at (video); None for live
    image_path: str
    image_uri: Optional[str] = None  # path stored in frame_ref (relative to the run folder)
    mode: str = "general"            # "general" (analyze_image) or "targeted" (verify_object_in_image)
    target: Optional[tuple] = None   # (track_id, class) for targeted jobs
    visible_tracks: list = field(default_factory=list)  # [(track_id, class)] visible in that frame
    capture: Optional[dict] = None   # contract capture fields of that frame; default {"video_t_s": video_t_s}
    submitted_mono: Optional[float] = None  # set by VlmWorker.submit (for request latency)

    def capture_fields(self):
        return dict(self.capture) if self.capture is not None else {"video_t_s": self.video_t_s}


def classify_error(exc):
    """Map an exception from the VLM call to a contract error code."""
    names = {c.__name__ for c in type(exc).__mro__}
    text = str(exc).lower()
    if "TimeoutException" in names or isinstance(exc, TimeoutError) or "timed out" in text:
        return "VLM_TIMEOUT"
    if isinstance(exc, ValueError) and ("json" in text or "observations" in text or "object" in text):
        return "VLM_BAD_JSON"
    if names & {"ConnectError", "ConnectionError", "ResponseError", "RequestError", "NetworkError"} \
            or isinstance(exc, ConnectionError):
        return "VLM_UNAVAILABLE"
    return "INTERNAL"


def _real_functions():
    import vlm_to_memory  # imported lazily: only needed when the real VLM is used
    return vlm_to_memory.analyze_image, vlm_to_memory.verify_object_in_image


# Request priorities (only used when VlmWorker(priority=True); the video pipeline keeps FIFO behaviour).
HIGH, LOW = 0, 1  # HIGH: object_appeared / object_disappeared (targeted); LOW: scene_change (general)

# admission() decisions (also written to debug.jsonl by the pipeline)
ACCEPTED = "accepted"
ACCEPTED_PREEMPTING = "accepted_preempting_scene"  # a waiting scene job was cancelled to make room
REJECTED_FULL = "rejected_queue_full"
REJECTED_BUSY = "rejected_work_waiting"            # LOW: only accepted when nothing is waiting
REJECTED_CLOSED = "rejected_shutting_down"
REJECTED_DOWN = "rejected_vlm_down"
REJECTED_DISABLED = "rejected_vlm_disabled"


class VlmWorker:
    """
    Bounded queue of VlmJobs served by one background thread.

    Exactly-once terminal results: every submitted job stays in `pending` until ONE terminal message has
    been emitted for it -- the VLM observation, a VLM error, a QUEUE_FULL error when a waiting scene job is
    preempted, or (by the caller, from stop()'s return value) VLM_TIMEOUT. Removal from `pending` and the
    emit happen under the same lock, so an answer racing with shutdown is either emitted (and the request is
    no longer returned by stop()) or dropped (logged as vlm_late_answer_dropped), never both.
    """

    def __init__(self, emitter, debug_log, analyze_fn=None, verify_fn=None, maxsize=4, enabled=True,
                 priority=False):
        if enabled and (analyze_fn is None or verify_fn is None):
            real_analyze, real_verify = _real_functions()
            analyze_fn = analyze_fn or real_analyze
            verify_fn = verify_fn or real_verify
        self.emitter, self.debug = emitter, debug_log
        self.analyze_fn, self.verify_fn = analyze_fn, verify_fn
        self.enabled = enabled
        self.maxsize = maxsize
        self.priority = priority
        self._waiting = []      # [(priority, seq, job)] not yet started; len <= maxsize
        self._seq = 0
        self.in_flight = None   # job being processed by the VLM
        self.busy = False
        self.down = False
        self.closing = False    # set by stop(): no new jobs are accepted
        self.last_latency_ms = None
        self.done = 0
        self.failed = 0
        self.preempted = 0
        self.pending = {}  # request_ref -> job, until its terminal result has been emitted
        self.service_ms = []   # VLM call duration per finished job
        self.request_ms = []   # submit -> answer/error emitted (includes waiting in the queue)
        self.max_queue_depth = 0
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="vlm-worker", daemon=True)
        if enabled:
            self._thread.start()

    # -- producer side (main loop, single thread)
    def queue_depth(self):
        with self._lock:
            return len(self._waiting)

    def admission(self, priority=LOW):
        """Decide whether a job of this priority would be accepted now. Returns (ok, decision)."""
        if not self.enabled:
            return False, REJECTED_DISABLED
        if self.down:
            return False, REJECTED_DOWN
        if self.closing:
            return False, REJECTED_CLOSED
        with self._lock:
            n = len(self._waiting)
            if not self.priority:
                return (True, ACCEPTED) if n < self.maxsize else (False, REJECTED_FULL)
            if priority == HIGH:
                if n < self.maxsize:
                    return True, ACCEPTED
                if any(p == LOW for p, _, _ in self._waiting):
                    return True, ACCEPTED_PREEMPTING
                return False, REJECTED_FULL
            return (True, ACCEPTED) if n == 0 else (False, REJECTED_BUSY)

    def has_capacity(self, priority=LOW):
        return self.admission(priority)[0]

    def submit(self, job, priority=LOW):
        """
        Call only after admission(priority) accepted it. Single producer: the worker thread only removes
        jobs, so an accepted slot stays available. If the queue is full, a waiting LOW job is preempted and
        gets its terminal QUEUE_FULL error here.
        """
        job.submitted_mono = time.monotonic()
        victim = None
        with self._cond:
            if len(self._waiting) >= self.maxsize:
                lows = [w for w in self._waiting if w[0] == LOW]
                if not (self.priority and priority == HIGH and lows):
                    raise RuntimeError("VLM queue full: check admission() before submit()")
                victim = lows[-1]  # the newest waiting scene job
                self._waiting.remove(victim)
            self._seq += 1
            self._waiting.append((priority, self._seq, job))
            self.pending[job.request_ref] = job
            self.max_queue_depth = max(self.max_queue_depth, len(self._waiting))
            self._cond.notify()
        if victim is not None:
            vjob = victim[2]
            if self._finish(vjob, "error", code="QUEUE_FULL", severity="info", recoverable=True,
                            related_msg_id=vjob.request_ref,
                            detail="Scene request cancelled before the VLM saw it, to make room for "
                                   f"object event {job.request_ref}."):
                self.preempted += 1
            self.debug.write("vlm_preempted", request_ref=vjob.request_ref, by=job.request_ref)

    def status(self):
        if not self.enabled:
            return {"state": "disabled"}
        depth = self.queue_depth()
        state = "down" if self.down else ("busy" if self.busy or depth else "idle")
        st = {"state": state, "queue_depth": depth}
        if self.last_latency_ms is not None:
            st["last_latency_ms"] = int(self.last_latency_ms)
        return st

    def mark_down(self):
        self.down = True

    def pending_count(self):
        with self._lock:
            return len(self.pending)

    def stop(self, wait_s=None, abort=None, on_tick=None, tick_s=1.0):
        """
        Stop accepting jobs, wait for pending ones (up to wait_s seconds; None = until all are answered,
        or until the `abort` Event is set), then stop the thread.
        Returns the abandoned jobs: no terminal result was emitted for them, and none ever will be (a late
        answer is dropped). The caller must emit exactly one VLM_TIMEOUT for each.
        on_tick(pending_count, seconds_left) is called about every tick_s seconds while waiting.
        """
        self.closing = True
        if not self.enabled:
            return []
        deadline = None if wait_s is None else time.monotonic() + wait_s
        next_tick = 0.0
        while self.pending_count() and (deadline is None or time.monotonic() < deadline) \
                and not (abort is not None and abort.is_set()):
            if on_tick is not None and time.monotonic() >= next_tick:
                on_tick(self.pending_count(), None if deadline is None else max(0.0, deadline - time.monotonic()))
                next_tick = time.monotonic() + tick_s
            time.sleep(0.05)
        with self._cond:
            self._stop.set()
            abandoned = list(self.pending.values())
            self.pending.clear()
            self._waiting.clear()
            self._cond.notify_all()
        self._thread.join(timeout=1.0)
        return abandoned

    # -- consumer side (background thread)
    def _next_job(self):
        with self._cond:
            while not self._waiting and not self._stop.is_set():
                self._cond.wait(0.1)
            if self._stop.is_set():
                return None
            item = min(self._waiting, key=lambda w: (w[0], w[1])) if self.priority else self._waiting[0]
            self._waiting.remove(item)
            self.in_flight, self.busy = item[2], True
            return item[2]

    def _loop(self):
        while not self._stop.is_set():
            job = self._next_job()
            if job is None:
                continue
            try:
                self._run(job)
            finally:
                self.busy, self.in_flight = False, None

    def _run(self, job):
        t0 = time.monotonic()
        try:
            if job.mode == "targeted":
                raw = self.verify_fn(job.image_path, job.target[1])
                objects, unmatched = adapters.targeted_vlm_objects(raw, job.target)
            else:
                raw = self.analyze_fn(job.image_path)
                objects, unmatched = adapters.general_vlm_objects(raw, job.visible_tracks)
        except Exception as exc:  # never crash the worker
            self.last_latency_ms = (time.monotonic() - t0) * 1000
            code = classify_error(exc)
            if self._finish(job, "error", code=code, severity="warning", recoverable=True,
                            related_msg_id=job.request_ref,
                            detail=f"{type(exc).__name__}: {exc}"[:500] + " The detector observations stand."):
                self.failed += 1
            self.debug.write("vlm_error", request_ref=job.request_ref, code=code, error=repr(exc))
            return
        self.last_latency_ms = (time.monotonic() - t0) * 1000
        for u in unmatched:
            self.debug.write("vlm_unmatched", request_ref=job.request_ref, frame_id=job.frame_id,
                             **job.capture_fields(), **u)
        if self._finish(job, "observation", provenance="vlm_interpreted", request_ref=job.request_ref,
                        frame_ref={"frame_id": job.frame_id, "image_uri": job.image_uri}, objects=objects):
            self.done += 1
        self.debug.write("vlm_done", request_ref=job.request_ref, mode=job.mode, frame_id=job.frame_id,
                         latency_ms=int(self.last_latency_ms), attached=len(objects), unmatched=len(unmatched))

    def _finish(self, job, msg_type, **fields):
        """Emit the answer with the FRAME's capture time, unless the job was abandoned at shutdown."""
        with self._lock:
            if self.pending.pop(job.request_ref, None) is None:
                self.debug.write("vlm_late_answer_dropped", request_ref=job.request_ref)
                return False
            self.emitter.emit(msg_type, SOURCE, job.capture_fields(), **fields)
            if self.last_latency_ms is not None:
                self.service_ms.append(self.last_latency_ms)
            if job.submitted_mono is not None:
                self.request_ms.append((time.monotonic() - job.submitted_mono) * 1000)
            return True
