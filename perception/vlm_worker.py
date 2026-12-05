"""Background Qwen2.5-VL worker with a bounded queue.

The main loop never waits for the VLM (about a minute per call on a laptop CPU). It:
  1. emits the event first (vlm_requested=True only if the queue had room),
  2. submits a VlmJob that carries the ORIGINAL frame's capture time and the event's msg_id.
The worker later emits an observation with provenance 'vlm_interpreted', the same video_t_s as the frame,
request_ref = the event's msg_id, and a later t_sent_wall. Failures become 'error' messages.

The real VLM calls are vlm_to_memory.analyze_image / verify_object_in_image (unchanged prototype code,
which never touches the database). Tests pass fake functions instead.
"""
import queue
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
    video_t_s: float                 # capture time of the frame the VLM looks at
    image_path: str
    image_uri: Optional[str] = None  # path stored in frame_ref (relative to the run folder)
    mode: str = "general"            # "general" (analyze_image) or "targeted" (verify_object_in_image)
    target: Optional[tuple] = None   # (track_id, class) for targeted jobs
    visible_tracks: list = field(default_factory=list)  # [(track_id, class)] visible in that frame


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


class VlmWorker:
    def __init__(self, emitter, debug_log, analyze_fn=None, verify_fn=None, maxsize=4, enabled=True):
        if enabled and (analyze_fn is None or verify_fn is None):
            real_analyze, real_verify = _real_functions()
            analyze_fn = analyze_fn or real_analyze
            verify_fn = verify_fn or real_verify
        self.emitter, self.debug = emitter, debug_log
        self.analyze_fn, self.verify_fn = analyze_fn, verify_fn
        self.enabled = enabled
        self.q = queue.Queue(maxsize=maxsize)
        self.busy = False
        self.down = False
        self.last_latency_ms = None
        self.done = 0
        self.failed = 0
        self.pending = {}  # request_ref -> job, until its answer or error has been emitted
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="vlm-worker", daemon=True)
        if enabled:
            self._thread.start()

    # -- producer side (main loop, single thread)
    def has_capacity(self):
        return self.enabled and not self.down and not self.q.full()

    def submit(self, job):
        """Call only after has_capacity() returned True (single producer, so the slot is still free)."""
        with self._lock:
            self.pending[job.request_ref] = job
        self.q.put_nowait(job)

    def status(self):
        if not self.enabled:
            return {"state": "disabled"}
        state = "down" if self.down else ("busy" if self.busy or not self.q.empty() else "idle")
        st = {"state": state, "queue_depth": self.q.qsize()}
        if self.last_latency_ms is not None:
            st["last_latency_ms"] = int(self.last_latency_ms)
        return st

    def mark_down(self):
        self.down = True

    def stop(self, wait_s=None):
        """
        Wait for queued jobs (up to wait_s seconds; None = until all are answered), then stop.
        Returns the abandoned jobs (no answer emitted); their late answers are dropped, never emitted.
        """
        if not self.enabled:
            return []
        deadline = None if wait_s is None else time.monotonic() + wait_s
        # unfinished_tasks counts queued + in-progress jobs (task_done() runs after a job is emitted).
        while self.q.unfinished_tasks and (deadline is None or time.monotonic() < deadline):
            time.sleep(0.05)
        with self._lock:
            self._stop.set()
            abandoned = list(self.pending.values())
            self.pending.clear()
        self._thread.join(timeout=1.0)
        return abandoned

    # -- consumer side (background thread)
    def _loop(self):
        while not self._stop.is_set():
            try:
                job = self.q.get(timeout=0.1)
            except queue.Empty:
                continue
            self.busy = True
            try:
                self._run(job)
            finally:
                self.busy = False
                self.q.task_done()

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
                             video_t_s=job.video_t_s, **u)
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
            self.emitter.emit(msg_type, SOURCE, {"video_t_s": job.video_t_s}, **fields)
            return True
