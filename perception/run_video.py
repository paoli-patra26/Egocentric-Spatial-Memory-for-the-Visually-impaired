"""Run the perception pipeline on a prerecorded video and write V1 messages to JSONL.

    .venv\\Scripts\\python.exe -m perception.run_video                       (test_assets/testvideo.mp4)
    .venv\\Scripts\\python.exe -m perception.run_video path\\to\\video.mp4 --no-vlm
    .venv\\Scripts\\python.exe -m perception.run_video --gap 12:18           (simulate a camera disconnect)

Output in runs/<session_id>/:
    messages.jsonl   the contract messages for Person B (observation, event, sensor_status, error)
    debug.jsonl      local perception log (cancelled disappearances, unmatched VLM objects, ...)
    frames/          frames sent to the VLM (referenced by frame_ref.image_uri)
    summary.json     counts for this run

Per frame:
  1. EventTriggerStateMachine (event_detector.py) on every frame  -> scene_change event (+ general VLM job)
  2. YOLO-World + ByteTrack on every `stride`-th frame (and on trigger frames)
       -> detector observation, emitted immediately (confirmed tracks of the 12 classes; no people)
       -> TrackLifecycle -> object_appeared / object_disappeared events (+ targeted VLM job)
  3. VLM answers arrive later from the background worker with the original frame's video_t_s.
No SQLite or graph writes anywhere: Person B's memory consumes messages.jsonl.

The same Pipeline runs a live camera (perception/run_webcam.py): pass source=WebcamSource(...). Every message
then carries the frame's t_capture_mono_ns + t_capture_wall instead of video_t_s (see perception/README.md).
"""
import argparse
import json
import os
import threading
import time

import cv2

from perception import DEFAULT_RUNS_DIR, DEFAULT_VIDEO, DEFAULT_WEIGHTS
from perception import adapters as A
from perception.emitter import DebugLog, Emitter, JsonlSink, make_session_id
from perception.online_tracker import OnlineTracker, TrackLifecycle, VideoFrameSource
from perception.vlm_worker import HIGH, LOW, VlmJob, VlmWorker
from shared.clock import now_ns

TRACKER_SRC_COMPONENT = "tracker"
EVENT_SRC = {"component": "event_engine", "model": "track-lifecycle-v1 (perception/online_tracker.py)"}
SCENE_SRC = {"component": "event_engine", "model": "EventTriggerStateMachine (event_detector.py)"}
CAPTURE_SRC = {"component": "capture"}
MONITOR_SRC = {"component": "monitor"}
DEFAULT_VLM_ON = ("object_disappeared", "scene_change")
# Which scene_change triggers may ask the VLM. 'continuous_motion_fallback' fires every ~2.5 s while the
# camera keeps moving (10 of 12 scene changes on testvideo.mp4) and filled the VLM queue, so by default only
# a scene that has settled after motion is described. The fallback events are still emitted, without a VLM look.
TRIGGER_REASONS = ("motion_settled", "continuous_motion_fallback", "manual_one_shot")
DEFAULT_VLM_SCENE_REASONS = ("motion_settled", "manual_one_shot")


def _pct(values, q):
    """Nearest-rank percentile (q in 0..100) of a list of numbers; None when empty."""
    if not values:
        return None
    v = sorted(values)
    return v[min(len(v) - 1, max(0, int(round(q / 100 * len(v) + 0.5)) - 1))]


def _ms_stats(values):
    if not values:
        return {"n": 0}
    return {"n": len(values), "avg": round(sum(values) / len(values), 1), "p95": round(_pct(values, 95), 1),
            "max": round(max(values), 1)}


def _system_load():
    try:
        import psutil
        return {"cpu_pct": psutil.cpu_percent(interval=None),
                "ram_mb": round(psutil.Process().memory_info().rss / 2 ** 20, 1)}
    except Exception:  # optional: psutil missing -> fields left out
        return {}


class Pipeline:
    def __init__(self, video=DEFAULT_VIDEO, weights=DEFAULT_WEIGHTS, runs_dir=DEFAULT_RUNS_DIR, session_id=None,
                 stride=3, imgsz=800, det_conf=0.10, max_seconds=None, gaps=(), vlm=True, vlm_queue=4,
                 vlm_wait_s=None, vlm_on=DEFAULT_VLM_ON, vlm_scene_reasons=DEFAULT_VLM_SCENE_REASONS,
                 status_every_s=5.0, analyze_fn=None, verify_fn=None,
                 tracker=None, check_ollama=True, log=print, source=None, on_frame=None, lifecycle=None,
                 vlm_priority=False, scene_vlm_interval_s=None, on_shutdown_tick=None, trigger=None):
        self.log = log
        # source: VideoFrameSource (default, from `video`) or a live source such as webcam.WebcamSource
        self.src = source if source is not None else VideoFrameSource(video, gaps=gaps, max_seconds=max_seconds)
        self.live = bool(getattr(self.src, "live", False))
        self.on_frame = on_frame  # optional hook(pipeline, frame) after each processed frame (preview, keys)
        self.stop_event = threading.Event()  # set() to end a live session cleanly
        self.abort_event = threading.Event()  # set() during shutdown to stop waiting for VLM answers
        self.on_shutdown_tick = on_shutdown_tick  # hook(pipeline, pending, seconds_left) while waiting
        # Live VLM policy (off by default so prerecorded video behaves exactly as before):
        #   vlm_priority: object events (appeared/disappeared) are served before, and may preempt, scene jobs;
        #                 scene jobs are only accepted when nothing is waiting.
        #   scene_vlm_interval_s: at most one scene_change VLM request per this many seconds.
        self.vlm_priority, self.scene_vlm_interval_s = vlm_priority, scene_vlm_interval_s
        self._last_scene_vlm_t = None
        self._last_queued = False
        self._last_t, self._last_capture = 0.0, None
        self.session_id = session_id or make_session_id(video, runs_dir)
        self.run_dir = os.path.join(runs_dir, self.session_id)
        os.makedirs(os.path.join(self.run_dir, "frames"), exist_ok=True)
        self.em = Emitter(self.session_id, JsonlSink(os.path.join(self.run_dir, "messages.jsonl")))
        self.debug = DebugLog(os.path.join(self.run_dir, "debug.jsonl"))
        self.tracker = tracker or OnlineTracker(weights, imgsz=imgsz, conf=det_conf)
        self.det_src = {"component": TRACKER_SRC_COMPONENT, "model": self.tracker.model_name}
        self.lifecycle = lifecycle or TrackLifecycle()  # tests may pass shorter grace periods
        from event_detector import EventTriggerStateMachine  # prototype module, reused unchanged
        self.trigger = trigger or EventTriggerStateMachine(max_motion_seconds=2.5, min_sample_diff=12.0)
        self.stride, self.vlm_on, self.vlm_wait_s = stride, set(vlm_on), vlm_wait_s
        self.vlm_scene_reasons = set(vlm_scene_reasons)
        self.status_every_s = status_every_s
        self.worker = VlmWorker(self.em, self.debug, analyze_fn=analyze_fn, verify_fn=verify_fn,
                                maxsize=vlm_queue, enabled=vlm, priority=vlm_priority)
        self._vlm_check = vlm and check_ollama and analyze_fn is None
        self.stats = {"frames": 0, "tracked_samples": 0, "gap_frames": 0, "events": {}, "cancelled": {},
                      "vlm_requested": 0, "vlm_queue_full": 0}
        self.vlm_decisions = {}  # admission decision -> count (diagnostics; also in debug.jsonl)
        self.proc_ms, self.latency_ms = [], []  # live only: per processed frame

    # ---------------------------------------------------------------- helpers
    def _vlm_job_for(self, event_type, event_id, frame_idx, t, image, mode, target=None, visible=(), capture=None,
                     priority=LOW):
        """Save the frame and queue a VLM job. Returns True if queued. Never blocks."""
        path = os.path.join(self.run_dir, "frames", f"f{frame_idx:06d}.jpg")
        if not os.path.exists(path) and not cv2.imwrite(path, image):
            self.debug.write("frame_save_failed", path=path)
            return False
        capture = capture if capture is not None else {"video_t_s": t}
        self.worker.submit(VlmJob(event_id, frame_idx, capture.get("video_t_s"), path,
                                  image_uri=f"frames/f{frame_idx:06d}.jpg", mode=mode, target=target,
                                  visible_tracks=list(visible), capture=capture), priority=priority)
        self.stats["vlm_requested"] += 1
        return True

    def _event(self, event_type, capture, dedup_key, vlm_args=None, **fields):
        """Emit an event first (vlm_requested says whether a VLM look was queued), then queue the job."""
        wants_vlm = event_type in self.vlm_on and vlm_args is not None and self.worker.enabled \
            and not self.worker.down
        priority = LOW if event_type == "scene_change" else HIGH
        queued, decision = self.worker.admission(priority) if wants_vlm else (False, None)
        event_id = self.em.next_id("event")
        src = SCENE_SRC if event_type == "scene_change" else EVENT_SRC
        self.em.emit("event", src, capture, msg_id=event_id, event_type=event_type,
                     dedup_key=dedup_key, vlm_requested=queued, **fields)
        self.stats["events"][event_type] = self.stats["events"].get(event_type, 0) + 1
        if wants_vlm:
            self.vlm_decisions[decision] = self.vlm_decisions.get(decision, 0) + 1
            self.debug.write("vlm_admission", request_ref=event_id, event_type=event_type,
                             priority="high" if priority == HIGH else "low", decision=decision,
                             queue_depth=self.worker.queue_depth(), in_flight=self.worker.in_flight is not None)
        self._last_queued = queued
        if queued:
            self._vlm_job_for(event_type, event_id, priority=priority, **vlm_args)
        elif wants_vlm and self.vlm_priority and priority == LOW:
            pass  # live policy: a scene look is optional; skipped while object work waits (logged above)
        elif wants_vlm:
            self.stats["vlm_queue_full"] += 1
            self.em.emit("error", {"component": "vlm", "model": "qwen2.5vl:3b"}, capture,
                         code="QUEUE_FULL", severity="info", recoverable=True, related_msg_id=event_id,
                         detail="VLM queue full; this event was not sent to the VLM.")
        return event_id

    def _status(self, capture, camera_state, component=MONITOR_SRC, fps=None):
        # video: frames inside simulated gaps; live: frames captured but never processed (overflow + stale)
        dropped = self.src.dropped_frames if self.live else self.stats["gap_frames"]
        cam = {"state": camera_state, "dropped_frames": dropped}
        if fps is not None:
            cam["fps"] = round(fps, 2)
        fields = {"camera": cam}
        if self.worker.enabled:
            fields["vlm"] = self.worker.status()
        if component is MONITOR_SRC:
            fields.update(_system_load())
        self.em.emit("sensor_status", component, capture, **fields)

    # ---------------------------------------------------------------- per frame
    def _track(self, frame):
        dets, persons = self.tracker.step(frame.image)
        outcomes = self.lifecycle.update(frame.t, frame.index, dets, persons, frame.image, capture=frame.capture)
        self.stats["tracked_samples"] += 1
        visible = self.lifecycle.visible()
        if visible:  # detector observation: emitted immediately, people never included (decision 4)
            self.em.emit("observation", self.det_src, frame.capture, provenance="observed",
                         frame_ref={"frame_id": frame.index},
                         objects=[A.detector_object(tr.id, tr.label, tr.last_conf, tr.last_box) for tr in visible])
        for o in outcomes:
            tr = o["track"]
            if o["type"] == "appeared":
                self._event("object_appeared", tr.first_capture, self._dedup(tr, "object_appeared"),
                            vlm_args=dict(frame_idx=frame.index, t=frame.t, image=frame.image, mode="targeted",
                                          target=(tr.id, tr.label), capture=frame.capture),
                            objects=[A.track_ref(tr.id)], priority=0.5, to_location=A.UNKNOWN_LOCATION,
                            frame_refs=[{"frame_id": tr.first_frame}],
                            evidence={"track_id": tr.id, "class": tr.label, "track_samples": tr.samples,
                                      "max_conf": round(tr.max_conf, 3), **self._confirmed_at(frame),
                                      **self._episode(tr)})
            elif o["type"] == "disappeared":
                self._event("object_disappeared", tr.last_capture,
                            self._dedup(tr, "object_disappeared"),
                            vlm_args=dict(frame_idx=tr.last_frame, t=tr.last_t, image=tr.last_image,
                                          mode="targeted", target=(tr.id, tr.label), capture=tr.last_capture),
                            objects=[A.track_ref(tr.id)], priority=o["priority"],
                            from_location=A.UNKNOWN_LOCATION, to_location=A.UNKNOWN_LOCATION,
                            frame_refs=[{"frame_id": tr.last_frame}, {"frame_id": o["frame"]}],
                            evidence={**o["evidence"], "class": tr.label, **self._episode(tr)})
            elif o["type"] == "reopened":
                self.stats["reopened"] = self.stats.get("reopened", 0) + 1
                self.debug.write("track_reopened", track_id=tr.id, cls=tr.label, samples=tr.samples,
                                 times=tr.reopened)
            else:
                self._cancelled(o)
            if tr.closed:
                tr.last_image = None  # release the frame

    @staticmethod
    def _dedup(tr, event_type):
        """track:17|object_appeared|unknown. If the same ByteTrack id returns after an object_disappeared event
        (a genuinely new appearance), its events get '|episode:N' (N >= 2) so the dedup_key stays unique."""
        key = f"{A.track_ref(tr.id)}|{event_type}|unknown"
        return key if tr.episode == 1 else f"{key}|episode:{tr.episode}"

    @staticmethod
    def _episode(tr):
        return {} if tr.episode == 1 else {"track_episode": tr.episode}

    def _confirmed_at(self, frame):
        """Video: confirmed_at_video_t_s (unchanged). Live: confirmed_at_mono_ns (same clock as t_capture_mono_ns)."""
        if "video_t_s" in frame.capture:
            return {"confirmed_at_video_t_s": frame.t}
        return {"confirmed_at_mono_ns": frame.capture["t_capture_mono_ns"]}

    def _cancelled(self, o):
        tr = o["track"]
        self.stats["cancelled"][o["reason"]] = self.stats["cancelled"].get(o["reason"], 0) + 1
        self.debug.write("disappearance_cancelled", track_id=tr.id, cls=tr.label, reason=o["reason"],
                         **({"last_seen_mono_ns": tr.last_capture["t_capture_mono_ns"]} if self.live
                            else {"last_seen_video_t_s": tr.last_t}), samples=tr.samples)

    def _scene_change(self, frame, decision):
        visible = [(tr.id, tr.label) for tr in self.lifecycle.visible()]
        vlm_args = None  # None = this event does not ask the VLM (vlm_requested false, no QUEUE_FULL error)
        throttled = (self.scene_vlm_interval_s is not None and self._last_scene_vlm_t is not None
                     and frame.t - self._last_scene_vlm_t < self.scene_vlm_interval_s)
        if decision.get("trigger_reason") in self.vlm_scene_reasons and throttled and self.worker.enabled:
            self.vlm_decisions["scene_throttled"] = self.vlm_decisions.get("scene_throttled", 0) + 1
            self.debug.write("vlm_admission", event_type="scene_change", priority="low", decision="scene_throttled",
                             seconds_since_last=round(frame.t - self._last_scene_vlm_t, 2),
                             queue_depth=self.worker.queue_depth())
        elif decision.get("trigger_reason") in self.vlm_scene_reasons:
            vlm_args = dict(frame_idx=frame.index, t=frame.t, image=frame.image, mode="general", visible=visible,
                            capture=frame.capture)
        self._event("scene_change", frame.capture, f"scene|scene_change|{frame.index}", vlm_args=vlm_args,
                    objects=[], priority=0.3, frame_refs=[{"frame_id": frame.index}],
                    evidence=A.scene_change_evidence(decision))
        if vlm_args is not None and self._last_queued:
            self._last_scene_vlm_t = frame.t

    # ---------------------------------------------------------------- main loop
    def run(self):
        """
        Process the source until it ends (video) or stop_event is set (live: Q, Ctrl+C). Shutdown always
        completes, even after an error or KeyboardInterrupt: pending disappearances are cancelled, every
        accepted VLM request gets exactly one terminal result (answer, error or VLM_TIMEOUT), messages.jsonl is
        closed and summary.json written. An error is re-raised after that.
        """
        t_wall0 = time.monotonic()
        error = None
        try:
            self._start()
            self._loop(False, 0.0, 0.0, time.monotonic(), 0)
        except BaseException as exc:  # incl. KeyboardInterrupt: clean up first, re-raise afterwards
            error = exc
            if isinstance(exc, KeyboardInterrupt):
                self.abort_event.set()  # interrupted: do not wait for the VLM
                self.log("[shutdown] interrupted")
            else:
                self._internal_error(exc)
        finally:
            if self.live:
                try:
                    self.src.stop()
                except Exception as exc:  # never block the rest of the shutdown
                    self.log(f"[shutdown] camera stop failed: {exc!r}")
        summary = self._finish(self._last_t, t_wall0, error)
        if error is not None:
            raise error
        return summary

    def _start(self):
        if self._vlm_check:
            import vlm_to_memory
            ok, msg = vlm_to_memory.check_ollama_available()
            if not ok:
                self.worker.mark_down()
                cap = self.src.capture_now() if self.live else {"video_t_s": 0.0}
                self.em.emit("error", {"component": "vlm", "model": "qwen2.5vl:3b"}, cap,
                             code="VLM_UNAVAILABLE", severity="warning", recoverable=True, detail=msg)
            self.log(f"[vlm] {msg}")
        if self.live:
            self.log(f"[run] session {self.session_id}: live {self.src.path} -> {self.run_dir}")
        else:
            self.log(f"[run] session {self.session_id}: {self.src.frame_count} frames @ {self.src.fps:.2f} fps "
                     f"({self.src.width}x{self.src.height}) -> {self.run_dir}")

    def _end_capture(self, last_t):
        return self.src.capture_now() if self.live else {"video_t_s": last_t}

    def _internal_error(self, exc):
        self.log(f"[error] {exc!r}")
        try:
            self.em.emit("error", MONITOR_SRC, self._end_capture(self._last_t), code="INTERNAL",
                         severity="critical", recoverable=False,
                         detail=f"Perception stopped: {type(exc).__name__}: {exc}"[:500])
        except Exception:
            pass

    def _loop(self, in_gap, last_t, next_status, window_t0, window_frames):
        for frame in self.src:
            if self.stop_event.is_set():
                break
            last_t = frame.t
            self._last_t, self._last_capture = frame.t, frame.capture
            self.stats["frames"] += 1
            if frame.image is None:  # camera unavailable: a visibility gap, not evidence of anything
                self.stats["gap_frames"] += 1
                if not in_gap:
                    in_gap = True
                    self.lifecycle.pause()
                    self._status(frame.capture, "disconnected", component=CAPTURE_SRC, fps=0.0)
                    self.em.emit("error", CAPTURE_SRC, frame.capture, code="CAMERA_DISCONNECTED",
                                 severity="warning", recoverable=True,
                                 detail="No frames from the camera; visibility gap, not a disappearance.")
                if self.on_frame:
                    self.on_frame(self, frame)
                continue
            if in_gap:
                in_gap = False
                self.lifecycle.pause()  # the first sample after the gap adds no missing time
                self._status(frame.capture, "ok", component=CAPTURE_SRC)
            t_proc0 = time.perf_counter()
            window_frames += 1
            decision = self.trigger.update(frame.image, current_time=frame.t)
            if frame.index % self.stride == 0 or decision["should_trigger"]:
                self._track(frame)
            if decision["should_trigger"]:
                self._scene_change(frame, decision)
            if self.live:  # processing time, and capture -> messages written (end-to-end latency)
                self.proc_ms.append((time.perf_counter() - t_proc0) * 1000)
                self.latency_ms.append((now_ns() - frame.capture["t_capture_mono_ns"]) / 1e6)
            if frame.t >= next_status:
                elapsed = time.monotonic() - window_t0
                self._status(frame.capture, "ok", fps=window_frames / elapsed if elapsed > 0 else None)
                window_t0, window_frames = time.monotonic(), 0
                next_status = frame.t + self.status_every_s
                self.log(f"[run] video t={frame.t:6.2f}s  samples={self.stats['tracked_samples']}  "
                         f"messages={sum(self.em.counts.values())}  vlm={self.worker.status()}")
            if self.on_frame:
                self.on_frame(self, frame)
        return last_t

    def _finish(self, last_t, t_wall0, error=None):
        abandoned = []
        try:
            # end of video / live session: pending disappearances are cancelled (no new events or VLM jobs)
            try:
                for o in self.lifecycle.finish("end_of_session" if self.live else "end_of_video"):
                    self._cancelled(o)
                self._status(self._end_capture(last_t), "ok")
            except Exception as exc:
                self.log(f"[shutdown] {exc!r}")
            pending = self.worker.pending_count() if self.worker.enabled else 0
            if pending:
                wait = "until all are answered" if self.vlm_wait_s is None else f"up to {self.vlm_wait_s:g} s"
                self.log(f"[shutdown] waiting {wait} for {pending} pending VLM request(s)")

            def tick(n, left):
                if left is not None:
                    self.log(f"[shutdown] {n} VLM request(s) pending, {left:.0f} s left")
                if self.on_shutdown_tick:
                    self.on_shutdown_tick(self, n, left)

            abandoned = self.worker.stop(wait_s=self.vlm_wait_s, abort=self.abort_event, on_tick=tick)
            waited = "skipped (stop requested)" if self.abort_event.is_set() else f"waited {self.vlm_wait_s} s"
            for job in abandoned:  # exactly one terminal result for each accepted request without one
                try:
                    self.em.emit("error", {"component": "vlm", "model": "qwen2.5vl:3b"}, job.capture_fields(),
                                 code="VLM_TIMEOUT", severity="warning", recoverable=True,
                                 related_msg_id=job.request_ref,
                                 detail=f"No answer before shutdown ({waited}); request dropped. "
                                        "The detector observations stand.")
                except Exception as exc:
                    self.log(f"[shutdown] could not write VLM_TIMEOUT for {job.request_ref}: {exc!r}")
        finally:
            self.em.close()
            summary = {
                "session_id": self.session_id, "video": os.path.basename(self.src.path), "fps": self.src.fps,
                "video_seconds_processed": last_t, "wall_seconds": round(time.monotonic() - t_wall0, 1),
                **self.stats, "messages": dict(self.em.counts),
                "vlm_answers": self.worker.done, "vlm_errors": self.worker.failed,
                "vlm_timeouts": len(abandoned), "vlm_preempted": self.worker.preempted,
                "vlm_decisions": dict(self.vlm_decisions),
                "shutdown": {"error": None if error is None else repr(error),
                             "vlm_wait_s": self.vlm_wait_s, "wait_aborted": self.abort_event.is_set()},
                "messages_path": os.path.join(self.run_dir, "messages.jsonl"),
            }
            if self.live:
                try:
                    summary["live"] = self._live_metrics(time.monotonic() - t_wall0)
                except Exception as exc:
                    summary["live"] = {"error": repr(exc)}
            with open(os.path.join(self.run_dir, "summary.json"), "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)
            self.log(f"[done] {json.dumps(summary)}")
        return summary

    def _live_metrics(self, wall_s):
        src, w = self.src, self.worker
        processed = len(self.proc_ms)
        span = (src.last_capture_mono - src.first_capture_mono) / 1e9 if src.captured > 1 else None
        return {
            "session_wall_s": round(wall_s, 1),
            "camera": {"index": src.camera, "width": src.width, "height": src.height,
                       "driver_fps": src.fps},
            "capture_fps": round(src.capture_fps(), 2) if src.capture_fps() else None,
            "processed_fps": round(processed / span, 2) if span else None,
            "frames": {"captured": src.captured, "processed": processed, "dropped_total": src.dropped_frames,
                       "dropped_overflow": src.overflow, "dropped_stale": src.stale, "failed_reads": src.failed_reads,
                       "gap_frames": self.stats["gap_frames"]},
            "buffer": {"size": src.buffer_size, "max_fill": src.max_buffer_fill, "overflow_events": src.overflow},
            "camera_disconnects": src.disconnects, "camera_reconnects": src.reconnects,
            "processing_ms": _ms_stats(self.proc_ms),
            "capture_to_output_latency_ms": _ms_stats(self.latency_ms),
            "vlm": {"requested": self.stats["vlm_requested"], "answered": w.done, "failed": w.failed,
                    "queue_full": self.stats["vlm_queue_full"], "queue_size": w.maxsize,
                    "max_queue_depth": w.max_queue_depth, "preempted": w.preempted,
                    "decisions": dict(self.vlm_decisions),
                    "service_ms": _ms_stats(w.service_ms), "request_to_answer_ms": _ms_stats(w.request_ms)},
        }


def _parse_gap(text):
    a, b = text.split(":")
    return float(a), float(b)


def main(argv=None):
    p = argparse.ArgumentParser(description="Person A perception: video -> V1 contract messages (JSONL).")
    p.add_argument("video", nargs="?", default=DEFAULT_VIDEO)
    p.add_argument("--weights", default=DEFAULT_WEIGHTS)
    p.add_argument("--runs-dir", default=DEFAULT_RUNS_DIR)
    p.add_argument("--session-id")
    p.add_argument("--stride", type=int, default=3, help="track every Nth frame (default 3)")
    p.add_argument("--imgsz", type=int, default=800)
    p.add_argument("--max-seconds", type=float, help="stop after this much video time")
    p.add_argument("--gap", type=_parse_gap, action="append", default=[], metavar="START:END",
                   help="simulate a camera disconnect between these video times (repeatable)")
    p.add_argument("--no-vlm", action="store_true", help="detector/tracker only")
    p.add_argument("--vlm-queue", type=int, default=4)
    p.add_argument("--vlm-wait-s", type=float, default=None,
                   help="max seconds to wait for queued VLM answers at the end (default: wait for all)")
    p.add_argument("--vlm-on", nargs="+", default=list(DEFAULT_VLM_ON),
                   choices=["object_appeared", "object_disappeared", "scene_change"])
    p.add_argument("--vlm-scene-reasons", nargs="+", default=list(DEFAULT_VLM_SCENE_REASONS),
                   choices=list(TRIGGER_REASONS),
                   help="which scene_change triggers ask the VLM (default: motion_settled manual_one_shot)")
    args = p.parse_args(argv)
    Pipeline(video=args.video, weights=args.weights, runs_dir=args.runs_dir, session_id=args.session_id,
             stride=args.stride, imgsz=args.imgsz, max_seconds=args.max_seconds, gaps=args.gap,
             vlm=not args.no_vlm, vlm_queue=args.vlm_queue, vlm_wait_s=args.vlm_wait_s,
             vlm_on=args.vlm_on, vlm_scene_reasons=args.vlm_scene_reasons).run()


if __name__ == "__main__":
    main()
