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
"""
import argparse
import json
import os
import time

import cv2

from perception import DEFAULT_RUNS_DIR, DEFAULT_VIDEO, DEFAULT_WEIGHTS
from perception import adapters as A
from perception.emitter import DebugLog, Emitter, JsonlSink, make_session_id
from perception.online_tracker import OnlineTracker, TrackLifecycle, VideoFrameSource
from perception.vlm_worker import VlmJob, VlmWorker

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
                 tracker=None, check_ollama=True, log=print):
        self.log = log
        self.src = VideoFrameSource(video, gaps=gaps, max_seconds=max_seconds)
        self.session_id = session_id or make_session_id(video, runs_dir)
        self.run_dir = os.path.join(runs_dir, self.session_id)
        os.makedirs(os.path.join(self.run_dir, "frames"), exist_ok=True)
        self.em = Emitter(self.session_id, JsonlSink(os.path.join(self.run_dir, "messages.jsonl")))
        self.debug = DebugLog(os.path.join(self.run_dir, "debug.jsonl"))
        self.tracker = tracker or OnlineTracker(weights, imgsz=imgsz, conf=det_conf)
        self.det_src = {"component": TRACKER_SRC_COMPONENT, "model": self.tracker.model_name}
        self.lifecycle = TrackLifecycle()
        from event_detector import EventTriggerStateMachine  # prototype module, reused unchanged
        self.trigger = EventTriggerStateMachine(max_motion_seconds=2.5, min_sample_diff=12.0)  # webapp settings
        self.stride, self.vlm_on, self.vlm_wait_s = stride, set(vlm_on), vlm_wait_s
        self.vlm_scene_reasons = set(vlm_scene_reasons)
        self.status_every_s = status_every_s
        self.worker = VlmWorker(self.em, self.debug, analyze_fn=analyze_fn, verify_fn=verify_fn,
                                maxsize=vlm_queue, enabled=vlm)
        self._vlm_check = vlm and check_ollama and analyze_fn is None
        self.stats = {"frames": 0, "tracked_samples": 0, "gap_frames": 0, "events": {}, "cancelled": {},
                      "vlm_requested": 0, "vlm_queue_full": 0}

    # ---------------------------------------------------------------- helpers
    def _vlm_job_for(self, event_type, event_id, frame_idx, t, image, mode, target=None, visible=()):
        """Save the frame and queue a VLM job. Returns True if queued. Never blocks."""
        path = os.path.join(self.run_dir, "frames", f"f{frame_idx:06d}.jpg")
        if not os.path.exists(path) and not cv2.imwrite(path, image):
            self.debug.write("frame_save_failed", path=path)
            return False
        self.worker.submit(VlmJob(event_id, frame_idx, t, path, image_uri=f"frames/f{frame_idx:06d}.jpg",
                                  mode=mode, target=target, visible_tracks=list(visible)))
        self.stats["vlm_requested"] += 1
        return True

    def _event(self, event_type, t, dedup_key, vlm_args=None, **fields):
        """Emit an event first (vlm_requested says whether a VLM look was queued), then queue the job."""
        wants_vlm = event_type in self.vlm_on and vlm_args is not None and self.worker.enabled \
            and not self.worker.down
        queued = wants_vlm and self.worker.has_capacity()
        event_id = self.em.next_id("event")
        src = SCENE_SRC if event_type == "scene_change" else EVENT_SRC
        self.em.emit("event", src, {"video_t_s": t}, msg_id=event_id, event_type=event_type,
                     dedup_key=dedup_key, vlm_requested=queued, **fields)
        self.stats["events"][event_type] = self.stats["events"].get(event_type, 0) + 1
        if queued:
            self._vlm_job_for(event_type, event_id, **vlm_args)
        elif wants_vlm:
            self.stats["vlm_queue_full"] += 1
            self.em.emit("error", {"component": "vlm", "model": "qwen2.5vl:3b"}, {"video_t_s": t},
                         code="QUEUE_FULL", severity="info", recoverable=True, related_msg_id=event_id,
                         detail="VLM queue full; this event was not sent to the VLM.")
        return event_id

    def _status(self, t, camera_state, component=MONITOR_SRC, fps=None):
        cam = {"state": camera_state, "dropped_frames": self.stats["gap_frames"]}
        if fps is not None:
            cam["fps"] = round(fps, 2)
        fields = {"camera": cam}
        if self.worker.enabled:
            fields["vlm"] = self.worker.status()
        if component is MONITOR_SRC:
            fields.update(_system_load())
        self.em.emit("sensor_status", component, {"video_t_s": t}, **fields)

    # ---------------------------------------------------------------- per frame
    def _track(self, frame):
        dets, persons = self.tracker.step(frame.image)
        outcomes = self.lifecycle.update(frame.t, frame.index, dets, persons, frame.image)
        self.stats["tracked_samples"] += 1
        visible = self.lifecycle.visible()
        if visible:  # detector observation: emitted immediately, people never included (decision 4)
            self.em.emit("observation", self.det_src, {"video_t_s": frame.t}, provenance="observed",
                         frame_ref={"frame_id": frame.index},
                         objects=[A.detector_object(tr.id, tr.label, tr.last_conf, tr.last_box) for tr in visible])
        for o in outcomes:
            tr = o["track"]
            if o["type"] == "appeared":
                self._event("object_appeared", tr.first_t, f"{A.track_ref(tr.id)}|object_appeared|unknown",
                            vlm_args=dict(frame_idx=frame.index, t=frame.t, image=frame.image, mode="targeted",
                                          target=(tr.id, tr.label)),
                            objects=[A.track_ref(tr.id)], priority=0.5, to_location=A.UNKNOWN_LOCATION,
                            frame_refs=[{"frame_id": tr.first_frame}],
                            evidence={"track_id": tr.id, "class": tr.label, "track_samples": tr.samples,
                                      "max_conf": round(tr.max_conf, 3), "confirmed_at_video_t_s": frame.t})
            elif o["type"] == "disappeared":
                self._event("object_disappeared", tr.last_t, f"{A.track_ref(tr.id)}|object_disappeared|unknown",
                            vlm_args=dict(frame_idx=tr.last_frame, t=tr.last_t, image=tr.last_image,
                                          mode="targeted", target=(tr.id, tr.label)),
                            objects=[A.track_ref(tr.id)], priority=o["priority"],
                            from_location=A.UNKNOWN_LOCATION, to_location=A.UNKNOWN_LOCATION,
                            frame_refs=[{"frame_id": tr.last_frame}, {"frame_id": o["frame"]}],
                            evidence={**o["evidence"], "class": tr.label})
            else:
                self._cancelled(o)
            if tr.closed:
                tr.last_image = None  # release the frame

    def _cancelled(self, o):
        tr = o["track"]
        self.stats["cancelled"][o["reason"]] = self.stats["cancelled"].get(o["reason"], 0) + 1
        self.debug.write("disappearance_cancelled", track_id=tr.id, cls=tr.label, reason=o["reason"],
                         last_seen_video_t_s=tr.last_t, samples=tr.samples)

    def _scene_change(self, frame, decision):
        visible = [(tr.id, tr.label) for tr in self.lifecycle.visible()]
        vlm_args = None  # None = this event does not ask the VLM (vlm_requested false, no QUEUE_FULL error)
        if decision.get("trigger_reason") in self.vlm_scene_reasons:
            vlm_args = dict(frame_idx=frame.index, t=frame.t, image=frame.image, mode="general", visible=visible)
        self._event("scene_change", frame.t, f"scene|scene_change|{frame.index}", vlm_args=vlm_args,
                    objects=[], priority=0.3, frame_refs=[{"frame_id": frame.index}],
                    evidence=A.scene_change_evidence(decision))

    # ---------------------------------------------------------------- main loop
    def run(self):
        t_wall0 = time.monotonic()
        if self._vlm_check:
            import vlm_to_memory
            ok, msg = vlm_to_memory.check_ollama_available()
            if not ok:
                self.worker.mark_down()
                self.em.emit("error", {"component": "vlm", "model": "qwen2.5vl:3b"}, {"video_t_s": 0.0},
                             code="VLM_UNAVAILABLE", severity="warning", recoverable=True, detail=msg)
            self.log(f"[vlm] {msg}")
        self.log(f"[run] session {self.session_id}: {self.src.frame_count} frames @ {self.src.fps:.2f} fps "
                 f"({self.src.width}x{self.src.height}) -> {self.run_dir}")
        in_gap, last_t, next_status = False, 0.0, 0.0
        window_t0, window_frames = time.monotonic(), 0
        for frame in self.src:
            last_t = frame.t
            self.stats["frames"] += 1
            if frame.image is None:  # camera unavailable: a visibility gap, not evidence of anything
                self.stats["gap_frames"] += 1
                if not in_gap:
                    in_gap = True
                    self.lifecycle.pause()
                    self._status(frame.t, "disconnected", component=CAPTURE_SRC, fps=0.0)
                    self.em.emit("error", CAPTURE_SRC, {"video_t_s": frame.t}, code="CAMERA_DISCONNECTED",
                                 severity="warning", recoverable=True,
                                 detail="No frames from the camera; visibility gap, not a disappearance.")
                continue
            if in_gap:
                in_gap = False
                self.lifecycle.pause()  # the first sample after the gap adds no missing time
                self._status(frame.t, "ok", component=CAPTURE_SRC)
            window_frames += 1
            decision = self.trigger.update(frame.image, current_time=frame.t)
            if frame.index % self.stride == 0 or decision["should_trigger"]:
                self._track(frame)
            if decision["should_trigger"]:
                self._scene_change(frame, decision)
            if frame.t >= next_status:
                elapsed = time.monotonic() - window_t0
                self._status(frame.t, "ok", fps=window_frames / elapsed if elapsed > 0 else None)
                window_t0, window_frames = time.monotonic(), 0
                next_status = frame.t + self.status_every_s
                self.log(f"[run] video t={frame.t:6.2f}s  samples={self.stats['tracked_samples']}  "
                         f"messages={sum(self.em.counts.values())}  vlm={self.worker.status()}")
        for o in self.lifecycle.finish():  # end of video: pending disappearances are cancelled
            self._cancelled(o)
        self._status(last_t, "ok")
        if self.worker.enabled and self.worker.pending:
            self.log(f"[vlm] waiting for {len(self.worker.pending)} VLM job(s)...")
        for job in self.worker.stop(wait_s=self.vlm_wait_s):
            self.em.emit("error", {"component": "vlm", "model": "qwen2.5vl:3b"}, {"video_t_s": job.video_t_s},
                         code="VLM_TIMEOUT", severity="warning", recoverable=True, related_msg_id=job.request_ref,
                         detail=f"No answer before shutdown (waited {self.vlm_wait_s} s); request dropped. "
                                "The detector observations stand.")
        self.em.close()
        summary = {
            "session_id": self.session_id, "video": os.path.basename(self.src.path), "fps": self.src.fps,
            "video_seconds_processed": last_t, "wall_seconds": round(time.monotonic() - t_wall0, 1),
            **self.stats, "messages": dict(self.em.counts),
            "vlm_answers": self.worker.done, "vlm_errors": self.worker.failed,
            "messages_path": os.path.join(self.run_dir, "messages.jsonl"),
        }
        with open(os.path.join(self.run_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        self.log(f"[done] {json.dumps(summary)}")
        return summary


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
