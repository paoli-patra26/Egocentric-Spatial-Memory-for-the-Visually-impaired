"""Run the perception pipeline on a LIVE webcam and write V1 contract messages to JSONL.

    .venv\\Scripts\\python.exe -m perception.run_webcam                         (camera 0, VLM on, preview window)
    .venv\\Scripts\\python.exe -m perception.run_webcam --no-vlm --max-seconds 60
    .venv\\Scripts\\python.exe -m perception.run_webcam --camera 1 --no-window

Stopping (graceful in every case):
  * Q in the preview window or in this console, closing the preview window, Ctrl+C, or --max-seconds:
    no new frames or VLM requests are accepted, the preview closes, pending disappearances are cancelled
    (end_of_session), and the queued/in-flight VLM requests get up to --vlm-wait-s seconds (default 20).
  * Q or Ctrl+C again while waiting: stop waiting now.
  * Every accepted VLM request ends with exactly one terminal result: its answer, a VLM error, or VLM_TIMEOUT.
    messages.jsonl is flushed line by line and closed; summary.json is always written.

Same pipeline, same messages as run_video.py, with these live differences (see perception/README.md):
  * capture time = t_capture_mono_ns + t_capture_wall stamped when the frame was read (no video_t_s);
  * frames are taken from a small latest-frame buffer: when processing is slower than the camera, old frames
    are dropped (counted), never queued;
  * every processed frame is tracked (stride 1), because the buffer already skips frames;
  * VLM priority: object events (appeared/disappeared) go first and may preempt a waiting scene request;
    scene requests are accepted only when nothing is waiting and at most once every --scene-vlm-interval-s.
Output in runs/<session_id>/ (messages.jsonl, debug.jsonl, frames/, summary.json with measured FPS/latency).
"""
import argparse
import signal
import sys

import cv2

from perception import DEFAULT_RUNS_DIR, DEFAULT_WEIGHTS
from perception.emitter import make_session_id
from perception.run_video import DEFAULT_VLM_ON, DEFAULT_VLM_SCENE_REASONS, TRIGGER_REASONS, Pipeline
from perception.webcam import WebcamSource, default_open

WINDOW = "perception (Q to quit)"
QUIT_KEYS = (ord("q"), ord("Q"))


def console_q():
    """True if Q was typed in this console (Windows; non-blocking)."""
    if sys.platform != "win32":
        return False
    import msvcrt
    try:
        while msvcrt.kbhit():
            if msvcrt.getwch() in ("q", "Q"):
                return True
    except Exception:  # no console attached
        return False
    return False


class Controls:
    """
    Preview window + quit handling. Called from the processing thread (Pipeline.on_frame) and while waiting for
    VLM answers at shutdown (Pipeline.on_shutdown_tick). First quit request -> pipeline.stop_event (graceful
    shutdown); a second one during the VLM wait -> pipeline.abort_event (stop waiting, emit VLM_TIMEOUTs).
    """

    def __init__(self, show_window=True, key_fn=None, console_fn=console_q, out=print):
        self.show_window = show_window
        self.key_fn = key_fn or (lambda: cv2.waitKey(1) & 0xFF)
        self.console_fn = console_fn
        self.out = out
        self.window_open = False
        self.quit_requests = 0

    # -- quit
    def request_quit(self, pipeline, why):
        self.quit_requests += 1
        if not pipeline.stop_event.is_set():
            pipeline.stop_event.set()
            self.close()
            pending = pipeline.worker.pending_count() if pipeline.worker.enabled else 0
            self.out(f"[shutdown] {why}: stopping; {pending} VLM request(s) pending "
                     f"(max wait {pipeline.vlm_wait_s} s; press Q or Ctrl+C again to stop waiting)", flush=True)
        elif not pipeline.abort_event.is_set():
            pipeline.abort_event.set()
            self.out(f"[shutdown] {why} again: not waiting for the VLM any longer", flush=True)

    def install_sigint(self, pipeline):
        handler = lambda *_: self.request_quit(pipeline, "Ctrl+C")
        signal.signal(signal.SIGINT, handler)
        return handler

    # -- hooks
    def on_frame(self, pipeline, frame):
        if pipeline.stop_event.is_set():
            return
        if self.show_window and frame.image is not None:
            cv2.imshow(WINDOW, self._draw(pipeline, frame))
            self.window_open = True
        if self.window_open:
            if self.key_fn() in QUIT_KEYS:
                return self.request_quit(pipeline, "Q pressed")
            if self._window_closed():
                return self.request_quit(pipeline, "preview window closed")
        if self.console_fn():
            self.request_quit(pipeline, "Q pressed")

    def on_shutdown_tick(self, pipeline, pending, seconds_left):
        if self.console_fn():
            self.request_quit(pipeline, "Q pressed")

    # -- window
    def _window_closed(self):
        try:
            return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
        except cv2.error:
            return True

    @staticmethod
    def _draw(pipeline, frame):
        img = frame.image.copy()
        h, w = img.shape[:2]
        for tr in pipeline.lifecycle.visible():
            x1, y1, x2, y2 = (int(v * s) for v, s in zip(tr.last_box, (w, h, w, h)))
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 200, 0), 2)
            cv2.putText(img, f"{tr.label} #{tr.id} {tr.last_conf:.2f}", (x1, max(12, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1, cv2.LINE_AA)
        src, n = pipeline.src, len(pipeline.proc_ms)
        last = pipeline.proc_ms[-1] if n else 0.0
        st = pipeline.worker.status()
        text = (f"cam {src.capture_fps() or 0:.1f} fps | proc {last:.0f} ms | dropped {src.dropped_frames} | "
                f"vlm {st.get('state')} q={st.get('queue_depth', 0)}")
        cv2.putText(img, text, (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        return img

    def close(self):
        if self.window_open:
            try:
                cv2.destroyWindow(WINDOW)
                cv2.waitKey(1)  # let the GUI process the close
            except cv2.error:
                pass
            self.window_open = False


def build(argv=None, source=None, tracker=None, analyze_fn=None, verify_fn=None, controls=None):
    """Parse arguments and assemble (pipeline, controls). Tests pass fakes for the camera, tracker and VLM."""
    p = argparse.ArgumentParser(description="Person A perception: live webcam -> V1 contract messages (JSONL).")
    p.add_argument("--camera", type=int, default=0, help="OpenCV camera index (default 0)")
    p.add_argument("--width", type=int, help="requested capture width (driver may ignore it)")
    p.add_argument("--height", type=int, help="requested capture height")
    p.add_argument("--buffer", type=int, default=2, help="frame buffer size; older frames are dropped (default 2)")
    p.add_argument("--weights", default=DEFAULT_WEIGHTS)
    p.add_argument("--imgsz", type=int, default=640, help="YOLO input size (default 640; 800 = video default)")
    p.add_argument("--runs-dir", default=DEFAULT_RUNS_DIR)
    p.add_argument("--session-id")
    p.add_argument("--max-seconds", type=float, help="stop after this many seconds")
    p.add_argument("--no-window", action="store_true", help="no preview window (Q in the console still works)")
    p.add_argument("--no-vlm", action="store_true", help="detector/tracker only")
    p.add_argument("--vlm-queue", type=int, default=4, help="max VLM requests waiting (default 4)")
    p.add_argument("--vlm-wait-s", type=float, default=20.0,
                   help="shutdown deadline for pending VLM requests, then VLM_TIMEOUT (default 20)")
    p.add_argument("--scene-vlm-interval-s", type=float, default=30.0,
                   help="at most one scene_change VLM request per this many seconds (default 30)")
    p.add_argument("--no-vlm-priority", action="store_true",
                   help="plain FIFO VLM queue like the video pipeline (object events are not prioritised)")
    p.add_argument("--vlm-on", nargs="+", default=list(DEFAULT_VLM_ON),
                   choices=["object_appeared", "object_disappeared", "scene_change"])
    p.add_argument("--vlm-scene-reasons", nargs="+", default=list(DEFAULT_VLM_SCENE_REASONS),
                   choices=list(TRIGGER_REASONS))
    args = p.parse_args(argv)

    source = source or WebcamSource(args.camera, buffer_size=args.buffer, max_seconds=args.max_seconds,
                                    open_fn=lambda cam: default_open(cam, width=args.width, height=args.height))
    controls = controls or Controls(show_window=not args.no_window)
    session_id = args.session_id or make_session_id(f"webcam{args.camera}", args.runs_dir)
    pipeline = Pipeline(source=source, weights=args.weights, runs_dir=args.runs_dir, session_id=session_id,
                        stride=1, imgsz=args.imgsz, vlm=not args.no_vlm, vlm_queue=args.vlm_queue,
                        vlm_wait_s=args.vlm_wait_s, vlm_on=args.vlm_on, vlm_scene_reasons=args.vlm_scene_reasons,
                        vlm_priority=not args.no_vlm_priority, scene_vlm_interval_s=args.scene_vlm_interval_s,
                        on_frame=controls.on_frame, on_shutdown_tick=controls.on_shutdown_tick,
                        tracker=tracker, analyze_fn=analyze_fn, verify_fn=verify_fn,
                        log=lambda *a: print(*a, flush=True))
    return pipeline, controls


def main(argv=None):
    try:
        sys.stdout.reconfigure(line_buffering=True)  # logs reach a redirected file immediately
    except Exception:
        pass
    pipeline, controls = build(argv)
    controls.install_sigint(pipeline)  # Ctrl+C -> graceful shutdown (twice: stop waiting for the VLM)
    print(f"[webcam] {pipeline.src.path}: press Q (window or console) or Ctrl+C to stop", flush=True)
    try:
        summary = pipeline.run()
    finally:
        controls.close()
    live = summary.get("live", {})
    print(f"[webcam] capture {live.get('capture_fps')} fps, processed {live.get('processed_fps')} fps, "
          f"latency {live.get('capture_to_output_latency_ms')}, dropped {live.get('frames', {}).get('dropped_total')}, "
          f"VLM answered {summary.get('vlm_answers')} / timeouts {summary.get('vlm_timeouts')} -> "
          f"{pipeline.run_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
