"""
Lightweight local web server for the Egocentric Spatial Memory UI.

Standard library only. Deliberately imports NONE of the VLM / memory / graph modules,
so starting the UI can never trigger a VLM call or touch spatial_memory.db.

Run from D:\\EgocentricMemory:
    .\\.venv\\Scripts\\python.exe webapp\\server.py
"""
import json
import mimetypes
import os
import re
import sys
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

ROOT = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(ROOT)
sys.path.insert(0, PROJECT)  # lets webapp import the existing backend modules
STATIC = os.path.join(ROOT, "static")
MOCK = os.path.join(ROOT, "mock", "demo_analysis.json")
UPLOADS = os.path.join(ROOT, "uploads")
HOST, PORT = "127.0.0.1", 8765
MAX_UPLOAD = 1024 * 1024 * 1024  # 1 GB

os.makedirs(UPLOADS, exist_ok=True)

try:
    import analysis  # imports the real pipeline modules; makes NO VLM calls at import time
    MANAGER = analysis.Manager()
    MANAGER.scan_uploads(UPLOADS)
    if __name__ == "__main__":
        MANAGER.start_tracking_worker()  # detection/tracking runs in the background, never blocks the UI
    BACKEND_CONNECTED, BACKEND_ERROR = True, None
except Exception as _e:  # keep mock mode usable even if the backend cannot load
    analysis, MANAGER = None, None
    BACKEND_CONNECTED, BACKEND_ERROR = False, repr(_e)

SESSION_RE = re.compile(r"^/api/session/([0-9a-f]{16})/(\w+)$")



class Handler(BaseHTTPRequestHandler):
    server_version = "EgoMemUI/0.1"

    def log_message(self, fmt, *args):
        sys.stderr.write("[ui] " + fmt % args + "\n")

    # ---------- helpers
    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _file(self, path, ctype=None, ranged=False):
        if not os.path.isfile(path):
            return self._json(404, {"error": "not found"})
        size = os.path.getsize(path)
        ctype = ctype or mimetypes.guess_type(path)[0] or "application/octet-stream"
        start, end, code = 0, size - 1, 200
        rng = self.headers.get("Range") if ranged else None
        if rng:
            m = re.match(r"bytes=(\d*)-(\d*)", rng)
            if m:
                if m.group(1):
                    start = int(m.group(1))
                    if m.group(2):
                        end = min(int(m.group(2)), size - 1)
                elif m.group(2):
                    start = max(0, size - int(m.group(2)))
                if start > end or start >= size:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
                code = 206
        length = end - start + 1
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(length))
        if ranged:
            self.send_header("Accept-Ranges", "bytes")
        if code == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        if not ranged:
            self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            with open(path, "rb") as f:
                f.seek(start)
                left = length
                while left > 0:
                    chunk = f.read(min(65536, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def _not_connected(self):
        self._json(501, {
            "error": "backend_not_connected",
            "message": "Backend failed to load: " + str(BACKEND_ERROR),
        })

    def _body(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length > 1_000_000:
            raise ValueError("request body too large")
        raw = self.rfile.read(length) if length else b""
        if not raw:
            return {}
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    def _session_get(self, sid, action):
        s = MANAGER.get(sid)
        if action == "status":
            return self._json(200, s.status_dict())
        if not s.revealed and action in ("analysis", "detections", "graph", "events", "alerts", "tracks", "errors"):
            # Unknown / not yet analysed video: never serve stored results of earlier runs.
            empty = {"session_id": s.id, "duration": s.duration, "status": "not_analysed", "processed_t": None,
                     "objects": [], "events": [], "graph": {"nodes": [], "edges": []}, "frames": [],
                     "yolo_detections": {}, "data_source": "none"}
            if action == "analysis":
                return self._json(200, {**empty, "status_info": s.status_dict()})
            if action == "tracks":
                return self._json(200, {"status": "not_analysed", "progress": 0, "error": None, "samples": []})
            return self._json(200, {"frames": [], "events": [], "alerts": [], "errors": [], "nodes": [], "edges": [],
                                    "data_source": "none", "status": "not_analysed"})
        if action == "analysis":
            return self._json(200, {**s.analysis(), "status_info": s.status_dict()})
        a = s.analysis() if action in ("detections", "graph", "events", "alerts") else None
        if action == "detections":
            return self._json(200, {"frames": a["frames"], "data_source": a["data_source"]})
        if action == "graph":
            return self._json(200, a["graph"])
        if action == "events":
            return self._json(200, {"events": a["events"]})
        if action == "alerts":
            kinds = ("carried", "suspected_movement", "not_visible")
            return self._json(200, {"alerts": [e for e in a["events"] if e["type"] in kinds or e.get("resolves_movement")]})
        if action == "tracks":
            doc = s.load_tracks()
            if doc is None:
                return self._json(200, {"status": s.tracks_status, "progress": s.tracks_progress,
                                        "error": s.tracks_error, "samples": []})
            return self._json(200, {**doc, "status": "done"})
        if action == "errors":
            return self._json(200, {"errors": s.errors, "vlm_calls_this_run": s.run_new_calls,
                                    "vlm_calls_lifetime": s.total_new_calls})
        self._json(404, {"error": "unknown action"})

    def _session_post(self, sid, action):
        s = MANAGER.get(sid)
        body = self._body()
        if action == "start":
            mode = body.get("mode")
            if mode not in ("cached", "real"):
                return self._json(400, {"error": "mode must be 'cached' or 'real'"})
            cfg = {"interval_s": float(body.get("interval_s", 6.0)),
                   "max_frames": int(body.get("max_frames", 14)),
                   "watchlist": [str(w).strip() for w in (body.get("watchlist") or []) if str(w).strip()][:5],
                   "frames": body.get("frames"), "refresh": bool(body.get("refresh", False)),
                   "rebuild": bool(body.get("rebuild", False))}
            if not 1.0 <= cfg["interval_s"] <= 60.0:
                return self._json(400, {"error": "interval_s must be between 1 and 60"})
            if not 1 <= cfg["max_frames"] <= analysis.MAX_FRAMES_LIMIT:
                return self._json(400, {"error": f"max_frames must be 1..{analysis.MAX_FRAMES_LIMIT}"})
            if cfg["frames"] is not None:
                f = cfg["frames"]
                if (not isinstance(f, list) or not f or len(f) > analysis.MAX_FRAMES_LIMIT
                        or not all(isinstance(i, int) and 0 <= i < s.frame_count for i in f)):
                    return self._json(400, {"error": f"frames must be 1..{analysis.MAX_FRAMES_LIMIT} ints in [0,{s.frame_count})"})
            try:
                s.start(mode, cfg)
            except RuntimeError as e:
                return self._json(409, {"error": str(e)})
            return self._json(202, s.status_dict())
        if action in ("pause", "resume", "stop"):
            getattr(s, action)()
            return self._json(200, s.status_dict())
        if action == "search":
            if not s.revealed:
                return self._json(200, {"status": "not_analysed",
                                        "message": "Unknown video — analysis not started. Click Analyse Video first."})
            q = str(body.get("q", "")).strip()
            if not q or len(q) > 300:
                return self._json(400, {"error": "q must be 1..300 characters"})
            return self._json(200, s.search(q, body.get("t")))
        self._json(404, {"error": "unknown action"})

    # ---------- routes
    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        if path in ("/", "/index.html"):
            return self._file(os.path.join(STATIC, "index.html"))
        if path == "/api/mode":
            return self._json(200, {"backend_connected": BACKEND_CONNECTED, "backend_error": BACKEND_ERROR,
                                    "modes": ["mock"] + (["cached", "real"] if BACKEND_CONNECTED else [])})
        if path == "/api/mock/analysis":
            with open(MOCK, encoding="utf-8") as f:
                return self._json(200, json.load(f))
        if path == "/api/predefined_videos":
            if not BACKEND_CONNECTED:
                return self._not_connected()
            return self._json(200, {"videos": MANAGER.predefined_list()})
        if path.startswith("/api/video/"):
            if not BACKEND_CONNECTED:
                return self._not_connected()
            sid = path[len("/api/video/"):]
            try:
                s = MANAGER.get(sid)
                return self._file(s.video_path, ctype="video/mp4", ranged=True)
            except KeyError as e:
                return self._json(404, {"error": str(e)})
        if path.startswith("/api/thumb/"):
            if not BACKEND_CONNECTED:
                return self._not_connected()
            sid = path[len("/api/thumb/"):]
            try:
                s = MANAGER.get(sid)
                tpath = s.ensure_thumbnail(0)
                return self._file(tpath, ctype="image/jpeg")
            except KeyError as e:
                return self._json(404, {"error": str(e)})
        if path.startswith("/api/session") or path == "/api/sessions" or path == "/api/compare":
            if not BACKEND_CONNECTED:
                return self._not_connected()
            try:
                if path == "/api/sessions":
                    return self._json(200, {"sessions": [{**s.status_dict(), "url": f"/api/video/{s.id}"}
                                                         for s in MANAGER.sessions.values()]})
                if path == "/api/compare":
                    qs = parse_qs(parsed.query)
                    return self._json(200, MANAGER.compare(qs.get("a", [""])[0], qs.get("b", [""])[0]))
                m = SESSION_RE.match(path)
                if not m:
                    return self._json(404, {"error": "not found"})
                return self._session_get(*m.groups())
            except KeyError as e:
                return self._json(404, {"error": str(e)})
            except Exception as e:
                return self._json(500, {"error": repr(e)})
        if path.startswith("/uploads/"):
            name = os.path.basename(path)
            return self._file(os.path.join(UPLOADS, name), ranged=True)
        if path.startswith("/static/"):
            rel = os.path.normpath(path[len("/static/"):])
            if rel.startswith(".."):
                return self._json(403, {"error": "forbidden"})
            return self._file(os.path.join(STATIC, rel))
        self._json(404, {"error": "not found"})

    def do_POST(self):
        path = urlparse(self.path).path
        if path == "/api/upload":
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0 or length > MAX_UPLOAD:
                return self._json(400, {"error": "Invalid upload size: video file must be non-empty and under 1 GB."})
            orig_filename = os.path.basename(self.headers.get("X-Filename", "") or "uploaded_video.mp4")
            ext = os.path.splitext(orig_filename)[1].lower()
            if ext not in (".mp4", ".webm", ".mov", ".m4v", ".mkv"):
                return self._json(400, {"error": f"Unsupported video format '{ext or 'none'}'. Supported formats: .mp4, .webm, .mov, .m4v, .mkv."})
            name = uuid.uuid4().hex + ext
            dest = os.path.join(UPLOADS, name)
            left = length
            with open(dest, "wb") as f:
                while left > 0:
                    chunk = self.rfile.read(min(1 << 20, left))
                    if not chunk:
                        break
                    f.write(chunk)
                    left -= len(chunk)
            # Validate video stream readability via OpenCV before registering
            if BACKEND_CONNECTED and analysis is not None:
                cap = analysis.cv2.VideoCapture(dest)
                is_opened = cap.isOpened()
                f_count = int(cap.get(analysis.cv2.CAP_PROP_FRAME_COUNT) or 0) if is_opened else 0
                fps_val = float(cap.get(analysis.cv2.CAP_PROP_FPS) or 0.0) if is_opened else 0.0
                w_val = int(cap.get(analysis.cv2.CAP_PROP_FRAME_WIDTH) or 0) if is_opened else 0
                h_val = int(cap.get(analysis.cv2.CAP_PROP_FRAME_HEIGHT) or 0) if is_opened else 0
                ok_frame, _ = cap.read() if is_opened else (False, None)
                cap.release()
                if not (is_opened and ok_frame and f_count > 0 and fps_val > 0 and w_val > 0 and h_val > 0):
                    try:
                        os.remove(dest)
                    except OSError:
                        pass
                    return self._json(400, {"error": "Invalid or unreadable video file: could not decode video frames."})
            out = {"url": f"/uploads/{name}", "bytes": length, "filename": orig_filename}
            if BACKEND_CONNECTED:
                try:
                    sess, created = MANAGER.register(dest, orig_filename)
                    if not (sess.thread and sess.thread.is_alive()):
                        sess.revealed = False   # a fresh upload is an unknown video until Analyse is clicked
                        sess.replay = False
                    MANAGER.queue_tracking(sess)
                    if not created and os.path.abspath(sess.video_path) != os.path.abspath(dest):
                        try:
                            os.remove(dest)  # identical content already stored: reuse it
                        except OSError:
                            pass
                    st = sess.status_dict()
                    out.update({
                        "url": f"/api/video/{sess.id}",
                        "session_id": sess.id,
                        "new_session": created,
                        "filename": orig_filename,
                        "canonical_filename": sess.filename,
                        "video_sha256": sess.video_sha,
                        "duration": sess.duration,
                        "fps": round(sess.fps, 2),
                        "width": sess.width,
                        "height": sess.height,
                        "frame_count": sess.frame_count,
                        "status": sess.status,
                        "frames_done": st["frames_done"],
                        "prepared_session": st["prepared_session"],
                        "validated_dataset": st["validated_dataset"],
                        "default_watchlist": st["default_watchlist"],
                        "dataset_title": st["dataset_title"],
                    })
                except Exception as e:
                    out["session_error"] = repr(e)
            return self._json(200, out)
        if path.startswith("/api/session/"):
            if not BACKEND_CONNECTED:
                return self._not_connected()
            m = SESSION_RE.match(path)
            if not m:
                return self._json(404, {"error": "not found"})
            try:
                return self._session_post(*m.groups())
            except KeyError as e:
                return self._json(404, {"error": str(e)})
            except (ValueError, TypeError) as e:
                return self._json(400, {"error": str(e)})
            except Exception as e:
                return self._json(500, {"error": repr(e)})
        self._json(404, {"error": "not found"})



if __name__ == "__main__":
    ThreadingHTTPServer.allow_reuse_address = True
    bind_port = PORT
    srv = None
    for p in [PORT, 8766, 8767, 8768, 8080]:
        try:
            srv = ThreadingHTTPServer((HOST, p), Handler)
            bind_port = p
            break
        except OSError:
            continue
    if srv is None:
        srv = ThreadingHTTPServer((HOST, PORT), Handler)
        bind_port = PORT
    print(f"\n==================================================================")
    print(f" Egocentric Spatial Memory Assistant Dashboard is live:")
    print(f" Local URL:   http://localhost:{bind_port}")
    print(f" Loopback IP: http://{HOST}:{bind_port}")
    print(f"==================================================================\n", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass

