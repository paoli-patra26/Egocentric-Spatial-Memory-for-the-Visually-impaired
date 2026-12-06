# perception/ (Person A)

Capture, detection, tracking, events, VLM worker, sensor status — from a **prerecorded video** or a **live webcam**.
Publishes V1 contract messages from `shared/` as JSONL. Never edits `memory/` or `shared/` alone,
and never writes to SQLite or the graph — Person B's memory reads the JSONL.

## Setup (Windows PowerShell, repository root)

Python 3.11 virtual environment with Person B's pinned versions (CPU-only PyTorch):

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r test_assets\environment-freeze.txt
```

Key versions: torch 2.14.1+cpu, torchvision 0.29.1+cpu, ultralytics 8.4.190, lap 0.5.13,
opencv-python 5.0.0.93, numpy 2.4.6, ollama 0.6.3, pydantic 2.14.1, psutil 7.2.2.

Assets are **not in git** (shared privately by Person B; hidden locally via `.git/info/exclude`).
Put them in `test_assets/` (or point `PERCEPTION_ASSETS` at another folder):

| File | Used for |
|---|---|
| `yolo_world_ego.pt` | **Required.** YOLO-World with the project vocabulary baked in; used by `online_tracker.py` |
| `testvideo.mp4`, `testleavescene.mp4`, `testdustbin.mp4`, `testvid2.mp4` | Prerecorded test videos |
| `yolo26n.pt`, `weights/clip/ViT-B-32.pt` | Not used at runtime (prototype / vocabulary rebuild only) |

Verify them against `test_assets/asset-hashes.txt` with `Get-FileHash <file> -Algorithm SHA256`.

For the VLM: install the Ollama app, then `ollama pull qwen2.5vl:3b`. Without Ollama the pipeline still
runs; it reports `VLM_UNAVAILABLE` once and continues with the detector only.

## Run

### Video mode (prerecorded)

```powershell
.venv\Scripts\python.exe -m perception.run_video
.venv\Scripts\python.exe -m perception.run_video test_assets\testleavescene.mp4 --no-vlm
.venv\Scripts\python.exe -m perception.run_video --gap 12:18
```

| Option | Meaning |
|---|---|
| `path\to\video.mp4` | Another video (default `test_assets\testvideo.mp4`) |
| `--no-vlm` | Detector/tracker only (fast) |
| `--max-seconds 9` | Stop after 9 s of video |
| `--gap 12:18` | Simulate a camera disconnect from 12 s to 18 s of video (repeatable) |
| `--vlm-on ...` | Which events ask the VLM (default: `object_disappeared scene_change`) |
| `--vlm-scene-reasons ...` | Which scene triggers ask the VLM (default: `motion_settled manual_one_shot`) |
| `--vlm-queue 4` | Size of the bounded VLM queue |
| `--vlm-wait-s 120` | At the end, wait at most this long for VLM answers (default: wait for all) |
| `--stride 3`, `--imgsz 800` | Track every 3rd frame at 800 px (prototype defaults) |

### Webcam mode (live)

```powershell
.venv\Scripts\python.exe -m perception.run_webcam
.venv\Scripts\python.exe -m perception.run_webcam --no-vlm --max-seconds 60
.venv\Scripts\python.exe -m perception.run_webcam --camera 1 --no-window
```

A preview window shows the confirmed tracks (class, track id, score) and a status line
(camera FPS, processing time, dropped frames, VLM state and queue depth).
**Stop with Q** in the preview window or the console, by closing the preview window, or with **Ctrl+C**.

| Option | Meaning |
|---|---|
| `--camera 0` | OpenCV camera index. On this laptop index 0 is the colour camera (DirectShow lists no IR camera) |
| `--width/--height` | Requested capture size (driver may ignore it; default 640x480 here) |
| `--buffer 2` | Frame buffer size; older frames are dropped, never queued |
| `--imgsz 640` | YOLO input size (default 640: 10.3 vs 6.7 processed FPS at 800, measured below) |
| `--max-seconds 60` | Stop after 60 s |
| `--no-window` | No preview (Q in the console still works) |
| `--no-vlm` | Detector/tracker only |
| `--vlm-queue 4` | Max VLM requests waiting |
| `--vlm-wait-s 20` | Shutdown deadline for pending VLM requests (then `VLM_TIMEOUT`) |
| `--scene-vlm-interval-s 30` | At most one scene_change VLM request per 30 s |
| `--no-vlm-priority` | Plain FIFO VLM queue, like video mode |

### Output (both modes): `runs\<session_id>\` (gitignored)

| File | What it is |
|---|---|
| `messages.jsonl` | **The output for Person B**: one contract message per line, flushed line by line |
| `debug.jsonl` | Local perception log: cancelled disappearances, reopened tracks, VLM admission decisions, VLM objects that could not be attached to a track, VLM errors, late answers dropped |
| `frames\f000212.jpg` | Frames sent to the VLM (referenced by `frame_ref.image_uri`) |
| `summary.json` | Counts for the run; webcam runs add a `live` block with measured FPS, latency, drops and VLM timing. Always written, even after Ctrl+C or an error |

Session ids: `run-YYYYMMDD-<video stem>-NN` (video) and `run-YYYYMMDD-webcam<index>-NN` (webcam).

## Architecture

```
frame source ──► EventTriggerStateMachine (event_detector.py, every processed frame) ──► scene_change ──► VLM job (general, LOW)
  video: VideoFrameSource (every frame, video_t_s = index / fps)
  live:  WebcamSource (capture thread ─► 2-frame buffer ─► newest frame; stamps mono + wall time at read)
             └─► tracked frames (video: every 3rd; live: every processed frame)
                 YOLO-World + ByteTrack (online_tracker.OnlineTracker)
                   ├─ people  ─► kept internally (near-person evidence only)
                   └─ objects ─► TrackLifecycle ─► observation (immediately)
                                                 ├─► object_appeared   (track confirmed)
                                                 └─► object_disappeared (after 4 s grace) ──► VLM job (targeted, HIGH)
VLM worker thread (bounded queue) ──► Qwen2.5-VL via vlm_to_memory ──► delayed observation / error
all messages ──► emitter.Emitter (validated by shared.schemas) ──► messages.jsonl
```

| Module | Role |
|---|---|
| `__init__.py` | Paths (repo root on `sys.path`, `test_assets` defaults) |
| `emitter.py` | Builds and validates messages with the shared pydantic models; JSONL sink; msg_id counters; debug log |
| `adapters.py` | Pure conversions: boxes, labels, VLM class/location text, VLM-to-track matching, trigger evidence |
| `online_tracker.py` | `Frame`, `VideoFrameSource` (timestamps, simulated gaps), `OnlineTracker` (YOLO-World + ByteTrack), `TrackLifecycle` (appear/disappear/reopen rules) |
| `webcam.py` | `WebcamSource`: capture thread, bounded latest-frame buffer, drop counting, disconnect/reconnect |
| `vlm_worker.py` | Background thread with a bounded two-priority queue; exactly-once terminal results |
| `run_video.py` | `Pipeline` (shared by both modes) and the video command line |
| `run_webcam.py` | Webcam command line, preview window, Q / Ctrl+C handling |

Reused unchanged from the prototype: `event_detector.EventTriggerStateMachine`,
`object_tracker` (vocabulary/label mapping, defaults, person-merge and cross-class suppression),
`vlm_to_memory` (the Qwen prompts and output validation). Rule constants come from `webapp/analysis.py`.

## Event-triggered VLM

The detector runs continuously; the VLM (about 35–50 s per call on this CPU) only looks at frames that an
event selected, on a background thread, so capture and tracking never wait for it.

| Event | Asks the VLM? | Mode |
|---|---|---|
| `object_disappeared` | yes | targeted (`verify_object_in_image`) on the **last frame the object was seen** |
| `scene_change` with `motion_settled` / `manual_one_shot` | yes (live: throttled, see below) | general (`analyze_image`) |
| `scene_change` with `continuous_motion_fallback` | no (event still sent) | — |
| `object_appeared` | no (option `--vlm-on`) | targeted |

1. The event is emitted first, with `vlm_requested` saying whether the request was accepted.
2. The answer arrives later as an `observation` with `source.component: "vlm"`, `provenance: "vlm_interpreted"`,
   `request_ref` = the event's `msg_id`, and **the same capture time as the event's frame** (a later `t_sent_wall`).
3. **Exactly one terminal result per accepted request**: the VLM observation, a VLM error
   (`VLM_BAD_JSON`, `VLM_UNAVAILABLE`, …), `QUEUE_FULL` (a waiting scene request preempted, live only), or
   `VLM_TIMEOUT` (still pending at the shutdown deadline). All errors carry `related_msg_id` = the event.
   Removal from the pending set and the emit happen under one lock, so an answer that races the timeout is either
   emitted or dropped (logged `vlm_late_answer_dropped`), never both.
4. A request that was **not** accepted has `vlm_requested: false`; in video mode (and for object events live)
   a `QUEUE_FULL` error follows; nothing else will arrive for it.

### Live VLM queue policy (webcam mode; video mode keeps the plain FIFO queue)

* **Priority:** object events (appeared/disappeared) are HIGH, scene changes LOW. HIGH jobs are served first.
* **Scenes only when idle:** a scene request is accepted only when nothing is waiting in the queue; otherwise it is
  skipped (`vlm_requested: false`, no error — a scene look is optional) and logged as `rejected_work_waiting`.
* **Throttle:** at most one scene request per `--scene-vlm-interval-s` (default 30 s; logged `scene_throttled`).
* **No starvation:** if the queue (default 4) is full and a scene request is waiting, an object event preempts it;
  the preempted scene request gets its terminal `QUEUE_FULL` error ("cancelled ... to make room for object event ...").
  An object event is only rejected (`QUEUE_FULL`) when the queue is full of object events.
* Every decision is in `debug.jsonl` (`vlm_admission`: decision, priority, queue depth, in-flight) and in
  `summary.json` (`vlm_decisions`, `vlm_preempted`, `live.vlm.max_queue_depth`).

### Shutdown (webcam mode)

Q, closing the preview, Ctrl+C or `--max-seconds` → no new frames or VLM requests are accepted, the preview closes
at once, pending disappearances are cancelled (`end_of_session` in `debug.jsonl`), and the console shows how many
VLM requests are pending. They get up to `--vlm-wait-s` (default 20 s); at the deadline each one that has no
terminal result gets `VLM_TIMEOUT`. Q or Ctrl+C again stops the wait immediately. `messages.jsonl` is closed and
`summary.json` written in every case, including an exception (which also emits an `INTERNAL` error and is
re-raised afterwards). Video mode waits for all VLM answers by default (`--vlm-wait-s` to limit it).

## Time fields (decision 3) — what Person B receives

| Field | Video mode | Webcam mode |
|---|---|---|
| `video_t_s` | `frame_index / fps` (s, 4 decimals) | **never set** |
| `t_capture_mono_ns` | not set | `time.monotonic_ns()` (ns) taken when `VideoCapture.read()` returned. Compare only within one `session_id`. On this Windows Python the clock ticks about every 15.6 ms |
| `t_capture_wall` | not set | UTC ISO 8601 with ms (`2026-12-05T07:32:49.471Z`), taken at the same moment as `t_capture_mono_ns` |
| `t_sent_wall` | when the line was written | when the line was written |

What the capture time means per message (both modes): detector observation = its frame;
`object_appeared` = the track's **first** frame (sent once confirmed, ~1 s later live);
`object_disappeared` = the **last frame the object was seen** (sent ≥ 4 s later); `scene_change` = the trigger
frame; VLM observation / VLM error / `VLM_TIMEOUT` = the frame the VLM was asked about; `sensor_status` = when
it was measured. **File order is send order, not capture order.**

Evidence fields with a time in them:

| Event | Video mode | Webcam mode | Meaning / unit |
|---|---|---|---|
| `object_appeared` | `confirmed_at_video_t_s` | `confirmed_at_mono_ns` | when the track was confirmed (s of video / ns, same clock as `t_capture_mono_ns`) |
| `object_disappeared` | `decided_at_video_t_s` | `decided_at_mono_ns` | when perception decided it is gone (≥ 4 s after last seen) |
| `object_disappeared` | `missing_video_s` | `missing_s` | seconds the track was missing when decided (camera gaps excluded) |

Other evidence keys are identical in both modes (`track_id`, `class`, `track_end`, `near_person`, `at_edge`,
`scene_in_view`, `camera_shift`, `track_samples`, `last_seen_frame`, `max_conf`).
`sensor_status.camera.dropped_frames` is frames lost to gaps (video) or frames captured but never processed
(webcam: buffer overflow + stale); `camera.fps` is frames processed per wall-clock second in both modes.

## The six confirmed decisions, as implemented

1. **Identity:** objects carry the session-scoped ByteTrack `track_id` only; no `object_id` is invented.
   Events name tracks as `"track:17"`; `dedup_key` = `track:17|object_disappeared|unknown`.
   **Track id reuse:** if ByteTrack returns an id whose disappearance perception had *cancelled* (nothing sent),
   the track is reopened silently (no second `object_appeared`; `track_reopened` in `debug.jsonl`). If it returns
   after an `object_disappeared` *was* sent, that is a new appearance: its events get `evidence.track_episode` = 2, 3, …
   and `dedup_key` = `track:17|object_appeared|unknown|episode:2`, so every happening keeps a unique `dedup_key`
   (first episodes are unchanged).
2. **VLM objects:** a VLM object is attached to a track only when the VLM was asked about that track
   (targeted check) or exactly one visible track of that class exists in the frame. Everything else goes to
   `debug.jsonl` (`vlm_unmatched`). VLM objects carry no bbox and no confidence (the VLM gives neither).
3. **Time:** see the table above. No `t_capture_wall` / `t_capture_mono_ns` for prerecorded video; no `video_t_s`
   for the webcam. A delayed VLM answer carries the **original frame's** capture time.
4. **People:** person boxes are used only to detect "a person was at the object" (`near_person` evidence);
   no person observations are emitted.
5. **Disappearance:** a confirmed track with ≥ 10 samples must be missing for **4.0 s** (video time, or the
   monotonic clock live). The event's capture time is the **last time it was seen**.
   It is cancelled (logged in `debug.jsonl`, no message) when: another object of the same class is visible; a
   same-class track reappears within 0.15 (camera-shift compensated) of the last position; the object left at the
   image edge while the whole scene shifted (camera pan). Missing time does not count during camera gaps, and pending
   disappearances are cancelled at the end of the video / session. `book` and `notebook` count as the same class
   **for these cancel rules only**. `evidence.track_end` is `carried_out_of_view` (priority 0.8) or
   `uncertain_disappearance` (priority 0.5).
6. **Classes:** bottle, dustbin, shoe, notebook, book, laptop, backpack, remote, keys, cell phone, cup, handbag.

Other behaviour worth knowing:
- A track is **confirmed** after 6 samples with a peak score ≥ 0.35. Only confirmed tracks appear in
  observations, so single-frame flicker is never sent. Observations are sent only when a confirmed object is visible.
- Detector confidence is `kind: detector_score`; locations from the detector are always `unknown`.
- A camera gap (simulated in video, real read failures / no frame for 1 s live) produces `sensor_status`
  (capture, `disconnected` → `ok`) and a `CAMERA_DISCONNECTED` error; no observations or disappearances come from
  the gap. Live, the camera is reopened with backoff (0.5 s → 5 s); opening it may take up to 10 s before a gap is
  reported (a real integrated camera needs ~1.5 s).
- `sensor_status` from `monitor` every 5 s: camera FPS and drops, VLM state/queue/latency, process CPU %/RAM.

## Tests

```powershell
.venv\Scripts\python.exe -m unittest discover -s perception/tests -t . -v
.venv\Scripts\python.exe -m unittest discover -s shared/tests -v
```

No webcam and no Ollama needed: mocked cameras, scripted trackers/triggers, generated videos and **fake VLM
functions**. Tests that need `test_assets` (real YOLO-World on `testvideo.mp4`, also fed through the webcam path)
are skipped when the assets are missing.

| File | Covers |
|---|---|
| `test_emitter.py`, `test_adapters.py` | message building/validation, conversions, VLM-to-track matching |
| `test_online_tracker.py` | video timestamps, gaps, lifecycle rules incl. track reopen and episodes |
| `test_vlm_worker.py` | delayed results, bounded queue, error codes |
| `test_run_video_smoke.py` | real model on 9 s of `testvideo.mp4`, camera-gap smoke test |
| `test_webcam.py` | capture timestamps, bounded buffer, stale/overflow drops, disconnect/reconnect, slow start, shutdown |
| `test_run_webcam.py` | live session messages: live time fields, events, async VLM, disconnect, shutdown, real tracker on live frames |
| `test_live_reliability.py` | VLM priority/preemption/throttle, saturation, exactly-once under races, Q, real Ctrl+C signal, errors, flushing, track id reuse |
| `test_keys_class.py` | the `keys` class path (vocabulary, tracker, VLM names) |

Video compatibility: the same three video runs (no VLM, `--gap 12:18`, deterministic fake VLM) were run before
and after adding webcam support and compared message by message (ignoring `t_sent_wall` and wall-clock status
fields): identical.

## Measured runs (laptop CPU: AMD Ryzen AI 7 350, 32 GB RAM, Radeon 860M unused, no CUDA; 2026-12-05)

Video mode, `testvideo.mp4` (1161 frames / 38.7 s), real `qwen2.5vl:3b` (`runs/run-20261205-testvideo-02`):
138.1 s wall-clock including the wait for VLM answers; 236 contract-valid messages; 7 VLM requests, 7 answers,
0 errors, answers 6–89 s after their events. `--no-vlm --max-seconds 9`: 92 samples in 14.7 s.

Webcam mode, integrated camera (index 0, 640x480, DirectShow):

| Run | Camera FPS | Processed FPS | Processing ms avg / p95 | Capture→output ms avg / p95 | Dropped / captured |
|---|---|---|---|---|---|
| 60 s, `--no-vlm`, imgsz 640 | 29.6 | **10.3** | 97 / 99 | **113 / 125** | 1136 / 1747 |
| 60 s, `--no-vlm`, imgsz 800 | 29.2 | 6.7 | 149 / 152 | 166 / 188 | 1323 / 1720 |
| 231 s with VLM, imgsz 640 (`run-20261205-webcam0-vlm2`) | 29.6 | 4.2 | 232 / 295 | 248 / 313 | 5273 / 6156 |

The first processed frame takes ~3–6 s (model warm-up); it is included in the max, not the p95.
With the VLM running, Qwen and YOLO share the CPU (system CPU 100 %), so processing slows to ~4 FPS.
VLM on the live run: 5 requests accepted (1 disappearance, 4 scenes ≥ 30 s apart), 4 answers, 1 `VLM_TIMEOUT`
(the request pending at Q), **0 `QUEUE_FULL`**; VLM call 50.3 s avg / 52.2 s p95; request→answer 77.3 s avg /
108.9 s p95. Shutdown by Q: preview closed at once, exit code 0, `summary.json` written. A Ctrl+C (SIGINT) run
stopped cleanly the same way (exit 0, 1 request → 1 `VLM_TIMEOUT`).
Before the queue/shutdown fixes (`run-20261205-webcam0-vlm`): 9 `QUEUE_FULL` errors (2 disappearances never
looked at) and an unclean exit that left 3 requests without a terminal result and no `summary.json`.

## Known limitations (V1)

- **Keys held in a hand are not detected.** YOLO-World boxes them but scores them as `cell phone` (0.15) and
  `keys` < 0.005; no prompt variant tested ("key", "a set of keys", "metal keys", "keychain", "key ring",
  "bunch of keys", "house keys") scored above 0.01, "keys in hand" scores as high on frames without keys, and
  larger input sizes or a zoomed crop do not help. The VLM does name keys ("keychain on the wooden table"), but
  without a keys track that answer stays in `debug.jsonl` (decision 2). Next steps: a dedicated keys clip, a larger
  YOLO-World model, and agreeing VLM-only sightings with Person B.
- **ByteTrack ID switches** while the camera or object moves: one physical bottle can get several track ids.
  Each new id is a new `object_appeared`. Linking them is memory's identity job (decision 1).
- **Objects held in the hand** are often lost and re-found under new ids; the VLM then reports them as `held`.
- **Camera turning away** (not at the image edge) yields `uncertain_disappearance` events (priority 0.5).
- **Live processing rate depends on VLM load**: ~10 FPS without the VLM, ~4 FPS while Qwen runs on the same CPU.
  Scene requests are throttled to one per 30 s, so most scenes are not described by the VLM.
- **Clock resolution:** `shared/clock.now_ns()` uses `time.monotonic_ns()`, which ticks ~15.6 ms on this
  Windows Python (a `shared/` change, needs Person B's agreement).
- No `object_moved` or `expected_object_missing` events yet (no location anchors in V1).
- The VLM sometimes misses obvious objects and its location text is free-form.
