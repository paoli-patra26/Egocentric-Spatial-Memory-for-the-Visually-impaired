# perception/ (Person A)

Capture, detection, tracking, events, VLM worker, sensor status.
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
| `yolo26n.pt`, `weights/clip/ViT-B-32.pt` | Not used by this pipeline (prototype / vocabulary rebuild only) |

Verify them against `test_assets/asset-hashes.txt` with `Get-FileHash <file> -Algorithm SHA256`.

For the VLM: install the Ollama app, then `ollama pull qwen2.5vl:3b`. Without Ollama the pipeline still
runs; it reports `VLM_UNAVAILABLE` once and continues with the detector only.

## Run

```powershell
.venv\Scripts\python.exe -m perception.run_video
```

Runs on `test_assets\testvideo.mp4` and writes `runs\<session_id>\` (gitignored):

| File | What it is |
|---|---|
| `messages.jsonl` | **The output for Person B**: one contract message per line (observation, event, sensor_status, error) |
| `debug.jsonl` | Local perception log: cancelled disappearances, VLM objects that could not be attached to a track, VLM errors |
| `frames\f000212.jpg` | Frames sent to the VLM (referenced by `frame_ref.image_uri`) |
| `summary.json` | Counts for the run |

Useful options:

| Option | Meaning |
|---|---|
| `path\to\video.mp4` | Another video |
| `--no-vlm` | Detector/tracker only (fast) |
| `--max-seconds 9` | Stop after 9 s of video |
| `--gap 12:18` | Simulate a camera disconnect from 12 s to 18 s of video (repeatable) |
| `--vlm-on object_disappeared scene_change object_appeared` | Which events ask the VLM (default: disappeared + scene_change) |
| `--vlm-scene-reasons motion_settled manual_one_shot` | Which scene-change triggers ask the VLM (default shown; add `continuous_motion_fallback` to also describe scenes while the camera keeps moving) |
| `--vlm-queue 4` | Size of the bounded VLM queue |
| `--vlm-wait-s 120` | At the end, wait at most this long for VLM answers (default: wait for all) |
| `--stride 3`, `--imgsz 800` | Track every 3rd frame at 800 px (prototype defaults) |

## Architecture

```
video frame ──► EventTriggerStateMachine (event_detector.py, every frame) ──► scene_change event ──► VLM job (general)
            └─► every 3rd frame (and trigger frames):
                YOLO-World + ByteTrack (online_tracker.OnlineTracker)
                  ├─ people  ─► kept internally (near-person evidence only)
                  └─ objects ─► TrackLifecycle ─► observation (immediately)
                                                ├─► object_appeared   (track confirmed)
                                                └─► object_disappeared (after 4 s grace) ──► VLM job (targeted)
VLM worker thread (bounded queue) ──► Qwen2.5-VL via vlm_to_memory ──► delayed observation / error
all messages ──► emitter.Emitter (validated by shared.schemas) ──► messages.jsonl
```

| Module | Role |
|---|---|
| `__init__.py` | Paths (repo root on `sys.path`, `test_assets` defaults) |
| `emitter.py` | Builds and validates messages with the shared pydantic models; JSONL sink; msg_id counters; debug log |
| `adapters.py` | Pure conversions: boxes, labels, VLM class/location text, VLM-to-track matching, trigger evidence |
| `online_tracker.py` | `VideoFrameSource` (timestamps, simulated gaps), `OnlineTracker` (YOLO-World + ByteTrack), `TrackLifecycle` (appear/disappear rules) |
| `vlm_worker.py` | Background thread with a bounded queue; calls `vlm_to_memory.analyze_image` / `verify_object_in_image` |
| `run_video.py` | The pipeline loop and command line |

Reused unchanged from the prototype: `event_detector.EventTriggerStateMachine`,
`object_tracker` (vocabulary/label mapping, defaults, person-merge and cross-class suppression),
`vlm_to_memory` (the Qwen prompts and output validation). Rule constants come from `webapp/analysis.py`.

## The six confirmed decisions, as implemented

1. **Identity:** objects carry the session-scoped ByteTrack `track_id` only; no `object_id` is invented.
   Events name tracks as `"track:17"`; `dedup_key` = `track:17|object_disappeared|unknown`.
2. **VLM objects:** a VLM object is attached to a track only when the VLM was asked about that track
   (targeted check) or exactly one visible track of that class exists in the frame. Everything else goes
   to `debug.jsonl` (`vlm_unmatched`). VLM objects carry no bbox and no confidence (the VLM gives neither).
3. **Time:** `video_t_s = frame_index / fps` (the video's own fps; the run refuses a video without one).
   No `t_capture_wall` or `t_capture_mono_ns` for prerecorded video. `t_sent_wall` is stamped when written.
   A delayed VLM answer carries the **original frame's** `video_t_s` and `request_ref` = the event's `msg_id`.
4. **People:** person boxes are used only to detect "a person was at the object" (`near_person` evidence);
   no person observations are emitted.
5. **Disappearance:** a confirmed track with ≥ 10 samples must be missing for **4.0 s of video time**
   (≈ 40 samples ≈ 120 frames at 30 fps). The event's `video_t_s` is the **last time it was seen**.
   It is cancelled (logged in `debug.jsonl`, no message) when:
   another object of the same class is visible; a same-class track reappears within 0.15 (camera-shift
   compensated) of the last position; the object left at the image edge while the whole scene shifted
   (camera pan). Missing time does not count during camera gaps, and pending disappearances are cancelled
   at the end of the video. `book` and `notebook` count as the same class **for these cancel rules only**,
   because the detector swaps the two labels on one object (seen on `testvideo.mp4`).
   `evidence.track_end` is `carried_out_of_view` (a person was at the object and the rest of the scene stayed
   in view; priority 0.8) or `uncertain_disappearance` (priority 0.5).
6. **Classes:** bottle, dustbin, shoe, notebook, book, laptop, backpack, remote, keys, cell phone, cup, handbag.

Other behaviour worth knowing:
- A track is **confirmed** after 6 samples with a peak score ≥ 0.35 (the prototype's offline track filter).
  Only confirmed tracks appear in observations, so single-frame flicker is never sent.
- Observations are sent only for samples where at least one confirmed object is visible.
- Detector confidence is `kind: detector_score`; locations from the detector are always `unknown`.
- A camera gap produces `sensor_status` (capture, `disconnected` → `ok`) and a `CAMERA_DISCONNECTED` error;
  no observations or disappearances come from the gap.
- VLM failures become `error` messages (`VLM_TIMEOUT`, `VLM_BAD_JSON`, `VLM_UNAVAILABLE`, `QUEUE_FULL`)
  with `related_msg_id` = the event; the detector observations stand. Requests still unanswered when the
  run stops are reported as `VLM_TIMEOUT`, and any late answer is dropped, never emitted.
- `sensor_status` from `monitor` every 5 s of video: camera `fps` = frames processed per wall-clock second,
  `dropped_frames` = frames lost to gaps, VLM state/queue/latency, process CPU %/RAM (psutil).

## Tests

```powershell
.venv\Scripts\python.exe -m unittest discover -s perception/tests -t . -v
.venv\Scripts\python.exe -m unittest discover -s shared/tests -v
```

Unit tests use synthetic detections, a generated video and **fake VLM functions** (no Ollama needed).
`test_run_video_smoke.py` runs the real YOLO-World model on the first 9 s of `testvideo.mp4`
and is skipped when the assets are missing.

## Measured runs (laptop CPU: AMD Ryzen AI 7 350, 32 GB RAM, no GPU; 2026-12-05)

- Test suite: 52 perception tests pass in 17.7 s; 20 shared tests pass.
- `run_video` on `testvideo.mp4` with real `qwen2.5vl:3b`, current defaults (`runs/run-20261205-testvideo-02`):
  1161 frames / 38.7 s of video, 398 tracked samples, **138.1 s** wall-clock including the wait for VLM answers.
  236 messages, all contract-valid: 192 observations (7 from the VLM), 35 events (18 object_appeared,
  5 object_disappeared, 12 scene_change), 9 sensor_status, **0 errors**.
  7 VLM requests (all 5 disappearances + the 2 motion-settled scenes), 7 answers, 0 failures, 0 `QUEUE_FULL`;
  each answer arrived 6 s to 89 s after its event.
- Before the scene-trigger tuning (`runs/run-20261205-testvideo-01`, continuous-motion triggers also asked the
  VLM): 285.5 s wall-clock, 9 `QUEUE_FULL` errors, only 2 of 5 disappearances and 1 of 2 settled scenes got a
  VLM look. Tracking output was identical in both runs.
- `--no-vlm --max-seconds 9`: 92 samples in 14.7 s wall-clock.

## Known limitations (V1)

- **ByteTrack ID switches** while the handheld camera moves: one physical bottle got tracks 7, 40, 101 and 115
  on `testvideo.mp4`. Each new id is a new `object_appeared`. Linking them is memory's identity job (decision 1).
- **Camera turning away** (not at the image edge) yields `uncertain_disappearance` events (priority 0.5);
  only edge-exit pans are recognised as `camera_pan`.
- **`continuous_motion_fallback` scene changes** (10 of 12 on `testvideo.mp4`) are emitted but get no VLM look
  by default, so a scene seen only while the camera keeps moving is not described by the VLM.
  A longer or busier video can still fill the 4-slot queue (`QUEUE_FULL` errors); tune with `--vlm-queue`.
- No `object_moved` or `expected_object_missing` events yet (no location anchors in V1).
- The VLM sometimes misses obvious objects (the bottle on frame 212) and its location text is free-form.
- Prerecorded video only. A live camera source (with `t_capture_mono_ns` / `t_capture_wall` stamped at read
  time) is not implemented yet.
