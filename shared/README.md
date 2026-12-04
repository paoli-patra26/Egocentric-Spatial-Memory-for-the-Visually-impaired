# shared/ — the V1 message contract

Perception (Person A) and memory (Person B) never call each other's code.
They exchange small JSON **messages**. This folder is the single definition of those messages.

| Path | What it is |
| --- | --- |
| `schemas/messages.py` | The rules (pydantic v2 models) and `parse_message` / `to_json` helpers |
| `examples/*.json` | One realistic example per message type; both sides test against these |
| `clock.py` | Helpers for monotonic and wall-clock time |

Changing this folder: both people agree first, then update `messages.py`, the examples and this README together.
Validation uses **pydantic v2**, which is already installed in the project's `.venv` (no new dependency).

---

## The four messages

| `msg_type` | Plain meaning | Creates object memories? |
| --- | --- | --- |
| `observation` | "In this frame I saw these objects" | Yes |
| `event` | "Something happened" (appeared, disappeared, moved, scene change, expected object missing) | Yes, via memory's own rules |
| `sensor_status` | "How the camera and VLM are doing" | **No** — diagnostic only |
| `error` | "Something failed" (e.g. VLM timeout) | **No** — diagnostic only |

A message that breaks any rule is rejected **whole**. Memory logs it and drops it; nothing is half-saved.
Unknown fields are rejected too, so a typo like `"clas"` fails loudly instead of being ignored.

---

## Fields every message has (the "envelope")

| Field | Required | Meaning |
| --- | --- | --- |
| `schema_version` | yes | Always `"1.0"` for now |
| `msg_id` | yes | Unique ID, e.g. `"obs-000412"`. Memory uses it to ignore duplicates |
| `msg_type` | yes | One of the four types |
| `session_id` | yes | One perception run, e.g. `"run-20261204-testvideo-01"` |
| `source` | yes | `{"module": "perception", "component": ..., "model": ...}`; component is `detector`, `tracker`, `event_engine`, `vlm`, `monitor` or `capture` |
| `video_t_s` | one of the three capture times | Seconds into a prerecorded video. **The main time for video testing** |
| `t_capture_mono_ns` | one of the three capture times | Monotonic clock when the frame was captured. **Only comparable inside the same `session_id`** |
| `t_capture_wall` | one of the three capture times | Real clock time of capture (ISO 8601 with timezone). **Never invent it** — leave it out if you don't have it |
| `t_sent_wall` | optional | When perception sent the message. For measuring delay only |

### Capture time vs send time

- **Capture time** = when it was true in the world. Memory orders evidence by this.
- **Send time** = when perception finished. Used only to measure delay, never to decide what is newest.
- At least one capture time is required. For prerecorded video, `video_t_s` is enough.
- Two sessions' monotonic clocks start at unrelated points, so memory never compares `t_capture_mono_ns` across sessions.

---

## `observation`

| Field | Required | Meaning |
| --- | --- | --- |
| `provenance` | yes | `observed` (detector/tracker) or `vlm_interpreted` (VLM). Nothing else is allowed from perception |
| `frame_ref` | optional | `{"frame_id": 212, "image_uri": "..."}` |
| `request_ref` | **required for VLM** | `msg_id` of the event that asked the VLM to look |
| `objects` | optional (default `[]`) | The objects seen. Empty is allowed |

Each object:

| Field | Required | Meaning |
| --- | --- | --- |
| `track_id` | `track_id` or `object_id` (or both) | Tracker's temporary number. Only meaningful within one session; may be reused |
| `object_id` | `track_id` or `object_id` (or both) | Perception's **candidate** identity. A best guess, not a guarantee |
| `identity_confidence` | optional | How sure perception is that `object_id` is right |
| `class` | yes | e.g. `"bottle"` |
| `bbox` | detector: yes when `visible`/`held`/`occluded`; VLM: optional | `[x1, y1, x2, y2]` as fractions 0–1 of the image, with x1 < x2 and y1 < y2 |
| `confidence` | detector: yes; VLM: optional | See "Confidence" below |
| `state` | yes | `visible`, `occluded`, `held`, `lost`, `out_of_frame`, `unknown` |
| `location` | optional (default unknown) | See "Location" below |
| `description` | optional | e.g. `"black water bottle"` (usually from the VLM) |

### Detector now, VLM later

The same frame can produce two observations:

1. **Detector** (`examples/observation_detector.json`) — sent **immediately**, `provenance: observed`.
2. **VLM** (`examples/observation_vlm_delayed.json`) — arrives seconds or a minute later, `provenance: vlm_interpreted`,
   with the **same capture time** as the frame it describes, a later `t_sent_wall`, and `request_ref` pointing at the event that asked.

Memory treats the VLM answer as extra meaning for that past moment. It must not let a late answer replace newer evidence.

---

## Confidence: different kinds are never mixed

```json
{"value": 0.81, "kind": "detector_score", "method": "yolo26n conf"}
```

| `kind` | Who | Meaning |
| --- | --- | --- |
| `detector_score` | detector | Raw class score from the detector |
| `tracker_score` | tracker | Tracker / matching score |
| `heuristic` | perception rules | e.g. colour-histogram similarity for `object_id` |
| `vlm_self_report` | VLM | A number the VLM wrote about itself. **Uncalibrated, not comparable to a detector score** |

The schema refuses a VLM observation with a `detector_score`, and a detector observation with a `vlm_self_report`.
A VLM object may have no confidence at all; that is honest, not an error.

---

## Location: "unknown" is always allowed

```json
{"location_id": "unknown", "relation": "UNKNOWN", "basis": "unknown"}
```

| Field | Values |
| --- | --- |
| `location_id` | `"unknown"` (default), or an agreed anchor such as `"loc_table_1"` |
| `relation` | `ON`, `IN`, `UNDER`, `NEAR`, `HELD`, `UNKNOWN` |
| `basis` | What supports it: `detector_geometry`, `vlm_text`, `manual`, `unknown` |
| `text` | Free text, e.g. the VLM's `"on the wooden table"` |

Rules:
- If nothing supports a location, send `basis: "unknown"` — then `location_id` must be `"unknown"`, relation `UNKNOWN`, and no text.
- `basis: "vlm_text"` must include the VLM's `text`. The `location_id` may stay `"unknown"` when no anchor fits.
- Perception does **not** have to invent furniture anchors or guess relations from boxes. Use `detector_geometry` only when the evidence really supports it.

---

## `event`

| Field | Required | Meaning |
| --- | --- | --- |
| `event_type` | yes | `object_appeared`, `object_disappeared`, `object_moved`, `scene_change`, `expected_object_missing` |
| `dedup_key` | yes | Same key = same happening, e.g. `"obj_bottle_01|object_disappeared|unknown"` |
| `objects` | optional (default `[]`) | `object_id`s involved. **Empty is fine** (e.g. `scene_change`) |
| `priority` | optional (default 0.5) | 0–1 |
| `from_location`, `to_location` | optional | Location objects; may be unknown |
| `frame_refs` | optional | Frames that show it |
| `evidence` | optional | Free-form detail, e.g. `{"track_id": 17, "track_end": "left_view"}` |
| `vlm_requested` | optional (default false) | Whether a VLM check was queued; its answer will carry `request_ref` = this `msg_id` |

## `sensor_status` (diagnostic)

`camera` is required (`state`: `ok`, `degraded`, `disconnected`; optional `fps`, `dropped_frames`).
`vlm`, `cpu_pct`, `ram_mb` are optional.

**A disconnected camera is a visibility gap, not proof that any object disappeared.** Memory must not mark objects missing during a gap.

## `error` (diagnostic)

Required: `code` (`VLM_TIMEOUT`, `VLM_BAD_JSON`, `VLM_UNAVAILABLE`, `CAMERA_DISCONNECTED`, `DETECTOR_FAILED`, `QUEUE_FULL`, `INTERNAL`),
`severity` (`info`, `warning`, `critical`), `recoverable`. Optional: `related_msg_id`, `detail`.
After `VLM_TIMEOUT` the detector observation simply stands.

---

## Evidence tiers

| Tier | Who creates it | Sent in a message? |
| --- | --- | --- |
| `observed` | Perception: detector / tracker | Yes |
| `vlm_interpreted` | Perception: VLM | Yes |
| `inferred` | **Memory** (e.g. "probably moved") | **No — refused by the schema** |
| `hypothesis` | **Memory** (unverified guess) | **No — refused by the schema** |

---

## How Person A sends (perception)

```python
from shared.schemas import Observation, to_json

msg = Observation(
    schema_version="1.0", msg_id="obs-000412", msg_type="observation",
    session_id="run-20261204-testvideo-01",
    source={"module": "perception", "component": "detector", "model": "yolo26n.pt"},
    video_t_s=7.071,
    provenance="observed",
    frame_ref={"frame_id": 212},
    objects=[{
        "track_id": 17, "object_id": "obj_bottle_01", "class": "bottle",
        "bbox": [0.41, 0.52, 0.47, 0.70],
        "confidence": {"value": 0.81, "kind": "detector_score"},
        "state": "visible",
    }],
)                      # raises pydantic.ValidationError if anything is wrong
line = to_json(msg)    # the JSON text to send or append to a .jsonl recording
```

## How Person B receives (memory)

```python
from pydantic import ValidationError
from shared.schemas import parse_message, is_diagnostic

try:
    msg = parse_message(line)          # dict, str or bytes
except ValidationError as err:
    log_and_drop(line, err)            # never partly applied
else:
    if is_diagnostic(msg):
        ...                            # sensor_status / error: record gaps and failures only
    elif msg.msg_type == "observation":
        ...                            # msg.objects[0].class_ is the "class" field
    elif msg.msg_type == "event":
        ...
```

## Install and test (Windows PowerShell, from the repository root)

Install the contract's only dependency (pydantic 2.x) into the project's virtual environment:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-shared.txt
```

Run the contract tests. They use Python's built-in `unittest` (no extra package) and only validate messages in memory —
they never open or change any database:

```powershell
.venv\Scripts\python.exe -m unittest discover -s shared/tests -v
```

`shared/tests/test_messages.py` checks the seven examples, round trips, the delayed VLM rules, diagnostic messages
and 20 invalid messages that must be rejected. If you change `messages.py` or an example, run them before sharing.

Not in V1 (on purpose): transport (ZeroMQ), memory → perception messages (query answers, search prompts, verify requests), audio events.
