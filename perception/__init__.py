"""Person A's perception module.

Turns a prerecorded video (live camera later) into V1 contract messages (see shared/README.md):

    video frames -> YOLO-World + ByteTrack (online_tracker) -> observations + track events
                 -> EventTriggerStateMachine                 -> scene_change events
                 -> background Qwen2.5-VL worker (vlm_worker) -> delayed VLM observations / errors
    everything   -> emitter (validated with shared.schemas)  -> runs/<session_id>/messages.jsonl

Perception never writes to SQLite or the graph: memory (Person B) reads the JSONL messages.
"""
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Root prototype modules (object_tracker, event_detector, vlm_to_memory) and shared/ live at the repo root.
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# Shared model weights and videos are kept outside git (hidden via .git/info/exclude).
ASSETS_DIR = os.environ.get("PERCEPTION_ASSETS", os.path.join(REPO_ROOT, "test_assets"))
DEFAULT_WEIGHTS = os.path.join(ASSETS_DIR, "yolo_world_ego.pt")
DEFAULT_VIDEO = os.path.join(ASSETS_DIR, "testvideo.mp4")
DEFAULT_RUNS_DIR = os.path.join(REPO_ROOT, "runs")  # gitignored
