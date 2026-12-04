"""
Isolated experiment: General Enumeration (Test A) vs Targeted Verification (Test B)
for detecting the black water bottle in testvideo.mp4 frames using qwen2.5vl:3b.

Reuses the exact Ollama model, image-loading approach, and inference settings from
vlm_to_memory.py without modifying the production prompt or pipeline.
"""
import io
import json
import os
import time
from contextlib import redirect_stdout

import ollama

from vlm_to_memory import MODEL_NAME, analyze_image

FRAMES_DIR = os.path.abspath("video_test_frames")
FRAME_212 = os.path.join(FRAMES_DIR, "frame_0212.jpg")
FRAME_450 = os.path.join(FRAMES_DIR, "frame_0450.jpg")
FRAME_712 = os.path.join(FRAMES_DIR, "frame_0712.jpg")

OUT_CACHE = os.path.join(FRAMES_DIR, "targeted_bottle_cache.json")

TARGETED_PROMPT = """Inspect the entire image carefully. Is a black water bottle visible anywhere in the scene? Do not assume it is present. If visible, describe its approximate position in the image and its actual supporting surface or location. If it is not clearly visible, return visible=false. Do not invent an object or location.

Return structured JSON using this schema (do not treat schema placeholders as evidence that the bottle exists; use only the image):
{
  "visible": <true or false>,
  "object_name": "black water bottle",
  "image_position": "<approximate position in the image if visible, else null>",
  "location": "<actual supporting surface or location if visible, else null>",
  "evidence": "<brief description of visible visual evidence, or brief explanation if not visible>"
}"""


def run_test_a_general(image_path):
    """Run the unchanged production analyze_image() from vlm_to_memory.py."""
    buf = io.StringIO()
    t0 = time.perf_counter()
    try:
        with redirect_stdout(buf):
            parsed = analyze_image(image_path)
        elapsed = round(time.perf_counter() - t0, 2)
        raw_log = buf.getvalue()
        raw_json_str = ""
        marker = "Raw VLM response:\n"
        if marker in raw_log:
            raw_json_str = raw_log.split(marker, 1)[1].strip()
        return {
            "status": "ok",
            "parsed_ok": True,
            "seconds": elapsed,
            "raw_output": raw_json_str,
            "parsed": parsed,
        }
    except Exception as error:
        elapsed = round(time.perf_counter() - t0, 2)
        return {
            "status": "error",
            "parsed_ok": False,
            "error": repr(error),
            "seconds": elapsed,
            "raw_output": buf.getvalue(),
            "parsed": None,
        }


def run_test_b_targeted(image_path):
    """Run targeted verification using identical Ollama model and options."""
    t0 = time.perf_counter()
    try:
        response = ollama.chat(
            model=MODEL_NAME,
            format="json",
            keep_alive="30m",
            options={
                "temperature": 0,
                "num_predict": 400,
                "repeat_penalty": 1.2,
            },
            messages=[
                {
                    "role": "user",
                    "content": TARGETED_PROMPT,
                    "images": [image_path],
                }
            ],
        )
        elapsed = round(time.perf_counter() - t0, 2)
        raw_output = response["message"]["content"]
        try:
            parsed = json.loads(raw_output)
            parsed_ok = isinstance(parsed, dict)
        except json.JSONDecodeError:
            parsed = None
            parsed_ok = False
        return {
            "status": "ok",
            "parsed_ok": parsed_ok,
            "seconds": elapsed,
            "raw_output": raw_output,
            "parsed": parsed,
        }
    except Exception as error:
        elapsed = round(time.perf_counter() - t0, 2)
        return {
            "status": "error",
            "parsed_ok": False,
            "error": repr(error),
            "seconds": elapsed,
            "raw_output": "",
            "parsed": None,
        }


def main():
    for path in (FRAME_212, FRAME_450, FRAME_712):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing frame file: {path}")

    results = {
        "model": MODEL_NAME,
        "options": {"temperature": 0, "num_predict": 400, "repeat_penalty": 1.2},
        "targeted_prompt": TARGETED_PROMPT,
        "runs": [],
    }

    plan = [
        ("frame_212_testA_run1", 212, FRAME_212, "Test A (General Enumeration)", 1, run_test_a_general),
        ("frame_212_testA_run2", 212, FRAME_212, "Test A (General Enumeration)", 2, run_test_a_general),
        ("frame_212_testB_run1", 212, FRAME_212, "Test B (Targeted Verification)", 1, run_test_b_targeted),
        ("frame_212_testB_run2", 212, FRAME_212, "Test B (Targeted Verification)", 2, run_test_b_targeted),
        ("frame_450_testB_run1", 450, FRAME_450, "Test B (Targeted Verification - Shelf Check)", 1, run_test_b_targeted),
        ("frame_450_testB_run2", 450, FRAME_450, "Test B (Targeted Verification - Shelf Check)", 2, run_test_b_targeted),
        ("frame_712_testB_run1", 712, FRAME_712, "Test B (Targeted Verification - Negative Control)", 1, run_test_b_targeted),
        ("frame_712_testB_run2", 712, FRAME_712, "Test B (Targeted Verification - Negative Control)", 2, run_test_b_targeted),
    ]

    for key, frame_idx, path, label, rep, fn in plan:
        print(f"Running {key} ({label}, rep {rep})...")
        entry = fn(path)
        entry.update({
            "id": key,
            "frame": frame_idx,
            "image_path": path,
            "test_label": label,
            "repetition": rep,
        })
        results["runs"].append(entry)
        with open(OUT_CACHE, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"  -> {entry['status']} (parsed_ok={entry['parsed_ok']}) in {entry['seconds']}s")


if __name__ == "__main__":
    main()

