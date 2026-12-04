"""
Isolated crop experiment: does cropping to the table (or shelf) region change what the
current VLM prompt/model detects?  Uses the CURRENT analyze_image() unchanged on:
  A. full frame      B. region crop
Outputs go to video_test_frames/crop_test/ (new folder) and crop_test_cache.json.
Run:  python crop_test.py
"""
import io
import json
import os
import time
from contextlib import redirect_stdout

import cv2

from vlm_to_memory import analyze_image

VIDEO_PATH = os.path.abspath("testvideo.mp4")
OUT_DIR = os.path.abspath(os.path.join("video_test_frames", "crop_test"))
CACHE_PATH = os.path.join(OUT_DIR, "crop_test_cache.json")

# Crop boxes (x1, y1, x2, y2) chosen from visual inspection of each full frame:
# the visible work surface / shelving unit and what surrounds it, NOT centred on the bottle.
TESTS = [
    (212, "table region", (0, 100, 930, 576)),   # table top + chairs/papers behind it
    (450, "shelving-unit region", (120, 235, 1024, 576)),  # grey shelving unit
]


def read_frame(idx):
    cap = cv2.VideoCapture(VIDEO_PATH)
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Could not read frame {idx}")
    return frame


def run_vlm(path):
    buf = io.StringIO()
    t0 = time.perf_counter()
    try:
        with redirect_stdout(buf):
            result = analyze_image(path)
        return {"status": "ok", "result": result, "seconds": round(time.perf_counter() - t0, 2),
                "raw_log": buf.getvalue()}
    except Exception as error:
        return {"status": "error", "error": repr(error), "seconds": round(time.perf_counter() - t0, 2),
                "raw_log": buf.getvalue()}


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    cache = {}
    for idx, region, (x1, y1, x2, y2) in TESTS:
        frame = read_frame(idx)
        full_path = os.path.join(OUT_DIR, f"frame_{idx}_full.jpg")
        crop_path = os.path.join(OUT_DIR, f"frame_{idx}_crop.jpg")
        cv2.imwrite(full_path, frame)
        crop = frame[y1:y2, x1:x2]
        cv2.imwrite(crop_path, crop)
        for kind, path in (("full", full_path), ("crop", crop_path)):
            entry = run_vlm(path)
            entry.update({"frame": idx, "kind": kind, "image": path,
                          "region": region if kind == "crop" else "full frame",
                          "box": [x1, y1, x2, y2] if kind == "crop" else None,
                          "image_size": list(cv2.imread(path).shape[1::-1])})
            cache[f"{idx}_{kind}"] = entry
            with open(CACHE_PATH, "w") as f:
                json.dump(cache, f, indent=2)
            print(f"frame {idx} {kind}: {entry['status']} in {entry['seconds']}s")


if __name__ == "__main__":
    main()

