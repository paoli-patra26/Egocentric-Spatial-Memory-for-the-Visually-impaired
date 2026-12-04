"""
Standalone Offline YOLO Detector for Egocentric Spatial Memory
==============================================================
Provides fast object-detection bounding boxes using local Ultralytics YOLO
weights (`yolo26n.pt`) on CPU without any network or VLM calls.

Architectural Separation:
- YOLO detections provide fast 2D visual bounding boxes for the video player overlay.
- They are strictly separated from VLM semantic observations and GraphRAG spatial memory.
"""

import json
import os
import threading
import cv2
from ultralytics import YOLO

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_WEIGHTS_PATH = os.path.join(PROJECT_DIR, "yolo26n.pt")
BOTTLE_CLASS_ID = 39  # COCO class 39 = 'bottle'
BOOK_CLASS_ID = 73    # COCO class 73 = 'book'
TARGET_CLASS_IDS = (BOTTLE_CLASS_ID, BOOK_CLASS_ID)
TARGET_CLASS_LABELS = {"bottle", "book"}
CONFIRMED_CONF_THRESHOLD = 0.35  # Detections below this are marked 'low_confidence_candidate'

_MODEL_LOCK = threading.Lock()
_MODEL_INSTANCE = None
_MODEL_PATH = None


def get_yolo_model(weights_path=None):
    """Load the local YOLO weights offline on CPU (singleton cached in memory)."""
    global _MODEL_INSTANCE, _MODEL_PATH
    target_path = os.path.abspath(weights_path or DEFAULT_WEIGHTS_PATH)
    if not os.path.isfile(target_path):
        raise FileNotFoundError(f"Offline YOLO weights not found at: {target_path}")
    with _MODEL_LOCK:
        if _MODEL_INSTANCE is None or _MODEL_PATH != target_path:
            _MODEL_INSTANCE = YOLO(target_path)
            _MODEL_PATH = target_path
        return _MODEL_INSTANCE


def detect_bottle_in_frame(
    image_or_path,
    frame_idx=None,
    timestamp_s=None,
    conf_threshold=0.20,
    imgsz=1024,
    weights_path=None,
):
    """
    Detect 'bottle' (COCO class 39) in a single frame using local yolo26n.pt weights.

    Returns a dictionary with:
      - frame: int or None
      - t: float or None (video-relative timestamp in seconds)
      - width: int (frame pixel width)
      - height: int (frame pixel height)
      - model: str (weights filename)
      - imgsz: int
      - conf_threshold: float
      - detections: list of dicts, each with:
          - label: "bottle"
          - class_id: 39
          - confidence: float (rounded to 4 decimals)
          - bbox_xyxy: [x1, y1, x2, y2] in pixel coordinates
          - bbox_norm: [x1_norm, y1_norm, x2_norm, y2_norm] in [0.0, 1.0]
          - bbox_xywh_norm: [x_norm, y_norm, w_norm, h_norm] in [0.0, 1.0]
    Never fabricates detections when no bottle is detected (returns detections=[]).
    """
    if isinstance(image_or_path, str):
        if not os.path.isfile(image_or_path):
            raise FileNotFoundError(f"Frame image not found: {image_or_path}")
        img = cv2.imread(image_or_path)
        if img is None:
            raise ValueError(f"Failed to decode image: {image_or_path}")
    else:
        img = image_or_path

    height, width = img.shape[:2]
    model = get_yolo_model(weights_path=weights_path)

    with _MODEL_LOCK:
        results = model.predict(
            source=img,
            conf=conf_threshold,
            imgsz=imgsz,
            classes=list(TARGET_CLASS_IDS),
            device="cpu",
            verbose=False,
        )

    detections = []
    for res in results:
        if res.boxes is None:
            continue
        for box in res.boxes:
            cls_id = int(box.cls[0].item())
            label = model.names.get(cls_id, "bottle")
            if cls_id not in TARGET_CLASS_IDS and str(label).lower() not in TARGET_CLASS_LABELS:
                continue
            conf = float(box.conf[0].item())
            raw_xyxy = box.xyxy[0].tolist()
            x1 = max(0.0, min(float(width), float(raw_xyxy[0])))
            y1 = max(0.0, min(float(height), float(raw_xyxy[1])))
            x2 = max(0.0, min(float(width), float(raw_xyxy[2])))
            y2 = max(0.0, min(float(height), float(raw_xyxy[3])))
            if x2 <= x1 or y2 <= y1:
                continue

            x1_n = round(x1 / width, 6)
            y1_n = round(y1 / height, 6)
            x2_n = round(x2 / width, 6)
            y2_n = round(y2 / height, 6)

            detections.append({
                "label": str(label),
                "class_id": cls_id,
                "confidence": round(conf, 4),
                "confidence_tier": "confirmed" if conf >= CONFIRMED_CONF_THRESHOLD else "low_confidence_candidate",
                "bbox_xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                "bbox_norm": [x1_n, y1_n, x2_n, y2_n],
                "bbox_xywh_norm": [
                    x1_n,
                    y1_n,
                    round((x2 - x1) / width, 6),
                    round((y2 - y1) / height, 6),
                ],
            })

    detections.sort(key=lambda d: d["confidence"], reverse=True)

    return {
        "frame": int(frame_idx) if frame_idx is not None else None,
        "t": round(float(timestamp_s), 3) if timestamp_s is not None else None,
        "width": int(width),
        "height": int(height),
        "model": os.path.basename(weights_path or DEFAULT_WEIGHTS_PATH),
        "class_filter": "bottle (COCO class 39), book (COCO class 73)",
        "imgsz": int(imgsz),
        "conf_threshold": float(conf_threshold),
        "detections": detections,
    }


def detect_objects_in_frame(
    image_or_path,
    frame_idx=None,
    timestamp_s=None,
    conf_threshold=0.20,
    imgsz=1024,
    weights_path=None,
):
    """Alias for detect_bottle_in_frame supporting configured COCO classes (bottle=39, book=73)."""
    return detect_bottle_in_frame(
        image_or_path=image_or_path,
        frame_idx=frame_idx,
        timestamp_s=timestamp_s,
        conf_threshold=conf_threshold,
        imgsz=imgsz,
        weights_path=weights_path,
    )


def detect_keyframes(keyframe_specs, conf_threshold=0.20, imgsz=1024, weights_path=None):
    """
    Run offline YOLO bottle detection across a list of keyframe specs:
      [{"frame": 212, "t": 7.072, "image_path": "..."}, ...]
    """
    frames_out = {}
    for spec in keyframe_specs:
        f_idx = int(spec["frame"])
        t_sec = float(spec["t"])
        img_path = spec["image_path"]
        res = detect_bottle_in_frame(
            img_path,
            frame_idx=f_idx,
            timestamp_s=t_sec,
            conf_threshold=conf_threshold,
            imgsz=imgsz,
            weights_path=weights_path,
        )
        frames_out[str(f_idx)] = res
    return {
        "model": os.path.basename(weights_path or DEFAULT_WEIGHTS_PATH),
        "class_filter": "bottle (COCO class 39), book (COCO class 73)",
        "imgsz": int(imgsz),
        "conf_threshold": float(conf_threshold),
        "frames": frames_out,
    }


if __name__ == "__main__":
    default_specs = [
        {"frame": 212, "t": 7.072, "image_path": os.path.join(PROJECT_DIR, "video_test_frames", "frame_0212.jpg")},
        {"frame": 330, "t": 11.008, "image_path": os.path.join(PROJECT_DIR, "video_test_frames", "frame_0330.jpg")},
        {"frame": 450, "t": 15.011, "image_path": os.path.join(PROJECT_DIR, "video_test_frames", "frame_0450.jpg")},
        {"frame": 712, "t": 23.750, "image_path": os.path.join(PROJECT_DIR, "video_test_frames", "frame_0712.jpg")},
    ]
    report = detect_keyframes(default_specs)
    print(json.dumps(report, indent=2))

