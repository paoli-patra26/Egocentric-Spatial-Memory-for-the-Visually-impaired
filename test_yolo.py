
from ultralytics import YOLO

# Load a small pretrained detector.
model = YOLO("yolo26n.pt")

# Run detection and ByteTrack on the webcam.
results = model.track(
    source=0,
    tracker="bytetrack.yaml",
    show=True,
    persist=True,
    verbose=False
)

print("YOLO + ByteTrack finished.")
