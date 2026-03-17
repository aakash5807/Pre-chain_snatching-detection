from ultralytics import YOLO
import torch

# Check device
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

# Load YOLO model on GPU
model = YOLO("yolov8n.pt")
model.to(device)

def detect_objects(frame):

    results = model(frame, device=device)

    detections = []

    for r in results:
        for box in r.boxes:

            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            cls = int(box.cls[0])

            # Only detect person (class 0)
            if cls == 0:

                bbox = [x1, y1, x2 - x1, y2 - y1]

                detections.append((bbox, conf, "person"))

    return detections