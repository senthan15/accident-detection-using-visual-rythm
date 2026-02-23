import cv2
import numpy as np
from ultralytics import YOLO
from config import *

class VehicleDetector:
    def __init__(self):
        self.model = YOLO(YOLO_MODEL)
        self.class_names = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
        self.class_colours = {
            "car":        (0, 255, 0),    # Green
            "motorcycle": (0, 255, 255),  # Yellow
            "bus":        (0, 165, 255),  # Orange/Yellow
            "truck":      (200, 0, 255),  # Pink/Magenta
        }

    def detect(self, frame):
        results = self.model.predict(
            frame,
            conf=CONF_THRESHOLD,
            iou=IOU_THRESHOLD,
            imgsz=IMGSZ,
            agnostic_nms=True,
            verbose=False
        )[0]

        detections = []
        for box in results.boxes:
            cls  = int(box.cls.item())
            if cls not in self.class_names:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf.item())

            # Filtering heuristics
            w, h = x2 - x1, y2 - y1
            if h > 0 and (w / h) < 0.4: continue # Too vertical (noise)
            if w < 20 or h < 15: continue        # Too small (distance noise)

            detections.append([x1, y1, x2, y2, conf, cls])

        return detections

    def draw(self, frame, tracks, speeds):
        for tid, data in tracks.items():
            x1, y1, x2, y2, cls_id = data
            v_type  = self.class_names.get(cls_id, "car")
            colour  = self.class_colours.get(v_type, CLR_GREEN)
            speed   = speeds.get(tid, 0.0)

            # Draw Box
            cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)

            # Draw ID & Speed Label
            label = f"ID:{tid} {v_type} {int(speed)}km/h"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
            cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 10, y1), colour, -1)
            cv2.putText(frame, label, (x1 + 5, y1 - 7),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, CLR_BLACK, 1)
        return frame