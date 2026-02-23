from ultralytics import YOLO

class VehicleDetector:
    def __init__(self):
        # 🔥 Use stronger model
        self.model = YOLO("yolov8s.pt")
        print("✅ YOLOv8s model loaded")

        # COCO classes
        self.class_names = {
            2: "car",
            3: "motorcycle",
            5: "bus",
            7: "truck"
        }

        # Class-wise confidence thresholds (night-tuned)
        self.class_conf = {
            2: 0.15,  # car
            3: 0.10,  # bike
            5: 0.20,  # bus
            7: 0.20   # truck
        }

    def detect(self, frame):
        results = self.model(
            frame,
            conf=0.10,        # global minimum
            imgsz=960,        # IMPORTANT
            iou=0.5,
            verbose=False
        )[0]

        detections = []

        if results.boxes is None:
            return detections

        for box in results.boxes:
            cls = int(box.cls.item())
            conf = float(box.conf.item())

            if cls in self.class_names:
                if conf >= self.class_conf[cls]:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    detections.append((x1, y1, x2, y2, cls, conf))

        return detections
