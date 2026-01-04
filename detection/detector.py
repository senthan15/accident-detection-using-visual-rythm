from ultralytics import YOLO

class VehicleDetector:
    def __init__(self):
        # yolov8s is better for night-time than nano
        self.model = YOLO("yolov8s.pt")
        self.class_names = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
        
    def detect(self, frame):
        # We use a higher imgsz for night to see small headlight details
        results = self.model.predict(frame, conf=0.15, imgsz=960, verbose=False)[0]
        detections = []
        for box in results.boxes:
            cls = int(box.cls.item())
            if cls in self.class_names:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf.item())
                detections.append([x1, y1, x2, y2, conf, cls])
        return detections