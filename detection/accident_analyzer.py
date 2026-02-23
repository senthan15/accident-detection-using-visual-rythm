import cv2
import numpy as np

class AccidentAnalyzer:
    def __init__(self, horizontal_threshold=50):
        # horizontal_threshold: How many frames a vehicle must be still to trigger an alert
        self.threshold = horizontal_threshold

    def detect_anomaly(self, vr_image):
        """
        Analyzes the VR map for horizontal line segments.
        In a VR map (X=Space, Y=Time), a horizontal line means 
        the object is at the same X position for multiple Y (time) steps.
        """
        if vr_image is None or vr_image.size == 0: 
            return False, None

        # 1. Edge Detection to find the streaks
        edges = cv2.Canny(vr_image, 50, 150, apertureSize=3)

        # 2. Hough Line Transform to find horizontal lines
        # We look for lines with an angle near 0 degrees (horizontal)
        # HoughLinesP returns [x1, y1, x2, y2]
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=40, 
                                minLineLength=self.threshold, maxLineGap=5)

        accident_detected = False
        overlay = cv2.cvtColor(vr_image, cv2.COLOR_GRAY2BGR)

        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                # Calculate angle in degrees
                dx = x2 - x1
                dy = y2 - y1
                angle = np.abs(np.arctan2(dy, dx) * 180 / np.pi)
                
                # If the line is nearly horizontal (slope ~ 0)
                # In VR map, time is Y-axis, so horizontal line means constant X over time.
                # If angle < 10 or angle > 170
                if angle < 10 or angle > 170: 
                    accident_detected = True
                    cv2.line(overlay, (x1, y1), (x2, y2), (0, 0, 255), 3)

        return accident_detected, overlay
