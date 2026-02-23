import cv2
import numpy as np
from config import *

class AdvancedAccidentAnalyzer:
    def __init__(self, fps=15):
        self.fps = fps
        self.var_history_1, self.var_history_2 = [], []
        self.prev_vr_1, self.prev_vr_2 = None, None
        self._last_alert_frame = -999

    def detect_accident(self, vr_image_1, vr_image_2, current_frame):
        if vr_image_1 is None or vr_image_1.shape[1] < 30:
            return False, None, False

        # Snapshot for diff
        p_vr1, p_vr2 = self.prev_vr_1, self.prev_vr_2
        self.prev_vr_1, self.prev_vr_2 = vr_image_1.copy(), vr_image_2.copy()

        # Calculation functions
        def check_impact(vr_img, history):
            recent = vr_img[:, -10:]
            sobel  = cv2.Sobel(recent, cv2.CV_64F, 1, 1)
            var = float(np.var(sobel))
            is_hit = False
            if len(history) > 10:
                avg = float(np.mean(history))
                if avg > 0 and (var / avg) > VAR_THRESHOLD_RATIO and var > VAR_FLOOR:
                    is_hit = True
            history.append(var)
            if len(history) > 40: history.pop(0)
            return is_hit

        def check_diff(cur, prev):
            if prev is None: return False
            c, p = cur[:, -10:].astype(np.float64), prev[:, -10:].astype(np.float64)
            if c.shape != p.shape: return False
            return float(np.mean(np.abs(c - p))) > DIFF_THRESHOLD

        def check_stat(vr_img):
            roi = vr_img[:, -30:]
            std = np.std(roi, axis=1)
            ratio = np.sum(std < 12.0) / vr_img.shape[0]
            return ratio > STAT_RATIO_THRESHOLD

        # History Updates
        i1 = check_impact(vr_image_1, self.var_history_1)
        i2 = check_impact(vr_image_2, self.var_history_2)

        # Gate Check
        if current_frame < BASELINE_FRAMES:
            return False, None, False

        # Cooldown
        if (current_frame - self._last_alert_frame) < COOLDOWN_FRAMES:
            return False, cv2.cvtColor(vr_image_1, cv2.COLOR_GRAY2BGR), False

        # Analysis
        d1 = check_diff(vr_image_1, p_vr1)
        d2 = check_diff(vr_image_2, p_vr2)
        s1 = check_stat(vr_image_1)
        s2 = check_stat(vr_image_2)

        is_impact = i1 or i2 or d1 or d2
        is_stationary = s1 or s2
        
        # 2-of-3 voting
        votes = int(i1 or i2) + int(d1 or d2) + int(is_stationary)
        detected = votes >= 2

        if detected: self._last_alert_frame = current_frame

        # Overlay
        overlay = cv2.cvtColor(vr_image_1, cv2.COLOR_GRAY2BGR)
        if detected:
            label, color = ("COLLISION!", CLR_RED) if is_impact else ("STALLED!", CLR_AMBER)
            cv2.rectangle(overlay, (0, 0), (overlay.shape[1], 50), color, -1)
            cv2.putText(overlay, label, (10, 35), cv2.FONT_HERSHEY_DUPLEX, 1.0, CLR_WHITE, 2)
            msg = f"M1={'Y' if i1 or i2 else 'N'} M2={'Y' if d1 or d2 else 'N'} M3={'Y' if is_stationary else 'N'}"
            cv2.putText(overlay, msg, (10, overlay.shape[0]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)

        return detected, overlay, is_impact
