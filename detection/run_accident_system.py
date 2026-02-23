import cv2
import os
import numpy as np
import gc
from config import *
from ui_utils import draw_project_ui, draw_accident_banner
from detector import VehicleDetector
from tracker import CentroidTracker
from speed import SpeedEstimator
from vr_engine import VisualRhythmGenerator
from accident_analyzer_v2 import AdvancedAccidentAnalyzer

# ── Display / window constants ─────────────────────────────────────────────────
WINDOW_W = 970
WINDOW_H = 1010

def main():
    # ── 1. Initialise Modules ──────────────────────────────────────────────────
    detector        = VehicleDetector()
    tracker         = CentroidTracker(max_disappeared=MAX_DISAPPEARED,
                                      max_distance=MAX_DISTANCE)
    speed_estimator = SpeedEstimator(fps=fps, pixel_to_meter=PIXEL_TO_METER)
    analyzer        = AdvancedAccidentAnalyzer(fps=fps)

    # ── 2. Visual Rhythm Setup ─────────────────────────────────────────────────
    vr_gens = [VisualRhythmGenerator(line_y=y, width=480) for y in VR_LINES]

    # ── 3. Frame loading ───────────────────────────────────────────────────────
    if not os.path.exists(FRAME_DIR):
        print(f"Error: Frame directory '{FRAME_DIR}' not found.")
        return

    frames       = sorted([f for f in os.listdir(FRAME_DIR)
                            if f.lower().endswith(('.jpg', '.png'))])
    total_frames = len(frames)
    print(f"AI Analytics System Online | Processing {total_frames} frames...")

    # ── 4. State variables ─────────────────────────────────────────────────────
    last_accident_frame = -1
    last_accident_type  = ""
    prev_accident_state = False
    speed_map           = {}

    # Vehicle counts — cumulative, tracked manually so they actually increment
    cumulative_counts = {"car": 0, "motorcycle": 0, "bus": 0, "truck": 0}
    # Track which IDs have already been counted (crossed the line)
    counted_ids       = set()

    os.makedirs(DET_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    log_file = open(os.path.join(LOG_DIR, "system_log.csv"), "w")
    log_file.write("frame,id,x,y,speed,class\n")

    # ── 5. Window setup ────────────────────────────────────────────────────────
    window_name = "Night Drive \u2014 Accident Detection"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, WINDOW_W, WINDOW_H)

    canvas = np.zeros((WINDOW_H, WINDOW_W, 3), dtype=np.uint8)

    # ── 6. Main Loop ───────────────────────────────────────────────────────────
    try:
        for i, fname in enumerate(frames):
            raw_frame = cv2.imread(os.path.join(FRAME_DIR, fname))
            if raw_frame is None:
                continue

            frame = cv2.resize(raw_frame, (0, 0), fx=PROC_SCALE, fy=PROC_SCALE)
            del raw_frame
            
            # Efficient memory management
            if i % 30 == 0:
                gc.collect()

            fh, fw = frame.shape[:2]

            # Counting line at 0.50 of the PROCESSING frame height (moved higher for better accuracy)
            COUNT_LINE_Y = int(fh * 0.50)

            # Visual-rhythm update
            for gen in vr_gens:
                gen.update(frame)

            # Detection & tracking
            raw_detections = detector.detect(frame)
            tracks         = tracker.update(raw_detections)

            current_centers = {}
            current_classes = {}

            for tid, data in tracks.items():
                x1, y1, x2, y2, cls_id = data
                cX, cY = (x1 + x2) // 2, (y1 + y2) // 2
                v_type  = detector.class_names.get(cls_id, "car")
                speed   = speed_estimator.estimate(tid, cX, cY)
                speed_map[tid] = speed

                current_centers[tid] = (cX, cY)
                current_classes[tid] = v_type
                log_file.write(f"{i},{tid},{cX},{cY},{speed:.2f},{v_type}\n")

                # ── Count vehicle if it crosses the counting line ─────────────────
                # Trigger when the vehicle centre crosses within ±LINE_OFFSET px
                if tid not in counted_ids:
                    if abs(cY - COUNT_LINE_Y) <= LINE_OFFSET:
                        counted_ids.add(tid)
                        if v_type in cumulative_counts:
                            cumulative_counts[v_type] += 1
                        print(f"  [COUNT] {v_type} ID:{tid} crossed line -> "
                              f"{v_type}={cumulative_counts[v_type]}")

            # Accident detection
            is_accident, vr_viz, is_impact = analyzer.detect_accident(
                vr_gens[1].get_vr_image(),
                vr_gens[2].get_vr_image(),
                i
            )

            if is_accident and not prev_accident_state:
                last_accident_frame = i
                last_accident_type  = "COLLISION" if is_impact else "VEHICLE STALL"
                print(f"ALERT: {last_accident_type} DETECTED at frame {i}")
                cv2.imwrite(os.path.join(DET_DIR, f"evidence_frame_{i}.jpg"), frame)

            prev_accident_state = is_accident

            # ── Draw overlays on the processing frame ─────────────────────────────
            detector.draw(frame, tracks, speed_map)

            if last_accident_frame > 0 and (i - last_accident_frame) < 90:
                draw_accident_banner(frame, last_accident_type, last_accident_frame)

            # Pass cumulative_counts so panel shows actual crossing counts
            draw_project_ui(frame, cumulative_counts, len(tracks))

            # ── Scaling: Fit-inside (min) to preserve original aspect ratio ──────
            # This ensures the video is NOT zoomed or distorted.
            scale_w = WINDOW_W / fw
            scale_h = WINDOW_H / fh
            scale   = min(scale_w, scale_h)

            disp_w  = int(fw * scale)
            disp_h  = int(fh * scale)

            try:
                display = cv2.resize(frame, (disp_w, disp_h), interpolation=cv2.INTER_LINEAR)
                
                # Centre on black canvas to avoid any distortion
                canvas.fill(0) # Faster than canvas[:] = 0
                y_off = (WINDOW_H - disp_h) // 2
                x_off = (WINDOW_W - disp_w) // 2
                canvas[y_off:y_off + disp_h, x_off:x_off + disp_w] = display
                
                cv2.imshow(window_name, canvas)
                del display
            except cv2.error as e:
                print(f"Display error at frame {i}: {e}")
                # Try fallback scaling or just show basic
                cv2.imshow(window_name, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break
                
    finally:
        # ── Finalise ───────────────────────────────────────────────────────────────
        log_file.close()
        cv2.destroyAllWindows()
        print(f"\nAnalysis Complete. Final counts: {cumulative_counts}")

if __name__ == "__main__":
    main()
