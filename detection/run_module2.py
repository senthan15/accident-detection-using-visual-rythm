import cv2
import os
import sys
import numpy as np
from detector import VehicleDetector
from tracker import CentroidTracker
from counter import LineCounter
from speed import SpeedEstimator

# ---------------- CONFIGURATION ----------------
# Adjust these paths to match your folder structure
FRAME_DIR = "../data/processed/night_drive" 
OUTPUT_DIR = "../data/outputs"
LOG_DIR = os.path.join(OUTPUT_DIR, "logs")

# Create directories if they don't exist
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "detections"), exist_ok=True)

# Define the counting line position (pixels from top)
COUNTING_LINE_Y = 700
# ----------------------------------------------

def main():
    # 1. Initialize Modules
    detector = VehicleDetector()
    tracker = CentroidTracker(max_disappeared=15, max_distance=100)
    counter = LineCounter(y_line=COUNTING_LINE_Y, offset=30)
    speed_estimator = SpeedEstimator(fps=15, pixel_to_meter=0.08)

    # 2. Load Frames
    if not os.path.exists(FRAME_DIR):
        print(f"Error: Frame directory '{FRAME_DIR}' not found.")
        return

    frames = sorted([f for f in os.listdir(FRAME_DIR) if f.endswith(('.jpg', '.png'))])
    
    if not frames:
        print("No frames found to process.")
        return

    print(f"🚀 Starting Analysis on {len(frames)} frames...")
    
    # Open log file for trajectories
    log_file = open(os.path.join(LOG_DIR, "trajectories.txt"), "w")
    log_file.write("frame,id,x,y,speed,class\n")

    for fname in frames:
        frame_path = os.path.join(FRAME_DIR, fname)
        frame = cv2.imread(frame_path)
        if frame is None: continue

        # --- STEP 1: DETECTION ---
        # Returns: [[x1, y1, x2, y2, conf, cls_id], ...]
        raw_detections = detector.detect(frame)

        # --- STEP 2: TRACKING ---
        # Returns: {tid: [x1, y1, x2, y2, cls_id]}
        tracks = tracker.update(raw_detections)

        # Prepare centers for counter and speed estimation
        current_centers = {}
        current_classes = {}

        for tid, data in tracks.items():
            x1, y1, x2, y2, cls_id = data
            cX, cY = (x1 + x2) // 2, (y1 + y2) // 2
            
            current_centers[tid] = (cX, cY)
            v_type = detector.class_names.get(cls_id, "car")
            current_classes[tid] = v_type

            # --- STEP 3: SPEED ESTIMATION ---
            speed = speed_estimator.estimate(tid, cX, cY)

            # --- STEP 4: VISUALIZATION (Drawing) ---
            color = (0, 255, 0) # Green for active tracks
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label = f"ID:{tid} {v_type} {int(speed)}km/h"
            cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            # Log data
            log_file.write(f"{fname},{tid},{cX},{cY},{speed:.2f},{v_type}\n")

        # --- STEP 5: COUNTING ---
        counts = counter.update(current_centers, current_classes)

        # Draw UI Elements
        # Counting Line
        cv2.line(frame, (0, COUNTING_LINE_Y), (frame.shape[1], COUNTING_LINE_Y), (0, 0, 255), 3)
        cv2.putText(frame, "COUNTING LINE", (10, COUNTING_LINE_Y - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # On-screen Counter Dashboard
        y_offset = 30
        cv2.rectangle(frame, (10, 10), (220, 130), (0,0,0), -1) # Background for text
        for v_type, v_count in counts.items():
            cv2.putText(frame, f"{v_type.upper()}: {v_count}", (20, y_offset), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            y_offset += 25

        # Display Result
        cv2.imshow("Night Traffic Analysis System", frame)
        
        # Press 'q' to exit early
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    log_file.close()
    cv2.destroyAllWindows()
    
    print("\n" + "="*30)
    print("✅ ANALYSIS COMPLETE")
    print(f"Final Totals: {counts}")
    print(f"Logs saved to: {LOG_DIR}")
    print("="*30)

if __name__ == "__main__":
    main()