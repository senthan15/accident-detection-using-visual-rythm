import cv2
import numpy as np
import os
from tqdm import tqdm

class EfficientPreprocessor:
    def __init__(self, output_dir="data/processed", alpha=0.15, iterations=8):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # Zero-DCE Parameters (Lower alpha prevents the "white-out" you saw)
        self.alpha = alpha
        self.iterations = iterations
        
        # Stabilization State
        self.orb = cv2.ORB_create(500)
        self.prev_gray = None
        self.prev_kp = None
        self.prev_des = None
        
        # Transformation Smoothing (Prevents "shaky" stabilization)
        self.last_H = np.eye(3)

    def enhance_low_light(self, img):
        """
        Vectorized Curve Enhancement with memory optimization.
        """
        # Convert to float once
        img_norm = img.astype(np.float32) / 255.0
        
        # Apply the enhancement curve iteratively
        # Formula: x = x + alpha * x * (1 - x)
        # Use in-place operations to save memory
        for _ in range(self.iterations):
            img_norm += self.alpha * img_norm * (1.0 - img_norm)
        
        return (np.clip(img_norm, 0, 1) * 255).astype(np.uint8)

    def stabilize(self, frame):
        """Feature-based alignment with smoothing."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        if self.prev_gray is None:
            self.prev_gray = gray
            self.prev_kp, self.prev_des = self.orb.detectAndCompute(gray, None)
            return frame
        
        kp, des = self.orb.detectAndCompute(gray, None)
        if des is None or self.prev_des is None: 
            return frame
        
        # Fast Matching
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = bf.match(self.prev_des, des)
        if not matches:
             return frame
        matches = sorted(matches, key=lambda x: x.distance)

        if len(matches) > 20:
            src_pts = np.float32([self.prev_kp[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
            dst_pts = np.float32([kp[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
            
            H, mask = cv2.findHomography(dst_pts, src_pts, cv2.RANSAC, 5.0)
            
            if H is not None:
                # Smoothing: blend the current transform with the previous one 
                self.last_H = 0.7 * self.last_H + 0.3 * H
                return cv2.warpPerspective(frame, self.last_H, (frame.shape[1], frame.shape[0]))
        
        return frame

    def process_video(self, video_path, target_fps=15):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"❌ Error: Could not open {video_path}")
            return

        original_fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        # Ensure total_frames is positive
        if total_frames <= 0:
            total_frames = 1000 # fallback
            
        interval = max(1, int(original_fps // target_fps))
        
        print(f"🚀 Processing: {os.path.basename(video_path)}")
        
        # Use tqdm for a professional progress bar
        with tqdm(total=total_frames // interval) as pbar:
            frame_idx = 0
            saved_count = 0
            
            while True:
                ret, frame = cap.read()
                if not ret: break
                
                if frame_idx % interval == 0:
                    # Downscale for memory and performance (960px width)
                    h, w = frame.shape[:2]
                    scale = 960 / w
                    if scale < 1.0:
                        frame = cv2.resize(frame, (960, int(h * scale)))

                    # 1. Zero-DCE Enhancement (Highlights preservation)
                    enhanced = self.enhance_low_light(frame)
                    
                    # 2. Stabilization
                    stable = self.stabilize(enhanced)
                    
                    # 3. Fast Denoising
                    cleaned = cv2.medianBlur(stable, 3)
                    
                    # 4. Save
                    out_path = os.path.join(self.output_dir, f"frame_{saved_count:05d}.jpg")
                    cv2.imwrite(out_path, cleaned, [cv2.IMWRITE_JPEG_QUALITY, 90])
                    
                    saved_count += 1
                    pbar.update(1)
                
                frame_idx += 1
        
        cap.release()
        print(f"✅ Completed. {saved_count} frames saved to {self.output_dir}")

if __name__ == "__main__":
    prep = EfficientPreprocessor(output_dir="data/processed/night_drive", alpha=0.15)
    prep.process_video("data/raw_videos/night_video.mp4")
