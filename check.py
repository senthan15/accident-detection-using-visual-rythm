import cv2
import matplotlib.pyplot as plt

VIDEO_PATH = "data/raw_videos/night_video.mp4"
ENHANCED_FRAME_PATH = "data/processed/night_drive/frame_00000.jpg"

# Read first raw frame from video
cap = cv2.VideoCapture(VIDEO_PATH)
ret, raw_frame = cap.read()
cap.release()

if not ret:
    print("❌ Cannot read frame from video")
    exit()

# Read enhanced frame
enhanced_frame = cv2.imread(ENHANCED_FRAME_PATH)

if enhanced_frame is None:
    print("❌ Cannot read enhanced frame")
    exit()

# Display comparison
plt.figure(figsize=(10,5))

plt.subplot(1,2,1)
plt.title("Raw Frame (from Video)")
plt.imshow(cv2.cvtColor(raw_frame, cv2.COLOR_BGR2RGB))
plt.axis("off")

plt.subplot(1,2,2)
plt.title("Enhanced Frame")
plt.imshow(cv2.cvtColor(enhanced_frame, cv2.COLOR_BGR2RGB))
plt.axis("off")

plt.show()
