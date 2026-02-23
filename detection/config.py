import os

# ── Paths ──────────────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FRAME_DIR  = os.path.join(SCRIPT_DIR, "..", "data", "processed", "night_drive")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "..", "data", "outputs")
DET_DIR    = os.path.join(OUTPUT_DIR, "detections")
LOG_DIR    = os.path.join(OUTPUT_DIR, "logs")

# ── Detection Constants ────────────────────────────────────────────────────────
YOLO_MODEL = "yolov8s.pt"
CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45
IMGSZ = 640

# ── Memory & Scaling ─────────────────────────────────────────────────────────
PROC_SCALE = 0.4 

# ── Tracking Constants ────────────────────────────────────────────────────────
MAX_DISAPPEARED = 40
MAX_DISTANCE = 150
fps = 15
PIXEL_TO_METER = 0.08

# ── Counting Constants ────────────────────────────────────────────────────────
LINE_OFFSET = 30

# ── Accident Constants ────────────────────────────────────────────────────────
BASELINE_FRAMES = 360
COOLDOWN_FRAMES = 5
VAR_THRESHOLD_RATIO = 1.2
VAR_FLOOR = 80
DIFF_THRESHOLD = 25.0
STAT_RATIO_THRESHOLD = 0.10

# ── Visuals ───────────────────────────────────────────────────────────────────
CLR_GREEN   = (0,   255, 100)
CLR_AMBER   = (0,   165, 255)
CLR_RED     = (0,   0,   255)
CLR_WHITE   = (255, 255, 255)
CLR_BLACK   = (0,   0,   0)
CLR_CYAN    = (0,   255, 255)

# Sampling lines for original y=800, 1000, 1200
VR_LINES = [400, 500, 600]
