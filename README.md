# 🚗 Accident Detection Using Visual Rhythm

A real-time traffic surveillance system that processes night-time dashcam or CCTV footage to **detect vehicle accidents** (collisions and stalls) and **count passing vehicles** by class — using YOLOv8 object detection, centroid tracking, and a novel **Visual Rhythm** analysis technique.

---

## 📑 Table of Contents

1. [Project Overview](#1-project-overview)
2. [How It Works — Theory](#2-how-it-works--theory)
3. [Project Structure](#3-project-structure)
4. [File-by-File Explanation](#4-file-by-file-explanation)
   - [Root Files](#root-files)
   - [`detection/` Module](#detection-module)
   - [`data/` Directory](#data-directory)
   - [`utils/` Directory](#utils-directory)
5. [Setup & Installation](#5-setup--installation)
6. [Running the Project](#6-running-the-project)
   - [Step 1 — Preprocess Video](#step-1--preprocess-video)
   - [Step 2 — Run the Detection System](#step-2--run-the-detection-system)
7. [Configuration Reference](#7-configuration-reference)
8. [Output Files](#8-output-files)
9. [Key Controls](#9-key-controls)
10. [Dependencies](#10-dependencies)

---

## 1. Project Overview

This project implements a multi-stage AI pipeline for nighttime road safety monitoring:

| Feature | Description |
|---|---|
| 🔍 **Vehicle Detection** | YOLOv8s detects cars, motorcycles, buses, and trucks in every frame |
| 🎯 **Multi-Object Tracking** | Centroid-based tracker assigns persistent IDs to moving vehicles |
| 🚦 **Line Counting** | Vehicles that cross the 50%-height counting line are counted per class |
| 💨 **Speed Estimation** | Pixel displacement between frames is converted to km/h |
| 🌊 **Visual Rhythm (VR)** | A 1D spatial slice is sampled from each frame over time, building a 2D texture map |
| 🚨 **Accident Detection** | The VR map is analysed with a 3-method voting system to detect collisions and stalls |
| 🖥️ **Live Display** | Annotated frames are shown in a 970×1010 windowed view with a transparent HUD |

---

## 2. How It Works — Theory

### Stage 1 — Preprocessing (`preprocessing.py`)
Raw nighttime video is not directly usable — it is dark, shaky, and noisy. The preprocessor:
- **Downscales** frames to 960 px wide for memory efficiency.
- **Enhances low light** using a Zero-DCE-style iterative curve: `x = x + α·x·(1−x)` applied multiple times, brightening the image without blowing out highlights.
- **Stabilises** the frame sequence using ORB feature matching + homography (RANSAC), with exponential smoothing (`0.7·H_prev + 0.3·H_curr`) to prevent jitter.
- **Denoises** with a 3×3 median blur.
- Saves frames as numbered JPEG files (e.g., `frame_00001.jpg`).

### Stage 2 — Visual Rhythm Generation (`vr_engine.py`)
A **Visual Rhythm (VR) map** converts a video sequence into a single 2D image:
- At each frame, a **horizontal 1D slice** (one pixel row) is extracted from a fixed `line_y` position on the frame.
- Each slice is converted to grayscale and appended as a column to the VR map.
- The resulting image has **Space (road width) on the Y-axis** and **Time (frame index) on the X-axis**.
- Normal traffic produces diagonal streaks (moving vehicles). A **stationary vehicle** creates a vertical stripe. A **collision** creates a sudden textural rupture.

Three VR generators run simultaneously at `y = 400`, `500`, and `600` pixels of the processed frame.

### Stage 3 — Detection & Tracking (`detector.py`, `tracker.py`)
- **YOLOv8s** runs on each downscaled frame (scale = 0.4×). Only the 4 vehicle classes are kept (COCO IDs 2, 3, 5, 7).
- Small, vertically-elongated, or low-confidence detections are filtered out.
- **CentroidTracker** maintains an `OrderedDict` of object IDs → bounding boxes, using Hungarian-algorithm-style nearest-centroid matching (via `scipy.spatial.distance.cdist`). Objects that disappear for more than `MAX_DISAPPEARED` frames are deregistered.

### Stage 4 — Accident Analysis (`accident_analyzer_v2.py`)
The analyzer uses **three independent methods** on the VR maps from line 2 (`y=500`) and line 3 (`y=600`):

| Method | Signal | Detection |
|---|---|---|
| **M1 — Impact** | Sobel variance of the last 10 columns | Spike > 1.2× rolling average AND > floor of 80 |
| **M2 — Frame Diff** | Mean absolute difference of last 10 columns vs previous frame | Mean diff > 25.0 |
| **M3 — Stationary** | Row-wise std-dev of last 30 columns | >10% of rows have std < 12 (flat = stopped vehicle) |

An accident is **flagged only when ≥ 2 of 3 methods agree** (voting). A cooldown prevents repeated alerts for the same event. The first 360 frames are used as a baseline warm-up period.

---

## 3. Project Structure

```
accident-detection-using-visual-rythm/
│
├── preprocessing.py              ← Stage 1: Video preprocessing (run first)
├── check.py                      ← Utility: Visual comparison of raw vs enhanced frame
├── requirements.txt              ← Python package dependencies
├── README.md                     ← This file
├── yolov8s.pt                    ← YOLOv8 Small model weights (used by pipeline)
├── yolov8m.pt                    ← YOLOv8 Medium model weights (heavier, higher accuracy)
│
├── detection/                    ← Main detection & analysis pipeline
│   ├── run_accident_system.py    ← ★ MAIN ENTRY POINT — runs the full pipeline
│   ├── config.py                 ← All tunable constants and paths
│   ├── detector.py               ← YOLOv8 vehicle detector
│   ├── tracker.py                ← Centroid-based multi-object tracker
│   ├── speed.py                  ← Per-vehicle speed estimator (km/h)
│   ├── vr_engine.py              ← Visual Rhythm map generator
│   ├── accident_analyzer_v2.py   ← 3-method accident detection (voting system)
│   ├── ui_utils.py               ← HUD panel + accident banner drawing functions
│   ├── counter.py                ← LineCounter class (standalone use only)
│   ├── run_module2.py            ← Older standalone runner (reference only)
│   └── yolov8s.pt                ← Local copy of model weights
│
├── data/
│   ├── raw_videos/               ← Place your input .mp4 video files here
│   ├── processed/
│   │   └── night_drive/          ← Preprocessed frames go here (frame_00000.jpg, ...)
│   └── outputs/
│       ├── detections/           ← Evidence frames saved when accident is detected
│       └── logs/
│           └── system_log.csv    ← Per-frame tracking log (frame, id, x, y, speed, class)
│
└── utils/
    └── config.py                 ← Reserved for future shared utilities (currently empty)
```

---

## 4. File-by-File Explanation

### Root Files

#### `preprocessing.py`
**Purpose:** Converts a raw `.mp4` nighttime video into a set of enhanced, stabilised, denoised JPEG frames.

**Class: `EfficientPreprocessor`**

| Method | What it does |
|---|---|
| `__init__(output_dir, alpha, iterations)` | Sets the output folder, Zero-DCE enhancement strength (`alpha=0.15`) and number of enhancement iterations (`iterations=8`). Initialises ORB detector and smoothing state. |
| `enhance_low_light(img)` | Applies the iterative brightness curve `x += α·x·(1−x)` in float32 space. Clips result to `[0, 255]`. |
| `stabilize(frame)` | Detects ORB keypoints, matches them to the previous frame using BFMatcher (Hamming distance), computes homography via RANSAC, and warps the current frame. Blends the new homography with the previous one (70/30) to smooth out sudden jumps. |
| `process_video(video_path, target_fps)` | Main pipeline: reads video at `target_fps=15` fps (skips frames to match), calls enhance → stabilize → median blur → save JPEG. Shows a `tqdm` progress bar. |

**Entry Point:**
```python
if __name__ == "__main__":
    prep = EfficientPreprocessor(output_dir="data/processed/night_drive", alpha=0.15)
    prep.process_video("data/raw_videos/night_video.mp4")
```

---

#### `check.py`
**Purpose:** Quick visual sanity check — displays the first raw frame from the original video side-by-side with the first enhanced frame using Matplotlib.

```
Left plot  →  Raw Frame (from Video)
Right plot →  Enhanced Frame (from processed folder)
```

Useful to verify that the preprocessing did not over-/under-expose the image.

---

#### `requirements.txt`
Lists all Python package dependencies:

| Package | Purpose |
|---|---|
| `opencv-python` | Frame I/O, image processing, display window |
| `numpy` | Array math, VR map construction |
| `matplotlib` | Used in `check.py` for side-by-side display |
| `tqdm` | Progress bar during preprocessing |
| `ultralytics` | YOLOv8 model loading and inference |
| `scipy` | `cdist` for centroid distance matching in tracker |

---

### `detection/` Module

#### `config.py` ⚙️
**Purpose:** Single source of truth for all tunable parameters. Imported with `from config import *` by most modules.

| Constant | Value | Description |
|---|---|---|
| `SCRIPT_DIR` | auto | Absolute path to the `detection/` folder |
| `FRAME_DIR` | `../data/processed/night_drive` | Where preprocessed frames are read from |
| `OUTPUT_DIR` | `../data/outputs` | Root of all outputs |
| `DET_DIR` | `../data/outputs/detections` | Where evidence frames are saved |
| `LOG_DIR` | `../data/outputs/logs` | Where the CSV log is written |
| `YOLO_MODEL` | `yolov8s.pt` | YOLO model filename |
| `CONF_THRESHOLD` | `0.25` | Minimum detection confidence |
| `IOU_THRESHOLD` | `0.45` | NMS IoU overlap threshold |
| `IMGSZ` | `640` | YOLO inference image size |
| `PROC_SCALE` | `0.4` | Frame downscale factor before processing |
| `MAX_DISAPPEARED` | `40` | Frames before a lost track is discarded |
| `MAX_DISTANCE` | `150` | Max pixels a centroid can move between frames |
| `fps` | `15` | Frames per second (used for speed calculation) |
| `PIXEL_TO_METER` | `0.08` | Scale factor: pixels → meters |
| `LINE_OFFSET` | `30` | ±pixel tolerance around the counting line |
| `BASELINE_FRAMES` | `360` | Warm-up frames before accident alerts are enabled |
| `COOLDOWN_FRAMES` | `5` | Minimum frames between consecutive accident alerts |
| `VAR_THRESHOLD_RATIO` | `1.2` | Impact spike: variance must exceed 1.2× rolling mean |
| `VAR_FLOOR` | `80` | Absolute minimum variance for an impact trigger |
| `DIFF_THRESHOLD` | `25.0` | Mean absolute pixel diff threshold for M2 |
| `STAT_RATIO_THRESHOLD` | `0.10` | Fraction of flat rows needed to flag a stall (M3) |
| `CLR_GREEN` | `(0,255,100)` | Bounding box colour — car |
| `CLR_AMBER` | `(0,165,255)` | Bounding box / stall alert colour |
| `CLR_RED` | `(0,0,255)` | Counting line / collision alert colour |
| `CLR_WHITE` | `(255,255,255)` | Text colour |
| `CLR_BLACK` | `(0,0,0)` | Label background |
| `CLR_CYAN` | `(0,255,255)` | HUD title colour |
| `VR_LINES` | `[400, 500, 600]` | Y-positions (in processed frame) for VR sampling |

---

#### `detector.py`
**Purpose:** Wraps YOLOv8 inference and provides colour-coded bounding box drawing.

**Class: `VehicleDetector`**

| Method | Description |
|---|---|
| `__init__()` | Loads the YOLO model specified in `config.py`. Defines class name map `{2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}` and per-class colours. |
| `detect(frame)` | Runs YOLO prediction on the frame. Filters detections by class, applies aspect-ratio heuristics (skips too-vertical or too-small boxes), and returns a list of `[x1, y1, x2, y2, conf, cls_id]`. |
| `draw(frame, tracks, speeds)` | For each tracked object, draws the bounding box in its class colour, and overlays a filled label showing `ID:{n} {class} {speed}km/h`. |

**Heuristics applied in `detect()`:**
- `w/h < 0.4` → skip (too thin / vertical, likely a post or flagpole)
- `w < 20` or `h < 15` → skip (too small, distant noise)

---

#### `tracker.py`
**Purpose:** Assigns consistent integer IDs to vehicles across frames using centroid distance matching.

**Class: `CentroidTracker`**

| Method | Description |
|---|---|
| `__init__(max_disappeared, max_distance)` | Initialises ID counter, object/metadata/disappearance dictionaries. |
| `register(centroid, rect, class_id)` | Adds a new object with the next available ID. |
| `deregister(objectID)` | Removes an object after it has disappeared too long. |
| `update(detections)` | Core logic: if no detections, increments disappearance counters. If objects exist, computes pairwise centroid distances (`scipy.cdist`), greedily matches nearest pairs, registers unmatched new detections, and deregisters long-disappeared objects. Returns `{id: [x1,y1,x2,y2,cls_id]}`. |

**Matching Strategy:** Sorts rows by their minimum distance to any new detection, then greedily assigns in order of closeness — similar to the Hungarian algorithm but simpler and faster.

---

#### `speed.py`
**Purpose:** Estimates vehicle speed in km/h from frame-to-frame pixel displacement.

**Class: `SpeedEstimator`**

| Method | Description |
|---|---|
| `__init__(fps, pixel_to_meter)` | Stores FPS and pixel-to-meter scale. Initialises `{tid: (prev_x, prev_y)}` history. |
| `estimate(tid, x, y)` | Computes Euclidean pixel distance from previous position → converts to metres → multiplies by FPS → converts to km/h: `speed = pixel_dist × ppm × fps × 3.6`. |

---

#### `vr_engine.py`
**Purpose:** Builds the Visual Rhythm map — a 2D texture image that encodes motion patterns over time.

**Class: `VisualRhythmGenerator`**

| Method | Description |
|---|---|
| `__init__(line_y, width)` | Sets the sampling row position and expected frame width. |
| `update(frame)` | Extracts row `line_y` from the frame, converts to grayscale, and appends to the internal `vr_map` list. Marks the cache as dirty. |
| `get_vr_image()` | Stacks all accumulated slices into a NumPy array and **transposes** it so that the X-axis = time and Y-axis = road width. Returns the cached array (only recomputes when dirty). |

Three instances run concurrently at `y = 400, 500, 600`. The analyzer uses lines at `y=500` and `y=600` for accident detection.

---

#### `accident_analyzer_v2.py`
**Purpose:** Analyses two VR maps using a 3-method voting system to detect accidents without false positives.

**Class: `AdvancedAccidentAnalyzer`**

| Method | Description |
|---|---|
| `__init__(fps)` | Initialises variance history lists, previous VR snapshots, and last alert frame tracker. |
| `detect_accident(vr_image_1, vr_image_2, current_frame)` | Runs all three detection methods, applies voting, enforces baseline warm-up and cooldown, draws overlay on the VR image, and returns `(is_accident, overlay, is_impact)`. |

**Internal helpers inside `detect_accident`:**

| Helper | Method | Logic |
|---|---|---|
| `check_impact(vr_img, history)` | M1 | Takes Sobel of the last 10 columns. If variance > 1.2× rolling mean AND > 80, flags impact. |
| `check_diff(cur, prev)` | M2 | Compares last 10 columns vs previous snapshot. Flags if mean absolute diff > 25.0. |
| `check_stat(vr_img)` | M3 | Computes row-wise std in last 30 columns. If > 10% of rows are "flat" (std < 12), flags stall. |

**Voting:** `votes = int(M1) + int(M2) + int(M3)` → accident confirmed if `votes ≥ 2`.

**Output Types:**
- `is_impact = True` → **COLLISION** (M1 or M2 triggered)
- `is_impact = False` → **VEHICLE STALL** (only M3 triggered)

---

#### `ui_utils.py`
**Purpose:** All on-screen drawing functions for the live display window.

**Function: `draw_project_ui(img, counts, total_active)`**

Draws a compact semi-transparent **"LIVE COUNTS"** HUD panel in the top-left corner of the frame.

| Element | Details |
|---|---|
| Background | 60% opaque black rectangle, 190×(6×24+14) px |
| Title | "LIVE COUNTS" in cyan (`FONT_HERSHEY_DUPLEX`, scale 0.52) |
| Count rows | CAR / MOTORCYCLE / BUS / TRUCK with their cumulative crossing counts |
| Active footer | "ACTIVE NOW: N" showing current tracked vehicle count |
| Counting line | Red horizontal line at 50% frame height with "COUNTING LINE" label |

**Function: `draw_accident_banner(frame, accident_type, frame_idx)`**

Draws a full-width **red alert banner** at the top of the frame when an accident is detected.

| Element | Details |
|---|---|
| Background | 60px tall, dark-red fill at 78% opacity |
| Border | White 2px rectangle border |
| Text | `"  ACCIDENT DETECTED  —  {type}"` in white (`FONT_HERSHEY_DUPLEX`, scale 0.95) |

---

#### `run_accident_system.py` ⭐
**Purpose:** The main entry point. Orchestrates the entire real-time pipeline.

**Constants:**
| Constant | Value | Description |
|---|---|---|
| `WINDOW_W` | `970` | Display window width in pixels |
| `WINDOW_H` | `1010` | Display window height in pixels |

**Pipeline in `main()`:**

| Step | Action |
|---|---|
| 1 | Initialise `VehicleDetector`, `CentroidTracker`, `SpeedEstimator`, `AdvancedAccidentAnalyzer` |
| 2 | Create 3 `VisualRhythmGenerator` objects at `y = 400, 500, 600` |
| 3 | Read and sort all `.jpg`/`.png` files from `FRAME_DIR` |
| 4 | Initialise per-frame state: `cumulative_counts`, `counted_ids`, `speed_map`, accident state |
| 5 | Open the output log CSV, create output directories |
| 6 | Create a named OpenCV window (`WINDOW_NORMAL`, resized to 970×1010) |
| Loop | For each frame: downscale → GC every 30 frames → update VR generators → detect → track → estimate speed → count crossings → detect accident → draw overlays → scale-fit to canvas → display |
| Exit | Triggered by pressing **Q** or **Esc**. Closes log file, destroys windows, prints final counts. |

**Counting logic:**  
A vehicle is counted once (using `counted_ids` set) when its centroid Y-coordinate comes within `±LINE_OFFSET` (30 px) of `COUNT_LINE_Y` (50% of frame height).

**Display logic:**  
Frame is scaled uniformly (`min(scale_w, scale_h)`) to fit inside the 970×1010 canvas without distortion and centred on a black background.

**Accident alert display:**  
The banner is shown for 90 frames (6 seconds at 15 fps) after detection. Evidence frame is saved to `DET_DIR`.

---

#### `counter.py` (Reference Only)
**Purpose:** A standalone `LineCounter` class originally used in the older `run_module2.py`.  
> ⚠️ Not used by `run_accident_system.py`. The main pipeline handles counting internally.

**Class: `LineCounter`**

Tracks vehicles crossing a horizontal line by monitoring the transition of each vehicle's Y coordinate from above to below the line (or vice versa). Maintains per-class cumulative counts.

---

#### `run_module2.py` (Reference Only)
**Purpose:** An older standalone version of the detection + counting pipeline without Visual Rhythm or accident detection.  
> ⚠️ Kept for reference only. Use `run_accident_system.py` for the full system.

---

### `data/` Directory

| Path | Purpose |
|---|---|
| `data/raw_videos/` | Place your input `.mp4` video files here before running preprocessing |
| `data/processed/night_drive/` | Enhanced, stabilised frames are saved here by `preprocessing.py` |
| `data/outputs/detections/` | Evidence frames (`evidence_frame_{n}.jpg`) saved on accident detection |
| `data/outputs/logs/system_log.csv` | Per-frame log: `frame, id, x, y, speed, class` for every tracked vehicle |

---

### `utils/` Directory

| File | Purpose |
|---|---|
| `utils/config.py` | Reserved for future shared utility configuration. Currently empty. |

---

## 5. Setup & Installation

### Prerequisites
- Python **3.8 or newer**
- A video file of nighttime road footage (e.g., dashcam, CCTV)

### Step 1 — Clone / Download the Project
```bash
# If using git
git clone <repository-url>
cd accident-detection-using-visual-rythm
```

### Step 2 — Create a Virtual Environment (Recommended)
```bash
python -m venv venv

# Activate on Windows
venv\Scripts\activate

# Activate on macOS/Linux
source venv/bin/activate
```

### Step 3 — Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4 — Place Your Video File
Copy your nighttime `.mp4` video into the `data/raw_videos/` folder and rename it (or update the path in `preprocessing.py`):
```
data/raw_videos/night_video.mp4
```

### Step 5 — Verify Model Weights
Ensure `yolov8s.pt` is present in the `detection/` folder. If not, the `ultralytics` package will download it automatically on first run.

---

## 6. Running the Project

### Step 1 — Preprocess Video

Run from the **project root** directory:

```bash
python preprocessing.py
```

This will:
- Read `data/raw_videos/night_video.mp4`
- Apply low-light enhancement, stabilisation, and denoising
- Save frames to `data/processed/night_drive/frame_00000.jpg`, `frame_00001.jpg`, ...

> ⏱️ Processing time depends on video length. A 5-minute video at 15 fps ≈ 4,500 frames.

**Optional — Verify enhancement quality:**
```bash
python check.py
```
This shows a side-by-side Matplotlib comparison of the raw vs enhanced first frame.

---

### Step 2 — Run the Detection System

Navigate to the `detection/` folder:

```bash
cd detection
python run_accident_system.py
```

A window titled **"Night Drive — Accident Detection"** (970×1010 px) will open showing:
- Live annotated video with bounding boxes and speed labels
- LIVE COUNTS HUD in the top-left corner
- Red accident banner whenever a collision or stall is detected

> Press **Q** or **Esc** to stop at any time.

---

## 7. Configuration Reference

All settings are in `detection/config.py`. Key things you may want to change:

**To use a different video / frame folder:**
```python
FRAME_DIR = os.path.join(SCRIPT_DIR, "..", "data", "processed", "your_folder_name")
```

**To use the heavier YOLOv8 Medium model (better accuracy, slower):**
```python
YOLO_MODEL = "yolov8m.pt"
```

**To increase detection sensitivity (more detections, more false positives):**
```python
CONF_THRESHOLD = 0.15   # default 0.25
```

**To adjust the VR sampling positions (if your camera angle is different):**
```python
VR_LINES = [300, 400, 500]   # default [400, 500, 600]
```

**To reduce false accident alerts (stricter voting):**
```python
VAR_THRESHOLD_RATIO = 1.5    # default 1.2 — needs a bigger spike
DIFF_THRESHOLD = 35.0        # default 25.0
STAT_RATIO_THRESHOLD = 0.15  # default 0.10
```

**To change the counting line position:**
In `run_accident_system.py`, line 78:
```python
COUNT_LINE_Y = int(fh * 0.65)   # default 0.50 — move line to 65% height
```
And update the same fraction in `ui_utils.py`, line 69:
```python
line_y = int(h * 0.65)
```

---

## 8. Output Files

| File | Location | Contents |
|---|---|---|
| `system_log.csv` | `data/outputs/logs/` | CSV with columns: `frame, id, x, y, speed, class` — one row per tracked vehicle per frame |
| `evidence_frame_{n}.jpg` | `data/outputs/detections/` | Saved frame at the moment an accident is detected (one per event) |

### Example `system_log.csv`
```
frame,id,x,y,speed,class
0,0,312,189,0.00,car
1,0,315,192,4.23,car
1,1,88,204,0.00,motorcycle
2,0,318,195,3.87,car
...
```

---

## 9. Key Controls

| Key | Action |
|---|---|
| `Q` | Quit the detection system gracefully |
| `Esc` | Quit the detection system gracefully |

---

## 10. Dependencies

| Package | Version Requirement | Purpose |
|---|---|---|
| `opencv-python` | ≥ 4.5 | Video/image I/O, drawing, display window |
| `numpy` | ≥ 1.21 | Array operations, VR map construction |
| `ultralytics` | ≥ 8.0 | YOLOv8 model loading and inference |
| `scipy` | ≥ 1.7 | Centroid distance matrix (`cdist`) for tracking |
| `tqdm` | ≥ 4.60 | Progress bar during preprocessing |
| `matplotlib` | ≥ 3.4 | Side-by-side frame comparison in `check.py` |

Install all at once:
```bash
pip install -r requirements.txt
```

---

## 📌 Quick Reference

```
1. Place video      →  data/raw_videos/night_video.mp4
2. Preprocess       →  python preprocessing.py          (from project root)
3. Verify frames    →  python check.py                  (optional)
4. Run system       →  cd detection && python run_accident_system.py
5. View logs        →  data/outputs/logs/system_log.csv
6. View evidence    →  data/outputs/detections/
```

---

*Built with Python · OpenCV · YOLOv8 · Visual Rhythm Analysis*
