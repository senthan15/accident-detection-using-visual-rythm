# Accident Detection using Visual Rhythm

## Overview

This project is a computer vision-based system designed for traffic analysis and accident detection, with a specific focus on performing well in low-light conditions. It leverages deep learning for object detection (YOLOv8) and traditional computer vision techniques for image enhancement and tracking.

The system processes video input to:
1.  **Enhance** low-light footage using a Zero-DCE inspired approach.
2.  **Stabilize** shaky video frames.
3.  **Detect** vehicles (cars, trucks, motorcycles, buses).
4.  **Track** vehicle trajectories across frames.
5.  **Estimate** vehicle speeds.
6.  **Count** traffic flow across a designated line.

## Features

-   **Low-Light Enhancement**: Uses a custom `EfficientPreprocessor` class to improve visibility in night-time videos without "white-out" artifacts.
-   **Video Stabilization**: Feature-based alignment to reduce camera shake.
-   **Object Detection**: Utilizes YOLOv8 (Nano or Small models) for real-time vehicle detection.
-   **Object Tracking**: Centroid-based tracking to maintain vehicle identity across frames.
-   **Speed Estimation**: estimates speed based on pixel displacement and frame rate.
-   **Traffic Counting**: Counts vehicles as they cross a defined line.
-   **Data Logging**: Logs detection and tracking data for further analysis.

## Project Structure

```
├── check.py                # Script to quickly check video reading and enhancement
├── data/                   # Data directory
│   ├── raw_videos/         # Place input raw video files here
│   ├── processed/          # Output directory for enhanced frames
│   └── outputs/            # Logs and detection results
├── detection/              # Core detection logic
│   ├── detector.py         # YOLOv8 wrapper
│   ├── tracker.py          # Centroid tracking implementation
│   ├── counter.py          # Line counting logic
│   ├── speed.py            # Speed estimation logic
│   ├── run_module2.py      # Main script to run the detection pipeline
│   ├── yolov8n.pt          # YOLOv8 Nano weights
│   └── yolov8s.pt          # YOLOv8 Small weights
├── preprocessing.py        # Main script for video enhancement and frame extraction
├── requirements.txt        # Python dependencies
└── utils/                  # Utility functions
```

## Installation

1.  **Clone the repository** (if applicable).
2.  **Install dependencies**:
    Ensure you have Python installed, then run:
    ```bash
    pip install -r requirements.txt
    ```
    *Note: This requires `opencv-python`, `numpy`, `matplotlib`, `tqdm`, `ultralytics`, and `scipy`.*

## Usage

### 1. Preprocessing (Enhancement & Extraction)

Before running detection, you need to preprocess the video to extract enhanced frames.

1.  Place your raw video file (e.g., `night_video.mp4`) in `data/raw_videos/`.
2.  Edit `preprocessing.py` if necessary to point to your specific video file:
    ```python
    prep.process_video("data/raw_videos/night_video.mp4")
    ```
3.  Run the preprocessing script:
    ```bash
    python preprocessing.py
    ```
    This will save enhanced and stabilized frames to `data/processed/night_drive` (or the configured output directory).

### 2. Running Detection & Analysis

Once frames are processed, you can run the main analysis pipeline.

1.  Navigate to the `detection` directory:
    ```bash
    cd detection
    ```
2.  Run the module runner:
    ```bash
    python run_module2.py
    ```
    *Note: Ensure the `FRAME_DIR` variable in `run_module2.py` matches your processed data location (default: `../data/processed/night_drive`).*

3.  **Controls**:
    -   The system will open a window showing the detection output.
    -   Press `q` to quit the visualization early.

### 3. Quick Check

To quickly verify that video reading and single-frame enhancement are working:
```bash
python check.py
```

## Configuration

-   **`preprocessing.py`**:
    -   `alpha`: Controls the strength of the low-light enhancement.
    -   `iterations`: Number of enhancement iterations.
    -   `target_fps`: Frame rate for extraction.

-   **`detection/run_module2.py`**:
    -   `COUNTING_LINE_Y`: Y-coordinate for the traffic counting line.
    -   `FRAME_DIR`: Input directory for processed frames.
    -   `speed_estimator`: `fps` and `pixel_to_meter` parameters need to be calibrated for your specific camera view for accurate speed readings.
