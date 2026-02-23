import cv2
import numpy as np
from config import *


def draw_project_ui(img, counts, total_active):
    """
    Compact LIVE COUNTS dashboard — top-left corner.
    • Small semi-transparent black panel
    • Yellow-green title, small clean font
    • White count rows — no dots, no clutter
    • ACTIVE NOW row at bottom
    • Counting line drawn at exactly 80% of frame height
    """
    h, w = img.shape[:2]

    # ── Panel dimensions ──────────────────────────────────────────────────────
    PAD_X   = 5
    PAD_Y   = 5
    PANEL_W = 190         # Slightly wider to fit extended layout
    ROW_H   = 24
    N_ROWS  = 6           # LIVE COUNTS + car + motorcycle + bus + truck + active
    PANEL_H = N_ROWS * ROW_H + 14

    x1 = PAD_X
    y1 = PAD_Y
    x2 = min(x1 + PANEL_W, w - 2)
    y2 = min(y1 + PANEL_H, h - 2)

    # Semi-transparent black background (~60% opacity)
    roi   = img[y1:y2, x1:x2]
    black = np.zeros_like(roi)
    cv2.addWeighted(black, 0.60, roi, 0.40, 0, roi)
    img[y1:y2, x1:x2] = roi

    FONT_SM    = cv2.FONT_HERSHEY_SIMPLEX
    FONT_DX    = cv2.FONT_HERSHEY_DUPLEX
    FONT_SCALE = 0.50
    THICK      = 1

    # ── Title ─────────────────────────────────────────────────────────────────
    ty = y1 + ROW_H - 2
    cv2.putText(img, "LIVE COUNTS",
                (x1 + 8, ty),
                FONT_DX, 0.52, (0, 255, 255), THICK, cv2.LINE_AA)

    # ── Vehicle count rows ────────────────────────────────────────────────────
    LABELS = [
        ("CAR",        "car"),
        ("MOTORCYCLE", "motorcycle"),
        ("BUS",        "bus"),
        ("TRUCK",      "truck"),
    ]
    ty += ROW_H
    for label, key in LABELS:
        val = counts.get(key, 0)
        cv2.putText(img, f"  {label}: {val}",
                    (x1 + 6, ty),
                    FONT_SM, FONT_SCALE, (255, 255, 255), THICK, cv2.LINE_AA)
        ty += ROW_H

    # ── ACTIVE NOW footer ─────────────────────────────────────────────────────
    cv2.putText(img, f"  ACTIVE NOW: {total_active}",
                (x1 + 6, ty),
                FONT_SM, FONT_SCALE, (180, 180, 180), THICK, cv2.LINE_AA)

    # ── Counting line at exactly 50% frame height ──────────────────────────────
    # Must match the COUNT_LINE_Y used in run_accident_system.py (both use 0.50 * fh)
    line_y = int(h * 0.50)
    cv2.line(img, (0, line_y), (w, line_y), (0, 0, 255), 2)
    cv2.putText(img, "COUNTING LINE",
                (8, line_y - 7),
                FONT_SM, 0.47, (0, 0, 255), 1, cv2.LINE_AA)


def draw_accident_banner(frame, accident_type, frame_idx):
    """
    Red accident alert banner at top of frame.
    Semi-transparent dark-red fill + white border + white text.
    """
    h, w  = frame.shape[:2]
    BAN_H = 60

    roi    = frame[0:BAN_H, :]
    red    = np.zeros_like(roi)
    red[:] = (0, 0, 160)
    cv2.addWeighted(red, 0.78, roi, 0.22, 0, roi)
    frame[0:BAN_H, :] = roi

    cv2.rectangle(frame, (2, 2), (w - 2, BAN_H - 2), (255, 255, 255), 2)

    text = f"  ACCIDENT DETECTED  \u2014  {accident_type}"
    cv2.putText(frame, text,
                (20, 42),
                cv2.FONT_HERSHEY_DUPLEX, 0.95,
                (255, 255, 255), 2, cv2.LINE_AA)
