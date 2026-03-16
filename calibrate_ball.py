"""
Ball-Based Calibration for Biomechanics Task 1
================================================
Uses the known FIFA soccer ball diameter (22 cm) as the calibration reference.

Strategy:
  1. Scan through video frames and auto-detect the soccer ball using:
       a) ROI restriction  → only search the LOWER half of the frame
          (ball is on the ground, athlete's body is in upper half)
       b) Green-grass subtraction → mask green pixels to isolate ball
       c) HSV masking (white/pink) + Hough circle detection
  2. If auto-detection finds the ball, compute pixel_per_meter from
     its diameter in pixels vs the real-world 22 cm.
  3. Using the same scale, compute the person's actual height from the
     Sports2D TRC skeleton data.
  4. Compare with the manually input 1.65 m — report the calibration error.
  5. Write corrected pixel_per_meter and person height to a JSON file
     so analysis.py can use it.

FIFA Size-5 soccer ball:
  Circumference: 68–70 cm  →  Diameter: 21.6–22.3 cm  →  We use 22.0 cm

Video-specific notes (zz.mp4, 1920×1080):
  - Ball is a white/pink soccer ball on green turf
  - Ball is in the LOWER portion of frame (y > 55% of height)
  - Ball should be 80–130 px in diameter at this camera distance/angle
  - The athlete wears a yellow shirt and dark shorts — exclude upper body
"""

import cv2
import numpy as np
import json
import glob
from pathlib import Path
import pandas as pd

# ── Constants ─────────────────────────────────────────────────────────────
BALL_DIAMETER_M  = 0.220       # FIFA Size-5 soccer ball, 22 cm
BALL_DIAMETER_CM = 22.0

VIDEO_PATH  = "zz.mp4"
RESULTS_DIR = Path("results")
TRC_PATTERN = str(RESULTS_DIR / "**" / "*_m_*.trc")
CALIB_OUT   = RESULTS_DIR / "ball_calibration.json"

# Original Sports2D calibration (manual input, for comparison)
ORIGINAL_PERSON_HEIGHT_M  = 1.65
ORIGINAL_PERSON_HEIGHT_PX = 771.24
ORIGINAL_PPM = ORIGINAL_PERSON_HEIGHT_PX / ORIGINAL_PERSON_HEIGHT_M  # px/m


# ── Helper: load TRC file ─────────────────────────────────────────────────
def load_trc():
    files = sorted(glob.glob(TRC_PATTERN, recursive=True))
    if not files:
        print("  [!] No TRC file found.")
        return None
    path = files[0]
    print(f"  TRC file : {path}")
    with open(path, "r") as f:
        lines = f.readlines()
    header_idx = 0
    for i, line in enumerate(lines):
        if line.strip().startswith("Frame") or line.strip().startswith("Time"):
            header_idx = i
            break
    data_lines = lines[header_idx + 2:]
    rows = []
    for line in data_lines:
        parts = line.strip().split("\t")
        if parts and parts[0]:
            try:
                rows.append([float(x) if x else np.nan for x in parts])
            except ValueError:
                continue
    if not rows:
        return None
    df = pd.DataFrame(rows)
    df.columns = range(len(df.columns))
    return df


# ── Helper: compute skeleton height from TRC ──────────────────────────────
def compute_skeleton_height_m(trc_df, ppm_override=None):
    """
    Estimate person height from TRC markers (in meters if trc is _m_, else px).
    Uses: Head (marker 14) top to Heel (marker 6 or 12) bottom.
    HALPE_26: Head=14, RHeel=6, LHeel=12
    """
    if trc_df is None:
        return None, None

    def get_xy(m_idx):
        xi = 2 + m_idx * 3
        yi = 3 + m_idx * 3
        if yi < len(trc_df.columns):
            return trc_df[xi].values, trc_df[yi].values
        return None, None

    head_x, head_y = get_xy(14)   # Head
    rheel_x, rheel_y = get_xy(6)  # RHeel
    lheel_x, lheel_y = get_xy(12) # LHeel

    if head_y is None or rheel_y is None:
        return None, None

    # Use median values to reduce noise
    head_y_med  = np.nanmedian(head_y)
    rheel_y_med = np.nanmedian(rheel_y)
    lheel_y_med = np.nanmedian(lheel_y) if lheel_y is not None else rheel_y_med
    heel_y_med  = (rheel_y_med + lheel_y_med) / 2

    # In the TRC (meters), Y increases upward typically.
    # Height = |head_y - heel_y|
    height_m = abs(head_y_med - heel_y_med)
    return height_m, (head_y_med, heel_y_med)


# ── Core: Auto-detect ball in video ──────────────────────────────────────
def detect_ball_in_video(video_path, max_frames=41):
    """
    Scan all frames, detect the soccer ball using:
      1. ROI = lower 45% of frame  (ball is on the ground)
      2. Green-grass background subtraction  (remove turf, keep ball)
      3. White/pink HSV mask
      4. Hough circle detection with radius 40–65 px
         (FIFA ball ~22cm, camera at ~10m → ≈100px diameter expected)

    Returns (best_detection_dict, all_detections_list) or None.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  [!] Cannot open video: {video_path}")
        return None

    fps        = cap.get(cv2.CAP_PROP_FPS)
    total_frm  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W          = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H          = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"  Video: {W}×{H} @ {fps:.1f} FPS, {total_frm} frames")

    # ROI: only search the LOWER 45% of the frame
    # Ball is on the grass; athlete's body occupies the upper portion.
    roi_y_start = int(H * 0.55)   # ~594 px from top in 1080p
    roi_y_end   = H               # bottom of frame

    # Expected ball radius range at ~10 m camera distance in 1080p:
    # FIFA Ø=22cm, focal ≈4674px (from calib.toml)
    # r_px ≈ focal * (D/2) / dist = 4674 * 0.11 / 10 ≈ 51 px
    MIN_RADIUS = 35   # allow some slack (closer frames)
    MAX_RADIUS = 75

    detections = []

    for frame_idx in range(min(max_frames, total_frm)):
        ret, frame = cap.read()
        if not ret:
            break

        # ── Crop to ROI ──────────────────────────────────────────────────
        roi = frame[roi_y_start:roi_y_end, :]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        # ── Remove green grass ───────────────────────────────────────────
        # Grass is bright green → H: 35–90, S: 40–255, V: 50–255
        grass_lower = np.array([35,  40,  50], dtype=np.uint8)
        grass_upper = np.array([90, 255, 255], dtype=np.uint8)
        mask_grass  = cv2.inRange(hsv, grass_lower, grass_upper)
        mask_no_grass = cv2.bitwise_not(mask_grass)  # everything that is NOT grass

        # ── White/pink ball mask ─────────────────────────────────────────
        # Pure white: low saturation, high value
        white_lower = np.array([0,   0, 160], dtype=np.uint8)
        white_upper = np.array([180, 80, 255], dtype=np.uint8)
        mask_white  = cv2.inRange(hsv, white_lower, white_upper)

        # Pink/light-red markings on the ball
        pink_lower = np.array([160,  20, 120], dtype=np.uint8)
        pink_upper = np.array([180, 180, 255], dtype=np.uint8)
        mask_pink  = cv2.inRange(hsv, pink_lower, pink_upper)

        ball_mask = cv2.bitwise_or(mask_white, mask_pink)
        ball_mask = cv2.bitwise_and(ball_mask, mask_no_grass)  # remove grass hits

        # Morphological cleanup
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        ball_mask = cv2.morphologyEx(ball_mask, cv2.MORPH_OPEN,  kernel)
        ball_mask = cv2.morphologyEx(ball_mask, cv2.MORPH_CLOSE, kernel)

        # ── Gray image for Hough ─────────────────────────────────────────
        # Run Hough on the grayscale ROI with mask applied
        roi_gray   = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        roi_masked = cv2.bitwise_and(roi_gray, roi_gray, mask=ball_mask)
        blurred    = cv2.GaussianBlur(roi_masked, (9, 9), 2)

        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1.0,
            minDist=80,
            param1=60,
            param2=20,      # lower threshold → more detections (we filter below)
            minRadius=MIN_RADIUS,
            maxRadius=MAX_RADIUS,
        )

        if circles is not None:
            circles = np.round(circles[0, :]).astype(int)
            for (cx, cy_roi, r) in circles:
                cy_full = cy_roi + roi_y_start   # convert back to full-frame coords

                # ── Quality score: % of bright (ball-mask) pixels in circle ──
                y1 = max(0, cy_roi - r);  y2 = min(roi.shape[0], cy_roi + r)
                x1 = max(0, cx    - r);  x2 = min(W, cx    + r)
                roi_patch = ball_mask[y1:y2, x1:x2]
                if roi_patch.size == 0:
                    continue
                fill_ratio = float(np.sum(roi_patch > 0)) / roi_patch.size

                # Require at least 25% bright pixels (real ball is mostly white)
                if fill_ratio < 0.25:
                    continue

                # Also check the circle doesn't overlap with athlete body
                # (body is generally in the upper portion — already excluded by ROI)
                detections.append({
                    "frame":       frame_idx,
                    "cx":          int(cx),
                    "cy":          int(cy_full),   # full-frame y
                    "cy_roi":      int(cy_roi),
                    "radius_px":   int(r),
                    "diameter_px": int(r * 2),
                    "fill_ratio":  fill_ratio,
                    "score":       fill_ratio * (1.0 / (1.0 + abs(r - 51))),
                    # score rewards fill AND radius close to the expected ~51px
                })

    cap.release()

    if not detections:
        print("  [!] No ball detected in lower ROI. Trying full-frame search...")
        return _fallback_detect(video_path, W, H, MIN_RADIUS, MAX_RADIUS)

    best = max(detections, key=lambda d: d["score"])
    return best, detections


def _fallback_detect(video_path, W, H, min_r, max_r):
    """Full-frame Hough with wider parameters as last resort."""
    cap = cv2.VideoCapture(video_path)
    detections = []
    total_frm = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for frame_idx in range(min(41, total_frm)):
        ret, frame = cap.read()
        if not ret:
            break
        gray    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (9, 9), 2)
        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1.2, minDist=60,
            param1=80, param2=28,
            minRadius=min_r, maxRadius=max_r,
        )
        if circles is not None:
            circles = np.round(circles[0, :]).astype(int)
            for (cx, cy, r) in circles:
                if cy < H * 0.40:   # ignore detections in top 40%
                    continue
                detections.append({
                    "frame": frame_idx, "cx": int(cx), "cy": int(cy),
                    "cy_roi": int(cy), "radius_px": int(r),
                    "diameter_px": int(r * 2), "fill_ratio": 0.3,
                    "score": 0.3 / (1.0 + abs(r - 51)),
                })
    cap.release()
    if not detections:
        return None
    best = max(detections, key=lambda d: d["score"])
    return best, detections


# ── Visualise: draw the detected ball ────────────────────────────────────
def save_ball_detection_frame(video_path, best, all_detections, out_path):
    cap = cv2.VideoCapture(video_path)
    target_frame = best["frame"]
    for _ in range(target_frame + 1):
        ret, frame = cap.read()
        if not ret:
            break
    cap.release()

    # Draw the best circle
    cx, cy, r = best["cx"], best["cy"], best["radius_px"]
    cv2.circle(frame, (cx, cy), r, (0, 255, 0), 3)          # green circle
    cv2.circle(frame, (cx, cy), 3,  (0, 0, 255), -1)        # red center dot

    # Annotation
    ppm = best["diameter_px"] / BALL_DIAMETER_M
    label = (f"Ball detected  d={best['diameter_px']}px  "
             f"=> {ppm:.1f} px/m")
    cv2.putText(frame, label, (cx - 120, cy - r - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 0), 2)

    # Scale bar
    bar_len_px = int(ppm * 0.5)   # 0.5 m bar
    cv2.line(frame, (50, frame.shape[0]-60),
             (50 + bar_len_px, frame.shape[0]-60), (255, 255, 0), 4)
    cv2.putText(frame, "0.5 m", (50, frame.shape[0]-35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

    cv2.imwrite(str(out_path), frame)
    print(f"  Saved annotated frame: {out_path}")


# ── Main ──────────────────────────────────────────────────────────────────
def main():
    print("=" * 65)
    print("  Ball-Based Calibration  (FIFA soccer ball  Ø = 22 cm)")
    print("=" * 65)

    # ── Step 1: Detect ball ───────────────────────────────────────────────
    print(f"\n[1/4] Scanning video for soccer ball...")
    detection_result = detect_ball_in_video(VIDEO_PATH)

    ball_based_ppm   = None
    ball_detection   = None

    if detection_result is None:
        print("  [WARN] Ball not detected automatically.")
        print("         Falling back to original Sports2D calibration.")
        ball_based_ppm = ORIGINAL_PPM
        calibration_source = "Sports2D manual (fallback – ball not detected)"
    else:
        best, all_detections = detection_result
        ball_detection = best
        print(f"\n  ✓ Best detection → Frame {best['frame']},  "
              f"center=({best['cx']},{best['cy']}),  "
              f"diameter={best['diameter_px']} px,  "
              f"fill={best['fill_ratio']:.2%}")

        # pixels-per-meter from ball
        ball_based_ppm     = best["diameter_px"] / BALL_DIAMETER_M
        calibration_source = f"Ball auto-detection (frame {best['frame']})"
        print(f"  Ball-based scale : {ball_based_ppm:.2f} px/m")
        print(f"  Original scale   : {ORIGINAL_PPM:.2f} px/m  (Sports2D manual)")
        scale_error = 100 * abs(ball_based_ppm - ORIGINAL_PPM) / ORIGINAL_PPM
        print(f"  Scale difference : {scale_error:.2f}%")

        # Save annotated frame
        vis_out = RESULTS_DIR / "ball_detection_frame.png"
        save_ball_detection_frame(VIDEO_PATH, best, all_detections, vis_out)

    # ── Step 2: Compute skeleton height using ball scale ──────────────────
    print(f"\n[2/4] Computing person height from TRC skeleton data...")
    trc_df = load_trc()
    if trc_df is not None:
        height_m, (head_y, heel_y) = compute_skeleton_height_m(trc_df)
        if height_m:
            print(f"  TRC skeleton height  : {height_m:.4f} m  "
                  f"(Head Y={head_y:.4f} m, Heel Y={heel_y:.4f} m)")
            height_error = 100 * abs(height_m - ORIGINAL_PERSON_HEIGHT_M) / ORIGINAL_PERSON_HEIGHT_M
            print(f"  Manual input height  : {ORIGINAL_PERSON_HEIGHT_M:.2f} m")
            print(f"  Height difference    : {height_error:.2f}%")

            # Cross-check: if ball detection succeeded, compute what the
            # TRC-derived skeleton height is in pixels using ball scale
            if ball_detection:
                skeleton_height_px_from_trc = height_m * ball_based_ppm
                print(f"\n  Cross-check:")
                print(f"    Ball-scale → skeleton should be "
                      f"{skeleton_height_px_from_trc:.1f} px tall")
                print(f"    Sports2D  → person was {ORIGINAL_PERSON_HEIGHT_PX:.1f} px tall")
                px_diff = abs(skeleton_height_px_from_trc - ORIGINAL_PERSON_HEIGHT_PX)
                print(f"    Pixel difference : {px_diff:.1f} px  "
                      f"({100*px_diff/ORIGINAL_PERSON_HEIGHT_PX:.1f}%)")
        else:
            print("  [!] Could not compute skeleton height from TRC.")
            height_m = ORIGINAL_PERSON_HEIGHT_M
    else:
        height_m = ORIGINAL_PERSON_HEIGHT_M

    # ── Step 3: Choose best calibration ───────────────────────────────────
    print(f"\n[3/4] Selecting best calibration...")

    # If ball was detected AND the scale difference is < 20%, use ball scale.
    # Otherwise use original.
    if ball_detection:
        scale_error = 100 * abs(ball_based_ppm - ORIGINAL_PPM) / ORIGINAL_PPM
        if scale_error < 20:
            chosen_ppm  = ball_based_ppm
            chosen_note = "Ball-based (within 20% of Sports2D estimate)"
        else:
            chosen_ppm  = ORIGINAL_PPM
            chosen_note = ("Sports2D manual (ball scale differs by "
                           f"{scale_error:.1f}% — may be misdetection)")
    else:
        chosen_ppm  = ORIGINAL_PPM
        chosen_note = "Sports2D manual (ball not detected)"

    # Infer person height from chosen ppm + original px height
    inferred_height = ORIGINAL_PERSON_HEIGHT_PX / chosen_ppm

    print(f"  Chosen scale     : {chosen_ppm:.2f} px/m  ({chosen_note})")
    print(f"  Inferred height  : {inferred_height:.4f} m")

    # ── Step 4: Save calibration JSON ────────────────────────────────────
    print(f"\n[4/4] Saving calibration results...")

    calib = {
        "calibration_method":       "Ball-based (FIFA soccer ball Ø = 22 cm)",
        "calibration_source":       calibration_source,
        "ball_diameter_m":          BALL_DIAMETER_M,
        "ball_diameter_cm":         BALL_DIAMETER_CM,
        "original_person_height_m": ORIGINAL_PERSON_HEIGHT_M,
        "original_person_height_px": ORIGINAL_PERSON_HEIGHT_PX,
        "original_ppm":             round(ORIGINAL_PPM, 4),
        "ball_based_ppm":           round(ball_based_ppm, 4) if ball_based_ppm else None,
        "chosen_ppm":               round(chosen_ppm, 4),
        "chosen_note":              chosen_note,
        "inferred_person_height_m": round(inferred_height, 4),
        "skeleton_height_m_from_trc": round(float(height_m), 4) if height_m else None,
        "ball_detection":           ball_detection,
    }

    if ball_detection:
        calib["scale_error_pct"] = round(
            100 * abs(ball_based_ppm - ORIGINAL_PPM) / ORIGINAL_PPM, 2)

    RESULTS_DIR.mkdir(exist_ok=True)
    with open(CALIB_OUT, "w") as f:
        json.dump(calib, f, indent=2)
    print(f"  Saved: {CALIB_OUT}")

    # ── Summary ───────────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  CALIBRATION SUMMARY")
    print("=" * 65)
    print(f"  Reference object  : FIFA soccer ball (Ø = {BALL_DIAMETER_CM} cm)")
    print(f"  Calibration used  : {chosen_note}")
    print(f"  Scale factor      : {chosen_ppm:.2f} pixels per meter")
    print(f"  Person height     : {inferred_height:.3f} m  "
          f"(was {ORIGINAL_PERSON_HEIGHT_M:.2f} m manually)")
    if ball_detection:
        print(f"  Ball diameter     : {ball_detection['diameter_px']} px  "
              f"→  {ball_detection['diameter_px']/chosen_ppm*100:.1f} cm "
              f"(expected {BALL_DIAMETER_CM} cm)")
    print("=" * 65)
    print("  Done!  Use results/ball_calibration.json in your analysis.")
    print("=" * 65)


if __name__ == "__main__":
    main()
