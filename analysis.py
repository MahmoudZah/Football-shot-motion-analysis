"""
Biomechanics Task 1 - Kinematic Motion Analysis
================================================
Reads Sports2D output (MOT + TRC) and produces:
  1. Linear Displacement vs Time          (with equation)
  2. Linear Velocity vs Time              (with equation)
  3. Linear Acceleration vs Time          (with equation)
  4. Angular Displacement vs Time         (with equation)
  5. Angular Velocity vs Time             (with equation)
  6. Angular Acceleration vs Time         (with equation)
  7. Segment Trajectory (Stick Figure)
  8. Motion Type Identification Report
  9. Quantitative Summary Report (CSV)
 10. Summary Dashboard
"""

import sys, os, json


import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path

# ── Paths ───────────────────────────────────────────────────
RESULTS_DIR  = Path("results")
PLOTS_DIR    = RESULTS_DIR / "kinematic_plots"
SUMMARY_DIR  = RESULTS_DIR / "summary_dashboard"
SCREENSHOT_DIR = RESULTS_DIR / "screenshots"

PLOTS_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)

COLORS = plt.cm.tab10.colors

# ── Ball Calibration ────────────────────────────────────────
def load_ball_calibration():
    """Load ball-based calibration if available, else return defaults."""
    calib_file = RESULTS_DIR / "ball_calibration.json"
    defaults = {"chosen_ppm": 467.42, "inferred_person_height_m": 1.65,
                "calibration_source": "Sports2D manual (default)"}
    if calib_file.exists():
        with open(calib_file) as f:
            data = json.load(f)
        print(f"  [Calib] Using: {data.get('calibration_source', 'unknown')}")
        print(f"  [Calib] Scale: {data['chosen_ppm']:.2f} px/m  "
              f"| Person height: {data['inferred_person_height_m']:.4f} m")
        return data
    print("  [Calib] ball_calibration.json not found — using Sports2D defaults.")
    return defaults

CALIB = load_ball_calibration()

# ── Mathematical Equations (LaTeX) ──────────────────────────
EQ_DISPLACEMENT = r"$\Delta \vec{r} = \vec{r}(t) - \vec{r}(t_0)$"
EQ_VELOCITY     = r"$\vec{v} = \frac{d\vec{r}}{dt} = \frac{\Delta \vec{r}}{\Delta t}$"
EQ_ACCELERATION = r"$\vec{a} = \frac{d\vec{v}}{dt} = \frac{\Delta \vec{v}}{\Delta t}$"
EQ_ANG_DISP     = r"$\Delta\theta = \theta(t) - \theta(t_0)$"
EQ_ANG_VEL      = r"$\omega = \frac{d\theta}{dt}$"
EQ_ANG_ACC      = r"$\alpha = \frac{d\omega}{dt} = \frac{d^2\theta}{dt^2}$"

# Marker names for HALPE_26
MARKER_NAMES = ["Hip", "RHip", "RKnee", "RAnkle", "RBigToe", "RSmallToe", "RHeel",
                "LHip", "LKnee", "LAnkle", "LBigToe", "LSmallToe", "LHeel",
                "Neck", "Head", "Nose",
                "RShoulder", "RElbow", "RWrist",
                "LShoulder", "LElbow", "LWrist"]

# ── Helpers ─────────────────────────────────────────────────
def smooth(data, window=5):
    if len(data) < window:
        return data
    return pd.Series(data).rolling(window, center=True, min_periods=1).mean().values

def deriv(values, times):
    return np.gradient(values, times)

def fix_angle_wrapping(vals):
    """Fix angle wrapping: normalize, ensure continuity, shift to reasonable range."""
    normed = ((vals + 180) % 360) - 180
    rads = np.deg2rad(normed)
    unwrapped = np.rad2deg(np.unwrap(rads))
    median_val = np.median(unwrapped)
    shift = -round(median_val / 360) * 360
    return unwrapped + shift

def find_files(pattern):
    return sorted(glob.glob(str(RESULTS_DIR / "**" / pattern), recursive=True))

def add_equation_box(ax, equation, loc="upper right"):
    """Add a styled equation text box on the plot."""
    positions = {
        "upper right": (0.98, 0.95, "right", "top"),
        "upper left":  (0.02, 0.95, "left",  "top"),
        "lower right": (0.98, 0.05, "right", "bottom"),
        "lower left":  (0.02, 0.05, "left",  "bottom"),
    }
    x, y, ha, va = positions.get(loc, positions["upper right"])
    ax.text(x, y, equation, transform=ax.transAxes,
            fontsize=11, ha=ha, va=va,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="lightyellow",
                      edgecolor="gray", alpha=0.9))


# ── Load MOT (angles) ──────────────────────────────────────
def load_angles():
    files = find_files("*_angles*.mot") or find_files("*_angles*.csv")
    if not files:
        print("  [!] No angle file found.")
        return None, None
    path = files[0]
    print(f"  Angle file: {path}")
    skip = 0
    with open(path, "r") as f:
        for i, line in enumerate(f):
            if line.strip().lower() == "endheader":
                skip = i + 1
                break
    df = pd.read_csv(path, skiprows=skip, sep="\t")
    df.columns = [c.strip() for c in df.columns]
    df = df.dropna(how="all")
    time_col = next((c for c in df.columns if c.lower() == "time"), df.columns[0])
    for col in df.columns:
        if col != time_col:
            df[col] = fix_angle_wrapping(df[col].values.astype(float))
    print("  [OK] Angle wrapping fixed.")
    return df, time_col


# ── Load TRC (positions) ───────────────────────────────────
def load_trc():
    files = find_files("*_m_*.trc") or find_files("*.trc")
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


# ═══════════════════════════════════════════════════════════
#  Sports2D Screenshot Extractor
# ═══════════════════════════════════════════════════════════
def extract_sports2d_screenshot():
    """Copy the best Sports2D skeleton overlay frame to screenshots/."""
    import shutil, glob as _glob
    img_dirs = sorted(_glob.glob(str(RESULTS_DIR / "**" / "*_img"), recursive=True))
    if not img_dirs:
        print("  [!] No Sports2D image folder found.")
        return None
    img_dir = Path(img_dirs[0])
    frames  = sorted(img_dir.glob("*.png"))
    if not frames:
        print("  [!] No frames in Sports2D image folder.")
        return None
    # Pick a mid-swing frame: ~60% through the video (kick contact)
    mid_idx = int(len(frames) * 0.60)
    src = frames[mid_idx]
    dst = SCREENSHOT_DIR / "fig01_sports2d_skeleton.png"
    shutil.copy(src, dst)
    print(f"  Screenshot: {dst.name}  (frame {mid_idx}/{len(frames)-1})")
    return dst


# ═══════════════════════════════════════════════════════════
#  PLOT 0: Position vs Time  (raw x, y — required by Task)
# ═══════════════════════════════════════════════════════════
def plot_position_vs_time(trc_df):
    """
    Plot raw x(t) and y(t) for key markers.
    This is DISTINCT from displacement: it shows the absolute coordinate
    trajectory, satisfying the 'Position vs Time' graph requirement.
    """
    if trc_df is None:
        return
    t = trc_df[1].values
    key_markers = [
        (0,  "Hip (center)"),
        (2,  "Right Knee"),
        (3,  "Right Ankle"),
        (9,  "Left Ankle"),
        (14, "Head"),
    ]

    fig, axes = plt.subplots(len(key_markers), 1,
                             figsize=(14, 3.2 * len(key_markers)), sharex=True)
    fig.suptitle("Position vs Time  [x(t) and y(t)]",
                 fontsize=16, fontweight="bold")

    EQ_POS = r"$\vec{r}(t) = x(t)\,\hat{i} + y(t)\,\hat{j}$"

    for k, (m_idx, m_name) in enumerate(key_markers):
        xi = 2 + m_idx * 3
        yi = 3 + m_idx * 3
        if yi >= len(trc_df.columns):
            continue
        x = trc_df[xi].values
        y = trc_df[yi].values

        axes[k].plot(t, x, color=COLORS[0], lw=1.8, label=f"x(t) — horizontal")
        axes[k].plot(t, y, color=COLORS[1], lw=1.8, label=f"y(t) — vertical")
        axes[k].set_ylabel("Position (m)", fontsize=9)
        axes[k].set_title(f"{m_name}", fontsize=10, fontweight="bold")
        axes[k].grid(True, alpha=0.3)
        axes[k].legend(fontsize=8, loc="upper left")

    add_equation_box(axes[0], EQ_POS, "upper right")
    axes[-1].set_xlabel("Time (s)", fontsize=10)
    plt.tight_layout()
    out = PLOTS_DIR / "00_position_vs_time.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")


# ═══════════════════════════════════════════════════════════
#  PLOT 1: Linear Displacement vs Time
# ═══════════════════════════════════════════════════════════
def plot_linear_displacement(trc_df):
    if trc_df is None:
        return
    t = trc_df[1].values
    key_markers = [(0, "Hip (center)"), (2, "RKnee"), (3, "RAnkle"), (9, "LAnkle")]

    fig, axes = plt.subplots(len(key_markers), 1, figsize=(14, 3.5 * len(key_markers)), sharex=True)
    fig.suptitle("Linear Displacement vs Time", fontsize=16, fontweight="bold")

    for k, (m_idx, m_name) in enumerate(key_markers):
        xi = 2 + m_idx * 3
        yi = 3 + m_idx * 3
        if yi >= len(trc_df.columns):
            continue
        x = trc_df[xi].values
        y = trc_df[yi].values
        dx = x - x[0]
        dy = y - y[0]
        disp = np.sqrt(dx**2 + dy**2)

        axes[k].plot(t, dx, color=COLORS[0], lw=1.5, label=f"{m_name} - Horizontal ($\\Delta x$)")
        axes[k].plot(t, dy, color=COLORS[1], lw=1.5, label=f"{m_name} - Vertical ($\\Delta y$)")
        axes[k].plot(t, disp, color=COLORS[2], lw=1.5, ls="--", label=f"{m_name} - Resultant ($|\\Delta r|$)")
        axes[k].set_ylabel("Displacement (m)", fontsize=9)
        axes[k].set_title(f"{m_name}", fontsize=10)
        axes[k].grid(True, alpha=0.3)
        axes[k].axhline(0, color="k", lw=0.8, ls="--")
        axes[k].legend(fontsize=8, loc="upper left")

    # Add equation on last subplot
    add_equation_box(axes[0], EQ_DISPLACEMENT, "upper right")

    axes[-1].set_xlabel("Time (s)", fontsize=10)
    plt.tight_layout()
    out = PLOTS_DIR / "01_linear_displacement.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")


# ═══════════════════════════════════════════════════════════
#  PLOT 2: Linear Velocity vs Time
# ═══════════════════════════════════════════════════════════
def plot_linear_velocity(trc_df):
    if trc_df is None:
        return
    t = trc_df[1].values
    key_markers = [(0, "Hip (center)"), (2, "RKnee"), (3, "RAnkle"), (9, "LAnkle")]

    fig, axes = plt.subplots(len(key_markers), 1, figsize=(14, 3.5 * len(key_markers)), sharex=True)
    fig.suptitle("Linear Velocity vs Time", fontsize=16, fontweight="bold")

    for k, (m_idx, m_name) in enumerate(key_markers):
        xi = 2 + m_idx * 3
        yi = 3 + m_idx * 3
        if yi >= len(trc_df.columns):
            continue
        vx = deriv(smooth(trc_df[xi].values), t)
        vy = deriv(smooth(trc_df[yi].values), t)
        v_mag = np.sqrt(vx**2 + vy**2)

        axes[k].plot(t, vx, color=COLORS[0], lw=1.5, label=f"$v_x$")
        axes[k].plot(t, vy, color=COLORS[1], lw=1.5, label=f"$v_y$")
        axes[k].plot(t, v_mag, color=COLORS[3], lw=1.5, ls="--", label=f"$|v|$")
        axes[k].set_ylabel("Velocity (m/s)", fontsize=9)
        axes[k].set_title(f"{m_name}", fontsize=10)
        axes[k].grid(True, alpha=0.3)
        axes[k].axhline(0, color="k", lw=0.8, ls="--")
        axes[k].legend(fontsize=8, loc="upper left")

    add_equation_box(axes[0], EQ_VELOCITY, "upper right")

    axes[-1].set_xlabel("Time (s)", fontsize=10)
    plt.tight_layout()
    out = PLOTS_DIR / "02_linear_velocity.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")


# ═══════════════════════════════════════════════════════════
#  PLOT 3: Linear Acceleration vs Time
# ═══════════════════════════════════════════════════════════
def plot_linear_acceleration(trc_df):
    if trc_df is None:
        return
    t = trc_df[1].values
    key_markers = [(0, "Hip (center)"), (2, "RKnee"), (3, "RAnkle"), (9, "LAnkle")]

    fig, axes = plt.subplots(len(key_markers), 1, figsize=(14, 3.5 * len(key_markers)), sharex=True)
    fig.suptitle("Linear Acceleration vs Time", fontsize=16, fontweight="bold")

    for k, (m_idx, m_name) in enumerate(key_markers):
        xi = 2 + m_idx * 3
        yi = 3 + m_idx * 3
        if yi >= len(trc_df.columns):
            continue
        vx = deriv(smooth(trc_df[xi].values), t)
        vy = deriv(smooth(trc_df[yi].values), t)
        ax_ = deriv(smooth(vx), t)
        ay_ = deriv(smooth(vy), t)
        a_mag = np.sqrt(ax_**2 + ay_**2)

        axes[k].plot(t, ax_, color=COLORS[0], lw=1.5, label=f"$a_x$")
        axes[k].plot(t, ay_, color=COLORS[1], lw=1.5, label=f"$a_y$")
        axes[k].plot(t, a_mag, color=COLORS[3], lw=1.5, ls="--", label=f"$|a|$")
        axes[k].set_ylabel("Acceleration (m/s²)", fontsize=9)
        axes[k].set_title(f"{m_name}", fontsize=10)
        axes[k].grid(True, alpha=0.3)
        axes[k].axhline(0, color="k", lw=0.8, ls="--")
        axes[k].legend(fontsize=8, loc="upper left")

    add_equation_box(axes[0], EQ_ACCELERATION, "upper right")

    axes[-1].set_xlabel("Time (s)", fontsize=10)
    plt.tight_layout()
    out = PLOTS_DIR / "03_linear_acceleration.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")


# ═══════════════════════════════════════════════════════════
#  PLOT 4: Angular Displacement vs Time
# ═══════════════════════════════════════════════════════════
def plot_angular_displacement(df, time_col):
    if df is None:
        return
    angle_cols = [c for c in df.columns if c != time_col]
    t = df[time_col].values.astype(float)

    PRIORITY = ["Right knee", "Left knee", "Right hip", "Left hip",
                "Right ankle", "Left ankle", "Right shoulder", "Left shoulder"]
    shown = [c for p in PRIORITY for c in angle_cols if p.lower() in c.lower()]
    shown = list(dict.fromkeys(shown))[:8] or angle_cols[:8]

    ncols = 2
    nrows = (len(shown) + 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 3.5 * nrows), sharex=True)
    axes = np.array(axes).flatten()
    fig.suptitle("Angular Displacement vs Time", fontsize=16, fontweight="bold")

    for ax, col, color in zip(axes, shown, COLORS):
        theta = df[col].values.astype(float)
        d_theta = theta - theta[0]  # displacement from initial
        ax.plot(t, d_theta, color=color, lw=1.5, label=col)
        ax.set_ylabel(r"$\Delta\theta$ (deg)", fontsize=9)
        ax.set_title(col, fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.axhline(0, color="k", lw=0.8, ls="--")
        ax.legend(fontsize=8)

    add_equation_box(axes[0], EQ_ANG_DISP, "upper right")

    for ax in axes[len(shown):]:
        ax.set_visible(False)
    axes[-1].set_xlabel("Time (s)", fontsize=10)
    plt.tight_layout()
    out = PLOTS_DIR / "04_angular_displacement.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")


# ═══════════════════════════════════════════════════════════
#  PLOT 5: Angular Velocity vs Time
# ═══════════════════════════════════════════════════════════
def plot_angular_velocity(df, time_col):
    if df is None:
        return
    angle_cols = [c for c in df.columns if c != time_col]
    PRIORITY = ["Right knee", "Right hip", "Trunk", "Right ankle",
                "Left knee", "Left hip", "Left ankle", "Right shoulder"]
    shown = [c for p in PRIORITY for c in angle_cols if p.lower() in c.lower()]
    shown = list(dict.fromkeys(shown))[:8] or angle_cols[:8]

    t = df[time_col].values.astype(float)
    ncols = 2
    nrows = (len(shown) + 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 3.5 * nrows), sharex=True)
    axes = np.array(axes).flatten()
    fig.suptitle("Angular Velocity vs Time", fontsize=16, fontweight="bold")

    for ax, col, color in zip(axes, shown, COLORS):
        theta = df[col].values.astype(float)
        omega = deriv(smooth(theta), t)
        ax.plot(t, omega, color=color, lw=1.5, label=col)
        ax.set_ylabel(r"$\omega$ (deg/s)", fontsize=9)
        ax.set_title(col, fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.axhline(0, color="k", lw=0.8, ls="--")
        ax.legend(fontsize=8)

    add_equation_box(axes[0], EQ_ANG_VEL, "upper right")

    for ax in axes[len(shown):]:
        ax.set_visible(False)
    axes[-1].set_xlabel("Time (s)", fontsize=10)
    plt.tight_layout()
    out = PLOTS_DIR / "05_angular_velocity.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")


# ═══════════════════════════════════════════════════════════
#  PLOT 6: Angular Acceleration vs Time
# ═══════════════════════════════════════════════════════════
def plot_angular_acceleration(df, time_col):
    if df is None:
        return
    angle_cols = [c for c in df.columns if c != time_col]
    PRIORITY = ["Right knee", "Right hip", "Trunk", "Right ankle",
                "Left knee", "Left hip", "Left ankle", "Right shoulder"]
    shown = [c for p in PRIORITY for c in angle_cols if p.lower() in c.lower()]
    shown = list(dict.fromkeys(shown))[:8] or angle_cols[:8]

    t = df[time_col].values.astype(float)
    ncols = 2
    nrows = (len(shown) + 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 3.5 * nrows), sharex=True)
    axes = np.array(axes).flatten()
    fig.suptitle("Angular Acceleration vs Time", fontsize=16, fontweight="bold")

    for ax, col, color in zip(axes, shown, COLORS):
        theta = df[col].values.astype(float)
        omega = deriv(smooth(theta), t)
        alpha = deriv(smooth(omega), t)
        ax.plot(t, alpha, color=color, lw=1.5, label=col)
        ax.set_ylabel(r"$\alpha$ (deg/s²)", fontsize=9)
        ax.set_title(col, fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.axhline(0, color="k", lw=0.8, ls="--")
        ax.legend(fontsize=8)

    add_equation_box(axes[0], EQ_ANG_ACC, "upper right")

    for ax in axes[len(shown):]:
        ax.set_visible(False)
    axes[-1].set_xlabel("Time (s)", fontsize=10)
    plt.tight_layout()
    out = PLOTS_DIR / "06_angular_acceleration.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")


# ═══════════════════════════════════════════════════════════
#  PLOT 7: Segment Trajectory (Stick Figure)
# ═══════════════════════════════════════════════════════════
def plot_segment_trajectory(trc_df):
    if trc_df is None:
        return

    BONES = [
        (0, 1), (0, 7), (0, 13),
        (1, 2), (2, 3), (3, 4), (3, 6),
        (7, 8), (8, 9), (9, 10), (9, 12),
        (13, 14), (13, 16), (13, 19),
        (16, 17), (17, 18),
        (19, 20), (20, 21),
    ]
    RIGHT_MARKERS = {1, 2, 3, 4, 5, 6, 16, 17, 18}
    LEFT_MARKERS  = {7, 8, 9, 10, 11, 12, 19, 20, 21}

    n_frames = len(trc_df)
    n_markers = 22
    xs = np.zeros((n_frames, n_markers))
    ys = np.zeros((n_frames, n_markers))
    for m in range(n_markers):
        col_x = 2 + m * 3
        col_y = 3 + m * 3
        if col_x < len(trc_df.columns) and col_y < len(trc_df.columns):
            xs[:, m] = trc_df[col_x].values
            ys[:, m] = trc_df[col_y].values

    fig, ax = plt.subplots(figsize=(18, 8))
    fig.suptitle("Segment Trajectory (Stick Figure Motion Trail)",
                 fontsize=16, fontweight="bold")

    for idx in range(n_frames):
        progress = idx / max(n_frames - 1, 1)
        alpha = 0.15 + 0.85 * progress
        for (a, b) in BONES:
            ax.plot([xs[idx, a], xs[idx, b]], [ys[idx, a], ys[idx, b]],
                    color="#333333", lw=1.2, alpha=alpha * 0.7, zorder=1)
        for m in range(n_markers):
            if m in RIGHT_MARKERS:
                color = "#E74C3C"
            elif m in LEFT_MARKERS:
                color = "#3498DB"
            else:
                color = "#2C3E50"
            ax.plot(xs[idx, m], ys[idx, m], 'o', color=color,
                    markersize=5, alpha=alpha, zorder=2)

    for m, label, color, ls in [(0, "Hip (center)", "#2C3E50", "--"),
                                 (14, "Head", "#8E44AD", ":"),
                                 (3, "R Ankle", "#E74C3C", "-."),
                                 (9, "L Ankle", "#3498DB", "-.")]:
        ax.plot(xs[:, m], ys[:, m], color=color, ls=ls, lw=1.2,
                alpha=0.4, label=label, zorder=0)

    ax.set_xlabel("Horizontal Position (meters)", fontsize=12)
    ax.set_ylabel("Vertical Position (meters)", fontsize=12)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9, loc="upper left")
    plt.tight_layout()
    out = PLOTS_DIR / "07_segment_trajectory.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")


# ═══════════════════════════════════════════════════════════
#  PLOT 8: Motion Type Identification
# ═══════════════════════════════════════════════════════════
def identify_motion_types(trc_df, angle_df, time_col):
    """Analyze and classify the types of motion present in the data."""
    results = {}

    if trc_df is not None:
        t = trc_df[1].values

        # Analyze Hip (center of mass proxy)
        hip_x = smooth(trc_df[2].values)
        hip_y = smooth(trc_df[3].values)
        vx = deriv(hip_x, t)
        vy = deriv(hip_y, t)
        ax_ = deriv(smooth(vx), t)
        ay_ = deriv(smooth(vy), t)

        # Check for linear motion: predominantly 1D displacement
        dx_total = abs(hip_x[-1] - hip_x[0])
        dy_total = abs(hip_y[-1] - hip_y[0])
        ratio = dx_total / max(dy_total, 0.001)

        if ratio > 5:
            linear_type = "Rectilinear (predominantly horizontal)"
        elif ratio < 0.2:
            linear_type = "Rectilinear (predominantly vertical)"
        else:
            linear_type = "Curvilinear (both X and Y change significantly)"

        results["Linear Motion"] = {
            "type": linear_type,
            "dx_total": dx_total,
            "dy_total": dy_total,
            "avg_speed": float(np.mean(np.sqrt(vx**2 + vy**2))),
            "max_speed": float(np.max(np.sqrt(vx**2 + vy**2))),
        }

        # Check for circular motion: analyze ankle trajectory curvature
        ankle_x = smooth(trc_df[2 + 3*3].values)  # RAnkle X
        ankle_y = smooth(trc_df[3 + 3*3].values)  # RAnkle Y
        # Curvature: kappa = |x'y'' - y'x''| / (x'^2 + y'^2)^(3/2)
        ankle_vx = deriv(ankle_x, t)
        ankle_vy = deriv(ankle_y, t)
        ankle_ax = deriv(ankle_vx, t)
        ankle_ay = deriv(ankle_vy, t)
        speed_sq = ankle_vx**2 + ankle_vy**2
        curvature = np.abs(ankle_vx * ankle_ay - ankle_vy * ankle_ax) / np.maximum(speed_sq**1.5, 1e-6)
        avg_curvature = float(np.mean(curvature[2:-2]))  # skip edges

        if avg_curvature > 2.0:
            circ_type = "High curvature - approaching circular motion"
        elif avg_curvature > 0.5:
            circ_type = "Moderate curvature - curvilinear path"
        else:
            circ_type = "Low curvature - approximately linear path"

        results["Circular/Curvilinear Motion"] = {
            "type": circ_type,
            "ankle_avg_curvature": avg_curvature,
        }

    if angle_df is not None:
        t_ang = angle_df[time_col].values.astype(float)
        angle_cols = [c for c in angle_df.columns if c != time_col]

        # Angular motion: check if angles change significantly
        angular_ranges = {}
        for col in angle_cols[:10]:
            vals = angle_df[col].values.astype(float)
            rng = vals.max() - vals.min()
            angular_ranges[col] = rng

        max_range_joint = max(angular_ranges, key=angular_ranges.get)
        max_range_val = angular_ranges[max_range_joint]

        if max_range_val > 90:
            ang_type = "Large angular motion (range > 90°)"
        elif max_range_val > 30:
            ang_type = "Moderate angular motion (range 30°-90°)"
        else:
            ang_type = "Small angular motion (range < 30°)"

        results["Angular Motion"] = {
            "type": ang_type,
            "max_range_joint": max_range_joint,
            "max_range_deg": float(max_range_val),
            "all_ranges": angular_ranges,
        }

        # Rotational motion: check for continuous rotation
        rotation_detected = False
        for col in angle_cols[:10]:
            vals = angle_df[col].values.astype(float)
            if vals[-1] - vals[0] > 180:
                rotation_detected = True
                break

        if rotation_detected:
            rot_type = "Full rotation detected (angle change > 180°)"
        else:
            rot_type = "Oscillatory motion (no full rotation)"

        results["Rotational Motion"] = {
            "type": rot_type,
        }

    # Combined motion assessment
    has_linear = "Linear Motion" in results
    has_angular = "Angular Motion" in results
    if has_linear and has_angular:
        results["Combined (General Plane) Motion"] = {
            "type": "Combined linear + angular motion detected (general plane motion)",
            "description": "The body exhibits both translational motion (center of mass moving) "
                           "and rotational motion (joints changing angles simultaneously)."
        }

    return results


def plot_motion_type_report(trc_df, angle_df, time_col):
    """Generate a visual motion type identification report."""
    results = identify_motion_types(trc_df, angle_df, time_col)

    fig = plt.figure(figsize=(16, 12))
    fig.suptitle("Motion Type Identification Report",
                 fontsize=18, fontweight="bold", y=0.98)

    # Create a text-based report on the figure
    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.4, wspace=0.3)

    # Panel 1: Linear Motion Path (X vs Y)
    ax1 = fig.add_subplot(gs[0, 0])
    if trc_df is not None:
        hip_x = trc_df[2].values
        hip_y = trc_df[3].values
        scatter = ax1.scatter(hip_x, hip_y, c=range(len(hip_x)),
                              cmap='viridis', s=20, zorder=2)
        ax1.plot(hip_x, hip_y, 'k-', alpha=0.3, lw=1, zorder=1)
        ax1.plot(hip_x[0], hip_y[0], 'go', markersize=10, label="Start", zorder=3)
        ax1.plot(hip_x[-1], hip_y[-1], 'r^', markersize=10, label="End", zorder=3)
        ax1.set_xlabel("X (m)")
        ax1.set_ylabel("Y (m)")
        ax1.set_aspect("equal")
        ax1.legend(fontsize=8)
        ax1.grid(True, alpha=0.3)
    info = results.get("Linear Motion", {})
    ax1.set_title(f"Linear Motion: {info.get('type', 'N/A')}", fontsize=9, fontweight="bold")

    # Panel 2: Ankle trajectory (curvature analysis)
    ax2 = fig.add_subplot(gs[0, 1])
    if trc_df is not None:
        ankle_x = trc_df[2 + 3*3].values
        ankle_y = trc_df[3 + 3*3].values
        scatter2 = ax2.scatter(ankle_x, ankle_y, c=range(len(ankle_x)),
                               cmap='coolwarm', s=20, zorder=2)
        ax2.plot(ankle_x, ankle_y, 'k-', alpha=0.3, lw=1, zorder=1)
        ax2.plot(ankle_x[0], ankle_y[0], 'go', markersize=10, label="Start", zorder=3)
        ax2.plot(ankle_x[-1], ankle_y[-1], 'r^', markersize=10, label="End", zorder=3)
        ax2.set_xlabel("X (m)")
        ax2.set_ylabel("Y (m)")
        ax2.set_aspect("equal")
        ax2.legend(fontsize=8)
        ax2.grid(True, alpha=0.3)
    info = results.get("Circular/Curvilinear Motion", {})
    ax2.set_title(f"Circular/Curvilinear: {info.get('type', 'N/A')}", fontsize=9, fontweight="bold")

    # Panel 3: Angular ranges bar chart
    ax3 = fig.add_subplot(gs[1, 0])
    if "Angular Motion" in results:
        ranges = results["Angular Motion"]["all_ranges"]
        joints = list(ranges.keys())
        values = list(ranges.values())
        colors_bar = [COLORS[i % len(COLORS)] for i in range(len(joints))]
        bars = ax3.barh(joints, values, color=colors_bar, alpha=0.8)
        ax3.set_xlabel("Range of Motion (deg)")
        ax3.grid(True, alpha=0.3, axis='x')
        for bar, val in zip(bars, values):
            ax3.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
                     f"{val:.1f}°", va='center', fontsize=8)
    info = results.get("Angular Motion", {})
    ax3.set_title(f"Angular Motion: {info.get('type', 'N/A')}", fontsize=9, fontweight="bold")

    # Panel 4: Speed profile
    ax4 = fig.add_subplot(gs[1, 1])
    if trc_df is not None:
        t = trc_df[1].values
        vx = deriv(smooth(trc_df[2].values), t)
        vy = deriv(smooth(trc_df[3].values), t)
        speed = np.sqrt(vx**2 + vy**2)
        ax4.fill_between(t, 0, speed, alpha=0.3, color=COLORS[2])
        ax4.plot(t, speed, color=COLORS[2], lw=2)
        ax4.set_xlabel("Time (s)")
        ax4.set_ylabel("Speed (m/s)")
        ax4.grid(True, alpha=0.3)
        ax4.axhline(np.mean(speed), color='red', ls='--', lw=1, label=f"Avg: {np.mean(speed):.2f} m/s")
        ax4.legend(fontsize=8)
    ax4.set_title("Speed Profile (Hip Center)", fontsize=9, fontweight="bold")

    # Panel 5-6: Summary text report
    ax5 = fig.add_subplot(gs[2, :])
    ax5.axis("off")
    summary_lines = [
        "═══════════════════════════════════════════════════════════════════",
        "                    MOTION TYPE CLASSIFICATION SUMMARY",
        "═══════════════════════════════════════════════════════════════════",
    ]
    for key, val in results.items():
        summary_lines.append(f"")
        summary_lines.append(f"  ● {key}:")
        summary_lines.append(f"       → {val.get('type', val.get('description', 'N/A'))}")

    summary_text = "\n".join(summary_lines)
    ax5.text(0.05, 0.95, summary_text, transform=ax5.transAxes,
             fontsize=10, fontfamily="monospace", va="top",
             bbox=dict(boxstyle="round,pad=0.5", facecolor="#f0f0f0",
                       edgecolor="#333333", alpha=0.9))

    plt.tight_layout()
    out = PLOTS_DIR / "08_motion_type_identification.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")

    return results


# ═══════════════════════════════════════════════════════════
#  Summary Dashboard
# ═══════════════════════════════════════════════════════════
def plot_dashboard(df, time_col, trc_df):
    angle_cols = [c for c in df.columns if c != time_col] if df is not None else []
    t_ang = df[time_col].values.astype(float) if df is not None else None

    fig = plt.figure(figsize=(16, 10))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)
    fig.suptitle("Biomechanics Task 1 - Kinematic Summary Dashboard",
                 fontsize=14, fontweight="bold")

    ax_a = fig.add_subplot(gs[0, 0])
    if angle_cols:
        pri = ["Right knee", "Right hip", "Trunk"]
        cols = [c for p in pri for c in angle_cols if p.lower() in c.lower()]
        cols = list(dict.fromkeys(cols))[:3] or angle_cols[:3]
        for i, col in enumerate(cols):
            ax_a.plot(t_ang, df[col].values, lw=1.5, color=COLORS[i], label=col)
        ax_a.set_xlabel("Time (s)"); ax_a.set_ylabel("Angle (deg)")
        ax_a.set_title("A - Joint Angles vs Time"); ax_a.legend(fontsize=8); ax_a.grid(alpha=0.3)

    ax_b = fig.add_subplot(gs[0, 1])
    if trc_df is not None:
        t_trc = trc_df[1].values
        ax_b.plot(t_trc, trc_df[2].values, lw=1.5, color=COLORS[0], label="Hip X")
        ax_b.plot(t_trc, trc_df[3].values, lw=1.5, color=COLORS[1], label="Hip Y")
        ax_b.set_xlabel("Time (s)"); ax_b.set_ylabel("Position (m)")
        ax_b.set_title("B - Hip Position vs Time"); ax_b.legend(fontsize=8); ax_b.grid(alpha=0.3)

    ax_c = fig.add_subplot(gs[1, 0])
    if trc_df is not None:
        t_trc = trc_df[1].values
        vx = deriv(smooth(trc_df[2].values), t_trc)
        vy = deriv(smooth(trc_df[3].values), t_trc)
        ax_c.plot(t_trc, vx, lw=1.5, color=COLORS[2], label="Vx")
        ax_c.plot(t_trc, vy, lw=1.5, color=COLORS[3], label="Vy")
        ax_c.axhline(0, color="k", lw=0.8, ls="--")
        ax_c.set_xlabel("Time (s)"); ax_c.set_ylabel("Velocity (m/s)")
        ax_c.set_title("C - Linear Velocity vs Time"); ax_c.legend(fontsize=8); ax_c.grid(alpha=0.3)

    ax_d = fig.add_subplot(gs[1, 1])
    if angle_cols:
        knee = next((c for c in angle_cols if "knee" in c.lower()), angle_cols[0])
        omega = deriv(smooth(df[knee].values), t_ang)
        ax_d.plot(t_ang, omega, lw=1.5, color=COLORS[4], label=f"ω {knee}")
        ax_d.axhline(0, color="k", lw=0.8, ls="--")
        ax_d.set_xlabel("Time (s)"); ax_d.set_ylabel("Angular vel (deg/s)")
        ax_d.set_title("D - Angular Velocity vs Time"); ax_d.legend(fontsize=8); ax_d.grid(alpha=0.3)

    out = SUMMARY_DIR / "00_summary_dashboard.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved Dashboard: {out}")


# ═══════════════════════════════════════════════════════════
#  Quantitative Summary Report (CSV)
# ═══════════════════════════════════════════════════════════
def generate_quantitative_report(trc_df, angle_df, time_col, motion_types):
    """Generate comprehensive CSV with all quantitative values."""
    rows = []

    # --- Linear kinematics ---
    if trc_df is not None:
        t = trc_df[1].values
        key_markers = [(0, "Hip"), (2, "RKnee"), (3, "RAnkle"), (9, "LAnkle")]
        for m_idx, m_name in key_markers:
            xi = 2 + m_idx * 3
            yi = 3 + m_idx * 3
            if yi >= len(trc_df.columns):
                continue
            x = trc_df[xi].values
            y = trc_df[yi].values
            dx = x[-1] - x[0]
            dy = y[-1] - y[0]
            total_disp = np.sqrt(dx**2 + dy**2)
            vx = deriv(smooth(x), t)
            vy = deriv(smooth(y), t)
            speed = np.sqrt(vx**2 + vy**2)
            ax_ = deriv(smooth(vx), t)
            ay_ = deriv(smooth(vy), t)
            a_mag = np.sqrt(ax_**2 + ay_**2)

            rows.append({"Category": "Linear Displacement", "Marker/Joint": m_name,
                          "Metric": "Total Horizontal dx", "Value": round(dx, 4), "Unit": "m"})
            rows.append({"Category": "Linear Displacement", "Marker/Joint": m_name,
                          "Metric": "Total Vertical dy", "Value": round(dy, 4), "Unit": "m"})
            rows.append({"Category": "Linear Displacement", "Marker/Joint": m_name,
                          "Metric": "Resultant |dr|", "Value": round(total_disp, 4), "Unit": "m"})
            rows.append({"Category": "Linear Velocity", "Marker/Joint": m_name,
                          "Metric": "Mean Speed", "Value": round(float(np.mean(speed)), 4), "Unit": "m/s"})
            rows.append({"Category": "Linear Velocity", "Marker/Joint": m_name,
                          "Metric": "Max Speed", "Value": round(float(np.max(speed)), 4), "Unit": "m/s"})
            rows.append({"Category": "Linear Acceleration", "Marker/Joint": m_name,
                          "Metric": "Mean |a|", "Value": round(float(np.mean(a_mag)), 4), "Unit": "m/s2"})
            rows.append({"Category": "Linear Acceleration", "Marker/Joint": m_name,
                          "Metric": "Max |a|", "Value": round(float(np.max(a_mag)), 4), "Unit": "m/s2"})

    # --- Angular kinematics ---
    if angle_df is not None:
        t_ang = angle_df[time_col].values.astype(float)
        angle_cols = [c for c in angle_df.columns if c != time_col]
        for col in angle_cols[:12]:
            vals = angle_df[col].values.astype(float)
            d_theta = vals - vals[0]
            omega = deriv(smooth(vals), t_ang)
            alpha = deriv(smooth(omega), t_ang)

            rows.append({"Category": "Angular Displacement", "Marker/Joint": col,
                          "Metric": "Min d_theta", "Value": round(float(d_theta.min()), 2), "Unit": "deg"})
            rows.append({"Category": "Angular Displacement", "Marker/Joint": col,
                          "Metric": "Max d_theta", "Value": round(float(d_theta.max()), 2), "Unit": "deg"})
            rows.append({"Category": "Angular Displacement", "Marker/Joint": col,
                          "Metric": "Total Range", "Value": round(float(vals.max() - vals.min()), 2), "Unit": "deg"})
            rows.append({"Category": "Angular Velocity", "Marker/Joint": col,
                          "Metric": "Max omega", "Value": round(float(np.max(np.abs(omega))), 2), "Unit": "deg/s"})
            rows.append({"Category": "Angular Velocity", "Marker/Joint": col,
                          "Metric": "Mean |omega|", "Value": round(float(np.mean(np.abs(omega))), 2), "Unit": "deg/s"})
            rows.append({"Category": "Angular Acceleration", "Marker/Joint": col,
                          "Metric": "Max alpha", "Value": round(float(np.max(np.abs(alpha))), 2), "Unit": "deg/s2"})
            rows.append({"Category": "Angular Acceleration", "Marker/Joint": col,
                          "Metric": "Mean |alpha|", "Value": round(float(np.mean(np.abs(alpha))), 2), "Unit": "deg/s2"})

    # --- Motion types ---
    if motion_types:
        for key, val in motion_types.items():
            rows.append({"Category": "Motion Type", "Marker/Joint": key,
                          "Metric": "Classification", "Value": val.get("type", "N/A"), "Unit": "-"})

    df = pd.DataFrame(rows)
    out = SUMMARY_DIR / "quantitative_kinematic_report.csv"
    df.to_csv(out, index=False)
    print(f"  Saved Quantitative Report: {out}")

    # Also print summary
    print("\n" + "=" * 70)
    print("  QUANTITATIVE KINEMATIC SUMMARY")
    print("=" * 70)
    for cat in ["Linear Displacement", "Linear Velocity", "Linear Acceleration",
                "Angular Displacement", "Angular Velocity", "Angular Acceleration"]:
        subset = df[df["Category"] == cat]
        if not subset.empty:
            print(f"\n  [{cat}]")
            for _, row in subset.iterrows():
                val_str = str(row['Value'])
                print(f"    {row['Marker/Joint']:20s} | {row['Metric']:20s} | {val_str} {row['Unit']}")
    print("=" * 70)

    return df



# ═══════════════════════════════════════════════════════════
#  PLOT 9: Per-Joint Motion Type Classification
# ═══════════════════════════════════════════════════════════

# Joint description mapping: name -> (marker_idx_in_trc, angle_col_keyword)
# marker_idx -1 means "no TRC marker available for this joint"
JOINT_PROFILES = [
    # (display_name,        trc_marker_idx,  angle_keyword)
    ("Hip (center)",        0,               None),
    ("Right Hip",           1,               "right hip"),
    ("Left Hip",            7,               "left hip"),
    ("Right Knee",          2,               "right knee"),
    ("Left Knee",           8,               "left knee"),
    ("Right Ankle",         3,               "right ankle"),
    ("Left Ankle",          9,               "left ankle"),
    ("Right Shoulder",      16,              "right shoulder"),
    ("Left Shoulder",       19,              "left shoulder"),
    ("Right Elbow",         17,              "right elbow"),
    ("Left Elbow",          20,              "left elbow"),
]

# Motion type colours
MT_COLORS = {
    "Rectilinear":  "#2ECC71",   # green
    "Curvilinear":  "#3498DB",   # blue
    "Angular":      "#E67E22",   # orange
    "Rotational":   "#9B59B6",   # purple
    "Circular":     "#E74C3C",   # red
    "Combined":     "#1ABC9C",   # teal
    "None":         "#BDC3C7",   # grey
}

def _classify_joint(trc_df, angle_df, time_col, trc_m, angle_kw):
    """
    Return a dict of motion type labels for one joint.
    Uses:
      - path curvature (from TRC X,Y)   -> Rectilinear / Curvilinear / Circular
      - angle range                      -> Angular
      - angle net rotation > 180 deg    -> Rotational
      - combination flag                -> Combined
    """
    labels = []

    # ── Linear / Circular ────────────────────────────────
    traj_type = None
    if trc_df is not None and trc_m >= 0:
        xi = 2 + trc_m * 3
        yi = 3 + trc_m * 3
        if yi < len(trc_df.columns):
            t   = trc_df[1].values
            x   = smooth(trc_df[xi].values)
            y   = smooth(trc_df[yi].values)
            dx_ = np.diff(x);  dy_ = np.diff(y)
            # ratio of Y excursion to X displacement
            x_range = max(abs(x.max() - x.min()), 1e-6)
            y_range = abs(y.max() - y.min())
            ratio   = y_range / x_range

            # Average curvature κ = |x'y'' - y'x''| / (x'^2 + y'^2)^1.5
            vx_ = deriv(x, t); vy_ = deriv(y, t)
            ax_ = deriv(vx_, t); ay_ = deriv(vy_, t)
            denom = np.maximum((vx_**2 + vy_**2)**1.5, 1e-9)
            kappa = np.abs(vx_*ay_ - vy_*ax_) / denom
            avg_k = float(np.median(kappa[2:-2])) if len(kappa) > 4 else 0.0

            if avg_k > 3.0:
                traj_type = "Circular"
            elif ratio < 0.15:
                traj_type = "Rectilinear"
            else:
                traj_type = "Curvilinear"
            labels.append(traj_type)

    # ── Angular / Rotational ──────────────────────────────
    has_angular = False
    has_rotation = False
    if angle_df is not None and angle_kw is not None:
        angle_cols = [c for c in angle_df.columns if c != time_col]
        matched = [c for c in angle_cols if angle_kw.lower() in c.lower()]
        if matched:
            col  = matched[0]
            vals = angle_df[col].values.astype(float)
            rng  = vals.max() - vals.min()
            net  = abs(vals[-1] - vals[0])

            if rng > 10:           # any non-trivial angle change → Angular
                has_angular = True
                labels.append("Angular")
            if net > 180:          # continuous spin → Rotational
                has_rotation = True
                labels.append("Rotational")

    # ── Combined ──────────────────────────────────────────
    has_linear = traj_type is not None
    if has_linear and (has_angular or has_rotation):
        labels.append("Combined")

    return labels if labels else ["None"]


def plot_per_joint_motion_classification(trc_df, angle_df, time_col):
    """
    Generate a visual table + mini trajectory charts showing the
    motion type classification for every joint.
    """
    classifications = {}
    for (jname, trc_m, angle_kw) in JOINT_PROFILES:
        classifications[jname] = _classify_joint(
            trc_df, angle_df, time_col, trc_m, angle_kw)

    # ── Figure layout ─────────────────────────────────────
    n_joints = len(JOINT_PROFILES)
    n_cols   = 4        # trajectory mini-plots
    n_rows_traj = (n_joints + n_cols - 1) // n_cols

    fig = plt.figure(figsize=(20, 6 + 3.5 * n_rows_traj))
    fig.suptitle("Per-Joint Motion Type Classification",
                 fontsize=18, fontweight="bold", y=0.99)

    outer = gridspec.GridSpec(2, 1, figure=fig,
                              height_ratios=[1.8, n_rows_traj],
                              hspace=0.45)

    # ── TOP: Classification table ─────────────────────────
    ax_tbl = fig.add_subplot(outer[0])
    ax_tbl.axis("off")

    all_types = ["Rectilinear", "Curvilinear", "Angular",
                 "Rotational", "Circular", "Combined"]

    # Build boolean matrix  (joints × motion types)
    jnames  = list(classifications.keys())
    matrix  = np.zeros((len(jnames), len(all_types)), dtype=bool)
    for r, jn in enumerate(jnames):
        for c, mt in enumerate(all_types):
            if mt in classifications[jn]:
                matrix[r, c] = True

    cell_w = 1.0 / (len(all_types) + 1)
    cell_h = 1.0 / (len(jnames)   + 1)

    # Header row
    ax_tbl.text(0, 1 - cell_h * 0.5, "Joint / Segment",
                ha="left", va="center", fontsize=10, fontweight="bold")
    for c, mt in enumerate(all_types):
        ax_tbl.text((c + 1) * cell_w + cell_w * 0.5, 1 - cell_h * 0.5,
                    mt, ha="center", va="center",
                    fontsize=9, fontweight="bold",
                    color=MT_COLORS.get(mt, "#333333"))

    # Divider under header
    ax_tbl.axhline(1 - cell_h, color="#555555", lw=1.2)

    # Data rows
    for r, jn in enumerate(jnames):
        y_center = 1 - cell_h * (r + 1.5)

        # Joint name
        ax_tbl.text(0, y_center, jn,
                    ha="left", va="center", fontsize=9)

        for c, mt in enumerate(all_types):
            x_center = (c + 1) * cell_w + cell_w * 0.5
            if matrix[r, c]:
                # Filled coloured box
                rect = plt.Rectangle(
                    (x_center - cell_w * 0.42, y_center - cell_h * 0.42),
                    cell_w * 0.84, cell_h * 0.84,
                    transform=ax_tbl.transAxes,
                    color=MT_COLORS.get(mt, "#BDC3C7"),
                    alpha=0.85, zorder=2
                )
                ax_tbl.add_patch(rect)
                ax_tbl.text(x_center, y_center, "YES",
                            ha="center", va="center", fontsize=8,
                            fontweight="bold", color="white", zorder=3)
            else:
                ax_tbl.text(x_center, y_center, "-",
                            ha="center", va="center",
                            fontsize=9, color="#AAAAAA")

        # Row separator
        ax_tbl.axhline(1 - cell_h * (r + 2), color="#DDDDDD", lw=0.6)

    ax_tbl.set_xlim(0, 1)
    ax_tbl.set_ylim(0, 1)

    # ── BOTTOM: Mini trajectory plots ────────────────────
    inner = gridspec.GridSpecFromSubplotSpec(
        n_rows_traj, n_cols, subplot_spec=outer[1],
        hspace=0.55, wspace=0.35)

    for idx, (jname, trc_m, angle_kw) in enumerate(JOINT_PROFILES):
        r, c = divmod(idx, n_cols)
        ax = fig.add_subplot(inner[r, c])
        labels = classifications[jname]
        primary_type = labels[0] if labels else "None"
        bg = MT_COLORS.get(primary_type, "#BDC3C7")

        # Draw XY trajectory if TRC available
        if trc_df is not None and trc_m >= 0:
            xi = 2 + trc_m * 3
            yi = 3 + trc_m * 3
            if yi < len(trc_df.columns):
                x = trc_df[xi].values
                y = trc_df[yi].values
                t_vals = trc_df[1].values
                sc = ax.scatter(x, y, c=t_vals, cmap="viridis",
                                s=18, zorder=2, alpha=0.9)
                ax.plot(x, y, '-', color="#444444", lw=0.8,
                        alpha=0.4, zorder=1)
                ax.plot(x[0],  y[0],  'go', ms=7, zorder=3, label="Start")
                ax.plot(x[-1], y[-1], 'r^', ms=7, zorder=3, label="End")
        else:
            ax.text(0.5, 0.5, "No TRC data", ha="center", va="center",
                    transform=ax.transAxes, fontsize=8, color="#888888")

        ax.set_xlabel("X (m)", fontsize=7)
        ax.set_ylabel("Y (m)", fontsize=7)
        ax.tick_params(labelsize=6)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)
        ax.set_facecolor(bg + "22")   # very light background tint

        # Title: joint name + type labels
        type_str = " | ".join(labels)
        ax.set_title(f"{jname}\n[{type_str}]",
                     fontsize=8, fontweight="bold",
                     color=MT_COLORS.get(primary_type, "#333333"))

    # Hide unused subplots
    for extra in range(n_joints, n_rows_traj * n_cols):
        r, c = divmod(extra, n_cols)
        fig.add_subplot(inner[r, c]).axis("off")

    # Legend for motion types
    legend_handles = [
        plt.Rectangle((0, 0), 1, 1, color=MT_COLORS[mt], label=mt)
        for mt in all_types
    ]
    fig.legend(handles=legend_handles, loc="lower center",
               ncol=len(all_types), fontsize=9,
               title="Motion Type Legend", title_fontsize=10,
               bbox_to_anchor=(0.5, 0.01), framealpha=0.9)

    out = PLOTS_DIR / "09_per_joint_motion_classification.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")

    # Print text summary
    print("\n  PER-JOINT MOTION CLASSIFICATION:")
    print("  " + "-" * 55)
    fmt = "  {:<20s} | {}"
    print(fmt.format("Joint", "Motion Types"))
    print("  " + "-" * 55)
    for jn, lbls in classifications.items():
        print(fmt.format(jn, ", ".join(lbls)))
    print("  " + "-" * 55)

    return classifications


# ═══════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════
def main():
    print("=" * 70)
    print("  Biomechanics Task 1 - Kinematic Motion Analysis")
    print("  Quantitative Computation + Motion Type Identification")
    print("=" * 70)
    print(f"  Calibration: {CALIB.get('calibration_source', 'unknown')}")
    print(f"  Person height: {CALIB.get('inferred_person_height_m', 1.65):.4f} m")
    print("=" * 70)

    angle_df, time_col = load_angles()
    trc_df = load_trc()

    if angle_df is None and trc_df is None:
        print("\n[ERROR] No data files found. Run task1.py first.")
        return

    print(f"\n  Angle data: {'OK' if angle_df is not None else 'not found'}")
    print(f"  TRC  data : {'OK' if trc_df is not None else 'not found'}")

    total = 13
    step  = 1

    # 1. Sports2D Screenshot
    print(f"\n[{step}/{total}] Extracting Sports2D skeleton screenshot...")
    extract_sports2d_screenshot()
    step += 1

    # 2. Position vs Time  ← NEW (required by task)
    if trc_df is not None:
        print(f"[{step}/{total}] Position vs Time...")
        plot_position_vs_time(trc_df)
        step += 1

    # 3. Linear Displacement
    if trc_df is not None:
        print(f"[{step}/{total}] Linear Displacement...")
        plot_linear_displacement(trc_df)
        step += 1

    # 4. Linear Velocity
    if trc_df is not None:
        print(f"[{step}/{total}] Linear Velocity...")
        plot_linear_velocity(trc_df)
        step += 1

    # 5. Linear Acceleration
    if trc_df is not None:
        print(f"[{step}/{total}] Linear Acceleration...")
        plot_linear_acceleration(trc_df)
        step += 1

    # 6. Angular Displacement
    if angle_df is not None:
        print(f"[{step}/{total}] Angular Displacement...")
        plot_angular_displacement(angle_df, time_col)
        step += 1

    # 7. Angular Velocity
    if angle_df is not None:
        print(f"[{step}/{total}] Angular Velocity...")
        plot_angular_velocity(angle_df, time_col)
        step += 1

    # 8. Angular Acceleration
    if angle_df is not None:
        print(f"[{step}/{total}] Angular Acceleration...")
        plot_angular_acceleration(angle_df, time_col)
        step += 1

    # 9. Segment Trajectory (stick figure)
    if trc_df is not None:
        print(f"[{step}/{total}] Segment Trajectory...")
        plot_segment_trajectory(trc_df)
        step += 1

    # 10. Global Motion Type Report
    print(f"[{step}/{total}] Motion Type Identification (global)...")
    motion_types = plot_motion_type_report(trc_df, angle_df, time_col)
    step += 1

    # 11. Per-Joint Motion Classification
    print(f"[{step}/{total}] Per-Joint Motion Classification...")
    plot_per_joint_motion_classification(trc_df, angle_df, time_col)
    step += 1

    # 12. Quantitative Report (CSV)
    print(f"[{step}/{total}] Quantitative Report...")
    generate_quantitative_report(trc_df, angle_df, time_col, motion_types)
    step += 1

    # 13. Summary Dashboard
    print(f"[{step}/{total}] Summary Dashboard...")
    if angle_df is not None:
        plot_dashboard(angle_df, time_col, trc_df)

    print(f"\n  [OK] Plots saved to      : {PLOTS_DIR.resolve()}")
    print(f"  [OK] Screenshots saved to: {SCREENSHOT_DIR.resolve()}")
    print(f"  [OK] Reports saved to    : {SUMMARY_DIR.resolve()}")
    print("  Done!")


if __name__ == "__main__":
    main()
