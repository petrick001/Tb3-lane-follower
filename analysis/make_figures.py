"""Make all the figures of the repository from the real data (nothing is drawn by hand).

Inputs
  --data      clean dataset folder (from part2/prepare_dataset.py)
  --weights   final U-Net weights (part2/models/lane_unet_r18.pt)
  --results   part2/results   (needs history*.csv, stress_test/stress_test.csv and final/)
              final/ is made by analysis/compute_final_metrics.py
Output
  --out       media/figures/  (PNG files)

Usage (from the repo folder, with the PyTorch environment active):
    python analysis/compute_final_metrics.py --data ~/part2_data/clean --weights part2/models/lane_unet_r18.pt --out part2/results/final
    python analysis/make_figures.py --data ~/part2_data/clean --weights part2/models/lane_unet_r18.pt \
        --results part2/results --out media/figures
"""
import argparse
import collections
import dataclasses
import json
import os
import random
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "part2"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tb3_lane_follower.lane_detector import DetectorParams, detect, _line_x   # noqa: E402
from train_unet import UNetResNet18, add_glare, add_uneven_light              # noqa: E402
from evaluate import PROC_WIDTH, PROC_HEIGHT                                  # noqa: E402
from compute_final_metrics import predict_classes                             # noqa: E402

# ---- one colour for each method / class, the same in every figure (colour-blind friendly) -------
C_HSV, C_V1, C_V2 = "#D55E00", "#0072B2", "#009E73"
C_YELLOW, C_WHITE = "#F0C800", "#3A7BD5"
NAMES = {"hsv": "Part 1 colour detector", "v1": "U-Net v1", "v2": "U-Net v2 (final)"}

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "figure.dpi": 100,
                     "savefig.dpi": 200, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "legend.frameon": False})


def save(fig, out_dir, name):
    path = os.path.join(out_dir, name)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", path)


# =============================================================================
# Figure 1: the pipeline
# =============================================================================
def fig_pipeline(out_dir):
    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 4.8)
    ax.axis("off")

    def box(x, y, w, h, text, face, edge="#333333", style="-", fs=8.5):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.08", fc=face,
                                    ec=edge, lw=1.2, ls=style))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)

    def arrow(x0, y0, x1, y1, colour="#333333", style="-", lw=1.3):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", lw=lw, color=colour, ls=style))

    # the two computers
    ax.add_patch(Rectangle((0.05, 2.3), 2.3, 2.3, fc="#EEF3FA", ec="#7A9CC6", lw=1, ls="--"))
    ax.text(0.15, 4.45, "Robot (Raspberry Pi)", fontsize=8, color="#4A6C98", va="top")
    ax.add_patch(Rectangle((3.05, 0.1), 9.05, 4.5, fc="#F6F8F3", ec="#8DAA6B", lw=1, ls="--"))
    ax.text(3.15, 4.45, "Remote PC", fontsize=8, color="#5C7A3E", va="top")

    box(0.2, 3.1, 2.0, 0.85, "Pi camera\n800 x 600, ~16 Hz", "#FFFFFF")
    box(0.2, 2.45, 2.0, 0.5, "wheel motors", "#FFFFFF")
    box(3.35, 3.1, 1.95, 0.85, "resize to 384 x 288\nnormalise", "#FFFFFF")
    box(5.75, 3.1, 2.4, 0.85, "U-Net\nResNet-18 encoder\n14.3 M parameters", "#D7ECE2", edge=C_V2)
    box(8.6, 3.1, 3.3, 0.85, "class map\nbackground / yellow line / white line", "#FFFFFF")
    box(5.75, 1.75, 2.4, 0.85, "colour thresholds (HSV)\nPart 1 detector", "#FBE3D3", edge=C_HSV, style=":")
    box(8.6, 1.75, 3.3, 0.85, "measure the x position of each line\nin a band near the robot", "#FFFFFF")
    box(8.6, 0.3, 3.3, 1.05, "lane error  e = (c - W/2) / (W/2)\nc = lane centre (midpoint of the two lines),\ne in [-1, 1]", "#FFFFFF", fs=8)
    box(4.9, 0.3, 3.35, 1.05, "PD controller (e smoothed to e')\nw = -(kp e' + kd de'/dt)\nv = max(v_min, v_max (1 - 0.8 |e'|))", "#FFFFFF", fs=8)

    arrow(2.2, 3.52, 3.35, 3.52)
    ax.text(2.78, 3.62, "compressed\nimage", fontsize=6.5, color="#555555", ha="center", va="bottom")
    arrow(5.3, 3.52, 5.75, 3.52)
    arrow(8.15, 3.52, 8.6, 3.52)
    arrow(10.25, 3.1, 10.25, 2.6)
    arrow(10.25, 1.75, 10.25, 1.35)
    arrow(8.6, 0.82, 8.25, 0.82)
    # /cmd_vel back to the motors (left, then up)
    ax.plot([4.9, 1.2], [0.82, 0.82], color="#333333", lw=1.3)
    arrow(1.2, 0.82, 1.2, 2.45)
    ax.text(3.0, 0.92, "/cmd_vel  (v, w)", fontsize=7, color="#555555", ha="center")
    # the Part 1 detector can replace the U-Net (dotted path)
    ax.plot([4.3, 4.3], [3.1, 2.17], color=C_HSV, lw=1.1, ls=":")
    arrow(4.3, 2.17, 5.75, 2.17, colour=C_HSV, style=":", lw=1.1)
    arrow(8.15, 2.17, 8.6, 2.17, colour=C_HSV, style=":", lw=1.1)
    ax.text(3.35, 2.55, "detector:=hsv", fontsize=7, color=C_HSV)
    ax.text(5.8, 4.05, "detector:=unet", fontsize=7, color=C_V2)
    ax.set_title("Lane-following pipeline: only the box that finds the lines changes between Part 1 and Part 2", pad=4)
    save(fig, out_dir, "fig01_pipeline.png")


# =============================================================================
# Figure 2: the robot's eye view and how the lane error is measured
# =============================================================================
def draw_eye_view(ax, image, truth_small, params, title):
    """One annotated camera frame (320 x 240): the band, the image axis and the lane error."""
    h, w = truth_small.shape
    ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    overlay = np.zeros((h, w, 4), dtype=float)
    overlay[truth_small == 1] = (1.0, 0.85, 0.0, 0.75)
    overlay[truth_small == 2] = (0.2, 0.5, 1.0, 0.75)
    ax.imshow(overlay)

    b0, b1 = int(h * params.band_top), int(h * params.band_bottom)
    ymask = (truth_small == 1).astype(np.uint8) * 255
    wmask = (truth_small == 2).astype(np.uint8) * 255
    yx = _line_x(ymask[b0:b1], params.min_pixels)
    wx = _line_x(wmask[b0:b1], params.min_pixels)
    ymid = (b0 + b1) / 2.0

    # the band: the only part of the image that is used for steering
    ax.add_patch(Rectangle((0, b0), w - 1, b1 - b0, fill=False, ec="#39FF14", lw=1.6))
    ax.text(5, b0 + 4, "measurement band (0.66 H to 0.97 H)", color="#39FF14", fontsize=6.5, va="top")
    # the image axis
    ax.plot([w / 2, w / 2], [b0 - 12, b1], color="white", lw=1.4)
    ax.text(w / 2, b0 - 15, "image axis (x = W/2)", color="white", fontsize=6.5, ha="center", va="bottom")

    sgn = 1.0 if params.yellow_on_left else -1.0
    if yx is not None:
        ax.plot(yx, ymid, "o", color="#FFD400", ms=7, mec="black")
        ax.text(yx, ymid + 12, "$x_y$", color="#FFD400", fontsize=9, ha="center", va="top",
                bbox=dict(boxstyle="round,pad=0.2", fc="black", ec="none", alpha=0.7))
    if wx is not None:
        ax.plot(wx, ymid, "o", color="#6FA8FF", ms=7, mec="black")
        ax.text(wx, ymid + 12, "$x_w$", color="#6FA8FF", fontsize=9, ha="center", va="top",
                bbox=dict(boxstyle="round,pad=0.2", fc="black", ec="none", alpha=0.7))
    if yx is not None and wx is not None:
        c = (yx + wx) / 2.0
    elif yx is not None:
        c = yx + sgn * params.half_lane * w
        # the fixed distance used when only one line is visible
        ax.annotate("", xy=(c, ymid - 14), xytext=(yx, ymid - 14), arrowprops=dict(arrowstyle="<->", color="#FFD400", lw=1.2))
        ax.text((yx + c) / 2, ymid - 17, "half_lane x W", color="#FFD400", fontsize=6.5, ha="center", va="bottom")
    else:
        c = None
    if c is not None:
        ax.plot(c, ymid, "o", color="#39FF14", ms=9, mec="black")
        ax.text(c, ymid - 11, "c", color="#39FF14", fontsize=9, ha="center", va="bottom", fontweight="bold")
        err = (c - w / 2.0) / (w / 2.0)
        ax.annotate("", xy=(c, b1 - 7), xytext=(w / 2.0, b1 - 7), arrowprops=dict(arrowstyle="<->", color="#FF5C5C", lw=1.8))
        ax.text((c + w / 2.0) / 2.0, b1 - 10, f"e = {err:+.2f}", color="#FF5C5C", fontsize=9, ha="center", va="bottom",
                fontweight="bold")
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def fig_geometry(out_dir, data_dir, lane_errors):
    pick_both = lane_errors[(lane_errors.truth_mode == "both") & (lane_errors.yellow_on_left == 1) &
                            (lane_errors.truth_error.abs().between(0.12, 0.35)) &
                            (lane_errors.image.str.contains("lights_on"))]
    pick_one = lane_errors[(lane_errors.truth_mode == "yellow") & (lane_errors.yellow_on_left == 1)]

    def lines_inside(row):
        """True when both line points are well inside the picture (so their labels are readable)."""
        truth = cv2.imread(os.path.join(data_dir, row.split, "masks", row.image), cv2.IMREAD_UNCHANGED)
        small = cv2.resize(truth, (PROC_WIDTH, PROC_HEIGHT), interpolation=cv2.INTER_NEAREST)
        params = DetectorParams()
        b0, b1 = int(PROC_HEIGHT * params.band_top), int(PROC_HEIGHT * params.band_bottom)
        yx = _line_x((small == 1).astype(np.uint8)[b0:b1] * 255, params.min_pixels)
        wx = _line_x((small == 2).astype(np.uint8)[b0:b1] * 255, params.min_pixels)
        return yx is not None and wx is not None and 40 < yx < 280 and 40 < wx < 280 and abs(wx - yx) > 90

    pick_both = pick_both[[lines_inside(r) for r in pick_both.itertuples()]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    titles = ("(a) both lines visible: c is the midpoint of the two lines",
              "(b) only the yellow line visible: c is a fixed distance from it")
    for ax, rows, title in zip(axes, (pick_both, pick_one), titles):
        row = rows.iloc[0]
        image = cv2.imread(os.path.join(data_dir, row.split, "images", row.image))
        truth = cv2.imread(os.path.join(data_dir, row.split, "masks", row.image), cv2.IMREAD_UNCHANGED)
        small = cv2.resize(image, (PROC_WIDTH, PROC_HEIGHT), interpolation=cv2.INTER_AREA)
        truth_small = cv2.resize(truth, (PROC_WIDTH, PROC_HEIGHT), interpolation=cv2.INTER_NEAREST)
        draw_eye_view(ax, small, truth_small, DetectorParams(yellow_on_left=True), title)
    fig.suptitle("The robot's eye view: how the lane error e is measured (dataset frames, hand-labelled lines). "
                 "e > 0: lane centre to the right, the robot turns right", fontsize=9.5, y=0.99)
    fig.tight_layout()
    save(fig, out_dir, "fig02_eye_view_geometry.png")


# =============================================================================
# Figure 3: the dataset
# =============================================================================
def fig_dataset(out_dir, data_dir):
    counts = collections.defaultdict(lambda: {"train": 0, "val": 0, "test": 0})
    pixels = np.zeros(3, dtype=np.int64)
    for split in ("train", "val", "test"):
        for name in os.listdir(os.path.join(data_dir, split, "images")):
            counts[name.split("__")[0].replace("tb3_autorace_", "")][split] += 1
            mask = cv2.imread(os.path.join(data_dir, split, "masks", name), cv2.IMREAD_UNCHANGED)
            pixels += np.bincount(mask.ravel(), minlength=3)[:3]
    names = sorted(counts, key=lambda k: -sum(counts[k].values()))
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [2.2, 1]})
    left = np.zeros(len(names))
    for split, colour in (("train", "#7F7F7F"), ("val", C_V1), ("test", C_HSV)):
        values = np.array([counts[n][split] for n in names])
        a.barh(names, values, left=left, color=colour, label=f"{split} ({sum(counts[n][split] for n in names)})")
        left += values
    a.invert_yaxis()
    a.set_xlabel("number of images")
    a.set_title(f"(a) {int(left.sum())} images in {len(names)} recording scenarios (one folder each)")
    a.legend(loc="lower right")
    share = pixels / pixels.sum() * 100
    b.bar(["background", "yellow line", "white line"], share, color=["#7F7F7F", C_YELLOW, C_WHITE])
    b.set_yscale("log")
    b.set_ylim(0.5, 200)
    for i, v in enumerate(share):
        b.text(i, v * 1.15, f"{v:.2f}%", ha="center", fontsize=8)
    b.set_ylabel("share of all pixels (%)")
    b.set_title("(b) class imbalance")
    save(fig, out_dir, "fig03_dataset.png")


# =============================================================================
# Figure 4: training curves
# =============================================================================
def fig_training(out_dir, results_dir):
    h1 = pd.read_csv(os.path.join(results_dir, "history.csv"))
    h2 = pd.read_csv(os.path.join(results_dir, "history_light.csv"))
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.8))
    for h, colour, name in ((h1, C_V1, NAMES["v1"]), (h2, C_V2, NAMES["v2"])):
        a.plot(h.epoch, h.train_loss, color=colour, ls="--", lw=1.2, label=f"{name} train")
        a.plot(h.epoch, h.val_loss, color=colour, lw=1.8, label=f"{name} validation")
        b.plot(h.epoch, h.iou_mean, color=colour, lw=1.8, label=name)
        best = h.iou_mean.idxmax()
        b.plot(h.epoch[best], h.iou_mean[best], "o", color=colour, ms=7, mec="black")
        b.annotate(f"best: epoch {int(h.epoch[best])}, IoU {h.iou_mean[best]:.3f}", (h.epoch[best], h.iou_mean[best]),
                   xytext=(-60 if colour == C_V2 else 0, -24 if colour == C_V1 else 14), textcoords="offset points",
                   ha="center", fontsize=7.5, color=colour)
    a.set_xlabel("epoch")
    a.set_ylabel("loss (cross-entropy + Dice)")
    a.set_title("(a) loss")
    a.legend(fontsize=7.5)
    b.set_xlabel("epoch")
    b.set_ylabel("mean IoU of the two lines (validation)")
    b.set_ylim(0, 0.8)
    b.set_title("(b) validation score")
    b.legend(loc="lower right")
    save(fig, out_dir, "fig04_training_curves.png")


# =============================================================================
# Figure 5 and 6: the stress test
# =============================================================================
def fig_stress(out_dir, results_dir):
    d = pd.read_csv(os.path.join(results_dir, "stress_test", "stress_test.csv"))
    cols = [c for c in d.columns if c.startswith("mistake")]
    keys = ["hsv", "v1", "v2"]
    d = d.rename(columns=dict(zip(cols, keys)))
    conditions = list(dict.fromkeys(d.condition))
    colours = {"hsv": C_HSV, "v1": C_V1, "v2": C_V2}

    # ECDF: the share of pictures whose lane error is wrong by less than x
    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    for ax, condition in zip(axes.ravel(), conditions):
        s = d[d.condition == condition]
        for k in keys:
            x = np.sort(s[k].clip(lower=1e-3).values)
            ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", color=colours[k], lw=1.8, label=NAMES[k])
        ax.axvline(0.15, color="black", ls=":", lw=1)
        ax.set_xscale("log")
        ax.set_xlim(1e-3, 2.2)
        ax.set_ylim(0, 1.02)
        ax.set_title(condition)
        ax.set_xlabel("wrong lane error (log scale)")
        ax.set_ylabel("share of images")
    axes.ravel()[0].text(0.16, 0.08, "bad frame\nthreshold 0.15", fontsize=7)
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    axes.ravel()[5].axis("off")
    axes.ravel()[5].legend(handles, labels, loc="center", fontsize=9)
    fig.suptitle("Stress test: share of the 75 images whose lane error is correct within x (a curve further to the left "
                 "is better)", fontsize=9.5, y=0.995)
    fig.tight_layout()
    save(fig, out_dir, "fig05_stress_ecdf.png")

    # bars: number of bad frames and mean error
    bad = np.array([[(d[(d.condition == c)][k] > 0.15).sum() for c in conditions] for k in keys])
    mean = np.array([[d[(d.condition == c)][k].mean() for c in conditions] for k in keys])
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.8))
    x = np.arange(len(conditions))
    for i, k in enumerate(keys):
        a.bar(x + (i - 1) * 0.27, bad[i], 0.27, color=colours[k], label=NAMES[k])
        b.bar(x + (i - 1) * 0.27, mean[i], 0.27, color=colours[k])
        for xi, v in zip(x + (i - 1) * 0.27, bad[i]):
            a.text(xi, v + 0.6, str(int(v)), ha="center", fontsize=7)
    for ax in (a, b):
        ax.set_xticks(x)
        ax.set_xticklabels([c.replace(" ", "\n", 1) for c in conditions], fontsize=8)
    a.set_ylabel("bad frames out of 75")
    a.set_title("(a) frames with a lane error wrong by more than 0.15")
    a.set_ylim(0, 46)
    a.legend(loc="upper right")
    b.set_yscale("log")
    b.set_ylabel("mean wrong lane error (log scale)")
    b.set_title("(b) mean error")
    save(fig, out_dir, "fig06_stress_summary.png")


# =============================================================================
# Figure 7: confusion matrix and per-class scores
# =============================================================================
def fig_confusion(out_dir, results_dir):
    with open(os.path.join(results_dir, "final", "final_metrics.json")) as f:
        m = json.load(f)
    counts = np.array(m["confusion_counts"], dtype=float)
    share = counts / counts.sum(axis=1, keepdims=True) * 100
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1.1, 1]})
    a.grid(False)
    a.imshow(share, cmap="Blues", vmin=0, vmax=100)
    for i in range(3):
        for j in range(3):
            a.text(j, i, f"{share[i, j]:.1f}%\n({int(counts[i, j]):,})".replace(",", " "), ha="center", va="center",
                   fontsize=8, color="white" if share[i, j] > 55 else "black")
    names = ["background", "yellow", "white"]
    a.set_xticks(range(3))
    a.set_xticklabels(names)
    a.set_yticks(range(3))
    a.set_yticklabels(names)
    a.set_xlabel("predicted class")
    a.set_ylabel("true class")
    a.set_title(f"(a) pixel confusion matrix, {m['images']} validation and test images\n(each row sums to 100%)")
    x = np.arange(2)
    for i, (key, label) in enumerate((("precision", "precision"), ("recall", "recall"), ("iou", "IoU"))):
        values = [m[key][1], m[key][2]]
        b.bar(x + (i - 1) * 0.26, values, 0.26, label=label, color=["#8C8C8C", "#4C4C4C", "#C0504D"][i])
        for xi, v in zip(x + (i - 1) * 0.26, values):
            b.text(xi, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    b.set_xticks(x)
    b.set_xticklabels(["yellow line", "white line"])
    b.set_ylim(0, 1.2)
    b.set_title("(b) per-class scores of the final model")
    b.legend(loc="upper center", ncol=3)
    save(fig, out_dir, "fig07_confusion_matrix.png")


# =============================================================================
# Figure 8: detected lane error against true lane error
# =============================================================================
def fig_scatter(out_dir, lane_errors):
    d = lane_errors[lane_errors.truth_error.notna()]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for ax, key, colour, title in ((axes[0], "hsv", C_HSV, NAMES["hsv"]), (axes[1], "unet", C_V2, NAMES["v2"])):
        x = d.truth_error.values
        y = d[key + "_error"].values
        found = ~np.isnan(y)
        ax.fill_between([-1, 1], [-1.15, 0.85], [-0.85, 1.15], color="grey", alpha=0.18, label="within 0.15")
        ax.plot([-1, 1], [-1, 1], color="black", lw=0.8)
        ax.scatter(x[found], y[found], s=16, color=colour, alpha=0.8, edgecolor="none")
        if (~found).any():
            ax.scatter(x[~found], np.full((~found).sum(), -1.12), marker="x", color="black", s=25, label="lane not found")
        ax.set_xlim(-1.05, 1.05)
        ax.set_ylim(-1.2, 1.2)
        ax.set_xlabel("true lane error (from the hand labels)")
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.legend(loc="upper left", fontsize=7.5)
    axes[0].set_ylabel("detected lane error")
    fig.suptitle("Detected against true lane error on the 75 validation and test images (the closer to the diagonal, "
                 "the better)", fontsize=9.5, y=1.0)
    save(fig, out_dir, "fig08_lane_error_scatter.png")


# =============================================================================
# Figure 9: the augmentations
# =============================================================================
def fig_augmentations(out_dir, data_dir):
    name = sorted(n for n in os.listdir(os.path.join(data_dir, "train", "images")) if "lights_on" in n)[7]
    image = cv2.imread(os.path.join(data_dir, "train", "images", name))
    image = cv2.resize(image, (320, 240), interpolation=cv2.INTER_AREA)

    def seeded(function, seed):
        random.seed(seed)
        np.random.seed(seed)
        return function(image)

    def contrast(img):
        return np.clip(img.astype(np.float32) * 0.55 - 10, 0, 255).astype(np.uint8)

    def cast(img):
        return np.clip(img.astype(np.float32) * np.array([1.15, 1.0, 0.85], dtype=np.float32), 0, 255).astype(np.uint8)

    def noise_blur(img):
        blurred = cv2.GaussianBlur(img, (0, 0), 1.2)
        return np.clip(blurred.astype(np.float32) + np.random.normal(0, 8, img.shape), 0, 255).astype(np.uint8)

    # Pick the random settings that show each effect most clearly (the training code draws them at random).
    glare_seed = max(range(40), key=lambda s: seeded(add_glare, s)[120:].mean())
    sides = {s: (seeded(add_uneven_light, s)[:, :160].mean() / seeded(add_uneven_light, s)[:, 160:].mean()) for s in range(80)}
    left_dark = min(sides, key=sides.get)                      # left side much darker
    right_dark = max(sides, key=sides.get)                     # right side much darker
    updown = {s: (seeded(add_uneven_light, s)[:120].mean() / seeded(add_uneven_light, s)[120:].mean()) for s in range(80)}
    top_dark = min(updown, key=updown.get)                     # top much darker than the bottom

    panels = [("original", image), ("brightness / contrast", contrast(image)), ("colour cast", cast(image)),
              ("floor glare", seeded(add_glare, glare_seed)), ("noise and blur", seeded(noise_blur, 1)),
              ("uneven light: left side darker", seeded(add_uneven_light, left_dark)),
              ("uneven light: right side darker", seeded(add_uneven_light, right_dark)),
              ("uneven light: top darker", seeded(add_uneven_light, top_dark))]
    fig, axes = plt.subplots(2, 4, figsize=(11, 4.6))
    for ax, (title, img) in zip(axes.ravel(), panels):
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=8.5, color=C_V2 if "uneven" in title else "black")
        ax.axis("off")
    fig.suptitle("Training augmentations (examples; the three green ones are the uneven-lighting augmentation added for "
                 "the final model)", fontsize=9.5, y=1.0)
    save(fig, out_dir, "fig09_augmentations.png")


# =============================================================================
# Figure 10: where the colour detector fails, and what the U-Net does
# =============================================================================
def fig_qualitative(out_dir, data_dir, weights, lane_errors, rows=4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(os.path.expanduser(weights), map_location=device, weights_only=True)
    model = UNetResNet18(pretrained=False).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    width, height = checkpoint["width"], checkpoint["height"]

    d = lane_errors[lane_errors.truth_error.notna()].copy()
    d["hsv_wrong"] = (d.hsv_error - d.truth_error).abs().fillna(2.0)
    chosen = d.sort_values("hsv_wrong", ascending=False).head(rows)

    fig, axes = plt.subplots(rows, 4, figsize=(11, 2.6 * rows))
    for r, (_, row) in enumerate(chosen.iterrows()):
        image = cv2.imread(os.path.join(data_dir, row.split, "images", row.image))
        truth = cv2.imread(os.path.join(data_dir, row.split, "masks", row.image), cv2.IMREAD_UNCHANGED)
        small = cv2.resize(image, (PROC_WIDTH, PROC_HEIGHT), interpolation=cv2.INTER_AREA)
        params = dataclasses.replace(DetectorParams(), yellow_on_left=bool(row.yellow_on_left))

        def overlay(classes):
            out = small.copy()
            resized = cv2.resize(classes, (PROC_WIDTH, PROC_HEIGHT), interpolation=cv2.INTER_NEAREST)
            out[resized == 1] = (0, 215, 255)
            out[resized == 2] = (255, 120, 0)
            return cv2.addWeighted(small, 0.45, out, 0.55, 0)

        unet = predict_classes(model, image, width, height, device)
        hsv_title = "Part 1 detector, no lane" if np.isnan(row.hsv_error) else f"Part 1 detector, {row.hsv_error:+.2f}"
        panels = [(small, "image"), (overlay(truth), f"truth, lane error {row.truth_error:+.2f}"),
                  (detect(image, params, draw=True).debug, hsv_title), (overlay(unet), f"U-Net v2, {row.unet_error:+.2f}")]
        for c, (img, title) in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            ax.set_title(title, fontsize=8, color=["black", "black", C_HSV, C_V2][c])
            ax.axis("off")
    fig.suptitle("The four images where the colour detector is furthest from the truth (validation and test)",
                 fontsize=9.5, y=1.0)
    fig.tight_layout()
    save(fig, out_dir, "fig10_hsv_failures.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--results", default="part2/results")
    parser.add_argument("--out", default="media/figures")
    args = parser.parse_args()
    data_dir, results_dir, out_dir = (os.path.expanduser(p) for p in (args.data, args.results, args.out))
    os.makedirs(out_dir, exist_ok=True)

    lane_errors = pd.read_csv(os.path.join(results_dir, "final", "final_lane_errors.csv"))

    fig_pipeline(out_dir)
    fig_geometry(out_dir, data_dir, lane_errors)
    fig_dataset(out_dir, data_dir)
    fig_training(out_dir, results_dir)
    fig_stress(out_dir, results_dir)
    fig_confusion(out_dir, results_dir)
    fig_scatter(out_dir, lane_errors)
    fig_augmentations(out_dir, data_dir)
    fig_qualitative(out_dir, data_dir, weights=args.weights, lane_errors=lane_errors)


if __name__ == "__main__":
    main()
