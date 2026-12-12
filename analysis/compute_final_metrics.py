"""Compute the final metrics of the lane detectors on the validation and test images.

Writes two files into --out:
  final_metrics.json      pixel confusion matrix of the U-Net (3 classes) and per-class scores
  final_lane_errors.csv   per image: the lane error from the hand labels ("truth"), from the Part 1
                          colour detector and from the U-Net (signed, -1 .. +1), and the mode of each

The lane error is the number that steers the robot. "truth" is computed from the hand-made masks
with the same rule as the detectors, so the differences measure the detectors only.

Usage (from the repo folder, with the PyTorch environment active):
    python analysis/compute_final_metrics.py --data ~/part2_data/clean \
        --weights part2/models/lane_unet_r18.pt --out part2/results/final
"""
import argparse
import csv
import dataclasses
import json
import os
import sys

import cv2
import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "part2"))
from tb3_lane_follower.lane_detector import DetectorParams, detect          # noqa: E402
from train_unet import UNetResNet18, IMAGENET_MEAN, IMAGENET_STD            # noqa: E402
from evaluate import (lane_error_from_masks, yellow_is_on_left,             # noqa: E402
                      PROC_WIDTH, PROC_HEIGHT)

CLASS_NAMES = ["background", "yellow line", "white line"]


def predict_classes(model, bgr, width, height, device):
    """U-Net class map at the network size (height x width), values 0 / 1 / 2."""
    small = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(rgb.transpose(2, 0, 1).copy()).unsqueeze(0).to(device)
    with torch.no_grad():
        return model(tensor).argmax(dim=1)[0].cpu().numpy().astype(np.uint8)


def masks_from_classes(classes):
    """Yellow and white masks (0 / 255) at the size used by the lane-error rule (320 x 240)."""
    small = cv2.resize(classes, (PROC_WIDTH, PROC_HEIGHT), interpolation=cv2.INTER_NEAREST)
    return (small == 1).astype(np.uint8) * 255, (small == 2).astype(np.uint8) * 255


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--out", default="part2/results/final")
    args = parser.parse_args()

    data_dir, out_dir = os.path.expanduser(args.data), os.path.expanduser(args.out)
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(os.path.expanduser(args.weights), map_location=device, weights_only=True)
    width, height = checkpoint["width"], checkpoint["height"]
    model = UNetResNet18(pretrained=False).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    confusion = np.zeros((3, 3), dtype=np.int64)        # rows: truth, columns: prediction
    rows = []
    base = DetectorParams()

    for split in ("val", "test"):
        image_dir = os.path.join(data_dir, split, "images")
        mask_dir = os.path.join(data_dir, split, "masks")
        for name in sorted(os.listdir(image_dir)):
            bgr = cv2.imread(os.path.join(image_dir, name))
            truth = cv2.imread(os.path.join(mask_dir, name), cv2.IMREAD_UNCHANGED)
            params = dataclasses.replace(base, yellow_on_left=yellow_is_on_left(name, truth))

            # --- U-Net: classes, confusion matrix and lane error ---
            classes = predict_classes(model, bgr, width, height, device)
            truth_net = cv2.resize(truth, (width, height), interpolation=cv2.INTER_NEAREST)
            confusion += np.bincount((truth_net.astype(np.int64) * 3 + classes).ravel(),
                                     minlength=9).reshape(3, 3)
            unet_error, unet_mode = lane_error_from_masks(*masks_from_classes(classes), params)

            # --- truth and Part 1 colour detector ---
            truth_small = cv2.resize(truth, (PROC_WIDTH, PROC_HEIGHT), interpolation=cv2.INTER_NEAREST)
            truth_error, truth_mode = lane_error_from_masks((truth_small == 1).astype(np.uint8) * 255,
                                                            (truth_small == 2).astype(np.uint8) * 255, params)
            hsv = detect(bgr, params, draw=False)

            rows.append({"split": split, "image": name, "yellow_on_left": int(params.yellow_on_left),
                         "truth_error": truth_error, "truth_mode": truth_mode,
                         "hsv_error": hsv.error, "hsv_mode": hsv.mode,
                         "unet_error": unet_error, "unet_mode": unet_mode})

    # --- per-class scores from the confusion matrix ---
    true_positive = np.diag(confusion).astype(float)
    precision = true_positive / np.maximum(confusion.sum(axis=0), 1)
    recall = true_positive / np.maximum(confusion.sum(axis=1), 1)
    iou = true_positive / np.maximum(confusion.sum(axis=0) + confusion.sum(axis=1) - true_positive, 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    metrics = {
        "images": len(rows), "network_input": [width, height], "classes": CLASS_NAMES,
        "confusion_counts": confusion.tolist(),
        "precision": precision.tolist(), "recall": recall.tolist(), "f1": f1.tolist(), "iou": iou.tolist(),
        "mean_iou_lines": float(iou[1:].mean()),
        "pixel_accuracy": float(true_positive.sum() / confusion.sum()),
    }
    with open(os.path.join(out_dir, "final_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    with open(os.path.join(out_dir, "final_lane_errors.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("images:", len(rows))
    for k, n in enumerate(CLASS_NAMES):
        print(f"  {n:12s} precision {precision[k]:.3f}  recall {recall[k]:.3f}  F1 {f1[k]:.3f}  IoU {iou[k]:.3f}")
    print(f"  mean IoU of the two lines {metrics['mean_iou_lines']:.3f}   pixel accuracy {metrics['pixel_accuracy']:.4f}")
    print("saved final_metrics.json and final_lane_errors.csv in", out_dir)


if __name__ == "__main__":
    main()
