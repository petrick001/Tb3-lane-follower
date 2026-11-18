"""Compare the Part 1 HSV detector with the trained U-Net on the validation and test images.

What is compared
----------------
The robot steers with ONE number: the lane error (-1 .. +1, where 0 = lane centre is in the
middle of the image). So we compare that number.

  - "truth"  : the lane error computed from the hand-made masks of the dataset
  - "HSV"    : the lane error of the Part 1 detector (colour thresholds)
  - "U-Net"  : the lane error computed from the masks predicted by the U-Net

All three use exactly the same rule to go from lines to lane error (the rule of the Part 1 code),
so the only difference is HOW the lines are found.

Usage (from the repo folder, with the (lane_unet) environment active):
    python part2/evaluate.py --data ~/part2_data/clean --weights part2/runs/unet_r18/best.pt \
                             --out part2/runs/unet_r18
"""
import argparse
import csv
import dataclasses
import os
import sys
import time

import cv2
import numpy as np
import torch

# This file is in part2/, the Part 1 detector is in the package folder one level up.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tb3_lane_follower.lane_detector import DetectorParams, detect, _line_x   # noqa: E402
from train_unet import UNetResNet18, IMAGENET_MEAN, IMAGENET_STD               # noqa: E402

BAD_ERROR = 0.15      # a frame counts as "bad" when its lane error is wrong by more than this
PROC_WIDTH, PROC_HEIGHT = 320, 240     # size used by the Part 1 detector for its measurements


def lane_error_from_masks(yellow, white, params):
    """Turn a yellow mask and a white mask (values 0 / 255, size 240 x 320) into a lane error.

    These are the same steps as the end of detect() in lane_detector.py.
    Returns (error, mode). error is None when no line is found.
    """
    h, w = yellow.shape
    band_top, band_bottom = int(h * params.band_top), int(h * params.band_bottom)

    yellow_x = _line_x(yellow[band_top:band_bottom], params.min_pixels)
    white_x = _line_x(white[band_top:band_bottom], params.min_pixels)

    # The two lines must be in the right left / right order for the driving direction.
    if yellow_x is not None and white_x is not None:
        in_order = yellow_x < white_x if params.yellow_on_left else white_x < yellow_x
        if not in_order:
            if np.count_nonzero(yellow[band_top:band_bottom]) >= np.count_nonzero(white[band_top:band_bottom]):
                white_x = None
            else:
                yellow_x = None

    half = params.half_lane * w
    sign = 1.0 if params.yellow_on_left else -1.0
    if yellow_x is not None and white_x is not None:
        centre, mode = (yellow_x + white_x) / 2.0, "both"
    elif yellow_x is not None:
        centre, mode = yellow_x + sign * half, "yellow"
    elif white_x is not None:
        centre, mode = white_x - sign * half, "white"
    else:
        return None, "none"
    error = float(np.clip((centre - w / 2.0) / (w / 2.0), -1.0, 1.0))
    return error, mode


def yellow_is_on_left(name, truth_mask):
    """Decide the driving direction of an image: yellow on the left (normal) or on the right (inverse)."""
    ys, xs = np.nonzero(truth_mask == 1)
    ws, wxs = np.nonzero(truth_mask == 2)
    if len(xs) > 0 and len(wxs) > 0:
        return xs.mean() < wxs.mean()
    return "inverse" not in name          # only one line visible: use the folder name


def unet_masks(model, bgr, width, height, device):
    """Run the U-Net on one image. Returns the yellow and white masks (0 / 255) at 320 x 240."""
    small = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(rgb.transpose(2, 0, 1).copy()).unsqueeze(0).to(device)
    with torch.no_grad():
        predicted = model(tensor).argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
    predicted = cv2.resize(predicted, (PROC_WIDTH, PROC_HEIGHT), interpolation=cv2.INTER_NEAREST)
    return (predicted == 1).astype(np.uint8) * 255, (predicted == 2).astype(np.uint8) * 255


def summarise(rows, method):
    """Numbers for one method, using only the images where the truth has a lane."""
    with_truth = [r for r in rows if r["truth_error"] is not None]
    found = [r for r in with_truth if r[method + "_error"] is not None]
    differences = np.array([abs(r[method + "_error"] - r["truth_error"]) for r in found])
    bad = int((differences > BAD_ERROR).sum()) + (len(with_truth) - len(found))
    return {
        "images": len(with_truth),
        "lane found": len(found),
        "mean error": float(differences.mean()) if len(found) else float("nan"),
        "95% of frames below": float(np.percentile(differences, 95)) if len(found) else float("nan"),
        "bad frames": bad,
    }


def main():
    parser = argparse.ArgumentParser(description="Compare the HSV detector and the U-Net")
    parser.add_argument("--data", required=True, help="clean dataset folder")
    parser.add_argument("--weights", required=True, help="best.pt made by train_unet.py")
    parser.add_argument("--out", default="part2/runs/unet_r18", help="folder for the results")
    args = parser.parse_args()

    data_dir = os.path.expanduser(args.data)
    out_dir = os.path.expanduser(args.out)
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(os.path.expanduser(args.weights), map_location=device, weights_only=True)
    width, height = checkpoint["width"], checkpoint["height"]
    model = UNetResNet18(pretrained=False).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    print(f"device: {device}   network input: {width}x{height}   best epoch: {checkpoint['epoch']}")

    base_params = DetectorParams()
    rows = []
    time_hsv, time_unet = [], []

    for split in ("val", "test"):
        image_dir = os.path.join(data_dir, split, "images")
        mask_dir = os.path.join(data_dir, split, "masks")
        for name in sorted(os.listdir(image_dir)):
            bgr = cv2.imread(os.path.join(image_dir, name))
            truth = cv2.imread(os.path.join(mask_dir, name), cv2.IMREAD_UNCHANGED)

            params = dataclasses.replace(base_params, yellow_on_left=yellow_is_on_left(name, truth))

            # --- truth: the hand-made masks, shrunk to 320 x 240 ---
            truth_small = cv2.resize(truth, (PROC_WIDTH, PROC_HEIGHT), interpolation=cv2.INTER_NEAREST)
            truth_error, truth_mode = lane_error_from_masks(
                (truth_small == 1).astype(np.uint8) * 255, (truth_small == 2).astype(np.uint8) * 255, params)

            # --- Part 1 HSV detector ---
            start = time.time()
            hsv_result = detect(bgr, params, draw=False)
            time_hsv.append(time.time() - start)

            # --- U-Net ---
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.time()
            yellow, white = unet_masks(model, bgr, width, height, device)
            unet_error, unet_mode = lane_error_from_masks(yellow, white, params)
            if device.type == "cuda":
                torch.cuda.synchronize()
            time_unet.append(time.time() - start)

            rows.append({"split": split, "image": name, "truth_error": truth_error, "truth_mode": truth_mode,
                         "hsv_error": hsv_result.error, "hsv_mode": hsv_result.mode,
                         "unet_error": unet_error, "unet_mode": unet_mode})

    # The first few images are slower (warm-up), so they are left out of the timing.
    ms_hsv = 1000 * float(np.mean(time_hsv[3:]))
    ms_unet = 1000 * float(np.mean(time_unet[3:]))

    # --- print and save the comparison ---
    lines = []
    for label, subset in (("VALIDATION", [r for r in rows if r["split"] == "val"]),
                          ("TEST", [r for r in rows if r["split"] == "test"])):
        lines.append(f"\n{label} images (lane error is wrong by more than {BAD_ERROR} = bad frame)")
        lines.append(f"{'':22s}{'images':>8s}{'found':>8s}{'mean err':>10s}{'95% below':>11s}{'bad frames':>12s}")
        for method, title in (("hsv", "Part 1 HSV detector"), ("unet", "U-Net")):
            s = summarise(subset, method)
            lines.append(f"{title:22s}{s['images']:8d}{s['lane found']:8d}{s['mean error']:10.3f}"
                         f"{s['95% of frames below']:11.3f}{s['bad frames']:12d}")
    lines.append(f"\ntime per image: HSV {ms_hsv:.1f} ms    U-Net {ms_unet:.1f} ms (on {device.type})")
    text = "\n".join(lines)
    print(text)

    with open(os.path.join(out_dir, "comparison.txt"), "w") as f:
        f.write(text + "\n")
    with open(os.path.join(out_dir, "results.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("\nsaved comparison.txt and results.csv in", out_dir)


if __name__ == "__main__":
    main()
