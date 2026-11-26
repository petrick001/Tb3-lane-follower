"""Stress test: Part 1 HSV detector against two trained U-Nets, under lighting problems.

The dataset has no "only some lights on" pictures, so on the normal images both U-Nets look the
same. Here we make the lighting worse ON PURPOSE, in a fixed and repeatable way, and measure how
far each method's lane error is from the truth (the lane error made from your hand labels):

    original            the picture as it is
    left half dark      the left half is darkened to 30% (a lamp is off on that side)
    right half dark     the right half is darkened to 30%
    whole image dark    the whole picture at 30% (all lights off)
    floor glare         a bright reflection on the floor (a different random spot for every picture)

All 75 validation and test images are used, in every condition.
Note: the second U-Net was trained with a similar kind of lighting change, so this test favours it
a little. The real test is the robot on the track.

Outputs (in --out):
    stress_test.txt   the table
    stress_test.csv   every number, per picture
    stress_test.jpg   the pictures where the first U-Net makes the biggest mistakes compared to the second

Usage (from the repo folder, with the (lane_unet) environment active):
    python part2/compare_models.py --data ~/part2_data/clean \
        --weights-a part2/runs/unet_r18/best.pt --name-a "U-Net v1" \
        --weights-b part2/runs/unet_r18_light/best.pt --name-b "U-Net v2 (light)" \
        --out part2/results/stress_test
"""
import argparse
import csv
import dataclasses
import os
import random
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tb3_lane_follower.lane_detector import DetectorParams, detect       # noqa: E402
from train_unet import UNetResNet18, add_glare                            # noqa: E402
from evaluate import (lane_error_from_masks, yellow_is_on_left, unet_masks,   # noqa: E402
                      BAD_ERROR, PROC_WIDTH, PROC_HEIGHT)


# =============================================================================
# The lighting problems
# =============================================================================
def darken_side(image, side, factor):
    """Multiply one side of the picture by `factor` (0.3 = much darker). Soft edge in the middle."""
    height, width = image.shape[:2]
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)
    ramp = np.clip((x - 0.4) / 0.2, 0.0, 1.0)            # 0 on the left ... 1 on the right
    amount = 1.0 - ramp if side == "left" else ramp       # 1 = full darkening
    gain = 1.0 - (1.0 - factor) * amount
    return np.clip(image.astype(np.float32) * gain[None, :, None], 0, 255).astype(np.uint8)


def make_conditions(index):
    """The conditions, as functions image -> image. `index` makes the glare spot repeatable."""
    def glare(image):
        random.seed(1000 + index)                         # same spot every time we run the test
        return add_glare(image)

    return {
        "original": lambda image: image,
        "left half dark": lambda image: darken_side(image, "left", 0.3),
        "right half dark": lambda image: darken_side(image, "right", 0.3),
        "whole image dark": lambda image: np.clip(image.astype(np.float32) * 0.3, 0, 255).astype(np.uint8),
        "floor glare": glare,
    }


# =============================================================================
# Loading the models and measuring
# =============================================================================
def load_model(path, device):
    checkpoint = torch.load(os.path.expanduser(path), map_location=device, weights_only=True)
    model = UNetResNet18(pretrained=False).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, checkpoint["width"], checkpoint["height"]


def lane_mistake(error, truth_error):
    """How wrong a method is. A lane that was not found counts as the worst mistake (2.0)."""
    if truth_error is None:
        return None
    return 2.0 if error is None else abs(error - truth_error)


def overlay_tile(picture, yellow, white, title):
    """Small picture with the yellow line drawn red and the white line drawn blue, plus a title."""
    tile = picture.copy()
    tile[yellow > 0] = (0, 0, 255)
    tile[white > 0] = (255, 120, 0)
    return put_title(tile, title)


def put_title(tile, title):
    cv2.rectangle(tile, (0, 0), (tile.shape[1], 20), (0, 0, 0), -1)
    cv2.putText(tile, title, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
    return tile


def main():
    parser = argparse.ArgumentParser(description="Stress test: HSV and two U-Nets under bad lighting")
    parser.add_argument("--data", required=True, help="clean dataset folder")
    parser.add_argument("--weights-a", required=True)
    parser.add_argument("--name-a", default="U-Net v1")
    parser.add_argument("--weights-b", required=True)
    parser.add_argument("--name-b", default="U-Net v2")
    parser.add_argument("--out", default="part2/results/stress_test")
    parser.add_argument("--rows", type=int, default=6, help="number of pictures in the result picture")
    args = parser.parse_args()

    data_dir = os.path.expanduser(args.data)
    out_dir = os.path.expanduser(args.out)
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_a, wa, ha = load_model(args.weights_a, device)
    model_b, wb, hb = load_model(args.weights_b, device)
    methods = ["Part 1 HSV", args.name_a, args.name_b]

    base_params = DetectorParams()
    records = []                         # one entry per (picture, condition)
    index = 0

    for split in ("val", "test"):
        image_dir = os.path.join(data_dir, split, "images")
        mask_dir = os.path.join(data_dir, split, "masks")
        for name in sorted(os.listdir(image_dir)):
            original = cv2.imread(os.path.join(image_dir, name))
            truth = cv2.imread(os.path.join(mask_dir, name), cv2.IMREAD_UNCHANGED)
            params = dataclasses.replace(base_params, yellow_on_left=yellow_is_on_left(name, truth))

            truth_small = cv2.resize(truth, (PROC_WIDTH, PROC_HEIGHT), interpolation=cv2.INTER_NEAREST)
            truth_error, _ = lane_error_from_masks((truth_small == 1).astype(np.uint8) * 255,
                                                   (truth_small == 2).astype(np.uint8) * 255, params)

            for condition, change in make_conditions(index).items():
                picture = change(original)
                hsv = detect(picture, params, draw=True)
                ya, wa_mask = unet_masks(model_a, picture, wa, ha, device)
                yb, wb_mask = unet_masks(model_b, picture, wb, hb, device)
                error_a, _ = lane_error_from_masks(ya, wa_mask, params)
                error_b, _ = lane_error_from_masks(yb, wb_mask, params)

                records.append({
                    "split": split, "image": name, "condition": condition, "truth_error": truth_error,
                    "mistake": [lane_mistake(hsv.error, truth_error),
                                lane_mistake(error_a, truth_error),
                                lane_mistake(error_b, truth_error)],
                    "tiles": (picture, hsv.debug, (ya, wa_mask), (yb, wb_mask)),
                })
            index += 1

    # ------------------------------------------------------------------ the table
    lines = [f"Stress test on {index} validation and test images. Bad frame = lane error wrong by more than "
             f"{BAD_ERROR} (or no lane found).\n",
             f"{'condition':20s}" + "".join(f"{m[:24]:>26s}" for m in methods),
             f"{'':20s}" + f"{'bad frames   mean error':>26s}" * 3]
    for condition in make_conditions(0).keys():
        rows = [r for r in records if r["condition"] == condition and r["truth_error"] is not None]
        text = f"{condition:20s}"
        for k in range(3):
            mistakes = np.array([r["mistake"][k] for r in rows])
            text += f"{int((mistakes > BAD_ERROR).sum()):>14d}/{len(rows):<3d}{mistakes.mean():>8.3f}   "
        lines.append(text)
    table = "\n".join(lines)
    print(table)
    with open(os.path.join(out_dir, "stress_test.txt"), "w") as f:
        f.write(table + "\n")

    with open(os.path.join(out_dir, "stress_test.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "image", "condition"] + [f"mistake {m}" for m in methods])
        for r in records:
            writer.writerow([r["split"], r["image"], r["condition"]] + [f"{v:.4f}" for v in r["mistake"]])

    # ------------------------------------------------------------ the picture of the mistakes
    # Choose the pictures where the first U-Net is much worse than the second one.
    usable = [r for r in records if r["truth_error"] is not None and r["condition"] != "original"]
    usable.sort(key=lambda r: r["mistake"][1] - r["mistake"][2], reverse=True)
    chosen = usable[:args.rows]
    if not chosen:
        return

    picture_rows = []
    for r in chosen:
        picture, hsv_debug, (ya, wa_m), (yb, wb_m) = r["tiles"]
        small = cv2.resize(picture, (PROC_WIDTH, PROC_HEIGHT), interpolation=cv2.INTER_AREA)
        tiles = [put_title(small.copy(), r["condition"]),
                 put_title(hsv_debug.copy(), f"HSV  mistake {r['mistake'][0]:.2f}"),
                 overlay_tile(small, ya, wa_m, f"{args.name_a[:18]}  {r['mistake'][1]:.2f}"),
                 overlay_tile(small, yb, wb_m, f"{args.name_b[:18]}  {r['mistake'][2]:.2f}")]
        picture_rows.append(np.hstack(tiles))
    cv2.imwrite(os.path.join(out_dir, "stress_test.jpg"), np.vstack(picture_rows))
    print("\nsaved stress_test.txt, stress_test.csv and stress_test.jpg in", out_dir)


if __name__ == "__main__":
    main()
