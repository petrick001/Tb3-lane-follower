"""Prepare the AutoRace dataset for training the lane segmentation model.

What this script does
---------------------
1. Reads the raw dataset (train / validation / test, images + labels).
2. Fixes the problems found in the raw data:
   - 4 test images are stored in a wrong, nested folder (their label is in another folder).
   - 20 train images have their label as a PNG mask instead of a JSON file.
3. Writes ONE clean format that the training script can read:
       OUTPUT/train/images/NAME.png   and   OUTPUT/train/masks/NAME.png
       OUTPUT/val/...                 OUTPUT/test/...
   In every mask:  0 = background,  1 = yellow line,  2 = white line.
4. Writes a report (prepare_report.txt) with counts and the images whose labels look incomplete.

Usage (from the repo folder):
    python3 part2/prepare_dataset.py  RAW_DATASET_DIR  OUTPUT_DIR
Example:
    python3 part2/prepare_dataset.py ~/part2_data/turtlebot3_autorace_dataset_to_fill ~/part2_data/clean
"""
import json
import os
import shutil
import sys

import cv2
import numpy as np

# The raw folder is called "validation"; we write it as "val" (shorter).
SPLITS = {"train": "train", "validation": "val", "test": "test"}

# Number written into the mask for each class name found in the JSON files.
# The polygon called "track" (drivable area) exists in only some images, so we do not use it.
CLASS_VALUE = {"yellow_line": 1, "white_line": 2}


def json_to_mask(json_path, height, width):
    """Draw the polygons of a JSON label file into a mask image."""
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)

    mask = np.zeros((height, width), dtype=np.uint8)   # all background (0) at the start
    for shape in data["shapes"]:
        value = CLASS_VALUE.get(shape["label"])
        if value is None:                               # "track" or unknown name: skip it
            continue
        points = np.array(shape["points"], dtype=np.float32).round().astype(np.int32)
        cv2.fillPoly(mask, [points], int(value))        # fill the polygon with the class value
    return mask


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)

    raw_dir = os.path.expanduser(sys.argv[1])
    out_dir = os.path.expanduser(sys.argv[2])

    report = []                 # lines written to prepare_report.txt
    incomplete = []             # images with no yellow or no white in the mask
    total_pixels = np.zeros(3, dtype=np.int64)

    for raw_split, split in SPLITS.items():
        image_root = os.path.join(raw_dir, raw_split, "images")
        label_root = os.path.join(raw_dir, raw_split, "labels")

        os.makedirs(os.path.join(out_dir, split, "images"), exist_ok=True)
        os.makedirs(os.path.join(out_dir, split, "masks"), exist_ok=True)

        used_labels = set()
        from_json = from_png = skipped = 0

        # Walk through every PNG image of this split, in every sub-folder.
        for folder, _, files in sorted(os.walk(image_root)):
            for file_name in sorted(files):
                if not file_name.endswith(".png"):
                    continue
                stem = file_name[:-4]
                # IMPORTANT: use only the INNERMOST folder name. This fixes the 4 test images
                # that sit in a nested folder: their label is found by the inner name.
                inner_folder = os.path.basename(folder)

                image_path = os.path.join(folder, file_name)
                json_path = os.path.join(label_root, inner_folder, stem + ".json")
                png_path = os.path.join(label_root, inner_folder, stem + ".png")

                image = cv2.imread(image_path)
                height, width = image.shape[:2]

                if os.path.exists(json_path):
                    mask = json_to_mask(json_path, height, width)
                    used_labels.add(json_path)
                    from_json += 1
                elif os.path.exists(png_path):
                    mask = cv2.imread(png_path, cv2.IMREAD_UNCHANGED)
                    if mask.ndim == 3:                  # safety: keep a single channel
                        mask = mask[:, :, 0]
                    used_labels.add(png_path)
                    from_png += 1
                else:
                    skipped += 1
                    report.append(f"NO LABEL, skipped: {split}/{inner_folder}/{stem}")
                    continue

                if mask.shape != image.shape[:2]:
                    report.append(f"SIZE MISMATCH, skipped: {split}/{inner_folder}/{stem}")
                    skipped += 1
                    continue

                name = f"{inner_folder}__{stem}"        # unique file name for the output
                cv2.imwrite(os.path.join(out_dir, split, "images", name + ".png"), image)
                cv2.imwrite(os.path.join(out_dir, split, "masks", name + ".png"), mask)

                # Count the pixels per class, and note images with a missing line.
                counts = np.bincount(mask.ravel(), minlength=3)[:3]
                total_pixels += counts
                if counts[1] == 0 or counts[2] == 0:
                    which = "yellow" if counts[1] == 0 else "white"
                    incomplete.append(f"{split}/{name}  (no {which} line in the mask)")

        # Labels that were never matched to an image (should be none after the fix).
        for folder, _, files in os.walk(label_root):
            for file_name in files:
                path = os.path.join(folder, file_name)
                if path not in used_labels:
                    report.append(f"LABEL WITHOUT IMAGE: {raw_split}/{os.path.basename(folder)}/{file_name}")

        saved = len(os.listdir(os.path.join(out_dir, split, "images")))
        print(f"{split:5s}: {saved} images saved  (labels from JSON: {from_json}, from PNG: {from_png}, skipped: {skipped})")

    share = total_pixels / total_pixels.sum() * 100
    print(f"pixels: background {share[0]:.1f}%  yellow {share[1]:.2f}%  white {share[2]:.2f}%")
    print(f"images with a missing yellow or white line: {len(incomplete)}")

    with open(os.path.join(out_dir, "prepare_report.txt"), "w", encoding="utf-8") as f:
        f.write("Problems found while preparing the dataset\n\n")
        f.write("\n".join(report) if report else "none")
        f.write("\n\nImages whose mask has no yellow or no white line (check these by eye):\n")
        f.write("\n".join(incomplete) if incomplete else "none")
        f.write("\n")
    print("report written to", os.path.join(out_dir, "prepare_report.txt"))


if __name__ == "__main__":
    main()
