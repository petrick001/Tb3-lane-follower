"""Make one picture that shows images with their masks on top, to check the labels by eye.

Yellow-ish overlay = yellow line mask, blue overlay = white line mask.

Usage (from the repo folder):
    python3 part2/check_masks.py  CLEAN_DATASET_DIR  SPLIT  OUTPUT_JPG
Example:
    python3 part2/check_masks.py ~/part2_data/clean val /tmp/check_val.jpg
"""
import os
import random
import sys

import cv2
import numpy as np

NUMBER_OF_IMAGES = 12          # how many images in the picture (3 rows x 4 columns)
TILE_WIDTH, TILE_HEIGHT = 320, 240


def main():
    if len(sys.argv) != 4:
        print(__doc__)
        sys.exit(1)

    dataset_dir, split, output_path = os.path.expanduser(sys.argv[1]), sys.argv[2], os.path.expanduser(sys.argv[3])
    image_dir = os.path.join(dataset_dir, split, "images")
    mask_dir = os.path.join(dataset_dir, split, "masks")

    names = sorted(os.listdir(image_dir))
    random.seed(0)                                      # same pictures every time
    names = random.sample(names, min(NUMBER_OF_IMAGES, len(names)))

    tiles = []
    for name in names:
        image = cv2.imread(os.path.join(image_dir, name))
        mask = cv2.imread(os.path.join(mask_dir, name), cv2.IMREAD_UNCHANGED)

        colour = np.zeros_like(image)
        colour[mask == 1] = (0, 255, 255)               # yellow line (BGR colours)
        colour[mask == 2] = (255, 0, 0)                 # white line
        overlay = cv2.addWeighted(image, 0.6, colour, 0.9, 0)

        tile = cv2.resize(overlay, (TILE_WIDTH, TILE_HEIGHT))
        cv2.putText(tile, name[-12:-4], (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        tiles.append(tile)

    while len(tiles) % 4 != 0:                          # fill the last row with black tiles
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
    cv2.imwrite(output_path, np.vstack(rows))
    print("saved", output_path)


if __name__ == "__main__":
    main()
