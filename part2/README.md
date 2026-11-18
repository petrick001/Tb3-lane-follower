# Part 2 — Robust lane detection (U-Net)

Goal (from the course): improve the robustness of the lane detector against lighting, camera and colour
changes. Camera only, processing on the remote PC, the robot must never leave the lane.

## Folder layout

```
part2/
├── prepare_dataset.py    # raw dataset -> clean images + masks (0 background, 1 yellow, 2 white)
├── check_masks.py        # picture of images with their masks, to check the labels by eye
└── README.md
```

The dataset itself is NOT stored in this repo (too big). Keep it outside, for example:

```
~/part2_data/
├── turtlebot3_autorace_dataset_to_fill/   # raw dataset from the course
└── clean/                                 # output of prepare_dataset.py
    ├── train/ (200 images)   val/ (61)   test/ (14)
    │   ├── images/
    │   └── masks/
    └── prepare_report.txt
```

## Steps

1. Prepare the dataset
   ```
   python3 part2/prepare_dataset.py ~/part2_data/turtlebot3_autorace_dataset_to_fill ~/part2_data/clean
   ```
2. Check the labels by eye
   ```
   python3 part2/check_masks.py ~/part2_data/clean train /tmp/check_train.jpg
   ```
3. Train the U-Net (script to be added)
4. Compare the U-Net with the Part 1 HSV detector on the test images only (script to be added)
5. Plug the best detector into the ROS2 node and test on the robot

## Dataset notes

- 275 images (800x600): 200 train, 61 validation, 14 test.
- Mask classes: 0 background, 1 yellow line, 2 white line. The `track` polygon exists in only some
  labels, so it is not used.
- The lines are about 3% of the pixels, so the loss function must handle this imbalance.
- Problems fixed by `prepare_dataset.py`: 4 test images in a wrong nested folder, and 20 train images
  labelled with PNG masks instead of JSON.
