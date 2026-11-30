# Part 2 files

Scripts for the U-Net lane detector. The full description, the results and the demo are in the main
[README](../README.md#part-2--robust-lane-detection-with-a-u-net).

| File | What it does |
|------|--------------|
| `prepare_dataset.py` | raw dataset to clean images and masks (0 background, 1 yellow line, 2 white line) |
| `check_masks.py` | picture of images with their masks, to check the labels by eye |
| `train_unet.py` | trains the U-Net (ResNet-18 encoder) |
| `evaluate.py` | compares the Part 1 colour detector and a U-Net on the validation and test images |
| `compare_models.py` | stress test: the colour detector and two U-Nets under bad lighting |
| `models/lane_unet_r18.pt` | final weights |
| `results/` | result tables and pictures |

The dataset is kept outside the repo, for example:

```
~/part2_data/
├── turtlebot3_autorace_dataset_to_fill/   # raw dataset from the course
└── clean/                                 # output of prepare_dataset.py
    ├── train/ (200)   val/ (61)   test/ (14)   # each with images/ and masks/
    └── prepare_report.txt
```

Commands: see "Run (Part 2)" in the main README.
