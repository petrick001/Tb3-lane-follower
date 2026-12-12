# 6. Reproduce

← [Limitations](05_limitations.md) · [README](../README.md)

The tests were run on Ubuntu 22.04 with ROS 2 Humble, Python 3.10 and an NVIDIA RTX A4000 (16 GB).
Training also works on a CPU, but takes much longer.

## 6.1 Environment

```
python3 -m venv --without-pip --system-site-packages ~/venvs/lane_unet
source ~/venvs/lane_unet/bin/activate
curl -sS https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip.py && python /tmp/get-pip.py
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install matplotlib pandas        # only for analysis/make_figures.py
```

(`requirements.txt` lists the Python packages.) The ROS 2 package itself is built as in Part 1:
`cd ~/robotics_ws && colcon build --packages-select tb3_lane_follower`.

## 6.2 Data

Download the course dataset (`turtlebot3_autorace_dataset_to_fill`) and keep it outside the repository:

```
python part2/prepare_dataset.py ~/part2_data/turtlebot3_autorace_dataset_to_fill ~/part2_data/clean
python part2/check_masks.py ~/part2_data/clean train ~/part2_data/check_train.jpg   # look at the labels
```

Expected: 200 train, 61 val and 14 test images saved, and class shares of 96.7 % / 1.86 % / 1.41 %.

## 6.3 Training and evaluation

```
python part2/train_unet.py --data ~/part2_data/clean --out part2/runs/unet_r18_light
python part2/evaluate.py --data ~/part2_data/clean --weights part2/runs/unet_r18_light/best.pt --out part2/runs/unet_r18_light
python part2/compare_models.py --data ~/part2_data/clean --weights-a part2/runs/unet_r18/best.pt --name-a "U-Net v1" \
    --weights-b part2/runs/unet_r18_light/best.pt --name-b "U-Net v2 (light)" --out part2/results/stress_test
```

Training takes about 2 minutes on the RTX A4000. Expected: a best validation IoU of about 0.70. The random seed
is fixed, but GPU calculations are not exactly repeatable, so small differences are normal. `compare_models.py`
needs the weights of the first model (v1), which are **not stored in the repository**. The final weights (v2) are in
`part2/models/lane_unet_r18.pt`. To reproduce v1, remove the call `add_uneven_light(image)` from `augment()` in
`part2/train_unet.py` and train again.

## 6.4 Metrics and figures of the documentation

```
python analysis/compute_final_metrics.py --data ~/part2_data/clean --weights part2/models/lane_unet_r18.pt --out part2/results/final
python analysis/make_figures.py --data ~/part2_data/clean --weights part2/models/lane_unet_r18.pt \
    --results part2/results --out media/figures
```

The first script writes the confusion matrix and the lane errors of the 75 validation and test images; expected
for the final model: mean IoU of the two lines 0.717, yellow 0.736 and white 0.698. The second one makes all figures
in `media/figures/` from the result files, the dataset and the weights.

## 6.5 On the robot

Start the bringup on the Pi, then the camera, as in Part 1. Then, on the PC:

```
ros2 launch tb3_lane_follower lane_follower.launch.py detector:=unet enabled:=false   # detect only, safe
ros2 launch tb3_lane_follower lane_follower.launch.py detector:=unet                   # drive
ros2 param set /lane_follower yellow_on_left false                                      # reverse direction
```

The weights default to `part2/models/lane_unet_r18.pt` (use `unet_weights:=/path/to/weights.pt` for another place).
Watch the result in `rqt` with the topic `/lane_follower/debug_image`.
