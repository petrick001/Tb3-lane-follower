# Tb3-lane-follower — Robotics Project

Camera-only autonomous lane following for a TurtleBot3 (ROS2 Humble, Ubuntu 22.04).

| Part | Topic | Status |
|------|-------|--------|
| Part 1 | Lane following between a yellow and a white line | Done |
| Part 2 | Robust lane detection with a U-Net | Done |

---

# Part 1 — Lane following

Yellow line on the LEFT, white line on the RIGHT; the robot drives between them.
All image processing runs on the remote PC (not the Pi).

```
Pi camera --/camera/image_raw/compressed--> [lane_follower node on PC] --/cmd_vel--> TurtleBot3
```

## Demo

Robot following the line on the track (the GIFs are shown at 2x speed, full length):

![Robot following the line](media/part1_robot_on_track.gif)

Camera view of the robot in rqt (the raw image that the detector receives):

![Camera view](media/part1_rqt_view.gif)

Detection view in rqt, second run (red = yellow line, blue = white line, green dot = lane centre):

![Detection view](media/part1_rqt_view_2.gif)

Full-length videos at real speed: [robot on track](media/part1_robot_on_track.mp4) · [camera view](media/part1_rqt_view.mp4)

## How it works

1. `lane_detector.py` – brightness normalisation, HSV thresholds for yellow/white below the horizon,
   glare-blob removal, largest connected piece per colour, lane centre in a band near the bottom.
2. `controller.py` – PD steering on the lane-centre error; slows down in corrections.
3. `lane_follower_node.py` – ROS2 wiring, watchdog (stops if no images / lane lost), debug image.

## Hardware

- TurtleBot3 Burger with Raspberry Pi and Pi camera (ov5647)
- A PC running ROS2 Humble on the same network as the robot

## Requirements

**PC** (declared in `package.xml`)
- Ubuntu 22.04 with ROS2 Humble
- `rclpy`, `sensor_msgs`, `geometry_msgs`, `ros2launch`
- `python3-opencv`, `python3-numpy`
- `python3-pytest` (only for the unit tests)

**Raspberry Pi**
- TurtleBot3 bringup (`turtlebot3_bringup`)
- `camera_ros` for the Pi camera

Install the PC dependencies with rosdep (run after cloning, see below):

```
rosdep install --from-paths src --ignore-src -r -y
```

## Install (PC)

```
mkdir -p ~/robotics_ws/src && cd ~/robotics_ws/src
git clone https://github.com/petrick001/Tb3-lane-follower.git tb3_lane_follower
cd ~/robotics_ws
rosdep install --from-paths src --ignore-src -r -y
colcon build --packages-select tb3_lane_follower
source install/setup.bash
```

Run `source install/setup.bash` in every new terminal (or after each rebuild).

## Network setup

The Pi and the PC must use the **same** `ROS_DOMAIN_ID`. This README uses `30`; pick your own
(0–101) if others share your network, and use it in every terminal below.

## Run

Open one terminal per step and keep them open. Start in this order.

**1. Robot bringup (Pi, over ssh)**

```
ssh ubuntu@<PI_IP_ADDRESS>
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=30
export TURTLEBOT3_MODEL=burger
export LDS_MODEL=LDS-01
ros2 launch turtlebot3_bringup robot.launch.py
```

**2. Camera (Pi, second ssh terminal)**

```
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=30
ros2 run camera_ros camera_node --ros-args -p format:=BGR888
```

**3. Check the images arrive (PC)**

```
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=30
ros2 topic hz /camera/image_raw/compressed
```

**4. Lane follower (PC)**

```
pkill -f lane_follower
cd ~/robotics_ws
source /opt/ros/humble/setup.bash && source install/setup.bash
export ROS_DOMAIN_ID=30
ros2 launch tb3_lane_follower lane_follower.launch.py
```

Use `pkill` first so that no old copy is running: duplicate nodes send zero commands and the robot will not move.

First test: add `enabled:=false` to the launch command (the robot cannot move, detection only).
Put the wheels off the ground before enabling the movement. Stop any time with Ctrl+C
(the node sends a zero command on exit).

**5. See the detection (PC, optional)**

```
ros2 param set /lane_follower show_window true
```

**Stop:** Ctrl+C in the lane follower terminal, then the camera, then the bringup.

If your camera has no compressed topic: set `use_compressed: false` and
`image_topic: /camera/image_raw` in `config/lane_follower.yaml`.

## Viewer and debug image

The debug image (`/lane_follower/debug_image`) is sent only every 3rd camera frame, so a slow
viewer cannot delay the steering. Change it with the `debug_every` parameter (1 = every frame).
Use only one viewer at a time (`rqt` or `show_window`). If the robot still stops because of late
images, raise the timeout:

```
ros2 param set /lane_follower image_timeout 1.5
```

## Live tuning (no rebuild)

All tunable parameters and their defaults are in `config/lane_follower.yaml`.

```
ros2 param set /lane_follower kp 1.5        # steering gain
ros2 param set /lane_follower v_max 0.15    # top speed (m/s)
ros2 param set /lane_follower white_v_min 150
```

| Symptom                                         | Change                                                                      |
| ----------------------------------------------- | --------------------------------------------------------------------------- |
| Turns the wrong way                             | check `yellow_on_left`; sign of the error is tested in `test/test_logic.py` |
| Oscillates left-right                           | lower `kp`, raise `kd`, raise `smooth` toward 0.3                           |
| Reacts too slowly in curves                     | raise `kp`, lower `v_max`                                                   |
| Misses the white line                           | lower `white_v_min`; check the debug image                                  |
| Sees white where there is none (windows, tiles) | raise `white_v_min`, raise `roi_top`                                        |
| Drives off when only one line is visible        | tune `half_lane` (half lane width / image width)                            |

## Unit tests (no robot needed)

```
python3 -m pytest test/ -q
```



---

# Part 2 — Robust lane detection with a U-Net

**Goal (from the course):** make the lane detector robust against lighting, camera and colour changes,
using only the camera, with all processing on the remote PC, and without ever leaving the lane.

**Approach:** the Part 1 detector finds the lines with colour thresholds, and these break when the
light changes. In Part 2 a neural network (a U-Net) labels every pixel of the camera image as
*background*, *yellow line* or *white line*. Everything else is unchanged: the same rule turns the two
lines into one lane error, and the same PD controller steers. So the only difference between Part 1 and
Part 2 is how the lines are found, and the two can be compared fairly.

```
camera image --> U-Net --> yellow / white line masks --> lane error --> PD controller --> /cmd_vel
```

![Pipeline](media/figures/fig01_pipeline.png)

**Result in one sentence.** On 75 validation and test images the U-Net's lane error is 0.013 on average, with no
bad frame (an error above 0.15) in the normal pictures or in four conditions with worse lighting; the Part 1 colour
detector has 10 bad frames in the normal pictures and up to 40 out of 75 when the lighting is worse. These are
results on the dataset: on the robot we have videos and informal observations, not counted laps (see the limitations).

**Documentation:** [1. Method](docs/01_method.md) · [2. Implementation](docs/02_implementation.md) ·
[3. Dataset and training](docs/03_dataset_and_training.md) · [4. Results](docs/04_results.md) ·
[5. Limitations](docs/05_limitations.md) · [6. Reproduce](docs/06_reproduce.md)

![Robot's eye view](media/figures/fig02_eye_view_geometry.png)

*How the lane error is measured: only the green band near the robot is used. The lane centre c is the midpoint of the
two lines (a) or, with one line visible, a fixed distance from it (b). The error e is the distance of c from the
image axis. Equations: [docs/01_method.md](docs/01_method.md#13-from-the-lines-to-one-number-the-lane-error).*

## Demo

The final U-Net in uneven lighting (some lights on, some off). The GIFs are shown at 2x speed, full length.

Normal direction (yellow line on the left):

![U-Net, normal direction](media/part2_unet_track_normal.gif)

Reverse direction (yellow line on the right). In this direction the node must be told that the yellow
line is on the right: `ros2 param set /lane_follower yellow_on_left false` (see "Run" below).

![U-Net, reverse direction](media/part2_unet_track_reverse.gif)

Detection view in rqt (red = yellow line, blue = white line, green dot = lane centre; the text shows
which lines are found and the lane error):

![Detection view](media/part2_unet_rqt.gif)

Full-length videos at real speed: [normal direction](media/part2_unet_track_normal.mp4) ·
[reverse direction](media/part2_unet_track_reverse.mp4) · [detection view](media/part2_unet_rqt.mp4)

### An informal run where the robot left the lane

This was one extra run (the model version and the speed setting were not recorded), shown because it
explains the main weakness of the system. In the last seconds the white line leaves the camera's view in
the curve. With only one line visible, the node estimates the lane centre at a fixed distance from that
line, which is wrong in a tight curve. The mode in the rqt text then flips between `yellow` and `white`,
the lane error jumps to +1 or -1, and the robot steers from side to side and leaves the lane.

![Informal run, top view](media/part2_unet_fail_track.gif)

![Informal run, detection view](media/part2_unet_fail_rqt.gif)

Full-length videos: [top view](media/part2_unet_fail_track.mp4) · [detection view](media/part2_unet_fail_rqt.mp4)

## Dataset

The course provides 275 images (800x600) with hand-drawn labels of the yellow and the white line:
200 for training, 61 for validation and 14 for testing. `part2/prepare_dataset.py` fixes two problems in
the raw data (4 test images stored in a wrong folder, and 20 training images labelled with PNG masks
instead of JSON polygons) and writes one clean format: mask value 0 = background, 1 = yellow line,
2 = white line. The lines cover only about 3% of the pixels, so the loss has to handle this imbalance.
10 images have no yellow or no white line in the mask, probably because the line is out of view.
The dataset itself is not stored in this repository.

![Dataset](media/figures/fig03_dataset.png)

*Images per recording scenario and split, and the share of pixels per class (the lines are only 3.3 % of the pixels).
The splits share scenarios, and the test images come from only 3 of the 13 scenarios.*

## Model and training

- **Model:** U-Net with a ResNet-18 encoder pretrained on ImageNet, 14.3 million parameters,
  input 384x288 pixels. The final weights are in `part2/models/lane_unet_r18.pt` (57 MB).
- **Training:** 60 epochs, batch size 8, AdamW (learning rate 3e-4, cosine schedule). Loss = cross-entropy
  (the two line classes count 4 times more than the background) + Dice loss. The epoch with the best
  validation score is kept. About 2 seconds per epoch on the lab PC (RTX A4000).
- **Augmentation:** flips, small rotation, zoom and shift; brightness and contrast, colour cast, gamma,
  saturation, floor glare, blur and noise. The final model (v2) adds an *uneven lighting* augmentation:
  one side of the picture is darker than the other, with a soft change or a sharp shadow edge, to imitate a
  room where only some lights are on. The first model (v1) was trained without it.

![Augmentations](media/figures/fig09_augmentations.png)

*Examples of the augmentations (the green ones are the uneven-lighting augmentation of the final model).*

![Training curves](media/figures/fig04_training_curves.png)

*Training and validation loss, and the validation score, of the two models. They behave almost identically.*

## Results

### Pixel overlap on the validation images

| Model | IoU yellow | IoU white | Mean IoU |
|-------|-----------:|----------:|---------:|
| U-Net v1 | 0.721 | 0.676 | 0.698 |
| U-Net v2 (final) | 0.718 | 0.676 | 0.697 |

The two models are equal. Example predictions (image | true mask | predicted mask):
[part2/results/val_predictions_light.jpg](part2/results/val_predictions_light.jpg)

![Confusion matrix](media/figures/fig07_confusion_matrix.png)

*Pixel confusion matrix and per-class scores of the final model on the 75 validation and test images. Yellow and white
are almost never confused with each other; the errors are thin and edge pixels of a line predicted as background.*

### Lane error on the dataset

The robot steers with one number, the lane error (-1 to +1). We compare each method's lane error with the
one computed from the hand-made labels with the same rule. A frame is *bad* when the error is wrong by more
than 0.15 or no lane is found.

| Images | Method | Mean error | 95% of frames below | Bad frames |
|--------|--------|-----------:|--------------------:|-----------:|
| Validation (61) | Part 1 colour detector | 0.059 | 0.178 | 5 |
| | U-Net v1 | 0.012 | 0.034 | 0 |
| | U-Net v2 (final) | 0.013 | 0.041 | 0 |
| Test (14) | Part 1 colour detector | 0.241 | 1.065 | 5 |
| | U-Net v1 | 0.011 | 0.028 | 0 |
| | U-Net v2 (final) | 0.013 | 0.031 | 0 |

Time per image on the RTX A4000: colour detector 3.9 ms, U-Net 6.9 ms. The camera delivers about
16 images per second (one every 62 ms), so neither is a bottleneck.

![Lane error scatter](media/figures/fig08_lane_error_scatter.png)

*Detected against true lane error. The U-Net is on the diagonal; the colour detector has outliers of -0.6 to -1.0
where the truth is close to 0 (the robot would steer hard to the wrong side).*

![Failures of the colour detector](media/figures/fig10_hsv_failures.png)

*The four images where the colour detector is furthest from the truth: bright reflections and light areas are marked
as white line (third column). The U-Net finds the lines in the same pictures (last column).*

### Stress test: bad lighting on purpose

The dataset has no "only some lights on" pictures, so we made the lighting worse in a fixed, repeatable
way on all 75 validation and test images (bad frames out of 75 / mean error):

| Condition | Part 1 colour detector | U-Net v1 | U-Net v2 (final) |
|-----------|-----------------------:|---------:|-----------------:|
| original | 10 / 0.093 | 0 / 0.012 | 0 / 0.013 |
| left half dark | 22 / 0.141 | 0 / 0.013 | 0 / 0.013 |
| right half dark | 40 / 0.317 | 0 / 0.012 | 0 / 0.013 |
| whole image dark | 31 / 0.690 | 0 / 0.013 | 0 / 0.013 |
| floor glare | 7 / 0.064 | 0 / 0.012 | 0 / 0.013 |

![Stress test](part2/results/stress_test/stress_test.jpg)

![Stress test, cumulative curves](media/figures/fig05_stress_ecdf.png)

*Share of the 75 pictures whose lane error is correct within x (a curve further to the left is better; the dotted line is
the 0.15 limit).*

![Stress test, summary](media/figures/fig06_stress_summary.png)

The colour detector breaks under bad lighting and the U-Net does not. The two U-Nets are not different in
this test, so it does not show that the uneven-lighting augmentation helps. (The test also favours v2 a
little, because v2 was trained with a similar change.) Script: `part2/compare_models.py`.

### On the robot

The final model drove the track in both directions in uneven lighting (videos above). With the first
model the robot followed the track with all lights on and with all lights off, but in a partly lit room it
drifted toward the yellow line in a curve; with the final model the run in that room was completed. These
are informal observations, not a counted experiment (see the limitations).

## Limitations

- The training, validation and test images come from the same recording sessions, so neighbouring frames
  can be in both sets, and the test set has only 14 images. On a new day or in new lighting the numbers
  are probably worse. The "truth" lane error is computed from the same labels with the same rule.
- The stress test is synthetic. We did not count laps, so there is no lap statistic and no measured
  difference between the two U-Nets on the robot.
- When only one line is visible, the lane centre is estimated at a fixed distance from it
  (`half_lane`). This is wrong in tight curves and is the failure shown in the informal run above.
- Thin line pieces far away in the image are sometimes missed.
- The speed was not optimised: there was no systematic lap timing.

## Part 2 files

| File | What it does |
|------|--------------|
| `part2/prepare_dataset.py` | raw dataset to clean images and masks |
| `part2/check_masks.py` | picture of images with their masks, to check the labels by eye |
| `part2/train_unet.py` | trains the U-Net |
| `part2/evaluate.py` | compares the colour detector and a U-Net on the validation and test images |
| `part2/compare_models.py` | stress test with bad lighting |
| `part2/models/lane_unet_r18.pt` | final weights |
| `part2/results/` | result tables and pictures |
| `analysis/compute_final_metrics.py` | confusion matrix and lane errors of the final model |
| `analysis/make_figures.py` | makes all figures in `media/figures/` from the data and the results |
| `docs/` | method, implementation, dataset and training, results, limitations, how to reproduce |
| `tb3_lane_follower/unet_detector.py` | the U-Net detector used by the ROS2 node |

## Run (Part 2)

**PyTorch environment** (once; needs a NVIDIA GPU for fast training):

```
python3 -m venv --without-pip --system-site-packages ~/venvs/lane_unet
source ~/venvs/lane_unet/bin/activate
curl -sS https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip.py && python /tmp/get-pip.py
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
```

**Train and evaluate** (with the environment active, from the repo folder; the dataset is kept outside the repo):

```
python part2/prepare_dataset.py ~/part2_data/turtlebot3_autorace_dataset_to_fill ~/part2_data/clean
python part2/train_unet.py --data ~/part2_data/clean --out part2/runs/unet_r18_light
python part2/evaluate.py --data ~/part2_data/clean --weights part2/runs/unet_r18_light/best.pt --out part2/runs/unet_r18_light
```

**Drive with the U-Net.** Start the robot bringup and the camera as in Part 1, then:

```
ros2 launch tb3_lane_follower lane_follower.launch.py detector:=unet
```

- `detector:=hsv` (the default) is the Part 1 detector.
- The weights default to `part2/models/lane_unet_r18.pt` in `~/robotics_ws/src/tb3_lane_follower`. For another
  place use `unet_weights:=/full/path/to/weights.pt`.
- The node finds PyTorch in `~/venvs/lane_unet` by itself (parameter `torch_site_packages`), so the
  environment does not need to be active in the ROS terminal.
- First test without moving: add `enabled:=false`.
- Driving the track in the **reverse** direction (yellow line on the right):
  `ros2 param set /lane_follower yellow_on_left false`

## Authors

Theodore Petrick Reimmer & Muhammad Waqas Ahsan

## Acknowledgements

Prof J. Rodriguez and Raphael Duverne. The training dataset of Part 2 (`turtlebot3_autorace_dataset_to_fill`) was provided by the course.



