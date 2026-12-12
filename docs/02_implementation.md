# 2. Implementation

← [Method](01_method.md) · [README](../README.md) · next: [Dataset and training](03_dataset_and_training.md)

## 2.1 Software structure

```
tb3_lane_follower/
├── tb3_lane_follower/
│   ├── lane_detector.py        Part 1 colour detector, returns a LaneResult (error, line positions, mode)
│   ├── unet_detector.py        Part 2 U-Net detector, returns the same LaneResult
│   ├── controller.py           PD controller (pure Python, unit-tested)
│   └── lane_follower_node.py   ROS 2 node: images in, /cmd_vel out, watchdog, debug image
├── launch/lane_follower.launch.py   launch arguments: enabled, detector, unet_weights
├── config/lane_follower.yaml        all parameters with their default values
├── part2/                           dataset preparation, training, evaluation (offline tools)
├── analysis/                        metrics and figures of this documentation
└── test/test_logic.py               unit tests of the lane error and the controller
```

The offline tools (`part2/`, `analysis/`) are not part of the ROS package; they only need Python and PyTorch.

## 2.2 ROS 2 interfaces

| Direction | Topic | Type | Notes |
|---|---|---|---|
| in | `/camera/image_raw/compressed` | `sensor_msgs/CompressedImage` | sensor-data QoS (`image_topic`, `use_compressed`) |
| out | `/cmd_vel` | `geometry_msgs/Twist` | linear x = $v$, angular z = $\omega$ |
| out | `/lane_follower/debug_image` | `sensor_msgs/Image` | detected lines, band and lane centre drawn on the 320-pixel image; sent every 3rd image (`debug_every`) |

The image is processed in the callback of the image subscription, so the node uses the images as they arrive
(about 16 per second) and needs no fixed loop rate.

**Live parameters.** All detector and controller parameters can be changed while the robot runs, without a
restart, for example `ros2 param set /lane_follower v_max 0.15`. The most useful ones:

| Parameter | Default | Effect |
|---|---:|---|
| `enabled` | true | `false`: detect only, the robot never moves (first test) |
| `detector` | `hsv` | `hsv` (Part 1) or `unet` (Part 2) |
| `unet_weights` | (launch default) | path of the trained weights |
| `yellow_on_left` | true | `false` for the reverse driving direction |
| `band_top`, `band_bottom` | 0.74, 0.97 | measurement band (fractions of the image height); the code default of `band_top` is 0.66 |
| `center_shift` | 0.08 | small constant shift of the target position; positive: away from the yellow line (both directions) |
| `half_lane` | 0.28 | distance used when only one line is visible |
| `kp`, `kd`, `smooth` | 1.2, 0.15, 0.5 | steering gains and smoothing |
| `v_max` | 0.20 m/s | speed on straights (the code default is 0.10 m/s) |
| `debug_every` | 3 | send the debug image every Nth frame |

The complete list is in `config/lane_follower.yaml`. The values `band_top`, `center_shift` and `v_max` in that file were
tuned by hand on the track; the dataset results of this documentation were measured with the code defaults.

## 2.3 Safety logic

- **Watchdog.** A timer runs every 0.1 s. If no image has arrived for `image_timeout` = 0.6 s, a zero command
  is published and the robot stops.
- **Lane lost.** When no line is found, the last command is kept for `lost_hold_frames` = 5 images; after that the
  robot stops (or turns slowly toward the side where the lane was last seen, if `lost_recover_w` is set).
- **Shutdown.** When the node ends (Ctrl+C), it publishes a zero command first.
- **Detect-only mode.** With `enabled:=false` the node processes images and shows the debug view but sends only
  zero commands.

## 2.4 Using the U-Net in the node

`detector:=unet` loads `UNetDetector` (file `unet_detector.py`) once at start-up. It reads the weights, moves the
model to the GPU, and runs one dummy prediction so that the slow first call happens before the robot drives. For
each image it resizes to the training size (384 x 288), predicts the class map, resizes the map to 320 x 240 with
nearest-neighbour interpolation (so the class numbers stay intact) and applies the same line-position and
lane-error rules as the colour detector ([section 1.3](01_method.md#13-from-the-lines-to-one-number-the-lane-error)).

PyTorch is installed in its own Python environment (`~/venvs/lane_unet`), not in the system Python that ROS uses.
The node adds that environment to its search path at the front, because PyTorch needs newer versions of some small
libraries (for example `sympy`) than the system provides. If `detector` is `hsv`, PyTorch is never imported.

## 2.5 Timing

Time per image on the lab PC (RTX A4000), including pre- and post-processing, measured in
`part2/evaluate.py`:

| Detector | Time per image |
|---|---:|
| Part 1 colour detector | 3.9 ms |
| U-Net | 6.9 ms |

The camera delivers an image about every 62 ms, so the detection is not the limit; the speed of the robot is.
