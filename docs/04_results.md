# 4. Results

← [Dataset and training](03_dataset_and_training.md) · [README](../README.md) · next: [Limitations](05_limitations.md)

Three detectors are compared: the **Part 1 colour detector**, **U-Net v1** (without the uneven-lighting augmentation)
and **U-Net v2** (final). All numbers come from the scripts in `part2/` and `analysis/`; the commands are in
[6. Reproduce](06_reproduce.md).

## 4.1 Measures

- **IoU** (intersection over union) of a class: the pixels that are correct for that class, divided by all pixels
  that are that class in the prediction or in the label. 1.0 is perfect. It is strict for thin lines: a shift of
  one or two pixels already costs a lot.
- **Lane error:** the number that steers the robot ([section 1.3](01_method.md#13-from-the-lines-to-one-number-the-lane-error)).
  The *truth* is computed from the hand-made labels with the same rule. A detector's **mistake** is the difference
  to the truth; a lane that is not found counts as the worst mistake (2.0).
- **Bad frame:** a picture whose mistake is larger than 0.15 (that is 15 % of half the image width).

## 4.2 Pixel accuracy

Scores kept during training, on the 61 validation images (mean IoU of the two lines at the best epoch):

| Model | IoU yellow | IoU white | Mean IoU | Best epoch |
|---|---:|---:|---:|---:|
| U-Net v1 | 0.721 | 0.676 | 0.698 | 45 |
| U-Net v2 (final) | 0.718 | 0.676 | 0.697 | 52 |

Detailed scores of the final model on all 75 validation and test images (at the network size of 384 x 288):

| Class | Precision | Recall | F1 | IoU |
|---|---:|---:|---:|---:|
| background | 0.995 | 0.994 | 0.994 | 0.989 |
| yellow line | 0.822 | 0.876 | 0.848 | 0.736 |
| white line | 0.847 | 0.799 | 0.822 | 0.698 |

Pixel accuracy is 0.989, which is not informative alone, because 97 % of the pixels are background. (The IoU values
of this table are higher than the validation scores above because the 14 test images are included.)

![Confusion matrix](../media/figures/fig07_confusion_matrix.png)

*Figure 6. (a) Pixel confusion matrix of the final model. (b) Per-class scores.*

What the confusion matrix shows:

- **Yellow and white are almost never confused** with each other (0.0 % and 0.2 % of the line pixels). The
  errors are between a line and the background.
- 12.4 % of the yellow pixels and 20.0 % of the white pixels are predicted as background: thin parts, edges and
  far-away pieces of the line are missed. For yellow, precision (0.82) is lower than recall (0.88), so the lines
  tend to be drawn slightly too thick; for white, recall (0.80) is lower than precision (0.85), so they tend to be
  slightly too thin.

## 4.3 Lane error on the dataset

| Images | Method | Mean error | 95 % of frames below | Bad frames |
|---|---|---:|---:|---:|
| Validation (61) | Part 1 colour detector | 0.059 | 0.178 | 5 |
| | U-Net v1 | 0.012 | 0.034 | 0 |
| | U-Net v2 (final) | 0.013 | 0.041 | 0 |
| Test (14) | Part 1 colour detector | 0.241 | 1.065 | 5 |
| | U-Net v1 | 0.011 | 0.028 | 0 |
| | U-Net v2 (final) | 0.013 | 0.031 | 0 |

![Scatter](../media/figures/fig08_lane_error_scatter.png)

*Figure 7. Detected against true lane error for the 75 validation and test images. A point on the diagonal is a
perfect detection; the grey band is the 0.15 limit. The colour detector has several outliers where it reports an
error of -0.6 to -1.0 although the truth is close to 0: the robot would steer hard to the wrong side.*

![Failures](../media/figures/fig10_hsv_failures.png)

*Figure 8. The four images where the colour detector is furthest from the truth. In the third column the red and
blue regions are what the colour detector marks as yellow and white line. Bright reflections and light areas are
marked as white line. In the last column the U-Net finds the lines in the same pictures.*

## 4.4 Stress test: worse lighting on purpose

The dataset has no pictures with only some lights on, so the lighting of all 75 validation and test images was made
worse in a fixed, repeatable way: the left half or the right half darkened to 30 %, the whole picture darkened to
30 %, and a bright reflection on the floor (a different random spot for every picture). Script: `part2/compare_models.py`.

| Condition | Part 1 colour detector | U-Net v1 | U-Net v2 (final) |
|---|---:|---:|---:|
| original | 10 / 0.093 | 0 / 0.012 | 0 / 0.013 |
| left half dark | 22 / 0.141 | 0 / 0.013 | 0 / 0.013 |
| right half dark | 40 / 0.317 | 0 / 0.012 | 0 / 0.013 |
| whole image dark | 31 / 0.690 | 0 / 0.013 | 0 / 0.013 |
| floor glare | 7 / 0.064 | 0 / 0.012 | 0 / 0.013 |

*Bad frames out of 75 / mean mistake.*

![Stress ECDF](../media/figures/fig05_stress_ecdf.png)

*Figure 9. Share of the 75 pictures whose lane error is correct within x (cumulative distribution; a curve further
to the left is better). The dotted line is the 0.15 limit. When the whole picture is dark the colour detector finds
no lane at all in 23 of the 75 pictures (the curve ends at the right edge).*

![Stress summary](../media/figures/fig06_stress_summary.png)

*Figure 10. Bad frames and mean mistake per condition.*

## 4.5 Discussion

1. **U-Net against colour detector.** On the same images, the U-Net's lane error is about 0.013 on average and it
   never produced a bad frame, in the normal pictures and in all four lighting stress conditions. The colour
   detector has 10 bad frames on the normal pictures and up to 40 out of 75 when the lighting is made worse.
2. **U-Net v1 against v2.** No measurable difference in any of these tests. The uneven-lighting augmentation
   did not change the dataset scores, and the first model already passed the stress test. So these results do
   **not** show that the augmentation helps. (The stress test also favours v2 slightly, because v2 was trained with a similar change.)
3. **Where the U-Net is weak.** It misses thin and far-away pieces of the lines (Figure 6). This matters little
   for steering, because the lane error uses only the band close to the robot, but it limits the IoU to about 0.70.

## 4.6 On the robot

The final model drove the track in both directions in uneven lighting.

Normal direction (yellow line on the left), GIF at 2x speed:

![Normal direction](../media/part2_unet_track_normal.gif)

Reverse direction (yellow line on the right; the node needs `yellow_on_left` set to `false`):

![Reverse direction](../media/part2_unet_track_reverse.gif)

Detection view in rqt (red: yellow line, blue: white line, green dot: lane centre; the text shows the lines
found, the lane error `err`, the forward speed `v` and the turning speed `w`, updated for every image):

![rqt view](../media/part2_unet_rqt.gif)

An informal run in which the robot left the lane (the model version and the speed were not recorded):

![Informal run](../media/part2_unet_fail_track.gif)

Full-length videos at real speed are in [`media/`](../media). In the informal run, the white line leaves the camera's
view in a curve; with only one line visible the lane centre is a fixed distance from it (section 1.3), which is
wrong in a tight curve, and the robot steers from side to side and leaves the lane.

**What was and was not measured on the robot.** We have videos and informal observations: with the first model the
robot followed the track with all lights on and with all lights off, but in a partly lit room it drifted toward the
yellow line in a curve; with the final model the run in that room was completed. We did **not** count laps or
time them, so there is no statistic from the robot, and the stress test shows no difference between the two models,
so the cause of the difference between the two runs is not established.
