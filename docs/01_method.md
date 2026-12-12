# 1. Method

← [README](../README.md) · next: [Implementation](02_implementation.md)

## 1.1 Problem

A TurtleBot3 Burger must drive along a lane marked by a yellow line and a white line, **using only its
camera**, with all processing on a remote PC. The camera is a Raspberry Pi camera (800 x 600 pixels,
about 16 images per second over Wi-Fi). In the normal driving direction the yellow line is on the robot's
left and the white line on its right; in the reverse direction they are swapped.

The project has two parts that share everything except the way the lines are found:

| | Part 1 | Part 2 |
|---|---|---|
| Finding the lines | colour thresholds in HSV space | a trained U-Net |
| Lane error and steering | same | same |
| Goal | follow the lane | stay robust when light, camera or colours change |

## 1.2 Pipeline

![Pipeline](../media/figures/fig01_pipeline.png)

*Figure 1. The detector can be switched with the launch argument `detector:=hsv` or `detector:=unet`. The
two detectors return the same kind of result, so the rest of the system does not change.*

## 1.3 From the lines to one number: the lane error

![Eye view](../media/figures/fig02_eye_view_geometry.png)

*Figure 2. The robot's eye view. Only the green measurement band is used for steering. The frames are from the
dataset and the lines are the hand-made labels. (a) Both lines are visible. (b) Only the yellow line is
visible.*

All measurements are made on the image reduced to a width of $W = 320$ and a height of $H = 240$ pixels.

**Position of a line.** In the measurement band (rows from $0.66\,H$ to $0.97\,H$) the mask of one colour is cut
into connected pieces. The piece with the largest area is kept, if it has at least 40 pixels, and the
**median x of its pixels** is the line position: $x_y$ for the yellow line and $x_w$ for the white line.
Small scattered pieces (noise, tile edges) are ignored, because a painted line is one long piece.

**Order check.** If both lines are found but in the wrong left-to-right order for the driving direction, the line
with fewer pixels in the band is discarded.

**Lane centre $c$.** With the yellow line on the left ($s = +1$; $s = -1$ for the reverse direction) and
$h = 0.28$ (parameter `half_lane`, half the lane width as a fraction of the image width):

$$
c =
\begin{cases}
\dfrac{x_y + x_w}{2} & \text{both lines found}\\[2mm]
x_y + s\,h\,W & \text{only the yellow line found}\\[1mm]
x_w - s\,h\,W & \text{only the white line found}
\end{cases}
$$

**Lane error.** The distance of the lane centre from the image axis, scaled to $[-1, 1]$:

$$
e = \operatorname{clip}\!\left(\frac{c - W/2}{W/2},\,-1,\,1\right)
$$

$e > 0$ means that the lane centre is to the right of the robot, so the robot must turn right. For the robot runs,
a small constant shift $\delta$ (parameter `center_shift`) can move the target position away from the yellow line:
the controller receives $\operatorname{clip}(e + s\,\delta,\,-1,\,1)$ instead of $e$. With $\delta = 0$ nothing changes.
If no line is found,
there is no lane error and the safety logic of [section 2.3](02_implementation.md#23-safety-logic) takes over.

## 1.4 Controller

The error is first smoothed with an exponential average, and then a PD law gives the turning speed $\omega$ and
the forward speed $v$ (parameters in the table below):

$$
\bar e_k = \alpha\, e_k + (1-\alpha)\,\bar e_{k-1}
$$

$$
\omega = \operatorname{clip}\!\bigl(-(k_p\,\bar e + k_d\,\dot{\bar e}),\,-\omega_{max},\,\omega_{max}\bigr)
$$

$$
v = \max\!\bigl(v_{min},\; v_{max}\,(1 - \sigma\,\min(1, |\bar e|))\bigr)
$$

where $\dot{\bar e}$ is the change of $\bar e$ between two images divided by the time between them.

| Symbol | Parameter | Default | Meaning |
|---|---|---:|---|
| $\alpha$ | `smooth` | 0.5 | weight of the new error in the average |
| $k_p$ | `kp` | 1.2 | proportional gain (rad/s per unit of error) |
| $k_d$ | `kd` | 0.15 | derivative gain |
| $\omega_{max}$ | `w_max` | 1.0 rad/s | limit of the turning speed |
| $v_{max}$ | `v_max` | 0.10 m/s | speed on straights |
| $v_{min}$ | `v_min` | 0.04 m/s | lowest speed in strong corrections |
| $\sigma$ | `slowdown` | 0.8 | share of the speed lost when the smoothed error is 1 |

The robot slows down when the error is large, which gives it more time to correct.

The table lists the defaults of the code, which are also the values of the evaluation in
[4. Results](04_results.md). For the robot runs, `config/lane_follower.yaml` sets other values, tuned by hand on the
track: $v_{max} = 0.20$ m/s, `band_top` = 0.74 (the band is then 0.74 $H$ to 0.97 $H$) and `center_shift` = 0.08.

## 1.5 Part 1: the colour detector

The Part 1 detector works on the image reduced to 320 pixels wide and blurred slightly, in HSV colour space:

1. **Brightness normalisation.** The value (brightness) channel below the horizon is stretched so that its 5th
   and 99.5th percentiles map to 0 and 255. If the picture has almost no contrast, no white line is trusted.
2. **Thresholds.** *Yellow*: hue 15 to 40, saturation of at least 70 and normalised value of at least 70.
   *White*: saturation of at most 70 and normalised value of at least 165. A floor on the raw value (55)
   rejects noise in black areas, and everything above $0.55\,H$ is ignored.
3. **Clean-up.** A 3 x 3 opening removes specks, and white regions thicker than 31 pixels are removed, because a
   painted line is thin while a window or a reflection is not.
4. The line positions are then measured as in section 1.3.

It needs no training and runs in about 4 ms, but its thresholds are fixed, so a change of light moves the colours
out of the expected range (see [results](04_results.md)).

## 1.6 Part 2: the U-Net

A **U-Net** gives a class for every pixel: *background* (0), *yellow line* (1) or *white line* (2).

- **Encoder:** the first layers and the four stages of a ResNet-18 pretrained on ImageNet. Each stage halves the
  image size and finds more abstract features (64, 64, 128, 256, 512 channels).
- **Decoder:** four steps; each one enlarges the result (bilinear interpolation), joins it with the output of the
  encoder stage of the same size (a *skip connection*, which gives back the fine detail that thin lines need)
  and applies two 3 x 3 convolutions with batch normalisation and ReLU.
- **Head:** a 1 x 1 convolution gives three scores per pixel; the class with the highest score is chosen.
- **Size:** 14.3 million parameters; input 384 x 288 pixels (width and height must be multiples of 32).

**Loss.** The lines cover only about 3 % of the pixels, so a model that predicts "background" everywhere would
already be 97 % correct. The loss therefore combines a weighted cross-entropy (the two line classes count 4 times
more than the background) with a Dice loss on the two line classes:

$$
\mathcal{L} = \mathcal{L}_{CE}^{(w = [1,4,4])} + \frac{1}{2}\sum_{c \in \{1,2\}}\left(1 - \frac{2\sum_i p_{i,c}\,t_{i,c} + 1}{\sum_i p_{i,c} + \sum_i t_{i,c} + 1}\right)
$$

with $p_{i,c}$ the predicted probability and $t_{i,c}$ the true label (0 or 1) of class $c$ at pixel $i$.

**Why this model.** It is small enough to run in about 7 ms on the lab PC (the camera delivers an image every
62 ms), the pretrained encoder helps with only 200 training images, and the skip connections keep thin lines
sharp. Training details are in [3. Dataset and training](03_dataset_and_training.md).
