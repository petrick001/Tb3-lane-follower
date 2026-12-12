# 5. Limitations and future work

← [Results](04_results.md) · [README](../README.md) · next: [Reproduce](06_reproduce.md)

## 5.1 Limitations

**Evaluation**

- **The splits overlap in recording scenario** ([Figure 3](03_dataset_and_training.md#31-dataset)). Neighbouring
  frames of one recording can be in the training and in the test set, and the 14 test images come from only 3 of
  the 13 scenarios. The numbers are therefore probably better than they would be on a new day, with new lighting
  or a different camera mounting. Two scenarios (10 images) are only in the validation set, and the U-Net still had
  no bad frame there, which is encouraging but not a proof.
- **The truth is made from the same labels.** The lane error "truth" comes from the hand-made masks, so errors in
  the labelling are not measured. 10 images have a mask without one of the lines.
- **The stress test is synthetic.** Darkening half a picture is not the same as real uneven lighting, and the
  final model was trained with a similar change, so the test favours it slightly.
- **Model selection and test.** The best epoch was chosen on the validation images; the test images were not used
  for that, but with only 14 of them, the test numbers are noisy.

**Robot**

- **No lap statistics.** We have videos and informal observations on the robot, but laps were not counted or
  timed. The difference between the two U-Net versions was seen in single runs, and the dataset tests do not show it.
- **One robot, one track, one room.** Nothing is known about other tracks, other cameras or outdoor light.
- **Tuned values were not evaluated on the dataset.** The dataset results were measured with the code defaults
  (measurement band 0.66 to 0.97, no shift). The configuration used on the robot later changed `band_top` to 0.74, added
  `center_shift` = 0.08 and raised `v_max` to 0.20 m/s, chosen by hand on the track, and no experiment compares them.
- **Speed.** The speed was raised by hand and not optimised; some earlier runs used other values that were not recorded.

**Method**

- **One visible line.** When only one line is in view, the lane centre is placed at a fixed distance from it
  (`half_lane` = 0.28 of the image width). In a tight curve the true distance is different, and the robot can
  steer wrongly. This is the failure shown in the informal run ([section 4.6](04_results.md#46-on-the-robot)).
- **Thin and far line pieces are missed** (12 % of the yellow and 20 % of the white pixels are predicted as
  background). This hardly matters for the lane error, which uses only the band near the robot, but it limits
  the pixel scores to an IoU of about 0.70.
- **No memory in time.** Every image is processed on its own; only the lane error is smoothed.
- **Small training set.** 200 images; the model relies on a pretrained encoder and on augmentation.

## 5.2 Future work

1. **Remember the lane width.** When both lines were visible a moment ago, use their measured distance instead of
   the fixed `half_lane` when only one line is visible. This targets the main failure of the system.
2. **Measure the robot.** Count and time laps in every lighting condition and both directions, and log how often both
   lines are found. This turns the videos into numbers and would show whether the two U-Nets really differ.
3. **More and more varied labelled data**, especially with real partial lighting, and a test set recorded on
   a different day.
4. **Use time.** Track the lines over several images, or predict ahead in curves.
5. **Speed.** Raise `v_max` step by step with the safer lane estimate, and time the laps.
