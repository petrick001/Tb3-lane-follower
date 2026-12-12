# 3. Dataset and training

← [Implementation](02_implementation.md) · [README](../README.md) · next: [Results](04_results.md)

## 3.1 Dataset

The course provides 275 images of 800 x 600 pixels, recorded by the TurtleBot3 camera on the AutoRace track, with
hand-drawn labels of the yellow and the white line (polygons). The images are split into 200 for training, 61 for
validation and 14 for testing.

![Dataset](../media/figures/fig03_dataset.png)

*Figure 3. (a) Number of images per recording scenario (one folder each; the names tell the lighting and the
driving direction) and split. (b) Share of all pixels per class: the lines are only 3.3 % of the pixels.*

| Scenario | train | val | test | total |
|---|---:|---:|---:|---:|
| `bag_lights_off` | 40 | 9 | 6 | 55 |
| `lights_off_inverse` | 22 | 6 | 4 | 32 |
| `lights_on_inverse` | 20 | 5 | 4 | 29 |
| `bag_lights_on` | 21 | 6 | 0 | 27 |
| `circle_lights_off` | 17 | 5 | 0 | 22 |
| `circle_lights_off_inverse` | 16 | 4 | 0 | 20 |
| `circle_ground_lights_on` | 14 | 4 | 0 | 18 |
| `circle_ground_lights_on_inverse` | 13 | 3 | 0 | 16 |
| `circle_ground_lights_off` | 13 | 3 | 0 | 16 |
| `circle_ground_lights_off_inverse` | 13 | 3 | 0 | 16 |
| `bag_lights_on_2` | 11 | 3 | 0 | 14 |
| `circle_lights_on_inverse` | 0 | 5 | 0 | 5 |
| `circle_lights_on` | 0 | 5 | 0 | 5 |
| **total** | 200 | 61 | 14 | 275 |

Two things in this table matter for the interpretation of the results:

- Almost every scenario appears in several splits, so neighbouring frames of the same recording can be in the
  training and in the test set.
- The 14 test images come from only 3 of the 13 scenarios. Two scenarios (10 images) are only in the validation set.

## 3.2 Preparing the data

`part2/prepare_dataset.py` turns the raw dataset into one clean format. It fixes two problems of the raw data:

1. 4 test images were stored in a wrong, nested folder, so their labels were not found.
2. 20 training images were labelled with PNG masks instead of JSON polygons.

The output has one image and one mask per picture; mask value 0 = background, 1 = yellow line, 2 = white line.
10 pictures have no yellow or no white line in the mask (probably the line is out of view); they are listed in the
report file of the script. The `track` polygon (the drivable area) exists in only some of the labels, so it is not
used.

## 3.3 Training

| Setting | Value |
|---|---|
| Model | U-Net, ResNet-18 encoder pretrained on ImageNet, 14.3 M parameters |
| Input size | 384 x 288 pixels |
| Optimiser | AdamW, learning rate 3e-4, weight decay 1e-4, cosine schedule |
| Epochs, batch size | 60, 8 |
| Loss | weighted cross-entropy (weights 1, 4, 4) + Dice loss ([section 1.6](01_method.md#16-part-2-the-u-net)) |
| Model selection | the epoch with the best mean IoU of the two lines on the validation images |
| Random seed | 0 |
| Time | about 2 seconds per epoch on the RTX A4000 (about 2 minutes in total) |

![Training curves](../media/figures/fig04_training_curves.png)

*Figure 4. (a) Training and validation loss. (b) Validation score of the two models; the dots mark the best epoch.
The two models behave almost identically. The gap between training and validation loss (0.22 against 0.40 at the
end) shows that the model fits the training images somewhat better than new ones.*

## 3.4 Augmentation

With 200 training images, the model must learn to ignore everything except the lines. At every step each
training image is changed randomly: mirrored left to right (the classes are colours, so they do not change), a
small rotation, zoom and shift, and changes of brightness and contrast, colour cast, gamma, saturation, floor
glare, blur and noise.

The **final model (v2)** adds one more change: **uneven lighting**. One side of the picture is made darker
and the other brighter, along a random direction, with a soft change or a sharp shadow edge. This imitates a
room where only some lights are on. The first model (v1) was trained without it. Both models are otherwise
identical.

![Augmentations](../media/figures/fig09_augmentations.png)

*Figure 5. Examples of the augmentations. The green ones are the uneven-lighting augmentation of the final model.
In the examples the random settings were chosen so that each effect is clearly visible.*
