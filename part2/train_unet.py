"""Train a U-Net (ResNet-18 encoder) to find the yellow and white lane lines.

Input : the clean dataset made by prepare_dataset.py
        DATA/train/images, DATA/train/masks, DATA/val/images, DATA/val/masks
        (mask values: 0 = background, 1 = yellow line, 2 = white line)
Output: OUT/best.pt             the weights with the best validation score
        OUT/history.csv         loss and score of every epoch
        OUT/val_predictions.jpg picture: image | true mask | predicted mask

Usage (from the repo folder, with the (lane_unet) environment active):
    python3 part2/train_unet.py --data ~/part2_data/clean --out part2/runs/unet_r18
First test run (a few seconds, only checks that everything works):
    python3 part2/train_unet.py --data ~/part2_data/clean --out /tmp/quick_run --quick
"""
import argparse
import csv
import os
import random
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

# The mean and standard deviation that the pretrained ResNet expects (RGB order).
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

NUM_CLASSES = 3   # 0 background, 1 yellow line, 2 white line


# =============================================================================
# 1. DATA: loading the images and changing them randomly (augmentation)
# =============================================================================
def add_glare(image):
    """Add 1 or 2 soft bright spots on the lower half, like light reflecting on the floor."""
    height, width = image.shape[:2]
    glare = np.zeros((height, width), dtype=np.float32)
    for _ in range(random.randint(1, 2)):
        centre = (random.randint(0, width - 1), random.randint(int(height * 0.4), height - 1))
        axes = (random.randint(width // 10, width // 3), random.randint(height // 20, height // 6))
        cv2.ellipse(glare, centre, axes, random.randint(0, 180), 0, 360, 1.0, -1)
    glare = cv2.GaussianBlur(glare, (0, 0), width / 25.0)          # make the edges soft
    strength = random.uniform(40, 140)
    result = image.astype(np.float32) + glare[:, :, None] * strength
    return np.clip(result, 0, 255).astype(np.uint8)


def add_uneven_light(image):
    """Make one side of the picture darker and the other side brighter, like a room with only some lights on.

    A smooth brightness map goes from dark to bright along a random direction. Sometimes the change is
    soft, sometimes it is sharp (like the edge of a shadow).
    """
    height, width = image.shape[:2]
    angle = random.uniform(0, 2 * np.pi)                      # direction of the change
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
    position = (xs / width - 0.5) * np.cos(angle) + (ys / height - 0.5) * np.sin(angle)
    position = (position - position.min()) / (position.max() - position.min() + 1e-6)   # 0 ... 1

    if random.random() < 0.5:                                 # sharp change: a shadow edge
        edge = random.uniform(0.3, 0.7)
        steepness = random.uniform(5, 25)
        position = 1.0 / (1.0 + np.exp(-steepness * (position - edge)))

    dark = random.uniform(0.25, 0.8)                          # brightness factor of the dark side
    bright = random.uniform(1.0, 1.4)                         # brightness factor of the bright side
    gain = dark + (bright - dark) * position
    return np.clip(image.astype(np.float32) * gain[:, :, None], 0, 255).astype(np.uint8)


def augment(image, mask):
    """Randomly change one training image (and its mask) so the model sees many conditions.

    First the SHAPE changes (applied to image AND mask, so they stay aligned),
    then the LIGHT and COLOUR change (applied to the image only).
    """
    height, width = image.shape[:2]

    # --- shape: flip, small rotation, small zoom, small shift ----------------
    if random.random() < 0.5:
        image = image[:, ::-1].copy()          # mirror left <-> right
        mask = mask[:, ::-1].copy()            # (classes are colours, so they do not change)

    angle = random.uniform(-5, 5)
    scale = random.uniform(0.9, 1.1)
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, scale)
    matrix[0, 2] += random.uniform(-0.05, 0.05) * width
    matrix[1, 2] += random.uniform(-0.05, 0.05) * height
    image = cv2.warpAffine(image, matrix, (width, height), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REFLECT)
    mask = cv2.warpAffine(mask, matrix, (width, height), flags=cv2.INTER_NEAREST,
                          borderMode=cv2.BORDER_REFLECT)   # NEAREST keeps the values 0, 1, 2

    # --- light and colour (image only) ---------------------------------------
    image = image.astype(np.float32)

    if random.random() < 0.8:                  # brightness and contrast
        image = image * random.uniform(0.5, 1.5) + random.uniform(-40, 40)

    if random.random() < 0.5:                  # colour cast: warm or cold light
        image = image * np.array([random.uniform(0.85, 1.15) for _ in range(3)], dtype=np.float32)

    image = np.clip(image, 0, 255).astype(np.uint8)

    if random.random() < 0.5:                  # only some lights on: one side darker
        image = add_uneven_light(image)

    if random.random() < 0.5:                  # exposure (gamma)
        gamma = random.uniform(0.6, 1.6)
        table = (np.arange(256) / 255.0) ** gamma * 255.0
        image = cv2.LUT(image, table.astype(np.uint8))

    if random.random() < 0.4:                  # less or more colourful
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * random.uniform(0.6, 1.3), 0, 255)
        image = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    if random.random() < 0.3:                  # glare on the floor
        image = add_glare(image)

    if random.random() < 0.3:                  # blur (camera out of focus or moving)
        image = cv2.GaussianBlur(image, (0, 0), random.uniform(0.5, 1.5))

    if random.random() < 0.3:                  # noise
        noise = np.random.normal(0, random.uniform(3, 10), image.shape)
        image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return image, mask


class LaneDataset(torch.utils.data.Dataset):
    """Gives the training loop one (image, mask) pair at a time."""

    def __init__(self, split_dir, width, height, train, limit=None):
        self.image_dir = os.path.join(split_dir, "images")
        self.mask_dir = os.path.join(split_dir, "masks")
        self.names = sorted(os.listdir(self.image_dir))
        if limit:
            self.names = self.names[:limit]
        self.width = width
        self.height = height
        self.train = train                      # True -> use augmentation

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        name = self.names[index]
        image = cv2.imread(os.path.join(self.image_dir, name))                       # BGR
        mask = cv2.imread(os.path.join(self.mask_dir, name), cv2.IMREAD_UNCHANGED)   # 0 / 1 / 2

        # Shrink both to the size the network uses. The mask must use NEAREST so it keeps 0, 1, 2.
        image = cv2.resize(image, (self.width, self.height), interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask, (self.width, self.height), interpolation=cv2.INTER_NEAREST)

        if self.train:
            image, mask = augment(image, mask)

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        image = (image - IMAGENET_MEAN) / IMAGENET_STD
        image = torch.from_numpy(image.transpose(2, 0, 1).copy())    # height x width x 3 -> 3 x height x width
        mask = torch.from_numpy(mask.astype(np.int64))
        return image, mask


# =============================================================================
# 2. MODEL: U-Net with a ResNet-18 encoder
# =============================================================================
class DoubleConv(nn.Module):
    """Two 3x3 convolutions, each followed by batch normalisation and ReLU."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNetResNet18(nn.Module):
    """Encoder = ResNet-18 (finds features, image gets smaller).
    Decoder = upsampling steps that rebuild a full-size mask, using 'skip' links from the encoder.
    The image width and height must be multiples of 32.
    """

    def __init__(self, num_classes=NUM_CLASSES, pretrained=True):
        super().__init__()
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = torchvision.models.resnet18(weights=weights)

        # Encoder: pieces of the ResNet. The comments give the size of each output.
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)   # 64 channels, 1/2 size
        self.pool = backbone.maxpool
        self.layer1 = backbone.layer1      # 64 channels,  1/4 size
        self.layer2 = backbone.layer2      # 128 channels, 1/8 size
        self.layer3 = backbone.layer3      # 256 channels, 1/16 size
        self.layer4 = backbone.layer4      # 512 channels, 1/32 size

        # Decoder: each step joins the upsampled result with the matching encoder output.
        self.decode3 = DoubleConv(512 + 256, 256)
        self.decode2 = DoubleConv(256 + 128, 128)
        self.decode1 = DoubleConv(128 + 64, 64)
        self.decode0 = DoubleConv(64 + 64, 32)
        self.head = nn.Conv2d(32, num_classes, 1)    # one score per class for every pixel

    @staticmethod
    def up_and_join(x, skip):
        """Make x as big as the skip picture, then stack them on top of each other."""
        x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        return torch.cat([x, skip], dim=1)

    def forward(self, image):
        size = image.shape[2:]
        x0 = self.stem(image)
        x1 = self.layer1(self.pool(x0))
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)

        d3 = self.decode3(self.up_and_join(x4, x3))
        d2 = self.decode2(self.up_and_join(d3, x2))
        d1 = self.decode1(self.up_and_join(d2, x1))
        d0 = self.decode0(self.up_and_join(d1, x0))
        scores = self.head(d0)
        return F.interpolate(scores, size=size, mode="bilinear", align_corners=False)


# =============================================================================
# 3. LOSS and SCORE
# =============================================================================
def dice_loss(scores, target):
    """1 - Dice overlap for the two line classes. Good when the lines are only 3% of the pixels."""
    probabilities = torch.softmax(scores, dim=1)
    one_hot = F.one_hot(target, NUM_CLASSES).permute(0, 3, 1, 2).float()
    total = 0.0
    for c in (1, 2):                                       # skip the background
        p = probabilities[:, c]
        t = one_hot[:, c]
        dice = (2 * (p * t).sum() + 1.0) / (p.sum() + t.sum() + 1.0)
        total = total + (1.0 - dice)
    return total / 2.0


def compute_loss(scores, target, class_weights):
    """Cross-entropy (with more weight on the lines) + Dice."""
    return F.cross_entropy(scores, target, weight=class_weights) + dice_loss(scores, target)


def evaluate(model, loader, device, class_weights):
    """Run the model on a dataset without learning. Returns loss and IoU for yellow and white."""
    model.eval()
    total_loss, batches = 0.0, 0
    intersection = np.zeros(NUM_CLASSES)
    union = np.zeros(NUM_CLASSES)
    with torch.no_grad():
        for images, masks in loader:
            images, masks = images.to(device), masks.to(device)
            scores = model(images)
            total_loss += compute_loss(scores, masks, class_weights).item()
            batches += 1
            predicted = scores.argmax(dim=1)
            for c in (1, 2):
                intersection[c] += ((predicted == c) & (masks == c)).sum().item()
                union[c] += ((predicted == c) | (masks == c)).sum().item()
    iou = intersection / np.maximum(union, 1)              # IoU = overlap / combined area
    return total_loss / max(batches, 1), iou[1], iou[2]


# =============================================================================
# 4. PICTURE of the predictions (for you and for the report)
# =============================================================================
def save_prediction_picture(model, dataset, device, path, count=8):
    """Rows of: image | true mask | predicted mask."""
    model.eval()
    rows = []
    indices = np.linspace(0, len(dataset) - 1, min(count, len(dataset))).astype(int)
    for index in indices:
        image, mask = dataset[index]
        with torch.no_grad():
            predicted = model(image.unsqueeze(0).to(device)).argmax(dim=1)[0].cpu().numpy()

        # Undo the normalisation to get a normal picture back.
        picture = image.numpy().transpose(1, 2, 0) * IMAGENET_STD + IMAGENET_MEAN
        picture = cv2.cvtColor(np.clip(picture * 255, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

        tiles = [picture]
        for values in (mask.numpy(), predicted):
            colour = np.zeros_like(picture)
            colour[values == 1] = (0, 255, 255)            # yellow line
            colour[values == 2] = (255, 0, 0)              # white line (shown in blue)
            tiles.append(cv2.addWeighted(picture, 0.6, colour, 0.9, 0))
        rows.append(np.hstack(tiles))

    cv2.imwrite(path, np.vstack(rows))


# =============================================================================
# 5. MAIN: the training loop
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="Train the lane U-Net")
    parser.add_argument("--data", required=True, help="clean dataset folder (from prepare_dataset.py)")
    parser.add_argument("--out", default="part2/runs/unet_r18", help="folder for the results")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--width", type=int, default=384, help="network input width (multiple of 32)")
    parser.add_argument("--height", type=int, default=288, help="network input height (multiple of 32)")
    parser.add_argument("--workers", type=int, default=4, help="processes that load the images")
    parser.add_argument("--no-pretrained", action="store_true", help="do not download ImageNet weights")
    parser.add_argument("--quick", action="store_true", help="tiny test run: 2 epochs on a few images")
    args = parser.parse_args()

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)

    data_dir = os.path.expanduser(args.data)
    out_dir = os.path.expanduser(args.out)
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    if args.quick:
        args.epochs, args.workers = 2, 0
    train_set = LaneDataset(os.path.join(data_dir, "train"), args.width, args.height, True,
                            limit=16 if args.quick else None)
    val_set = LaneDataset(os.path.join(data_dir, "val"), args.width, args.height, False,
                          limit=8 if args.quick else None)
    print(f"train images: {len(train_set)}   validation images: {len(val_set)}")

    train_loader = torch.utils.data.DataLoader(train_set, batch_size=args.batch, shuffle=True,
                                               num_workers=args.workers, drop_last=True)
    val_loader = torch.utils.data.DataLoader(val_set, batch_size=args.batch, shuffle=False,
                                             num_workers=args.workers)

    model = UNetResNet18(pretrained=not args.no_pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # The lines are rare, so mistakes on them count 4 times more than mistakes on the background.
    class_weights = torch.tensor([1.0, 4.0, 4.0]).to(device)

    best_score = -1.0
    history_path = os.path.join(out_dir, "history.csv")
    with open(history_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "val_loss", "iou_yellow", "iou_white", "iou_mean"])

    for epoch in range(1, args.epochs + 1):
        start = time.time()

        # ---- learn on the training images ----
        model.train()
        train_loss, batches = 0.0, 0
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            loss = compute_loss(model(images), masks, class_weights)
            optimizer.zero_grad()      # forget the previous step
            loss.backward()            # find how to improve
            optimizer.step()           # improve
            train_loss += loss.item()
            batches += 1
        scheduler.step()
        train_loss /= max(batches, 1)

        # ---- check on the validation images (never used for learning) ----
        val_loss, iou_yellow, iou_white = evaluate(model, val_loader, device, class_weights)
        score = (iou_yellow + iou_white) / 2

        print(f"epoch {epoch:3d}/{args.epochs}  train loss {train_loss:.3f}  val loss {val_loss:.3f}  "
              f"IoU yellow {iou_yellow:.3f}  white {iou_white:.3f}  mean {score:.3f}  ({time.time() - start:.0f}s)")
        with open(history_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, f"{train_loss:.4f}", f"{val_loss:.4f}",
                                    f"{iou_yellow:.4f}", f"{iou_white:.4f}", f"{score:.4f}"])

        if score > best_score:                  # keep the best model only
            best_score = score
            torch.save({"model": model.state_dict(), "width": args.width, "height": args.height,
                        "epoch": epoch, "iou_mean": float(score)}, os.path.join(out_dir, "best.pt"))

    # Load the best weights and make the picture.
    checkpoint = torch.load(os.path.join(out_dir, "best.pt"), map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    save_prediction_picture(model, val_set, device, os.path.join(out_dir, "val_predictions.jpg"))
    print(f"best validation IoU mean: {best_score:.3f} (epoch {checkpoint['epoch']})")
    print("results saved in", out_dir)


if __name__ == "__main__":
    main()
