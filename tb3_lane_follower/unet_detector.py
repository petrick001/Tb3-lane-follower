"""U-Net lane detector (Part 2). It gives the same answer format as the Part 1 detector.

The Part 1 detector finds the lines with colour thresholds (HSV).
This one finds them with a trained U-Net, then uses EXACTLY the same steps as Part 1 to turn the
two lines into one lane error number (-1 .. +1):
    error > 0  ->  lane centre is to the RIGHT of the robot -> turn right

The model class below is the same as in part2/train_unet.py (the saved weights must match it).
This file needs PyTorch. The node only imports it when the parameter detector:=unet is used.
"""
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from tb3_lane_follower.lane_detector import DetectorParams, LaneResult, _line_x

# The mean and standard deviation that the network expects (RGB order), as in training.
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# =============================================================================
# The network (same as in part2/train_unet.py)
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
    """U-Net with a ResNet-18 encoder. Input width and height must be multiples of 32."""

    def __init__(self, num_classes=3):
        super().__init__()
        backbone = torchvision.models.resnet18(weights=None)     # the trained weights are loaded later
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
        self.pool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.decode3 = DoubleConv(512 + 256, 256)
        self.decode2 = DoubleConv(256 + 128, 128)
        self.decode1 = DoubleConv(128 + 64, 64)
        self.decode0 = DoubleConv(64 + 64, 32)
        self.head = nn.Conv2d(32, num_classes, 1)

    @staticmethod
    def up_and_join(x, skip):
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
        return F.interpolate(self.head(d0), size=size, mode="bilinear", align_corners=False)


# =============================================================================
# The detector used by the ROS node
# =============================================================================
class UNetDetector:
    def __init__(self, weights_path):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.backends.cudnn.benchmark = True          # faster, because the input size never changes

        checkpoint = torch.load(weights_path, map_location=self.device, weights_only=True)
        self.net_width = int(checkpoint["width"])      # the size used during training
        self.net_height = int(checkpoint["height"])
        self.model = UNetResNet18().to(self.device)
        self.model.load_state_dict(checkpoint["model"])
        self.model.eval()

        # The very first prediction is slow (GPU start-up), so do one now, before the robot drives.
        self._predict(np.zeros((self.net_height, self.net_width, 3), dtype=np.uint8))

    def _predict(self, bgr):
        """Run the network on one image. Returns a class map (0 background, 1 yellow, 2 white)."""
        small = cv2.resize(bgr, (self.net_width, self.net_height), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb = (rgb - IMAGENET_MEAN) / IMAGENET_STD
        tensor = torch.from_numpy(rgb.transpose(2, 0, 1).copy()).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            classes = self.model(tensor).argmax(dim=1)[0]
        return classes.cpu().numpy().astype(np.uint8)

    def detect(self, bgr, p: DetectorParams, draw=True) -> LaneResult:
        # Same working size as the Part 1 detector, so all the settings keep their meaning.
        h0, w0 = bgr.shape[:2]
        scale = p.proc_width / float(w0)
        img = cv2.resize(bgr, (p.proc_width, int(round(h0 * scale))), interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]

        # The U-Net finds the lines. NEAREST keeps the class numbers 0, 1, 2 when resizing.
        classes = cv2.resize(self._predict(bgr), (w, h), interpolation=cv2.INTER_NEAREST)
        yellow = (classes == 1).astype(np.uint8) * 255
        white = (classes == 2).astype(np.uint8) * 255

        # From here on, these are the same steps as the end of the Part 1 detector.
        b0, b1 = int(h * p.band_top), int(h * p.band_bottom)
        yx = _line_x(yellow[b0:b1], p.min_pixels)
        wx = _line_x(white[b0:b1], p.min_pixels)

        # The two lines must be in the right left/right order for the driving direction.
        if yx is not None and wx is not None:
            ordered = yx < wx if p.yellow_on_left else wx < yx
            if not ordered:
                if np.count_nonzero(yellow[b0:b1]) >= np.count_nonzero(white[b0:b1]):
                    wx = None
                else:
                    yx = None

        half = p.half_lane * w
        sgn = 1.0 if p.yellow_on_left else -1.0
        if yx is not None and wx is not None:
            centre, mode = (yx + wx) / 2.0, "both"
        elif yx is not None:
            centre, mode = yx + sgn * half, "yellow"
        elif wx is not None:
            centre, mode = wx - sgn * half, "white"
        else:
            centre, mode = None, "none"

        error = None if centre is None else float(np.clip((centre - w / 2.0) / (w / 2.0), -1.0, 1.0))

        dbg = None
        if draw:
            dbg = img.copy()
            dbg[yellow > 0] = (0, 0, 255)       # yellow line drawn red (like Part 1)
            dbg[white > 0] = (255, 120, 0)      # white line drawn blue
            cv2.rectangle(dbg, (0, b0), (w - 1, b1), (0, 255, 0), 1)
            cv2.line(dbg, (w // 2, b0), (w // 2, b1), (255, 255, 255), 1)
            if centre is not None:
                cv2.circle(dbg, (int(centre), (b0 + b1) // 2), 5, (0, 255, 0), -1)
            text = "--" if error is None else "%+.2f" % error
            cv2.putText(dbg, "unet %s err=%s" % (mode, text), (5, 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        return LaneResult(error, yx, wx, mode, dbg)
