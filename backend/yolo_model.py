# ===============================================================
# 🚗 License Plate Detection + Recognition (YOLOv11 + LPRNet)
# Integrated for FastAPI backend
# ===============================================================

import os
import cv2
import torch
import numpy as np
from ultralytics import YOLO
import torch.nn as nn

# ===============================================================
# CONFIG
# ===============================================================
YOLO_MODEL_PATH = "best_license_plate_model.pt"   # keep relative or absolute
LPRNET_PATH = "lprnet_epoch_28.pth"

# ===============================================================
# DEFINE LPRNet + Helper Classes
# ===============================================================
class SmallBasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(SmallBasicBlock, self).__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels // 4, kernel_size=1),
            nn.BatchNorm2d(out_channels // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels // 4, out_channels // 4, kernel_size=(3,1), padding=(1,0)),
            nn.BatchNorm2d(out_channels // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels // 4, out_channels // 4, kernel_size=(1,3), padding=(0,1)),
            nn.BatchNorm2d(out_channels // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels // 4, out_channels, kernel_size=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.block(x)

class LPRNet(nn.Module):
    def __init__(self, num_classes=68, dropout_rate=0.5):
        super(LPRNet, self).__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(1, 64, 3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            SmallBasicBlock(64, 128),
            nn.MaxPool2d(2, 2),
            SmallBasicBlock(128, 256),
            nn.Conv2d(256, 256, 3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout_rate),
            nn.Conv2d(256, 256, (4, 1)),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout_rate),
            nn.Conv2d(256, 256, (1, 13), padding=(0, 6)),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )
        self.classifier = nn.Sequential(
            nn.Conv2d(256, num_classes + 1, 1),
            nn.AvgPool2d(kernel_size=(4, 1))
        )
    def forward(self, x):
        x = self.backbone(x)
        x = self.classifier(x)
        if x.size(2) == 1:
            x = x.squeeze(2)
        else:
            x = torch.mean(x, dim=2)
        x = x.permute(2, 0, 1)  # (T, B, C)
        return x

# ===============================================================
# DEFINE ALPHABET
# ===============================================================
provinces = ["皖","沪","津","渝","冀","晋","蒙","辽","吉","黑","苏","浙","京","闽","赣","鲁",
             "豫","鄂","湘","粤","桂","琼","川","贵","云","藏","陕","甘","青","宁","新","警","学"]
alphabets = list("ABCDEFGHJKLMNPQRSTUVWXYZ")
ads = list("ABCDEFGHJKLMNPQRSTUVWXYZ0123456789")

alphabet = provinces + alphabets + ads
idx_to_char = {i + 1: c for i, c in enumerate(alphabet)}
BLANK_IDX = 0

# ===============================================================
# INITIALIZE MODELS
# ===============================================================
device = "cuda" if torch.cuda.is_available() else "cpu"

# Load YOLO
yolo_model = YOLO(YOLO_MODEL_PATH)

# Load LPRNet
lpr_model = LPRNet(num_classes=len(alphabet)).to(device)
checkpoint = torch.load(LPRNET_PATH, map_location=device)
lpr_model.load_state_dict(checkpoint['model_state_dict'])
lpr_model.eval()

# ===============================================================
# HELPER FUNCTIONS
# ===============================================================
def decode_ctc(preds):
    preds = torch.argmax(preds, dim=2).permute(1, 0).cpu().numpy()
    decoded = []
    for seq in preds:
        prev = BLANK_IDX
        text = []
        for idx in seq:
            if idx != prev and idx != BLANK_IDX:
                text.append(idx_to_char.get(idx, ""))
            prev = idx
        decoded.append("".join(text))
    return decoded

# ===============================================================
# MAIN FUNCTION CALLED BY FastAPI
# ===============================================================
def detect_license_plates(image_path: str):
    """
    Detects license plates in an image and recognizes their text.
    Returns the output image path and number of plates detected.
    """
    img = cv2.imread(image_path)
    results = yolo_model(img)
    boxes = results[0].boxes.xyxy.cpu().numpy()

    recognized_plates = []
    color_palette = [(255,0,0), (0,255,0), (0,0,255), (255,255,0), (0,255,255), (255,0,255)]

    if len(boxes) == 0:
        print("❌ No license plate detected.")
    else:
        for i, (x1, y1, x2, y2) in enumerate(boxes.astype(int)):
            plate_crop = img[y1:y2, x1:x2]
            if plate_crop.size == 0:
                continue

            # Preprocess for LPRNet
            gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, (96, 48))
            tensor = torch.tensor(gray / 255.0, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)

            with torch.no_grad():
                preds = lpr_model(tensor)
                decoded_text = decode_ctc(preds)[0]

            recognized_plates.append(decoded_text)

            # Draw bounding box with unique color
            color = color_palette[i % len(color_palette)]
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
            cv2.putText(img, decoded_text, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)

    # Add count text at bottom-right
    text = f"Plates detected: {len(recognized_plates)}"
    cv2.putText(img, text, (img.shape[1] - 300, img.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2, cv2.LINE_AA)

    # Save annotated image
    output_path = os.path.splitext(image_path)[0] + "_detected.jpg"
    cv2.imwrite(output_path, img)

    return output_path, len(recognized_plates), recognized_plates

