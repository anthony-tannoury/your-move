from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torchvision import models

MODEL_PATH = str(Path(__file__).with_name("resnet18_13_h5.pt"))  # next to this file, wherever it is run from
CROP_SIZE = (96, 160)          # width, height of the training crops (train/make_crops.py)
MAX_PIECE_HEIGHT_CM = 5     # box height of the crops, in training and in the app
MEAN = np.array([0.485, 0.456, 0.406])   # ImageNet statistics, as in train.py
STD = np.array([0.229, 0.224, 0.225])
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def load_model(path):
    saved = torch.load(path, map_location="cpu")   # {"state": weights, "classes": folder names}
    model = models.resnet18()                       # same network as train.py, no ImageNet download
    model.fc = nn.Linear(model.fc.in_features, len(saved["classes"]))
    model.load_state_dict(saved["state"])
    return model.to(DEVICE).eval(), saved["classes"]


def crop_square(frame, square_pixels):
    """square_pixels: the 8 image points of one square's box. Same steps as make_crops.py."""
    hull = cv2.convexHull(square_pixels.astype(np.float32)).reshape(-1, 2)
    left, top = np.floor(hull.min(axis=0)).astype(int)
    right, bottom = np.ceil(hull.max(axis=0)).astype(int)
    if left < 0 or top < 0 or right > frame.shape[1] or bottom > frame.shape[0]:
        return None                                 # box leaves the frame: no such crops in training
    crop = frame[top:bottom, left:right].copy()
    mask = np.zeros(crop.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, np.rint(hull - [left, top]).astype(np.int32), 255)
    crop[mask == 0] = 0                             # black outside the hexagon, as in training
    return cv2.resize(crop, CROP_SIZE)


def to_tensor(crops_bgr):
    """BGR crops -> (N, 3, 160, 96) tensor, same as ToTensor + Normalize in train.py."""
    rgb = np.stack(crops_bgr)[..., ::-1] / 255.0    # OpenCV frames are BGR; training loaded RGB
    return torch.from_numpy((rgb - MEAN) / STD).permute(0, 3, 1, 2).float()
