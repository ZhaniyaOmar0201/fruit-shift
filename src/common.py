"""Shared code: classes, data loading, models, metrics."""
import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import models, transforms

# Fixed BEFORE collecting data. Order defines the class index.
CLASSES = ["apple", "banana", "grape", "mandarin", "orange"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
K = len(CLASSES)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def load_image(path):
    """Open an image the way a phone shows it: apply EXIF rotation, force RGB."""
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)  # phone photos are often stored rotated
    return img.convert("RGB")


def get_transforms(img_size=224, augment=True):
    norm = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    if augment:
        train_tf = transforms.Compose([
            transforms.RandomResizedCrop(img_size, scale=(0.6, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(20),
            transforms.ColorJitter(0.3, 0.3, 0.3, 0.05),
            transforms.ToTensor(), norm,
        ])
    else:
        train_tf = transforms.Compose([
            transforms.Resize((img_size, img_size)), transforms.ToTensor(), norm,
        ])
    eval_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)), transforms.ToTensor(), norm,
    ])
    return train_tf, eval_tf


class ImageCSV(Dataset):
    """Reads rows with columns `path` and `label` (class name)."""

    def __init__(self, df: pd.DataFrame, transform):
        self.paths = df["path"].tolist()
        self.labels = [CLASS_TO_IDX[l] for l in df["label"]]
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.transform(load_image(self.paths[i])), self.labels[i]


class SmallCNN(nn.Module):
    """From-scratch baseline: 4 conv blocks + global average pooling."""

    def __init__(self, num_classes=K):
        super().__init__()
        layers, c_in = [], 3
        for c_out in [32, 64, 128, 256]:
            layers += [
                nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
                nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
                nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
                nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
            c_in = c_out
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(256, num_classes))

    def forward(self, x):
        return self.head(self.pool(self.features(x)).flatten(1))


def build_model(arch: str, pretrained: bool = True):
    if arch == "scratch":
        return SmallCNN(K)
    if arch == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.resnet18(weights=weights)
        m.fc = nn.Linear(m.fc.in_features, K)  # new head for our 5 classes
        return m
    raise ValueError(arch)


def macro_f1(y_true, y_pred):
    """Macro-F1 over all K classes from the confusion matrix.

    Same result as sklearn f1_score(labels=range(K), average="macro", zero_division=0)
    (checked on 2000 random cases), but ~100x faster, which matters for 10,000 bootstrap
    resamples. A class absent from a bootstrap sample and never predicted gets F1 = 0.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    cm = np.bincount(y_true * K + y_pred, minlength=K * K).reshape(K, K)  # rows = true, cols = predicted
    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    denom = 2 * tp + fp + fn  # F1 = 2TP / (2TP + FP + FN)
    f1 = np.divide(2 * tp, denom, out=np.zeros(K), where=denom > 0)
    return float(f1.mean())


def softmax_np(logits, T=1.0):
    z = logits / T
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def ece(probs, y_true, n_bins=15):
    """Expected Calibration Error with equal-width confidence bins."""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y_true).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (conf > lo) & (conf <= hi)
        if in_bin.any():
            total += in_bin.mean() * abs(correct[in_bin].mean() - conf[in_bin].mean())
    return total


def load_predictions(path):
    """Prediction CSV -> (file list, y_true, logits array)."""
    df = pd.read_csv(path)
    logit_cols = [f"logit_{c}" for c in CLASSES]
    return df, df["y_true"].to_numpy(), df[logit_cols].to_numpy()
