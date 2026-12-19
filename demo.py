"""Inference demo: one command, any new photo.

    python demo.py path/to/photo.jpg [more photos ...]

For each photo it prints the predicted fruit, the calibrated confidence and the
probability of every class. If the confidence is below the threshold chosen on
validation, the model abstains ("not sure").

Defaults: the fine-tuned ResNet-18, seed 0, with its temperature (results/calibration_*.json)
and threshold (results/selective_*.json). Weights: put the .pt file into checkpoints/
(download link in README).

Options for live changes at the defense:
    --run resnet18_main_s1          another trained model
    --T 1.0                         switch temperature scaling off
    --threshold 0.5                 another abstain threshold
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.common import CLASSES, build_model, get_transforms, load_image  # noqa: E402

try:  # iPhone HEIC photos
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass


def main():
    ap = argparse.ArgumentParser(description="Classify fruit photos (apple, banana, grape, mandarin, orange).")
    ap.add_argument("images", nargs="+")
    ap.add_argument("--run", default="resnet18_main_s0")
    ap.add_argument("--T", type=float, default=None, help="temperature; default: fitted on validation")
    ap.add_argument("--threshold", type=float, default=None, help="abstain below this confidence; default: chosen on validation")
    a = ap.parse_args()

    ckpt_path = f"checkpoints/{a.run}.pt"
    if not os.path.exists(ckpt_path):
        sys.exit(f"Weights not found: {ckpt_path}\nDownload them (link in README) into the checkpoints/ folder.")
    T = a.T if a.T is not None else json.load(open(f"results/calibration_{a.run}.json"))["T"]
    thr = a.threshold if a.threshold is not None else json.load(open(f"results/selective_{a.run}.json"))["threshold"]

    ck = torch.load(ckpt_path, map_location="cpu")
    model = build_model(ck["arch"], pretrained=False)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    _, tf = get_transforms(ck["args"]["img"], augment=False)
    print(f"model {a.run} | temperature T = {T:.3f} | abstain threshold = {thr:.3f}\n")

    for path in a.images:
        x = tf(load_image(path)).unsqueeze(0)          # 1 x 3 x 224 x 224
        with torch.no_grad():
            probs = torch.softmax(model(x) / T, dim=1)[0]  # calibrated probabilities
        conf, idx = probs.max(0)
        answer = CLASSES[idx] if conf >= thr else f"not sure (best guess: {CLASSES[idx]})"
        print(f"{os.path.basename(path)}: {answer}   confidence {conf:.2f}")
        print("   " + "  ".join(f"{c} {p:.2f}" for c, p in zip(CLASSES, probs.tolist())))


if __name__ == "__main__":
    main()
