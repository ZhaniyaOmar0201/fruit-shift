"""Save predictions (with raw logits) for one checkpoint on val or on the phone test set.

All metrics are computed later from these CSV files, so any reported number
can be reproduced from saved predictions without running the model again.

Usage:
  python scripts/predict.py --run resnet18_main_s0 --split val
  python scripts/predict.py --run resnet18_main_s0 --split phone    # ONLY after all choices are final
"""
import argparse
import os
import sys

import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.common import CLASSES, ImageCSV, build_model, get_transforms  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", choices=["val", "phone"], required=True)
    ap.add_argument("--index", default="data/web_index.csv")
    ap.add_argument("--test-dir", default="data/phone_test")
    a = ap.parse_args()

    ck = torch.load(f"checkpoints/{a.run}.pt", map_location="cpu")
    model = build_model(ck["arch"], pretrained=False)
    model.load_state_dict(ck["state_dict"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()

    if a.split == "val":
        df = pd.read_csv(a.index)
        df = df[df.split == "val"].reset_index(drop=True)
        df["file"] = df["path"]
    else:
        df = pd.read_csv(os.path.join(a.test_dir, "labels.csv"))
        df["path"] = [os.path.join(a.test_dir, "images", f) for f in df["file"]]

    _, eval_tf = get_transforms(ck["args"]["img"], augment=False)
    dl = DataLoader(ImageCSV(df, eval_tf), batch_size=64, shuffle=False)
    logits = []
    with torch.no_grad():
        for x, _ in dl:
            logits.append(model(x.to(device)).cpu())
    logits = torch.cat(logits).numpy()

    out = pd.DataFrame({"file": df["file"], "y_true": [CLASSES.index(l) for l in df["label"]]})
    for col in ["object_id", "session"]:
        if col in df:
            out[col] = df[col]
    out["y_pred"] = logits.argmax(1)
    for i, c in enumerate(CLASSES):
        out[f"logit_{c}"] = logits[:, i]
    os.makedirs("predictions", exist_ok=True)
    path = f"predictions/{a.run}_{a.split}.csv"
    out.to_csv(path, index=False)
    print(f"saved {path}  accuracy {(out.y_pred == out.y_true).mean():.4f}")


if __name__ == "__main__":
    main()
