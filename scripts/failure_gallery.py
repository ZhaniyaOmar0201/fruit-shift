"""Failure gallery on phone photos.

Step 1 (make):      python scripts/failure_gallery.py --run resnet18_main_s0
   -> results/failures_<run>.csv with an EMPTY `cause` column, and gallery images.
Step 2 (you):       open the CSV, write a cause for every error:
                    light | angle | background | look_alike | cut_or_peeled | label_error | other
Step 3 (summarize): python scripts/failure_gallery.py --run resnet18_main_s0 --summarize
   -> counts per cause and one gallery image per cause.
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.common import CLASSES, load_image, load_predictions, softmax_np  # noqa: E402

CAUSES = ["light", "angle", "background", "look_alike", "cut_or_peeled", "label_error", "other"]


def grid(rows, title, path, img_dir):
    n = len(rows)
    if n == 0:
        return
    cols = 4
    r = (n + cols - 1) // cols
    fig, axes = plt.subplots(r, cols, figsize=(3 * cols, 3.3 * r), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (_, row) in zip(axes.flat, rows.iterrows()):
        ax.imshow(load_image(os.path.join(img_dir, row["file"])))
        ax.set_title(f"{row['file']}\ntrue {row['true']} / pred {row['pred']} ({row['conf']:.2f})", fontsize=7)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--test-dir", default="data/phone_test")
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    img_dir = os.path.join(a.test_dir, "images")
    out_csv = f"results/failures_{a.run}.csv"

    if not a.summarize:
        T = json.load(open(f"results/calibration_{a.run}.json"))["T"]
        df, y, z = load_predictions(f"predictions/{a.run}_phone.csv")
        p = softmax_np(z, T)
        err = df[df["y_pred"] != df["y_true"]].copy()
        err["true"] = [CLASSES[i] for i in err["y_true"]]
        err["pred"] = [CLASSES[i] for i in err["y_pred"]]
        err["conf"] = p.max(1)[err.index]
        err["cause"] = ""
        err = err.sort_values("conf", ascending=False)  # confident mistakes first
        err[["file", "true", "pred", "conf", "cause"]].to_csv(out_csv, index=False)
        print(f"{len(err)} errors -> {out_csv}. Fill in `cause`, then run with --summarize.")
        grid(err.head(24), f"{a.run}: most confident errors", f"results/gallery_{a.run}_all.png", img_dir)
        return

    err = pd.read_csv(out_csv)
    bad = err[~err["cause"].isin(CAUSES)]
    if len(bad):
        print(f"{len(bad)} rows have no valid cause yet: {bad['file'].tolist()[:5]}")
    print(err["cause"].value_counts())
    print(pd.crosstab(err["true"], err["pred"]))
    for c in CAUSES:
        sub = err[err["cause"] == c]
        grid(sub.head(8), f"cause: {c} ({len(sub)})", f"results/gallery_{a.run}_{c}.png", img_dir)


if __name__ == "__main__":
    main()
