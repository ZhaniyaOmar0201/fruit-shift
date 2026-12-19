"""Copy a balanced sample of Fruits-360 (100x100) into data/web/<class>/fruits360/<variety>/.

Fruits-360 stores every variety as its own folder ("Apple Braeburn 1", "Grape White 2", ...).
We map folders to our classes by name and take at most --per-class images per class,
spread evenly over the varieties. Frames of one folder come from one video of one fruit,
so make_splits.py treats each folder as one group and keeps it in train.

Licence: Fruits-360, Mihai Oltean, CC BY-SA 4.0 (cite in README).

Usage (after downloading the dataset with kagglehub):
  python scripts/fetch_fruits360.py --src /root/.cache/kagglehub/datasets/moltean/fruits --per-class 600
"""
import argparse
import os
import random
import re
import shutil

# \b after "Grape" excludes "Grapefruit"; "Pepper Orange" does not start with "Orange"
PATTERNS = {
    "apple": r"^Apple\b",
    "banana": r"^Banana\b",
    "grape": r"^Grape\b",
    "mandarin": r"^Mandarine\b",
    "orange": r"^Orange\b",
}
EXT = (".jpg", ".jpeg", ".png")


def find_training_dir(src):
    """Return the Training folder of the 100x100 version (the dataset ships several versions)."""
    cands = [dp for dp, dn, _ in os.walk(src) if os.path.basename(dp) == "Training"]
    if not cands:
        raise SystemExit(f"no 'Training' folder under {src}")
    cands.sort(key=lambda p: ("100x100" not in p, len(p)))
    return cands[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", default="data/web")
    ap.add_argument("--per-class", type=int, default=600)
    a = ap.parse_args()
    rng = random.Random(0)

    train_dir = find_training_dir(a.src)
    print("using", train_dir)
    folders = sorted(os.listdir(train_dir))
    for label, pat in PATTERNS.items():
        varieties = [f for f in folders if re.match(pat, f)]
        if not varieties:
            print(f"WARNING: no folders for {label}")
            continue
        quota = max(1, a.per_class // len(varieties))
        total = 0
        for v in varieties:
            files = sorted(f for f in os.listdir(os.path.join(train_dir, v)) if f.lower().endswith(EXT))
            pick = rng.sample(files, min(quota, len(files)))
            out = os.path.join(a.dst, label, "fruits360", v.replace(" ", "_"))
            os.makedirs(out, exist_ok=True)
            for f in pick:
                shutil.copy(os.path.join(train_dir, v, f), os.path.join(out, f))
            total += len(pick)
        print(f"{label:9s} {total:4d} images from {len(varieties)} varieties: {varieties}")


if __name__ == "__main__":
    main()
