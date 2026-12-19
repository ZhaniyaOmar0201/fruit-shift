"""Check the phone test set BEFORE pushing it.

- every row of labels.csv has a file and a valid class, and every file has a row
- counts per class and number of distinct objects
- EXIF: capture time and phone model present (proof these are your own photos)
- GPS present?  -> must be stripped before pushing (privacy: no addresses)
- near-duplicates inside the test set (perceptual hash)
- overlap with web training images (leakage check)

Usage:
  python scripts/check_test_set.py --test-dir data/phone_test
  python scripts/check_test_set.py --test-dir data/phone_test --web-index data/web_index.csv
  python scripts/check_test_set.py --test-dir data/phone_test --strip-gps   # edits files in place, lossless
"""
import argparse
import os
import sys

import imagehash
import pandas as pd
import piexif
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.common import CLASSES, load_image  # noqa: E402

HASH_DIST = 6  # Hamming distance <= 6 on a 64-bit pHash ~ "same picture"


def exif_info(path):
    try:
        d = piexif.load(path)
    except Exception:
        return None, None, False
    when = d["Exif"].get(piexif.ExifIFD.DateTimeOriginal)
    model = d["0th"].get(piexif.ImageIFD.Model)
    has_gps = bool(d.get("GPS"))
    dec = lambda b: b.decode(errors="ignore") if isinstance(b, bytes) else b
    return dec(when), dec(model), has_gps


def strip_gps(path):
    d = piexif.load(path)
    d["GPS"] = {}
    piexif.insert(piexif.dump(d), path)  # rewrites metadata only, pixels untouched


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-dir", default="data/phone_test")
    ap.add_argument("--web-index", default=None)
    ap.add_argument("--strip-gps", action="store_true")
    a = ap.parse_args()

    img_dir = os.path.join(a.test_dir, "images")
    df = pd.read_csv(os.path.join(a.test_dir, "labels.csv"))
    problems = []

    bad = df[~df["label"].isin(CLASSES)]
    if len(bad):
        problems.append(f"unknown labels: {bad['label'].unique().tolist()}")
    on_disk = set(os.listdir(img_dir))
    missing = set(df["file"]) - on_disk
    unlabeled = {f for f in on_disk if not f.startswith(".")} - set(df["file"])
    if missing:
        problems.append(f"{len(missing)} rows without a file, e.g. {sorted(missing)[:3]}")
    if unlabeled:
        problems.append(f"{len(unlabeled)} files without a row, e.g. {sorted(unlabeled)[:3]}")
    if df["file"].duplicated().any():
        problems.append("duplicate file names in labels.csv")

    print("Photos per class / distinct objects per class:")
    print(df.groupby("label").agg(photos=("file", "size"), objects=("object_id", "nunique")))
    print(f"TOTAL photos: {len(df)}   objects: {df['object_id'].nunique()}")

    rows, hashes = [], {}
    for f in df["file"]:
        p = os.path.join(img_dir, f)
        if not os.path.exists(p):
            continue
        when, model, gps = exif_info(p)
        if gps and a.strip_gps:
            strip_gps(p)
            gps = exif_info(p)[2]
        rows.append((f, when, model, gps))
        hashes[f] = imagehash.phash(load_image(p))
    ex = pd.DataFrame(rows, columns=["file", "datetime", "model", "gps"])
    print(f"\nEXIF capture time missing: {ex['datetime'].isna().sum()}")
    print(f"EXIF phone model missing:  {ex['model'].isna().sum()}")
    print(f"Files still containing GPS: {int(ex['gps'].sum())}")
    if ex["gps"].any():
        problems.append("GPS in EXIF -> run again with --strip-gps before pushing")
    if ex["datetime"].isna().any():
        problems.append("some photos have no capture time (sent through a messenger? re-copy originals)")

    # near-duplicates within the test set that have DIFFERENT object_id -> probably a labeling mistake
    obj = dict(zip(df["file"], df["object_id"]))
    files = list(hashes)
    dup_pairs = []
    for i in range(len(files)):
        for j in range(i + 1, len(files)):
            if hashes[files[i]] - hashes[files[j]] <= HASH_DIST:
                dup_pairs.append((files[i], files[j], obj[files[i]] == obj[files[j]]))
    print(f"\nNear-duplicate pairs in test: {len(dup_pairs)}")
    for f1, f2, same in dup_pairs:
        print(f"  {f1} ~ {f2}  same object_id: {same}")
        if not same:
            problems.append(f"{f1} and {f2} look identical but have different object_id")

    if a.web_index:
        web = pd.read_csv(a.web_index)
        n_leak = 0
        for p in web["path"]:
            h = imagehash.phash(load_image(p))
            for f, ht in hashes.items():
                if h - ht <= HASH_DIST:
                    n_leak += 1
                    print(f"  LEAK? web {p} ~ test {f}")
        print(f"\nWeb images matching a test photo: {n_leak}")
        if n_leak:
            problems.append("test photos found in web training data")

    print("\n" + ("OK: no problems found" if not problems else "PROBLEMS:\n  - " + "\n  - ".join(problems)))


if __name__ == "__main__":
    main()
