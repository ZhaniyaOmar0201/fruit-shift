"""Build the web index and the train/val split.

Expected layout (one folder per class, any sub-folders inside):
  data/web/<class>/<source>/<...>/*.jpg
The first sub-folder name is stored as `source` (e.g. fruits360, wikimedia).

Leakage control:
  1. exact + near duplicates (pHash) are grouped together (union-find)
  2. for Fruits-360-like sources, all frames of one folder are ONE group
     (frames of the same rotating fruit are near-duplicates)
  3. the split is done by group, so a group is never in both train and val
  4. frame-based sources (Fruits-360) go to TRAIN ONLY: one folder is often the
     whole class, so it cannot be split; val is made of natural web images

The split seed is FIXED (0) and independent of the training seed, so all
models and all training seeds see the same train/val split.

Usage: python scripts/make_splits.py --web-dir data/web --val-frac 0.2
"""
import argparse
import os
import sys

import imagehash
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.common import CLASSES, load_image  # noqa: E402

EXT = (".jpg", ".jpeg", ".png", ".webp")
HASH_DIST = 6
FOLDER_GROUP_SOURCES = {"fruits360"}  # sources whose sub-folders are video frames of one object


def find(parent, x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--web-dir", default="data/web")
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--out", default="data/web_index.csv")
    ap.add_argument("--removed", default="data/web_removed.csv",
                    help="label,pageid,reason rows of web images removed after review")
    a = ap.parse_args()

    rows = []
    for c in CLASSES:
        root = os.path.join(a.web_dir, c)
        for dp, _, fs in os.walk(root):
            for f in fs:
                if f.lower().endswith(EXT):
                    p = os.path.join(dp, f)
                    rel = os.path.relpath(dp, root).split(os.sep)
                    rows.append({"path": p, "label": c, "source": rel[0] if rel[0] != "." else "unknown",
                                 "folder": os.path.relpath(dp, a.web_dir)})
    df = pd.DataFrame(rows)
    print(f"found {len(df)} web images")
    if os.path.exists(a.removed):
        rem = pd.read_csv(a.removed, dtype=str)
        bad = {(l, str(p)) for l, p in zip(rem["label"], rem["pageid"])}
        stem = [os.path.splitext(os.path.basename(p))[0] for p in df["path"]]
        keep = [(l, s) not in bad for l, s in zip(df["label"], stem)]
        print(f"removed after review: {len(df) - sum(keep)} (listed in {a.removed})")
        df = df[keep].reset_index(drop=True)

    # 1) hash every image; unreadable files are dropped and reported
    hashes, keep = [], []
    for p in df["path"]:
        try:
            hashes.append(imagehash.phash(load_image(p)))
            keep.append(True)
        except Exception as e:
            print(f"  unreadable, dropped: {p} ({e})")
            hashes.append(None)
            keep.append(False)
    df = df[keep].reset_index(drop=True)
    hashes = [h for h in hashes if h is not None]

    # 2) union-find: same folder for frame-based sources, and near-duplicate pairs
    n = len(df)
    parent = list(range(n))
    union = lambda i, j: parent.__setitem__(find(parent, i), find(parent, j))
    for _, idx in df[df["source"].isin(FOLDER_GROUP_SOURCES)].groupby("folder").groups.items():
        idx = list(idx)
        for j in idx[1:]:
            union(idx[0], j)
    hv = np.array([h.hash.flatten() for h in hashes])
    n_dup = 0
    for i in range(n):  # O(n^2) but fine for a few thousand images
        d = (hv[i + 1:] != hv[i]).sum(axis=1)
        for j in np.nonzero(d <= HASH_DIST)[0] + i + 1:
            union(i, j)
            n_dup += 1
    df["group"] = [find(parent, i) for i in range(n)]

    # exact duplicates: keep one copy per identical hash
    df["hash"] = [str(h) for h in hashes]
    before = len(df)
    df = df.drop_duplicates("hash").reset_index(drop=True)
    print(f"near-duplicate pairs: {n_dup}; exact duplicates removed: {before - len(df)}")

    # 3) grouped, stratified split with a FIXED seed
    k = round(1 / a.val_frac)
    df["split"] = "train"
    # a whole group is train-only if ANY of its images comes from a frame-based source
    train_only = set(df.loc[df["source"].isin(FOLDER_GROUP_SOURCES), "group"])
    cand = df[~df["group"].isin(train_only)]
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=0)
    _, val_pos = next(sgkf.split(cand, cand["label"], cand["group"]))
    df.loc[cand.index[val_pos], "split"] = "val"

    # check: no group in both splits
    g = df.groupby("group")["split"].nunique()
    assert (g == 1).all(), "a group ended up in both train and val"
    print(df.groupby(["label", "split"]).size().unstack())
    print(df.groupby(["source", "split"]).size().unstack(fill_value=0))
    df.drop(columns=["hash"]).to_csv(a.out, index=False)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
