"""Convert original iPhone photos (HEIC/JPG) into the repository test set.

For each original:
  - rotate pixels according to EXIF orientation, then set orientation = 1
  - keep capture time and phone model in EXIF, REMOVE GPS (privacy)
  - downscale to at most 1600 px on the longer side (keeps the repo small)
  - save as JPEG (quality 95) under an ASCII name: <class>_<NNN>.jpg
  - write labels_draft.csv with original_file, so every test photo can be
    traced back to the untouched original at the defense

Usage:
  python scripts/convert_photos.py --src ~/fruit_originals --dst data/phone_test
Original names must start with the Russian class name, e.g. "Яблоко12.HEIC".
"""
import argparse
import os
import re

import pandas as pd
import piexif
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener

register_heif_opener()

RU2EN = {"Яблоко": "apple", "Банан": "banana", "Виноград": "grape",
         "Мандарин": "mandarin", "Апельсин": "orange", "Киви": "kiwi"}


def clean_exif(raw):
    if not raw:
        return None
    d = piexif.load(raw)
    d["GPS"] = {}
    d["0th"][piexif.ImageIFD.Orientation] = 1
    d["1st"] = {}
    d["thumbnail"] = None
    return piexif.dump(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", default="data/phone_test")
    ap.add_argument("--skip-classes", nargs="*", default=[])
    ap.add_argument("--max-side", type=int, default=1600,
                    help="downscale so the longer side is at most this (repo size); model uses 224 px anyway")
    a = ap.parse_args()
    out_dir = os.path.join(a.dst, "images")
    os.makedirs(out_dir, exist_ok=True)

    key = lambda f: (re.match(r"\D+", f).group(), int(re.search(r"\d+", f).group()), f)
    files = sorted([f for f in os.listdir(a.src) if re.match(r"\D+\d+", f)], key=key)
    rows, counter = [], {}
    for f in files:
        ru = re.match(r"\D+", f).group()
        if ru not in RU2EN:
            print(f"skip (unknown class): {f}")
            continue
        label = RU2EN[ru]
        if label in a.skip_classes:
            continue
        counter[label] = counter.get(label, 0) + 1
        new = f"{label}_{counter[label]:03d}.jpg"
        im = Image.open(os.path.join(a.src, f))
        raw = im.info.get("exif")
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((a.max_side, a.max_side))  # keeps aspect ratio, only shrinks
        ex = clean_exif(raw)
        im.save(os.path.join(out_dir, new), "JPEG", quality=95, **({"exif": ex} if ex else {}))
        rows.append({"file": new, "label": label, "object_id": f"{label}_{counter[label]:03d}",
                     "place": "", "notes": "", "original_file": f})
    pd.DataFrame(rows).to_csv(os.path.join(a.dst, "labels_draft.csv"), index=False)
    print(f"converted {len(rows)} photos -> {out_dir}; draft labels in labels_draft.csv")
    print(pd.Series(counter))


if __name__ == "__main__":
    main()
