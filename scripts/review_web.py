"""Contact sheets for checking Wikimedia Commons images by eye.

Web labels are noisy: a photo in "Oranges" may show mandarins, a drawing, a juice glass.
This script draws every Commons image of each class with its pageid. Look through the
sheets and write each bad image into data/web_removed.csv as:  label,pageid,reason
make_splits.py then skips them. Keeping the list (instead of silently deleting files)
makes the cleaning step visible and reproducible.

Usage: python scripts/review_web.py            -> results/review/<class>_<n>.jpg
"""
import argparse
import os
import sys

from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.common import CLASSES, load_image  # noqa: E402

S, COLS, PER_SHEET = 200, 8, 48


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--web-dir", default="data/web")
    ap.add_argument("--out", default="results/review")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for c in CLASSES:
        d = os.path.join(a.web_dir, c, "commons")
        if not os.path.isdir(d):
            continue
        files = sorted(os.listdir(d), key=lambda f: int(os.path.splitext(f)[0]))
        for k in range(0, len(files), PER_SHEET):
            chunk = files[k:k + PER_SHEET]
            rows = (len(chunk) + COLS - 1) // COLS
            sheet = Image.new("RGB", (COLS * S, rows * (S + 18)), "white")
            draw = ImageDraw.Draw(sheet)
            for i, f in enumerate(chunk):
                try:
                    im = load_image(os.path.join(d, f))
                except Exception:
                    continue
                im.thumbnail((S - 4, S - 4))
                x, y = (i % COLS) * S, (i // COLS) * (S + 18)
                sheet.paste(im, (x + 2, y + 2))
                draw.text((x + 4, y + S), os.path.splitext(f)[0], fill="black")
            path = os.path.join(a.out, f"{c}_{k // PER_SHEET + 1}.jpg")
            sheet.save(path, quality=85)
            print("saved", path)


if __name__ == "__main__":
    main()
