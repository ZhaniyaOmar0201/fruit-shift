"""Train one model with one seed. Model selection uses VALIDATION macro-F1 only.

Every run (also failed ones) is appended to results/experiments.csv.

Examples:
  python scripts/train.py --arch scratch  --seed 0
  python scripts/train.py --arch resnet18 --seed 0
  python scripts/train.py --arch resnet18 --seed 0 --no-aug --tag noaug   # ablation
"""
import argparse
import csv
import os
import platform
import sys
import time
import traceback
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.common import ImageCSV, build_model, get_transforms, macro_f1, set_seed  # noqa: E402

LOG = "results/experiments.csv"
DEFAULTS = {"scratch": dict(lr=1e-3, epochs=30), "resnet18": dict(lr=3e-4, epochs=10)}


def evaluate(model, loader, device):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for x, y in loader:
            ps.append(model(x.to(device)).argmax(1).cpu())
            ys.append(y)
    return macro_f1(torch.cat(ys).numpy(), torch.cat(ps).numpy())


def log_row(row):
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    new = not os.path.exists(LOG)
    with open(LOG, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["scratch", "resnet18"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--img", type=int, default=224)
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--no-pretrained", action="store_true", help="only for smoke tests")
    ap.add_argument("--index", default="data/web_index.csv")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    a.epochs = a.epochs or DEFAULTS[a.arch]["epochs"]
    a.lr = a.lr or DEFAULTS[a.arch]["lr"]
    run = f"{a.arch}_{a.tag}_s{a.seed}"

    row = {"run": run, "time": datetime.now().isoformat(timespec="seconds"), "arch": a.arch,
           "tag": a.tag, "seed": a.seed, "epochs": a.epochs, "lr": a.lr, "batch": a.batch,
           "img": a.img, "aug": not a.no_aug, "best_epoch": "", "val_macro_f1": "",
           "train_time_s": "", "status": "started", "error": "",
           "device": "", "torch": torch.__version__, "python": platform.python_version(),
           "command": "python " + " ".join(sys.argv)}
    t0 = time.time()
    try:
        set_seed(a.seed)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        row["device"] = torch.cuda.get_device_name(0) if device == "cuda" else platform.processor() or "cpu"

        df = pd.read_csv(a.index)
        train_tf, eval_tf = get_transforms(a.img, augment=not a.no_aug)
        g = torch.Generator().manual_seed(a.seed)
        train_dl = DataLoader(ImageCSV(df[df.split == "train"], train_tf), batch_size=a.batch,
                              shuffle=True, num_workers=a.workers, generator=g)
        val_dl = DataLoader(ImageCSV(df[df.split == "val"], eval_tf), batch_size=64,
                            num_workers=a.workers)

        model = build_model(a.arch, pretrained=not a.no_pretrained).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
        loss_fn = nn.CrossEntropyLoss()

        best, best_ep = -1.0, -1
        os.makedirs("checkpoints", exist_ok=True)
        for ep in range(a.epochs):
            model.train()
            losses = []
            for x, y in train_dl:
                x, y = x.to(device), y.to(device)
                opt.zero_grad()
                loss = loss_fn(model(x), y)
                loss.backward()
                opt.step()
                losses.append(loss.item())
            sched.step()
            f1 = evaluate(model, val_dl, device)
            print(f"[{run}] epoch {ep + 1}/{a.epochs} loss {np.mean(losses):.4f} val macro-F1 {f1:.4f}")
            if f1 > best:
                best, best_ep = f1, ep + 1
                torch.save({"arch": a.arch, "state_dict": model.state_dict(), "args": vars(a)},
                           f"checkpoints/{run}.pt")
        row.update(status="ok", best_epoch=best_ep, val_macro_f1=round(best, 4))
    except Exception as e:
        row.update(status="failed", error=repr(e)[:200])
        traceback.print_exc()
    finally:
        row["train_time_s"] = round(time.time() - t0, 1)
        log_row(row)
        print(f"logged {run}: {row['status']}  val macro-F1 {row['val_macro_f1']}")


if __name__ == "__main__":
    main()
