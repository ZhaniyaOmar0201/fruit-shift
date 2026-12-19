"""Temperature scaling + ECE + reliability diagrams for one run.

T is fitted on VALIDATION logits only (minimise NLL), then applied unchanged to phone photos.

Usage: python scripts/calibrate.py --run resnet18_main_s0
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.common import ece, load_predictions, macro_f1, softmax_np  # noqa: E402

N_BINS = 15


def fit_temperature(logits, y):
    """Find T > 0 minimising cross-entropy of softmax(logits / T). Optimise log T so T stays positive."""
    z = torch.tensor(logits, dtype=torch.float64)
    t = torch.tensor(y, dtype=torch.long)
    log_T = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_T], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(z / log_T.exp(), t)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_T.detach().exp())


def reliability(ax, probs, y, title):
    conf, correct = probs.max(1), (probs.argmax(1) == y)
    edges = np.linspace(0, 1, N_BINS + 1)
    accs, centers, counts = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            accs.append(correct[m].mean()); centers.append((lo + hi) / 2); counts.append(m.sum())
    ax.bar(centers, accs, width=1 / N_BINS, edgecolor="black", alpha=0.7, label="accuracy in bin")
    ax.plot([0, 1], [0, 1], "--", color="gray", label="perfect calibration")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="confidence", ylabel="accuracy",
           title=f"{title}\nECE = {ece(probs, y, N_BINS):.3f}")
    ax.legend(loc="upper left", fontsize=7)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a = ap.parse_args()

    _, yv, zv = load_predictions(f"predictions/{a.run}_val.csv")
    _, yp, zp = load_predictions(f"predictions/{a.run}_phone.csv")
    T = fit_temperature(zv, yv)

    res = {"run": a.run, "T": T}
    fig, axes = plt.subplots(2, 2, figsize=(9, 9))
    for row, (name, y, z) in enumerate([("val", yv, zv), ("phone", yp, zp)]):
        p1, pT = softmax_np(z, 1.0), softmax_np(z, T)
        res[f"{name}_macro_f1"] = macro_f1(y, z.argmax(1))  # T does not change argmax
        res[f"{name}_ece_before"] = ece(p1, y, N_BINS)
        res[f"{name}_ece_after"] = ece(pT, y, N_BINS)
        reliability(axes[row, 0], p1, y, f"{name}: before (T=1)")
        reliability(axes[row, 1], pT, y, f"{name}: after (T={T:.2f})")
    fig.tight_layout()
    os.makedirs("results", exist_ok=True)
    fig.savefig(f"results/reliability_{a.run}.png", dpi=150)
    with open(f"results/calibration_{a.run}.json", "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
