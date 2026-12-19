"""Selective prediction: abstain when calibrated confidence < threshold.

The threshold is chosen on VALIDATION: the lowest threshold whose accepted
val predictions reach --target-acc (i.e. the largest coverage meeting the target).
It is then applied unchanged to phone photos, where we see whether the promise holds.

Usage: python scripts/selective.py --run resnet18_main_s0 --target-acc 0.95
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.common import load_predictions, softmax_np  # noqa: E402


def curve(conf, correct):
    """Coverage and accuracy when accepting the k most confident predictions, k = 1..n."""
    order = np.argsort(-conf)
    c = correct[order]
    k = np.arange(1, len(c) + 1)
    return k / len(c), np.cumsum(c) / k, conf[order]


def at_threshold(conf, correct, t):
    acc_mask = conf >= t
    cov = acc_mask.mean()
    acc = correct[acc_mask].mean() if acc_mask.any() else float("nan")
    return float(cov), float(acc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--target-acc", type=float, default=0.95)
    a = ap.parse_args()

    T = json.load(open(f"results/calibration_{a.run}.json"))["T"]
    data = {}
    for name in ["val", "phone"]:
        _, y, z = load_predictions(f"predictions/{a.run}_{name}.csv")
        p = softmax_np(z, T)
        data[name] = (p.max(1), p.argmax(1) == y)

    # choose threshold on val
    cov_v, acc_v, thr_v = curve(*data["val"])
    ok = np.nonzero(acc_v >= a.target_acc)[0]
    if len(ok):
        t = float(thr_v[ok.max()])
    else:
        t = 1.0
        print(f"WARNING: no threshold reaches {a.target_acc} on val; try a lower --target-acc")

    res = {"run": a.run, "T": T, "target_acc": a.target_acc, "threshold": t}
    plt.figure(figsize=(6, 4.5))
    for name, style in [("val", "-"), ("phone", "-")]:
        cov, acc, _ = curve(*data[name])
        plt.plot(cov, acc, style, label=name)
        c, ac = at_threshold(*data[name], t)
        res[f"{name}_coverage"], res[f"{name}_accuracy"] = c, ac
        res[f"{name}_accuracy_full"] = float(data[name][1].mean())
        plt.scatter([c], [ac], zorder=3)
        plt.annotate(f"{name}: cov {c:.2f}, acc {ac:.2f}", (c, ac), fontsize=8,
                     xytext=(5, -12), textcoords="offset points")
    plt.axhline(a.target_acc, ls="--", color="gray", lw=0.8)
    plt.xlabel("coverage (share of photos answered)")
    plt.ylabel("accuracy on answered photos")
    plt.title(f"{a.run}: threshold {t:.3f} chosen on val")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"results/coverage_accuracy_{a.run}.png", dpi=150)
    json.dump(res, open(f"results/selective_{a.run}.json", "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
