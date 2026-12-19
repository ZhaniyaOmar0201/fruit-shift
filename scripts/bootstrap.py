"""Main comparison and domain drop with bootstrap 95% CIs.

1) Main comparison (paired bootstrap over the SAME phone photos):
   delta = macro-F1(finetuned) - macro-F1(scratch). In each iteration one set of
   photo indices is resampled and used for BOTH models; delta is averaged over seeds.
2) Domain drop for the fine-tuned model: val macro-F1 - phone macro-F1.
   In each iteration val and phone are resampled INDEPENDENTLY.
CI = 2.5 and 97.5 percentiles of the bootstrap distribution.

--cluster resamples whole objects (object_id) instead of single photos:
a robustness check, because two shots of one fruit are not independent.

Usage: python scripts/bootstrap.py --a resnet18_main --b scratch_main --seeds 0 1 2
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.common import load_predictions, macro_f1  # noqa: E402


def load(prefix, seeds, split):
    preds, y, df = [], None, None
    for s in seeds:
        df, yy, z = load_predictions(f"predictions/{prefix}_s{s}_{split}.csv")
        assert y is None or (yy == y).all(), "files are not in the same order"
        y = yy
        preds.append(z.argmax(1))
    return df, y, np.stack(preds)  # preds: (n_seeds, n_items)


def resample(rng, n, groups=None):
    if groups is None:
        return rng.integers(0, n, n)
    uniq = np.unique(groups)
    chosen = rng.choice(uniq, len(uniq), replace=True)
    members = {g: np.nonzero(groups == g)[0] for g in uniq}
    return np.concatenate([members[g] for g in chosen])


def mean_f1(y, preds, idx):
    return np.mean([macro_f1(y[idx], p[idx]) for p in preds])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="resnet18_main", help="fine-tuned run prefix (without _sN)")
    ap.add_argument("--b", default="scratch_main", help="baseline run prefix")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--cluster", action="store_true")
    ap.add_argument("--cluster-col", default="object_id", help="object_id or session")
    a = ap.parse_args()
    rng = np.random.default_rng(12345)

    dfp, yp, pa = load(a.a, a.seeds, "phone")
    _, yp_b, pb = load(a.b, a.seeds, "phone")
    assert (yp == yp_b).all()
    _, yv, pav = load(a.a, a.seeds, "val")
    groups = dfp[a.cluster_col].to_numpy() if a.cluster else None
    n_p, n_v = len(yp), len(yv)
    all_p = np.arange(n_p)

    # point estimates + seed spread
    per_seed = {
        "a_phone": [macro_f1(yp, p) for p in pa], "b_phone": [macro_f1(yp, p) for p in pb],
        "a_val": [macro_f1(yv, p) for p in pav],
    }
    delta = mean_f1(yp, pa, all_p) - mean_f1(yp, pb, all_p)
    drop = mean_f1(yv, pav, np.arange(n_v)) - mean_f1(yp, pa, all_p)

    deltas, drops = np.empty(a.B), np.empty(a.B)
    for i in range(a.B):
        ip = resample(rng, n_p, groups)  # same photos for both models -> paired
        deltas[i] = mean_f1(yp, pa, ip) - mean_f1(yp, pb, ip)
        iv = rng.integers(0, n_v, n_v)  # independent resample of val
        ip2 = resample(rng, n_p, groups)
        drops[i] = mean_f1(yv, pav, iv) - mean_f1(yp, pa, ip2)

    res = {
        "seeds": a.seeds, "B": a.B, "unit": a.cluster_col if a.cluster else "photo",
        "per_seed_macro_f1": {k: [round(x, 4) for x in v] for k, v in per_seed.items()},
        "mean_std": {k: [round(float(np.mean(v)), 4), round(float(np.std(v, ddof=1)), 4)]
                     for k, v in per_seed.items()},
        "main_delta_phone": round(delta, 4),
        "main_delta_CI95": [round(float(x), 4) for x in np.percentile(deltas, [2.5, 97.5])],
        "domain_drop": round(drop, 4),
        "domain_drop_CI95": [round(float(x), 4) for x in np.percentile(drops, [2.5, 97.5])],
    }
    os.makedirs("results", exist_ok=True)
    tag = a.cluster_col if a.cluster else "photo"
    json.dump(res, open(f"results/bootstrap_{a.a}_vs_{a.b}_{tag}.json", "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
