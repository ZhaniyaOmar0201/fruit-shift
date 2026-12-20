"""Direct test of H2: does the scratch model drop more from validation to phone than ResNet-18?

    python scripts/drop_diff.py                         # photos resampled one by one
    python scripts/drop_diff.py --cluster-col object_id # whole fruits resampled together
    python scripts/drop_diff.py --cluster-col session   # whole shooting sessions resampled together

drop(model)  = mean over seeds of (val macro-F1 - phone macro-F1)
difference   = drop(scratch) - drop(resnet18)

Paired bootstrap: in every resample the SAME validation images and the SAME phone photos are used
for both models; validation and phone photos are resampled independently (as for the domain drop).
B = 10000, rng seed 12345. Validation has no near-duplicate groups (115 pHash groups for 115 images,
data/web_index.csv), so validation images are always resampled one by one; --cluster-col groups the phone photos. H2 ("scratch drops more") is supported only if the whole CI is above 0.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.common import load_predictions, macro_f1  # noqa: E402

SEEDS = [0, 1, 2]
B = 10000


def load(model, split):
    preds, y, df = [], None, None
    for s in SEEDS:
        df, y, logits = load_predictions(f"predictions/{model}_s{s}_{split}.csv")
        preds.append(logits.argmax(1))
    return y, np.array(preds), df


def resample(rng, n, groups=None):
    if groups is None:
        return rng.integers(0, n, n)
    uniq = np.unique(groups)
    members = {g: np.nonzero(groups == g)[0] for g in uniq}
    return np.concatenate([members[g] for g in rng.choice(uniq, len(uniq), replace=True)])


def drop(yv, pv, yp, pp, iv, ip):
    return float(np.mean([macro_f1(yv[iv], pv[s][iv]) - macro_f1(yp[ip], pp[s][ip]) for s in range(len(SEEDS))]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cluster-col", choices=["object_id", "session"], default=None)
    a = ap.parse_args()
    yv, pv_s, _ = load("scratch_main", "val")
    _, pv_r, _ = load("resnet18_main", "val")
    yp, pp_s, dfp = load("scratch_main", "phone")
    _, pp_r, _ = load("resnet18_main", "phone")
    groups = dfp[a.cluster_col].to_numpy() if a.cluster_col else None
    nv, nph = len(yv), len(yp)

    iv, ip = np.arange(nv), np.arange(nph)
    d_s, d_r = drop(yv, pv_s, yp, pp_s, iv, ip), drop(yv, pv_r, yp, pp_r, iv, ip)

    rng = np.random.default_rng(12345)
    diffs = np.empty(B)
    for b in range(B):
        iv, ip = rng.integers(0, nv, nv), resample(rng, nph, groups)
        diffs[b] = drop(yv, pv_s, yp, pp_s, iv, ip) - drop(yv, pv_r, yp, pp_r, iv, ip)
    lo, hi = np.percentile(diffs, [2.5, 97.5])

    res = {"drop_scratch": d_s, "drop_resnet18": d_r, "difference": d_s - d_r,
           "ci95": [float(lo), float(hi)], "share_of_resamples_above_0": float((diffs > 0).mean()), "B": B,
           "phone_resampled_by": a.cluster_col or "photo"}
    os.makedirs("results", exist_ok=True)
    tag = a.cluster_col or "photo"
    json.dump(res, open(f"results/drop_difference_scratch_vs_resnet18_{tag}.json", "w"), indent=2)
    print(f"[phone resampled by {tag}] drop scratch {d_s:.3f} | drop resnet18 {d_r:.3f} | difference {d_s - d_r:+.3f} "
          f"[{lo:.3f}, {hi:.3f}] -> {'H2 supported' if lo > 0 else 'H2 not supported: CI includes 0'}")


if __name__ == "__main__":
    main()
