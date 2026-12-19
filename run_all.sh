#!/usr/bin/env bash
# Full pipeline. Run ONLY after data/phone_test is committed and pushed.
set -e
python scripts/make_splits.py --web-dir data/web --val-frac 0.2
for arch in scratch resnet18; do
  for seed in 0 1 2; do
    python scripts/train.py --arch $arch --seed $seed
    python scripts/predict.py --run ${arch}_main_s${seed} --split val
  done
done
# --- all choices are final here; the phone test set is used once ---
for arch in scratch resnet18; do
  for seed in 0 1 2; do
    python scripts/predict.py --run ${arch}_main_s${seed} --split phone
    python scripts/calibrate.py --run ${arch}_main_s${seed}
    python scripts/selective.py --run ${arch}_main_s${seed} --target-acc 0.95
  done
done
python scripts/bootstrap.py --a resnet18_main --b scratch_main --seeds 0 1 2
python scripts/bootstrap.py --a resnet18_main --b scratch_main --seeds 0 1 2 --cluster
python scripts/failure_gallery.py --run resnet18_main_s0
