# Fruit classifier: from web images to phone photos (DSSC5113, Option A)

Author: Zhaniya Omar

## Research question
How much does a fruit image classifier trained on web images lose on my own phone photos,
and can it tell when it is unsure?

## Hypothesis (written before any experiment)
1. The fine-tuned ResNet18 beats the from-scratch CNN on phone photos by at least 0.15 macro-F1,
   and the 95% paired-bootstrap CI of the difference does not include 0.
2. Both models drop from validation to phone photos; the from-scratch model drops more.
3. ECE is higher on phone photos than on validation. Temperature scaling lowers ECE on
   validation, but helps less on phone photos, because T is fitted on in-distribution data.
4. Most errors on phone photos come from the look-alike pair mandarin vs orange, and from bad light.

## Classes (fixed before collecting data)
`apple`, `banana`, `grape`, `mandarin`, `orange` — fruits sold everywhere in Almaty in December.
`mandarin` vs `orange` is a deliberate look-alike pair.

## Data

### Training data (web)
| Source | Licence | Classes | Used for |
|---|---|---|---|
| Fruits-360 (Mihai Oltean), Kaggle `moltean/fruits` | CC BY-SA 4.0 | Apple*, Banana*, Grape* (not Grapefruit), Mandarine, Orange | train only |
| Wikimedia Commons, MediaWiki API (`scripts/fetch_commons.py`) | free licence per file (CC BY, CC BY-SA, public domain), listed in `data/web_sources.csv` with author and URL | all | train + val |

- Fruits-360: at most 600 images per class, spread evenly over the variety folders (`scripts/fetch_fruits360.py`).
- Commons: at most 250 files per class from fruit categories and their direct sub-categories; files found
  under two classes were dropped as ambiguous. Only the official API was used, with a User-Agent and pauses.
- **Manual review**: I looked at every Commons image (`scripts/review_web.py`) and removed 679 of them —
  drawings, charts, people or buildings as the main subject, dishes, mixed fruits, trees far away,
  and citrus whose class was doubtful (mandarin-looking photos in "orange" and the other way round).
  Every removed file is listed with its reason in `data/web_removed.csv`; nothing was deleted silently.
- After review and de-duplication: **train 2,926** (Fruits-360 2,470 + Commons 456), **val 115** (Commons only:
  apple 30, banana 24, grape 15, mandarin 25, orange 21).

Fruits-360 images are frames from a video of a rotating fruit, so frames of one folder are
near-duplicates. They are therefore used for training only (see Splits).

### Phone test set (my own)
- 221 photos (apple 46, banana 42, grape 41, mandarin 44, orange 48), taken by me with an
  iPhone 15 Pro on 14–17 December 2026 at bazaars, supermarkets, at home and at the office.
- Originals are HEIC files. `scripts/convert_photos.py` turns them into JPEG (longer side 1600 px),
  keeps capture time and phone model in EXIF and removes GPS. `original_file` in `labels.csv`
  links every JPEG to its original.
- `session` in `labels.csv` groups photos of one class taken less than 45 s apart (same stall, same light).
- Pushed in commit **`b31b1d6`** (19 Dec 2026, 18:01), **before** any model was trained. Never changed afterwards:
  `git log -- data/phone_test` shows this single commit.
- `data/phone_test/labels.csv`: `file, label, object_id, place, notes`.
  `object_id` identifies the physical fruit; several shots of one fruit share it.
- GPS removed from EXIF by `convert_photos.py`; `check_test_set.py` confirms 0 files with GPS.
  The untouched HEIC originals are kept on my laptop to show at the defense.
- No faces: hands only. One photo (`mandarin_016`) was cropped on the phone to remove pinned photos with faces;
  one photo with a child in the frame and one with two different citrus fruits were removed (`excluded.csv`).

## Labeling rules
1. Label = the fruit that is in focus and covers the largest area of the photo.
2. If two different classes are in focus with a similar size, the photo is **excluded**
   (listed with reason in `data/phone_test/excluded.csv`).
3. All varieties count as one class: green, red and yellow apples are all `apple`;
   navel, blood and yellow oranges are all `orange`.
4. A cut fruit counts if a person can recognise it in 2 seconds (e.g. a halved orange, a peeled mandarin).
5. Mandarin vs orange: the label always comes from the seller's price tag (or from what I bought),
   never from size or shape. If there is no price tag, the photo is excluded.
6. Fruit in a transparent bag counts if more than half of it is visible.
7. A blurry photo is kept if the fruit is still recognisable, otherwise excluded.
8. `mandarin` includes all sizes and varieties, including large and bumpy ones (Sumo / dekopon type).
9. Green, red and dark grapes are all `grape`; a bunch or part of a bunch is one object.
   A bunch of bananas is one object.
10. Several shots of the same fruit get the same `object_id`.

Ambiguous examples:
| File | Decision | Rule |
|---|---|---|
| `mandarin_018.jpg` | `mandarin`: large, looks like an orange, price tag said "мандарин" | 5, 8 |
| `mandarin_015.jpg` | `mandarin`: bumpy Sumo-type variety | 8 |
| `orange_010.jpg` | `orange`: cut in half | 4 |
| `mandarin_027.jpg` | `mandarin`: peeled | 4 |
| `grape_036.jpg` | `grape`: red and green grapes together, one class | 9 |
| `banana_001.jpg` | same banana as three other photos → shared `object_id` `banana_001` | 10 |

Excluded photos are listed with the reason in `data/phone_test/excluded.csv`.

## Splits and leakage control
- **Phone test**: all my photos; never used for training, model selection, temperature or threshold.
- **Web train / val**: `scripts/make_splits.py`
  - exact duplicates removed; near-duplicates (pHash distance ≤ 6) grouped together;
  - split by group with a fixed seed (0), so a group is never in both train and val;
  - Fruits-360 groups go to train only; val = natural web images.
- `scripts/check_test_set.py --web-index data/web_index.csv` checks that no test photo
  appears in the web data.

## Method
- Baseline: small CNN from scratch (4 conv blocks, 1.17M parameters), 30 epochs, AdamW lr 1e-3, cosine schedule.
- Main model: ResNet-18 pretrained on ImageNet (11.2M parameters), new 5-class head, fully fine-tuned,
  10 epochs, AdamW lr 3e-4 (weight decay 1e-4), cosine schedule.
- Loss: cross-entropy. Input 224×224, ImageNet normalisation.
- Same augmentation for both: random resized crop, flip, rotation ±20°, colour jitter.
- Checkpoint = epoch with the best **validation** macro-F1.
- 3 seeds (0, 1, 2) for each model.
- Calibration: temperature scaling, T fitted on validation logits (NLL); ECE with 15 bins.
- Selective prediction: abstain if calibrated confidence < threshold. The threshold is the lowest
  one that gives ≥ 95% accuracy on validation; then it is applied unchanged to phone photos.
- CIs: paired bootstrap over the same phone photos (10,000 iterations) for fine-tuned − scratch;
  domain drop = val macro-F1 − phone macro-F1 with val and phone resampled independently.
  Robustness checks: the same bootstrap resampling whole fruits (`object_id`) or whole shooting sessions (`session`).
- Ablation: ResNet-18 without augmentation (3 seeds).
- Decision rule written before an extra run: the baseline gets 60 epochs only if seed 0 gains ≥ 0.03 val macro-F1.

## Results
All settings were chosen on validation; the phone test set was evaluated once (`notebooks/step4_evaluate.ipynb`).

### Macro-F1, mean ± std over 3 seeds (`results/val_vs_phone.csv`)
| Model | Validation (web) | Phone photos | Domain drop |
|---|---|---|---|
| SmallCNN from scratch (baseline) | 0.464 ± 0.036 | 0.367 ± 0.042 | 0.097 ± 0.076 |
| **ResNet-18 fine-tuned (main)** | 0.858 ± 0.017 | **0.788 ± 0.020** | 0.070 ± 0.022 |
| ResNet-18 without augmentation (ablation) | 0.836 ± 0.015 | 0.818 ± 0.011 | 0.018 ± 0.019 |

### Main comparison and domain drop, 95% bootstrap CIs (10,000 resamples, `results/bootstrap_*.json`)
| Quantity | Estimate | 95% CI |
|---|---|---|
| ResNet-18 − scratch on phone photos (paired, photos) | **+0.421** | **[0.359, 0.484]** |
| same, resampling whole fruits | +0.421 | [0.358, 0.486] |
| same, resampling shooting sessions | +0.421 | [0.340, 0.506] |
| Domain drop ResNet-18 (val − phone) | 0.070 | [0.001, 0.136] |
| Domain drop scratch | 0.097 | [0.004, 0.187] |
| Drop scratch − drop ResNet-18 (direct test of H2, `results/drop_difference_*.json`) | +0.027 | [−0.078, 0.127] |
| same, resampling shooting sessions | +0.027 | [−0.092, 0.143] |
| ResNet-18 with − without augmentation on phone | −0.031 | [−0.073, 0.011] |

### Calibration (mean over seeds, `results/calibration_*.json`)
| Model | T | ECE val before → after | ECE phone before → after |
|---|---|---|---|
| ResNet-18 | 1.56 | 0.090 → 0.081 | 0.116 → 0.059 |
| scratch | 1.86 | 0.197 → 0.167 | 0.194 → 0.104 |

### Selective prediction (ResNet-18, threshold for ≥ 95% accuracy on validation, `results/selective_*.json`)
| | Threshold | Coverage | Accuracy on answered | Accuracy without abstaining |
|---|---|---|---|---|
| Validation | 0.81–0.89 | 64% | 95.5% | 86% |
| Phone photos | same | 48% | 94.2% | 78% |

The scratch model never reaches 95% on validation at any threshold, so it cannot be made reliable by abstaining.

### Errors (ResNet-18, `results/confusion_resnet18_main_phone.png`, `results/failures_resnet18_main_s0.csv`)
- Mandarin ↔ orange is half of all errors (74 of 145 over 3 seeds); F1 orange 0.66, mandarin 0.70, banana 0.90.
- Failure gallery, all 53 errors of seed 0 by cause: look-alike 35, cut or peeled 9, background 5, light 3, angle 1.
  Pictures: `results/gallery_resnet18_main_s0_<cause>.png`.

### Hypotheses
1. Confirmed: +0.42 [0.36, 0.48], far above 0.15.
2. Partly: both models drop, but "scratch drops more" is not supported: drop(scratch) − drop(ResNet-18) = +0.027 [−0.078, 0.127] (by session: [−0.092, 0.143]), the CI includes 0 (`scripts/drop_diff.py`).
3. Partly: ECE is higher on phone photos before scaling, but temperature scaling helped **more** on phone photos, not less.
4. Partly: look-alike classes dominate (66% of errors); bad light is only 6%; cut or peeled fruit is the second cause (17%).

### Results that did not work
- Augmentation (crop, flip, rotation, colour jitter) did not help on phone photos: −0.031 [−0.073, 0.011].
- Training the baseline twice as long (60 epochs) did not help: val macro-F1 0.500 vs 0.477, train loss 0.46 → 0.26 —
  the scratch model over-fits the studio images of Fruits-360.

## Model weights
Trained weights (all 10 runs): https://drive.google.com/drive/folders/1W_l-VqRsQP4f-GLWPKn1lzCvsiep-S_k?usp=sharing

## Demo (one command)
```
pip install -r requirements.txt
python demo.py data/phone_test/images/banana_004.jpg  my_photo.jpg
python demo.py my_photo.jpg --threshold 0.5     # live change: another abstain threshold
python demo.py my_photo.jpg --T 1               # live change: no temperature scaling
```
Live demo (runs in the browser): https://huggingface.co/spaces/Zhaniya0201/fruit-shift-demo

## Reproduce
Hardware: Google Colab, Tesla T4 GPU; Python 3.13.18, torch 2.14.1 (versions in `requirements.txt`,
`results/colab_versions.txt` and in every row of `results/experiments.csv`).
Notebooks, run top to bottom:
1. `notebooks/step2_data.ipynb` — download Fruits-360 and Commons images, review, split, leakage check.
2. `notebooks/step3_train.ipynb` — 3 seeds × (scratch, ResNet-18, ResNet-18 no-aug); exact commands, e.g.
   `python scripts/train.py --arch resnet18 --seed 0`.
3. `notebooks/step4_evaluate.ipynb` — single evaluation on phone photos, CIs, calibration, selective prediction, errors.
Every number in the report can be recomputed from `predictions/*.csv` with
`calibrate.py`, `selective.py` and `bootstrap.py`, without the model.

## Experiment log
`results/experiments.csv`: every training run (10 runs, including the extra 60-epoch baseline run), with seed,
settings, best epoch, validation macro-F1, training time, device, library versions and the exact command.

## Limitations
- Validation is small (115 photos, only 15 grapes), so validation scores and the domain-drop CI are noisy.
- Because validation is small, the abstain threshold varies across seeds (0.81–0.89) and phone coverage with it (42–58%).
- Training budgets differ (30 vs 10 epochs; 60 epochs did not close the gap), so the result shows the value of ImageNet transfer learning in this setting, not of the ResNet-18 architecture alone.
- Mandarin vs orange is labelled by price tag; some of these photos cannot be told apart from the image alone.
- Commons images were reviewed by one person (me); some label noise may remain.

## AI use
I used Claude to help plan the workflow, analyse and interpret the experimental results, and draft this report. I chose the domain and classes, photographed and labelled the test set, ran every experiment, checked the review decisions, assigned the failure causes, and can explain every line of code and every number.
