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
| Fruits-360 (Mihai Oltean), Kaggle / Mendeley Data | TODO: licence of the version you download | Apple, Banana, Grape, Mandarine, Orange | train only |
| TODO: natural web images (source, licence) | TODO | all | train + val |

Fruits-360 images are frames from a video of a rotating fruit, so frames of one folder are
near-duplicates. They are therefore used for training only (see Splits).

### Phone test set (my own)
- 221 photos (apple 46, banana 42, grape 41, mandarin 44, orange 48), taken by me with an
  iPhone 15 Pro on 14–17 December 2026 at bazaars, supermarkets, at home and at the office.
- Originals are HEIC files. `scripts/convert_photos.py` turns them into JPEG (longer side 1600 px),
  keeps capture time and phone model in EXIF and removes GPS. `original_file` in `labels.csv`
  links every JPEG to its original.
- `session` in `labels.csv` groups photos of one class taken less than 45 s apart (same stall, same light).
- Pushed in commit TODO, **before** any model was trained. Never changed afterwards.
- `data/phone_test/labels.csv`: `file, label, object_id, place, notes`.
  `object_id` identifies the physical fruit; several shots of one fruit share it.
- GPS removed from EXIF (`check_test_set.py --strip-gps`). Capture time and phone model are kept.
  The untouched originals are kept on my laptop to show at the defense.
- No people in the photos. Any accidental face or price tag with a name is blurred before commit.

## Labeling rules
1. Label = the fruit that is in focus and covers the largest area of the photo.
2. If two different classes are in focus with a similar size, the photo is **excluded**
   (listed with reason in `data/phone_test/excluded.csv`).
3. All varieties count as one class: green, red and yellow apples are all `apple`;
   "korolek" and "sharon" are both `persimmon`.
4. A cut fruit counts if a person can recognise it in 2 seconds (e.g. a halved pomegranate).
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
- Baseline: small CNN from scratch (4 conv blocks, ~1.2M parameters), 30 epochs, AdamW lr 1e-3.
- Main model: ResNet18 pretrained on ImageNet, fully fine-tuned, 10 epochs, AdamW lr 3e-4.
- Same augmentation for both: random resized crop, flip, rotation ±20°, colour jitter.
- Checkpoint = epoch with the best **validation** macro-F1.
- 3 seeds (0, 1, 2) for each model.
- Calibration: temperature scaling, T fitted on validation logits (NLL); ECE with 15 bins.
- Selective prediction: abstain if calibrated confidence < threshold. The threshold is the lowest
  one that gives ≥ 95% accuracy on validation; then it is applied unchanged to phone photos.
- CIs: paired bootstrap over the same phone photos (10,000 iterations) for fine-tuned − scratch;
  domain drop = val macro-F1 − phone macro-F1 with val and phone resampled independently.
  Robustness check: the same bootstrap resampling whole fruits (`--cluster`).

## Results
TODO after running `run_all.sh`: table of mean ± std over seeds, CIs, reliability diagrams,
coverage–accuracy plot, failure gallery, negative result.

## Reproduce
Hardware: TODO (e.g. Google Colab, Tesla T4). Library versions are logged in `results/experiments.csv`.
```
pip install -r requirements.txt
# put web images in data/web/<class>/<source>/...
python scripts/check_test_set.py --test-dir data/phone_test
./run_all.sh
```
Every number in the report can be recomputed from `predictions/*.csv` with
`calibrate.py`, `selective.py` and `bootstrap.py`, without the model.

## Experiment log
`results/experiments.csv`: every training run, including failed ones, with the exact command.
