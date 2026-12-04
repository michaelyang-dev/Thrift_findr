# Accuracy improvements for real photos (started 2026-11-30)

Goal (user, 2026-11-30): raise accuracy on real thrift photos (brand, season/year, price) as much as possible,
working autonomously. Nothing here is committed unless the user asks.

## Baselines (team's results, manifest fingerprint 273706cd6e9c, 2,708 test photos)

| Model | clean: brand / season / price MdAPE | garment-only photos: brand / season / MdAPE |
|---|---|---|
| fine-tuned + category (deployed) | 66.5 / 79.8 / 27.0 | 36.3 / 25.7 / 37.9 |
| garment-only fine-tune | 44.2 / 33.6 / 33.8 | 49.7 / 34.6 / 30.3 |

Real photos (3 runnable garments, outputs/real/experiments.json): brand 0/3 from photos, 3/3 with the brand label;
no season or year verifiable (all garments 2020 or later, model knows 2014-2018).

## Environment fixes

- data/processed/fashiongen was built Oct 28 by an older builder (LINGERIE, 2,706 test, other splits). Rebuilt with
  scripts/build_fashiongen.py: now fingerprint 273706cd6e9c = the team's. Old manifest kept as manifest_oct28_backup.csv.
  The Oct 28 checkpoint (outputs/checkpoints/fashiongen/clip_vitb16_strong_category.pt) was trained on the OLD split:
  never evaluate it on the new test split (leakage).
- Garment masks re-parsed for the new manifest (outputs/masks/fashiongen/*_parsing.npz).
- pytest, gradio, pyobjc-framework-Vision installed in .venv. tests/test_price.py::test_interval_scale_reaches_target_
  coverage_on_val_and_transfers fails on Python 3.11 (slice as dict key; pre-existing, needs 3.12).

## Changes (code)

1. Label reading with Apple Vision (src/thriftfindr/vision_ocr.py; label_reader.vision_lines / ocr_backend):
   default on macOS, THRIFTFINDR_OCR=easyocr forces EasyOCR (tests do). Latin pass at the best of 4 turns + a
   Japanese pass; Japanese house/company names mapped to Latin lines (JAPANESE_NAMES); Latin-pass lines with
   Cyrillic/private-use glyphs dropped (they decoded as false CDG codes). Real tags: AD2025, FZ-T002, Margiela
   "2022 01" (-> SS2022) and the Japanese company names now read; EasyOCR missed the Margiela date.
2. datecodes: a CDG staple code (Z) without AD year uses the line's documented years (F = SHIRT, 2021-2027).
3. inference._dating: label candidates within two consecutive years (CDG AD year) -> the one whose half (SS/FW) the
   image model prefers; a label year range -> reported as final["year_range"], image year dropped when outside it.
   eval_real records year_range_low/high and year.in_final_range.
4. Brand-conditioned price: scripts/label_conditioning.py (exported scores; true brand stands in for a label read).
   On the OLD-split checkpoint: same-category kNN 22.9% test MdAPE -> same-category+brand 19.0% (within 25%: 53 ->
   61%); season with a brand prior +0.3 points only (not used). inference uses it when the brand comes from the
   label (label_conditioning_<run>.json; MIN_BRAND_COMPARABLES = 12). Rerun for every new run.
5. orientation.py + scripts/train_orientation.py: CLIP-feature rotation classifier. First try (452 val photos):
   85% on catalog test (99% when confident) but unreliable on real photos -> retrain on train masks + cut-outs.
6. cutout.py: SegFormer garment mask -> garment on white, centred, longer side 60% of the square (catalog front-view
   tops: 41% x 57%, centred, background 255).

## Training runs

| Run | Recipe | State |
|---|---|---|
| clip_vitb16_strong_epochs10_shootaug0.5_headaug0.2_category | clip_vitb16 strong + category, --shoot-aug 0.5 --head-aug 0.2, 10 epochs, seed 0, batch 64 | done 22:30 (Mac idle-slept 21:50-22:20; now under caffeinate). Test clean 63.0 / 68.5 / 28.4; garment-only 51.9 / 36.9 / 30.2 |
| clip_vitb16_strong_epochs10_seed1_shootaug0.5_headaug0.2_category | same, seed 1 | running (outputs/logs/improve/train_shootaug_seed1.log) |

### Inference options (test; chosen on val; scripts/export_conditions.py + compare_inference.py)

| | clean: brand / season / head MdAPE | garment-only |
|---|---|---|
| deployed fine-tuned + category (team) | 66.5 / 79.8 / 27.0 | 36.3 / 25.7 / 37.9 |
| shoot-aug s0 | 63.0 / 68.5 / 28.4 | 51.9 / 36.9 / 30.2 |
| + mirror | 63.9 / 69.5 / 28.4 | 52.1 / 37.9 / 29.5 |
| + brand offsets (val, per condition) | **67.2** / 69.5 / 28.4 | **55.9 / 37.9 / 29.5** |

Retrieval price (test MdAPE): deployed fusion 24.1; shoot-aug fusion 23.9; with the label's brand 19.8.
outputs/results/fashiongen/serving.json now serves shoot-aug s0 + mirror + cut-out + offsets (orientation off).

Real photos (outputs/real/variants_shootaug_s0.json): true brand prob/rank CDG tee 1.4% (9th) -> 18-23% (2nd);
CDG SHIRT (upright) 0.2% (9th) -> 12.5% (3rd); Junya x Stussy unchanged (~0.3%, 8-9th). Price with label brand:
CDG tee $147-157 (truth ~$80; original pipeline $340).

## Team-file safety

scripts/price_retrieval.py and make_final_assets.py REWRITE price_retrieval.json / final_summary.json from the locally
exported scores (dropping runs exported on Alex's desktop) and redraw report figures: do not run them here. Use
scripts/register_run.py RUN, which adds only that run's entries (retrieval settings, calibration temperatures) and
writes label_conditioning_<RUN>.json.

## Real-photo price truth (web, 2026-11-30)

- cdg-001 (CDG 'Ete 1986' tee): ~$80 US retail (Highsnobiety), 8,000 yen JP. Old model: $340; with label brand: $134.
- cdgshirt-002 (CDG SHIRT x NAST): not found; plain CDG SHIRT tees ~$84 (FWRD). With label brand: $108-124.
- junya-003 (Junya MAN x Stussy): not found; other 2020 Junya MAN collab tees $229 (Hypebeast).

## Next

- Train the shoot-aug model; export scores; price_retrieval + label_conditioning + calibration for it.
- Evaluate: clean + garment_only test (eval_occlusion with --out under results/fashiongen/improve), real photos.
- Orientation: retrain on train masks; test on real cut-outs.
- Then: seeds / ensemble, longer training, house offsets (team's ensemble_eval.py).
- Brand-conditioned pricing with the PHOTO's predicted brand (no label): no gain on val at any confidence cut-off (24.3 -> 24.5-25.5); not used.

### 2-seed ensemble (2026-12-01 ~00:00)

seed 1 test clean 63.7 / 69.2 / 28.5. Ensemble s0+s1 (+ mirror, + val-fitted offsets), test:
clean 68.8 / 71.0 / 28.0 (deployed 66.5 / 79.8 / 27.0); garment-only 57.2 / 39.0 / 28.8 (deployed 36.3 / 25.7 / 37.9).
serving.json now: run s0 + ensemble [s1], mirror, cut-out, offsets from compare_shootaug_s01.json.
Real photos (variants_shootaug_s01.json), cut-out: CDG tee image-only = Comme des Garcons (20.9%, rank 1) - first
photo-only correct real brand; CDG SHIRT rank 3-5; Junya x Stussy rank 7-9. Seed 2 training (train_shootaug_seed2.log).

### 3-seed ensemble (2026-12-01 ~01:10)

seed 2 test clean 63.2 / 68.1 / 27.6 (retrieval fusion 24.5; with label brand 19.8). Registered (register_run.py).
Ensemble s0+s1+s2 + mirror + offsets (compare_shootaug_s012.json), test:
clean 68.8 / 72.1 / 27.2 (2-seed 68.8 / 71.0 / 28.0); garment-only 58.7 / 40.0 / 28.8 (2-seed 57.2 / 39.0 / 28.8).
serving.json: ensemble [s1, s2], offsets from compare_shootaug_s012.json.
Real photos (variants_shootaug_s012.json), cut-out: CDG tee true brand 13.0% rank 4 (2-seed: 20.9%, rank 1);
CDG SHIRT 6.0% rank 3 (1.2%, rank 3); Junya 0.7% rank 9. Three garments are noise next to 2,700 test photos; the
final answers (label brand, dates, prices) are unchanged.

### Nearest-neighbour votes (scripts/knn_vote.py, knn_vote_s012*.json)

Features of every split under clean / garment_only (export_conditions.py --features). Vote of the k nearest train
items (same category) fused with the 3-seed ensemble, k/tau/w and offsets chosen on val. Test:
clean: brand 68.8 -> 70.2, season 72.1 -> 73.7, price 27.2 (head) -> 23.7 (fusion, already ~what the app does).
garment-only: brand 58.7 -> 59.5 (3-run index) / 58.1 (primary-run index, what the app could ship); season no gain;
price 28.8 -> 26.9 (index of clean+garment-only train photos, 3 runs) / 27.3 (primary run, clean index ~ the app).
Not shipped: on the real-photo-like condition the gain is within noise unless 3 runs x 2 conditions of train features
are shipped (~120 MB).

### ViT-L/14 gate and run (2026-12-01 ~02:00)

Frozen-feature logistic probe (current split, test): ViT-B/16 61.2 brand / 65.3 season; ViT-L/14 64.5 / 68.7
(+3.3 / +3.4). Gate passed: fine-tune clip_vitl14 --shoot-aug 0.5 --head-aug 0.2, 8 epochs, lr_backbone 1e-5,
grad-accum 4 (log: outputs/logs/improve/train_vitl14_shootaug.log).

### Sub-line pricing from the label (2026-12-01 ~03:00)

Within a house, sub-lines differ several-fold in price (tops: CDG PLAY median $115, CDG SHIRT $130, CDG main $375;
MM6 $335 vs Maison Margiela $380 overall 395 vs 695). label_reader.read_subline: the line name on the label
(PLAY / SHIRT / GIRL / TRICOT next to GARCONS, HOMME PLUS, CdG CdG, MM6, PLEATS PLEASE, HOMME PLISSE, ISSEY MIYAKE
MEN, MAN PINK, JOHN UNDERCOVER, STERLING RUBY), else an unambiguous CDG line letter (F A P N T R U; not S: SZ-T codes
are printed by other lines; the AD year is not line A). inference._price uses that sub-line's comparables (k, weight
from label_conditioning "same_category_and_subline") when it has >= MIN_BRAND_COMPARABLES of the category.
label_conditioning (s0, true sub-line, test): brand comparables 19.8% MdAPE / 58.5% within 25% -> sub-line 17.2% /
64.4%. Real photos (variants_shootaug_s012_subline.json): CDG SHIRT tee read as Shirt (label 'COMME des GARCONS
SHIRT' + FZ-T002): $106-170 -> $99-119 (plain CDG SHIRT tees retail ~$84). CDG tee (label 'CDG', code SZ-T028) and
Junya MAN (eYe; not a catalog sub-line) unchanged.
Tests: 576 passed (new: subline reading, subline pricing).

### ViT-L/14 fine-tune (finished 2026-12-01 06:20)

clip_vitl14_strong_lr_backbone1e-05_shootaug0.5_headaug0.2_category, 8 epochs (~33 min/epoch on M3 Max, grad-accum 4,
no grad-ckpt). Test single model: 66.8 / 71.2 / 25.9 (ViT-B s0 63.0 / 68.5 / 28.4). Retrieval price fusion 21.7
(ViT-B 23.9), with label brand 18.4 (19.8), with label sub-line 16.3 (17.2). Registered.
compare_vitl_{1,2,3,4}.json (+mirror +offsets), test clean | garment-only:
  L alone       70.2 / 72.2 / 25.9 | 60.8 / 42.3 / 27.3
  L + B s0      70.9 / 73.1 / 25.6 | 60.7 / 41.9 / 27.4
  L + B x3      70.7 / 73.2 / 26.0 | 60.6 / 41.7 / 27.9
  (B x3, previous serving: 68.8 / 72.1 / 27.2 | 58.7 / 40.0 / 28.8)
Real photos (variants_vitl14.json, variants_vitl14_b16x3.json): image-only true-brand probability no better (CDG
SHIRT cut-out: Raf Simons 90% with L alone; 59% with L + B x3); final brands/dates unchanged (labels). Prices from
L's index: CDG tee cut-out $205 (B index $157; truth ~$80), CDG SHIRT $110-134 (B $99-119; ~$84). Checking the
price index on garment-only queries (export_conditions --features for L) before choosing.
Garment-only price, single run, true brand (knn_vote_single_*.json): ViT-B index 20.4 / ViT-L index 19.3; without
brand 27.6 / 25.3. ViT-L's index is better on the real-photo stand-in too: kept as the primary (retrieval) run.
Calibration, garment-only test (brand ECE / season ECE / accuracy when confidence > 0.8): L alone 6.6 / 13.0 / 84.7%;
L + B x3 1.5 / 5.9 / 91.0% (accuracy equal: 57.1-58.1 brand, 41.7-42.3 season). The app shows these probabilities, so
serving.json = run L + ensemble [B s0, s1, s2], mirror, offsets from compare_vitl_4.json.

## Merge with Alex's "final" (0008192, pulled 2026-12-03)

His commit: garment type from the photo (GarmentTyper: frozen-CLIP probe + zero-shot, category "auto"), label-only
prediction (brand + type from the label, catalog median price), garment-type words read on care tags (incl. Russian),
brand-aware pricing with label_aware.json settings (for the old clip_vitb16_strong_* runs). Merged: _price keeps his
grouping and outputs (comparables_brand, image_only; the comparables shown are the brand's), with settings from
brand_pricing (label_conditioning_<run>.json, the serving runs) else his label_aware.json, plus the sub-line narrowing;
the "brand"/"knn_brand" fields are gone. predict: his garment type first, then cut-out with that category.
Fix in GarmentTyper: the cached frozen features (Oct 28) hold 8 photos the rebuilt manifest dropped; they are skipped.
Tests: 582 passed.

## Team vs improved system (scripts/compare_systems.py, 2026-12-03; improve/compare_systems.json)

A. Paired over the same 2,708 test photos (team: its per-photo predictions in occlusion.json; ours: serving.json),
   ours minus team with 95% bootstrap CI over products:
   clean:        brand 66.5 -> 70.7 (+4.2 [+1.9, +6.7]); season 79.8 -> 73.2 (-6.6 [-8.5, -4.8]);
                 price head 27.0 -> 26.0 (-1.0 [-2.2, +0.3])
   garment-only: brand 36.3 -> 60.6 (+24.3 [+21.2, +27.4]); season 25.7 -> 41.7 (+16.0 [+13.0, +18.9]);
                 price head 37.9 -> 27.9 (-10.0 [-13.1, -7.4]); team's own garment-only fine-tune: 49.7 / 34.6 / 30.3
   Masks: re-parsing 300 test photos on CPU gives pixel-identical maps to ours (MPS) and identical predictions, so
   device differences do not explain any gap with the team's masks.
B. Price with the label's brand (ViT-L run, clean test): label_conditioning settings and Alex's label_aware method
   pick the same k / weight (18.4% MdAPE, 62% within 25%); his val-scaled range of the brand's comparables covers
   51.3% (target 50) vs 47.3% with the category range -> adopted (label_conditioning writes interval_k / scale for
   brand and sub-line; _price uses them). Sub-line: 16.3% MdAPE, 67.5% within 25%, coverage 51.8%.
C. Real photos, merged code, type detected, front + labels: types 3/3 and label brands 3/3 for both model sets;
   photo-only brand 0/3 for both. Price: CDG tee ours $205 vs team stand-in $134 (retail ~$80); CDG SHIRT $110 vs
   $108 (~$84); Junya $278 vs $330 (similar collab tees ~$229). Two priced garments: no conclusion.
