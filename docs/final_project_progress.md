# Final project: progress and how to resume

Working branch: `final-project` (local; checkpoint commits, nothing pushed). Started 2026-11-04 from the
submitted midterm (`MidtermReport.pdf`). Update this file at every milestone.

## Long-running jobs (GPU queue): resumable by design

- Queue: `configs/final_experiments.yaml`, run by `scripts/run_queue.py` (detached, under `caffeinate`).
  Status: `outputs/logs/queue/status.json`; per-job logs: `outputs/logs/queue/<job>.log`.
- A job is done when all its `outputs` exist; finished jobs are skipped on restart. Fine-tuning saves a
  resume file after every epoch (`outputs/checkpoints/fashiongen/<run>.resume.pt`) and continues from the
  last finished epoch; results JSONs are written atomically and last.
- **Restart after a reboot / kill** (from the repo root):
  `nohup caffeinate -i -s .venv/bin/python scripts/run_queue.py >> outputs/logs/queue/runner.log 2>&1 < /dev/null &`
  Check first that no other `run_queue.py` is running (`pgrep -fl run_queue`): two runners would train
  the same run.
- Edit the job file only atomically (write a temp file, then rename); the runner re-reads it after every
  job and keeps the previous list if a read fails.

## Status (update as jobs finish)

| Item | State |
|---|---|
| Fine-tuned CLIP + category, seed 0 | done: test brand 66.5%, season 79.8%, MSRP MdAPE 27.0% (frozen: 54.8 / 59.2 / 31.0) |
| Exported scores of that run | done (`outputs/scores/fashiongen/clip_vitb16_strong_category.npz`) |
| Fine-tuned image only, seed 0 | done: test brand 67.2%, season 79.8%, MSRP MdAPE 29.3% |
| DINOv2 / ResNet-50 / FashionCLIP features + baselines | done (probe brand/season: CLIP 58.2/66.0, FashionCLIP 56.1/61.6, DINOv2 52.4/53.4, ResNet-50 46.0/40.8) |
| Robustness | done: brand under corruptions frozen 54.8 -> 37.8, fine-tuned 66.5 -> 61.5 (mean of 6 corruptions x 3 severities) |
| Grad-CAM, fine-tuned | done (+ `scripts/explain_compare.py`: frozen vs fine-tuned on the same photos) |
| Garment parsing + occlusion | done: season with the garment removed 72.3%, garment only 25.7% (fine-tuned + category) |
| Runway transfer | done: 5,661 Europeana catwalk photos of 348 shows; fine-tuned + category names the house for 20.2% (9-way, always naming the most common house: 15.5%), season (2014-18 shows) 7.2% vs majority 29.3% |
| Garment-only fine-tune (`--input-condition garment_only`) | done: on garment-only test photos 49.7% house / 34.6% season / MdAPE 30.3%, i.e. +13.4 [+10.6, +16.2] and +8.9 [+6.1, +11.7] points over the full-photo model on the same photos; with the garment painted out it falls to 21.8% / 21.8% |
| Runway rerun with padded (uncropped) photos | done: almost no change (fine-tuned 20.2% -> 20.0%, frozen 21.2% -> 21.4%), so the centre crop does not explain the transfer failure |
| Seeds 1-2 of both fine-tuned models | done (2026-11-05 13:58): fine-tuned + category 67.1 / 79.6 / MdAPE 27.2 (3 seeds), image only 68.3 / 79.4 / 30.0 (3 seeds); the category input lowers fine-tuned house accuracy by 1.2 points [-2.2, -0.2] (within either model's seed range) and improves price by 2.8 MdAPE points. The queue is finished (33 jobs; only the first runway attempt failed, its retry succeeded) |

## Components (code)

Built and tested: analysis + report assets (`analysis.py`, `make_final_assets.py`), retrieval pricing
(`price.py`, `price_retrieval.py`), label reading (`label_reader.py`, `datecodes.py`,
`synthetic_labels.py`), demo (`inference.py`, `app/app.py`, `eval_real.py`), robustness + Grad-CAM
(`robustness.py`, `explain.py`), zero-shot / FashionCLIP (`zeroshot.py`), infrastructure tests.
An independent code review's findings are all fixed (2026-11-04; 533 tests passed then). New since then: the occlusion study (`parse_garments.py`, `occlusion.py`,
`eval_occlusion.py`), per-pose analysis (`pose_analysis.py`), a held-out label benchmark
(`synthetic_labels.py --set heldout`), and the runway transfer test (`eval_runway.py`, data built with
`build_europeana_runway.py`).

**After any run finishes (CPU, minutes; idempotent), in this order:**
```bash
export THRIFTFINDR_DEVICE=cpu
.venv/bin/python scripts/price_retrieval.py      # needs the run's exported scores
.venv/bin/python scripts/make_final_assets.py    # tables, figures, final_summary.json (calibration for the demo)
.venv/bin/python scripts/pose_analysis.py
.venv/bin/python scripts/zero_shot.py --reuse-zero-shot
.venv/bin/python scripts/make_report_numbers.py  # LaTeX macros for the report text
```

## Report and deliverables

Claim checks: the report was claim-checked twice (98 findings applied on 2026-11-04; 66 more on the runway
section, slides, webpage and seed wording on 2026-11-05, each confirmed by a second reader, applied and reviewed
again). 550 tests pass.

Automatic refresh: `scripts/refresh_report.py` runs every CPU step (price retrieval, final assets, pose,
zero-shot, numbers, slide figures), compiles the report, the slides and the speaker notes
(`slides_notes.tex`), and regenerates the webpage and the README's results block (`update_readme.py`); about
90 s, and figures are byte-identical when nothing changed.
The queue runs it after the garment-only jobs and after every seed export (`refresh_*` jobs).

The garment-only and padded-runway interpretations are written (no `TODO(interpretation)` left).
After the seeds: recount the most common wrong houses (webpage confusion caption, report caption).
Final claim check done on 2026-11-05 (with 3 + 2 fine-tuned seeds; wording now follows interval flags such as
`\CatInputAccNull`). Done after the last seed: the automatic refresh, the demo screenshot retaken with the served run
(`scripts/demo_screenshot.py`), and the image-only-dependent wording (interval flags).

- Report: `reports/final/` (`latexmk -pdf final.tex`); all sections drafted and claim-checked (98 findings
  applied); numbers are macros from `scripts/make_report_numbers.py`.
- Slides: `reports/final/slides/slides.tex` (Beamer, same macros; `latexmk -pdf slides.tex`). The PDF contains
  dataset images and is git-ignored.
- Webpage: `docs/index.html` from `scripts/make_webpage.py` (same numbers, our plots only).
- README rewritten for the final project.
- After the seeds / garment-only run: rerun the CPU refresh list above, then `make_webpage.py`, recompile the
  report and slides, and check the text that depends on single-seed numbers. Seed-count wording switches by
  itself (`\ifoneseed` in `final.tex` / `slides.tex`, from `\FTCatSeeds`); generated captions count seeds.
- Garment-only text: guarded on the paired comparison JSON
  (`occlusion_compare_clip_vitb16_strong_garmentonly_category__clip_vitb16_strong_category.json`); the numbers
  (`\OccGOCat*`, `\GOvsFT*`) and the interpretation are in place (`\ifgarmentonly` in final.tex / slides.tex).

## Waiting on the team

- Real thrift-store photos (guide: `docs/real_photos.md`; template: `configs/real_photos_template.csv`).
- Course requirements for the report / presentation / webpage.

## Improvement experiments (started 2026-11-05, after the final report)

The user approved trying the improvement ideas 2, 4, 5, 6, 7 and, if possible, 1 (time is not a constraint):

| # | Idea | How | State |
|---|---|---|---|
| 7 | Seed ensemble | `scripts/ensemble_eval.py` (CPU, exported scores) | done: fine-tuned + category house 67.1 -> 69.5 (+2.5 [+1.7, +3.2]), season 79.6 -> 81.3, MdAPE 27.2 -> 26.3; with all photos of a product 75.1 / 88.2 |
| 6a | Post-hoc house offsets | same script: per-house logit offsets fitted on val | done: ensemble house 69.5 -> 71.1 (accuracy objective) / 71.9 (macro-F1 objective) |
| 6b | Balanced sampling by house | `--sampler brand` | to run |
| 5 | Category only for the price head | `--film-tasks price` | to run |
| 2 | Less reliance on the photo shoot | `--shoot-aug 0.3 --head-aug 0.2` (train-time garment-only / no-head photos), then occlusion + runway evals | to run |
| 4 | Bigger backbone | `clip_vitl14` (CLIP ViT-L/14); memory/speed benchmark first, then frozen-feature probe as a gate | benchmark done (gradient checkpointing, fp32, chunks of 8: 3.2 s per chunk, 5.5 GB, ~1.5 h/epoch, ~12 h/run; bf16 slower); gate jobs in the job file, not run |
| 1 | Longer training | `--epochs 16` | to run |

New code (uncommitted; the user commits): FinetuneConfig fields `film_tasks`, `shoot_aug`, `head_aug`, `sampler`, `grad_ckpt`;
`occlusion.RandomConditionFn`; backbone `clip_vitl14`; `tests/test_improvements.py`. Each variant is first run with seed 0 and
compared with the seed-0 baseline (paired over test photos); promising ones get seeds 1-2. Jobs will run from
`configs/improvement_experiments.yaml` with `scripts/run_queue.py --jobs configs/improvement_experiments.yaml` (detached, resumable).

### Checkpoint 2026-11-05: paused by the user until next week

Nothing is running: no GPU jobs, and the code-review workflow was stopped before any reviewer reported, so the new
code is **not reviewed yet**. Nothing below is committed (the user commits): modified `src/thriftfindr/finetune.py`,
`occlusion.py`, `scores.py`, `models/backbones.py`, `scripts/eval_runway.py`, this file; new `scripts/ensemble_eval.py`,
`scripts/compare_variants.py`, `configs/improvement_experiments.yaml`, `tests/test_improvements.py`,
`outputs/results/fashiongen/ensemble.json`. Last full test run: 554 passed, 1 xfailed (before compare_variants.py).

- `scripts/compare_variants.py` (new, compiles, never run, no test yet): each variant run against the baseline with the
  same seed (configuration from `finetune_<run>.json` with the experiment settings reset), paired differences over
  product groups for house / season accuracy and price MdAPE, house macro-F1, per-house recall; pooled over seeds when a
  variant has several. Writes `outputs/results/fashiongen/variants.json`.
- `configs/improvement_experiments.yaml` (new, `--dry-run` lists all 10 jobs as pending): ViT-L/14 features + linear probe
  (gate), then seed-0 runs of `--film-tasks price`, `--sampler brand`, `--shoot-aug 0.3 --head-aug 0.2` (+ its occlusion
  comparison and runway transfer to `fashiongen_transfer_shootaug.json`, leaving the report's runway table alone),
  `--epochs 16` (validation accuracy was still rising at epoch 8 of 8), then `compare_variants.py`. The ViT-L/14
  fine-tune job is commented out until the gate passes. About 1 h (gate) + 3 x 3 h + 6 h of GPU time.

Next, in order:
1. Redo the code review of the uncommitted changes (the stopped review's brief is in this session's workflow scripts,
   `review-improvement-code`). Also check: `--sampler` and `--film-tasks` have no CLI choices, so a typo only fails (or
   silently does nothing) at training time; `RandomConditionFn` randomness differs across persistent workers and epochs;
   every checkpoint consumer (demo `inference.py`, `explain.py`, `robustness.py`, `occlusion.predict_condition`) routes
   heads with `heads_forward(g, f)` and none assumes 768-d features.
2. Add a small test for `compare_variants.py`; rerun the full suite.
3. `pgrep -fl run_queue` (nothing else on the GPU), then launch detached:
   `nohup caffeinate -i -s .venv/bin/python scripts/run_queue.py --jobs configs/improvement_experiments.yaml >> outputs/logs/queue/runner.log 2>&1 < /dev/null &`
4. Gate: if the ViT-L/14 probe clearly beats ViT-B/16's (58.2% house, 66.0% season), uncomment `ft_vitl14_s0`.
5. Variants that beat their baseline get seeds 1-2 (seed-paired comparison), then possibly one combined recipe and a
   report/slides update (ensemble + offsets results are ready for that already).
