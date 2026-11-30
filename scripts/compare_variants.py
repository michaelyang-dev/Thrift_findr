"""Improvement experiments: each variant run against the baseline run of the same seed, on the same test photos.

python scripts/compare_variants.py [RUN ...]

A variant is the baseline recipe (fine-tuned CLIP ViT-B/16 + category, 8 epochs) with one change: the category
for the price head only (film_tasks), occlusion augmentation (shoot_aug / head_aug), house-balanced sampling,
more epochs, or another backbone. Its baseline is the run with the same configuration except those settings,
which for the same seed sees the same data order and augmentations, so variant minus baseline on the same test
photos is the effect of the change plus training noise. RUN defaults to every fine-tuned run with a
predictions file whose configuration differs from its baseline's.

Per variant run: house and season accuracy, house macro-F1, price MdAPE (price head), per-house recall, and the
paired differences to its baseline with 95% intervals over product groups (a product and products sharing a
photo stay together). Variants with several seeds also get the seed-paired difference: per-photo correctness
averaged over the seeds, so the interval covers the photos, not the seeds. Reads the saved test predictions
(outputs/results/fashiongen/predictions/finetune_<run>.csv) and run configurations; writes
outputs/results/fashiongen/variants.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_occlusion_runs import paired_mdape_ci  # noqa: E402

from thriftfindr import evaluation, paths  # noqa: E402
from thriftfindr.data import manifest  # noqa: E402
from thriftfindr.finetune import FinetuneConfig  # noqa: E402

DATASET = "fashiongen"
RESULTS = paths.RESULTS_DIR / DATASET
PRED = RESULTS / "predictions"
OUT = RESULTS / "variants.json"
# The settings an improvement experiment changes, at their baseline values.
BASELINE = {"backbone": "clip_vitb16", "epochs": 8, "film_tasks": "", "shoot_aug": 0.0, "head_aug": 0.0, "sampler": ""}
TASKS = ("brand", "season")


def config_of(run: str) -> FinetuneConfig:
    saved = json.loads((RESULTS / f"finetune_{run}.json").read_text())["config"]
    known = {f.name for f in fields(FinetuneConfig)}
    return FinetuneConfig(**{k: v for k, v in saved.items() if k in known})


def baseline_of(cfg: FinetuneConfig) -> FinetuneConfig:
    return FinetuneConfig(**{**{f.name: getattr(cfg, f.name) for f in fields(FinetuneConfig)}, **BASELINE})


def changes(cfg: FinetuneConfig) -> dict:
    return {k: getattr(cfg, k) for k, v in BASELINE.items() if getattr(cfg, k) != v}


def load_predictions(run: str, test: pd.DataFrame) -> pd.DataFrame:
    p = pd.read_csv(PRED / f"finetune_{run}.csv", dtype={"image_id": str}).set_index("image_id")
    if set(p.index) != set(test.index):
        raise SystemExit(f"{run}: its predictions are not the test split's photos")
    return p.reindex(test.index)


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, classes) -> float:
    f1 = []
    for c in classes:
        tp = np.sum((y_pred == c) & (y_true == c))
        denom = np.sum(y_pred == c) + np.sum(y_true == c)
        f1.append(2 * tp / denom if denom else 0.0)
    return float(np.mean(f1))


def run_metrics(p: pd.DataFrame, classes) -> dict:
    out = {t: float((p[f"{t}_pred"] == p[f"{t}_true"]).mean()) for t in TASKS}
    out["brand_macro_f1"] = macro_f1(p.brand_true.to_numpy(), p.brand_pred.to_numpy(), classes)
    ape = np.abs(p.price_pred - p.price_true) / p.price_true
    out["price_mdape_pct"] = float(100 * np.median(ape))
    out["brand_recall"] = {c: float((p.brand_pred[p.brand_true == c] == c).mean()) for c in classes}
    return out


def paired(variant: list[pd.DataFrame], base: list[pd.DataFrame], groups: np.ndarray, classes) -> dict:
    """Variant minus baseline, per-photo values averaged over the seed pairs, intervals over product groups."""
    out = {}
    for t in TASKS:
        ok_v = np.mean([(p[f"{t}_pred"] == p[f"{t}_true"]).to_numpy() for p in variant], axis=0)
        ok_b = np.mean([(p[f"{t}_pred"] == p[f"{t}_true"]).to_numpy() for p in base], axis=0)
        d = ok_v - ok_b
        out[t] = {"difference": float(d.mean()), "ci95": evaluation.group_bootstrap_ci(d, groups)}
    ape = lambda ps: np.median([(np.abs(p.price_pred - p.price_true) / p.price_true).to_numpy() for p in ps], axis=0)
    # one seed: the paired interval of the MdAPE difference; several: the per-photo median error over seeds
    a, b = ape(variant), ape(base)
    out["price_mdape"] = {"difference": float(100 * (np.median(a) - np.median(b))),
                          "ci95": paired_mdape_ci(a, b, groups)}
    truth = variant[0].brand_true.to_numpy()
    rec = lambda ps, c: float(np.mean([(p.brand_pred.to_numpy()[truth == c] == c).mean() for p in ps]))
    out["brand_recall_difference"] = {c: rec(variant, c) - rec(base, c) for c in classes}
    return out


def variant_runs() -> list[str]:
    runs = []
    for f in sorted(PRED.glob("finetune_*.csv")):
        run = f.stem.removeprefix("finetune_")
        if (RESULTS / f"finetune_{run}.json").exists() and changes(config_of(run)):
            runs.append(run)
    return runs


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="*")
    args = parser.parse_args(argv)
    test = manifest.load(DATASET).query("split == 'test'").set_index("image_id")
    groups = test.group_id.to_numpy()
    runs = args.runs or variant_runs()
    out = {"n_photos": int(len(test)), "n_groups": int(len(np.unique(groups))), "runs": {}, "variants": {}}
    families: dict[str, list[tuple[str, str]]] = {}
    for run in runs:
        cfg = config_of(run)
        if not changes(cfg):
            raise SystemExit(f"{run} is a baseline run, not a variant")
        base = baseline_of(cfg).run_name
        if not (PRED / f"finetune_{base}.csv").exists():
            print(f"skipping {run}: its baseline {base} has no predictions")
            continue
        classes = json.loads((RESULTS / f"finetune_{run}.json").read_text())["classes"]["brand"]
        pv, pb = load_predictions(run, test), load_predictions(base, test)
        out["runs"][run] = {"baseline": base, "seed": cfg.seed, "changes": changes(cfg),
                            "variant": run_metrics(pv, classes), "baseline_metrics": run_metrics(pb, classes),
                            "paired": paired([pv], [pb], groups, classes)}
        family = baseline_of(FinetuneConfig(**{**cfg.__dict__, "seed": 0})).run_name + " + " + \
            ", ".join(f"{k}={v}" for k, v in changes(cfg).items())
        families.setdefault(family, []).append((run, base))
    for family, pairs in families.items():
        if len(pairs) < 2:
            continue
        classes = out["runs"][pairs[0][0]]["variant"]["brand_recall"].keys()
        pv = [load_predictions(r, test) for r, _ in pairs]
        pb = [load_predictions(b, test) for _, b in pairs]
        out["variants"][family] = {"runs": [r for r, _ in pairs], "seeds": [out["runs"][r]["seed"] for r, _ in pairs],
                                   "paired": paired(pv, pb, groups, list(classes))}
    tmp = OUT.with_name(OUT.name + ".tmp")
    tmp.write_text(json.dumps(out, indent=2) + "\n")
    tmp.replace(OUT)
    pct = lambda d: f"{100 * d['difference']:+.1f} [{100 * d['ci95'][0]:+.1f}, {100 * d['ci95'][1]:+.1f}]"
    for run, r in out["runs"].items():
        v, b, d = r["variant"], r["baseline_metrics"], r["paired"]
        print(f"{run} (seed {r['seed']}) vs {r['baseline']}")
        print(f"  house  {100 * b['brand']:.1f} -> {100 * v['brand']:.1f}  {pct(d['brand'])}   "
              f"macro-F1 {100 * b['brand_macro_f1']:.1f} -> {100 * v['brand_macro_f1']:.1f}")
        print(f"  season {100 * b['season']:.1f} -> {100 * v['season']:.1f}  {pct(d['season'])}")
        print(f"  price MdAPE {b['price_mdape_pct']:.1f} -> {v['price_mdape_pct']:.1f}  "
              f"{d['price_mdape']['difference']:+.1f} [{d['price_mdape']['ci95'][0]:+.1f}, "
              f"{d['price_mdape']['ci95'][1]:+.1f}]")
        print("  house recall change: " + ", ".join(f"{c} {100 * x:+.0f}" for c, x in d["brand_recall_difference"].items()))
    for family, r in out["variants"].items():
        d = r["paired"]
        print(f"{family}, seeds {r['seeds']}: house {pct(d['brand'])}  season {pct(d['season'])}  "
              f"price MdAPE {d['price_mdape']['difference']:+.1f}")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
