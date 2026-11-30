"""Seed ensembles and post-hoc per-house bias offsets, from the exported scores (CPU, no model needed).

python scripts/ensemble_eval.py

For each model family with several training seeds (outputs/scores/fashiongen/*.npz):
  * single: the mean over seeds of each run's own test metrics (what the report's tables show);
  * ensemble: average the seeds' class probabilities (and the log of their price predictions) per photo;
  * ensemble + all photos: also average over the photos of a product (per-product accuracy);
  * paired difference ensemble minus the mean single run, with a 95% interval over product groups.
Post-hoc house offsets (improvement idea 6): additive offsets to the ensemble's log-probabilities of the
house, one per class, chosen on validation by coordinate ascent to maximise validation accuracy (or macro-F1),
then applied once to test. Writes outputs/results/fashiongen/ensemble.json.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from thriftfindr import evaluation, paths
from thriftfindr.data import manifest

SCORES = paths.OUTPUTS_DIR / "scores" / "fashiongen"
OUT = paths.RESULTS_DIR / "fashiongen" / "ensemble.json"
FAMILIES = {"finetuned_category": r"clip_vitb16_strong(_seed\d+)?_category",
            "finetuned_image": r"clip_vitb16_strong(_seed\d+)?_noinputs_category",
            "frozen_category": r"heads_clip_vitb16(_seed\d+)?"}
TASKS = ("brand", "season")


def load(run: str) -> dict:
    with np.load(SCORES / f"{run}.npz") as d:
        return {k: d[k] for k in d.files if k.split("_", 1)[0] in ("val", "test")}


def macro_f1(y, p, k) -> float:
    return evaluation.classification_metrics(y, p, k)["macro_f1"]


def fit_offsets(logp: np.ndarray, y: np.ndarray, objective: str, grid=np.linspace(-2, 2, 41), rounds: int = 4):
    """Per-class additive offsets on log-probabilities maximising accuracy or macro-F1 on (logp, y)."""
    k = logp.shape[1]
    b = np.zeros(k)

    def score(bb):
        pred = (logp + bb).argmax(1)
        return (pred == y).mean() if objective == "accuracy" else macro_f1(y, pred, k)

    best = score(b)
    for _ in range(rounds):
        changed = False
        for c in range(k):
            for v in grid:
                trial = b.copy(); trial[c] = v
                s = score(trial)
                if s > best + 1e-9:
                    best, b, changed = s, trial, True
        if not changed:
            break
    return b - b.mean(), best


def main() -> None:
    df = manifest.load("fashiongen").set_index("image_id")
    names = {t: sorted(df[t].unique()) for t in TASKS}  # label_maps order (sorted), as the checkpoints use
    out = {}
    for fam, pattern in FAMILIES.items():
        runs = sorted(p.stem for p in SCORES.glob("*.npz") if re.fullmatch(pattern, p.stem))
        if len(runs) < 2:
            continue
        data = [load(r) for r in runs]
        res = {"runs": runs}
        for split in ("val", "test"):
            ids = data[0][f"{split}_image_id"]
            assert all((d[f"{split}_image_id"] == ids).all() for d in data), "runs disagree on the photo order"
        ids = data[0]["test_image_id"]
        rows = df.loc[ids]
        groups, products = rows.group_id.to_numpy(), rows.product_id.to_numpy()
        for t in TASKS:
            y = rows[t].map({c: i for i, c in enumerate(names[t])}).to_numpy()
            probs = np.stack([d[f"test_{t}_prob"] for d in data])  # seeds x photos x classes
            single = (probs.argmax(2) == y).mean(1)  # per run
            ens = probs.mean(0)
            ok_ens = (ens.argmax(1) == y).astype(float)
            ok_single = (probs.argmax(2) == y).mean(0)  # per photo: share of runs right
            d = ok_ens - ok_single
            # all photos of a product, all seeds
            prod = pd.DataFrame(ens).groupby(products).transform("mean").to_numpy()
            first = ~pd.Series(products).duplicated().to_numpy()
            mv = (prod.argmax(1) == y)[first]
            res[t] = {"single_mean": float(single.mean()), "single_runs": single.tolist(),
                      "ensemble": float(ok_ens.mean()),
                      "ensemble_ci95": evaluation.group_bootstrap_ci(ok_ens, groups),
                      "ensemble_minus_single": float(d.mean()),
                      "ensemble_minus_single_ci95": evaluation.group_bootstrap_ci(d, groups),
                      "ensemble_all_photos_per_product": float(mv.mean()), "n_products": int(first.sum())}
        if "test_price_pred" in data[0]:
            y = rows.price.to_numpy(dtype=float)
            preds = np.stack([d["test_price_pred"] for d in data])
            ens = np.exp(np.log(preds).mean(0))
            ape = lambda p: np.abs(p - y) / y
            res["price"] = {"single_mean_mdape": float(np.mean([100 * np.median(ape(p)) for p in preds])),
                            "ensemble_mdape": float(100 * np.median(ape(ens)))}
        # post-hoc house offsets on the ensemble, fitted on validation
        vids = data[0]["val_image_id"]
        yv = df.loc[vids].brand.map({c: i for i, c in enumerate(names["brand"])}).to_numpy()
        yt = rows.brand.map({c: i for i, c in enumerate(names["brand"])}).to_numpy()
        lv = np.log(np.stack([d["val_brand_prob"] for d in data]).mean(0) + 1e-9)
        lt = np.log(np.stack([d["test_brand_prob"] for d in data]).mean(0) + 1e-9)
        res["brand_offsets"] = {}
        for objective in ("accuracy", "macro_f1"):
            b, val_score = fit_offsets(lv, yv, objective)
            before, after = lt.argmax(1), (lt + b).argmax(1)
            rec = lambda p: {names["brand"][c]: float((p[yt == c] == c).mean()) for c in range(len(names["brand"]))}
            res["brand_offsets"][objective] = {
                "offsets": dict(zip(names["brand"], np.round(b, 3).tolist())), "val_score": float(val_score),
                "test_accuracy_before": float((before == yt).mean()), "test_accuracy_after": float((after == yt).mean()),
                "test_macro_f1_before": macro_f1(yt, before, len(names["brand"])),
                "test_macro_f1_after": macro_f1(yt, after, len(names["brand"])),
                "test_accuracy_change_ci95": evaluation.group_bootstrap_ci(
                    (after == yt).astype(float) - (before == yt).astype(float), groups),
                "recall_before": rec(before), "recall_after": rec(after)}
        out[fam] = res
        print(f"== {fam} ({len(runs)} runs)")
        for t in TASKS:
            r = res[t]
            print(f"  {t}: single {100 * r['single_mean']:.1f}  ensemble {100 * r['ensemble']:.1f} "
                  f"({100 * r['ensemble_minus_single']:+.1f} [{100 * r['ensemble_minus_single_ci95'][0]:+.1f}, "
                  f"{100 * r['ensemble_minus_single_ci95'][1]:+.1f}])  ensemble+all photos "
                  f"{100 * r['ensemble_all_photos_per_product']:.1f}")
        if "price" in res:
            print(f"  price MdAPE: single {res['price']['single_mean_mdape']:.1f}  ensemble {res['price']['ensemble_mdape']:.1f}")
        for objective, r in res["brand_offsets"].items():
            print(f"  house offsets ({objective} on val): test acc {100 * r['test_accuracy_before']:.1f} -> "
                  f"{100 * r['test_accuracy_after']:.1f}, macro-F1 {100 * r['test_macro_f1_before']:.1f} -> "
                  f"{100 * r['test_macro_f1_after']:.1f}")
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    sys.exit(main())
