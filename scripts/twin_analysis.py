"""How much do re-listed styles help? Test photos whose style the training catalog also sells, in another colour.

python scripts/twin_analysis.py

The splits keep a product (and products sharing a photo) in one split, but SSENSE often lists the same style in
several colourways as separate products, which can fall into different splits. A test photo has a *twin* when a
training product has the same house, category and retail price and the same name once leading colour words are
dropped ("Black Leather Slim Trousers" / "Navy Leather Slim Trousers"). For photos with and without a twin this
reports house and season accuracy of the fine-tuned and frozen models (with 95% intervals over product groups),
and the MdAPE of the best price model and of the median price of the true house and category (with the paired
interval of their difference). Reads the manifest and saved test predictions only; writes
outputs/results/fashiongen/twins.json.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_occlusion_runs import paired_mdape_ci  # noqa: E402

from thriftfindr import analysis, evaluation, paths  # noqa: E402
from thriftfindr.data import manifest  # noqa: E402

PRED = paths.RESULTS_DIR / "fashiongen" / "predictions"
OUT = paths.RESULTS_DIR / "fashiongen" / "twins.json"
# Leading words of Fashion-Gen product names that name a colour (or modify one); dropped to get the style.
COLOUR_WORDS = {
    "black", "white", "navy", "grey", "gray", "blue", "red", "indigo", "green", "off-white", "beige", "ivory", "pink",
    "khaki", "brown", "multicolor", "multicolored", "tan", "cream", "yellow", "orange", "burgundy", "purple", "heather",
    "heathered", "silver", "charcoal", "ecru", "slate", "teal", "camel", "taupe", "olive", "pale", "dark", "cobalt",
    "deep", "light", "nude", "dove", "military", "optic", "maroon", "mint", "fuchsia", "fluorescent", "rose", "oxblood",
    "turquoise", "petrol", "clay", "gold", "bronze", "lilac", "lavender", "sky", "royal", "powder", "stone", "sand",
    "rust", "wine", "plum", "mustard", "coral", "aqua", "emerald", "forest", "ash", "bone", "chalk", "mauve", "&",
    "and",
}


def style(name: str) -> str:
    """The product name without its leading colour words, lower-cased."""
    words = str(name).split()
    i = 0
    while i < len(words) - 1 and words[i].lower().strip(",") in COLOUR_WORDS:
        i += 1
    return " ".join(words[i:]).lower()


def twins(df: pd.DataFrame) -> pd.Series:
    """Per test photo (indexed by image_id): whether a training product of another product id has the same house,
    category, retail price and style."""
    key = lambda d: d.brand.astype(str) + "|" + d.category.astype(str) + "|" + d.price.round(2).astype(str) + "|" + \
        d.name.map(style)
    train = df[df.split == "train"]
    train_keys = dict(zip(key(train), train.product_id))  # one product id per key is enough to test "another product"
    train_sets = train.assign(k=key(train)).groupby("k").product_id.agg(set)
    test = df[df.split == "test"]
    k = key(test)
    has = [bool(kk in train_sets.index and (train_sets[kk] - {pid})) for kk, pid in zip(k, test.product_id)]
    del train_keys
    return pd.Series(has, index=test.image_id.to_numpy())


def acc(correct: np.ndarray, groups: np.ndarray) -> dict:
    """Accuracy (per-photo correctness, or its mean over runs) with a 95% interval over product groups."""
    return {"accuracy": float(correct.mean()), "ci95": evaluation.group_bootstrap_ci(correct.astype(float), groups),
            "n": int(len(correct))}


def main() -> None:
    df = manifest.load("fashiongen")
    test = df[df.split == "test"].set_index("image_id")
    has = twins(df).reindex(test.index)
    groups = test.group_id.to_numpy()
    subsets = {"all": np.ones(len(test), dtype=bool), "twin": has.to_numpy(), "no_twin": ~has.to_numpy()}
    out = {"definition": "a training product of another product id with the same house, category, retail price and "
                         "name once leading colour words are dropped",
           "n_test_photos": int(len(test)), "n_test_products": int(test.product_id.nunique()),
           "twin_photos": int(has.sum()), "twin_products": int(test[has.to_numpy()].product_id.nunique()),
           "accuracy": {}, "price": {}}
    # Every run of each model family (seeds), averaged per photo, as the report's headline numbers average seeds.
    families = analysis.discover(paths.RESULTS_DIR / "fashiongen")
    for label in ("finetuned_category", "finetuned_image", "frozen_category"):
        files = [PRED / (f"finetune_{r}.csv" if label.startswith("finetuned") else f"{r}.csv")
                 for r in families.get(label, {})]
        files = [f for f in files if f.exists()]
        if not files:
            continue
        preds = [pd.read_csv(f, dtype={"image_id": str}).set_index("image_id").reindex(test.index) for f in files]
        res = {}
        for s, m in subsets.items():
            res[s] = {}
            for t in ("brand", "season"):
                per_photo = np.mean([(p[f"{t}_pred"] == p[f"{t}_true"]).to_numpy() for p in preds], axis=0)
                res[s][t] = acc(per_photo[m], groups[m])
        out["accuracy"][label] = {**res, "runs": [f.stem for f in files]}
    best = json.loads((paths.RESULTS_DIR / "fashiongen" / "price_retrieval.json").read_text())["best"]
    pr = pd.read_csv(PRED / f"price_retrieval_{best['run']}.csv", dtype={"image_id": str}).set_index("image_id").reindex(test.index)
    col = {"fusion": "price_fusion", "head": "price_head", "knn_same_category": "price_knn_same_category",
           "knn_any": "price_knn_any"}[best["method"]]
    train = df[df.split == "train"]
    oracle = train.groupby(["brand", "category"]).price.median()
    y = test.price.to_numpy(dtype=float)
    orc = np.array([oracle.get((b, c), np.nan) for b, c in zip(test.brand, test.category)])
    ape_best = np.abs(pr[col].to_numpy(dtype=float) - y) / y
    ape_orc = np.abs(orc - y) / y
    for s, m in subsets.items():
        ok = m & np.isfinite(ape_orc) & np.isfinite(ape_best)
        out["price"][s] = {"best_mdape_pct": float(100 * np.median(ape_best[ok])),
                           "oracle_mdape_pct": float(100 * np.median(ape_orc[ok])),
                           "difference": float(100 * (np.median(ape_best[ok]) - np.median(ape_orc[ok]))),
                           "difference_ci95": paired_mdape_ci(ape_best[ok], ape_orc[ok], groups[ok]), "n": int(ok.sum())}
    out["best_price_model"] = {k: best[k] for k in ("run", "method", "label")}
    tmp = OUT.with_name(OUT.name + ".tmp")
    tmp.write_text(json.dumps(out, indent=2) + "\n")
    tmp.replace(OUT)
    print(f"twins: {out['twin_photos']} of {out['n_test_photos']} test photos "
          f"({100 * out['twin_photos'] / out['n_test_photos']:.1f}%), {out['twin_products']} of {out['n_test_products']} products")
    for label, a in out["accuracy"].items():
        print(f"  {label:20s} ({len(a['runs'])} runs) " + "  ".join(
            f"{s}: house {100 * a[s]['brand']['accuracy']:.1f} season {100 * a[s]['season']['accuracy']:.1f}" for s in subsets))
    for s, v in out["price"].items():
        print(f"  price {s:8s} best {v['best_mdape_pct']:.1f} vs true house+category median {v['oracle_mdape_pct']:.1f} "
              f"({v['difference']:+.1f} [{v['difference_ci95'][0]:+.1f}, {v['difference_ci95'][1]:+.1f}])")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
