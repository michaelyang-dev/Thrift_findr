"""How much does knowing the brand (read from the label) improve season and price? Exported scores only (CPU, seconds).

python scripts/label_conditioning.py [--run clip_vitb16_strong_category]

Simulates a correct label read by giving the TRUE brand to the pricing and dating steps, on val (to choose settings)
and test (to report):
  price   same-category comparables (as the app) vs same-category AND same-brand comparables, and same-category
          AND same-sub-line comparables (the label names a sub-line: CDG PLAY, MM6, ...), each fused with the price
          head (weight chosen on val), plus a brand x category median prior blended in log space;
  season  image probabilities vs image probabilities x P(season | brand)^a from the TRAIN split (a chosen on val).
Writes outputs/results/fashiongen/label_conditioning_<run>.json (settings + val/test numbers), read by inference.py.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from thriftfindr import paths, price
from thriftfindr.data import manifest

KS = (3, 5, 10, 20)
WEIGHTS = tuple(round(0.1 * i, 1) for i in range(11))
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
SMOOTH = 1.0  # add-one smoothing of the brand x season counts


def mdape(y, p) -> float:
    return float(np.median(np.abs(p - y) / y) * 100)


def within25(y, p) -> float:
    return float(np.mean(np.abs(p - y) / y <= 0.25) * 100)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="clip_vitb16_strong_category")
    ap.add_argument("--embedding", default="feat")
    args = ap.parse_args()

    m = manifest.load("fashiongen").set_index("image_id")
    d = np.load(price.scores_file(args.run))
    seasons = sorted(m.season.dropna().unique())
    brands = sorted(m.brand.unique())
    split = {}
    for s in ("train", "val", "test"):
        ids = d[f"{s}_image_id"]
        rows = m.loc[ids]
        split[s] = {"feat": price._normalize(d[f"{s}_{args.embedding}"]), "head": d[f"{s}_price_pred"],
                    "season_p": d[f"{s}_season_prob"], "brand_p": d[f"{s}_brand_prob"],
                    "price": rows.price.to_numpy(float), "cat": rows.category.to_numpy(),
                    "brand": rows.brand.to_numpy(), "season": rows.season.to_numpy(),
                    "subline": rows.subline.to_numpy()}
    tr = split["train"]

    # ---- price ---------------------------------------------------------------------------------------------
    def knn(s, k, by_brand):
        """by_brand: False (category only), True (and brand) or "subline" (and sub-line)."""
        q = split[s]
        key = "subline" if by_brand == "subline" else "brand"
        gi = tr["cat"] + ("|" + tr[key] if by_brand else "")
        gq = q["cat"] + ("|" + q[key] if by_brand else "")
        idx, sims = price.neighbours(tr["feat"], q["feat"], k, gi, gq)
        return price.knn_estimate(tr["price"], idx, sims)

    def interval(s, k, w, ik, by_brand, scale=1.0):
        """(low, high) log price: the comparables' scaled interquartile range, widened to hold the estimate."""
        q = split[s]
        key = "subline" if by_brand == "subline" else "brand"
        idx, sims = price.neighbours(tr["feat"], q["feat"], max(k, ik), tr["cat"] + "|" + tr[key],
                                     q["cat"] + "|" + q[key])
        est = np.log(price.fuse(q["head"], price.knn_estimate(tr["price"], idx[:, :k], sims[:, :k]), w))
        lo, hi = price.log_interval(tr["price"], idx[:, :ik], sims[:, :ik], scale)
        return np.minimum(lo, est), np.maximum(hi, est)

    prior = pd.DataFrame({"b": tr["brand"], "c": tr["cat"], "lp": np.log(tr["price"])})
    bc = prior.groupby(["b", "c"]).lp.median()
    b_only = prior.groupby("b").lp.median()

    def brand_prior(s):
        q = split[s]
        return np.exp([bc.get((b, c), b_only[b]) for b, c in zip(q["brand"], q["cat"])])

    res = {"run": args.run, "price": {}, "season": {}}
    for name, by_brand in (("same_category", False), ("same_category_and_brand", True),
                           ("same_category_and_subline", "subline")):
        best = None
        for k in KS:
            kv = knn("val", k, by_brand)
            for w in WEIGHTS:
                e = mdape(split["val"]["price"], price.fuse(split["val"]["head"], kv, w))
                if best is None or e < best[0]:
                    best = (e, k, w)
        _, k, w = best
        est = price.fuse(split["test"]["head"], knn("test", k, by_brand), w)
        res["price"][name] = {"k": k, "head_weight": w, "val_mdape": best[0],
                              "test_mdape": mdape(split["test"]["price"], est),
                              "test_within25": within25(split["test"]["price"], est)}
        if by_brand:  # the range of these comparables, scaled on val to hold half the prices (label_aware_eval)
            ik = max(k, 5)
            rng = {s: interval(s, k, w, ik, by_brand) for s in ("val", "test")}
            scale = price.interval_scale(np.log(split["val"]["price"]), *rng["val"], 0.5) or 1.0
            lo, hi = interval("test", k, w, ik, by_brand, scale)
            res["price"][name].update(interval_k=ik, scale=float(scale),
                                      test_coverage=price.coverage(np.log(split["test"]["price"]), lo, hi))
    # three-way: fused estimate (brand kNN) blended with the brand x category median
    k, w = res["price"]["same_category_and_brand"]["k"], res["price"]["same_category_and_brand"]["head_weight"]
    fv, ft = (price.fuse(split[s]["head"], knn(s, k, True), w) for s in ("val", "test"))
    pv, pt = brand_prior("val"), brand_prior("test")
    v = min(WEIGHTS, key=lambda u: mdape(split["val"]["price"], price.fuse(pv, fv, u)))
    est = price.fuse(pt, ft, v)
    res["price"]["brand_knn_plus_prior"] = {"k": k, "head_weight": w, "prior_weight": v,
                                            "val_mdape": mdape(split["val"]["price"], price.fuse(pv, fv, v)),
                                            "test_mdape": mdape(split["test"]["price"], est),
                                            "test_within25": within25(split["test"]["price"], est)}

    # ---- season --------------------------------------------------------------------------------------------
    counts = pd.crosstab(pd.Series(tr["brand"]), pd.Series(tr["season"])).reindex(index=brands, columns=seasons,
                                                                                    fill_value=0) + SMOOTH
    cond = (counts.T / counts.sum(1)).T  # P(season | brand)
    marg = counts.sum(0) / counts.values.sum()

    def season_acc(s, a, use_marg):
        q = split[s]
        logp = np.log(q["season_p"] + 1e-9) + a * np.log(cond.loc[q["brand"]].to_numpy())
        if use_marg:
            logp -= a * np.log(marg.to_numpy())
        pred = np.array(seasons)[logp.argmax(1)]
        return float(np.mean(pred == q["season"]) * 100)

    base = {s: season_acc(s, 0.0, False) for s in ("val", "test")}
    best = max(((a, mg) for a in ALPHAS for mg in (False, True)), key=lambda t: season_acc("val", *t))
    res["season"] = {"image_only": {"val_acc": base["val"], "test_acc": base["test"]},
                     "with_brand_prior": {"alpha": best[0], "divide_by_marginal": best[1],
                                          "val_acc": season_acc("val", *best), "test_acc": season_acc("test", *best)},
                     "p_season_given_brand": cond.round(4).to_dict(orient="index"),
                     "p_season": marg.round(4).to_dict()}
    out = paths.RESULTS_DIR / "fashiongen" / f"label_conditioning_{args.run}.json"
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "season"}, indent=1))
    print(json.dumps({k: v for k, v in res["season"].items() if k.startswith(("image", "with"))}, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
