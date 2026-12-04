"""How a reseller would use the app: photograph the front and the brand label, nothing typed in.

Two additions, measured on the Fashion-Gen splits from each fine-tuned run's exported scores (CPU, seconds):

1. Garment type from the photo. A logistic regression on the run's own encoder feature (`feat`, the image
   embedding before the category FiLM, so it does not depend on the category input) predicts the 11
   Fashion-Gen categories. C is chosen on val; test accuracy is reported.
2. Price once the label names the brand. Comparables are searched within the same category AND the brand the
   label read (all of the category if the brand has no train item there), and fused with the price head.
   k, the fusion weight and the range's scale are chosen on val, with the true brand standing in for a label
   the reader got right (on real labels it was never wrong when it answered, Sec. OCR of the report). The
   baseline is the app's current price (same-category comparables, settings from price_retrieval.json).

Writes outputs/results/fashiongen/label_aware.json; ThriftFindr reads its per-run settings.

    .venv/bin/python scripts/label_aware_eval.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from thriftfindr import paths, price
from thriftfindr.data import manifest

RUNS = ["clip_vitb16_strong_category", "clip_vitb16_strong_seed1_category", "clip_vitb16_strong_seed2_category"]
CS = (0.1, 1.0, 10.0)
KS = (1, 3, 5, 10, 20)
OUT = paths.OUTPUTS_DIR / "results" / "fashiongen" / "label_aware.json"


def mdape(y, p) -> float:
    return float(100 * np.median(np.abs(p - y) / y))


def within(y, p, tol=0.25) -> float:
    return float(np.mean(np.abs(p - y) / y <= tol))


def split(data, df, s: str) -> dict:
    ids = data[f"{s}_image_id"]
    rows = df.loc[ids]
    return {"feat": price._normalize(data[f"{s}_feat"]), "head": data[f"{s}_price_pred"].astype(float),
            "price": rows.price.to_numpy(float), "category": rows.category.to_numpy(),
            "brand": rows.brand.to_numpy(), "product": rows.product_id.to_numpy()}


def knn(train, query, k: int, by_brand: bool, interval_k: int | None = None, scale: float = 1.0):
    gi = np.char.add(np.char.add(train["category"].astype(str), "|"), train["brand"].astype(str)) if by_brand \
        else train["category"]
    gq = np.char.add(np.char.add(query["category"].astype(str), "|"), query["brand"].astype(str)) if by_brand \
        else query["category"]
    m = max(k, interval_k or k)
    idx, sims = price.neighbours(train["feat"], query["feat"], m, gi, gq)
    if by_brand:  # a (category, brand) pair with no train item searched everything: fall back to the category
        empty = ~np.isin(gq, np.unique(gi))
        if empty.any():
            i2, s2 = price.neighbours(train["feat"], query["feat"][empty], m, train["category"],
                                      query["category"][empty])
            idx[empty], sims[empty] = i2, s2
    est = price.knn_estimate(train["price"], idx[:, :k], sims[:, :k])
    lo, hi = price.log_interval(train["price"], idx[:, :interval_k or k], sims[:, :interval_k or k], scale)
    return est, lo, hi


def run_one(run: str, df) -> dict:
    with np.load(price.scores_file(run)) as z:
        data = {k: z[k] for k in z.files}
    tr, va, te = (split(data, df, s) for s in ("train", "val", "test"))
    out = {"run": run}

    # 1. garment type
    best = None
    for c in CS:
        clf = LogisticRegression(C=c, max_iter=2000).fit(tr["feat"], tr["category"])
        acc = float((clf.predict(va["feat"]) == va["category"]).mean())
        if best is None or acc > best[1]:
            best = (c, acc, clf)
    c, val_acc, clf = best
    pred = clf.predict(te["feat"])
    out["category"] = {"C": c, "val_acc": val_acc, "test_acc": float((pred == te["category"]).mean()),
                       "majority_test_acc": float((te["category"] == max(set(tr["category"]),
                                                   key=list(tr["category"]).count)).mean()),
                       "n_test": int(len(pred))}

    # 2a. the app's current price (same-category comparables + head), settings from price_retrieval.json
    r = json.loads((paths.OUTPUTS_DIR / "results/fashiongen/price_retrieval.json").read_text())["runs"][run]
    k0, w0 = r["knn_same_category"]["k"], r["fusion"]["weight"]
    cur_te = price.fuse(te["head"], knn(tr, te, k0, False)[0], w0)
    out["current"] = {"k": k0, "weight": w0, "test_mdape": mdape(te["price"], cur_te),
                      "test_within25": within(te["price"], cur_te)}
    # 2b. brand + category comparables, k and weight chosen on val
    val_knn = {k: knn(tr, va, k, True)[0] for k in KS}
    grid = [(k, w) for k in KS for w in price.FUSION_WEIGHTS]
    kb, wb = min(grid, key=lambda kw: mdape(va["price"], price.fuse(va["head"], val_knn[kw[0]], kw[1])))
    # range: the brand comparables' quartiles, scaled on val to hold half the prices
    ik = max(kb, 5)
    _, lo_v, hi_v = knn(tr, va, kb, True, ik)
    est_v = price.fuse(va["head"], val_knn[kb], wb)
    lo_v, hi_v = np.minimum(lo_v, np.log(est_v)), np.maximum(hi_v, np.log(est_v))
    scale = price.interval_scale(np.log(va["price"]), lo_v, hi_v, 0.5) or 1.0
    k_te, lo_t, hi_t = knn(tr, te, kb, True, ik, scale)
    est_t = price.fuse(te["head"], k_te, wb)
    lo_t, hi_t = np.minimum(lo_t, np.log(est_t)), np.maximum(hi_t, np.log(est_t))
    out["brand_known"] = {"k": kb, "weight": wb, "interval_k": ik, "scale": scale,
                          "val_mdape": mdape(va["price"], est_v), "test_mdape": mdape(te["price"], est_t),
                          "test_within25": within(te["price"], est_t),
                          "test_coverage": price.coverage(np.log(te["price"]), lo_t, hi_t)}
    # reference: the median train price of the true brand and category
    med = {}
    for c_, b_, p_ in zip(tr["category"], tr["brand"], tr["price"]):
        med.setdefault((c_, b_), []).append(p_)
    ref = np.array([np.median(med.get((c_, b_), [np.nan])) for c_, b_ in zip(te["category"], te["brand"])])
    ok = np.isfinite(ref)
    out["brand_category_median"] = {"test_mdape": mdape(te["price"][ok], ref[ok]), "n": int(ok.sum())}
    # paired bootstrap over products: brand-aware minus current (MdAPE points)
    rng = np.random.default_rng(0)
    prods = np.unique(te["product"])
    pos = {p: np.flatnonzero(te["product"] == p) for p in prods}
    diffs = []
    for _ in range(1000):
        rows = np.concatenate([pos[p] for p in rng.choice(prods, len(prods))])
        diffs.append(mdape(te["price"][rows], est_t[rows]) - mdape(te["price"][rows], cur_te[rows]))
    out["brand_minus_current"] = {"mdape_points": out["brand_known"]["test_mdape"] - out["current"]["test_mdape"],
                                  "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]}
    return out


def main() -> None:
    df = manifest.load("fashiongen").set_index("image_id")
    runs = [r for r in RUNS if price.scores_file(r).exists()]
    res = {"runs": {r: run_one(r, df) for r in runs}}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=1))
    tmp.replace(OUT)
    for r, o in res["runs"].items():
        c, cu, bk, d = o["category"], o["current"], o["brand_known"], o["brand_minus_current"]
        print(f"{r}: garment type {100 * c['test_acc']:.1f}% (majority {100 * c['majority_test_acc']:.1f}%) | price "
              f"MdAPE now {cu['test_mdape']:.1f}% -> with the label's brand {bk['test_mdape']:.1f}% "
              f"({d['mdape_points']:+.1f} [{d['ci95'][0]:+.1f}, {d['ci95'][1]:+.1f}]; k {bk['k']}, w {bk['weight']}), "
              f"within 25%: {100 * cu['test_within25']:.0f}% -> {100 * bk['test_within25']:.0f}%, range coverage "
              f"{100 * bk['test_coverage']:.0f}% | true brand+category median {o['brand_category_median']['test_mdape']:.1f}%")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
