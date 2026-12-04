"""Nearest-neighbour votes on top of the fine-tuned ensemble: does "what do the most similar training items say"
improve brand, season and price, on catalog photos and on garment-only photos (the stand-in for real photos)?

python scripts/knn_vote.py RUN [RUN ...] [--name NAME]

Needs scripts/export_conditions.py RUN --features --splits train val test (features of every split under every
condition, with the mirror image). For each query condition and each neighbour index (train photos clean,
garment_only, or both), with similarities averaged over the runs (each run's features live in their own space)
and neighbours of the query's category only:
  brand / season   log p_ensemble + w * log p_knn, p_knn the exp(sim / tau)-weighted vote of the k nearest items,
                   then per-brand offsets (ensemble_eval.fit_offsets); k, tau, w, offsets chosen on val
  price            fuse(head, knn estimate, weight) as price.fuse; k and weight chosen on val; also with neighbours
                   of the TRUE brand only (the label-read case)
Writes outputs/results/fashiongen/improve/knn_vote_<name>.json.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ensemble_eval import fit_offsets  # noqa: E402
from export_conditions import OUT as COND_DIR  # noqa: E402

from thriftfindr import analysis, paths, price  # noqa: E402
from thriftfindr.data import manifest  # noqa: E402

TASKS = ("brand", "season")
KS = (5, 10, 20, 50, 100)
TAUS = (0.02, 0.05, 0.1)
WS = (0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
TOP = max(KS)
SPLITS = ("train", "val", "test")


def unit(x):
    x = np.asarray(x, np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--name")
    ap.add_argument("--dir", type=Path, default=COND_DIR)
    ap.add_argument("--index-runs", type=int, help="similarities from the first N runs only (default: all)")
    args = ap.parse_args()
    df = manifest.load("fashiongen").set_index("image_id")
    data = [np.load(args.dir / f"{r}.npz") for r in args.runs]
    classes = json.loads(str(data[0]["meta"]))["classes"]
    ids = {s: data[0][f"{s}_image_id"] for s in SPLITS}
    y = {s: {t: df.loc[ids[s], t].map({c: i for i, c in enumerate(classes[t])}).to_numpy() for t in TASKS}
         for s in SPLITS}
    cat = {s: df.loc[ids[s], "category"].to_numpy() for s in SPLITS}
    usd = {s: df.loc[ids[s], "price"].to_numpy(float) for s in SPLITS}
    brand_of = {s: df.loc[ids[s], "brand"].to_numpy() for s in SPLITS}
    T = [{t: analysis.fit_temperature(d[f"val_clean_plain_{t}"], y["val"][t]) for t in TASKS} for d in data]

    def feat(j, s, cond):  # mean of the photo's and its mirror's unit features, renormalised
        d = data[j]
        return unit(unit(d[f"{s}_{cond}_plain_feat"]) + unit(d[f"{s}_{cond}_mirror_feat"]))

    def head(s, cond):
        out = {}
        for t in TASKS:
            out[t] = np.mean([(analysis.temperature_scale(d[f"{s}_{cond}_plain_{t}"], T[j][t])
                               + analysis.temperature_scale(d[f"{s}_{cond}_mirror_{t}"], T[j][t])) / 2
                              for j, d in enumerate(data)], axis=0)
        out["price"] = np.exp(np.mean([d[f"{s}_{cond}_{v}_price"] for d in data for v in ("plain", "mirror")], 0))
        return out

    def neighbours(s, cond, index_conds, group=None):
        """(idx into the stacked index, sims), TOP nearest, most similar first; same category (and group)."""
        sims = 0
        nr = args.index_runs or len(data)
        for j in range(nr):
            A = np.concatenate([feat(j, "train", c) for c in index_conds])
            sims = sims + feat(j, s, cond) @ A.T
        sims = sims / nr
        n = len(index_conds)
        key_i = np.tile(cat["train"], n) if group is None else np.char.add(np.tile(cat["train"], n).astype(str),
                                                                          np.tile(group["train"], n).astype(str))
        key_q = cat[s] if group is None else np.char.add(cat[s].astype(str), group[s].astype(str))
        same = key_q[:, None] == key_i[None, :]
        has = same.any(1)
        sims = np.where(same | ~has[:, None], sims, -np.inf)  # a query whose group is empty searches everything
        idx = np.argpartition(-sims, TOP, axis=1)[:, :TOP]
        sv = np.take_along_axis(sims, idx, 1)
        o = np.argsort(-sv, axis=1)
        return np.take_along_axis(idx, o, 1), np.take_along_axis(sv, o, 1)

    def vote(nb, labels, ncls, k, tau):
        idx, sv = nb[0][:, :k], nb[1][:, :k]
        w = np.exp((sv - sv[:, :1]) / tau)
        w[~np.isfinite(sv)] = 0
        P = np.zeros((len(idx), ncls))
        np.add.at(P, (np.repeat(np.arange(len(idx)), k), labels[idx].ravel()), w.ravel())
        P = P / P.sum(1, keepdims=True)
        return 0.98 * P + 0.02 / ncls  # never exactly 0 (log)

    def mdape(p, s):
        return float(np.median(np.abs(p - usd[s]) / usd[s]) * 100)

    res = {"runs": args.runs}
    for qc in ("clean", "garment_only"):
        H = {s: head(s, qc) for s in ("val", "test")}
        base = {t: float((H["test"][t].argmax(1) == y["test"][t]).mean() * 100) for t in TASKS}
        base["price_head_mdape"] = mdape(H["test"]["price"], "test")
        rq = {"ensemble+mirror": base}
        for icn, ic in (("clean", ("clean",)), ("garment_only", ("garment_only",)),
                        ("both", ("clean", "garment_only"))):
            nb = {s: neighbours(s, qc, ic) for s in ("val", "test")}
            r = {}
            for t in TASKS:
                lab = np.tile(y["train"][t], len(ic))
                ncls = len(classes[t])
                best = None
                for k in KS:
                    for tau in TAUS:
                        kv = np.log(vote(nb["val"], lab, ncls, k, tau))
                        for w in WS:
                            a = ((np.log(H["val"][t]) + w * kv).argmax(1) == y["val"][t]).mean()
                            if best is None or a > best[0] + 1e-9:
                                best = (a, k, tau, w)
                _, k, tau, w = best
                lv = np.log(H["val"][t]) + w * np.log(vote(nb["val"], lab, ncls, k, tau))
                lt = np.log(H["test"][t]) + w * np.log(vote(nb["test"], lab, ncls, k, tau))
                knn_only = float((vote(nb["test"], lab, ncls, k, tau).argmax(1) == y["test"][t]).mean() * 100)
                r[t] = {"k": k, "tau": tau, "w": w, "test_knn_only": knn_only,
                        "test_fused": float((lt.argmax(1) == y["test"][t]).mean() * 100)}
                if t == "brand":
                    off, _ = fit_offsets(lv, y["val"][t], "accuracy")
                    r[t]["test_fused+offsets"] = float(((lt + off).argmax(1) == y["test"][t]).mean() * 100)
                    r[t]["offsets"] = dict(zip(classes[t], np.round(off, 3).tolist()))
            # price: neighbours of the same category, and of the same category and true brand
            lp = np.log(np.tile(usd["train"], len(ic)))
            for pname, group in (("price", None), ("price_true_brand", brand_of)):
                nbp = nb if group is None else {s: neighbours(s, qc, ic, group) for s in ("val", "test")}
                est = {(s, k): np.exp(np.log(price.knn_estimate(np.exp(lp), nbp[s][0][:, :k], nbp[s][1][:, :k])))
                       for s in ("val", "test") for k in KS}
                kbest = min(KS, key=lambda k: mdape(est["val", k], "val"))
                wgt = price.fit_fusion_weight(H["val"]["price"], est["val", kbest], usd["val"])
                r[pname] = {"k": kbest, "weight": wgt, "test_knn_only": mdape(est["test", kbest], "test"),
                            "test_fused": mdape(price.fuse(H["test"]["price"], est["test", kbest], wgt), "test")}
            rq[f"index_{icn}"] = r
            print(qc, icn, json.dumps({t: {k: v for k, v in r[t].items() if k != "offsets"} for t in r}), flush=True)
        res[qc] = rq
        print(qc, "ensemble+mirror", json.dumps(base), flush=True)
    dest = paths.RESULTS_DIR / "fashiongen" / "improve" / f"knn_vote_{args.name or '_'.join(args.runs)}.json"
    dest.write_text(json.dumps(res, indent=1))
    print("wrote", dest)


if __name__ == "__main__":
    main()
