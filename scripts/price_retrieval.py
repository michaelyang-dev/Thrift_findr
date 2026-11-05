"""Price by retrieval ("comparables"), the way a reseller prices an item: find the most similar TRAIN
listings, optionally only those of the query's category (a known input), and take the similarity-
weighted geometric mean of their prices. Compared with each model's own price head and with a fusion of
the two in log space; also gives the app its price range and how far to trust it.

python scripts/price_retrieval.py
-> outputs/results/fashiongen/price_retrieval.json
   outputs/results/fashiongen/predictions/price_retrieval_<run>.csv   (test predictions per run)
   reports/final/figures/price_{scatter,error_by_category,error_by_decile}.{pdf,png}
   reports/final/tables/price.tex

Embeddings come from the exported scores (scripts/export_predictions.py): "frozen_clip" is the pretrained
CLIP feature (*_feat of heads_clip_vitb16, the same in every frozen-heads run); each fine-tuned run in
outputs/scores is tried with its encoder feature (*_feat) and its category-conditioned feature
(*_cond_feat), keeping the one with the lower validation MdAPE. k, the fusion weight, the range's k and
scale and the best method are all chosen on val; test is scored once. Re-run it after new exports.
"""

import argparse
import json
import re
import time
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

from thriftfindr import evaluation, paths, price, viz
from thriftfindr.baselines import KNN_TEMPERATURE
from thriftfindr.data import manifest, registry

DATASET = "fashiongen"
EVAL = ("val", "test")
CHUNK = 512  # query rows per similarity block (~30 MB); the neighbours are the same as with larger blocks
SAME = {"knn_any": False, "knn_same_category": True}
METHODS = ("knn_same_category", "knn_any", "head", "fusion")  # this order breaks exact ties in val MdAPE
FROZEN_HEADS = {"category": ("", "_seed1", "_seed2"), "image_only": ("_noinputs", "_seed1_noinputs", "_seed2_noinputs")}
INTERVAL_TARGETS = (0.5, 0.8)  # coverage the ranges are calibrated to on val; the first is the app's range
MIDTERM = {  # MidtermReport.pdf, Table 1: test split, price heads averaged over three seeds
    "knn_any_k5": {"mdape_pct": 33.8, "within_25pct": 0.394},
    "knn_same_category_k5": {"mdape_pct": 28.5, "within_25pct": 0.450},
    "head_category": {"mdape_pct": 30.8, "within_25pct": 0.410},
    "head_image_only": {"mdape_pct": 34.2, "within_25pct": 0.371},
}
BACKBONE_NAMES = {"clip_vitb16": "CLIP ViT-B/16"}
METHOD_NAMES = {"knn_any": "$k$-NN, any category", "knn_same_category": "$k$-NN, same category",
                "head": "Price head", "fusion": "Head + same-category $k$-NN"}
PLAIN_NAMES = {"knn_any": "k-NN, any category", "knn_same_category": "k-NN, same category",
               "head": "price head", "fusion": "head + same-category k-NN"}
REFERENCE_LABEL = "no image: median of the category"
RESULTS = paths.RESULTS_DIR / DATASET
FINAL = paths.REPO_ROOT / "reports" / "final"


class Data(NamedTuple):
    parts: dict[str, pd.DataFrame]  # manifest rows per split, in the exported scores' row order
    y: dict[str, np.ndarray]  # price (USD)
    cat: dict[str, np.ndarray]  # garment category


class Retrieval(NamedTuple):
    nbrs: dict  # (same_category, split, k) -> (idx, sims) over the train split
    preds: dict  # (same_category, split, k) -> price (USD)
    k: dict[str, int]  # knn_any / knn_same_category -> k chosen on val


def load_data() -> tuple[Data, str]:
    spec = registry.get(DATASET)
    df = manifest.load(DATASET)
    if not (df.price > 0).all():
        raise ValueError(f"{DATASET}: every image needs a positive price")
    parts = {s: df[df.split == s].reset_index(drop=True) for s in manifest.SPLITS}
    d = Data(parts, {s: p.price.to_numpy(dtype=float) for s, p in parts.items()},
             {s: p.category.to_numpy() for s, p in parts.items()})
    return d, manifest.fingerprint(df, (*spec.tasks, *spec.inputs, *spec.regress))


def exported_runs() -> dict[str, str]:
    """{embedding run: exported run}: frozen_clip, then every fine-tuned run exported so far."""
    runs = {"frozen_clip": price.FROZEN_RUN}
    for f in sorted(price.scores_file(price.FROZEN_RUN, DATASET).parent.glob("*.npz")):
        if f.stem.endswith(".tmp"):  # an export still being written
            continue
        with np.load(f) as data:
            if json.loads(str(data["meta"])).get("frozen_backbone", False):
                continue
            missing = [s for s in manifest.SPLITS if f"{s}_feat" not in data.files]
        if missing:
            print(f"skipping {f.stem}: exported without the {'/'.join(missing)} split (re-export all three)")
        else:
            runs[f.stem] = f.stem
    return runs


def load_scores(run: str, keys, d: Data) -> tuple[dict, dict[str, dict[str, np.ndarray]]]:
    """meta and {split: {key: array}} of an exported run, reading only those keys, after checking that
    its rows are the manifest's."""
    with np.load(price.scores_file(run, DATASET)) as data:
        arrays = {}
        for s, part in d.parts.items():
            if not np.array_equal(data[f"{s}_image_id"], part.image_id.to_numpy(dtype=str)):
                raise ValueError(f"{run}: {s} rows differ from the manifest's; re-export it")
            arrays[s] = {k: data[f"{s}_{k}"] for k in keys}
        return json.loads(str(data["meta"])), arrays


def mdape(y, pred) -> float:
    return 100 * price._mdape(np.asarray(y, dtype=float), np.asarray(pred, dtype=float))


def metrics(d: Data, pred: dict[str, np.ndarray]) -> dict:
    return {s: evaluation.price_metrics(d.y[s], pred[s]) for s in ("test", "val")}


def mean_std(ms: list[dict]) -> dict:
    """Mean and population std (ddof=0, as in the main table and the midterm) of each price metric over runs."""
    out = {}
    for key in ("mdape_pct", "within_25pct", "spearman"):
        v = np.array([m[key] for m in ms], dtype=float)
        out[key] = {"mean": float(v.mean()), "std": float(v.std(ddof=0))}
    return out


def run_label(name: str, meta: dict) -> str:
    cfg = meta["config"]
    backbone = BACKBONE_NAMES.get(cfg["backbone"], cfg["backbone"])
    if name == "frozen_clip":
        return f"Frozen {backbone}"
    return f"Fine-tuned {backbone}, {'image only' if cfg.get('ignore_inputs') else '+ category'}, seed {cfg.get('seed', 0)}"


def retrieval(X: dict[str, np.ndarray], d: Data) -> Retrieval:
    """Neighbours over the train split of every val / test query, from any or the same category, for
    every k of the grid; and the k with the lowest val MdAPE for each."""
    nbrs = {}
    for same in (False, True):
        for s in EVAL:
            groups = (d.cat["train"], d.cat[s]) if same else (None, None)
            for k in price.RETRIEVAL_KS:
                nbrs[same, s, k] = price.neighbours(X["train"], X[s], k, *groups, chunk=CHUNK)
    preds = {key: price.knn_estimate(d.y["train"], *nb) for key, nb in nbrs.items()}
    chosen = {m: price.select_k({k: preds[same, "val", k] for k in price.RETRIEVAL_KS}, d.y["val"])
              for m, same in SAME.items()}
    return Retrieval(nbrs, preds, chosen)


def interval_study(r: Retrieval, d: Data) -> tuple[dict, tuple[np.ndarray, np.ndarray]]:
    """The price range from same-category comparables: for each k, the scale that gives it the target
    coverage on val; k = the narrowest such range on val. Returns the JSON entry (with the uncalibrated
    range and an 80% range for reference) and the test range in log USD."""
    ly = {s: np.log(d.y[s]) for s in EVAL}

    def ranges(k: int, scale: float) -> dict:
        return {s: price.log_interval(d.y["train"], *r.nbrs[True, s, k], scale=scale) for s in EVAL}

    def width(lo, hi) -> float:  # median high / low price
        return float(np.median(np.exp(hi - lo)))

    scales = {k: price.interval_scale(ly["val"], *ranges(k, 1.0)["val"], INTERVAL_TARGETS[0])
              for k in price.RETRIEVAL_KS}
    val_width = {k: width(*ranges(k, s)["val"]) for k, s in scales.items() if s is not None}
    if not val_width:
        raise ValueError("no k gives a price range that reaches the target coverage on val")
    k = min(val_width, key=val_width.get)

    def summary(scale: float, target: float | None) -> dict:
        iv = ranges(k, scale)
        return {"scale": scale, "target_coverage": target, "val_coverage": price.coverage(ly["val"], *iv["val"]),
                "test_coverage": price.coverage(ly["test"], *iv["test"]), "test_median_width_ratio": width(*iv["test"])}

    s80 = price.interval_scale(ly["val"], *ranges(k, 1.0)["val"], INTERVAL_TARGETS[1])
    entry = {"k": k, **summary(scales[k], INTERVAL_TARGETS[0]), "quantiles": list(price.INTERVAL_QUANTILES),
             "uncalibrated": summary(1.0, None),
             "coverage_80": None if s80 is None else summary(s80, INTERVAL_TARGETS[1]),
             "val_median_width_ratio_by_k": {str(kk): w for kk, w in val_width.items()}}
    return entry, ranges(k, scales[k])["test"]


def evaluate_run(name: str, source: str, d: Data) -> tuple[dict, dict[str, np.ndarray], tuple]:
    """JSON entry, test predictions per method and the test price range (log USD) of one embedding run."""
    frozen = name == "frozen_clip"
    meta, arr = load_scores(source, ("feat", "price_pred") if frozen else ("feat", "cond_feat", "price_pred"), d)
    X = {"feat": {s: a["feat"] for s, a in arr.items()}}
    if not frozen and not all(np.array_equal(a["feat"], a["cond_feat"]) for a in arr.values()):
        X["cond_feat"] = {s: a["cond_feat"] for s, a in arr.items()}
    studies = {e: retrieval(x, d) for e, x in X.items()}
    val = {e: {m: mdape(d.y["val"], r.preds[same, "val", r.k[m]]) for m, same in SAME.items()}
           for e, r in studies.items()}
    emb = min(val, key=lambda e: val[e]["knn_same_category"])
    r = studies[emb]

    entry = {"embedding": emb}
    for m, same in SAME.items():
        entry[f"{m}_k5"] = metrics(d, {s: r.preds[same, s, 5] for s in EVAL})
    pred = {m: {s: r.preds[same, s, r.k[m]] for s in EVAL} for m, same in SAME.items()}
    for m in SAME:
        entry[m] = {"k": r.k[m], **metrics(d, pred[m])}
    pred["head"] = {s: arr[s]["price_pred"].astype(float) for s in EVAL}
    entry["head"] = metrics(d, pred["head"])
    w = price.fit_fusion_weight(pred["head"]["val"], pred["knn_same_category"]["val"], d.y["val"])
    pred["fusion"] = {s: price.fuse(pred["head"][s], pred["knn_same_category"][s], w) for s in EVAL}
    entry["fusion"] = {"weight": w, **metrics(d, pred["fusion"])}
    entry["interval"], test_range = interval_study(r, d)
    entry.update(source_run=source, label=run_label(name, meta), embedding_val_mdape=val,
                 val_mdape_by_k={m: {str(k): mdape(d.y["val"], r.preds[same, "val", k]) for k in price.RETRIEVAL_KS}
                                 for m, same in SAME.items()})
    test = {m: p["test"] for m, p in pred.items()}
    test["knn_same_category_k5"] = r.preds[True, "test", 5]  # the midterm protocol
    return entry, test, test_range


def head_seeds(runs, d: Data) -> dict | None:
    """Test metrics of the price head of each exported seed, mean and std over seeds."""
    runs = [r for r in runs if price.scores_file(r, DATASET).exists()]
    if not runs:
        return None
    ms = [evaluation.price_metrics(d.y["test"], load_scores(r, ("price_pred",), d)[1]["test"]["price_pred"].astype(float))
          for r in runs]
    return {"runs": runs, **mean_std(ms)}


def seed_summary(entries: dict) -> dict:
    """Test metrics of each method, mean and std over fine-tuned runs that differ only in their seed."""
    groups: dict[str, list[str]] = {}
    for name in entries:
        if name != "frozen_clip":
            groups.setdefault(re.sub(r"_seed\d+", "", name), []).append(name)
    return {g: {"label": re.sub(r", seed \d+$", "", entries[names[0]]["label"]), "runs": names,
                **{m: mean_std([entries[n][m]["test"] for n in names]) for m in METHODS}}
            for g, names in groups.items()}


def pick_best(entries: dict) -> dict:
    """The run and method with the lowest validation MdAPE (on ties the earlier run, then method)."""
    name, m = min(((n, m) for n in entries for m in METHODS), key=lambda nm: entries[nm[0]][nm[1]]["val"]["mdape_pct"])
    e = entries[name]
    return {"run": name, "method": m, "embedding": e["embedding"],
            "k": e["knn_any" if m == "knn_any" else "knn_same_category"]["k"],
            "weight": e["fusion"]["weight"] if m == "fusion" else float(m == "head"),
            "source_run": e["source_run"], "label": f"{PLAIN_NAMES[m]} ({e['label']})",
            "val": e[m]["val"], "test": e[m]["test"]}


def bootstrap_mdape(ape: np.ndarray, copies: np.ndarray) -> np.ndarray:
    """MdAPE (%) of each bootstrap resample, given how many copies (n_boot, n) of each item it holds."""
    order = np.argsort(ape)
    v, c = ape[order], np.cumsum(copies[:, order], axis=1)
    n = c[:, -1:]
    lo, hi = (c < (n + 1) // 2).sum(1), (c < n // 2 + 1).sum(1)  # the two middle order statistics
    return 100 * (v[lo] + v[hi]) / 2


def mdape_difference(y, a, b, groups, n_boot: int = 2000, seed: int = 0) -> dict:
    """MdAPE(a) - MdAPE(b) in percentage points with a 95% bootstrap interval that resamples whole product
    groups (as evaluation.group_bootstrap_ci does for accuracy)."""
    _, inv = np.unique(np.asarray(groups), return_inverse=True)
    n_groups = inv.max() + 1
    rng = np.random.default_rng(seed)
    copies = np.stack([np.bincount(rng.integers(0, n_groups, n_groups), minlength=n_groups)
                       for _ in range(n_boot)])[:, inv]
    y = np.asarray(y, dtype=float)
    diff = bootstrap_mdape(np.abs(a - y) / y, copies) - bootstrap_mdape(np.abs(b - y) / y, copies)
    return {"diff": mdape(y, a) - mdape(y, b), "ci95": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))]}


def category_median(d: Data) -> np.ndarray:
    """No-image reference: the median train price of the test item's category (scripts/reference_points.py)."""
    return d.parts["test"].category.map(d.parts["train"].groupby("category").price.median()).to_numpy(dtype=float)


def breakdown(pred: np.ndarray, ref: np.ndarray, d: Data) -> dict:
    """Test error of the best method and of the no-image category median, by category, by brand and by
    true-price decile (equal-count bins)."""
    te, y = d.parts["test"], d.y["test"]

    def row(mask) -> dict:
        p, q, t = pred[mask], ref[mask], y[mask]
        return {"n": int(mask.sum()), "mdape_pct": mdape(t, p), "within_25pct": float((np.abs(p - t) / t <= 0.25).mean()),
                "median_signed_pct": float(100 * np.median(p / t - 1)), "reference_mdape_pct": mdape(t, q),
                "reference_median_signed_pct": float(100 * np.median(q / t - 1))}

    decile = pd.qcut(pd.Series(y).rank(method="first"), 10, labels=False).to_numpy()
    return {
        "by_category": {c: row(te.category.to_numpy() == c) for c in sorted(te.category.unique())},
        "by_brand": {b: row(te.brand.to_numpy() == b) for b in sorted(te.brand.unique())},
        "by_true_price_decile": [{"decile": i + 1, "low": float(y[decile == i].min()), "high": float(y[decile == i].max()),
                                  "median_price": float(np.median(y[decile == i])), **row(decile == i)} for i in range(10)],
    }


def stable_top_k(X_index, X_query, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Top-k cosine neighbours with exact ties broken by index row instead of np.argpartition's order."""
    A = X_index / np.linalg.norm(X_index, axis=1, keepdims=True)
    Q = X_query / np.linalg.norm(X_query, axis=1, keepdims=True)
    idx, sims = [], []
    for s in range(0, len(Q), CHUNK):
        S = Q[s:s + CHUNK] @ A.T
        i = np.argsort(-S, axis=1, kind="stable")[:, :k]
        idx.append(i)
        sims.append(np.take_along_axis(S, i, 1))
    return np.concatenate(idx), np.concatenate(sims)


def midterm_reproduction(frozen: dict, heads: dict, d: Data) -> dict:
    """Table 1 of the midterm report against the same protocol run here, and how far each protocol choice
    moves the k = 5 retrieval numbers (val and test; nothing is selected from these)."""
    def short(m: dict) -> dict:
        return {"mdape_pct": m["mdape_pct"], "within_25pct": m["within_25pct"]}

    reproduced = {f"{m}_k5": short(frozen[f"{m}_k5"]["test"]) for m in SAME}
    for g, h in heads.items():
        if h:
            reproduced[f"head_{g}"] = {key: h[key]["mean"] for key in ("mdape_pct", "within_25pct")}
    matches = {key: round(r["mdape_pct"], 1) == MIDTERM[key]["mdape_pct"]
               and round(100 * r["within_25pct"], 1) == round(100 * MIDTERM[key]["within_25pct"], 1)
               for key, r in reproduced.items()}

    _, arr = load_scores(price.FROZEN_RUN, ("feat",), d)
    X = {s: a["feat"] for s, a in arr.items()}
    yt = d.y["train"]
    nb = {(m, s): price.neighbours(X["train"], X[s], 5, *((d.cat["train"], d.cat[s]) if same else (None, None)),
                                   chunk=CHUNK) for m, same in SAME.items() for s in EVAL}

    def arithmetic(idx, sims):
        w = np.exp(sims / KNN_TEMPERATURE)
        return (w * yt[idx]).sum(1) / w.sum(1)

    variants = {
        "temperature_0.03": lambda idx, sims: price.knn_estimate(yt, idx, sims, 0.03),
        "temperature_0.2": lambda idx, sims: price.knn_estimate(yt, idx, sims, 0.2),
        "uniform_weights": lambda idx, sims: np.exp(np.log(yt[idx]).mean(1)),
        "weighted_arithmetic_mean": arithmetic,
        "median_of_neighbours": lambda idx, sims: np.median(yt[idx], 1),
    }
    sensitivity = {v: {f"{m}_k5": {s: short(evaluation.price_metrics(d.y[s], f(*nb[m, s]))) for s in EVAL} for m in SAME}
                   for v, f in variants.items()}
    stable = {s: stable_top_k(X["train"], X[s], 6) for s in EVAL}
    tied = stable["test"][1][:, 4] == stable["test"][1][:, 5]  # 5th and 6th most similar are equally similar
    sensitivity["ties_broken_by_train_row"] = {"knn_any_k5": {
        s: short(evaluation.price_metrics(d.y[s], price.knn_estimate(yt, stable[s][0][:, :5], stable[s][1][:, :5])))
        for s in EVAL}}
    return {
        "source": "MidtermReport.pdf, Table 1 (test split, 2,708 images; price heads averaged over 3 seeds)",
        "protocol": "cached frozen CLIP ViT-B/16 features (= heads_clip_vitb16 *_feat); cosine similarity to every "
                    "TRAIN image (same category: only train images of the query's category); the k = 5 most similar "
                    "as selected by np.argpartition (price.knn_price); weights exp(sim / 0.07); weighted geometric "
                    "mean of their prices",
        "reported": MIDTERM, "reproduced": reproduced, "matches_at_reported_precision": matches,
        "head_seeds": heads, "sensitivity": sensitivity,
        "exact_ties": {"train_images": int(len(X["train"])),
                       "distinct_train_features": int(len(np.unique(X["train"], axis=0))),
                       "test_queries_tied_at_k5_any_category": int(tied.sum())},
    }


def write_predictions(name: str, pred: dict[str, np.ndarray], test_range, d: Data) -> None:
    te = d.parts["test"]
    out = pd.DataFrame({"image_id": te.image_id, "category": te.category, "brand": te.brand, "price_true": d.y["test"]})
    for m in ("knn_any", "knn_same_category", "knn_same_category_k5", "head", "fusion"):
        out[f"price_{m}"] = pred[m].round(2)
    out["range_low"], out["range_high"] = (np.exp(b).round(2) for b in test_range)
    (RESULTS / "predictions").mkdir(parents=True, exist_ok=True)
    out.to_csv(RESULTS / "predictions" / f"price_retrieval_{name}.csv", index=False)


def usd_axis(axis, lo: float, hi: float, ticks=(50, 100, 200, 500, 1000, 2000, 5000, 10000)) -> None:
    """Dollar labels at the given steps on a log axis spanning lo..hi."""
    axis.set_major_locator(FixedLocator([t for t in ticks if lo <= t <= hi]))
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:,.0f}"))
    axis.set_minor_formatter(NullFormatter())


def figures(out: dict, pred: np.ndarray, d: Data) -> None:
    """Scatter, error by category and error by true-price decile of the best method (test split)."""
    fig_dir = FINAL / "figures"
    best = out["best"]
    model = re.sub(r", seed \d+$", "", out["runs"][best["run"]]["label"])  # the caption gives the seed
    label = f"{PLAIN_NAMES[best['method']]} ({model[0].lower()}{model[1:]})"
    viz.apply_style()

    y = d.y["test"]
    fig = viz.price_scatter(y, pred, "")
    ax = fig.axes[0]
    lo, hi = 0.8 * min(y.min(), pred.min()), 1.25 * max(y.max(), pred.max())
    xs = np.array([lo, hi])
    for f, text in ((1.25, "+25%"), (0.75, "−25%")):
        ax.plot(xs, f * xs, color=viz.MUTED, linewidth=0.6, linestyle=(0, (3, 2)))
        x0 = hi / 3
        ax.text(x0, f * x0, text, color=viz.INK2, fontsize=6.5, ha="right" if f > 1 else "left",
                va="bottom" if f > 1 else "top", bbox={"facecolor": viz.SURFACE, "edgecolor": "none", "pad": 0.6})
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    for axis in (ax.xaxis, ax.yaxis):
        usd_axis(axis, lo, hi, ticks=(30, 100, 300, 1000, 3000, 10000))
    viz.save(fig, "price_scatter", fig_dir)

    by = out["breakdown"]["by_category"]
    cats = sorted(by, key=lambda c: by[c]["mdape_pct"], reverse=True)  # lowest error at the top
    a, b = np.array([by[c]["mdape_pct"] for c in cats]), np.array([by[c]["reference_mdape_pct"] for c in cats])
    pos = np.arange(len(cats))
    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    ax.hlines(pos, np.minimum(a, b), np.maximum(a, b), color=viz.AXIS, linewidth=1.0, zorder=1)
    ref = ax.scatter(b, pos, marker=viz.MARKERS[1], s=16, color=viz.SERIES[1], label=REFERENCE_LABEL, zorder=2)
    ours = ax.scatter(a, pos, marker=viz.MARKERS[0], s=16, color=viz.SERIES[0], label=label, zorder=3)
    ax.set_yticks(pos, [f"{c.capitalize()} ({by[c]['n']})" for c in cats])
    ax.grid(axis="y", visible=False)
    ax.set_xlim(left=0)
    ax.set_xlabel("median absolute % error (test; n per category in brackets)")
    ax.legend(handles=[ours, ref], loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1)
    viz.save(fig, "price_error_by_category", fig_dir)

    dec = out["breakdown"]["by_true_price_decile"]
    x = np.array([r["median_price"] for r in dec])
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.3))
    for ax, key, ylabel in zip(axes, ("mdape_pct", "median_signed_pct"),
                               ("median absolute % error", "median signed % error")):
        ax.plot(x, [r[key] for r in dec], marker=viz.MARKERS[0], markersize=4, color=viz.SERIES[0], label=label)
        ax.plot(x, [r[f"reference_{key}"] for r in dec], marker=viz.MARKERS[1], markersize=4, color=viz.SERIES[1],
                label=REFERENCE_LABEL)
        ax.set_xscale("log")
        usd_axis(ax.xaxis, x.min() / 1.3, x.max() * 1.3)
        ax.set_xlabel("true price (median of each decile)")
        ax.set_ylabel(ylabel)
    axes[0].set_ylim(bottom=0)
    axes[1].axhline(0, color=viz.MUTED, linewidth=0.8)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.86))
    viz.save(fig, "price_error_by_decile", fig_dir)


def write_table(out: dict, refs: dict) -> None:
    """reports/final/tables/price.tex: no-image references, frozen CLIP, then each fine-tuned group."""
    runs, best = out["runs"], out["best"]

    def num(m: dict) -> str:
        return f"{m['mdape_pct']:.1f} & {100 * m['within_25pct']:.1f} & {m['spearman']:.2f}"

    def num_ms(ms: dict) -> str:  # mean +- std over seeds (the std of rho is ~0.001, so rho shows the mean only)
        pm = "{{\\scriptsize$\\,\\pm${:.1f}}}"
        return (f"{ms['mdape_pct']['mean']:.1f}{pm.format(ms['mdape_pct']['std'])} & "
                f"{100 * ms['within_25pct']['mean']:.1f}{pm.format(100 * ms['within_25pct']['std'])} & "
                f"{ms['spearman']['mean']:.2f}")

    def dagger(names, m) -> str:
        return "$^\\dagger$" if best["run"] in names and best["method"] == m else ""

    def values(xs) -> str:  # the k or w of each seed, in seed order (repeats kept, so each seed has its value)
        return "/".join(xs)

    lines = ["\\multicolumn{5}{l}{\\emph{No image (fit on train)}} \\\\"]
    for key, name in (("global_median", "Global median"), ("median_by_category", "Median of the category"),
                      ("median_by_true_brand_and_category", "\\emph{Median of true brand + category}")):
        r = refs[f"price/{key}"]
        lines.append(f"\\quad {name} & --- & {r['mdape_pct']:.1f} & {100 * r['within_25pct']:.1f} & --- \\\\")

    fz, heads = runs["frozen_clip"], out["midterm_reproduction"]["head_seeds"]
    lines[-1] += "\\midrule"
    lines.append(f"\\multicolumn{{5}}{{l}}{{\\emph{{{fz['label']}}}}} \\\\")
    for g, name in (("image_only", "Price head, image only"), ("category", "Price head + category")):
        if heads.get(g):
            mark = dagger(["frozen_clip"], "head") if g == "category" else ""
            lines.append(f"\\quad {name}{mark} ({len(heads[g]['runs'])} seeds) & --- & {num_ms(heads[g])} \\\\")
    for m in SAME:
        k = fz[m]["k"]
        lines.append(f"\\quad {METHOD_NAMES[m]}{dagger(['frozen_clip'], m) if k == 5 else ''} & 5 & "
                     f"{num(fz[f'{m}_k5']['test'])} \\\\")
        if k != 5:
            lines.append(f"\\quad {METHOD_NAMES[m]}{dagger(['frozen_clip'], m)} & {k} & {num(fz[m]['test'])} \\\\")
    lines.append(f"\\quad {METHOD_NAMES['fusion']}{dagger(['frozen_clip'], 'fusion')} & "
                 f"{fz['fusion']['weight']:.1f} & {num(fz['fusion']['test'])} \\\\")

    for g in out["seed_summary"].values():
        names = g["runs"]
        lines[-1] += "\\midrule"
        lines.append(f"\\multicolumn{{5}}{{l}}{{\\emph{{{g['label']}"
                     f"{f' ({len(names)} seeds)' if len(names) > 1 else ''}}}}} \\\\")
        for m in ("head", "knn_any", "knn_same_category", "fusion"):
            if m == "head":
                param = "---"
            elif m == "fusion":
                param = values(f"{runs[n]['fusion']['weight']:.1f}" for n in names)
            else:
                param = values(str(runs[n][m]["k"]) for n in names)
            cells = num_ms(g[m]) if len(names) > 1 else num(runs[names[0]][m]["test"])
            lines.append(f"\\quad {METHOD_NAMES[m]}{dagger(names, m)} & {param} & {cells} \\\\")

    iv = runs[best["run"]]["interval"]
    c80 = iv["coverage_80"]
    range_note = (f"Its price range (the similarity-weighted 25th--75th percentile log price of $k$={iv['k']} "
                  f"same-category comparables, scaled by {iv['scale']:.2f} on validation) contains "
                  f"{100 * iv['test_coverage']:.1f}\\% of test prices (unscaled: "
                  f"{100 * iv['uncalibrated']['test_coverage']:.1f}\\%) at a median high/low ratio of "
                  f"{iv['test_median_width_ratio']:.2f}")
    if c80:
        range_note += (f"; scaled by {c80['scale']:.2f}, {100 * c80['test_coverage']:.1f}\\% "
                       f"(ratio {c80['test_median_width_ratio']:.2f})")
    if best["method"] != "knn_same_category":
        cmp = best["test_mdape_difference"]["vs_own_knn_same_category"]
        lo, hi = cmp["ci95"]
        seed = re.search(r"_seed(\d+)", best["run"])
        which = (f" (the run itself, seed {seed.group(1) if seed else 0}, not the seed mean)"
                 if best["run"] != "frozen_clip" else "")
        range_note = (f"On test, $^\\dagger${which} minus the same run's same-category $k$-NN: ${cmp['diff']:+.1f}$ MdAPE points "
                      f"(95\\% product-bootstrap interval ${lo:+.1f}$ to ${hi:+.1f}$). " + range_note)
    n_test = runs["frozen_clip"]["head"]["test"]["n"]
    caption = (f"Retail price (MSRP) estimation on the Fashion-Gen test split ({n_test:,} images): median absolute "
               "percentage error (MdAPE, lower is better), share within 25\\% of the true price, and Spearman $\\rho$. "
               "$k$-NN: similarity-weighted geometric mean price of the $k$ most similar training images, optionally "
               "only those of the query's category. Head + $k$-NN: $\\exp(w \\log \\mathrm{head} + (1-w) \\log "
               "k\\text{-NN}_\\mathrm{same})$ (frozen CLIP: the seed-0 head). $k$ and $w$ are chosen on validation, "
               "per seed; $\\pm$ = std over seeds; the italic row uses the true brand (an oracle); $^\\dagger$ = lowest "
               f"validation MdAPE. {range_note}.")
    (FINAL / "tables").mkdir(parents=True, exist_ok=True)
    (FINAL / "tables" / "price.tex").write_text(
        "\\begin{table}[t]\\centering\\footnotesize\n"
        f"\\caption{{{caption}}}\\label{{tab:price}}\n"
        "\\setlength{\\tabcolsep}{2.5pt}\\begin{tabular}{@{}lcccc@{}}\\toprule\n"
        "Method & $k$ or $w$ & MdAPE & $\\leq$25\\% & $\\rho$ \\\\\\midrule\n"
        + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\\end{table}\n")


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    d, fingerprint = load_data()
    refs = json.loads((RESULTS / "reference_points.json").read_text())
    if refs["manifest_fingerprint"] != fingerprint:
        raise ValueError("reference_points.json was computed on another manifest; re-run scripts/reference_points.py")

    entries, test_preds = {}, {}
    for name, source in exported_runs().items():
        t0 = time.time()
        entries[name], test_preds[name], test_range = evaluate_run(name, source, d)
        write_predictions(name, test_preds[name], test_range, d)
        e = entries[name]
        print(f"{name:42s} {e['embedding']:9s} k any/same {e['knn_any']['k']}/{e['knn_same_category']['k']}  "
              f"w {e['fusion']['weight']:.1f}  val MdAPE same-cat {e['knn_same_category']['val']['mdape_pct']:.1f} "
              f"fusion {e['fusion']['val']['mdape_pct']:.1f}  ({time.time() - t0:.0f} s)", flush=True)
    heads = {g: head_seeds([price.FROZEN_RUN + s for s in suffixes], d) for g, suffixes in FROZEN_HEADS.items()}
    entries["frozen_clip"]["head_seeds"] = heads["category"]
    best = pick_best(entries)
    ours, groups = test_preds[best["run"]], d.parts["test"].group_id.to_numpy()
    best["test_mdape_difference"] = {  # is the method picked on val really better on test?
        "vs_own_knn_same_category": mdape_difference(d.y["test"], ours[best["method"]], ours["knn_same_category"], groups),
        "vs_own_head": mdape_difference(d.y["test"], ours[best["method"]], ours["head"], groups),
        "vs_midterm_knn_same_category_k5": mdape_difference(d.y["test"], ours[best["method"]],
                                                            test_preds["frozen_clip"]["knn_same_category_k5"], groups)}
    out = {"manifest_fingerprint": fingerprint, "runs": entries, "best": best,
           "midterm_reproduction": midterm_reproduction(entries["frozen_clip"], heads, d),
           "seed_summary": seed_summary(entries),
           "breakdown": breakdown(test_preds[best["run"]][best["method"]], category_median(d), d),
           "settings": {"temperature": KNN_TEMPERATURE, "ks": list(price.RETRIEVAL_KS),
                        "fusion_weights": list(price.FUSION_WEIGHTS), "interval_quantiles": list(price.INTERVAL_QUANTILES),
                        "interval_targets": list(INTERVAL_TARGETS),
                        "selection": "lowest validation MdAPE (k, fusion weight, embedding, best method); the range's "
                                     "k = narrowest validation range after calibrating its scale on validation"}}
    path = RESULTS / "price_retrieval.json"
    path.write_text(json.dumps(out, indent=2))
    figures(out, test_preds[best["run"]][best["method"]], d)
    write_table(out, refs)

    print(f"\n{'run':42s} {'method':18s} {'k/w':>5s} {'val MdAPE':>9s} {'test MdAPE':>10s} {'test <=25%':>10s}")
    for name, e in entries.items():
        for m in METHODS:
            param = e[m].get("k", e[m].get("weight", ""))
            print(f"{name:42s} {m:18s} {param!s:>5s} {e[m]['val']['mdape_pct']:9.1f} {e[m]['test']['mdape_pct']:10.1f} "
                  f"{100 * e[m]['test']['within_25pct']:10.1f}")
    iv = entries[best["run"]]["interval"]
    print(f"\nbest (val): {best['label']}, k={best['k']}, w={best['weight']}: test MdAPE {best['test']['mdape_pct']:.1f}%, "
          f"within 25% {100 * best['test']['within_25pct']:.1f}%")
    print(f"price range: k={iv['k']}, scale {iv['scale']:.2f}: test coverage {100 * iv['test_coverage']:.1f}% "
          f"(uncalibrated {100 * iv['uncalibrated']['test_coverage']:.1f}%), "
          f"median high/low {iv['test_median_width_ratio']:.2f}")
    rep = out["midterm_reproduction"]
    for key, r in rep["reproduced"].items():
        print(f"midterm {key:22s} reported {MIDTERM[key]['mdape_pct']:.1f}% / {100 * MIDTERM[key]['within_25pct']:.1f}%  "
              f"reproduced {r['mdape_pct']:.2f}% / {100 * r['within_25pct']:.2f}%  "
              f"{'match' if rep['matches_at_reported_precision'][key] else 'MISMATCH'}")
    print("wrote", path)


if __name__ == "__main__":
    main()
