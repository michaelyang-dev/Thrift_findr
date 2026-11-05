"""Analysis of the final Fashion-Gen runs for the report: metrics per model family (mean and standard
deviation over training seeds), per-brand errors, how far off wrong season predictions are, combining
the photos of one product, confidence calibration by temperature scaling, and bootstrap intervals over
test products (per run, and paired differences between model families).

Only saved outputs are read: each run's result JSON (outputs/results/<dataset>/) and its exported scores
(outputs/scores/<dataset>/<run>.npz, see thriftfindr.scores), so the report assets regenerate in seconds
without running a model. Standard deviations over seeds are population standard deviations (ddof=0), as
in the midterm report; they measure training-seed variation only, while the bootstrap intervals measure
how much the test set's sample of products moves a number. Nothing is fit on test: temperatures are fit
on validation scores, and models are compared on their validation score.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from thriftfindr import paths

# Same layout as thriftfindr.scores.scores_path; that module is not imported because it loads torch.
SCORES_DIR = paths.OUTPUTS_DIR / "scores"

# Model families: key -> (table label, full-match pattern of the result JSON's stem). A run is named by
# its checkpoint stem, which is also the name of its exported scores: the JSON stem without "finetune_".
FAMILIES = {
    "frozen_image": ("Frozen CLIP, image only", r"heads_clip_vitb16(_seed\d+)?_noinputs"),
    "frozen_category": ("Frozen CLIP + category", r"heads_clip_vitb16(_seed\d+)?"),
    "finetuned_image": ("Fine-tuned CLIP, image only", r"finetune_clip_vitb16_strong(_seed\d+)?_noinputs_category"),
    "finetuned_category": ("Fine-tuned CLIP + category", r"finetune_clip_vitb16_strong(_seed\d+)?_category"),
}

# Headline numbers: key -> (task, metric of the result JSON). All are reported in percent.
METRICS = {
    "brand_acc": ("brand", "accuracy"), "brand_f1": ("brand", "macro_f1"),
    "season_acc": ("season", "accuracy"), "season_f1": ("season", "macro_f1"),
    "price_mdape": ("price", "mdape_pct"), "price_within25": ("price", "within_25pct"),
}

# Result JSONs of training runs start with these (heads.py, finetune.py); see unmatched_runs.
RUN_PREFIXES = ("heads_", "finetune_")


def family_of(stem: str) -> str | None:
    """The model family whose pattern a result JSON's stem fully matches, else None."""
    return next((f for f, (_, pattern) in FAMILIES.items() if re.fullmatch(pattern, stem)), None)


def unmatched_runs(results_dir: Path) -> list[str]:
    """Stems of the result JSONs named like a training run (RUN_PREFIXES) that match no family, e.g. a seed
    rerun with other epochs or learning rates (finetune_clip_vitb16_strong_epochs6_category): runs off the
    fixed recipe, which discover() leaves out of every table and figure."""
    return sorted(p.stem for p in Path(results_dir).glob("*.json")
                  if p.stem.startswith(RUN_PREFIXES) and family_of(p.stem) is None)


def discover(results_dir: Path) -> dict[str, dict[str, dict]]:
    """Result JSON of every run of every model family, {family: {run: results}}: families in FAMILIES
    order (empty ones left out), runs by seed. A JSON still being written is skipped; runs that match no
    family are not returned (see unmatched_runs)."""
    found: dict[str, dict[str, dict]] = {}
    for path in sorted(Path(results_dir).glob("*.json")):
        family = family_of(path.stem)
        if family is None:
            continue
        try:
            results = json.loads(path.read_text())
        except json.JSONDecodeError:
            print(f"skipping {path.name}: not valid JSON (still being written?)")
            continue
        found.setdefault(family, {})[path.stem.removeprefix("finetune_")] = results
    return {f: dict(sorted(found[f].items(), key=lambda kv: kv[1]["config"].get("seed", 0)))
            for f in FAMILIES if f in found}


def headline(split_results: dict) -> dict[str, float]:
    """The METRICS numbers of one evaluation (a run's "val" or "test" entry), in percent (mdape_pct
    already is; the other metrics are fractions)."""
    return {k: float(split_results[t][m] if m == "mdape_pct" else 100 * split_results[t][m])
            for k, (t, m) in METRICS.items()}


def mean_std(values) -> dict:
    """Mean, population std (ddof=0) and number of per-seed values, plus the values themselves."""
    v = np.asarray(values, dtype=float)
    return {"mean": float(v.mean()), "std": float(v.std()), "n": int(v.size), "values": v.tolist()}


def family_stats(runs: dict[str, dict], split: str = "test") -> dict[str, dict]:
    """mean_std over a family's runs of every headline number."""
    per_run = [headline(r[split]) for r in runs.values()]
    return {k: mean_std([m[k] for m in per_run]) for k in METRICS}


def val_score(results: dict) -> float:
    """A run's validation score as used to pick the epoch in training (finetune.selection_score): the
    mean of the macro-F1 of each class task and the share within 25% of each regression column."""
    val = results["val"]
    return float(np.mean([val[t]["macro_f1"] for t in results["classes"]]
                         + [val[t]["within_25pct"] for t in results.get("regress") or {}]))


def per_class(cm) -> dict[str, np.ndarray]:
    """Accuracy (recall), precision, F1 and number of images of every class of a confusion matrix
    (rows = true class). A class that is never predicted gets precision 0, like sklearn's zero_division=0."""
    cm = np.asarray(cm, dtype=float)
    tp, support, predicted = np.diag(cm), cm.sum(1), cm.sum(0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    total = precision + recall
    f1 = np.divide(2 * precision * recall, total, out=np.zeros_like(tp), where=total > 0)
    return {"accuracy": recall, "precision": precision, "f1": f1, "support": support}


def most_confused(cm, k: int = 2) -> list[list[tuple[int, float]]]:
    """For each true class, the (up to) k other classes it is most often predicted as, with the share of
    that class's images; ties go to the lower class index, and classes never confused are left out."""
    cm = np.asarray(cm, dtype=float)
    share = cm / cm.sum(1, keepdims=True).clip(min=1)
    np.fill_diagonal(share, 0)
    order = np.argsort(-share, axis=1, kind="stable")[:, :k]
    return [[(int(j), float(share[i, j])) for j in row if share[i, j] > 0] for i, row in enumerate(order)]


def confusions(runs: dict[str, dict], task: str, split: str = "test") -> tuple[list[str], np.ndarray]:
    """Class names and the stacked confusion matrices (runs x true x predicted) of a family's result JSONs.
    Summed over runs and row-normalised, they give each class's mean share over seeds (every run is
    evaluated on the same images)."""
    names = next(iter(runs.values()))["classes"][task]
    if any(r["classes"][task] != names for r in runs.values()):
        raise ValueError(f"the runs disagree on the {task} classes")
    return names, np.array([r[split][task]["confusion"] for r in runs.values()], dtype=float)


def per_class_table(runs: dict[str, dict], task: str = "brand", k: int = 2) -> list[dict]:
    """Per-class test results of a family, highest accuracy first (percentages): accuracy mean and std
    over seeds, precision and F1 averaged over seeds, the k classes it is most often mistaken for (from
    the confusion matrices summed over seeds, i.e. the mean share) and the number of test images."""
    names, cms = confusions(runs, task)
    stats = [per_class(cm) for cm in cms]
    confused = most_confused(cms.sum(0), k)
    rows = [{"class": name,
             "accuracy": mean_std([100 * s["accuracy"][i] for s in stats]),
             "precision": float(np.mean([100 * s["precision"][i] for s in stats])),
             "f1": float(np.mean([100 * s["f1"][i] for s in stats])),
             "mistaken_for": [{"class": names[j], "share": 100 * share} for j, share in confused[i]],
             "n_test": int(cms[0, i].sum())}
            for i, name in enumerate(names)]
    return sorted(rows, key=lambda r: -r["accuracy"]["mean"])


def season_key(name: str) -> tuple[int, int]:
    """Chronological sort key of a season label: SS2014 < FW2014 < SS2015 < ... (a year's spring/summer
    collection is sold before its fall/winter one)."""
    return int(name[2:]), int(name[:2] == "FW")


def chronological(names) -> np.ndarray:
    """Indices that put season labels in chronological order."""
    return np.array(sorted(range(len(names)), key=lambda i: season_key(names[i])))


def reorder(cm, order) -> np.ndarray:
    """Confusion matrix with rows and columns permuted to `order`."""
    return np.asarray(cm)[np.ix_(order, order)]


def _pct(mask) -> float | None:
    return 100 * float(np.mean(mask)) if np.size(mask) else None


def half_season_index(names) -> np.ndarray:
    """Calendar position of each season label in half-years: 2 * year + (1 for FW), so SS2016, FW2016 and
    SS2017 are consecutive (a missing season label leaves a gap instead of shifting the later ones)."""
    return np.array([2 * int(n[2:]) + int(n[:2] == "FW") for n in names])


def season_errors(prob, y, names) -> dict:
    """How far off the season predictions are (percentages). Among wrong top-1 seasons:

    - errors_within_one_year: the share whose season-year LABEL is at most one from the true one
      (|year(pred) - year(true)| <= 1, the midterm's definition), so SS2016 may be mistaken for SS2015,
      FW2015, FW2016, SS2017 or FW2017, although FW2017 is three half-seasons (18 months) after SS2016;
    - errors_within_two_halves: the stricter calendar version, at most two half-season steps apart
      (SS2016 -> FW2015, SS2015 ... FW2016, SS2017), i.e. within twelve months;
    - each of the two shares if the errors fell uniformly on the other seasons (their chance levels);
    - errors_same_year: the share in the right year but the wrong half.

    Also the year accuracy of the top-1 season and of the year with the largest summed probability,
    SS-vs-FW accuracy from summed probabilities, and the mean absolute year error over all images."""
    prob, y = np.asarray(prob, dtype=float), np.asarray(y)
    year = np.array([int(n[2:]) for n in names])
    fw = np.array([n[:2] == "FW" for n in names])
    half = half_season_index(names)
    pred = prob.argmax(1)
    wrong = pred != y
    dyear = np.abs(year[pred] - year[y])
    dhalf = np.abs(half[pred] - half[y])
    near = np.abs(year[:, None] - year[None, :]) <= 1
    near_halves = np.abs(half[:, None] - half[None, :]) <= 2
    np.fill_diagonal(near, False)
    np.fill_diagonal(near_halves, False)
    years = np.unique(year)
    year_prob = np.stack([prob[:, year == v].sum(1) for v in years], axis=1)
    return {
        "accuracy": _pct(~wrong),
        "n_errors": int(wrong.sum()),
        "errors_within_one_year": _pct(dyear[wrong] <= 1),
        "errors_within_one_year_if_uniform": _pct(near.sum(1)[y[wrong]] / (len(names) - 1)),
        "errors_within_two_halves": _pct(dhalf[wrong] <= 2),
        "errors_within_two_halves_if_uniform": _pct(near_halves.sum(1)[y[wrong]] / (len(names) - 1)),
        "errors_same_year": _pct(dyear[wrong] == 0),
        "year_accuracy_top1": _pct(year[pred] == year[y]),
        "year_accuracy_summed": _pct(years[year_prob.argmax(1)] == year[y]),
        "half_accuracy_summed": _pct((prob[:, fw].sum(1) > 0.5) == fw[y]),
        "mean_abs_year_error": float(dyear.mean()),
    }


def group_mean(values: np.ndarray, codes: np.ndarray, n_groups: int) -> np.ndarray:
    """Mean of the rows of `values` per group (codes in 0..n_groups-1; empty groups give 0)."""
    values = np.asarray(values, dtype=float)
    sums = np.zeros((n_groups, *values.shape[1:]))
    np.add.at(sums, codes, values)
    counts = np.bincount(codes, minlength=n_groups).reshape(-1, *[1] * (values.ndim - 1))
    return sums / np.maximum(counts, 1)


def view_ranks(codes: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A random order of the images within each group: 0 for the first image drawn, 1 for the next, ..."""
    order = np.lexsort((rng.random(len(codes)), codes))
    ranked = codes[order]
    rank = np.empty(len(codes), dtype=int)
    rank[order] = np.arange(len(codes)) - np.searchsorted(ranked, ranked)
    return rank


def _combined(probs, labels, price_pred, price_true, codes, n_products, keep) -> dict:
    """Metrics over the products with a kept view, from the mean probabilities and the geometric-mean
    price of their kept views."""
    has = np.bincount(codes[keep], minlength=n_products) > 0
    out: dict = {"n_products": int(has.sum())}
    for t, p in probs.items():
        mean = group_mean(p[keep], codes[keep], n_products)[has]
        out[f"{t}_acc"] = _pct(mean.argmax(1) == labels[t][has])
    if price_pred is not None:
        pred = np.exp(group_mean(np.log(price_pred[keep]), codes[keep], n_products))[has]
        ape = np.abs(pred - price_true[has]) / price_true[has]
        out["price_mdape"] = 100 * float(np.median(ape))
        out["price_within25"] = _pct(ape <= 0.25)
    return out


def multiview(probs: dict[str, np.ndarray], labels: dict[str, np.ndarray], product, price_pred=None,
              price_true=None, draws: int = 20, seed: int = 0) -> dict:
    """Combine the test photos of each product (a reseller can photograph several views): mean class
    probabilities and geometric-mean price over its views. Returns per-image metrics, per-product
    metrics with all views, and for k = 1..most views the metrics over the products with >= k views when
    k of their views are drawn at random: the mean over `draws` draws (seeds seed, seed + 1, ...; a
    draw's views are nested across k), their std, and the single-view mean on the same products."""
    codes = pd.factorize(np.asarray(product))[0]
    n_products = int(codes.max()) + 1
    first = np.unique(codes, return_index=True)[1]  # one image per product, for its labels
    labels = {t: np.asarray(v) for t, v in labels.items()}
    for t, v in labels.items():
        if (v != v[first][codes]).any():
            raise ValueError(f"{t} labels differ between images of one product")
    plabels = {t: v[first] for t, v in labels.items()}
    if price_pred is not None:
        price_pred, price_true = np.asarray(price_pred, dtype=float), np.asarray(price_true, dtype=float)
    ptrue = None if price_true is None else price_true[first]
    args = (probs, plabels, price_pred, ptrue, codes, n_products)

    image = {f"{t}_acc": _pct(p.argmax(1) == labels[t]) for t, p in probs.items()}
    if price_pred is not None:
        ape = np.abs(price_pred - price_true) / price_true
        image.update(price_mdape=100 * float(np.median(ape)), price_within25=_pct(ape <= 0.25))
    n_views = np.bincount(codes)
    ranks = [view_ranks(codes, np.random.default_rng(seed + d)) for d in range(draws)]
    by_k = {}
    for k in range(1, int(n_views.max()) + 1):
        eligible = n_views[codes] >= k
        kept = [_combined(*args, eligible & (r < k)) for r in ranks]
        single = [_combined(*args, eligible & (r < 1)) for r in ranks]
        metrics = [m for m in kept[0] if m != "n_products"]
        by_k[k] = {"n_products": kept[0]["n_products"],
                   **{m: float(np.mean([r[m] for r in kept])) for m in metrics},
                   "draw_std": {m: float(np.std([r[m] for r in kept])) for m in metrics},
                   "single_view_same_products": {m: float(np.mean([r[m] for r in single])) for m in metrics}}
    return {"n_images": int(len(codes)), "image": image,
            "product_all_views": _combined(*args, np.ones(len(codes), dtype=bool)), "by_k": by_k}


def aggregate(items: list):
    """mean_std over runs of every number in a list of same-shaped nested dicts (None entries skipped)."""
    if isinstance(items[0], dict):
        return {k: aggregate([d[k] for d in items]) for k in items[0]}
    values = [v for v in items if v is not None]
    return mean_std(values) if values else None


def reliability(prob, y, n_bins: int = 15) -> dict[str, np.ndarray]:
    """Top-1 confidence in n_bins equal-width bins (lower, upper]: per bin the number of predictions,
    their mean confidence and their accuracy (NaN for an empty bin)."""
    prob = np.asarray(prob, dtype=float)
    conf, correct = prob.max(1), (prob.argmax(1) == np.asarray(y)).astype(float)
    bins = np.clip(np.ceil(conf * n_bins).astype(int) - 1, 0, n_bins - 1)
    count = np.bincount(bins, minlength=n_bins)
    with np.errstate(invalid="ignore"):
        return {"count": count, "confidence": np.bincount(bins, conf, n_bins) / count,
                "accuracy": np.bincount(bins, correct, n_bins) / count}


def ece(prob, y, n_bins: int = 15) -> float:
    """Expected calibration error (Guo et al. 2017): the gap between accuracy and mean top-1 confidence
    per equal-width confidence bin, averaged with weights proportional to the bins' sizes."""
    r = reliability(prob, y, n_bins)
    ok = r["count"] > 0
    return float((r["count"][ok] * np.abs(r["accuracy"][ok] - r["confidence"][ok])).sum() / r["count"].sum())


def nll(prob, y) -> float:
    """Mean negative log-likelihood of the true classes (nats)."""
    prob = np.asarray(prob, dtype=float)
    return float(-np.log(np.clip(prob[np.arange(len(prob)), np.asarray(y)], 1e-12, None)).mean())


def temperature_scale(prob, temperature: float) -> np.ndarray:
    """softmax(log(prob) / T): the probabilities after dividing the logits by T (log-probabilities differ
    from the logits by a per-row constant, which the softmax ignores)."""
    z = np.log(np.clip(np.asarray(prob, dtype=float), 1e-12, None)) / temperature
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_temperature(prob, y, bounds: tuple[float, float] = (0.05, 20.0)) -> float:
    """The temperature minimizing the negative log-likelihood of the labels (Guo et al. 2017), by a
    bounded 1-D search over log T; fit it on validation scores."""
    res = minimize_scalar(lambda log_t: nll(temperature_scale(prob, np.exp(log_t)), y),
                          bounds=tuple(np.log(bounds)), method="bounded", options={"xatol": 1e-5})
    return float(np.exp(res.x))


def calibration(val_prob, val_y, test_prob, test_y, n_bins: int = 15) -> dict:
    """Temperature fit on validation; test ECE (%) and NLL before and after scaling by it."""
    t = fit_temperature(val_prob, val_y)
    scaled = temperature_scale(test_prob, t)
    return {"temperature": t,
            "val_nll_before": nll(val_prob, val_y), "val_nll_after": nll(temperature_scale(val_prob, t), val_y),
            "test_ece_before": 100 * ece(test_prob, test_y, n_bins), "test_ece_after": 100 * ece(scaled, test_y, n_bins),
            "test_nll_before": nll(test_prob, test_y), "test_nll_after": nll(scaled, test_y)}


def bootstrap_counts(groups, n_boot: int = 2000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Bootstrap resamples of whole groups (e.g. the test split's group_id), drawn exactly as
    evaluation.group_bootstrap_ci draws them, so the accuracy intervals agree with the result JSONs'
    accuracy_ci95: the group index of every item, and how often each resample draws each group (int32,
    n_boot x n_groups). Use the same counts for every model to get paired resamples."""
    _, inverse = np.unique(np.asarray(groups), return_inverse=True)
    inverse = inverse.reshape(-1)
    n_groups = int(inverse.max()) + 1
    draws = np.random.default_rng(seed).integers(0, n_groups, size=(n_boot, n_groups))
    flat = (draws + n_groups * np.arange(n_boot)[:, None]).ravel()
    counts = np.bincount(flat, minlength=n_boot * n_groups).reshape(n_boot, n_groups)
    return inverse, counts.astype(np.int32)


def weighted_medians(values, inverse, counts) -> np.ndarray:
    """Median of every resample (as np.median: the mean of the two middle values for an even count), where
    resample b holds item i counts[b, inverse[i]] times."""
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="stable")
    v = values[order]
    c = np.asarray(counts, dtype=np.int32)[:, np.asarray(inverse)[order]]  # copies of the sorted items
    np.cumsum(c, axis=1, out=c)
    n = c[:, -1:]
    lo, hi = (c < (n + 1) // 2).sum(1), (c < n // 2 + 1).sum(1)  # positions of the two middle values
    return (v[lo] + v[hi]) / 2


def resample_metrics(inverse, counts, probs: dict[str, np.ndarray], labels: dict[str, np.ndarray],
                     price_pred=None, price_true=None) -> dict[str, np.ndarray]:
    """The headline metrics (%, keys as METRICS: <task>_acc, <task>_f1 for each class task, price_mdape and
    price_within25) of every resample, given as group counts (n_resamples x n_groups, see bootstrap_counts).
    Counts of all ones give the metrics of the sample itself. Macro-F1 averages over all classes, a class
    with no images and no predictions counting 0 (as evaluation.classification_metrics)."""
    n_groups = counts.shape[1]
    w = np.asarray(counts, dtype=float)
    total = w @ np.bincount(inverse, minlength=n_groups)
    out: dict[str, np.ndarray] = {}
    for t, p in probs.items():
        y, k = np.asarray(labels[t]), p.shape[1]
        pred = np.asarray(p).argmax(1)
        out[f"{t}_acc"] = 100 * (w @ np.bincount(inverse, weights=(pred == y).astype(float), minlength=n_groups)) / total
        cells = np.zeros((n_groups, k * k))
        np.add.at(cells, (inverse, y * k + pred), 1.0)
        cm = (w @ cells).reshape(-1, k, k)
        tp = np.diagonal(cm, axis1=1, axis2=2)
        denom = cm.sum(2) + cm.sum(1)  # support + predicted: 2 tp / denom = 2 P R / (P + R)
        out[f"{t}_f1"] = 100 * np.divide(2 * tp, denom, out=np.zeros(tp.shape), where=denom > 0).mean(1)
    if price_pred is not None:
        price_true = np.asarray(price_true, dtype=float)
        ape = np.abs(np.asarray(price_pred, dtype=float) - price_true) / price_true
        out["price_mdape"] = 100 * weighted_medians(ape, inverse, counts)
        out["price_within25"] = 100 * (w @ np.bincount(inverse, weights=(ape <= 0.25).astype(float),
                                                       minlength=n_groups)) / total
    return out


def ci95(draws) -> list[float]:
    """Percentile 95% interval of bootstrap draws (as evaluation.group_bootstrap_ci)."""
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def load_scores(dataset: str, run: str, splits=("val", "test")) -> tuple[dict, dict[str, np.ndarray]] | None:
    """Meta and the per-split predictions (image ids, class probabilities, price) of an exported run,
    without the embeddings, which are large and not needed here; None if the run is not exported yet."""
    path = SCORES_DIR / dataset / f"{run}.npz"
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
        arrays = {k: data[k] for k in data.files
                  if k != "meta" and k.split("_")[0] in splits and not k.endswith("feat")}
    return meta, arrays


def rows_for(df: pd.DataFrame, image_ids) -> pd.DataFrame:
    """Manifest rows in the order of `image_ids` (e.g. an exported split); raises on an unknown id."""
    rows = df.set_index("image_id").reindex(np.asarray(image_ids).astype(str))
    if rows.split.isna().any():
        raise KeyError(f"{int(rows.split.isna().sum())} exported image ids are not in the manifest")
    return rows.reset_index()


def class_indices(rows: pd.DataFrame, task: str, names) -> np.ndarray:
    """Class index of every row's label (columns follow the class names)."""
    idx = rows[task].map({c: i for i, c in enumerate(names)})
    if idx.isna().any():
        raise ValueError(f"{int(idx.isna().sum())} {task} labels are not among the run's classes")
    return idx.to_numpy(dtype=int)
