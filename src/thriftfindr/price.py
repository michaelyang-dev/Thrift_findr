"""Price estimation from image features.

Retrieval (kNN): predict the similarity-weighted geometric mean price of the k most similar training
items, i.e. "what do the closest matching listings cost". Compared against a ridge regression on
log price and against median-price-per-brand lookups (with the true or the predicted brand).

Retrieval is also how the app prices a garment the way a reseller would (comparables()): the k most
similar TRAIN items of the same category (the category is a known input), an estimate from their
prices, and a range, the similarity-weighted 25th-75th percentile of their log price, rescaled on
validation (interval_scale) when its coverage there is off. scripts/price_retrieval.py picks k, the
scale and a fusion weight with the model's own price head on the validation split.
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from thriftfindr import paths
from thriftfindr.baselines import KNN_TEMPERATURE, _normalize

PRICE_KS = (5, 10, 20, 50, 100)
RIDGE_ALPHAS = (1.0, 10.0, 100.0, 1000.0, 10000.0)
RETRIEVAL_KS = (1, 3, 5, 10, 20, 50)  # k grid of scripts/price_retrieval.py
FUSION_WEIGHTS = tuple(round(0.1 * i, 1) for i in range(11))  # share of the price head in log space
INTERVAL_QUANTILES = (0.25, 0.75)
FROZEN_RUN = "heads_clip_vitb16"  # exported run whose *_feat is the frozen CLIP feature ("frozen_clip")


def _mdape(y_true, y_pred) -> float:
    return float(np.median(np.abs(y_pred - y_true) / y_true))


def _top_k(A, Q, k: int, chunk: int) -> tuple[np.ndarray, np.ndarray]:
    """Top-k columns of Q @ A.T per row (unit-norm rows), most similar first. The set is the one
    np.argpartition picks, so exact ties (the same photo filed under two products) break as in the
    midterm's knn_price."""
    k = min(k, len(A))
    idx = np.empty((len(Q), k), dtype=np.int64)
    sims = np.empty((len(Q), k), dtype=np.result_type(A, Q))
    for s in range(0, len(Q), chunk):
        S = Q[s:s + chunk] @ A.T
        i = np.argpartition(-S, k - 1, axis=1)[:, :k] if k < S.shape[1] else np.argsort(-S, axis=1)
        v = np.take_along_axis(S, i, axis=1)
        order = np.argsort(-v, axis=1, kind="stable")
        idx[s:s + chunk], sims[s:s + chunk] = np.take_along_axis(i, order, 1), np.take_along_axis(v, order, 1)
    return idx, sims


def neighbours(X_index, X_query, k: int, index_groups=None, query_groups=None,
               chunk: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    """(idx, sims), each (n_query, min(k, n_index)): the most cosine-similar index rows of every query,
    most similar first. With groups (e.g. the garment category) a query searches only the index rows of
    its own group, or all rows if its group has none; slots a small group cannot fill are idx -1 and
    sim -inf, which every function below gives zero weight."""
    A, Q = _normalize(np.asarray(X_index)), _normalize(np.asarray(X_query))
    if index_groups is None:
        return _top_k(A, Q, k, chunk)
    k = min(k, len(A))
    idx = np.full((len(Q), k), -1, dtype=np.int64)
    sims = np.full((len(Q), k), -np.inf, dtype=np.result_type(A, Q))
    gi, gq = np.asarray(index_groups), np.asarray(query_groups)
    for g in np.unique(gq):
        q, rows = np.flatnonzero(gq == g), np.flatnonzero(gi == g)
        rows = rows if len(rows) else np.arange(len(A))
        i, v = _top_k(A[rows], Q[q], k, chunk)
        idx[q, :i.shape[1]], sims[q, :i.shape[1]] = rows[i], v
    return idx, sims


def _weights(sims, temperature: float = KNN_TEMPERATURE) -> np.ndarray:
    """exp(sim / T) as in the kNN vote, divided by the row's largest weight (same ratios, no overflow
    for small T); empty slots (sim -inf) get weight 0."""
    s = np.asarray(sims, dtype=float)
    return np.exp((s - s.max(axis=1, keepdims=True)) / temperature)


def knn_estimate(price, idx, sims, temperature: float = KNN_TEMPERATURE) -> np.ndarray:
    """Similarity-weighted geometric mean of the neighbours' prices (idx, sims from neighbours()),
    exp(sum w log p / sum w) with w = exp(sim / T). Taken relative to the nearest neighbour's price, so
    neighbours that all cost the same give exactly that price."""
    p = np.asarray(price, dtype=float)[np.maximum(idx, 0)]  # empty slots have weight 0
    w = _weights(sims, temperature)
    ref = p[:, :1]
    return ref[:, 0] * np.exp((w * np.log(p / ref)).sum(1) / w.sum(1))


def knn_price(X_train, p_train, X_query, k: int, chunk: int = 2048) -> np.ndarray:
    return knn_estimate(p_train, *neighbours(X_train, X_query, k, chunk=chunk))


def fit_knn_price(X_train, p_train, X_val, p_val, ks=PRICE_KS) -> int:
    return min(ks, key=lambda k: _mdape(p_val, knn_price(X_train, p_train, X_val, k)))


def select_k(val_preds: dict[int, np.ndarray], y_val) -> int:
    """The k whose validation predictions have the lowest MdAPE (the smallest such k on ties)."""
    y_val = np.asarray(y_val, dtype=float)
    return min(sorted(val_preds), key=lambda k: _mdape(y_val, val_preds[k]))


def weighted_quantile(values, weights, q: float) -> np.ndarray:
    """Quantile q of each row of values (n, k) under weights (n, k): linear interpolation between the
    midpoints of each value's share of the row's weight, clamped to the extreme values (equal weights
    give np.quantile(..., method="hazen")). Zero-weight entries are ignored."""
    w = np.asarray(weights, dtype=float)
    v = np.where(w > 0, np.asarray(values, dtype=float), np.inf)  # ignored entries sort last
    order = np.argsort(v, axis=1, kind="stable")
    v, w = np.take_along_axis(v, order, 1), np.take_along_axis(w, order, 1)
    c = np.cumsum(w, axis=1)
    pos = (c - w / 2) / c[:, -1:]
    n = (w > 0).sum(1)
    j = ((pos <= q) & (w > 0)).sum(1) - 1  # last midpoint at or below q; -1 if q is below the first
    rows, lo, hi = np.arange(len(v)), np.clip(j, 0, n - 1), np.clip(j + 1, 0, n - 1)
    gap = pos[rows, hi] - pos[rows, lo]
    t = np.divide(q - pos[rows, lo], gap, out=np.zeros(len(v)), where=gap > 0)
    return v[rows, lo] + np.clip(t, 0, 1) * (v[rows, hi] - v[rows, lo])


def log_interval(price, idx, sims, scale: float = 1.0, quantiles=INTERVAL_QUANTILES,
                 temperature: float = KNN_TEMPERATURE) -> tuple[np.ndarray, np.ndarray]:
    """(lo, hi) per query in log USD: the similarity-weighted quantiles of the neighbours' log price
    (25th and 75th by default), scaled by `scale` about the interval's midpoint (1 = as is)."""
    lp = np.log(np.asarray(price, dtype=float))[np.maximum(idx, 0)]
    w = _weights(sims, temperature)
    lo, hi = (weighted_quantile(lp, w, q) for q in quantiles)
    if scale == 1:
        return lo, hi
    mid, half = (lo + hi) / 2, scale * (hi - lo) / 2
    return mid - half, mid + half


def coverage(log_true, lo, hi) -> float:
    """Share of true (log) prices inside their (log) interval."""
    y = np.asarray(log_true, dtype=float)
    return float(((lo <= y) & (y <= hi)).mean())


def interval_scale(log_true, lo, hi, target: float) -> float | None:
    """Smallest factor s for which the log intervals, scaled by s about their midpoints, contain at least
    `target` of the true log prices (fit it on validation); None if no s can, because too many intervals
    have zero width."""
    mid, half = (lo + hi) / 2, (hi - lo) / 2
    off = np.abs(np.asarray(log_true, dtype=float) - mid)
    need = np.divide(off, half, out=np.where(off > 0, np.inf, 0.0), where=half > 0)
    s = np.sort(need)[max(int(np.ceil(target * len(need))) - 1, 0)]
    return float(s * (1 + 1e-9)) if np.isfinite(s) else None  # nudged so rounding keeps the boundary item


def fuse(head, knn, weight: float) -> np.ndarray:
    """exp(w log head + (1 - w) log knn): weight 1 is the price head alone, 0 retrieval alone."""
    head, knn = np.asarray(head, dtype=float), np.asarray(knn, dtype=float)
    if weight in (0, 1):
        return (head if weight == 1 else knn).copy()
    return np.exp(weight * np.log(head) + (1 - weight) * np.log(knn))


def fit_fusion_weight(head_val, knn_val, y_val, weights=FUSION_WEIGHTS) -> float:
    """Fusion weight with the lowest validation MdAPE (the smallest such weight on ties)."""
    y_val = np.asarray(y_val, dtype=float)
    return min(weights, key=lambda w: _mdape(y_val, fuse(head_val, knn_val, w)))


class PriceIndex(NamedTuple):
    """What comparables() searches: TRAIN-split embeddings (unit-norm rows), price (USD), category and
    image id per row."""
    feats: np.ndarray
    price: np.ndarray
    category: np.ndarray
    image_id: np.ndarray


class Comparables(NamedTuple):
    idx: np.ndarray  # index rows of the comparables, most similar first
    sims: np.ndarray  # their cosine similarity to the query
    price: float  # similarity-weighted geometric mean of their prices (USD)
    interval: tuple[float, float]  # (low, high) USD


def comparables(query_feat, query_category: str | None, index: PriceIndex, k: int = 5, scale: float = 1.0,
                interval_k: int | None = None, temperature: float = KNN_TEMPERATURE) -> Comparables:
    """Price one garment like a reseller: its k most similar TRAIN items of the same category (any
    category if query_category is None or has no train items), their similarity-weighted geometric mean
    price, and a range: the similarity-weighted 25th-75th percentile log price of the interval_k (default
    k) most similar, scaled by `scale` about its midpoint. query_feat must be in the index's embedding
    space. outputs/results/fashiongen/price_retrieval.json gives per run the embedding, k
    ("knn_same_category"), the range's k and validation-calibrated scale with their test coverage
    ("interval"), and the weight for fusing the estimate with the model's price head (fuse()).

        index = load_index()
        idx, sims, estimate, (low, high) = comparables(feat, "JACKETS & COATS", index, k=5)
        index.image_id[idx]  # the listings to show
    """
    q = np.asarray(query_feat, dtype=index.feats.dtype).reshape(1, -1)
    groups = (None, None) if query_category is None else (index.category, np.array([query_category]))
    m = interval_k or k
    idx, sims = neighbours(index.feats, q, max(k, m), *groups)
    lo, hi = log_interval(index.price, idx[:, :m], sims[:, :m], scale, temperature=temperature)
    idx, sims = idx[:, :k], sims[:, :k]
    keep = idx[0] >= 0
    return Comparables(idx[0][keep], sims[0][keep], float(knn_estimate(index.price, idx, sims, temperature)[0]),
                       (float(np.exp(lo[0])), float(np.exp(hi[0]))))


def scores_file(run: str, dataset: str = "fashiongen") -> Path:
    """An exported run's npz (as thriftfindr.scores.scores_path, without importing torch)."""
    return paths.OUTPUTS_DIR / "scores" / dataset / f"{run}.npz"


def load_index(run: str = "frozen_clip", embedding: str = "feat", dataset: str = "fashiongen") -> PriceIndex:
    """The TRAIN split of an exported run as a PriceIndex, prices and categories from the manifest.
    run "frozen_clip" is the pretrained CLIP feature; embedding is "feat" (encoder output) or
    "cond_feat" (after the category FiLM)."""
    from thriftfindr.data import manifest

    with np.load(scores_file(FROZEN_RUN if run == "frozen_clip" else run, dataset)) as data:
        feats, image_id = data[f"train_{embedding}"], data["train_image_id"]
    rows = manifest.load(dataset).set_index("image_id").loc[image_id]
    p = rows.price.to_numpy(dtype=float)
    ok = np.isfinite(p) & (p > 0)
    return PriceIndex(_normalize(feats[ok]), p[ok], rows.category.to_numpy()[ok], image_id[ok])


def fit_ridge_price(X_train, p_train, X_val, p_val, alphas=RIDGE_ALPHAS):
    scaler = StandardScaler().fit(X_train)
    Xt, Xv = scaler.transform(X_train), scaler.transform(X_val)
    fits = {a: Ridge(alpha=a).fit(Xt, np.log(p_train)) for a in alphas}
    alpha = min(alphas, key=lambda a: _mdape(p_val, np.exp(fits[a].predict(Xv))))
    return alpha, lambda X: np.exp(fits[alpha].predict(scaler.transform(X)))


def median_lookup(train_keys, p_train, query_keys) -> np.ndarray:
    """Median training price per key (e.g. brand), falling back to the global median."""
    medians = pd.Series(p_train).groupby(np.asarray(train_keys)).median()
    return pd.Series(np.asarray(query_keys)).map(medians).fillna(float(np.median(p_train))).to_numpy()
