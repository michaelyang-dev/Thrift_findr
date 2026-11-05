"""Retrieval pricing (thriftfindr.price) and scripts/price_retrieval.py on tiny synthetic data: no images,
no models, no GPU."""

import importlib.util
import json
import sys

import numpy as np
import pandas as pd
import pytest

from thriftfindr import paths, price
from thriftfindr.data import manifest

CATS = ("JACKETS & COATS", "TOPS", "PANTS")


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("price_retrieval_script",
                                                  paths.REPO_ROOT / "scripts" / "price_retrieval.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _brute_knn(X, p, Xq, k, T=0.07):
    """The k most similar rows by a full sort, weights exp(sim / T), weighted geometric mean."""
    A, Q = (Z / np.linalg.norm(Z, axis=1, keepdims=True) for Z in (X, Xq))
    S = Q @ A.T
    idx = np.argsort(-S, axis=1)[:, :k]
    w = np.exp(np.take_along_axis(S, idx, 1) / T)
    return np.exp((w * np.log(p[idx])).sum(1) / w.sum(1))


def test_knn_price_matches_brute_force_and_old_helpers_still_work():
    rng = np.random.default_rng(0)
    X, Xq, Xv = rng.normal(size=(200, 16)), rng.normal(size=(30, 16)), rng.normal(size=(40, 16))
    p, pv = rng.lognormal(6, 0.7, 200), rng.lognormal(6, 0.7, 40)
    for k in (1, 3, 10, 200, 500):
        np.testing.assert_allclose(price.knn_price(X, p, Xq, k), _brute_knn(X, p, Xq, min(k, 200)), rtol=1e-9)
    assert price.fit_knn_price(X, p, Xv, pv) in price.PRICE_KS
    alpha, ridge = price.fit_ridge_price(X, p, Xv, pv)
    assert alpha in price.RIDGE_ALPHAS and (ridge(Xq) > 0).all()
    assert list(price.median_lookup(["a", "a", "b"], [1.0, 3.0, 10.0], ["a", "b", "c"])) == [2.0, 10.0, 3.0]


def test_neighbours_sorted_and_independent_of_chunk_size():
    rng = np.random.default_rng(1)
    X, Xq = rng.normal(size=(120, 8)).astype(np.float32), rng.normal(size=(25, 8)).astype(np.float32)
    idx, sims = price.neighbours(X, Xq, 7, chunk=4)
    assert idx.shape == sims.shape == (25, 7) and (np.diff(sims, axis=1) <= 0).all()
    np.testing.assert_array_equal(idx, price.neighbours(X, Xq, 7, chunk=1000)[0])


def test_same_category_search_restricts_pads_and_falls_back():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(60, 8))
    cats = np.array(["a"] * 30 + ["b"] * 25 + ["c"] * 5)
    p = np.where(cats == "a", 1000.0, rng.lognormal(5, 0.3, 60))
    # query 0 is an exact copy of a category-a item but is itself of category b
    Xq = np.vstack([X[0], rng.normal(size=(5, 8))])
    qcats = np.array(["b", "a", "b", "c", "c", "z"])
    idx, sims = price.neighbours(X, Xq, 10, cats, qcats)
    for i in range(3):
        assert set(cats[idx[i]]) == {qcats[i]}
    assert price.knn_estimate(p, idx, sims)[0] < 500  # same category: priced like other b items
    assert price.knn_price(X, p, Xq[:1], 1)[0] == 1000.0  # any category: the a item it copies
    # category c has 5 train items: 5 real neighbours, then empty slots that carry no weight
    assert (idx[3:5, :5] >= 0).all() and (idx[3:5, 5:] == -1).all() and np.isneginf(sims[3:5, 5:]).all()
    c = cats == "c"
    np.testing.assert_allclose(price.knn_estimate(p, idx, sims)[3:5], price.knn_price(X[c], p[c], Xq[3:5], 10))
    # a category without train items searches the whole index
    np.testing.assert_array_equal(idx[5], price.neighbours(X, Xq[5:], 10)[0][0])


def test_knn_estimate_is_exact_for_equal_prices():
    p = np.array([400.0, 400.0, 500.0, 900.0])
    idx = np.array([[0, 1, -1], [2, 3, 0]])
    sims = np.array([[0.9, 0.8, -np.inf], [0.95, 0.9, 0.1]])
    est = price.knn_estimate(p, idx, sims)
    assert est[0] == 400.0  # exactly, so a prediction 25% off is never pushed across the boundary by rounding
    w = np.exp(np.array([0.95, 0.9, 0.1]) / 0.07)
    assert est[1] == pytest.approx(np.exp((w * np.log([500.0, 900.0, 400.0])).sum() / w.sum()), rel=1e-12)


def test_select_k_and_fusion_weight_use_validation_predictions_only():
    y = np.array([100.0, 200.0, 300.0, 400.0])
    assert price.select_k({1: 1.5 * y, 5: 1.1 * y, 10: 1.2 * y}, y) == 5
    assert price.select_k({3: y, 1: y}, y) == 1  # ties: the smallest k
    rng = np.random.default_rng(3)
    y = rng.lognormal(6, 0.5, 3000)
    good, bad = y * np.exp(rng.normal(0, 0.1, 3000)), y * np.exp(rng.normal(0, 0.8, 3000))
    assert price.fit_fusion_weight(good, bad, y) >= 0.8
    assert price.fit_fusion_weight(bad, good, y) <= 0.2
    a, b = y * np.exp(rng.normal(0, 0.3, 3000)), y * np.exp(rng.normal(0, 0.3, 3000))
    assert 0.3 <= price.fit_fusion_weight(a, b, y) <= 0.7  # equal independent errors: about the geometric mean
    np.testing.assert_array_equal(price.fuse(good, bad, 0), bad)
    np.testing.assert_array_equal(price.fuse(good, bad, 1.0), good)


def test_weighted_quantile_matches_hazen_and_ignores_zero_weights():
    rng = np.random.default_rng(4)
    v = rng.normal(size=(50, 7))
    for q in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0):
        np.testing.assert_allclose(price.weighted_quantile(v, np.ones_like(v), q),
                                   np.quantile(v, q, axis=1, method="hazen"))
    w = np.ones_like(v)
    w[:, 3:] = 0
    np.testing.assert_allclose(price.weighted_quantile(v, w, 0.25), np.quantile(v[:, :3], 0.25, axis=1, method="hazen"))
    vals = np.array([[1.0, 2.0, 3.0]])
    heavy_middle = price.weighted_quantile(vals, np.array([[1.0, 100.0, 1.0]]), 0.25)[0]
    assert np.quantile(vals, 0.25, method="hazen") < heavy_middle < 2.0


def test_interval_scale_reaches_target_coverage_on_val_and_transfers():
    rng = np.random.default_rng(5)
    n = 4000
    mid, half = rng.normal(6, 1, n), rng.uniform(0.1, 0.5, n)
    log_true = mid + 3 * half * rng.normal(size=n)  # the raw intervals are too narrow: ~26% coverage
    lo, hi = mid - half, mid + half
    assert price.coverage(log_true, lo, hi) < 0.35
    val, test = slice(0, n // 2), slice(n // 2, None)
    for target in (0.5, 0.8):
        s = price.interval_scale(log_true[val], lo[val], hi[val], target)
        assert s > 1
        cov = {part: price.coverage(log_true[part], mid[part] - s * half[part], mid[part] + s * half[part])
               for part in (val, test)}
        assert target <= cov[val] <= target + 0.002 and abs(cov[test] - target) < 0.04
    # zero-width intervals that miss cannot be widened by any factor
    assert price.interval_scale(np.array([1.0, 2.0]), np.array([0.0, 0.0]), np.array([0.0, 0.0]), 0.5) is None
    assert price.coverage(np.array([1.0, 2.0]), np.array([1.0, 0.0]), np.array([2.0, 1.5])) == 0.5  # inclusive


def test_log_interval_end_points_are_neighbour_prices():
    p = np.array([300.0, 500.0, 800.0])
    idx, sims = np.array([[0, 1]]), np.array([[0.5, 0.5]])  # two equally similar comparables
    lo, hi = price.log_interval(p, idx, sims)
    assert (lo[0], hi[0]) == tuple(np.log(p)[[0, 1]])
    assert price.coverage(np.log(p)[[1]], lo, hi) == 1.0  # a true price equal to a comparable's counts
    lo2, hi2 = price.log_interval(p, idx, sims, scale=2.0)
    assert hi2[0] - lo2[0] == pytest.approx(2 * (hi[0] - lo[0])) and lo2[0] + hi2[0] == pytest.approx(lo[0] + hi[0])


def _index():
    rng = np.random.default_rng(6)
    feats = rng.normal(size=(40, 8)).astype(np.float32)
    cats = np.array(["a"] * 20 + ["b"] * 17 + ["c"] * 3)
    prices = np.round(rng.lognormal(6, 0.5, 40), 2)
    return price.PriceIndex(feats / np.linalg.norm(feats, axis=1, keepdims=True), prices, cats,
                            np.array([f"id{i}" for i in range(40)]))


def test_comparables_for_the_app():
    index = _index()
    query = index.feats[0] + 0.01  # nearly item 0, of category a
    c = price.comparables(query, "b", index, k=4)
    assert len(c.idx) == 4 and set(index.category[c.idx]) == {"b"} and (np.diff(c.sims) <= 0).all()
    idx, sims = price.neighbours(index.feats, query[None], 4, index.category, np.array(["b"]))
    assert c.price == pytest.approx(price.knn_estimate(index.price, idx, sims)[0])
    assert c.interval[0] <= c.interval[1]
    assert price.comparables(query, None, index, k=4).idx[0] == 0
    wide = price.comparables(query, "b", index, k=4, scale=2.0)
    assert wide.interval[0] < c.interval[0] and wide.interval[1] > c.interval[1] and wide.price == c.price
    assert len(price.comparables(query, "b", index, k=2, interval_k=6).idx) == 2
    assert len(price.comparables(query, "c", index, k=10).idx) == 3  # only the real comparables


def test_load_index_aligns_prices_by_image_id(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "OUTPUTS_DIR", tmp_path / "outputs")
    monkeypatch.setattr(paths, "PROCESSED_DIR", tmp_path / "processed")
    df, z = _manifest(n=(20, 5, 5))
    manifest.save(df, "fashiongen")
    order = np.random.default_rng(9).permutation(len(df))  # the export lists images in another order
    shuffled, zs = df.iloc[order].reset_index(drop=True), z[order].astype(np.float32)
    _export(price.scores_file(price.FROZEN_RUN), shuffled, zs, 2 * zs, zs[:, 0], True, {})
    index = price.load_index("frozen_clip")
    by_id = df.set_index("image_id")
    assert list(index.image_id) == list(shuffled.image_id[shuffled.split == "train"])
    np.testing.assert_array_equal(index.price, by_id.price[index.image_id].to_numpy())
    np.testing.assert_array_equal(index.category, by_id.category[index.image_id].to_numpy())
    np.testing.assert_allclose(np.linalg.norm(index.feats, axis=1), 1, rtol=1e-6)
    train_z = zs[(shuffled.split == "train").to_numpy()]
    np.testing.assert_allclose(index.feats, train_z / np.linalg.norm(train_z, axis=1, keepdims=True), rtol=1e-6)


def _manifest(seed: int = 0, n=(90, 30, 30)) -> tuple[pd.DataFrame, np.ndarray]:
    """A Fashion-Gen-like manifest whose log price follows latent z[:, 0] and the category, and z."""
    rng = np.random.default_rng(seed)
    rows = []
    for split, m in zip(manifest.SPLITS, n):
        for i in range(m):
            rows.append({"image_id": f"{split}{i}", "path": f"images/{split}{i}.jpg", "dataset": "fashiongen",
                         "brand": ("Prada", "Undercover")[i % 2], "era": "2016", "group_id": f"{split}{i}",
                         "split": split, "season": ("SS2016", "FW2016")[i % 2],
                         "category": CATS[rng.integers(len(CATS))], "z": rng.normal(size=6)})
    df = pd.DataFrame(rows)
    offset = df.category.map({c: 0.5 * j for j, c in enumerate(CATS)}).to_numpy()
    z = np.stack(df.pop("z").to_numpy())
    df["price"] = np.round(np.exp(5.5 + offset + 0.6 * z[:, 0] + rng.normal(0, 0.1, len(df))) / 5) * 5
    return df, z


def _export(path, df, feat, cond, head, frozen: bool, config: dict, splits=manifest.SPLITS) -> None:
    """An outputs/scores npz in the format of thriftfindr.scores.export."""
    arrays = {}
    for s in splits:
        m = (df.split == s).to_numpy()
        arrays.update({f"{s}_image_id": df.image_id[m].to_numpy().astype(str), f"{s}_feat": feat[m],
                       f"{s}_cond_feat": cond[m], f"{s}_price_pred": head[m]})
    meta = {"run": path.stem, "frozen_backbone": frozen, "config": {"backbone": "clip_vitb16", **config}}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, meta=json.dumps(meta), **arrays)


def test_script_end_to_end_picks_up_fine_tuned_runs(tmp_path, monkeypatch, script):
    monkeypatch.setattr(paths, "OUTPUTS_DIR", tmp_path / "outputs")
    monkeypatch.setattr(paths, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr(script, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(script, "FINAL", tmp_path / "final")
    monkeypatch.setattr(sys, "argv", ["price_retrieval.py"])
    df, z = _manifest()
    manifest.save(df, "fashiongen")
    fingerprint = manifest.fingerprint(df, ("brand", "season", "category", "price"))
    refs = {f"price/{k}": {"mdape_pct": 40.0, "within_25pct": 0.3}
            for k in ("global_median", "median_by_category", "median_by_true_brand_and_category")}
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "reference_points.json").write_text(json.dumps({"manifest_fingerprint": fingerprint, **refs}))

    rng = np.random.default_rng(7)
    onehot = (df.category.to_numpy()[:, None] == np.array(CATS)).astype(np.float32)
    noisy = (z + rng.normal(0, 2.0, z.shape)).astype(np.float32)  # weakly informative
    clean = np.hstack([3 * z[:, :1], 2 * onehot, 0.2 * z[:, 1:]]).astype(np.float32)  # price-relevant
    head = (df.price.to_numpy() * np.exp(rng.normal(0, 0.3, len(df)))).astype(np.float32)
    scores_dir = tmp_path / "outputs" / "scores" / "fashiongen"
    for run, frozen, cfg, feat, cond in (
            ("heads_clip_vitb16", True, {}, noisy, noisy),
            ("heads_clip_vitb16_seed1", True, {"seed": 1}, noisy, noisy),
            ("heads_clip_vitb16_noinputs", True, {"ignore_inputs": True}, noisy, noisy),
            ("clip_vitb16_strong_category", False, {"seed": 0}, noisy, clean),
            ("clip_vitb16_strong_seed1_category", False, {"seed": 1}, noisy, clean + 0.01),
            ("clip_vitb16_strong_noinputs_category", False, {"ignore_inputs": True}, clean, clean),
            ("clip_vitb16_strong_seed2_category.tmp", False, {"seed": 2}, noisy, clean)):  # export in progress
        _export(scores_dir / f"{run}.npz", df, feat, cond, head, frozen, cfg)
    _export(scores_dir / "clip_vitb16_light_category.npz", df, noisy, clean, head, False, {}, splits=("test",))

    script.main()

    out = json.loads((tmp_path / "results" / "price_retrieval.json").read_text())
    assert out["manifest_fingerprint"] == fingerprint
    fine_tuned = {"clip_vitb16_strong_category", "clip_vitb16_strong_seed1_category",
                  "clip_vitb16_strong_noinputs_category"}
    assert set(out["runs"]) == {"frozen_clip"} | fine_tuned
    metric_keys = {"n", "mae", "median_ae", "mdape_pct", "within_25pct", "spearman"}
    for name, e in out["runs"].items():
        assert e["embedding"] in ("feat", "cond_feat")
        for m in ("knn_any_k5", "knn_same_category_k5", "knn_any", "knn_same_category", "head", "fusion"):
            assert set(e[m]["test"]) == set(e[m]["val"]) == metric_keys, (name, m)
        assert e["knn_any"]["k"] in price.RETRIEVAL_KS and e["knn_same_category"]["k"] in price.RETRIEVAL_KS
        assert e["fusion"]["weight"] in price.FUSION_WEIGHTS
        assert {"k", "scale", "test_coverage", "test_median_width_ratio"} <= set(e["interval"])
        assert 0 <= e["interval"]["test_coverage"] <= 1 and e["interval"]["test_median_width_ratio"] >= 1
    assert out["runs"]["frozen_clip"]["embedding"] == "feat"
    assert out["runs"]["clip_vitb16_strong_category"]["embedding"] == "cond_feat"  # the informative one, on val
    assert set(out["runs"]["clip_vitb16_strong_noinputs_category"]["embedding_val_mdape"]) == {"feat"}
    best = out["best"]
    assert best["run"] in out["runs"] and set(best) >= {"run", "method", "embedding", "k", "weight"}
    assert best["val"]["mdape_pct"] == min(e[m]["val"]["mdape_pct"] for e in out["runs"].values()
                                           for m in ("knn_any", "knn_same_category", "head", "fusion"))
    assert out["seed_summary"]["clip_vitb16_strong_category"]["runs"] == ["clip_vitb16_strong_category",
                                                                         "clip_vitb16_strong_seed1_category"]
    assert out["midterm_reproduction"]["head_seeds"]["category"]["runs"] == ["heads_clip_vitb16", "heads_clip_vitb16_seed1"]
    assert sum(r["n"] for r in out["breakdown"]["by_category"].values()) == 30
    for name in out["runs"]:
        pred = pd.read_csv(tmp_path / "results" / "predictions" / f"price_retrieval_{name}.csv")
        assert len(pred) == 30 and (pred.range_low <= pred.range_high).all()
    for fig in ("price_scatter", "price_error_by_category", "price_error_by_decile"):
        assert all((tmp_path / "final" / "figures" / f"{fig}.{ext}").exists() for ext in ("pdf", "png"))
    table = (tmp_path / "final" / "tables" / "price.tex").read_text()
    assert table.count("\\begin{tabular}") == 1 and "Fine-tuned CLIP ViT-B/16, + category (2 seeds)" in table


def test_bootstrap_mdape_equals_the_median_of_the_resampled_items(script):
    rng = np.random.default_rng(10)
    ape = rng.uniform(0, 1, 25)
    copies = rng.integers(0, 4, (6, 25))
    copies[:, 0] += 1  # every resample holds at least one item
    expected = [100 * np.median(np.repeat(ape, c)) for c in copies]
    np.testing.assert_allclose(script.bootstrap_mdape(ape, copies), expected)
    np.testing.assert_allclose(script.bootstrap_mdape(ape, np.ones((1, 25), dtype=int)), [100 * np.median(ape)])
    y = rng.lognormal(6, 0.5, 400)
    groups = np.repeat(np.arange(100), 4)
    a, b = y * 1.1, y * np.exp(rng.normal(0, 0.5, 400))
    out = script.mdape_difference(y, a, b, groups, n_boot=300)
    assert out["ci95"][0] <= out["diff"] <= out["ci95"][1] < 0  # a (10% off everywhere) is clearly better


def test_choices_do_not_depend_on_the_test_split(script):
    df, z = _manifest(seed=1, n=(120, 40, 40))
    rng = np.random.default_rng(8)
    parts = {s: df[df.split == s].reset_index(drop=True) for s in manifest.SPLITS}
    X = {s: z[(df.split == s).to_numpy()] for s in manifest.SPLITS}
    # val queries are near-copies of train items (same category, price within ~2%): on val k = 1 wins,
    # although its zero-width ranges can't be calibrated, so the range needs a larger k
    X["val"] = X["train"][:40] + rng.normal(0, 0.01, (40, 6))
    parts["val"] = parts["train"][:40].assign(split="val", price=lambda t: t.price * np.exp(rng.normal(0, 0.02, 40)))
    d = script.Data(parts, {s: p.price.to_numpy(dtype=float) for s, p in parts.items()},
                    {s: p.category.to_numpy() for s, p in parts.items()})
    r = script.retrieval(X, d)
    assert r.k == {"knn_any": 1, "knn_same_category": 1}
    iv, _ = script.interval_study(r, d)
    assert iv["k"] > 1 and iv["val_coverage"] >= 0.5
    d2 = d._replace(y={**d.y, "test": 3 * d.y["test"][::-1]})  # very different test prices
    r2 = script.retrieval(X, d2)
    iv2, _ = script.interval_study(r2, d2)
    assert r2.k == r.k and (iv2["k"], iv2["scale"]) == (iv["k"], iv["scale"])
    for key in r.preds:  # test predictions use only train prices
        np.testing.assert_array_equal(r.preds[key], r2.preds[key])
