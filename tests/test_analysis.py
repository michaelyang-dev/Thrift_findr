"""Tests of thriftfindr.analysis and scripts/make_final_assets.py on small synthetic data (no model, no GPU)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import precision_recall_fscore_support

from thriftfindr import analysis, evaluation, paths

REPO = Path(__file__).resolve().parents[1]


def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


# ----- calibration ------------------------------------------------------------------------------------

def test_ece_hand_example_and_bin_edges():
    prob = np.array([[0.9, 0.1], [0.9, 0.1], [0.6, 0.4], [0.6, 0.4]])
    y = np.array([0, 1, 0, 0])  # confidence 0.9 is right half the time, confidence 0.6 always
    assert analysis.ece(prob, y) == pytest.approx(0.5 * 0.4 + 0.5 * 0.4)
    r = analysis.reliability(prob, y, n_bins=15)
    assert r["count"].sum() == 4 and r["count"][13] == 2 and r["count"][8] == 2
    assert r["accuracy"][13] == 0.5 and r["confidence"][8] == pytest.approx(0.6)
    assert np.isnan(r["accuracy"][0])
    # bins are (lower, upper]: with 4 bins a confidence of exactly 0.5 is in the second bin, 1.0 in the last
    edges = analysis.reliability(np.array([[0.5, 0.5], [0.75, 0.25], [1.0, 0.0]]), [0, 0, 0], n_bins=4)
    assert edges["count"].tolist() == [0, 1, 1, 1]


def test_ece_small_for_calibrated_scores():
    rng = np.random.default_rng(0)
    conf = rng.uniform(0.5, 1.0, 50_000)
    y = (rng.random(conf.size) > conf).astype(int)  # class 0 is right with probability conf
    assert analysis.ece(np.stack([conf, 1 - conf], 1), y) < 0.01


def test_temperature_fit_recovers_the_true_temperature():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 2, size=(20_000, 5))
    true_t = 2.0
    y = np.array([rng.choice(5, p=p) for p in softmax(z / true_t)])
    prob = softmax(z)  # overconfident by a factor of 2
    t = analysis.fit_temperature(prob, y)
    assert t == pytest.approx(true_t, rel=0.05)
    np.testing.assert_allclose(analysis.temperature_scale(prob, 1.0), prob, atol=1e-9)
    scaled = analysis.temperature_scale(prob, t)
    np.testing.assert_allclose(scaled.sum(1), 1)
    assert (scaled.argmax(1) == prob.argmax(1)).all()
    np.testing.assert_allclose(scaled, softmax(z / t), atol=1e-6)
    half = len(y) // 2
    cal = analysis.calibration(prob[:half], y[:half], prob[half:], y[half:])
    assert cal["test_nll_after"] < cal["test_nll_before"] and cal["test_ece_after"] < cal["test_ece_before"]
    assert cal["temperature"] == pytest.approx(true_t, rel=0.08)


# ----- seasons ----------------------------------------------------------------------------------------

def test_chronological_order_and_reorder():
    names = ["FW2014", "FW2015", "SS2014", "SS2015", "SS2016"]
    order = analysis.chronological(names)
    assert [names[i] for i in order] == ["SS2014", "FW2014", "SS2015", "FW2015", "SS2016"]
    assert analysis.season_key("SS2015") < analysis.season_key("FW2015") < analysis.season_key("SS2016")
    cm = np.arange(25).reshape(5, 5)
    re = analysis.reorder(cm, order)
    assert re[0, 1] == cm[2, 0]  # true SS2014, predicted FW2014
    assert np.trace(re) == np.trace(cm)


def test_season_errors():
    names = ["FW2014", "FW2015", "SS2014", "SS2015", "SS2016"]
    i = {n: k for k, n in enumerate(names)}
    true = ["SS2014", "SS2014", "SS2015", "SS2016", "FW2015", "FW2014"]
    pred = ["SS2014", "FW2014", "FW2015", "SS2014", "SS2016", "SS2016"]
    prob = np.full((len(true), 5), 0.01)
    prob[np.arange(len(true)), [i[p] for p in pred]] = 0.96
    y = np.array([i[t] for t in true])
    r = analysis.season_errors(prob, y, names)
    assert r["accuracy"] == pytest.approx(100 / 6) and r["n_errors"] == 5
    # errors: SS14->FW14 (0 y), SS15->FW15 (0 y), SS16->SS14 (2 y), FW15->SS16 (1 y), FW14->SS16 (2 y)
    assert r["errors_within_one_year"] == pytest.approx(60)
    assert r["errors_same_year"] == pytest.approx(40)
    assert r["year_accuracy_top1"] == pytest.approx(300 / 6)
    assert r["mean_abs_year_error"] == pytest.approx(5 / 6)
    # wrong seasons within a year of the truth, out of 4: SS2014 3, SS2015 4, SS2016 2, FW2015 4, FW2014 3
    assert r["errors_within_one_year_if_uniform"] == pytest.approx(100 * np.mean([3, 4, 2, 4, 3]) / 4)
    # summed probabilities: a year whose two seasons together beat the top-1 season
    split = np.array([[0.30, 0.0, 0.30, 0.40, 0.0]])  # 2014 has 0.60 in total, SS2015 alone 0.40
    s = analysis.season_errors(split, np.array([i["SS2014"]]), names)
    assert s["accuracy"] == 0 and s["year_accuracy_top1"] == 0 and s["year_accuracy_summed"] == 100
    assert s["half_accuracy_summed"] == 100  # SS has 0.70


def test_season_errors_within_two_half_seasons_is_calendar_distance():
    names = ["FW2014", "FW2015", "FW2016", "FW2017", "SS2014", "SS2015", "SS2016", "SS2017", "SS2018"]  # as runs store them
    i = {n: k for k, n in enumerate(names)}
    # (true, predicted): year labels <= 1 apart for the first four, but SS2016 -> FW2017 and FW2016 -> SS2015 are
    # three half-seasons (18 months) apart; SS2016 -> FW2015 is one step and SS2016 -> SS2017 two
    pairs = [("SS2016", "FW2017"), ("FW2016", "SS2015"), ("SS2016", "FW2015"), ("SS2016", "SS2017"),
             ("SS2014", "SS2016"), ("FW2015", "FW2015")]
    y = np.array([i[t] for t, _ in pairs])
    prob = np.full((len(pairs), len(names)), 0.01)
    prob[np.arange(len(pairs)), [i[p] for _, p in pairs]] = 0.92
    r = analysis.season_errors(prob, y, names)
    assert r["n_errors"] == 5
    assert r["errors_within_one_year"] == pytest.approx(80)  # 4 of 5 by the year labels
    assert r["errors_within_two_halves"] == pytest.approx(40)  # 2 of 5 within twelve months
    # chance levels, out of the 8 other seasons: true SS2016 has 5 within a year label and 4 within two
    # half-seasons (SS2015, FW2015, FW2016, SS2017), FW2016 likewise 5 and 4, SS2014 3 and 2
    assert r["errors_within_one_year_if_uniform"] == pytest.approx(100 * np.mean([5, 5, 5, 5, 3]) / 8)
    assert r["errors_within_two_halves_if_uniform"] == pytest.approx(100 * np.mean([4, 4, 4, 4, 2]) / 8)
    # calendar positions, so a missing season label leaves a gap: SS2015 and SS2016 stay two steps apart
    assert analysis.half_season_index(["SS2015", "FW2015", "SS2016"]).tolist() == [4030, 4031, 4032]
    assert np.diff(analysis.half_season_index(["SS2015", "SS2016"])).tolist() == [2]


# ----- multi-view -------------------------------------------------------------------------------------

def test_group_mean_and_view_ranks():
    codes = np.array([0, 1, 0, 2, 0, 1])
    np.testing.assert_allclose(analysis.group_mean(np.array([1.0, 2, 3, 4, 5, 6]), codes, 4), [3, 4, 4, 0])
    for seed in range(5):
        ranks = analysis.view_ranks(codes, np.random.default_rng(seed))
        for c in range(3):
            assert sorted(ranks[codes == c]) == list(range((codes == c).sum()))


def test_multiview_combines_the_views_of_a_product():
    # product A: 3 views, one of them wrong; B: 2 views, one confidently right; C: 1 wrong view
    product = np.array(["A", "A", "A", "B", "B", "C"])
    y = np.array([0, 0, 0, 1, 1, 0])
    prob = np.array([[0.8, 0.2], [0.7, 0.3], [0.1, 0.9], [0.55, 0.45], [0.0, 1.0], [0.3, 0.7]])
    price_true = np.array([100, 100, 100, 400, 400, 50.0])
    price_pred = np.array([50, 200, 100, 200, 800, 50.0])
    r = analysis.multiview({"brand": prob}, {"brand": y}, product, price_pred, price_true, draws=10)
    assert r["image"]["brand_acc"] == pytest.approx(50)
    assert r["image"]["price_mdape"] == pytest.approx(50)  # errors 50%, 100%, 0, 50%, 100%, 0
    allv = r["product_all_views"]
    assert allv["n_products"] == 3
    assert allv["brand_acc"] == pytest.approx(200 / 3)  # A: mean (0.53, 0.47) right; B (0.28, 0.72) right; C wrong
    # geometric means: A (50*200*100)^(1/3) = 100, B (200*800)^(1/2) = 400, C 50: all exact
    assert allv["price_mdape"] == pytest.approx(0) and allv["price_within25"] == pytest.approx(100)
    assert [r["by_k"][k]["n_products"] for k in (1, 2, 3)] == [3, 2, 1]
    assert r["by_k"][3]["brand_acc"] == 100 and r["by_k"][3]["draw_std"]["brand_acc"] == 0  # all of A's views
    assert r["by_k"][1]["brand_acc"] == r["by_k"][1]["single_view_same_products"]["brand_acc"]
    # two of A's three views: only the pair of right views is right, while B is always right
    assert 50 <= r["by_k"][2]["brand_acc"] <= 100
    many = analysis.multiview({"brand": prob}, {"brand": y}, product, draws=400)["by_k"]
    assert many[1]["brand_acc"] == pytest.approx(100 * (2 / 3 + 1 / 2 + 0) / 3, abs=5)
    assert many[2]["brand_acc"] == pytest.approx(100 * (1 / 3 + 1) / 2, abs=5)
    with pytest.raises(ValueError):
        analysis.multiview({"brand": prob}, {"brand": np.array([0, 1, 0, 1, 1, 0])}, product)


# ----- per-class tables -------------------------------------------------------------------------------

def test_most_confused_and_per_class():
    cm = np.array([[5, 2, 2, 1], [0, 4, 0, 0], [1, 3, 6, 0], [0, 0, 0, 3]])
    confused = analysis.most_confused(cm, k=2)
    assert confused[0] == [(1, 0.2), (2, 0.2)]  # tie: lower index first
    assert confused[1] == []  # never confused
    assert confused[2] == [(1, 0.3), (0, 0.1)]
    y = np.repeat(np.arange(4), cm.sum(1))
    pred = np.concatenate([np.repeat(np.arange(4), row) for row in cm])
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=range(4), zero_division=0)
    stats = analysis.per_class(cm)
    for got, want in zip((stats["precision"], stats["accuracy"], stats["f1"], stats["support"]), (p, r, f, s)):
        np.testing.assert_allclose(got, want)


def test_per_class_table_aggregates_over_seeds():
    classes = {"brand": ["A", "B"]}
    runs = {f"r{i}": {"classes": classes, "test": {"brand": {"confusion": cm}}}
            for i, cm in enumerate(([[8, 2], [1, 9]], [[6, 4], [3, 7]]))}
    rows = analysis.per_class_table(runs)
    assert [r["class"] for r in rows] == ["B", "A"]  # B: 80% mean accuracy, A: 70%
    b = rows[0]
    assert b["accuracy"]["mean"] == pytest.approx(80) and b["accuracy"]["std"] == pytest.approx(10)  # ddof=0
    assert b["precision"] == pytest.approx(100 * np.mean([9 / 11, 7 / 11]))
    assert b["f1"] == pytest.approx(100 * np.mean([2 * (9 / 11) * 0.9 / (9 / 11 + 0.9),
                                                   2 * (7 / 11) * 0.7 / (7 / 11 + 0.7)]))
    assert b["mistaken_for"] == [{"class": "A", "share": pytest.approx(20)}]  # (1 + 3) / 20
    assert b["n_test"] == 10


# ----- run discovery and families ---------------------------------------------------------------------

def fake_split(acc, f1, mdape, within):
    return {"brand": {"accuracy": acc, "macro_f1": f1}, "season": {"accuracy": acc / 2, "macro_f1": f1 / 2},
            "price": {"mdape_pct": mdape, "within_25pct": within}}


def test_discover_groups_runs_into_families(tmp_path):
    def write(stem, seed):
        res = {"config": {"seed": seed}, "classes": {"brand": [], "season": []}, "regress": {"price": {}},
               "val": fake_split(0.5, 0.4, 30.0, 0.4), "test": fake_split(0.5 + seed / 100, 0.4, 30.0 + seed, 0.4)}
        (tmp_path / f"{stem}.json").write_text(json.dumps(res))
    for stem, seed in [("heads_clip_vitb16_seed2", 2), ("heads_clip_vitb16", 0), ("heads_clip_vitb16_seed1", 1),
                       ("heads_clip_vitb16_noinputs", 0), ("heads_clip_vitb16_seed1_noinputs", 1),
                       ("finetune_clip_vitb16_strong_category", 0),
                       ("finetune_clip_vitb16_strong_seed1_noinputs_category", 1),
                       ("finetune_clip_vitb16_strong", 0), ("heads_clip_vitb16_epochs100", 0),
                       ("finetune_clip_vitb16_strong_epochs6_seed2_category", 2),
                       ("clip_vitb16_strong_category", 0), ("explain_heads_clip_vitb16", 0)]:
        write(stem, seed)
    (tmp_path / "reference_points.json").write_text("{}")
    (tmp_path / "finetune_clip_vitb16_strong_seed2_category.json").write_text('{"config": ')  # being written
    fams = analysis.discover(tmp_path)
    assert list(fams) == ["frozen_image", "frozen_category", "finetuned_image", "finetuned_category"]
    assert list(fams["frozen_category"]) == ["heads_clip_vitb16", "heads_clip_vitb16_seed1", "heads_clip_vitb16_seed2"]
    assert list(fams["frozen_image"]) == ["heads_clip_vitb16_noinputs", "heads_clip_vitb16_seed1_noinputs"]
    assert list(fams["finetuned_category"]) == ["clip_vitb16_strong_category"]
    assert list(fams["finetuned_image"]) == ["clip_vitb16_strong_seed1_noinputs_category"]
    # training-run JSONs off the fixed recipe are reported, not silently dropped; other files are not runs
    assert analysis.unmatched_runs(tmp_path) == ["finetune_clip_vitb16_strong",
                                                 "finetune_clip_vitb16_strong_epochs6_seed2_category",
                                                 "heads_clip_vitb16_epochs100"]
    assert analysis.family_of("finetune_clip_vitb16_strong_seed2_category") == "finetuned_category"
    assert analysis.family_of("finetune_clip_vitb16_strong_epochs6_seed2_category") is None

    stats = analysis.family_stats(fams["frozen_category"])
    assert stats["brand_acc"]["mean"] == pytest.approx(51) and stats["brand_acc"]["n"] == 3
    assert stats["brand_acc"]["std"] == pytest.approx(np.std([50, 51, 52]))  # population std
    assert stats["season_acc"]["values"] == pytest.approx([25, 25.5, 26])
    assert stats["price_mdape"]["mean"] == pytest.approx(31)  # already in percent
    assert stats["price_within25"]["mean"] == pytest.approx(40)
    assert analysis.val_score(fams["frozen_category"]["heads_clip_vitb16"]) == pytest.approx(np.mean([0.4, 0.2, 0.4]))


def test_mean_std_and_aggregate():
    m = analysis.mean_std([1.0, 2.0, 3.0])
    assert m["mean"] == 2 and m["std"] == pytest.approx(np.sqrt(2 / 3)) and m["n"] == 3
    agg = analysis.aggregate([{"a": 1.0, "b": {"c": None}}, {"a": 3.0, "b": {"c": 2.0}}])
    assert agg["a"]["mean"] == 2 and agg["b"]["c"]["n"] == 1
    assert analysis.aggregate([None, None]) is None


# ----- bootstrap --------------------------------------------------------------------------------------

def test_bootstrap_draws_as_evaluation_group_bootstrap_ci():
    rng = np.random.default_rng(1)
    groups = rng.choice([f"g{k}" for k in range(40)], size=150)
    y = rng.integers(0, 4, 150)
    pred = np.where(rng.random(150) < 0.6, y, rng.integers(0, 4, 150))
    inverse, counts = analysis.bootstrap_counts(groups, n_boot=500, seed=3)
    assert counts.shape == (500, len(np.unique(groups))) and (counts.sum(1) == counts.shape[1]).all()
    draws = analysis.resample_metrics(inverse, counts, {"brand": np.eye(4)[pred]}, {"brand": y})
    want = evaluation.group_bootstrap_ci(pred == y, groups, n_boot=500, seed=3)  # what the result JSONs store
    np.testing.assert_allclose(analysis.ci95(draws["brand_acc"]), 100 * np.array(want), atol=1e-9)


def test_weighted_medians_match_np_median_of_the_resample():
    rng = np.random.default_rng(2)
    values = rng.lognormal(size=23)
    groups = rng.integers(0, 9, 23)
    inverse, counts = analysis.bootstrap_counts(groups, n_boot=50, seed=0)
    got = analysis.weighted_medians(values, inverse, counts)
    for b in range(50):  # odd and even resample sizes both occur
        np.testing.assert_allclose(got[b], np.median(np.repeat(values, counts[b, inverse])))
    assert analysis.weighted_medians(values, inverse, np.ones((1, counts.shape[1]), dtype=np.int32))[0] == \
        pytest.approx(np.median(values))


def test_resample_metrics_of_the_full_sample_match_the_evaluation_metrics():
    rng = np.random.default_rng(3)
    n, k = 120, 5  # class 4 never occurs and is never predicted: it counts 0 in macro-F1, as in the JSONs
    y = rng.integers(0, 4, n)
    prob = softmax(2.0 * np.eye(k)[y] + rng.normal(size=(n, k)) - 9 * np.eye(k)[4])
    true = rng.choice([100.0, 300.0, 900.0], n)
    pred = true * np.exp(rng.normal(0, 0.3, n))
    groups = np.arange(n) // 3
    inverse, _ = analysis.bootstrap_counts(groups, n_boot=1)
    got = analysis.resample_metrics(inverse, np.ones((1, groups.max() + 1), dtype=np.int32),
                                    {"season": prob}, {"season": y}, pred, true)
    cls = evaluation.classification_metrics(y, prob.argmax(1), k)
    price = evaluation.price_metrics(true, pred)
    assert got["season_acc"][0] == pytest.approx(100 * cls["accuracy"])
    assert got["season_f1"][0] == pytest.approx(100 * cls["macro_f1"])
    assert got["price_mdape"][0] == pytest.approx(price["mdape_pct"])
    assert got["price_within25"][0] == pytest.approx(100 * price["within_25pct"])


def test_bootstrap_analyses_pairs_the_families_on_the_same_resamples():
    rng = np.random.default_rng(4)
    n, k = 240, 3
    groups = (np.arange(n) // 2).astype(str)
    y = rng.integers(0, k, n)
    price = rng.choice([100.0, 400.0, 900.0], n)

    def scores(p_right):  # a fake exported run, in the common test order
        pred = np.where(rng.random(n) < p_right, y, (y + 1) % k)
        return {"prob": {"brand": np.eye(k)[pred], "season": np.eye(k)[pred[::-1]]}, "y": {"brand": y, "season": y[::-1]},
                "price_pred": price * np.exp(rng.normal(0, 0.3, n)), "price_true": price, "group": groups}

    test_data = {"ft0": scores(0.8), "ft1": scores(0.75), "fr0": scores(0.6)}
    families = {"frozen_category": {"fr0": {}}, "finetuned_category": {"ft0": {}, "ft1": {}},
                "frozen_image": {"fr_img": {"test": {"brand": {"accuracy": 0.5, "accuracy_ci95": [0.45, 0.55]},
                                                     "season": {"accuracy": 0.4}}}}}  # trained, not exported
    boot = load_script().bootstrap_analyses(test_data, families, n_boot=300, seed=5)
    inverse, counts = analysis.bootstrap_counts(groups, 300, 5)
    draws = {r: analysis.resample_metrics(inverse, counts, d["prob"], d["y"], d["price_pred"], d["price_true"])
             for r, d in test_data.items()}
    point = {r: analysis.resample_metrics(inverse, np.ones((1, counts.shape[1]), dtype=np.int32), d["prob"], d["y"],
                                          d["price_pred"], d["price_true"]) for r, d in test_data.items()}
    for r in test_data:  # per run: the point value and the interval of its own resamples
        assert boot["runs"][r]["source"] == "scores"
        assert boot["runs"][r]["price_mdape"]["value"] == pytest.approx(float(point[r]["price_mdape"][0]))
        np.testing.assert_allclose(boot["runs"][r]["brand_acc"]["ci95"], analysis.ci95(draws[r]["brand_acc"]))
    fr_img = boot["runs"]["fr_img"]  # the result JSON's own interval (the same resamples), where it has one
    assert fr_img["source"] == "result_json" and set(fr_img) == {"source", "brand_acc"}
    assert fr_img["brand_acc"]["value"] == pytest.approx(50) and fr_img["brand_acc"]["ci95"] == pytest.approx([45, 55])
    # family a minus family b on every resample (the family means of the same resampled test sets)
    d = boot["differences"]["finetuned_vs_frozen_category"]
    assert (d["a"], d["b"], d["runs_a"], d["runs_b"]) == ("finetuned_category", "frozen_category", ["ft0", "ft1"], ["fr0"])
    for m in ("brand_acc", "season_acc", "price_mdape", "brand_f1", "price_within25"):
        paired = (draws["ft0"][m] + draws["ft1"][m]) / 2 - draws["fr0"][m]
        np.testing.assert_allclose(d[m]["ci95"], analysis.ci95(paired))
        assert d[m]["diff"] == pytest.approx(float((point["ft0"][m][0] + point["ft1"][m][0]) / 2 - point["fr0"][m][0]))
    np.testing.assert_allclose(boot["families"]["finetuned_category"]["season_acc"]["ci95"],
                               analysis.ci95((draws["ft0"]["season_acc"] + draws["ft1"]["season_acc"]) / 2))
    assert set(boot["differences"]) == {"finetuned_vs_frozen_category"}  # the other pairs lack an exported family
    with pytest.raises(ValueError):  # runs scored on differently ordered test images cannot be paired
        load_script().bootstrap_analyses({**test_data, "fr0": {**test_data["fr0"], "group": groups[::-1]}}, families)


# ----- the asset script, end to end -------------------------------------------------------------------

BRANDS = ["Comme des Garcons", "Prada", "Undercover"]
SEASONS = ["FW2014", "FW2015", "SS2014", "SS2015", "SS2016"]


def synthetic_manifest(rng) -> pd.DataFrame:
    rows = []
    for p in range(90):  # every split gets every brand, season and category
        split, brand, season = ("train", "val", "test")[p % 3], BRANDS[(p // 3) % 3], SEASONS[(p // 3) % 5]
        price, category = float(rng.choice([150, 400, 900, 1500])), ("TOPS", "PANTS")[p % 2]
        for v in range(3 + (p // 3) % 3):  # 3 to 5 photos per product
            rows.append({"image_id": f"{p}_{v}", "path": f"images/{p}_{v}.jpg", "dataset": "fashiongen",
                         "brand": brand, "era": season[2:], "group_id": str(p), "split": split, "subline": brand,
                         "year": int(season[2:]), "season": season, "price": price, "category": category,
                         "product_id": str(p)})
    return pd.DataFrame(rows)


def synthetic_run(df, classes, rng, signal: float) -> tuple[dict, dict]:
    """Result JSON (as heads.py / finetune.py write it) and exported scores of a fake model."""
    arrays, metrics = {}, {}
    for s in ("val", "test"):
        part = df[df.split == s].reset_index(drop=True)
        arrays[f"{s}_image_id"] = part.image_id.to_numpy().astype(str)
        arrays[f"{s}_feat"] = rng.normal(size=(len(part), 4)).astype(np.float32)
        metrics[s] = {}
        for t, names in classes.items():
            y = part[t].map({c: i for i, c in enumerate(names)}).to_numpy()
            prob = softmax(signal * np.eye(len(names))[y] + rng.normal(size=(len(part), len(names))))
            prob = arrays[f"{s}_{t}_prob"] = prob.astype(np.float32)
            metrics[s][t] = evaluation.classification_metrics(y, prob.argmax(1), len(names), prob, part.group_id)
        pred = part.price.to_numpy() * np.exp(rng.normal(0, 0.3, len(part)))
        arrays[f"{s}_price_pred"] = pred.astype(np.float32)
        metrics[s]["price"] = evaluation.price_metrics(part.price.to_numpy(), pred.astype(np.float32))
    return metrics, arrays


@pytest.fixture()
def synthetic_outputs(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    df = synthetic_manifest(rng)
    for attr, sub in (("PROCESSED_DIR", "processed"), ("RESULTS_DIR", "results")):
        monkeypatch.setattr(paths, attr, tmp_path / sub)
    monkeypatch.setattr(analysis, "SCORES_DIR", tmp_path / "scores")
    for d in ("processed/fashiongen", "results/fashiongen", "scores/fashiongen"):
        (tmp_path / d).mkdir(parents=True)
    df.to_csv(tmp_path / "processed/fashiongen/manifest.csv", index=False)
    classes = {"brand": sorted(BRANDS), "season": sorted(SEASONS)}
    runs = {  # result JSON stem -> (seed, signal, exported)
        "heads_clip_vitb16": (0, 1.5, True), "heads_clip_vitb16_seed1": (1, 1.5, True),
        "heads_clip_vitb16_noinputs": (0, 1.2, True),
        "finetune_clip_vitb16_strong_category": (0, 3.0, True),
        "finetune_clip_vitb16_strong_seed1_category": (1, 3.0, False),  # trained, not exported yet
        "finetune_clip_vitb16_strong_noinputs_category": (0, 2.5, True),
    }
    for stem, (seed, signal, exported) in runs.items():
        metrics, arrays = synthetic_run(df, classes, rng, signal)
        fine = stem.startswith("finetune_")
        history = [{"epoch": e, "frozen_backbone": e == 1, "val_brand_acc": 0.4 + 0.1 * e,
                    "val_season_acc": 0.3 + 0.1 * e, "val_price_mdape_pct": 40 - 2 * e} for e in (1, 2, 3)]
        res = {"config": {"seed": seed, "frozen_backbone": not fine}, "classes": classes,
               "inputs": {} if "noinputs" in stem else {"category": ["PANTS", "TOPS"]},
               "regress": {"price": {"mean": 6.0, "std": 0.8}}, "best_epoch": 3,
               "history": history if fine else [], **metrics}
        (tmp_path / f"results/fashiongen/{stem}.json").write_text(json.dumps(res))
        if exported:
            run = stem.removeprefix("finetune_")
            np.savez(tmp_path / f"scores/fashiongen/{run}.npz",
                     meta=json.dumps({"run": run, "classes": classes}), **arrays)
    ref = {"manifest_fingerprint": "not-this-one",
           **{f"{t}/{k}": {"accuracy": 0.3, "macro_f1": 0.1} for t in classes
              for k in ("majority", "majority_given_category")},
           **{f"price/{k}": {"mdape_pct": 40.0, "within_25pct": 0.3}
              for k in ("global_median", "median_by_category", "median_by_true_brand_and_category")}}
    (tmp_path / "results/fashiongen/reference_points.json").write_text(json.dumps(ref))
    m = {"mdape_pct": 29.0, "within_25pct": 0.44}
    price = {"runs": {"frozen_clip": {"source_run": "heads_clip_vitb16", "label": "Frozen CLIP ViT-B/16",
                                      "knn_any_k5": {"test": m}, "knn_same_category_k5": {"test": m}},
                      "finetuned_clip": {"source_run": "clip_vitb16_strong_category", "label": "Fine-tuned CLIP",
                                         "knn_same_category": {"k": 10, "test": m},
                                         "fusion": {"weight": 0.5, "test": {**m, "mdape_pct": 27.0}}}},
             "best": {"run": "finetuned_clip", "method": "fusion"}}
    (tmp_path / "results/fashiongen/price_retrieval.json").write_text(json.dumps(price))
    return tmp_path


def load_script():
    spec = importlib.util.spec_from_file_location("make_final_assets", REPO / "scripts" / "make_final_assets.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_make_final_assets_end_to_end(synthetic_outputs):
    out = synthetic_outputs / "report"
    summary = load_script().build(out)
    tables = {p.name: p.read_text() for p in (out / "tables").glob("*.tex")}
    assert set(tables) == {"main.tex", "per_brand.tex", "per_brand_frozen.tex", "per_brand_finetuned.tex"}
    main = tables["main.tex"]
    labels = ["Most common overall", "Most common for category", "Frozen CLIP, image only", "Frozen CLIP + category",
              "Fine-tuned CLIP, image only", "Fine-tuned CLIP + category", "Price only, frozen CLIP features",
              "\\quad Nearest neighbours, any category ($k$=5) &", "\\quad Nearest neighbours, same category ($k$=5) &",
              "Price only, fine-tuned CLIP + category: its head and features",
              "\\quad Price head + same-category neighbours ($k$=10, $w$=0.5) & --- & --- & --- & --- & 27.0",
              "Median price of true brand + category"]
    positions = [main.index(label) for label in labels]
    assert positions == sorted(positions)  # rows in the required order
    assert "Fine-tuned CLIP + category (2)" in main  # seed counts differ between families, so rows show them
    assert "$w$ chosen on validation" in main
    assert "Gar\\c{c}ons" in tables["per_brand.tex"]
    # the +- convention is stated, with the test-set uncertainty next to it
    assert "population standard deviation (ddof\\,=\\,0, as in the midterm)" in main
    assert "training seeds in brackets (no $\\pm$ for a single seed)" in main
    assert "95\\% bootstrap interval over test products is about $\\pm$" in main
    assert "population standard deviation (ddof\\,=\\,0" in tables["per_brand_frozen.tex"]
    for tex in tables.values():  # no amsmath needed; scaled to the line width only if wider (needs graphicx then)
        assert "\\text{" not in tex and "\\ifdim\\wd0>\\linewidth" in tex and "\\resizebox{\\linewidth}{!}" in tex
    for name in ("confusion", "per_brand", "multiview", "calibration", "training_curves"):
        assert (out / "figures" / f"{name}.pdf").exists() and (out / "figures" / f"{name}.png").exists()

    saved = json.loads((out / "final_summary.json").read_text())  # a preview folder: the demo's file is untouched
    assert saved == summary and not (paths.RESULTS_DIR / "fashiongen" / "final_summary.json").exists()
    assert saved["families"]["finetuned_category"]["runs"] == ["clip_vitb16_strong_category",
                                                                "clip_vitb16_strong_seed1_category"]
    assert saved["selection"]["main_family"] == "finetuned_category"  # the stronger fake model wins on val
    assert saved["missing_scores"] == ["clip_vitb16_strong_seed1_category"]
    assert set(saved["calibration"]) == {"heads_clip_vitb16", "heads_clip_vitb16_seed1", "heads_clip_vitb16_noinputs",
                                         "clip_vitb16_strong_category", "clip_vitb16_strong_noinputs_category"}
    assert all(set(t) == {"brand", "season"} and all(v > 0 for v in t.values()) for t in saved["calibration"].values())
    assert saved["multiview"]["families"]["finetuned_category"]["runs"] == ["clip_vitb16_strong_category"]
    assert all(abs(v) < 1e-4 for d in saved["consistency"].values() for v in d.values())  # incl. the bootstrap CIs
    boot = saved["bootstrap"]
    assert set(boot["runs"]) == {r for f in saved["families"].values() for r in f["runs"]}
    assert boot["runs"]["clip_vitb16_strong_seed1_category"]["source"] == "result_json"  # not exported yet
    assert boot["families"]["finetuned_category"]["runs"] == ["clip_vitb16_strong_category"]
    assert set(boot["differences"]) == {"finetuned_vs_frozen_category", "finetuned_vs_frozen_image",
                                        "category_vs_image_frozen", "category_vs_image_finetuned"}
    for d in boot["differences"].values():
        for m in ("brand_acc", "season_acc", "price_mdape"):
            assert d[m]["diff"] == pytest.approx(boot["families"][d["a"]][m]["mean"] - boot["families"][d["b"]][m]["mean"])
            assert d[m]["ci95"][0] < d[m]["ci95"][1]
    assert saved["fingerprint"]["mismatched"] == {"reference_points.json": "not-this-one"}
    assert saved["figures"]["training_curves"] == ["clip_vitb16_strong_noinputs_category", "clip_vitb16_strong_category",
                                                   "clip_vitb16_strong_seed1_category"]
    assert saved["season"]["chronological_order"] == ["SS2014", "FW2014", "SS2015", "FW2015", "SS2016"]
    # both season-distance rules and both chance levels, per run and per family; at most two half-season steps
    # implies at most one year label apart, so the calendar rule is the stricter one
    assert {"errors_within_one_year", "errors_within_two_halves", "errors_within_one_year_if_uniform",
            "errors_within_two_halves_if_uniform", "errors_same_year"} <= set(saved["season"]["definitions"])
    for e in saved["season"]["families"].values():
        assert e["errors_within_two_halves"]["n"] == len(e["runs"])
        assert e["errors_within_two_halves"]["mean"] <= e["errors_within_one_year"]["mean"]
        assert e["errors_within_two_halves_if_uniform"]["mean"] < e["errors_within_one_year_if_uniform"]["mean"]

    # the figures show the main family aggregated over its seeds, like the tables: the confusion matrices of all
    # its result JSONs summed (as per_brand.tex), the reliability of all its exported runs pooled
    conf = saved["figures"]["confusion"]
    tuned = ["clip_vitb16_strong_category", "clip_vitb16_strong_seed1_category"]
    assert conf["family"] == "finetuned_category" and conf["runs"] == tuned and conf["n_seeds"] == 2
    results = paths.RESULTS_DIR / "fashiongen"
    cms = [json.loads((results / f"finetune_{r}.json").read_text())["test"]["brand"]["confusion"] for r in tuned]
    np.testing.assert_array_equal(conf["brand"], np.sum(cms, axis=0))
    assert conf["label"].startswith("Fine-tuned CLIP + category") and "2 training seeds pooled" in conf["label"]
    cal = saved["figures"]["calibration"]
    assert cal["family"] == "finetuned_category" and cal["runs"] == ["clip_vitb16_strong_category"]
    run_cal = saved["calibration_metrics"]["runs"]["clip_vitb16_strong_category"]
    for t in ("brand", "season"):
        assert cal["temperature"][t]["mean"] == pytest.approx(saved["calibration"]["clip_vitb16_strong_category"][t])
        assert cal["test_ece_after"][t]["mean"] == pytest.approx(run_cal[t]["test_ece_after"])
        assert sum(cal["reliability"][f"{t}_before"]["count"]) == summary["test"]["n_images"]


def test_figures_never_switch_to_another_family(synthetic_outputs):
    """The main family is chosen on validation from the result JSONs; when none of its runs is exported yet,
    the calibration figure is not drawn (an earlier build's file is removed) instead of showing another family."""
    (analysis.SCORES_DIR / "fashiongen" / "clip_vitb16_strong_category.npz").unlink()
    out = synthetic_outputs / "report"
    (out / "figures").mkdir(parents=True)
    for suffix in (".pdf", ".png"):
        (out / "figures" / f"calibration{suffix}").write_text("from an earlier build")
    summary = load_script().build(out)
    assert summary["selection"]["main_family"] == "finetuned_category"
    assert summary["figures"]["calibration"] is None
    assert not any((out / "figures" / f"calibration{s}").exists() for s in (".pdf", ".png"))
    assert any(w.startswith("calibration figure not drawn") for w in summary["warnings"])
    assert any(w.startswith("removed calibration.pdf, calibration.png") for w in summary["warnings"])
    assert summary["figures"]["confusion"]["family"] == "finetuned_category"  # from the result JSONs
    assert summary["figures"]["multiview"]["families"] == ["frozen_category"]  # labelled, and warned about
    assert any(w.startswith("multiview figure: the main family finetuned_category") for w in summary["warnings"])


def test_captions_for_one_and_several_seeds():
    script = load_script()
    row = {"class": "Prada", "accuracy": analysis.mean_std([60.0]), "precision": 50.0, "f1": 55.0,
           "mistaken_for": [{"class": "Undercover", "share": 10.0}], "n_test": 131}
    one = script.per_brand_table([row], "finetuned_category", 1, "tab:one")
    assert "fine-tuned CLIP + category model (\\%, one training seed)" in one
    assert "over seeds" not in one and "$\\pm$" not in one
    three = script.per_brand_table([{**row, "accuracy": analysis.mean_std([58.0, 60.0, 62.0])}], "frozen_category", 3,
                                   "tab:three")
    assert "3 training seeds" in three and "mean $\\pm$ population standard deviation (ddof\\,=\\,0" in three
    assert "60.0\\,{\\scriptsize$\\pm$1.6}" in three  # ddof = 0: sqrt(8/3); the sample std would be 2.0
    halfwidth = {"brand_acc": 3.07, "season_acc": 2.98, "price_mdape": 2.03}
    assert script.spread_note([1], halfwidth) == (
        "Model rows: one training seed each. A single run's 95\\% bootstrap interval over test products is about "
        "$\\pm$3.1 (brand accuracy), $\\pm$3.0 (season accuracy) and $\\pm$2.0 (MdAPE) points.")
    assert script.spread_note([3], {}) == ("Model rows: mean $\\pm$ population standard deviation (ddof\\,=\\,0, as in "
                                           "the midterm) over 3 training seeds.")
    mixed = script.spread_note([1, 3], halfwidth)
    assert "in brackets (no $\\pm$ for a single seed)" in mixed and "training-seed variation only" in mixed


def test_a_preview_build_never_replaces_the_demo_summary(synthetic_outputs, monkeypatch):
    script = load_script()
    demo = paths.RESULTS_DIR / "fashiongen" / "final_summary.json"  # the file the demo reads its temperatures from
    preview = synthetic_outputs / "preview"
    assert script.summary_target(script.DEFAULT_OUT_DIR) == demo
    assert script.summary_target(preview) == preview / "final_summary.json"
    assert script.summary_target(script.DEFAULT_OUT_DIR, preview / "s.json") == preview / "s.json"
    demo.write_text(json.dumps({"calibration": {"heads_clip_vitb16": {"brand": 0.5, "season": 0.5}}}))
    before = demo.read_text()
    monkeypatch.setattr("sys.argv", ["make_final_assets.py", "--out-dir", str(preview)])
    script.main()
    assert demo.read_text() == before
    saved = json.loads((preview / "final_summary.json").read_text())
    assert saved["calibration"]["heads_clip_vitb16"]["brand"] != 0.5
    assert (preview / "tables" / "main.tex").exists()
    monkeypatch.setattr("sys.argv", ["make_final_assets.py", "--out-dir", str(preview), "--summary", str(demo)])
    script.main()  # an explicit --summary is written, atomically: no temporary file is left next to it
    assert json.loads(demo.read_text()) == saved
    assert not [p.name for p in demo.parent.iterdir() if p.name.startswith(".final_summary.json.")]


def test_price_rows_and_partial_files(tmp_path):
    script = load_script()
    m5, m10 = {"mdape_pct": 28.5, "within_25pct": 0.45}, {"mdape_pct": 27.0, "within_25pct": 0.47}
    price = {"runs": {"heads_clip_vitb16": {"knn_any_k5": {"test": m5}, "knn_same_category_k5": {"test": m5},
                                            "knn_same_category": {"k": 5, "test": m5}}},
             "best": {"run": "heads_clip_vitb16", "method": "knn_same_category"}}
    family = {"heads_clip_vitb16": "frozen_category"}
    rows = script.price_rows(price, family)  # the best method is the k = 5 row already shown: no duplicate
    assert [r["key"] for r in rows] == ["knn_any_k5", "knn_same_category_k5"]
    assert rows[1]["cells"]["price_within25"]["mean"] == pytest.approx(45)
    price["runs"]["heads_clip_vitb16"]["knn_same_category"] = {"k": 10, "test": m10}
    rows = script.price_rows(price, family)
    assert rows[-1]["label"] == "Nearest neighbours, same category ($k$=10)" and rows[-1]["k"] == 10
    assert rows[-1]["embedding"] == "frozen CLIP"
    price["best"]["method"] = "head"  # the model rows already show the price head
    assert len(script.price_rows(price, family)) == 2
    # embeddings named on their own, pointing at the run their scores come from
    named = {"runs": {"frozen_clip": {**price["runs"]["heads_clip_vitb16"], "source_run": "heads_clip_vitb16",
                                      "label": "Frozen CLIP ViT-B/16"},
                      "other": {"label": "Some CLIP", "fusion": {"weight": 0.3, "test": m10}}},
             "best": {"run": "other", "method": "fusion"}}
    rows = script.price_rows(named, family)
    assert [r["key"] for r in rows] == ["knn_any_k5", "knn_same_category_k5", "best_fusion"]
    assert rows[0]["source_run"] == "heads_clip_vitb16" and rows[0]["embedding"] == "frozen CLIP"
    assert rows[-1]["label"].startswith("Price head + same-category neighbours (") and "$w$=0.3)" in rows[-1]["label"]
    assert rows[-1]["embedding"] == "Some CLIP"
    (tmp_path / "partial.json").write_text('{"runs": {')
    assert script.load_json(tmp_path / "partial.json") is None and script.load_json(tmp_path / "absent.json") is None


def test_make_final_assets_without_fine_tuned_runs(synthetic_outputs):
    for p in (paths.RESULTS_DIR / "fashiongen").glob("finetune_*.json"):
        p.unlink()
    (paths.RESULTS_DIR / "fashiongen" / "price_retrieval.json").unlink()
    results = paths.RESULTS_DIR / "fashiongen"  # a run off the fixed recipe: reported, not silently dropped
    (results / "heads_clip_vitb16_epochs100.json").write_text((results / "heads_clip_vitb16.json").read_text())
    out = synthetic_outputs / "report"
    summary = load_script().build(out)
    assert summary["unmatched_runs"] == ["heads_clip_vitb16_epochs100"]
    assert any(w.startswith("heads_clip_vitb16_epochs100.json matches no model family") for w in summary["warnings"])
    assert all("epochs100" not in r for f in summary["families"].values() for r in f["runs"])
    assert any(w.startswith("price_retrieval.json is missing or unreadable") for w in summary["warnings"])
    assert sorted(p.name for p in (out / "tables").glob("*.tex")) == ["main.tex", "per_brand.tex"]
    assert "Fine-tuned" not in (out / "tables" / "main.tex").read_text()
    assert not (out / "figures" / "training_curves.pdf").exists()
    assert summary["figures"]["training_curves"] is None
    assert summary["selection"]["main_family"] == "frozen_category"
