"""Zero-shot scoring, prompt ensembling and category mapping, on tiny synthetic data, a mocked text
encoder and a tiny randomly initialised CLIP (no download, CPU only)."""

import importlib.util
import json
import zlib
from pathlib import Path

import numpy as np
import pytest
import torch

from thriftfindr import zeroshot
from thriftfindr.models.backbones import BACKBONES, CLIP_MEAN, CLIP_STD, CLIPEncoder

FASHIONGEN_CATEGORIES = ["DRESSES", "JACKETS & COATS", "JEANS", "JUMPSUITS", "PANTS", "SHIRTS", "SHORTS", "SKIRTS",
                         "SUITS & BLAZERS", "SWEATERS", "TOPS"]
SEASONS = ["FW2014", "FW2015", "FW2016", "FW2017", "SS2014", "SS2015", "SS2016", "SS2017", "SS2018"]
BRANDS = ["Comme des Garcons", "Helmut Lang", "Prada"]


def fake_encoder(dim: int = 16, calls: list | None = None):
    """Deterministic pseudo-random (unnormalized) embedding per prompt string."""
    def encode(batch):
        if calls is not None:
            calls.append(list(batch))
        return np.stack([np.random.default_rng(zlib.crc32(p.encode())).normal(size=dim) * (1 + len(p) % 3)
                         for p in batch])
    return encode


def test_category_nouns_cover_every_fashiongen_category():
    assert sorted(zeroshot.CATEGORY_NOUNS) == FASHIONGEN_CATEGORIES
    assert zeroshot.category_noun("JACKETS & COATS") == "jacket or coat"
    assert zeroshot.category_noun("SUITS & BLAZERS") == "suit or blazer"
    assert zeroshot.category_noun("KNITWEAR") == "knitwear"  # unknown categories fall back to lower case
    assert all(n == n.lower() and "&" not in n for n in zeroshot.CATEGORY_NOUNS.values())


def test_class_slots():
    assert zeroshot.class_slots("brand", BRANDS)[0] == {"brand": "Comme des Garçons"}
    assert zeroshot.class_slots("brand", BRANDS)[2] == {"brand": "Prada"}
    slots = dict(zip(SEASONS, zeroshot.class_slots("season", SEASONS)))
    assert slots["SS2016"] == {"season": "spring/summer 2016", "code": "SS16"}
    assert slots["FW2014"] == {"season": "fall/winter 2014", "code": "FW14"}
    with pytest.raises(KeyError):
        zeroshot.class_slots("price", ["x"])


@pytest.mark.parametrize("task,names", [("brand", BRANDS), ("season", SEASONS)])
def test_every_prompt_set_tells_all_classes_apart(task, names):
    slots = zeroshot.class_slots(task, names)
    for name, templates in zeroshot.PROMPT_SETS[task].items():
        grid = zeroshot.prompts(templates, slots, FASHIONGEN_CATEGORIES)
        assert len(grid) == (len(FASHIONGEN_CATEGORIES) if zeroshot.uses_category(templates) else 1), name
        for per_cat in grid:
            assert len({tuple(per_cls) for per_cls in per_cat}) == len(names), name  # no two classes alike
            assert all("{" not in p for per_cls in per_cat for p in per_cls), name


def test_prompts_fill_category_and_class():
    grid = zeroshot.prompts(("a photo of a {category} by {brand}.", "{brand} clothing."),
                            zeroshot.class_slots("brand", ["Prada"]), ["JACKETS & COATS", "TOPS"])
    assert grid[0][0] == ["a photo of a jacket or coat by Prada.", "Prada clothing."]
    assert grid[1][0] == ["a photo of a top by Prada.", "Prada clothing."]


def test_ensemble_is_normalized_mean_of_normalized_prompt_embeddings():
    calls = []
    encode = fake_encoder(calls=calls)
    templates = ("a photo of a {category} by {brand}.", "{brand} clothing.", "a {brand} {category}.")
    slots = zeroshot.class_slots("brand", BRANDS)
    emb = zeroshot.ensemble_embeddings(encode, templates, slots, ["JEANS", "TOPS"])
    assert emb.shape == (2, 3, 16)
    np.testing.assert_allclose(np.linalg.norm(emb, axis=-1), 1.0, rtol=1e-5)
    per_prompt = zeroshot.normalize(encode(["a photo of a top by Helmut Lang.", "Helmut Lang clothing.",
                                            "a Helmut Lang top."]))
    np.testing.assert_allclose(emb[1, 1], zeroshot.normalize(per_prompt.mean(0)), rtol=1e-5, atol=1e-6)
    first = calls[0]
    assert len(first) == len(set(first)) == 2 * 3 * 2 + 3  # shared category-free prompts encoded once


def test_zero_shot_probs_score_each_image_against_its_own_category():
    e = np.eye(4, dtype=np.float32)
    class_emb = np.stack([e[[0, 1]], e[[1, 0]]])  # category 1 swaps the two classes
    img = np.stack([e[0], e[0]])
    p = zeroshot.zero_shot_probs(img, class_emb, np.array([0, 1]), logit_scale=100.0)
    np.testing.assert_allclose(p.sum(1), 1.0, rtol=1e-6)
    assert p.argmax(1).tolist() == [0, 1]
    shared = zeroshot.zero_shot_probs(img, class_emb[:1], np.array([0, 1]), logit_scale=100.0)
    assert shared.argmax(1).tolist() == [0, 0]  # one slice (no category in the prompts) serves every image
    assert np.isclose(p[0, 0], 1 / (1 + np.exp(-100.0)))  # softmax of logit_scale * cosine
    with pytest.raises(ValueError):  # a category missing from the vocabulary (NaN index) must not pass silently
        zeroshot.zero_shot_probs(img, class_emb, np.array([0.0, np.nan]), logit_scale=100.0)


def test_prior_correction_divides_out_the_mean_prediction():
    probs = np.array([[0.6, 0.4], [0.9, 0.1], [0.55, 0.45]])
    prior = probs.mean(0)
    out = zeroshot.prior_corrected(probs, prior)
    np.testing.assert_allclose(out.sum(1), 1.0)
    assert out.argmax(1).tolist() == [1, 0, 1]
    np.testing.assert_allclose(zeroshot.prior_corrected(probs, [0.5, 0.5]), probs)


def test_memoize_encodes_each_prompt_once():
    calls = []
    encode = zeroshot.memoize(fake_encoder(calls=calls))
    a = encode(["x", "y", "x"])
    b = encode(["y", "z"])
    assert calls == [["x", "y"], ["z"]]
    np.testing.assert_array_equal(a[1], b[0])


def test_per_class_and_season_breakdown():
    cm = [[8, 2, 0], [1, 3, 0], [0, 4, 0]]
    pc = zeroshot.per_class(cm, ["a", "b", "c"])
    assert pc["a"]["recall"] == 0.8 and pc["a"]["precision"] == 8 / 9 and pc["a"]["n"] == 10
    assert pc["a"]["confused_with"] == [["b", 0.2]]
    assert pc["c"]["recall"] == 0.0 and pc["c"]["f1"] == 0.0 and pc["c"]["confused_with"] == [["b", 1.0]]
    names = ["FW2014", "FW2016", "SS2014"]
    joint = np.array([[2, 1, 1], [0, 2, 0], [2, 0, 2]])  # rows true, columns predicted
    br = zeroshot.season_breakdown(joint, names)
    assert np.isclose(br["year_accuracy"], (2 + 1 + 2 + 2 + 2) / 10)
    assert np.isclose(br["half_accuracy"], (2 + 1 + 2 + 2) / 10)
    assert np.isclose(br["errors_within_one_year"], 3 / 4)  # only FW2014 -> FW2016 is 2 years off


def _split(images, labels):
    img = zeroshot.normalize(np.asarray(images, dtype=np.float32))
    return {"img": img, "y": np.asarray(labels), "category": np.zeros(len(labels), dtype=int),
            "groups": np.arange(len(labels))}


def test_prompt_set_is_chosen_on_val_never_on_test(monkeypatch):
    e = np.eye(6)
    vectors = {"Alpha v": e[0], "Beta v": e[1], "Alpha t": e[2], "Beta t": e[3]}
    encode = lambda batch: np.stack([vectors.get(p, e[4] + 0.1 * len(p) * e[5]) for p in batch])  # noqa: E731
    monkeypatch.setitem(zeroshot.PROMPT_SETS, "brand", {"val_winner": ("{brand} v",), "test_winner": ("{brand} t",),
                                                        "with_category": ("{brand} {category}",)})
    # val images look like the "v" prompts (and a bit like the wrong "t" prompt), test images the other way round
    val = _split([e[0] + 0.5 * e[3], e[1] + 0.5 * e[2]] * 3, [0, 1] * 3)
    test = _split([e[2] + 0.5 * e[1], e[3] + 0.5 * e[0]] * 3, [0, 1] * 3)
    out = zeroshot.evaluate_task("brand", ["Alpha", "Beta"], encode, 100.0, {"val": val, "test": test}, ["TOPS"])
    sets = out["prompt_sets"]
    assert sets["val_winner"]["val"]["accuracy"] == 1.0 and sets["test_winner"]["test"]["accuracy"] == 1.0
    assert out["selected"] == {"image_only": "val_winner", "category": "with_category"}
    assert sets["val_winner"]["test"]["accuracy"] == 0.0  # the selected set's honest test score
    assert set(out["per_class"]) == set(out["prior_corrected"]) == {"image_only", "category"}
    assert len(out["prior_corrected"]["image_only"]["val_prior"]) == 2


def test_zero_shot_recovers_classes_from_noisy_text_aligned_images():
    rng = np.random.default_rng(0)
    encode = fake_encoder(dim=32)
    slots = zeroshot.class_slots("season", SEASONS)
    emb = zeroshot.ensemble_embeddings(encode, zeroshot.PROMPT_SETS["season"]["image_ensemble"], slots, ["TOPS"])
    y = rng.integers(0, len(SEASONS), size=200)
    img = zeroshot.normalize(emb[0, y] + 0.05 * rng.normal(size=(200, 32)))
    p = zeroshot.zero_shot_probs(img, emb, np.zeros(200, dtype=int), 100.0)
    assert (p.argmax(1) == y).mean() > 0.95


@pytest.fixture(scope="module")
def tiny_clip(tmp_path_factory):
    """A randomly initialised CLIP saved like a Hugging Face checkpoint (vision + text towers)."""
    from transformers import CLIPConfig, CLIPModel

    torch.manual_seed(0)
    cfg = CLIPConfig(projection_dim=8,
                     text_config=dict(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                                      num_attention_heads=2, max_position_embeddings=12, eos_token_id=2),
                     vision_config=dict(hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                                        num_attention_heads=2, image_size=32, patch_size=8))
    path = tmp_path_factory.mktemp("tiny_clip")
    CLIPModel(cfg).eval().save_pretrained(path)
    return path


def test_cached_pooler_features_plus_projection_equal_get_image_features(tiny_clip):
    from transformers import CLIPModel

    model = CLIPModel.from_pretrained(tiny_clip).eval()
    vision = CLIPEncoder(str(tiny_clip)).eval()  # the encoder whose pooler output features.extract caches
    x = torch.randn(3, 3, 32, 32)
    assert zeroshot.projection_gap(vision, model, x) < 1e-5
    bias = next(p for n, p in vision.model.named_parameters() if n.endswith("post_layernorm.bias"))
    with torch.no_grad():
        bias.add_(0.5)  # a different encoder must not pass
    assert zeroshot.projection_gap(vision, model, x) > 1e-3
    feats = np.random.default_rng(0).normal(size=(5, 16)).astype(np.float32)
    W = model.visual_projection.weight.detach().numpy()
    out = zeroshot.image_embeddings(feats, W)
    np.testing.assert_allclose(out, zeroshot.normalize(feats @ W.T), rtol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1.0, rtol=1e-5)


def _stub_tokenizer(batch, padding, truncation, return_tensors, max_length):
    """Stand-in for the CLIP BPE tokenizer, for the tiny CLIP's 64-token vocabulary."""
    ids = [[1] + [3 + ord(c) % 50 for c in text][: max_length - 2] + [63] for text in batch]
    width = max(map(len, ids))
    return {"input_ids": torch.tensor([i + [63] * (width - len(i)) for i in ids]),
            "attention_mask": torch.tensor([[1] * len(i) + [0] * (width - len(i)) for i in ids])}


def test_encode_text_returns_normalized_projected_rows(tiny_clip):
    from transformers import CLIPModel

    model = CLIPModel.from_pretrained(tiny_clip).eval()
    emb = zeroshot.encode_text(model, _stub_tokenizer, ["a dress", "a top", "a dress"], batch_size=2)
    assert emb.shape == (3, 8)
    np.testing.assert_allclose(np.linalg.norm(emb, axis=1), 1.0, rtol=1e-5)
    np.testing.assert_allclose(emb[0], emb[2], atol=1e-5)  # same prompt, same embedding across batches
    assert not np.allclose(emb[0], emb[1])


def test_sample_k_shot_takes_k_distinct_groups_per_class():
    y = np.array([0] * 10 + [1] * 4)
    groups = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6])
    idx = zeroshot.sample_k_shot(y, groups, 3, np.random.default_rng(0))
    assert (y[idx] == 0).sum() == 3 and (y[idx] == 1).sum() == 2  # class 1 has only 2 groups
    assert len(set(groups[idx])) == len(idx)


@pytest.mark.filterwarnings("ignore:y_pred contains classes not in y_true")  # the toy test split has no Prada
def test_evaluate_backbone_maps_manifest_labels_and_categories_to_indices(tiny_clip, monkeypatch):
    from transformers import CLIPModel

    model = CLIPModel.from_pretrained(tiny_clip).eval()
    monkeypatch.setattr(zeroshot, "load_clip", lambda model_id, vision=False: (model, _stub_tokenizer))
    monkeypatch.setattr(zeroshot, "hub_revision", lambda model_id: None)
    seen, real = {}, zeroshot.evaluate_task

    def spy(task, names, encode, logit_scale, data, categories):
        seen[task] = data
        return real(task, names, encode, logit_scale, data, categories)

    monkeypatch.setattr(zeroshot, "evaluate_task", spy)
    df = _toy_manifest()
    rng = np.random.default_rng(0)
    feats = {s: rng.normal(size=((df.split == s).sum(), 16)).astype(np.float32) for s in ("val", "test")}
    categories = ["JEANS", "TOPS"]
    out = zeroshot.evaluate_backbone("clip_vitb16", df, feats, classes={"brand": BRANDS4, "season": SEASONS4},
                                     categories=categories)
    test = df[df.split == "test"].reset_index(drop=True)
    np.testing.assert_array_equal(seen["brand"]["test"]["y"], [BRANDS4.index(b) for b in test.brand])
    np.testing.assert_array_equal(seen["season"]["test"]["y"], [SEASONS4.index(s) for s in test.season])
    np.testing.assert_array_equal(seen["season"]["test"]["category"], [categories.index(c) for c in test.category])
    np.testing.assert_array_equal(seen["brand"]["test"]["groups"], test.group_id)
    W = model.visual_projection.weight.detach().numpy()
    np.testing.assert_allclose(seen["brand"]["test"]["img"], zeroshot.normalize(feats["test"] @ W.T), rtol=1e-5)
    assert out["features"] == "encoded in memory" and out["embed_dim"] == 8 and out["categories"] == categories
    assert out["model"]["label"] == "CLIP ViT-B/16" and not out["model"]["fashion_finetuned"]
    assert out["brand"]["prompt_sets"]["category_ensemble"]["test"]["n"] == len(test)
    assert set(out["season"]["season_breakdown"]) == {"image_only", "category"}


def test_trained_readouts_read_finetune_jsons_in_finetune_py_format(tmp_path):
    classes = {"brand": BRANDS, "season": SEASONS}
    _finetune_json(tmp_path / "finetune_clip_vitb16_strong_category.json", classes, 0.6, {"category": ["TOPS"]})
    _finetune_json(tmp_path / "finetune_clip_vitb16_strong_seed1_category.json", classes, 0.7, {"category": ["TOPS"]})
    _finetune_json(tmp_path / "finetune_clip_vitb16_strong_noinputs_category.json", classes, 0.5, {})
    out = zeroshot.trained_readouts(classes, tmp_path)
    assert set(out) == {"finetune_clip_vitb16_strong_category", "finetune_clip_vitb16_strong_noinputs_category"}
    r = out["finetune_clip_vitb16_strong_category"]
    assert r["runs"] == ["finetune_clip_vitb16_strong_category", "finetune_clip_vitb16_strong_seed1_category"]
    assert not r["frozen_backbone"] and r["uses_category"] and np.isclose(r["brand"]["accuracy"]["mean"], 0.65)
    assert np.isclose(r["season"]["balanced_accuracy"]["mean"], 0.60)
    image_only = out["finetune_clip_vitb16_strong_noinputs_category"]
    assert not image_only["frozen_backbone"] and not image_only["uses_category"]


def test_trained_readouts_skip_runs_trained_on_edited_photos(tmp_path):
    """The garment-only run of the occlusion study is trained and tested on edited photos: not a readout of the
    model the zero-shot table compares against, although its stem has no seed to tell it apart."""
    classes = {"brand": BRANDS, "season": SEASONS}
    _finetune_json(tmp_path / "finetune_clip_vitb16_strong_category.json", classes, 0.6, {"category": ["TOPS"]})
    _finetune_json(tmp_path / "finetune_clip_vitb16_strong_garmentonly_category.json", classes, 0.3,
                   {"category": ["TOPS"]}, input_condition="garment_only")
    out = zeroshot.trained_readouts(classes, tmp_path)
    assert set(out) == {"finetune_clip_vitb16_strong_category"}
    assert out["finetune_clip_vitb16_strong_category"]["runs"] == ["finetune_clip_vitb16_strong_category"]


def test_sample_k_shot_draws_products_uniformly_however_many_photos_they_have():
    y = np.zeros(39, dtype=int)
    groups = np.array([0] * 20 + list(range(1, 20)))  # one product with 20 photos, 19 with one each
    rng = np.random.default_rng(0)
    picks = np.array([zeroshot.sample_k_shot(y, groups, 1, rng)[0] for _ in range(4000)])
    big = picks < 20
    assert abs(big.mean() - 1 / 20) < 0.02  # drawing images instead of products would give 20/39
    assert len(set(picks[big])) > 10  # then a random photo of the drawn product


def test_few_shot_probe_on_separable_blobs():
    rng = np.random.default_rng(0)
    centers = rng.normal(size=(3, 8)) * 5
    X, y = {}, {}
    for s, n in (("train", 60), ("val", 30), ("test", 30)):
        y[s] = np.arange(n) % 3
        X[s] = centers[y[s]] + rng.normal(size=(n, 8))
    out = zeroshot.few_shot(X, y, np.arange(60), np.arange(30), 3, ks=(1, 4), draws=2)
    assert set(out) == {"1", "4"} and out["4"]["n_train"] == 12
    assert out["4"]["accuracy"]["mean"] > 0.9 and len(out["4"]["accuracy"]["values"]) == 2
    # C is chosen on the labelled val split per draw; fixed_C refits the same draws with C = 1 (no val labels)
    assert len(out["4"]["C"]) == 2 and set(out["4"]["C"]) <= set(zeroshot.baselines.PROBE_CS)
    fixed = out["4"]["fixed_C"]
    assert fixed["C"] == 1.0 and len(fixed["accuracy"]["values"]) == 2 and fixed["accuracy"]["mean"] > 0.9
    again = zeroshot.few_shot(X, y, np.arange(60), np.arange(30), 3, ks=(1, 4), draws=2)
    assert again["4"]["accuracy"]["values"] == out["4"]["accuracy"]["values"]  # seeded draws


def test_fixed_c_sentence_reports_what_choosing_C_on_val_adds(tmp_path):
    script = _load_script()
    results = _table_results(tmp_path)  # val-chosen mean accuracy 0.20, fixed C 0.19, for every k and task
    sentence = script.fixed_c_sentence(results)
    assert sentence == ("Fixing the probes' $C$ at 1 instead, which needs no val labels, changes their mean "
                        "accuracy by at most 1.0 points (every $k$, both tasks).")
    caption = script.caption_text(results)
    assert sentence in caption and "$C$ chosen by macro-F1 on the labelled val images" in caption
    assert script.fixed_c_sentence({**results, "few_shot": {}}) == ""


def _run_json(path: Path, classes: dict, acc: float, inputs: dict, frozen: bool = True) -> None:
    test = {t: {"accuracy": acc, "macro_f1": acc - 0.1, "top3_accuracy": acc + 0.1,
                "confusion": (np.eye(len(names), dtype=int) * 10 + 1).tolist()} for t, names in classes.items()}
    path.write_text(json.dumps({"config": {"backbone": "clip_vitb16", "frozen_backbone": frozen, "seed": 0},
                                "classes": classes, "inputs": inputs, "test": test}))


def test_trained_readouts_average_seeds_and_skip_other_tasks(tmp_path):
    classes = {"brand": BRANDS, "season": SEASONS}
    _run_json(tmp_path / "heads_clip_vitb16.json", classes, 0.5, {"category": ["TOPS"]})
    _run_json(tmp_path / "heads_clip_vitb16_seed1.json", classes, 0.6, {"category": ["TOPS"]})
    _run_json(tmp_path / "heads_clip_vitb16_noinputs.json", classes, 0.4, {})
    _run_json(tmp_path / "finetune_clip_vitb16_strong.json", {"brand": BRANDS, "era": ["2014"]}, 0.9, {}, frozen=False)
    out = zeroshot.trained_readouts(classes, tmp_path)
    assert set(out) == {"heads_clip_vitb16", "heads_clip_vitb16_noinputs"}
    r = out["heads_clip_vitb16"]
    assert r["runs"] == ["heads_clip_vitb16", "heads_clip_vitb16_seed1"] and r["uses_category"]
    assert np.isclose(r["brand"]["accuracy"]["mean"], 0.55)
    assert np.isclose(r["brand"]["accuracy"]["std"], np.std([0.5, 0.6], ddof=1))
    assert out["heads_clip_vitb16_noinputs"]["brand"]["accuracy"]["std"] is None
    assert np.isclose(r["brand"]["recall"]["Prada"], 11 / 13)
    assert set(r["season"]["season_breakdown"]) == {"year_accuracy", "half_accuracy", "errors_within_one_year"}


BRANDS4 = BRANDS + ["Raf Simons"]  # 4 classes, so top-3 is reported
SEASONS4 = ["FW2016", "FW2017", "SS2016", "SS2017"]
# (category, brand index in BRANDS4, season) per row; every row is its own product. Train brands are 5/3/2/1 overall
# (CdG, Helmut Lang, Prada, Raf Simons), 3/1/1 Helmut Lang/CdG/Prada for TOPS and 4/1/1 CdG/Prada/Raf for JEANS,
# so the per-category rankings need the overall tie-break. Train halves: SS for TOPS, FW for JEANS and overall;
# train years: 2016 everywhere.
TOY_ROWS = {
    "train": [("TOPS", 1, "SS2016"), ("TOPS", 1, "SS2016"), ("TOPS", 1, "FW2016"), ("TOPS", 2, "SS2017"),
              ("TOPS", 0, "FW2017"), ("JEANS", 0, "FW2016"), ("JEANS", 0, "FW2016"), ("JEANS", 0, "FW2016"),
              ("JEANS", 0, "FW2017"), ("JEANS", 2, "SS2016"), ("JEANS", 3, "FW2017")],
    "val": [("TOPS", 0, "FW2016"), ("JEANS", 1, "SS2017")],
    "test": [("TOPS", 1, "SS2017"), ("TOPS", 3, "SS2016"), ("JEANS", 0, "FW2016"), ("JEANS", 3, "FW2017"),
             ("JEANS", 1, "SS2016")],
}


def _toy_manifest():
    import pandas as pd

    return pd.DataFrame([{"split": s, "category": c, "brand": BRANDS4[b], "season": season, "group_id": f"{s}{i}"}
                         for s, rows in TOY_ROWS.items() for i, (c, b, season) in enumerate(rows)])


def _load_script():
    script_path = Path(__file__).parents[1] / "scripts" / "zero_shot.py"
    spec = importlib.util.spec_from_file_location("zero_shot_script", script_path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


def _finetune_json(path: Path, classes: dict, acc: float, inputs: dict, **config) -> None:
    """A fine-tuned run's results JSON as finetune.py writes it: config = asdict(FinetuneConfig), which has no
    frozen_backbone field (config: further FinetuneConfig fields)."""
    from dataclasses import asdict

    from thriftfindr.finetune import FinetuneConfig

    test = {t: {"accuracy": acc, "macro_f1": acc - 0.1, "balanced_accuracy": acc - 0.05, "top3_accuracy": acc + 0.1,
                "confusion": (np.eye(len(names), dtype=int) * 10 + 1).tolist()} for t, names in classes.items()}
    cfg = FinetuneConfig(dataset="fashiongen", backbone="clip_vitb16", tag="category", ignore_inputs=not inputs, **config)
    path.write_text(json.dumps({"config": asdict(cfg), "classes": classes, "inputs": inputs, "test": test}))


def _table_results(tmp_path, backbones=("clip_vitb16", "laion_vitb32", "fashionclip_vitb32")) -> dict:
    """A results dict like scripts/zero_shot.py's, from toy data: no-image baselines on _toy_manifest(),
    zero-shot scores of random prompts on 4-class blobs (one copy per backbone), few-shot entries, and
    label-trained readouts of a heads JSON and a fine-tuned JSON in finetune.py's format."""
    e = np.eye(8)
    rng = np.random.default_rng(0)
    labels = np.arange(24) % 4
    data = {s: _split(e[labels] + 0.3 * rng.normal(size=(24, 8)), labels) for s in ("val", "test")}
    vectors = {}
    encode = lambda batch: np.stack([vectors.setdefault(p, rng.normal(size=8)) for p in batch])  # noqa: E731
    classes = {"brand": BRANDS4, "season": SEASONS4}
    zs = {t: zeroshot.evaluate_task(t, names, encode, 100.0, data, ["TOPS"]) for t, names in classes.items()}
    _run_json(tmp_path / "heads_clip_vitb16.json", classes, 0.5, {"category": ["TOPS"]})
    _finetune_json(tmp_path / "finetune_clip_vitb16_strong_category.json", classes, 0.7, {"category": ["TOPS"]})
    entry = {"accuracy": {"mean": 0.2}, "macro_f1": {"mean": 0.1}, "top3_accuracy": {"mean": 0.5},
             "fixed_C": {"C": 1.0, "accuracy": {"mean": 0.19}, "macro_f1": {"mean": 0.1}}}
    fs = {t: {k: entry for k in ("1", "4", "16")} for t in zeroshot.TASKS}
    df = _toy_manifest()
    return {"classes": classes, "n_train_labels": 13542, "n_val_labels": 2709,
            "reference_points": {"brand/majority": {"accuracy": 0.2, "macro_f1": 1 / 12}},  # F1 1/3 for CdG only
            "no_image": zeroshot.no_image_baselines(df, classes),
            "season_no_image": zeroshot.season_no_image(df, SEASONS4),
            "zero_shot": {b: zs for b in backbones}, "few_shot": {"clip_vitb16": fs}, "few_shot_draws": 5,
            "trained_readouts": zeroshot.trained_readouts(classes, tmp_path)}


def test_report_table_renders_from_results(tmp_path):
    script = _load_script()
    results = _table_results(tmp_path)
    out = script.table(results)
    assert out.count("{") == out.count("}") and out.count("\\begin{table*}") == out.count("\\end{table*}") == 2
    assert "CLIP ViT-B/16 + category" in out and "Gar\\c{c}ons" in out and "13,542" in out and "2,709" in out
    assert "frozen + linear heads + category (1 seed)" in out and "spring/summer from fall/winter" in out
    assert "CLIP ViT-B/16 fine-tuned + category (1 seed)" in out  # the real finetune JSON format is read as fine-tuned
    assert "LAION CLIP ViT-B/32 + category" in out and "ZS LAION" in out
    assert "FashionCLIP ViT-B/32$^\\ddagger$ + category" in out
    assert script.reference_mismatches(results) == []
    main = out.split("\\end{table*}")[0]
    rows = [line for line in main.splitlines()
            if line.endswith("\\\\") and not line.startswith(("\\midrule", "\\multi", "&"))]
    assert rows and all(line.count("&") == script.NCOLS - 1 for line in rows)
    no_image = [line for line in rows if line.startswith(tuple(label for _, label in script.NO_IMAGE_ROWS))]
    assert len(no_image) == 3 and not any("---" in line for line in no_image)  # top-3 shown, not hidden
    assert no_image[0].startswith("Most common classes in train & 20.0 & 8.3 & 60.0 & ")
    assert no_image[2].startswith("Uniform random guess (expected) & 25.0 & 20.9 & 75.0 & 25.0 & 24.4 & 75.0")
    assert "against the strongest no-image row" in out


def test_fashionclip_is_never_listed_as_label_free_zero_shot(tmp_path):
    script = _load_script()
    assert [b for b, m in zeroshot.MODELS.items() if m["fashion_finetuned"]] == ["fashionclip_vitb32"]
    out = script.table(_table_results(tmp_path))
    main, per_brand = out.split("\\end{table*}")[:2]
    lines = main.splitlines()
    zs_head = next(i for i, x in enumerate(lines) if script.ZERO_SHOT_HEADING in x)
    fc_head = next(i for i, x in enumerate(lines) if script.FASHION_HEADING in x)
    next_head = next(i for i, x in enumerate(lines) if i > fc_head and "\\multicolumn{7}" in x)
    label_free = lines[zs_head + 1:fc_head]
    assert len(label_free) == 6 and not any("FashionCLIP" in x for x in label_free)  # CLIP + LAION, 3 rows each
    assert all(x.startswith("FashionCLIP ViT-B/32$^\\ddagger$") for x in lines[fc_head + 1:next_head])
    assert "Farfetch" in script.FASHION_HEADING and "Not label-free" in script.FASHION_HEADING
    caption = main.split("\\caption{")[1]
    assert "starts from the LAION CLIP ViT-B/32 weights" in caption and "not label-free zero-shot" in caption
    claims = [caption.index(f"{who} rows, against the strongest no-image row")
              for who in ("Label-free zero-shot", "FashionCLIP")]
    assert claims[0] < claims[1]  # FashionCLIP's comparison with the no-image rows is stated apart
    assert "``ZS'' FashionCLIP" in per_brand and "so it is not label-free" in per_brand
    without = script.table(_table_results(tmp_path, backbones=("clip_vitb16",)))
    assert "FashionCLIP" not in without and "ddagger" not in without and "Not label-free" not in without


def test_headings_say_the_prompt_sets_and_probe_C_are_chosen_on_labelled_val(tmp_path):
    script = _load_script()
    out = script.table(_table_results(tmp_path))
    assert "no Fashion-Gen labels" not in out and "\\emph{" + script.ZERO_SHOT_HEADING + "}" in out
    assert "prompt set chosen on the labelled val split" in script.ZERO_SHOT_HEADING
    caption = out.split("\\caption{")[1]
    assert ("Zero-shot and FashionCLIP rows fit nothing on Fashion-Gen labels, but each row's prompt set is the best "
            "of 2 (image only) or 3 (+ category) candidates by macro-F1 on the 2,709 labelled val images") in caption
    alone = script.caption_text(_table_results(tmp_path, backbones=("clip_vitb16",)))
    assert "Zero-shot rows fit nothing on Fashion-Gen labels, but each row's prompt set" in alone
    assert "no Fashion-Gen label is used" not in zeroshot.__doc__
    assert "labelled val split does choose" in zeroshot.__doc__
    assert "$k$-shot linear probe on frozen CLIP ViT-B/16 ($C$ chosen on labelled val)" in out


def test_confound_sentence_names_what_each_comparison_measures(tmp_path):
    script = _load_script()
    zs = _table_results(tmp_path)["zero_shot"]  # the same scores for every model: every gap is 0
    both = script.confound_sentence(zs)
    assert "confounds these with the fashion fine-tuning" in both and "only FashionCLIP minus LAION" in both
    assert "architecture" in both and "pretraining data" in both
    assert "image only: +0.0 / +0.0; + category: +0.0 / +0.0" in both
    only_fc = script.confound_sentence({b: zs[b] for b in ("clip_vitb16", "fashionclip_vitb32")})
    assert "confounds the three" in only_fc and "minus" not in only_fc
    assert script.confound_sentence({b: zs[b] for b in ("clip_vitb16", "laion_vitb32")}).startswith("LAION CLIP")
    assert script.confound_sentence({"clip_vitb16": zs["clip_vitb16"]}) == ""
    assert script.confound_sentence(zs) in script.caption_text(_table_results(tmp_path))


def test_no_image_baselines_rank_classes_by_train_frequency():
    from sklearn.metrics import f1_score

    ni = zeroshot.no_image_baselines(_toy_manifest(), {"brand": BRANDS4})["brand"]
    # test rows (category, brand): (TOPS, HL), (TOPS, Raf), (JEANS, CdG), (JEANS, Raf), (JEANS, HL)
    assert ni["majority"]["top3_classes"] == ["Comme des Garcons", "Helmut Lang", "Prada"]
    assert np.isclose(ni["majority"]["accuracy"], 1 / 5) and np.isclose(ni["majority"]["top3_accuracy"], 3 / 5)
    by_cat = ni["majority_given_category"]
    assert by_cat["top3_classes"] == {"TOPS": ["Helmut Lang", "Comme des Garcons", "Prada"],  # ties: overall order
                                      "JEANS": ["Comme des Garcons", "Prada", "Raf Simons"]}
    assert np.isclose(by_cat["accuracy"], 2 / 5) and np.isclose(by_cat["top3_accuracy"], 3 / 5)
    assert np.isclose(by_cat["balanced_accuracy"], (1 + 0.5 + 0) / 3)  # CdG 1/1, HL 1/2, Raf 0/2 (no Prada in test)
    u = ni["uniform"]
    assert (u["accuracy"], u["balanced_accuracy"], u["top3_accuracy"]) == (0.25, 0.25, 0.75)
    # macro-F1 of the expected confusion matrix = the large-sample limit of uniform guessing's macro-F1
    rng = np.random.default_rng(0)
    y = np.tile([1, 3, 0, 3, 1], 4000)
    guess = rng.integers(0, 4, len(y))
    assert abs(u["macro_f1"] - f1_score(y, guess, average="macro", labels=range(4), zero_division=0)) < 0.01


def test_season_no_image_guesses_know_as_much_as_the_model():
    sn = zeroshot.season_no_image(_toy_manifest(), SEASONS4)
    # test seasons: SS2017 (TOPS), SS2016 (TOPS), FW2016, FW2017, SS2016 (JEANS)
    assert sn["majority"]["half"] == "FW" and np.isclose(sn["majority"]["half_accuracy"], 2 / 5)
    assert sn["majority"]["year"] == "2016" and np.isclose(sn["majority"]["year_accuracy"], 3 / 5)
    cat = sn["majority_given_category"]
    assert cat["half_by_category"] == {"JEANS": "FW", "TOPS": "SS"} and np.isclose(cat["half_accuracy"], 4 / 5)
    assert np.isclose(cat["year_accuracy"], 3 / 5)
    assert set(sn["prior_guess"]) == {"year_accuracy", "half_accuracy", "errors_within_one_year"}


def test_season_sentence_compares_with_guesses_that_know_the_category(tmp_path):
    script = _load_script()
    results = _table_results(tmp_path)
    br = results["zero_shot"]["clip_vitb16"]["season"]["season_breakdown"]  # every model has the same scores here
    half = f"{script.pct(br['image_only']['half_accuracy'])} / {script.pct(br['category']['half_accuracy'])}\\%"
    year = f"{script.pct(br['image_only']['year_accuracy'])} / {script.pct(br['category']['year_accuracy'])}\\%"
    text = script.season_sentence(results)
    assert text.startswith(f"Zero-shot, image only / + category, tells spring/summer from fall/winter for {half} of "
                           f"test images (CLIP ViT-B/16) and {half} (LAION CLIP ViT-B/32), and gets the year for "
                           f"{year} and {year}.")
    assert "FashionCLIP" not in text  # label-free models only
    assert "most common half and year of the image's category in train gets 80.0\\% and 60.0\\%" in text
    assert "overall most common ones (FW, 2016) get 40.0\\% and 60.0\\%" in text
    assert text in script.caption_text(results)
    only_fc = {**results, "zero_shot": {"fashionclip_vitb32": results["zero_shot"]["fashionclip_vitb32"]}}
    assert script.season_sentence(only_fc) == ""  # quoted for a label-free model only


def test_versus_no_image_states_wins_and_losses_per_metric():
    script = _load_script()
    ref = {"accuracy": 0.30, "macro_f1": 0.09, "balanced_accuracy": 0.13, "top3_accuracy": 0.66}
    no_image = {t: {"majority": ref, "majority_given_category": {**ref, "top3_accuracy": 0.60},
                    "uniform": {"accuracy": 0.11, "macro_f1": 0.10, "balanced_accuracy": 0.11, "top3_accuracy": 0.33}}
                for t in zeroshot.TASKS}
    a = {"accuracy": 0.25, "macro_f1": 0.20, "balanced_accuracy": 0.26, "top3_accuracy": 0.53}
    b = {"accuracy": 0.31, "macro_f1": 0.19, "balanced_accuracy": 0.12, "top3_accuracy": 0.50}
    text = script.versus_no_image("Rows", [("a", a, a), ("b", b, a)], no_image)
    assert text.startswith("Rows, against the strongest no-image row: every one is better on brand macro-F1")
    assert "brand macro-F1, season accuracy" not in text  # season accuracy: neither row beats 30.0
    assert "(worst row: 19.0 vs 10.0" in text  # the uniform row's F1 is the strongest no-image F1
    assert ("some are better on brand accuracy and brand balanced accuracy (best row: 31.0 vs 30.0 and 26.0 vs "
            "13.0)") in text
    assert "none is better on brand top-3, season accuracy or season top-3 (best row: 53.0 vs 66.0" in text
    assert script.versus_no_image("Rows", [], no_image) == ""


def test_checkpoint_resumes_finished_stages_only_for_the_same_key(tmp_path):
    script = _load_script()
    path, calls = tmp_path / "zero_shot.json.partial", []

    def compute(value):
        calls.append(value)
        return {"value": value}

    first = script.Checkpoint(path, {"code": "a"})
    assert first.stage("zero_shot/clip_vitb16", lambda: compute(1)) == {"value": 1} and path.exists()
    resumed = script.Checkpoint(path, {"code": "a"})  # e.g. after the process was killed
    assert resumed.stage("zero_shot/clip_vitb16", lambda: compute(2)) == {"value": 1}
    assert resumed.stage("few_shot/clip_vitb16", lambda: compute(3)) == {"value": 3} and calls == [1, 3]
    assert script.Checkpoint(path, {"code": "b"}).parts == {}  # other code or settings: start over
    assert script.Checkpoint(path, {"code": "a"}, fresh=True).parts == {}
    path.write_text('{"key": {"code": "a"}, "parts": {"zero_')  # cut off mid-write
    assert script.Checkpoint(path, {"code": "a"}).parts == {}
    resumed.done()
    assert not path.exists() and not list(tmp_path.glob("*.tmp"))
    assert len(script.code_version()) == 40


def test_fashionclip_backbone_spec():
    spec = BACKBONES["fashionclip_vitb32"]
    assert spec.source == "patrickjohncyh/fashion-clip" and spec.feat_dim == 768
    assert (spec.resize, spec.crop, spec.interpolation) == (224, 224, "bicubic")
    assert spec.mean == CLIP_MEAN and spec.std == CLIP_STD
    # every zero-shot model has a spec: a feature-extraction backbone, or a zero-shot-only local one
    assert set(zeroshot.ZERO_SHOT_BACKBONES) <= set(BACKBONES) | set(zeroshot.LOCAL_SPECS)
    assert not set(zeroshot.LOCAL_SPECS) & set(BACKBONES)
    assert all(zeroshot.backbone_spec(b).name == b for b in zeroshot.ZERO_SHOT_BACKBONES)
    # FashionCLIP 2.0's base model is preprocessed exactly like it, so their gap is the Farfetch fine-tuning
    base = zeroshot.backbone_spec(zeroshot.MODELS["fashionclip_vitb32"]["base_model"])
    assert base.source == "laion/CLIP-ViT-B-32-laion2B-s34B-b79K"
    fields = ("feat_dim", "resize", "crop", "mean", "std", "interpolation")
    assert [getattr(base, f) for f in fields] == [getattr(spec, f) for f in fields]


def test_hub_revision_reads_the_cached_snapshot_commit(tmp_path, monkeypatch):
    import huggingface_hub.constants

    ref = tmp_path / "models--org--model" / "refs"
    ref.mkdir(parents=True)
    (ref / "main").write_text("abc123\n")
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(tmp_path))
    assert zeroshot.hub_revision("org/model") == "abc123"
    assert zeroshot.hub_revision("org/missing") is None
