"""Tests for thriftfindr.inference and scripts/eval_real.py on a tiny synthetic catalog. A parameter-free
pooling encoder stands in for CLIP, so nothing is downloaded and everything runs on the CPU in seconds."""

from __future__ import annotations

import html
import importlib.util
import json
import warnings
import sys
import types

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image, ImageFilter
from torch import nn

import thriftfindr
from thriftfindr import finetune, inference, paths, price
from thriftfindr.data.transforms import eval_transform
from thriftfindr.finetune import MultiTaskModel
from thriftfindr.models.backbones import BACKBONES

BRANDS = ["Helmut Lang", "Prada", "Raf Simons"]
SEASONS = ["FW2016", "SS2016", "SS2017"]
CATEGORIES = ["PANTS", "TOPS"]
N_TRAIN = 10  # images 0-9 train, 10-11 val; two photos per product


class PoolEncoder(nn.Module):
    """Stand-in for CLIP ViT-B/16: the 16 x 16 average-pooled channels, 3 * 256 = 768 numbers."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return nn.functional.adaptive_avg_pool2d(x, 16).flatten(1)


def pattern(seed: int, size: int = 256) -> Image.Image:
    """Blocky random colour pattern: sharp edges, and a different embedding per seed."""
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, size=(8, 8, 3), dtype=np.uint8)).resize((size, size), Image.NEAREST)


def product(i: int) -> int:
    return i // 2


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Manifest, images, a frozen-heads checkpoint and its exported scores, all under tmp_path."""
    out = tmp_path / "outputs"
    monkeypatch.setattr(paths, "PROCESSED_DIR", tmp_path / "data" / "processed")
    monkeypatch.setattr(paths, "RESULTS_DIR", out / "results")
    monkeypatch.setattr(paths, "CHECKPOINTS_DIR", out / "checkpoints")
    monkeypatch.setattr(paths, "OUTPUTS_DIR", out)  # price.scores_file
    monkeypatch.setattr(finetune, "load_encoder", lambda name: PoolEncoder())
    root = paths.dataset_dir("fashiongen")
    (root / "images").mkdir(parents=True)
    for d in ("results", "checkpoints", "scores"):
        (out / d / "fashiongen").mkdir(parents=True)

    rows = []
    for i in range(N_TRAIN + 2):
        pattern(i).save(root / "images" / f"{i}_1.png")
        p = product(i)
        rows.append({"image_id": f"{i}_1", "path": f"images/{i}_1.png", "dataset": "fashiongen",
                     "brand": BRANDS[p % 3], "era": SEASONS[p % 3][2:], "group_id": str(p),
                     "split": "train" if i < N_TRAIN else "val", "season": SEASONS[p % 3],
                     "price": 100.0 * (p + 1), "category": CATEGORIES[p % 2], "name": f"item {p}", "product_id": p})
    df = pd.DataFrame(rows)
    df.to_csv(root / "manifest.csv", index=False)

    torch.manual_seed(0)
    model = MultiTaskModel("clip_vitb16", {"brand": 3, "season": 3}, ("price",), {"category": 2}, encoder=nn.Identity())
    for p in model.parameters():
        nn.init.normal_(p, std=0.05)
    stats = {"price": {"mean": 5.5, "std": 0.8}}
    torch.save({"config": {"dataset": "fashiongen", "backbone": "clip_vitb16", "frozen_backbone": True},
                "classes": {"brand": BRANDS, "season": SEASONS}, "inputs": {"category": CATEGORIES},
                "regress": stats, "state_dict": model.state_dict()},
               out / "checkpoints" / "fashiongen" / "heads_clip_vitb16.pt")

    train = df[df.split == "train"]
    tf = eval_transform(BACKBONES["clip_vitb16"])
    with torch.no_grad():
        feat = PoolEncoder()(torch.stack([tf(Image.open(root / p).convert("RGB")) for p in train.path]))
        cond = model.condition(feat, {"category": torch.as_tensor([CATEGORIES.index(c) for c in train.category])})
    meta = {"run": "heads_clip_vitb16", "dataset": "fashiongen", "backbone": "clip_vitb16",
            "classes": {"brand": BRANDS, "season": SEASONS}, "inputs": {"category": CATEGORIES}, "regress": stats}
    np.savez(price.scores_file("heads_clip_vitb16"), meta=json.dumps(meta),
             train_image_id=train.image_id.to_numpy().astype(str), train_feat=feat.numpy(),
             train_cond_feat=cond.numpy())
    return {"df": df, "feat": feat.numpy(), "cond": cond.numpy(), "out": out}


def test_predict_schema(world):
    finder = inference.ThriftFindr(device="cpu")
    assert finder.run == "heads_clip_vitb16" and finder.categories == CATEGORIES
    res = finder.predict([pattern(0)], "pants", top_k=2, n_comparables=2)
    assert set(res) == {"category", "brand", "season", "year", "price", "comparables", "ocr", "final", "warnings",
                        "quality", "model"}
    assert res["category"] == {"name": "PANTS", "source": "given", "top": []}
    for task in ("brand", "season", "year"):
        probs = [d["prob"] for d in res[task]]
        assert len(probs) == 2 and probs == sorted(probs, reverse=True) and all(0 <= p <= 1 for p in probs)
    assert {d["name"] for d in res["year"]} <= {"2016", "2017"}
    p = res["price"]
    assert set(p) == {"head", "knn", "estimate", "low", "high", "comparables_brand", "subline", "image_only"}
    assert p["comparables_brand"] is None and p["subline"] is None  # no label read: comparables of the whole category
    assert p["image_only"] == {k: p[k] for k in ("knn", "estimate", "low", "high")}
    assert p["low"] <= p["estimate"] <= p["high"] and p["low"] < p["high"]
    assert min(p["head"], p["knn"]) <= p["estimate"] <= max(p["head"], p["knn"])
    assert p["estimate"] == pytest.approx(np.sqrt(p["head"] * p["knn"]))  # default weight 0.5 in log space
    comps = res["comparables"]
    assert len(comps) == 2
    assert all(c["category"] == "PANTS" and int(c["image_id"].split("_")[0]) < N_TRAIN for c in comps)  # TRAIN only
    assert len({world["df"].set_index("image_id").product_id[c["image_id"]] for c in comps}) == 2  # distinct products
    assert comps[0]["image_id"] == "0_1" and comps[0]["similarity"] == pytest.approx(1.0, abs=1e-5)
    assert set(comps[0]) == {"image_id", "path", "brand", "season", "category", "price", "name", "similarity"}
    assert res["ocr"] is None and res["final"]["brand_source"] == "image"
    assert res["final"]["brand"] == res["brand"][0]["name"] and res["final"]["price"] == p["estimate"]
    assert res["model"]["run"] == "heads_clip_vitb16"
    assert {"blur", "brightness", "min_side", "photos"} <= set(res["quality"])
    with pytest.raises(ValueError):
        finder.predict([pattern(0)], "HATS")
    with pytest.raises(ValueError):
        finder.predict([], "PANTS")


def test_multiview_average(world):
    finder = inference.ThriftFindr(device="cpu")
    a, b = pattern(20), pattern(21)
    ra, rb, rab = (finder.predict(v, "TOPS", top_k=3) for v in ([a], [b], [a, b]))
    for task in ("brand", "season", "year"):
        single = [{d["name"]: d["prob"] for d in r[task]} for r in (ra, rb)]
        both = {d["name"]: d["prob"] for d in rab[task]}
        for name, prob in both.items():
            assert prob == pytest.approx((single[0][name] + single[1][name]) / 2, abs=1e-6)
    assert rab["price"]["head"] == pytest.approx(np.sqrt(ra["price"]["head"] * rb["price"]["head"]), rel=1e-5)


def test_year_marginalization():
    years = inference.year_probs([0.1, 0.2, 0.3, 0.4], ["FW2016", "SS2016", "SS2017", "FW2014"])
    assert years == pytest.approx({"2016": 0.3, "2017": 0.3, "2014": 0.4})
    assert [d["name"] for d in inference.top(years, 2)] == ["2014", "2016"]


def blocks(seed: int, size=(256, 256), lo: int = 150, hi: int = 256, grid: int = 32) -> Image.Image:
    """A sharp block pattern with grey levels in [lo, hi): by default about as bright as a catalog photo on
    white (mean ~200). The blocks have the same size whatever the aspect ratio."""
    w, h = size
    gw, gh = (grid, round(grid * h / w)) if w <= h else (round(grid * w / h), grid)
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(lo, hi, size=(gh, gw, 3), dtype=np.uint8)).resize(size, Image.NEAREST)


def test_blur_metric_and_photo_warnings():
    sharp = pattern(1)
    blurred = sharp.filter(ImageFilter.GaussianBlur(2))
    q_sharp, q_blur = inference.photo_quality(sharp), inference.photo_quality(blurred)
    assert q_blur["blur"] < inference.BLUR_THRESHOLD < q_sharp["blur"]
    assert inference.photo_quality(Image.new("RGB", (300, 300), (128, 128, 128)))["blur"] == 0
    # measured at 256 px whatever the resolution: an upscaled copy scores about the same
    big = inference.photo_quality(sharp.resize((1024, 1024), Image.NEAREST))["blur"]
    assert big == pytest.approx(q_sharp["blur"], rel=0.1)
    _, notes = inference.check_photos([blurred, Image.new("RGB", (100, 300), (20, 20, 20))])
    text = " ".join(notes)
    for word in ("blurry", "dark", "100 x 300", "centre square"):
        assert word in text
    assert inference.check_photos([blocks(1)])[1] == []
    # Standard phone photos (3:4, 4:3, 9:16, 16:9) are not flagged: the centre square the model sees and the share
    # of the photo it keeps are reported instead (the app shows them). Only photos over 2:1 are flagged.
    for size in ((3024, 4032), (4032, 3024), (1080, 1920), (1920, 1080)):
        summary, notes = inference.check_photos([blocks(2, size)])
        q = summary["photos"][0]
        assert notes == [] and q["flags"] == [], size
        assert q["crop"] == list(inference.centre_square(*size)) and q["kept"] == pytest.approx(min(size) / max(size))
    summary, notes = inference.check_photos([blocks(3, (2000, 600))])
    assert summary["photos"][0]["flags"] == ["cropped"] and "long and narrow" in notes[0]
    # The dark threshold is the model's: frozen features (x0.6 of the median training photo) or fine-tuned with
    # the strong augmentation, whose brightness jitter already dims photos to x0.6 (x0.4).
    dim = blocks(4, lo=40, hi=180)
    assert inference.DARK_THRESHOLD_AUGMENTED < inference.photo_quality(dim)["brightness"] < inference.DARK_THRESHOLD
    assert inference.check_photos([dim])[0]["photos"][0]["flags"] == ["dark"]
    assert inference.check_photos([dim], dark=inference.DARK_THRESHOLD_AUGMENTED)[1] == []
    assert inference.dark_threshold({"frozen_backbone": True}) == inference.DARK_THRESHOLD
    assert inference.dark_threshold({"frozen_backbone": None, "aug": "strong"}) == inference.DARK_THRESHOLD_AUGMENTED
    assert inference.dark_threshold({"aug": "light"}) == inference.DARK_THRESHOLD
    # Label photos get no flags: OCR reads them at up to 1600 px, where the 256-px garment thresholds mean nothing.
    summary, notes = inference.check_photos([blocks(1)], [blurred])
    assert notes == [] and [(q["kind"], q["flags"]) for q in summary["photos"]] == [("garment", []), ("label", [])]
    assert summary["blur"] == pytest.approx(inference.photo_quality(blocks(1))["blur"])  # garment photos only


def test_transparent_png_on_white(tmp_path):
    """A background-removed cut-out goes on white, like Fashion-Gen's studio background, not on black."""
    cut = blocks(5).convert("RGBA")
    alpha = Image.new("L", cut.size, 0)
    alpha.paste(255, (64, 64, 192, 192))  # an opaque garment in the middle, transparent around it
    cut.putalpha(alpha)
    cut.save(tmp_path / "cutout.png")
    img = inference.open_image(tmp_path / "cutout.png")
    assert img.mode == "RGB" and img.getpixel((5, 5)) == (255, 255, 255)
    assert img.getpixel((128, 128)) == blocks(5).getpixel((128, 128))
    assert not {"dark", "blurry"} & set(inference.check_photos([img])[0]["photos"][0]["flags"])
    pal = Image.new("P", (32, 32), 0)  # a palette PNG whose index 0 is transparent
    pal.putpalette([0, 0, 0, 200, 30, 30] + [0] * 762)
    pal.paste(1, (8, 8, 24, 24))
    pal.save(tmp_path / "pal.png", transparency=0)
    img = inference.open_image(tmp_path / "pal.png")
    assert img.getpixel((0, 0)) == (255, 255, 255) and img.getpixel((16, 16)) == (200, 30, 30)
    assert inference.open_image(blocks(6)).getpixel((0, 0)) == blocks(6).getpixel((0, 0))  # opaque: unchanged


def test_ocr_missing_falls_back_to_image(world, monkeypatch):
    monkeypatch.delattr(thriftfindr, "label_reader", raising=False)
    monkeypatch.setitem(sys.modules, "thriftfindr.label_reader", None)  # import fails as if the file were missing
    finder = inference.ThriftFindr(device="cpu")
    res = finder.predict([pattern(3)], "TOPS", label_images=[pattern(4)])
    assert res["ocr"] is None and res["final"]["brand_source"] == "image"
    assert res["final"]["brand"] == res["brand"][0]["name"]
    assert any("Label reading unavailable" in w for w in res["warnings"])
    off = inference.ThriftFindr(device="cpu", ocr=False).predict([pattern(3)], "TOPS", label_images=[pattern(4)])
    assert off["ocr"] is None and any("turned off" in w for w in off["warnings"])


def _date(season=None, year=None, confidence=0.9, era_class=None, hint="Prada") -> dict:
    """A datecodes.DateEvidence as label_reader returns it (to_dict)."""
    return {"brand_hint": hint, "season": season, "year": year,
            "year_range": [year, year] if year else [2015, 2027], "candidates": [season] if season else [],
            "era_class": era_class, "evidence": ["2016"], "confidence": confidence, "line": None, "note": ""}


@pytest.fixture
def fake_reader(monkeypatch):
    """A label_reader stand-in: it reads state["brand"] (default Prada) with state["date"] (a _date()) and fuse()
    picks that brand; state["calls"] records what predict() passed in."""
    state = {"calls": {}, "brand": "Prada", "date": None}

    def read_label(images, brands=None, reader=None, gpu=False):
        state["calls"]["read"] = (len(images), brands, gpu)
        d, b = state["date"], state["brand"]
        return {"text": [b.upper(), "MILANO"], "brand": b, "brand_score": 1.0,
                "brand_candidates": {b: 1.0, "Raf Simons": 0.2, "Helmut Lang": 0.1}, "date": d,
                "era": d and (d["season"] or d["era_class"]),
                "evidence": f"brand: {b} (score 1.00) from '{b.upper()}'; date: 2016"}

    def fuse(image_probs, ocr_result, threshold=0.8):
        state["calls"]["fuse"] = image_probs
        return state["brand"], "ocr", f"OCR read {state['brand']} (1.00)"

    fake = types.ModuleType("thriftfindr.label_reader")
    fake.read_label, fake.fuse = read_label, fuse
    monkeypatch.setitem(sys.modules, "thriftfindr.label_reader", fake)
    monkeypatch.setattr(thriftfindr, "label_reader", fake, raising=False)
    return state


def test_label_brand_narrows_price_comparables(world, fake_reader):
    # Train PANTS products: 0 Helmut Lang $100, 2 Raf Simons $300, 4 Prada $500 (photos 8, 9).
    (world["out"] / "results" / "fashiongen" / "label_aware.json").write_text(json.dumps(
        {"runs": {"heads_clip_vitb16": {"brand_known": {"k": 2, "weight": 0.0, "interval_k": 2, "scale": 1.0}}}}))
    finder = inference.ThriftFindr(device="cpu")
    res = finder.predict([pattern(0)], "PANTS", label_images=[pattern(6)], n_comparables=3)
    p = res["price"]
    assert res["final"]["brand"] == "Prada" and p["comparables_brand"] == "Prada"
    assert p["knn"] == pytest.approx(500.0) and p["estimate"] == pytest.approx(500.0)  # weight 0: comparables only
    assert {(c["brand"], c["category"]) for c in res["comparables"]} == {("Prada", "PANTS")}
    assert p["image_only"]["knn"] != pytest.approx(500.0)  # before the label: the nearest pants of any house
    # A brand with no train item in the category: back to the whole category, with the usual settings.
    fake_reader["brand"] = "Raf Simons"
    res = finder.predict([pattern(0)], "TOPS", label_images=[pattern(6)])
    assert res["price"]["comparables_brand"] is None
    assert res["price"]["estimate"] == pytest.approx(res["price"]["image_only"]["estimate"])
    # Without label_aware.json a read brand leaves the price alone.
    (world["out"] / "results" / "fashiongen" / "label_aware.json").unlink()
    fake_reader["brand"] = "Prada"
    res = inference.ThriftFindr(device="cpu").predict([pattern(0)], "PANTS", label_images=[pattern(6)])
    assert res["price"]["comparables_brand"] is None


def test_label_photo_alone(world, fake_reader):
    # Train products: PANTS 0 Helmut Lang $100, 2 Raf Simons $300, 4 Prada $500; TOPS 1 Prada $200, 3 Helmut Lang $400.
    sys.modules["thriftfindr.label_reader"].read_garment_type = lambda images, categories=None, gpu=False: (
        {"category": "PANTS", "word": "брюки", "matched": "брюки", "score": 1.0, "text": ["БРЮКИ"]})
    finder = inference.ThriftFindr(device="cpu")
    res = finder.predict([], None, label_images=[pattern(6)], n_comparables=3)
    assert res["category"]["name"] == "PANTS" and res["category"]["source"] == "label"
    f, p = res["final"], res["price"]
    assert (f["brand"], f["brand_source"]) == ("Prada", "ocr") and res["season"] == [] and res["year"] == []
    assert p["head"] is None and p["comparables_brand"] == "Prada" and p["n_products"] == 1
    assert p["estimate"] == pytest.approx(500.0) and f["price"] == p["estimate"]
    assert [(c["brand"], c["category"]) for c in res["comparables"]] == [("Prada", "PANTS")]
    # A type the user gives wins over the label's; Prada TOPS: product 1 at $200.
    res = finder.predict([], "TOPS", label_images=[pattern(6)])
    assert (res["category"]["source"], res["price"]["estimate"]) == ("given", pytest.approx(200.0))
    # No type on the label and none given: no price, and a note saying so.
    sys.modules["thriftfindr.label_reader"].read_garment_type = lambda images, categories=None, gpu=False: None
    res = finder.predict([], "auto", label_images=[pattern(6)])
    assert res["category"]["name"] is None and res["price"]["estimate"] is None
    assert any("garment type" in w for w in res["warnings"])
    with pytest.raises(ValueError):
        finder.predict([], "PANTS")  # no photo at all


def test_garment_type_from_the_photo(world, monkeypatch):
    from thriftfindr.models import backbones

    monkeypatch.setattr(paths, "FEATURES_DIR", world["out"] / "features")
    monkeypatch.setattr(backbones, "load_encoder", lambda name: PoolEncoder())
    # Zero-shot part without downloading CLIP: identity projection, one random text embedding per category.
    monkeypatch.setattr(inference, "_zero_shot_parts", lambda classes: (
        np.random.default_rng(1).normal(size=(8, 768)),
        inference._normalize(np.random.default_rng(0).normal(size=(len(classes), 8)))))
    df = world["df"]
    root = paths.dataset_dir("fashiongen")
    tf = eval_transform(BACKBONES["clip_vitb16"])
    with torch.no_grad():
        feats = PoolEncoder()(torch.stack([tf(Image.open(root / p).convert("RGB")) for p in df.path])).numpy()
    (world["out"] / "features" / "fashiongen").mkdir(parents=True)
    np.savez(world["out"] / "features" / "fashiongen" / "clip_vitb16.npz", features=feats,
             image_id=df.image_id.to_numpy())
    finder = inference.ThriftFindr(device="cpu")
    res = finder.predict([pattern(0)], None, top_k=2)
    assert res["category"]["source"] == "image" and res["category"]["name"] in CATEGORIES
    assert [d["name"] for d in res["category"]["top"]][0] == res["category"]["name"]
    assert sum(d["prob"] for d in res["category"]["top"]) == pytest.approx(1.0)
    assert all(c["category"] == res["category"]["name"] for c in res["comparables"])
    assert finder.predict([pattern(0)], "auto")["category"]["source"] == "image"
    assert (world["out"] / "results" / "fashiongen" / "garment_type_probe.npz").exists()  # cached for next time


def test_ocr_fusion_and_label_date(world, fake_reader):
    finder = inference.ThriftFindr(device="cpu")
    label = lambda: finder.predict([pattern(5)], "PANTS", label_images=[pattern(6)])  # noqa: E731

    fake_reader["date"] = _date(year=2016)  # a confident year: it sets the year, the season is the likeliest of 2016
    res = finder.predict([pattern(5)], "PANTS", label_images=[pattern(6), pattern(7)])
    assert fake_reader["calls"]["read"] == (2, BRANDS, False)
    image_p = fake_reader["calls"]["fuse"]
    assert set(image_p) == set(BRANDS) and sum(image_p.values()) == pytest.approx(1.0)
    f = res["final"]
    assert (f["brand"], f["brand_source"], f["brand_note"], f["year"], f["year_source"]) == \
        ("Prada", "ocr", "OCR read Prada (1.00)", 2016, "ocr")
    season_p = {d["name"]: d["prob"] for d in finder.predict([pattern(5)], "PANTS", top_k=3)["season"]}
    assert f["season"] == max(("FW2016", "SS2016"), key=season_p.get) and f["season_source"] == "image+ocr"
    assert res["ocr"]["brand"] == "Prada" and not any("Low confidence" in w for w in res["warnings"])

    fake_reader["date"] = _date(season="SS2016", year=2016)  # the label's own season
    f = label()["final"]
    assert (f["season"], f["season_source"], f["year"], f["year_source"]) == ("SS2016", "ocr", 2016, "ocr")

    # A confident label season outside the model's nine: it is the final season, consistent with the year.
    fake_reader["date"] = _date(season="FW2009", year=2009)
    res = label()
    f = res["final"]
    assert (f["season"], f["season_source"], f["year"], f["year_source"], f["era"]) == \
        ("FW2009", "ocr", 2009, "ocr", "FW2009")
    assert any("FW2009, a season the image model doesn't know" in w for w in res["warnings"])

    fake_reader["date"] = _date(year=2009)  # a year only, and no season of that year known: season unknown
    res = label()
    f = res["final"]
    assert (f["season"], f["season_source"], f["year"], f["year_source"]) == (None, None, 2009, "ocr")
    assert any("2009, a year the image model doesn't know" in w for w in res["warnings"])

    fake_reader["date"] = _date(confidence=0.3, era_class="2015-")  # a weak range: shown as the era, the year stays
    f = label()["final"]
    assert (f["season_source"], f["year_source"], f["era"]) == ("image", "image", "2015-")
    assert f["date_note"].startswith("too uncertain")


def test_label_date_needs_the_brands_house(world, fake_reader):
    """A date code is decoded with one house's system (brand_hint): it dates the garment only if that is the final
    brand's house. Comme des Garcons and Junya Watanabe share one system."""
    fits = inference.date_fits_brand
    assert fits({"brand_hint": "Comme des Garcons"}, "Comme des Garcons") and fits({"brand_hint": "Prada"}, "Prada")
    assert fits({"brand_hint": "Comme des Garcons"}, "Junya Watanabe")
    assert fits({"brand_hint": "Junya Watanabe"}, "Comme des Garcons")
    assert not fits({"brand_hint": "Maison Margiela"}, "Prada") and not fits({"brand_hint": None}, "Prada")
    assert not fits({"brand_hint": "Prada"}, None) and not fits(None, "Prada")
    finder = inference.ThriftFindr(device="cpu")
    image = finder.predict([pattern(5)], "PANTS")
    fake_reader["date"] = _date(season="FW2012", year=2012, hint="Comme des Garcons")  # a CDG care-tag code
    res = finder.predict([pattern(5)], "PANTS", label_images=[pattern(6)])  # ... on a garment read as Prada
    f = res["final"]
    assert (f["brand"], f["season"], f["season_source"], f["year"], f["year_source"], f["era"]) == \
        ("Prada", image["final"]["season"], "image", image["final"]["year"], "image", None)
    assert f["date_note"] == "a Comme des Garcons date code (FW2012) but the brand is Prada: not used"
    assert any("If the garment is Comme des Garcons, the label dates it to FW2012" in w for w in res["warnings"])
    fake_reader["brand"] = "Junya Watanabe"  # the same code on a Junya Watanabe garment dates it
    f = finder.predict([pattern(5)], "PANTS", label_images=[pattern(6)])["final"]
    assert (f["brand"], f["season"], f["season_source"], f["year"], f["year_source"]) == \
        ("Junya Watanabe", "FW2012", "ocr", 2012, "ocr")


def test_app_headline_follows_the_label_date(world, fake_reader):
    """The app's headline and eval_real's row agree with final: a label season outside the vocabulary is
    shown as the season, with the label as its source, and scored as right against that truth."""
    pytest.importorskip("gradio")
    app = _load("thriftfindr_app", "app/app.py")
    eval_real = _load("eval_real", "scripts/eval_real.py")
    finder = inference.ThriftFindr(device="cpu")
    # the app's texts work on the real ThriftFindr's attributes, not only on FakeFinder's
    assert "kept frozen" in app.how_it_works(finder) and "heads_clip_vitb16" in app.footer(finder)
    fake_reader["date"] = _date(season="FW2009", year=2009)
    res = finder.predict([pattern(5)], "PANTS", label_images=[pattern(6)])
    headline, detail = app.summary_md(res).split("\n")
    assert headline.startswith("## Prada &middot; FW2009 &middot; $")
    assert "season FW2009 read on the label" in detail and "FW2016" not in detail
    item = {"item_id": "x", "garments": [pattern(5)], "labels": [pattern(6)], "category": "PANTS", "brand": "Prada",
            "season": "FW2009", "year": "", "price_paid": "", "resale_price": "", "source": "", "notes": ""}
    row, _ = eval_real.predict_item(finder, item)
    assert (row["season_final"], row["season_source"], row["year_final"], row["year_source"]) == \
        ("FW2009", "ocr", 2009, "ocr")
    m = eval_real.metrics(pd.DataFrame([row]))
    assert (m["season"]["accuracy_final"], m["season"]["label_season_used"], m["year"]["accuracy_final"]) == (1, 1, 1)
    assert m["season"]["n_in_training_seasons"] == 0 and m["season"]["accuracy_image_in_training_seasons"] is None


class FakeEasyOCR:
    """Stands in for easyocr.Reader: every photo 'reads' the same text boxes."""

    def __init__(self, lines):
        self.lines = lines

    def readtext(self, image, rotation_info=None):
        return [([[0, 0], [1, 0], [1, 1], [0, 1]], text, 0.99) for text in self.lines]


def test_real_label_reader_with_fake_ocr(world):
    label_reader = pytest.importorskip("thriftfindr.label_reader")
    finder = inference.ThriftFindr(device="cpu")
    finder._reader = FakeEasyOCR(["PRADA", "MILANO"])
    res = finder.predict([pattern(8)], "TOPS", label_images=[pattern(9)])
    assert res["ocr"]["brand"] == "Prada" and res["final"]["brand"] == "Prada"
    assert res["final"]["brand_source"] == "ocr"
    assert res["final"]["brand_note"] == label_reader.fuse(
        {d["name"]: d["prob"] for d in finder.predict([pattern(8)], "TOPS", top_k=3)["brand"]}, res["ocr"])[2]
    finder._reader = FakeEasyOCR(["100% COTTON"])  # no brand on it: the image model decides
    res = finder.predict([pattern(8)], "TOPS", label_images=[pattern(9)])
    assert res["final"]["brand_source"] == "image" and res["final"]["brand"] == res["brand"][0]["name"]
    # A Comme des Garcons care-tag code without the name decodes confidently (FW2012), but none of this model's
    # brands uses that system, so the season and year stay the image model's, with a note.
    finder._reader = FakeEasyOCR(["GJ-T001", "AD2012"])
    res = finder.predict([pattern(8)], "TOPS", label_images=[pattern(9)])
    date, f = res["ocr"]["date"], res["final"]
    assert (date["brand_hint"], date["season"], date["confidence"]) == ("Comme des Garcons", "FW2012", 0.9)
    assert (f["season_source"], f["year_source"], f["year"]) == ("image", "image", int(res["year"][0]["name"]))
    assert any("If the garment is Comme des Garcons, the label dates it to FW2012" in w for w in res["warnings"])


def _fake_result(run: str, score: float) -> dict:
    return {"classes": {"brand": BRANDS, "season": SEASONS}, "regress": {"price": {"mean": 5.5, "std": 0.8}},
            "val": {"brand": {"macro_f1": score}, "season": {"macro_f1": score}, "price": {"within_25pct": score}}}


def _export(world, run: str, splits=("train", "val", "test")) -> None:
    """An exported npz of `run` with these splits: train holds the world's TRAIN embeddings (a usable index),
    val and test two rows each."""
    arrays = {"meta": json.dumps({"run": run})}
    for s in splits:
        n = N_TRAIN if s == "train" else 2
        arrays[f"{s}_image_id"] = np.array([f"{i}_1" for i in range(n)])
        arrays[f"{s}_feat"] = world["feat"][:n]
        arrays[f"{s}_cond_feat"] = world["cond"][:n]
    np.savez(price.scores_file(run), **arrays)


def _set_entry(path, section: str, name: str, entry) -> None:
    """Add (or with entry None remove) one entry of a results file, as the scripts that write it would."""
    d = json.loads(path.read_text()) if path.exists() else {}
    d.setdefault(section, {})
    if entry is None:
        d[section].pop(name, None)
    else:
        d[section][name] = entry
    path.write_text(json.dumps(d))


RETRIEVAL_ENTRY = {"embedding": "feat", "knn_same_category": {"k": 3}, "fusion": {"weight": 0.4},
                   "interval": {"k": 4, "scale": 1.2, "target_coverage": 0.5, "test_coverage": 0.49}}


def _serve_settings(world, run: str) -> None:
    """run's entry in price_retrieval.json (the heads' is called frozen_clip, as price_retrieval.py names it) and
    its calibration temperatures in final_summary.json."""
    res = world["out"] / "results" / "fashiongen"
    name = "frozen_clip" if run == "heads_clip_vitb16" else run
    _set_entry(res / "price_retrieval.json", "runs", name, {**RETRIEVAL_ENTRY, "source_run": run})
    _set_entry(res / "final_summary.json", "calibration", run, {"brand": 0.8, "season": 0.75})


def test_default_checkpoint_choice(world):
    res, ck = world["out"] / "results" / "fashiongen", world["out"] / "checkpoints" / "fashiongen"
    path, info = inference.choose_checkpoint()  # nothing has its settings yet: the frozen-CLIP heads
    assert path.name == "heads_clip_vitb16.pt" and info["how"] == "fallback" and info["notes"] == []
    for run, score in (("clip_a_category", 0.5), ("clip_b_category", 0.6), ("clip_c_noinputs_category", 0.9)):
        (res / f"finetune_{run}.json").write_text(json.dumps(_fake_result(run, score)))
        (ck / f"{run}.pt").write_bytes(b"")
        _export(world, run)
    # Exported, but without retrieval settings or temperatures: not used, with a warning that says why.
    with pytest.warns(UserWarning, match=r"clip_b_category is not used: it lacks an entry in price_retrieval\.json.*"
                                         r"calibration temperatures.*Using heads_clip_vitb16"):
        path, info = inference.choose_checkpoint()
    assert path.name == "heads_clip_vitb16.pt" and set(info["skipped"]) == {"heads_clip_vitb16", "clip_a_category",
                                                                            "clip_b_category"}  # never noinputs
    assert len(info["notes"]) == 2
    # Every run complete: the best val score wins, the heads (scored with their own results JSON) included.
    (res / "heads_clip_vitb16.json").write_text(json.dumps(_fake_result("heads_clip_vitb16", 0.55)))
    _export(world, "heads_clip_vitb16")
    for run in ("heads_clip_vitb16", "clip_a_category", "clip_b_category", "clip_c_noinputs_category"):
        _serve_settings(world, run)
    path, info = inference.choose_checkpoint()
    assert path.name == "clip_b_category.pt" and info["how"] == "default" and info["skipped"] == {}
    assert info["val_scores"] == pytest.approx({"heads_clip_vitb16": 0.55, "clip_a_category": 0.5,
                                                "clip_b_category": 0.6})
    # A partial export (no test split), or no calibration: b is skipped, and the heads (0.55) beat a (0.5).
    _export(world, "clip_b_category", splits=("train", "val"))
    with pytest.warns(UserWarning, match="clip_b_category is not used: it lacks test_image_id in its exported scores"):
        assert inference.default_checkpoint().name == "heads_clip_vitb16.pt"
    _export(world, "clip_b_category")
    _set_entry(res / "final_summary.json", "calibration", "clip_b_category", None)
    with pytest.warns(UserWarning, match="clip_b_category is not used: it lacks calibration temperatures"):
        assert inference.default_checkpoint().name == "heads_clip_vitb16.pt"
    # The heads served with their own settings: nothing falls back to a default, so there are no notes.
    finder = inference.ThriftFindr(device="cpu")
    s = finder.settings()
    assert (s["run"], s["selection"]["how"], s["temperature_source"], s["retrieval"]["source"]) == \
        ("heads_clip_vitb16", "default", "final_summary.json", "price_retrieval.json")
    assert s["temperature"] == {"brand": 0.8, "season": 0.75} and (s["retrieval"]["k"], s["retrieval"]["weight"]) == (3, 0.4)
    assert len(s["notes"]) == 1 and "clip_b_category is not used" in s["notes"][0]
    price.scores_file("heads_clip_vitb16").unlink()
    with pytest.raises(FileNotFoundError, match="export_predictions"):  # an explicit checkpoint without scores
        inference.ThriftFindr(str(ck / "heads_clip_vitb16.pt"), device="cpu")


def test_runs_trained_on_edited_photos_are_never_served(world):
    """A run trained on garment-only photos (input_condition) is left out of the choice, without a note, however
    good its val score and whether or not it has serving settings: the demo shows the model whole photos."""
    res, ck = world["out"] / "results" / "fashiongen", world["out"] / "checkpoints" / "fashiongen"
    (res / "heads_clip_vitb16.json").write_text(json.dumps(_fake_result("heads_clip_vitb16", 0.55)))
    _export(world, "heads_clip_vitb16")
    _serve_settings(world, "heads_clip_vitb16")
    run = "clip_strong_garmentonly_category"
    (res / f"finetune_{run}.json").write_text(
        json.dumps({**_fake_result(run, 0.99), "config": {"input_condition": "garment_only"}}))
    (ck / f"{run}.pt").write_bytes(b"")
    for served in (False, True):
        if served:
            _export(world, run)
            _serve_settings(world, run)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            path, info = inference.choose_checkpoint()
        assert path.name == "heads_clip_vitb16.pt" and info["how"] == "default"
        assert run not in info["val_scores"] and run not in info["skipped"] and info["notes"] == []


def test_explicit_checkpoint_lists_its_default_settings(world):
    """A run without retrieval settings or temperatures still serves, but says so (settings_notes, warnings)."""
    with pytest.warns(UserWarning) as caught:
        finder = inference.ThriftFindr(str(world["out"] / "checkpoints" / "fashiongen" / "heads_clip_vitb16.pt"),
                                       device="cpu")
    s = finder.settings()
    assert s["selection"]["how"] == "explicit" and s["temperature"] == {"brand": 1.0, "season": 1.0}
    assert (s["temperature_source"], s["retrieval"]["source"]) == ("default", "default")
    assert len(s["notes"]) == 2 and "final_summary.json" in s["notes"][0] and "price_retrieval.json" in s["notes"][1]
    assert [str(w.message) for w in caught] == s["notes"]
    json.dumps(s)  # JSON-ready, as metrics.json stores it
    # an export without the train split (the index) can't serve
    np.savez(price.scores_file("heads_clip_vitb16"), meta="{}", val_image_id=np.array(["10_1"]))
    with pytest.raises(ValueError, match="train"):
        inference.ThriftFindr(device="cpu")


def test_settings_from_result_files(world):
    res = world["out"] / "results" / "fashiongen"
    # as scripts/price_retrieval.py writes it: the frozen heads' entry is called frozen_clip
    entry = {"embedding": "cond_feat", "source_run": "heads_clip_vitb16", "knn_same_category": {"k": 3},
             "fusion": {"weight": 0.25}, "interval": {"k": 4, "scale": 1.5, "target_coverage": 0.5}}
    (res / "price_retrieval.json").write_text(json.dumps({
        "runs": {"frozen_clip": entry, "other_run": {**entry, "source_run": "other_run", "embedding": "feat"}},
        "best": {"run": "other_run", "method": "head", "embedding": "feat", "k": 50, "weight": 1.0}}))
    (res / "final_summary.json").write_text(json.dumps({"calibration": {"heads_clip_vitb16": {"brand": 2.0,
                                                                                              "season": 0.5}}}))
    finder = inference.ThriftFindr(device="cpu")
    assert finder.temperature == {"brand": 2.0, "season": 0.5}
    r = finder.retrieval
    assert (r["embedding"], r["k"], r["weight"], r["interval_k"], r["scale"], r["coverage"], r["source"]) == \
        ("cond_feat", 3, 0.25, 4, 1.5, 0.5, "price_retrieval.json")
    img = pattern(30)
    out = finder.predict([img], "PANTS")
    # kNN price as price.knn_price over the same-category TRAIN images, on the FiLM-conditioned embedding
    _, _, q = finder._forward([img], "PANTS")
    df = world["df"][world["df"].split == "train"].reset_index(drop=True)
    pants = (df.category == "PANTS").to_numpy()
    expected = price.knn_price(world["cond"][pants], df.price.to_numpy()[pants], q[None], k=3)[0]
    assert out["price"]["knn"] == pytest.approx(expected, rel=1e-5)
    # weight = the price head's share in log space (price.fuse)
    assert out["price"]["estimate"] == pytest.approx(out["price"]["head"] ** 0.25 * out["price"]["knn"] ** 0.75)
    # the range is the calibrated interval of the interval's own k (widened only to contain the estimate)
    index = price.PriceIndex(world["cond"][pants] / np.linalg.norm(world["cond"][pants], axis=1, keepdims=True),
                             df.price.to_numpy()[pants], df.category.to_numpy()[pants], df.image_id.to_numpy()[pants])
    low, high = price.comparables(q, "PANTS", index, k=4, scale=1.5).interval
    assert out["price"]["low"] == pytest.approx(min(low, out["price"]["estimate"]), rel=1e-5)
    assert out["price"]["high"] == pytest.approx(max(high, out["price"]["estimate"]), rel=1e-5)
    # temperature 2 flattens the brand distribution, 0.5 sharpens the season one
    (res / "final_summary.json").unlink()
    plain = inference.ThriftFindr(device="cpu").predict([img], "PANTS")
    assert out["brand"][0]["prob"] < plain["brand"][0]["prob"] and out["season"][0]["prob"] > plain["season"][0]["prob"]


def _load(name: str, relpath: str):
    """A script that isn't part of the package (scripts/, app/), imported from its file."""
    spec = importlib.util.spec_from_file_location(name, paths.REPO_ROOT / relpath)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeFinder:
    """ThriftFindr stand-in: always says Prada (Raf Simons second) and FW2016, MSRP $1000; Helmut Lang when it
    has label photos to read. Its settings are a run without retrieval settings or temperatures."""

    classes = {"brand": BRANDS, "season": SEASONS}
    categories, dataset = CATEGORIES, "fashiongen"
    checkpoint, run, frozen, backbone, aug, inputs = "fake.pt", "fake", True, "clip_vitb16", None, ("category",)
    retrieval = {**inference.DEFAULT_RETRIEVAL, "source": "default"}
    temperature, temperature_source = {"brand": 1.0, "season": 1.0}, "default"
    selection = {"how": "fallback", "notes": []}
    dark_threshold = inference.DARK_THRESHOLD
    catalog = range(10)
    settings = inference.ThriftFindr.settings  # the real methods, on the fake's attributes
    canonical_category = inference.ThriftFindr.canonical_category

    def __init__(self, checkpoint=None, device=None, ocr=True):
        self.ocr = ocr
        self.settings_notes = ["fake has no entry in price_retrieval.json"]

    def predict(self, garment_images, category, label_images=(), top_k=3, n_comparables=5, return_views=False):
        self.asked_category = category
        category = "PANTS" if category == inference.AUTO_CATEGORY else self.canonical_category(category)
        by_ocr = bool(label_images) and self.ocr
        photos = [{"kind": "garment", "index": i, "flags": ["blurry"], "width": 256, "height": 256,
                   "crop": [0, 0, 256, 256], "kept": 1.0} for i in range(1, len(garment_images) + 1)]
        photos += [{"kind": "label", "index": i, "flags": []} for i in range(1, len(label_images) + 1)]
        res = {
            "brand": [{"name": "Prada", "prob": 0.5}, {"name": "Raf Simons", "prob": 0.3},
                      {"name": "Helmut Lang", "prob": 0.2}],
            "season": [{"name": "FW2016", "prob": 0.6}], "year": [{"name": "2016", "prob": 0.7}],
            "price": {"head": 900.0, "knn": 1100.0, "estimate": 1000.0, "low": 800.0, "high": 1250.0},
            "comparables": [{"image_id": "0_1", "path": str(garment_images[0]), "brand": "Prada", "season": "FW2016",
                             "category": category, "price": 990.0, "name": "x", "similarity": 0.9}],
            "ocr": {"text": "HELMUT LANG", "brand": "Helmut Lang", "date": None, "era": None} if by_ocr else None,
            "final": {"brand": "Helmut Lang" if by_ocr else "Prada", "brand_source": "ocr" if by_ocr else "image",
                      "brand_note": "OCR read Helmut Lang" if by_ocr else None, "season": "FW2016",
                      "season_source": "image", "era": None, "year": 2016, "year_source": "image", "date_note": None,
                      "price": 1000.0},
            "warnings": ["Garment photo 1 looks blurry"], "model": self.settings(),
            "quality": {"photos": photos, "unreadable": []},
        }
        if return_views:
            res["views"] = [pattern(0, 224) for _ in garment_images]
        return res


def test_eval_real_on_fake_items(tmp_path, monkeypatch):
    eval_real = _load("eval_real", "scripts/eval_real.py")
    monkeypatch.setattr(eval_real, "ThriftFindr", FakeFinder)
    images = tmp_path / "images"
    images.mkdir()
    for name in ("a1.jpg", "a2.jpg", "b1.jpg", "b_label.jpg", "c1.jpg", "d1.jpg"):
        pattern(len(name)).save(images / name)
    rows = [  # item fields on the first row only; b's label photo makes OCR say Helmut Lang
        ("A", "a1.jpg", "garment", "PANTS", "Prada", "FW2016", "", "40", "400"),
        ("A", "a2.jpg", "garment", "", "", "", "", "", ""),
        ("B", "b1.jpg", "garment", "Tops", "Helmut Lang", "SS2017", "", "25", "250"),
        ("B", "b_label.jpg", "label", "", "", "", "", "", ""),
        ("C", "c1.jpg", "garment", "PANTS", "Comme des Garçons", "", "1995", "", "$1,200"),
        ("D", "d1.jpg", "garment", "HATS", "Prada", "", "", "", ""),  # unknown category -> skipped
        ("E", "missing.jpg", "garment", "TOPS", "Prada", "", "", "", ""),  # missing photo -> skipped
    ]
    labels = pd.DataFrame(rows, columns=eval_real.COLUMNS[:9]).assign(source="thrift", notes="")
    labels.to_csv(tmp_path / "labels.csv", index=False)
    out = tmp_path / "out"
    eval_real.main(["--labels", str(tmp_path / "labels.csv"), "--images", str(images), "--out", str(out)])

    pred = pd.read_csv(out / "predictions.csv", keep_default_na=False)
    assert list(pred.item_id) == ["A", "B", "C"] and list(pred.category) == ["PANTS", "TOPS", "PANTS"]
    assert list(pred.n_garment_photos) == [2, 1, 1] and list(pred.n_label_photos) == [0, 1, 0]
    m = json.loads((out / "metrics.json").read_text())
    assert m["n_items"] == 3 and m["model"]["run"] == "fake" and m["model"]["ocr"] is True
    # every setting with its source, as served
    assert (m["model"]["retrieval"]["source"], m["model"]["temperature_source"]) == ("default", "default")
    assert m["model"]["temperature"] == {"brand": 1.0, "season": 1.0} and m["model"]["retrieval"]["k"] == 5
    assert m["model"]["notes"] == ["fake has no entry in price_retrieval.json"]
    assert [p.split(":")[0] for p in m["problems"]] == ["E", "E", "D"]  # missing photo, so no garment; bad category
    assert "unknown category 'HATS'" in m["problems"][2] and m["notes"] == []
    b = m["brand"]
    assert (b["n"], b["n_other_brand"]) == (2, 1)  # Comme des Garcons is not one of the fake model's brands
    assert (b["accuracy_image"], b["accuracy_with_ocr"], b["top3_image"], b["ocr_used"]) == (0.5, 1.0, 1.0, 0.5)
    assert m["season"] == {"n": 2, "n_in_training_seasons": 2, "accuracy_image": 0.5, "accuracy_final": 0.5,
                           "accuracy_image_in_training_seasons": 0.5, "label_season_used": 0.0}
    y = m["year"]
    assert (y["n"], y["accuracy_image"], y["within_one_image"], y["n_in_training_years"]) == (3, 1 / 3, 2 / 3, 2)
    assert (y["accuracy_final"], y["within_one_final"], y["label_year_used"]) == (1 / 3, 2 / 3, 0.0)
    p = m["price"]
    assert p["n_resale"] == 3 and p["median_resale_to_estimate"] == pytest.approx(0.4)
    assert p["mdape_vs_resale_pct"] == pytest.approx(150.0)  # |1000 - 400| / 400
    # Resale prices against the MSRP range would mostly measure the resale discount: the range is rescaled by the
    # leave-one-out median resale / estimate ratio first (0.725, 0.8 and 0.325 here), like the rescaled error.
    assert "resale_within_range" not in p and p["resale_within_rescaled_range"] == 0.0
    assert p["mdape_vs_resale_rescaled_pct"] == pytest.approx(100 * (725 - 400) / 400)
    assert p["n_paid"] == 2 and p["median_paid_to_estimate"] == pytest.approx(0.0325)
    assert m["photo_flags"] == {"blurry": 3}
    report = (out / "report.html").read_text()
    assert report.count("class='card'") == 3 and "data:image/jpeg;base64," in report
    assert "Model and settings" in report and "(source: default)" in report
    assert "fake has no entry in price_retrieval.json" in report


FG_CATEGORIES = ["DRESSES", "JACKETS & COATS", "JEANS", "JUMPSUITS", "PANTS", "SHIRTS", "SHORTS", "SKIRTS",
                 "SUITS & BLAZERS", "SWEATERS", "TOPS"]
FG_BRANDS = ["Comme des Garcons", "Helmut Lang", "Issey Miyake", "Junya Watanabe", "Maison Margiela", "Prada",
             "Raf Simons", "Undercover", "Yohji Yamamoto"]


class FashionGenFakeFinder(FakeFinder):
    """FakeFinder with Fashion-Gen's categories and houses."""

    categories = FG_CATEGORIES
    classes = {"brand": FG_BRANDS, "season": ["FW2014", "FW2015", "FW2016", "FW2017", "SS2014", "SS2015", "SS2016",
                                              "SS2017", "SS2018"]}


def test_eval_real_parsing(tmp_path, monkeypatch):
    """Each field is read on its own, before the model runs: a value that can't be read is blanked with a problem
    naming its column and value, normalized spellings are notes, and only an item without a usable category
    (or without a garment photo) is skipped."""
    eval_real = _load("eval_real", "scripts/eval_real.py")
    finder = FashionGenFakeFinder()
    for raw, season in (("FW2016", "FW2016"), ("AW16", "FW2016"), ("aw 2016", "FW2016"), ("S/S 16", "SS2016"),
                        ("Fall/Winter 2016", "FW2016"), ("2016FW", "FW2016"), ("FW98", "FW1998"), ("", None)):
        assert eval_real.parse_season(raw) == (season, None), raw
    assert eval_real.parse_season("winter")[1].startswith("season 'winter' not understood")
    assert eval_real.parse_year("2016.0") == (2016, None) and eval_real.parse_year("") == (None, None)
    assert "four-digit" in eval_real.parse_year("16")[1]
    for raw, usd in (("45", 45.0), ("$45", 45.0), ("45 USD", 45.0), ("US$1,200", 1200.0)):
        assert eval_real.parse_usd(raw, "resale_price") == (usd, None), raw
    value, msg = eval_real.parse_usd("45 EUR", "resale_price")
    assert np.isnan(value) and msg.startswith("resale_price '45 EUR' is not a USD amount")
    for raw, category, noted in (("Jackets & Coats", "JACKETS & COATS", False), ("jacket", "JACKETS & COATS", True),
                                 ("jackets and coats", "JACKETS & COATS", True), ("T-shirt", "TOPS", True),
                                 ("Hoodies", "SWEATERS", True), ("dresses", "DRESSES", False)):
        got, msg = eval_real.parse_category(raw, finder)
        assert (got, msg is not None) == (category, noted), raw
    got, msg = eval_real.parse_category("Hats", finder)
    assert got is None and "unknown category 'Hats'" in msg and "SUITS & BLAZERS" in msg
    for raw, brand, known in (("comme des garçons", "Comme des Garcons", True), ("CDG", "Comme des Garcons", True),
                              ("CDG Homme Plus", "Comme des Garcons", True), ("Yohji", "Yohji Yamamoto", True),
                              ("MM6 Maison Margiela", "Maison Margiela", True),
                              ("Maison Martin Margiela", "Maison Margiela", True),
                              ("Junya Watanabe Comme des Garcons", "Junya Watanabe", True),
                              ("Pleats Please Issey Miyake", "Issey Miyake", True), ("Miu Miu", "Miu Miu", False),
                              ("Y-3", "Y-3", False), ("Acne Studios", "Acne Studios", False)):
        assert eval_real.parse_brand(raw, FG_BRANDS)[:2] == (brand, known), raw
    assert eval_real.parse_brand("comme des garçons", FG_BRANDS)[2] is None  # an exact name maps silently
    assert "close to Helmut Lang" in eval_real.parse_brand("Helmet Lang", FG_BRANDS)[2]

    images = tmp_path / "images"
    images.mkdir()
    for name in ("a.jpg", "a2.jpg", "a3.jpg", "b.jpg", "c.jpg", "d.jpg", "e.jpg"):
        pattern(len(name)).save(images / name)
    (tmp_path / "labels.csv").write_text(  # a spreadsheet export: BOM, loose headers, no source / notes columns
        "﻿Item ID,File,Photo-Type,Category,Brand,Season,Year,Price Paid,Resale Price\n"
        'a,a.jpg,garment,jacket,CDG,AW16,2016.0,45 USD,"US$1,200"\n'
        "a,a2.jpg,selfie,,,,,,\n"  # unknown photo type: that photo is skipped, not the item
        "a,a3.jpg,Care Tag,,Prada,,,,\n"  # a second, different brand: the first is kept
        "b,b.jpg,front,Tops,Prada,FW2016,2017,45 EUR,\n"  # season and year disagree; a price in euros
        ",c.jpg,garment,PANTS,Prada,,,,\n"  # no item id
        ",,,,,,,,\n"  # a blank spreadsheet row
        "d,d.jpg,garment,Hats,Prada,,,,\n"  # unknown category: item skipped
        "e,e.jpg,garment,PANTS,Yohji,2016,,,\n"  # a bare year in the season column
        "f,f.jpg,garment,PANTS,Prada,,,,\n")  # missing photo
    items, problems = eval_real.load_items(tmp_path / "labels.csv", images)
    assert [i["item_id"] for i in items] == ["a", "b", "d", "e"]
    assert [p.name for p in items[0]["garments"]] == ["a.jpg"] and [p.name for p in items[0]["labels"]] == ["a3.jpg"]
    assert problems[0] == "row 6: no item_id (file 'c.jpg'), skipped"
    assert "a: column 'brand' differs" in problems[1] and "using 'CDG'" in problems[1]
    assert "a: unknown photo_type 'selfie' for a2.jpg" in problems[2] and "photo skipped" in problems[2]
    assert [p.split(":")[0] for p in problems[3:]] == ["f", "f"]

    fields, item_problems, notes = eval_real.parse_item(items[0], finder)
    assert fields == {"category": "JACKETS & COATS", "brand_true": "Comme des Garcons", "brand_in_vocab": True,
                      "season_true": "FW2016", "season_in_vocab": True, "year_true": 2016, "price_paid": 45.0,
                      "resale_price": 1200.0}
    assert item_problems == [] and len(notes) == 3  # category, brand and season spellings
    fields, item_problems, _ = eval_real.parse_item(items[1], finder)
    assert (fields["season_true"], fields["year_true"], fields["brand_true"]) == ("", None, "Prada")
    assert np.isnan(fields["price_paid"]) and np.isnan(fields["resale_price"])
    assert any("season FW2016 and year 2017 disagree" in p for p in item_problems)
    assert any("price_paid '45 EUR' is not a USD amount" in p and "left blank" in p for p in item_problems)
    assert eval_real.parse_item(items[2], finder)[0] is None
    fields, item_problems, notes = eval_real.parse_item(items[3], finder)
    assert (fields["brand_true"], fields["season_true"], fields["year_true"], item_problems) == \
        ("Yohji Yamamoto", "", 2016, [])
    assert any("read as year 2016" in n for n in notes)

    # End to end: the items with unreadable fields are still predicted; only d (category) and f (photo) are not.
    monkeypatch.setattr(eval_real, "ThriftFindr", FashionGenFakeFinder)
    eval_real.main(["--labels", str(tmp_path / "labels.csv"), "--images", str(images), "--out", str(tmp_path / "out")])
    pred = pd.read_csv(tmp_path / "out" / "predictions.csv", keep_default_na=False)
    assert list(pred.item_id) == ["a", "b", "e"] and list(pred.n_label_photos) == [1, 0, 0]
    m = json.loads((tmp_path / "out" / "metrics.json").read_text())
    assert m["brand"]["n"] == 3 and m["season"]["n"] == 1 and m["year"]["n"] == 2
    assert any(p.startswith("d: unknown category 'Hats'") and p.endswith("item skipped") for p in m["problems"])
    assert any("read as year 2016" in n for n in m["notes"])


def test_eval_real_records_served_settings(world, tmp_path, capsys):
    """eval_real with the real ThriftFindr: metrics.json and report.html say which run served, how it was chosen,
    and that its temperatures and retrieval settings are the defaults (there are none for it)."""
    eval_real = _load("eval_real", "scripts/eval_real.py")
    images = tmp_path / "images"
    images.mkdir()
    pattern(40).save(images / "a.png")
    pattern(41).save(images / "b.png")
    (images / "a_label.heic").write_bytes(b"\x00\x00\x00\x18ftypheic" + bytes(64))  # a photo PIL can't open
    pd.DataFrame({"item_id": ["a", "a", "b"], "file": ["a.png", "a_label.heic", "b.png"],
                  "photo_type": ["garment", "label", "front"], "category": ["pants", "", "Tops"],
                  "brand": ["Prada", "", "Raf Simons"]}).to_csv(tmp_path / "l.csv", index=False)  # no other columns
    eval_real.main(["--labels", str(tmp_path / "l.csv"), "--images", str(images), "--out", str(tmp_path / "out"),
                    "--no-ocr"])
    m = json.loads((tmp_path / "out" / "metrics.json").read_text())
    model = m["model"]
    assert (model["run"], model["selection"]["how"], model["ocr"]) == ("heads_clip_vitb16", "fallback", False)
    assert (model["temperature_source"], model["retrieval"]["source"]) == ("default", "default")
    assert len(model["notes"]) == 2 and m["n_items"] == 2
    # the unreadable label photo is left out with a problem; its item is still evaluated from the garment photo
    assert len(m["problems"]) == 1 and m["problems"][0].startswith("a: label photo a_label.heic could not be opened")
    pred = pd.read_csv(tmp_path / "out" / "predictions.csv")
    assert list(pred.n_garment_photos) == [1, 1] and list(pred.n_label_photos) == [0, 0]
    report = (tmp_path / "out" / "report.html").read_text()
    assert "fallback" in report and report.count("(source: default)") == 2
    assert capsys.readouterr().out.count("note: heads_clip_vitb16 has no") == 2  # printed before the items


def test_app_builds_and_formats(tmp_path):
    gr = pytest.importorskip("gradio")
    app = _load("thriftfindr_app", "app/app.py")
    finder = FakeFinder()
    assert isinstance(app.build(finder), gr.Blocks)
    text = app.how_it_works(finder)
    assert "kept frozen" in text and "weight 0.5 on the head" in text and "FiLM" in text
    assert "not recalibrated" in text and "not calibrated for this run" in text
    finder.inputs, finder.frozen, finder.backbone = (), False, "dinov2_vits14"  # an image-only fine-tuned DINOv2
    text = app.how_it_works(finder)
    assert "DINOv2" in text and "fine-tuned" in text and "does not take the category" in text and "FiLM" not in text
    conditioned = FakeFinder()
    conditioned.retrieval = {**conditioned.retrieval, "embedding": "cond_feat"}
    assert "cosine similarity of the image embeddings after the category FiLM" in app.how_it_works(conditioned)
    foot = app.footer(FakeFinder())
    assert "fake" in foot and "(default)" in foot and "fallback" in foot
    assert "Note: fake has no entry in price_retrieval.json" in foot
    garment, label = tmp_path / "g.png", tmp_path / "l.png"
    pattern(1).save(garment)
    pattern(2).save(label)
    handled = FakeFinder()
    identify = app.make_handler(handled)
    summary, brand, season, year, price_md, comps, ocr, notes, seen = identify([(str(garment), None)], "PANTS", None)
    assert brand == {"Prada": 0.5, "Raf Simons": 0.3, "Helmut Lang": 0.2} and year == {"2016": 0.7}
    assert "Prada" in summary and "$1,000" in summary and "50% from the photo" in summary
    assert "$800-$1,250" in price_md and "not its resale value" in price_md and "not calibrated" in price_md
    assert comps == [(str(garment), "Prada · FW2016 · $990")]
    assert "Add a close-up" in ocr and "blurry" in notes
    assert [caption for _, caption in seen] == ["Garment photo 1: centre square, 100% of the photo"]
    summary, *_, ocr, _, _ = identify([(str(garment), None)], "PANTS", [(str(label), None)])
    assert "read on the label" in summary and "HELMUT LANG" in ocr
    with pytest.raises(gr.Error):
        identify(None, "PANTS", None)
    identify([(str(garment), None)], None, None)  # no garment type chosen: the app asks the model to detect it
    assert handled.asked_category == inference.AUTO_CATEGORY


def test_app_label_panel_with_real_reader_output():
    pytest.importorskip("gradio")
    label_reader = pytest.importorskip("thriftfindr.label_reader")
    app = _load("thriftfindr_app", "app/app.py")
    ocr = label_reader.read_text(["COMME des GARCONS", "GJ-J021", "AD2016"])
    brand, source, note = label_reader.fuse({"Comme des Garcons": 0.3, "Prada": 0.7}, ocr)
    res = {"ocr": ocr, "final": {"brand": brand, "brand_source": source, "brand_note": note,
                                 "year_source": "ocr" if inference.label_date(ocr)[1] else "image"}}
    md = app.ocr_md(res, 1)
    assert "COMME des GARCONS | GJ-J021 | AD2016" in md and "overriding" in md and "**Date:** confidence 0.45" in md
    # one bullet per part of the evidence: the '; ' inside the date's parentheses does not split it
    bullets = [line[2:] for line in md.split("\n") if line.startswith("- ")]
    assert bullets == [html.escape(p) for p in (
        "brand: Comme des Garcons (score 1.00) from 'COMME des GARCONS'",
        "date: GJ-J021 + AD2016 -> SS2003 or FW2012 or FW2022 (Comme des Garcons; AD year does not fit season letter J)")]
    # OCR text with a stray bracket: only the date part is split off
    assert app.split_evidence("brand: abstained (best Prada 0.5 from 'PR(ADA'); date: AD2016 -> FW2016 (Comme des "
                              "Garcons; AD year)") == ["brand: abstained (best Prada 0.5 from 'PR(ADA')",
                                                       "date: AD2016 -> FW2016 (Comme des Garcons; AD year)"]


def test_serving_options_mirror_ensemble_and_brand_offsets(world):
    """serving.json: a second member averaged in, the mirror view, and brand offsets that move the answer."""
    out = world["out"]
    ck = out / "checkpoints" / "fashiongen"
    import shutil

    shutil.copy(ck / "heads_clip_vitb16.pt", ck / "member.pt")
    plain = inference.ThriftFindr(device="cpu").predict([pattern(0)], "pants", top_k=3, n_comparables=0)
    top = plain["brand"][0]["name"]
    other = next(b for b in BRANDS if b != top)
    (out / "results" / "fashiongen" / "serving.json").write_text(json.dumps(
        {"run": "heads_clip_vitb16", "ensemble": ["member", "missing_run"], "mirror": True,
         "brand_offsets": {"clean": {other: 50.0}}}))
    finder = inference.ThriftFindr(device="cpu")
    assert finder.selection["how"] == "serving.json" and [r for r, *_ in finder.members] == ["member"]
    assert any("missing_run" in n for n in finder.settings_notes)
    res = finder.predict([pattern(0)], "pants", top_k=3, n_comparables=0)
    assert res["brand"][0]["name"] == other  # the offset decides
    assert res["model"]["mirror"] and res["model"]["ensemble"] == ["member"]
    # an identical member and the mirror view leave the price head finite and positive
    assert np.isfinite(res["price"]["head"]) and res["price"]["head"] > 0


def test_label_subline_prices_against_that_subline_only_when_it_has_enough_comparables():
    """A CDG PLAY tee read as such is priced from PLAY's comparables (cheap), not the whole house's."""
    n = inference.MIN_BRAND_COMPARABLES
    rng = np.random.default_rng(0)
    feats = rng.normal(size=(3 * n, 4))
    feats /= np.linalg.norm(feats, axis=1, keepdims=True)
    prices = np.r_[np.full(n, 100.0), np.full(2 * n, 400.0)]  # PLAY $100, the rest of the house $400
    sub = np.r_[["Play"] * n, ["Comme des Garcons"] * (2 * n)]
    f = inference.ThriftFindr.__new__(inference.ThriftFindr)
    f.index = price.PriceIndex(feats, prices, np.full(3 * n, "TOPS"), np.arange(3 * n).astype(str))
    f.catalog = pd.DataFrame({"brand": "Comme des Garcons", "subline": sub})
    f.retrieval = {"k": 3, "interval_k": 3, "scale": 1.0, "weight": 0.5}
    f.brand_pricing = {"k": 3 * n, "weight": 0.0, "subline": {"k": n, "weight": 0.0}}
    q = feats.mean(0)
    p, _ = f._price(q, "TOPS", 250.0, 0, "Comme des Garcons", "Play")
    assert p["subline"] == "Play" and p["comparables_brand"] == "Comme des Garcons"
    assert p["estimate"] == pytest.approx(100.0)
    p, _ = f._price(q, "TOPS", 250.0, 0, "Comme des Garcons", None)
    assert p["subline"] is None and 100.0 < p["estimate"] < 400.0  # the whole house: both price levels
    f.catalog = pd.DataFrame({"brand": "Comme des Garcons", "subline": np.r_[["Play"] * (n - 1), sub[n - 1:]]})
    f.catalog.loc[n - 1, "subline"] = "Comme des Garcons"
    p, _ = f._price(q, "TOPS", 250.0, 0, "Comme des Garcons", "Play")
    assert p["subline"] is None and p["comparables_brand"] == "Comme des Garcons"  # too few PLAY: the brand's


def test_serving_json_is_ignored_when_its_run_has_no_checkpoint(world):
    """A clone without serving.json's checkpoint falls back to choose_checkpoint without serving's options
    (offsets and ensemble were fitted for the missing run)."""
    out = world["out"]
    (out / "results" / "fashiongen" / "serving.json").write_text(json.dumps(
        {"run": "not_here", "ensemble": ["heads_clip_vitb16"], "mirror": True, "brand_offsets": {"clean": {BRANDS[0]: 50.0}}}))
    finder = inference.ThriftFindr(device="cpu")
    assert finder.run == "heads_clip_vitb16" and finder.selection["how"] != "serving.json"
    assert not finder.members and not finder.mirror and not finder.brand_offsets
    assert any("not_here" in n for n in finder.settings_notes)
