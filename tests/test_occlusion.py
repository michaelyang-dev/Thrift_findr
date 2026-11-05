"""Tests for the occlusion study (occlusion.py, scripts/parse_garments.py, scripts/eval_occlusion.py,
scripts/pose_analysis.py).

CPU only and offline: tiny synthetic label maps and photos (a white studio, a "person" made of rectangles), a
synthetic Fashion-Gen-like manifest under a temporary data root, a mocked clothes parser and a toy model in place of
CLIP. Nothing is written outside tmp_path.
"""

import importlib.util
import json
import pickle

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torch import nn

from thriftfindr import occlusion as occ
from thriftfindr import paths
from thriftfindr.data import manifest
from thriftfindr.data.dataset import ManifestDataset
from thriftfindr.data.transforms import eval_transform
from thriftfindr.finetune import MultiTaskModel, predict
from thriftfindr.models.backbones import BACKBONES

CLASSES = {"brand": ["A", "B", "C"], "season": ["FW2014", "SS2015"]}
INPUTS = {"category": ["PANTS", "TOPS"]}
REGRESS = {"price": {"mean": 6.0, "std": 0.8}}
BG = (250, 248, 246)
SIZE = 32


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, paths.REPO_ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def person(size: int = SIZE) -> np.ndarray:
    """A label map: hair and face on top, upper clothes with arms, pants, two shoes; background elsewhere."""
    s = size // 32
    lab = np.zeros((size, size), dtype=np.uint8)
    lab[0:3 * s, 12 * s:20 * s] = occ.HAIR
    lab[3 * s:6 * s, 12 * s:20 * s] = occ.FACE
    lab[6 * s:16 * s, 8 * s:24 * s] = occ.UPPER
    lab[6 * s:16 * s, 5 * s:8 * s] = occ.LEFT_ARM
    lab[6 * s:16 * s, 24 * s:27 * s] = occ.RIGHT_ARM
    lab[16 * s:28 * s, 10 * s:22 * s] = occ.PANTS
    lab[28 * s:31 * s, 10 * s:15 * s] = occ.LEFT_SHOE
    lab[28 * s:31 * s, 17 * s:22 * s] = occ.RIGHT_SHOE
    return lab


def render(labels: np.ndarray, seed: int = 0) -> np.ndarray:
    """A photo of a label map: the studio colour BG (with a little noise) and one colour per label."""
    rng = np.random.default_rng(seed)
    colours = rng.integers(0, 200, (len(occ.LABELS), 3))
    img = colours[labels].astype(np.uint8)
    bg = labels == occ.BACKGROUND
    img[bg] = np.clip(np.asarray(BG) + rng.integers(-2, 3, (int(bg.sum()), 3)), 0, 255)
    return img


def distance_to(mask: np.ndarray) -> np.ndarray:
    """Euclidean distance of every pixel to the nearest True pixel of mask."""
    from scipy.ndimage import distance_transform_edt

    return distance_transform_edt(~mask)


# ---- poses and views ----------------------------------------------------------------------------------------------


def test_pose_of_and_buckets():
    assert occ.pose_of("87532_4") == 4 and occ.pose_of("p1_12") == 12
    with pytest.raises(ValueError):
        occ.pose_of("87532")
    assert [occ.pose_bucket(p) for p in (1, 2, 3, 4, 5, 6)] == ["1", "2", "3", "4", "5+", "5+"]
    assert [occ.pose_bucket(p, top=4) for p in (1, 3, 4, 5, 6)] == ["1", "3", "4+", "4+", "4+"]


def products(counts: dict[str, int]) -> pd.DataFrame:
    return pd.DataFrame([{"image_id": f"{pid}_{k}", "product_id": pid, "group_id": pid, "category": "TOPS"}
                         for pid, n in counts.items() for k in range(1, n + 1)])


def test_views_take_the_last_photo_of_a_product_as_the_outfit_shot():
    df = products({"a": 3, "b": 4, "c": 5, "d": 6})
    view = occ.views(df).groupby(df.product_id).agg(list).to_dict()
    assert view == {"a": ["front", "side", "back"], "b": ["front", "side", "back", "outfit"],
                    "c": ["front", "side", "back", "extra", "outfit"],
                    "d": ["front", "side", "back", "extra", "extra", "outfit"]}
    # the view is computed over the full manifest: pose 4 of a 5-photo product stays an extra crop in a subset
    rows = df[df.image_id.isin(["c_4", "b_4", "d_6"])]
    keys = occ.breakdown_keys(rows, df)
    assert keys["view"].tolist() == ["outfit", "extra", "outfit"] and keys["pose"].tolist() == ["4+", "4+", "4+"]
    assert occ.breakdown_keys(rows, df, top_pose=5)["pose"].tolist() == ["4", "4", "5+"]
    assert keys["group"].tolist() == ["upper"] * 3
    with pytest.raises(KeyError):
        occ.breakdown_keys(products({"z": 4}), df)
    assert occ.ordered_values("pose", ["4+", "1", "3"]) == ["1", "3", "4+"]


# ---- target garment, masks and conditions -------------------------------------------------------------------------


FASHIONGEN_CATEGORIES = ("SHIRTS", "PANTS", "TOPS", "JACKETS & COATS", "SWEATERS", "DRESSES", "SUITS & BLAZERS",
                         "SHORTS", "JEANS", "JUMPSUITS", "SKIRTS")


def test_every_category_has_a_target_garment_made_of_clothes_only():
    clothes = {occ.UPPER, occ.SKIRT, occ.PANTS, occ.DRESS, occ.BELT, occ.SCARF}
    for category in FASHIONGEN_CATEGORIES:
        target = set(occ.target_labels(category))
        assert target and target <= clothes, category
    for upper in ("TOPS", "SWEATERS", "SHIRTS", "JACKETS & COATS", "SUITS & BLAZERS"):
        assert occ.UPPER in occ.target_labels(upper) and not {occ.PANTS, occ.SKIRT} & set(occ.target_labels(upper))
    for lower in ("PANTS", "JEANS", "SHORTS", "SKIRTS"):  # the parser mixes pants and skirt up on one garment
        assert {occ.PANTS, occ.SKIRT} <= set(occ.target_labels(lower)) and occ.UPPER not in occ.target_labels(lower)
    for one_piece in ("DRESSES", "JUMPSUITS"):
        assert {occ.DRESS, occ.UPPER, occ.SKIRT, occ.PANTS} <= set(occ.target_labels(one_piece))
    with pytest.raises(ValueError):
        occ.target_labels("BAGS")


def test_dilate_by_a_disk():
    m = np.zeros((11, 11), dtype=bool)
    m[5, 5] = True
    assert np.array_equal(occ.dilate(m, 2)[3:8, 3:8], occ.disk(2)) and occ.dilate(m, 2).sum() == occ.disk(2).sum()
    same = occ.dilate(m, 0)
    assert np.array_equal(same, m) and same is not m
    assert not occ.dilate(np.zeros((5, 5), dtype=bool), 3).any()
    grown = occ.dilate(m, 3)
    assert np.array_equal(grown, distance_to(m) <= 3)


def test_condition_masks():
    lab = person()
    r = occ.DILATE_PX
    head, upper, pants = np.isin(lab, occ.HEAD), lab == occ.UPPER, lab == occ.PANTS
    shoes = np.isin(lab, (occ.LEFT_SHOE, occ.RIGHT_SHOE))
    assert not occ.condition_mask(lab, "clean", "TOPS").any()

    no_head = occ.condition_mask(lab, "no_head", "TOPS")
    assert no_head[head].all() and not no_head[upper].any()  # dilated, but never into the garment
    assert np.array_equal(no_head, (distance_to(head) <= r) & ~upper)

    # the shoes touch the pants: for pants (the target) the dilated shoe mask stops at the pants, for a top it doesn't
    nsl_pants, nsl_top = occ.condition_mask(lab, "no_shoes_legs", "PANTS"), occ.condition_mask(lab, "no_shoes_legs", "TOPS")
    assert nsl_pants[shoes].all() and not nsl_pants[pants].any() and nsl_top[pants].any()

    only_top = occ.condition_mask(lab, "garment_only", "TOPS")
    assert np.array_equal(only_top, ~np.isin(lab, occ.target_labels("TOPS")))  # exact complement, not dilated
    assert not only_top[upper].any() and only_top[head | pants | shoes].all()

    no_top = occ.condition_mask(lab, "no_garment", "TOPS")
    assert np.array_equal(no_top, distance_to(upper) <= r)  # the garment and a ring of r pixels around it
    no_pants = occ.condition_mask(lab, "no_garment", "PANTS")
    assert no_pants[pants].all() and not no_pants[head].any() and not no_pants[:16 - r].any()

    with pytest.raises(ValueError):
        occ.condition_mask(lab, "no_hands", "TOPS")
    with pytest.raises(ValueError):
        occ.condition_mask(lab, "no_head", "HATS")


def test_fill_colour_is_the_median_background_colour():
    lab = person()
    img = render(lab)
    bg = lab == occ.BACKGROUND
    ys, xs = np.nonzero(bg)
    img[ys[:20], xs[:20]] = 0  # a dark corner
    assert occ.fill_colour(img, lab) == tuple(int(v) for v in np.round(np.median(img[bg], axis=0)))
    assert max(abs(a - b) for a, b in zip(occ.fill_colour(img, lab), BG)) <= 2  # outliers don't move the median
    no_bg = np.full((SIZE, SIZE), occ.UPPER, dtype=np.uint8)
    no_bg[0, :5] = occ.BACKGROUND  # under 1% of the pixels
    assert occ.fill_colour(render(no_bg), no_bg) == occ.FALLBACK_FILL


def test_apply_condition_paints_the_mask_only_and_is_deterministic():
    lab = person()
    img = render(lab)
    for cond in occ.CONDITIONS:
        out, share = occ.apply_condition(Image.fromarray(img), lab, cond, "TOPS")
        out = np.asarray(out)
        mask = occ.condition_mask(lab, cond, "TOPS")
        assert share == pytest.approx(mask.mean())
        assert np.array_equal(out[~mask], img[~mask])
        assert (out[mask] == occ.fill_colour(img, lab)).all()
        again, _ = occ.apply_condition(img, lab, cond, "TOPS")  # an array in, the same image out
        assert np.array_equal(np.asarray(again), out)
    # a label map at another size is resized (nearest) to the photo
    big = render(person(64))
    out, share = occ.apply_condition(Image.fromarray(big), lab, "no_head", "TOPS")
    assert out.size == (64, 64) and share > 0
    assert (np.asarray(out)[1, 30] == occ.fill_colour(big, occ.fit_labels(lab, (64, 64)))).all()


def test_condition_spec_names_the_labels():
    spec = occ.condition_spec()
    assert spec["head"] == ["Hat", "Hair", "Sunglasses", "Face"] and spec["dilate_px"] == occ.DILATE_PX
    assert spec["conditions"] == list(occ.CONDITIONS) and "Upper-clothes" in spec["target_labels"]["upper"]
    assert occ.condition_spec(5) != spec


# ---- label-map files ----------------------------------------------------------------------------------------------


def test_parsing_file_round_trip_and_lazy_store(tmp_path):
    maps = {"p1_1": person(), "p1_2": person()[::-1].copy(), "p2_1": np.zeros((SIZE, SIZE), dtype=np.uint8)}
    path = occ.save_parsing(tmp_path / "x_parsing.npz", maps, occ.parser_meta("fashiongen"))
    meta, loaded = occ.load_parsing(path)
    assert set(loaded) == set(maps) and all(np.array_equal(loaded[k], maps[k]) for k in maps)
    assert meta["n_images"] == 3 and meta["content_sha1"] == occ.content_digest(maps)
    assert occ.compatible(meta, occ.parser_meta("fashiongen")) and not occ.compatible(meta, occ.parser_meta("other"))
    store = occ.ParsingStore(path)
    assert store.ids() == set(maps) and "p1_2" in store and "p9_1" not in store
    assert np.array_equal(store["p1_2"], maps["p1_2"]) and store.digest() == meta["content_sha1"]
    clone = pickle.loads(pickle.dumps(store))  # what a DataLoader worker gets: no open file
    assert clone._data is None and np.array_equal(clone["p2_1"], maps["p2_1"])
    store.close()
    changed = {**maps, "p2_1": maps["p2_1"] + 1}
    assert occ.content_digest(changed) != meta["content_sha1"]
    assert occ.partial_path(path).name == "x_parsing.partial.npz"
    with pytest.raises(ValueError):
        occ.save_parsing(tmp_path / "y.npz", {occ.META_KEY: maps["p1_1"]}, {})


# ---- evaluation ---------------------------------------------------------------------------------------------------


class PoolEncoder(nn.Module):
    """Stands in for CLIP: 4 x 4 average pool of the 224 px input, then a linear map to 768-d."""

    def __init__(self):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(4)
        self.proj = nn.Linear(48, 768)

    def forward(self, x):
        return self.proj(self.pool(x).flatten(1))


def make_model() -> MultiTaskModel:
    torch.manual_seed(0)
    model = MultiTaskModel("clip_vitb16", {t: len(c) for t, c in CLASSES.items()}, tuple(REGRESS),
                           {c: len(v) for c, v in INPUTS.items()}, encoder=PoolEncoder())
    with torch.no_grad():
        model.film["category"].weight.normal_(0, 0.5)
    return model.eval()


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    """A synthetic Fashion-Gen manifest under a temporary data root: 12 products with 4 or 5 photos (poses 1..n),
    64 x 64 photos rendered from label maps (also saved), every brand, season and category in every split."""
    monkeypatch.setenv("THRIFTFINDR_DEVICE", "cpu")
    root = tmp_path / "processed" / "fashiongen"
    (root / "images").mkdir(parents=True)
    rows, maps = [], {}
    for k in range(12):
        split = ("train", "val", "test")[k % 3]
        n = 5 if k % 4 == 2 else 4
        for pose in range(1, n + 1):
            image_id = f"{1000 + k}_{pose}"
            lab = person(64)
            if pose == n:  # the outfit shot: a smaller, shifted person
                lab = np.roll(lab, 4 * k % 9, axis=1)
            maps[image_id] = lab
            Image.fromarray(render(lab, seed=len(rows))).save(root / "images" / f"{image_id}.png")
            rows.append({"image_id": image_id, "path": f"images/{image_id}.png", "dataset": "fashiongen",
                         "brand": "ABC"[(k // 3) % 3], "era": "2014", "group_id": "g5" if k == 8 else f"g{k}",
                         "split": split, "season": ("FW2014", "SS2015")[(k // 6) % 2],
                         "category": ("PANTS", "TOPS")[(k // 3 + k // 6) % 2],
                         "price": float(100 + 50 * k), "product_id": str(1000 + k)})
    pd.DataFrame(rows).to_csv(root / "manifest.csv", index=False)
    monkeypatch.setattr(paths, "PROCESSED_DIR", tmp_path / "processed")
    for attr, sub in (("OUTPUTS_DIR", ""), ("CHECKPOINTS_DIR", "checkpoints"), ("RESULTS_DIR", "results"),
                      ("FIGURES_DIR", "figures")):  # default output paths land in tmp_path too
        monkeypatch.setattr(paths, attr, tmp_path / "outputs" / sub)
    df = manifest.load("fashiongen")
    test_ids = set(df[df.split == "test"].image_id)
    parsing = occ.save_parsing(tmp_path / "masks" / "test_parsing.npz", {i: m for i, m in maps.items() if i in test_ids},
                               {**occ.parser_meta("fashiongen"), "complete": True, "split": "test"})
    return df, parsing


@pytest.fixture
def toy_checkpoint(dataset, tmp_path, monkeypatch):
    """A checkpoint file (only its bytes matter: its SHA-1 identifies the run) and occlusion.load_model mocked to
    return the toy model; returns (path, list of loads)."""
    model = make_model()
    ckpt = {"config": {"dataset": "fashiongen", "backbone": "clip_vitb16"}, "classes": CLASSES, "inputs": INPUTS,
            "regress": REGRESS}
    loads = []
    monkeypatch.setattr(occ, "load_model", lambda path, device: loads.append(path) or (model.to(device), dict(ckpt)))
    monkeypatch.setattr("thriftfindr.scores.scores_path", lambda dataset, run: tmp_path / "no_scores" / f"{run}.npz")
    path = paths.CHECKPOINTS_DIR / "fashiongen" / f"{occ.MAIN_RUN}.pt"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"weights v1")
    return path, loads, model


def test_condition_dataset_matches_the_clean_loader(dataset):
    df, parsing = dataset
    test = df[df.split == "test"].reset_index(drop=True)
    tf = eval_transform(BACKBONES["clip_vitb16"])
    columns = {**CLASSES, **INPUTS}
    clean = occ.ConditionDataset(test, paths.dataset_dir("fashiongen"), tf, columns, "clean", None)
    plain = ManifestDataset(test, paths.dataset_dir("fashiongen"), tf, columns)
    x, y = clean[3]
    x2, y2 = plain[3]
    assert torch.equal(x, x2) and y == {k: int(v) for k, v in y2.items()}
    masked = occ.ConditionDataset(test, paths.dataset_dir("fashiongen"), tf, columns, "no_garment", parsing)
    assert not torch.equal(masked[3][0], x) and masked[3][1] == y
    with pytest.raises(ValueError):
        occ.ConditionDataset(test, paths.dataset_dir("fashiongen"), tf, columns, "no_head", None)


def test_run_scores_every_condition_saves_and_resumes(dataset, toy_checkpoint, tmp_path, monkeypatch):
    df, parsing = dataset
    ckpt_path, loads, model = toy_checkpoint
    out = tmp_path / "results" / "occlusion.json"
    kw = dict(dataset="fashiongen", batch_size=4, num_workers=0, n_boot=200, log=lambda *a: None)
    test = df[df.split == "test"].reset_index(drop=True)

    res = occ.run([ckpt_path], out, parsing, conditions=("clean", "no_garment"), **kw)
    saved = json.loads(out.read_text())
    assert saved == json.loads(occ.dumps(res)) and len(loads) == 1
    assert saved["n_test"] == len(test) and saved["full_test"] and saved["parsing"]["content_sha1"]
    assert saved["n_images"]["pose"] == {"1": 4, "2": 4, "3": 4, "4+": 5}
    assert saved["n_images"]["view"] == {"front": 4, "side": 4, "back": 4, "outfit": 4, "extra": 1}
    entry = saved["runs"]["clip_vitb16_strong_category"]
    assert entry["checkpoint"]["sha1"] == occ.file_identity(ckpt_path)["sha1"] and list(entry["conditions"]) == [
        "clean", "no_garment"]
    # the clean predictions are the model's own on the unmodified photos, category input and price included
    ds = ManifestDataset(test, paths.dataset_dir("fashiongen"), eval_transform(BACKBONES["clip_vitb16"]),
                         {**CLASSES, **INPUTS})
    direct = predict(model, torch.utils.data.DataLoader(ds, batch_size=5), "cpu", REGRESS)
    clean = entry["conditions"]["clean"]
    assert clean["predictions"]["brand_pred"] == direct["brand"].argmax(1).tolist()
    assert clean["predictions"]["price_pred"] == pytest.approx(direct["price"], abs=0.006)
    y = test.brand.map({c: i for i, c in enumerate(CLASSES["brand"])}).to_numpy()
    m = clean["metrics"]
    assert m["all"]["brand_accuracy"] == pytest.approx((direct["brand"].argmax(1) == y).mean())
    assert m["all"]["n"] == len(test) and m["all"]["n_groups"] == test.group_id.nunique()
    lo, hi = m["all"]["brand_ci95"]
    assert lo <= m["all"]["brand_accuracy"] <= hi
    assert set(m["pose"]) == {"1", "2", "3", "4+"} and m["pose"]["4+"]["n"] == 5
    assert set(m["view"]) == {"front", "side", "back", "outfit", "extra"} and set(m["group"]) == {"upper", "lower"}
    assert {"price_mdape_pct", "price_within_25pct"} <= set(m["all"])
    ng = entry["conditions"]["no_garment"]["metrics"]["all"]
    assert ng["brand_change"] == pytest.approx(ng["brand_accuracy"] - m["all"]["brand_accuracy"])
    stats = saved["mask_stats"]["conditions"]
    assert stats["clean"]["all"]["removed_pct"] == 0 and 0 < stats["no_garment"]["all"]["removed_pct"] < 100
    assert set(saved["mask_stats"]["conditions"]) == set(occ.CONDITIONS)  # model-independent, all at once

    occ.run([ckpt_path], out, parsing, conditions=("clean", "no_garment"), **kw)
    assert len(loads) == 1  # everything saved: the model is not even loaded

    calls = []
    real = occ.predict_condition

    def flaky(*args, **kwargs):
        calls.append(args[4])
        if len(calls) == 2:
            raise RuntimeError("interrupted")
        return real(*args, **kwargs)

    monkeypatch.setattr(occ, "predict_condition", flaky)
    with pytest.raises(RuntimeError):
        occ.run([ckpt_path], out, parsing, **kw)
    partial = json.loads(out.read_text())["runs"]["clip_vitb16_strong_category"]["conditions"]
    assert list(partial) == ["clean", "no_garment", "no_head"]  # the finished condition was saved
    monkeypatch.setattr(occ, "predict_condition", real)
    res = occ.run([ckpt_path], out, parsing, **kw)
    conds = res["runs"]["clip_vitb16_strong_category"]["conditions"]
    assert set(conds) == set(occ.CONDITIONS) and conds["clean"]["predictions"] == clean["predictions"]
    assert calls == ["no_head", "no_shoes_legs"] and len(loads) == 3

    ckpt_path.write_bytes(b"weights v2")  # other weights under the same name: never merged silently
    with pytest.raises(ValueError, match="another checkpoint"):
        occ.run([ckpt_path], out, parsing, **kw)
    res = occ.run([ckpt_path], out, parsing, overwrite=True, conditions=("clean",), **kw)
    assert list(res["runs"]["clip_vitb16_strong_category"]["conditions"]) == ["clean"]

    with pytest.raises(ValueError, match="differ"):  # another test subset
        occ.run([ckpt_path], out, parsing, limit=5, **kw)
    _, maps = occ.load_parsing(parsing)
    maps[next(iter(maps))] = np.zeros((64, 64), dtype=np.uint8)
    other = occ.save_parsing(tmp_path / "masks" / "other_parsing.npz", maps, occ.parser_meta("fashiongen"))
    with pytest.raises(ValueError, match="label maps"):  # other masks
        occ.run([ckpt_path], out, parsing=other, **kw)
    few = occ.save_parsing(tmp_path / "masks" / "few.npz", dict(list(maps.items())[:3]), occ.parser_meta("fashiongen"))
    with pytest.raises(ValueError, match="no label map"):
        occ.run([ckpt_path], tmp_path / "x.json", few, **kw)


def test_completeness_and_marker():
    full = {c: {} for c in occ.CONDITIONS}
    ident = {"path": "outputs/checkpoints/fashiongen/clip_vitb16_strong_category.pt", "sha1": "aa"}
    res = {"full_test": True, "n_test": 10, "runs": {occ.MAIN_RUN: {"checkpoint": ident, "conditions": full}}}
    assert occ.completeness(res, [occ.MAIN_RUN]) == []
    assert occ.completeness(res, [occ.MAIN_RUN], {occ.MAIN_RUN: ident}) == []
    assert "another checkpoint" in occ.completeness(res, [occ.MAIN_RUN], {occ.MAIN_RUN: {**ident, "sha1": "bb"}})[0]
    assert "has no checkpoint" in occ.completeness(res, ["heads_clip_vitb16"])[0]
    assert "heads_clip_vitb16 lacks" in " ".join(occ.completeness(res, [occ.MAIN_RUN, "heads_clip_vitb16"]))
    assert "only 10" in occ.completeness({**res, "full_test": False}, [occ.MAIN_RUN])[0]
    part = {**res, "runs": {occ.MAIN_RUN: {"checkpoint": ident, "conditions": {"clean": {}}}}}
    assert "lacks no_head" in occ.completeness(part, [occ.MAIN_RUN])[0]
    assert occ.marker_path("a/occlusion.json").name == "occlusion.complete"


# ---- scripts/parse_garments.py --------------------------------------------------------------------------------------


def test_parse_garments_keeps_progress_resumes_and_guards_the_full_file(dataset, tmp_path, monkeypatch):
    df, _ = dataset
    script = load_script("parse_garments")
    test = df[df.split == "test"]
    monkeypatch.setattr(occ, "load_parser", lambda device: ("model", "processor"))
    parsed, fail_at = [], [4]

    def fake_parse(model, processor, images, device):
        parsed.append(len(images))
        if len(parsed) == fail_at[0]:
            raise RuntimeError("interrupted")
        return [np.where(np.asarray(im).mean(2) > 240, occ.BACKGROUND, occ.UPPER).astype(np.uint8) for im in images]

    monkeypatch.setattr(occ, "parse_images", fake_parse)
    out = occ.parsing_path("fashiongen", "test")
    assert str(out).startswith(str(tmp_path))
    with pytest.raises(SystemExit, match="--out"):  # a subset never writes the full file (the queue's done marker)
        script.main(["--split", "test", "--limit", "3", "--device", "cpu"])
    args = ["--split", "test", "--batch-size", "2", "--save-every", "4", "--device", "cpu"]
    with pytest.raises(RuntimeError):
        script.main(args)
    assert not out.exists()
    meta, partial = occ.load_parsing(occ.partial_path(out))
    assert len(partial) == 6 and not meta["complete"]  # 2 batches saved on schedule, the third when it failed

    fail_at[0] = 0
    parsed.clear()
    script.main(args)
    meta, maps = occ.load_parsing(out)
    assert sum(parsed) == len(test) - 6 and set(maps) == set(test.image_id) and not occ.partial_path(out).exists()
    assert meta["complete"] and meta["revision"] == occ.PARSER_REVISION and meta["split"] == "test"
    assert all(m.shape == (64, 64) and m.dtype == np.uint8 for m in maps.values())
    parsed.clear()
    script.main(args)  # done: nothing is parsed, the file is left alone
    assert parsed == [] and occ.load_parsing(out)[0]["content_sha1"] == meta["content_sha1"]

    small = tmp_path / "scratch" / "test_parsing.npz"
    script.main(["--split", "test", "--limit", "3", "--device", "cpu", "--out", str(small)])
    assert set(occ.load_parsing(small)[1]) == set(occ.subset(df, "test", 3).image_id)

    occ.save_parsing(small, {}, {**occ.parser_meta("fashiongen"), "revision": "0" * 40})
    with pytest.raises(SystemExit, match="another parser"):
        script.main(["--split", "test", "--limit", "3", "--device", "cpu", "--out", str(small)])
    script.main(["--split", "test", "--limit", "3", "--device", "cpu", "--out", str(small), "--overwrite"])
    assert occ.load_parsing(small)[0]["revision"] == occ.PARSER_REVISION


# ---- scripts/eval_occlusion.py --------------------------------------------------------------------------------------


def test_eval_script_smoke_run_full_run_and_marker(dataset, toy_checkpoint, tmp_path):
    df, parsing = dataset
    ckpt_path, loads, _ = toy_checkpoint
    script = load_script("eval_occlusion")
    (paths.RESULTS_DIR / "fashiongen").mkdir(parents=True)
    (paths.RESULTS_DIR / "fashiongen" / "reference_points.json").write_text(json.dumps({
        "brand/majority_given_category": {"accuracy": 0.3}, "season/majority_given_category": {"accuracy": 0.2},
        "price/median_by_category": {"mdape_pct": 40.0}}))
    common = ["--parsing", str(parsing), "--batch-size", "4", "--num-workers", "0", "--n-boot", "100",
              "--examples", "2"]
    real_out = paths.RESULTS_DIR / "fashiongen" / "occlusion.json"
    with pytest.raises(SystemExit, match="--out"):
        script.main(["--limit", "5", *common])
    with pytest.raises(SystemExit, match="report-dir"):
        script.main(["--limit", "5", "--out", str(tmp_path / "s.json"), "--report-dir", str(script.REPORT_DIR), *common])

    scratch = tmp_path / "scratch"
    problems = script.main(["--limit", "5", "--out", str(scratch / "occlusion.json"), "--report-dir",
                            str(scratch / "report"), *common])
    assert problems == ["only 5 of the test images were evaluated"] and not real_out.exists()
    assert not (scratch / "occlusion.complete").exists()
    for name in ("figures/occlusion.pdf", "figures/occlusion.png", "figures/occlusion_examples_images.png",
                 "tables/occlusion.tex"):
        assert (scratch / "report" / name).exists(), name
    table = (scratch / "report" / "tables" / "occlusion.tex").read_text()
    assert "Fine-tuned + category" in table and "\\emph{No image}" in table and "Brand accuracy by pose" in table

    report = tmp_path / "report"
    assert script.main([*common, "--report-dir", str(report)]) == []  # the full split, every report run: complete
    marker = json.loads(occ.marker_path(real_out).read_text())
    assert marker["runs"] == [occ.MAIN_RUN] and marker["checkpoints"][occ.MAIN_RUN]["sha1"] == \
        occ.file_identity(ckpt_path)["sha1"] and marker["n_test"] == int((df.split == "test").sum())
    assert (report / "figures" / "occlusion.png").exists()

    heads = paths.CHECKPOINTS_DIR / "fashiongen" / "heads_clip_vitb16.pt"
    heads.write_bytes(b"frozen heads")  # a new report run: the old marker no longer certifies all of them
    problems = script.main(["--report-only", *common, "--report-dir", str(report)])
    assert problems == ["heads_clip_vitb16 lacks " + ", ".join(occ.CONDITIONS)]
    assert not occ.marker_path(real_out).exists()
    n = len(loads)
    assert script.main([*common, "--report-dir", str(report)]) == [] and occ.marker_path(real_out).exists()
    assert len(loads) == n + 1  # only the new run was evaluated


# ---- pose analysis from exported scores -----------------------------------------------------------------------------


def export_scores(test: pd.DataFrame, brand_right: np.ndarray) -> tuple[dict, dict]:
    """(meta, arrays) like scores.load: brand right where brand_right, season always right, price 10% too high."""
    y = test.brand.map({c: i for i, c in enumerate(CLASSES["brand"])}).to_numpy()
    prob = np.full((len(test), 3), 0.1)
    prob[np.arange(len(test)), np.where(brand_right, y, (y + 1) % 3)] = 0.8
    s = test.season.map({c: i for i, c in enumerate(CLASSES["season"])}).to_numpy()
    return ({"classes": CLASSES}, {"test_image_id": test.image_id.to_numpy().astype(str), "test_brand_prob": prob,
                                   "test_season_prob": np.eye(2)[s], "test_price_pred": 1.1 * test.price.to_numpy()})


def test_pose_analysis_per_pose_view_and_family(dataset):
    df, _ = dataset
    test = df[df.split == "test"].reset_index(drop=True)
    pose = test.image_id.map(occ.pose_of).to_numpy()
    exports = {"run_a": export_scores(test, pose != 4), "run_b": export_scores(test, pose <= 2)}
    families = {"frozen_image": {"run_c": {}}, "finetuned_category": {"run_a": {}, "run_b": {}}}
    res = occ.pose_analysis(df, families, lambda d, r, s: exports.get(r), {"finetuned_category": "FT"}, n_boot=200)
    assert res["missing_scores"] == ["run_c"] and list(res["families"]) == ["finetuned_category"]
    assert res["n_images"]["pose"] == {"1": 4, "2": 4, "3": 4, "4": 4, "5+": 1}
    a = res["runs"]["run_a"]
    assert [a["pose"][p]["brand_acc"] for p in occ.POSES] == [100, 100, 100, 0, 100]
    assert a["pose"]["4"]["n"] == 4 and a["all"]["season_acc"] == 100
    assert a["all"]["price_mdape"] == pytest.approx(10) and a["all"]["price_within25"] == 100
    assert a["view"]["outfit"]["brand_acc"] == 25 and a["view"]["extra"]["brand_acc"] == 0
    fam = res["families"]["finetuned_category"]
    assert fam["n_seeds"] == 2 and fam["pose"]["3"]["brand_acc"]["mean"] == 50 and fam["pose"]["3"]["brand_acc"]["std"] == 50
    lo, hi = fam["pose"]["3"]["brand_acc_ci95"]
    assert lo <= 50 <= hi
    d = fam["outfit_minus_front"]["brand_acc"]  # outfit shots: 3 wrong in both runs, 1 right in one of them
    assert d["diff"] == pytest.approx(12.5 - 100) and d["ci95"][0] <= d["diff"] <= d["ci95"][1]
    table = occ.pose_table(res)  # by image-id suffix: no outfit-minus-front gap, which is a view breakdown
    assert "FT" in table and "1 front" in table and "mean over 2 training seeds" in table and "interval" not in table
    table = occ.pose_table(res, by="view")  # the report's table: the caption's gaps are between two of its columns
    assert "Test results by view" in table and "View & Front & Side & Back & Outfit & Extra & All" in table
    assert "$-$87.5 brand-accuracy points (95\\% interval" in table and "and 0.0 season-accuracy points" in table
    assert "largest std over seeds" in table
    single = {**res, "families": {"finetuned_category": {**fam, "n_seeds": 1}}}
    table = occ.pose_table(single, by="view")
    assert "one training seed per model" in table and "std" not in table  # never a std over a single run
    with pytest.raises(ValueError, match="by must be"):
        occ.pose_table(res, by="group")


def test_pose_analysis_script_checks_exports_against_result_files(dataset, tmp_path, monkeypatch):
    from thriftfindr import analysis

    df, _ = dataset
    test = df[df.split == "test"].reset_index(drop=True)
    monkeypatch.setattr(analysis, "SCORES_DIR", tmp_path / "outputs" / "scores")
    results = paths.RESULTS_DIR / "fashiongen"
    results.mkdir(parents=True)
    meta, arrays = export_scores(test, test.image_id.map(occ.pose_of).to_numpy() != 4)
    (analysis.SCORES_DIR / "fashiongen").mkdir(parents=True)
    np.savez(analysis.SCORES_DIR / "fashiongen" / f"{occ.MAIN_RUN}.npz", meta=json.dumps(meta), **arrays,
             test_feat=np.zeros((len(test), 4)))
    acc = float((test.image_id.map(occ.pose_of) != 4).mean())
    saved = {"config": {"seed": 0}, "test": {"brand": {"accuracy": acc}, "season": {"accuracy": 1.0}}}
    (results / f"finetune_{occ.MAIN_RUN}.json").write_text(json.dumps(saved))
    (results / "heads_clip_vitb16.json").write_text(json.dumps(saved))  # discovered, but not exported
    script = load_script("pose_analysis")
    table = tmp_path / "tables" / "pose.tex"
    res = script.main(["--table", str(table), "--n-boot", "100"])
    assert json.loads((results / "pose_analysis.json").read_text()) == json.loads(occ.dumps(res))
    assert res["check_vs_result_json"] == {occ.MAIN_RUN: {"brand_acc_diff": 0.0, "season_acc_diff": 0.0}}
    assert res["missing_scores"] == ["heads_clip_vitb16"] and "Fine-tuned CLIP + category" in table.read_text()
    saved["test"]["brand"]["accuracy"] = acc - 0.01  # the export is not the run's: refuse to report it
    (results / f"finetune_{occ.MAIN_RUN}.json").write_text(json.dumps(saved))
    with pytest.raises(SystemExit, match="disagree"):
        script.main(["--table", str(table), "--n-boot", "100"])
