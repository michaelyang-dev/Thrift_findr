"""Exported predictions and embeddings (thriftfindr.scores), which every later analysis reads instead of
re-running a model: the fast path of frozen heads on cached features, the encoder path (fine-tuned
checkpoints, or frozen heads without cached features), the file format, load() and overwrite semantics.
Runs on conftest.py's tiny dataset and stand-in encoder: CPU only, a few seconds.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from thriftfindr import features, finetune, heads, paths, scores
from thriftfindr.data import manifest

SPLITS = manifest.SPLITS
KEYS = ("image_id", "feat", "cond_feat", "brand_prob", "season_prob", "price_pred")


def train_heads(data, **kw) -> Path:
    """Checkpoint of heads trained on the cached frozen features (as scripts/train_heads.py does)."""
    cfg = heads.HeadsConfig(dataset=data.name, epochs=10, batch_size=16, **kw)
    heads.train(cfg)
    return paths.CHECKPOINTS_DIR / data.name / f"{cfg.run_name}.pt"


def exported(data, checkpoint: Path, **kw) -> tuple[dict, dict[str, np.ndarray]]:
    path = scores.export(checkpoint, num_workers=0, **kw)
    return scores.load(data.name, path.stem)


def check_format(meta: dict, arrays: dict[str, np.ndarray], data) -> None:
    """Keys, shapes, dtypes and row order per split; probabilities sum to 1, prices are positive."""
    assert set(arrays) == {f"{s}_{k}" for s in meta["splits"] for k in KEYS}
    assert meta["classes"] == {t: sorted(data.df[t].unique()) for t in ("brand", "season")}
    for s in meta["splits"]:
        part = data.part(s)
        ids = arrays[f"{s}_image_id"]
        assert ids.dtype.kind == "U" and list(ids) == list(part.image_id)  # manifest row order within the split
        for k in ("feat", "cond_feat"):
            assert arrays[f"{s}_{k}"].shape == (len(part), 768) and arrays[f"{s}_{k}"].dtype == np.float32
        for t, names in meta["classes"].items():
            p = arrays[f"{s}_{t}_prob"]
            assert p.shape == (len(part), len(names)) and p.dtype == np.float32 and (p >= 0).all()
            np.testing.assert_allclose(p.sum(1), 1, atol=1e-5)
        price = arrays[f"{s}_price_pred"]
        assert price.shape == (len(part),) and price.dtype == np.float32 and (price > 0).all()


def check_matches_run(arrays: dict[str, np.ndarray], meta: dict, csv: Path) -> None:
    """The exported test scores are the ones the run itself evaluated: same labels, confidences and prices as
    its predictions CSV."""
    pred = pd.read_csv(csv, keep_default_na=False)
    assert list(pred.image_id) == list(arrays["test_image_id"])
    for t, names in meta["classes"].items():
        p = arrays[f"test_{t}_prob"]
        assert list(np.asarray(names)[p.argmax(1)]) == list(pred[f"{t}_pred"])
        np.testing.assert_allclose(p.max(1), pred[f"{t}_conf"], rtol=1e-5)
    np.testing.assert_allclose(arrays["test_price_pred"], pred.price_pred, rtol=1e-6, atol=0.005)  # CSV: cents


def test_frozen_heads_export_reads_the_cached_features(tiny_dataset, tiny_features, monkeypatch):
    ckpt = train_heads(tiny_dataset)
    monkeypatch.setattr(finetune, "load_encoder", lambda name: pytest.fail("the cached-feature path built an encoder"))
    monkeypatch.setattr(scores, "ManifestDataset", lambda *a, **k: pytest.fail("the cached-feature path read images"))
    path = scores.export(ckpt, num_workers=0)
    assert path == paths.OUTPUTS_DIR / "scores" / tiny_dataset.name / f"{ckpt.stem}.npz"
    meta, arrays = scores.load(tiny_dataset.name, ckpt.stem)
    check_format(meta, arrays, tiny_dataset)
    saved = torch.load(ckpt, weights_only=False)
    assert meta == {"run": ckpt.stem, "dataset": tiny_dataset.name, "backbone": "clip_vitb16", "checkpoint": str(ckpt),
                    "frozen_backbone": True, "classes": saved["classes"], "inputs": saved["inputs"],
                    "regress": saved["regress"], "splits": list(SPLITS), "config": saved["config"]}
    assert meta["inputs"] == {"category": sorted(tiny_dataset.df.category.unique())}
    for s in SPLITS:
        np.testing.assert_array_equal(arrays[f"{s}_feat"], features.load(tiny_dataset.name, "clip_vitb16",
                                                                          tiny_dataset.part(s)))
    assert not np.allclose(arrays["test_cond_feat"], arrays["test_feat"])  # conditioned on the category
    check_matches_run(arrays, meta, paths.RESULTS_DIR / tiny_dataset.name / "predictions" / f"{ckpt.stem}.csv")


def test_frozen_heads_without_cached_features_run_the_pretrained_encoder(tiny_dataset, tiny_features):
    ckpt = train_heads(tiny_dataset)
    _, cached = exported(tiny_dataset, ckpt, run="cached")
    tiny_features.rename(tiny_features.with_name("elsewhere.npz"))
    meta, arrays = exported(tiny_dataset, ckpt, run="images")
    assert meta["run"] == "images" and meta["frozen_backbone"]
    check_format(meta, arrays, tiny_dataset)
    assert set(arrays) == set(cached)
    for k, v in cached.items():  # the cached features are exactly the pretrained encoder's output
        if k.endswith("image_id"):
            np.testing.assert_array_equal(arrays[k], v)
        else:
            np.testing.assert_allclose(arrays[k], v, rtol=1e-4, atol=1e-5)


def test_fine_tuned_export_runs_its_own_encoder(tiny_dataset, tiny_features, monkeypatch):
    cfg = finetune.FinetuneConfig(dataset=tiny_dataset.name, backbone="clip_vitb16", epochs=2, batch_size=8,
                                  num_workers=0)
    with monkeypatch.context() as m:  # keep the last epoch, whose encoder is fine-tuned, whatever 8 photos say
        epoch = iter(range(10))
        m.setattr(finetune, "selection_score", lambda *args: float(next(epoch)))
        finetune.train(cfg)
    ckpt = paths.CHECKPOINTS_DIR / cfg.dataset / f"{cfg.run_name}.pt"
    pretrained = features.load(tiny_dataset.name, "clip_vitb16", tiny_dataset.part("test"))
    monkeypatch.setattr(features, "load", lambda *a: pytest.fail("a fine-tuned model used the pretrained features"))
    meta, arrays = exported(tiny_dataset, ckpt)
    assert not meta["frozen_backbone"] and meta["config"] == asdict(cfg)
    check_format(meta, arrays, tiny_dataset)
    check_matches_run(arrays, meta, paths.RESULTS_DIR / cfg.dataset / "predictions" / f"finetune_{cfg.run_name}.csv")
    assert np.abs(arrays["test_feat"] - pretrained).max() > 1e-6  # the fine-tuned encoder's features


def test_image_only_export_has_unconditioned_features(tiny_dataset, tiny_features):
    ckpt = train_heads(tiny_dataset, ignore_inputs=True)
    meta, arrays = exported(tiny_dataset, ckpt)
    assert ckpt.stem.endswith("_noinputs") and meta["inputs"] == {}
    check_format(meta, arrays, tiny_dataset)
    for s in SPLITS:
        np.testing.assert_array_equal(arrays[f"{s}_cond_feat"], arrays[f"{s}_feat"])


def test_load_round_trip_and_overwrite(tiny_dataset, tiny_features, monkeypatch):
    ckpt = train_heads(tiny_dataset)
    path = scores.export(ckpt, num_workers=0)
    meta, arrays = scores.load(tiny_dataset.name, ckpt.stem)
    with np.load(path, allow_pickle=False) as raw:  # plain arrays and a JSON string: no pickles needed
        assert set(raw.files) == {"meta", *arrays} and json.loads(str(raw["meta"])) == meta
        for k, v in arrays.items():
            np.testing.assert_array_equal(raw[k], v)

    before = path.read_bytes()  # an existing export is returned as it is, without even loading the checkpoint
    with monkeypatch.context() as m:
        m.setattr(scores, "load_checkpoint", lambda *a, **k: pytest.fail("re-exported without overwrite=True"))
        assert scores.export(ckpt, num_workers=0) == path
    assert path.read_bytes() == before

    saved = torch.load(ckpt, weights_only=False)  # a brand head that always says the first brand
    saved["state_dict"]["heads.brand.1.weight"].zero_()
    saved["state_dict"]["heads.brand.1.bias"].copy_(torch.tensor([5.0, 0.0, 0.0, 0.0]))
    torch.save(saved, ckpt)
    assert scores.export(ckpt, num_workers=0, overwrite=True) == path
    _, again = scores.load(tiny_dataset.name, ckpt.stem)
    for s in SPLITS:
        assert (again[f"{s}_brand_prob"].argmax(1) == 0).all()
        np.testing.assert_array_equal(again[f"{s}_season_prob"], arrays[f"{s}_season_prob"])
    assert sorted(p.name for p in path.parent.iterdir()) == [path.name]  # no temporary file left behind

    meta, arrays = exported(tiny_dataset, ckpt, splits=("test",), run="test_only")
    assert meta["splits"] == ["test"] and meta["run"] == "test_only"
    assert set(arrays) == {f"test_{k}" for k in KEYS}


def test_export_script_writes_the_scores_of_each_checkpoint(tiny_dataset, tiny_features, monkeypatch, capsys):
    """scripts/export_predictions.py, as the queue's export jobs call it."""
    ckpts = [train_heads(tiny_dataset), train_heads(tiny_dataset, ignore_inputs=True)]
    spec = importlib.util.spec_from_file_location("export_script", paths.REPO_ROOT / "scripts" / "export_predictions.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    monkeypatch.setattr(sys, "argv", ["export_predictions.py", *map(str, ckpts), "--num-workers", "0"])
    capsys.readouterr()
    script.main()
    printed = capsys.readouterr().out.split()
    assert printed == [str(scores.scores_path(tiny_dataset.name, c.stem)) for c in ckpts]
    for c in ckpts:
        meta, arrays = scores.load(tiny_dataset.name, c.stem)
        check_format(meta, arrays, tiny_dataset)
