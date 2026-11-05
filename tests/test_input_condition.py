"""Training and evaluating on photos under an occlusion condition (FinetuneConfig.input_condition).

The tiny dataset gets fake label maps: the centre of every photo is the garment (upper-clothes), the rest is
background, so garment_only must replace the border with the photo's background colour.
"""

import json
import pickle

import numpy as np
import pytest
import torch
from PIL import Image

from thriftfindr import finetune, occlusion, paths
from thriftfindr.data import manifest
from thriftfindr.data.dataset import ManifestDataset
from thriftfindr.finetune import FinetuneConfig

SIZE = 64
INNER = slice(16, 48)


def fake_maps(df) -> dict[str, np.ndarray]:
    m = np.zeros((SIZE, SIZE), np.uint8)
    m[INNER, INNER] = occlusion.UPPER
    return {i: m.copy() for i in df.image_id}


@pytest.fixture
def parsed(tiny_dataset):
    for s in manifest.SPLITS:
        occlusion.save_parsing(occlusion.parsing_path(tiny_dataset.name, s), fake_maps(tiny_dataset.part(s)),
                               occlusion.parser_meta(tiny_dataset.name))
    return tiny_dataset


def condition_fn(data, split="train"):
    return occlusion.ConditionFn("garment_only", occlusion.parsing_path(data.name, split),
                                 dict(zip(data.df.image_id, data.df.category)))


def test_condition_fn_keeps_only_the_garment(parsed):
    row = parsed.part("train").iloc[0]
    img = Image.open(paths.dataset_dir(parsed.name) / row.path).convert("RGB")
    out = np.asarray(condition_fn(parsed)(row.image_id, img))
    raw = np.asarray(img)
    border = np.ones((SIZE, SIZE), bool)
    border[13:51, 13:51] = False  # the garment dilated by DILATE_PX = 3 stays
    # Every removed pixel has the same fill colour (the median of the background pixels of the original).
    assert len(np.unique(out[border].reshape(-1, 3), axis=0)) == 1
    assert np.array_equal(out[20:44, 20:44], raw[20:44, 20:44])


def test_condition_fn_is_picklable_and_lazy(parsed):
    fn = condition_fn(parsed)
    row = parsed.part("train").iloc[0]
    img = Image.open(paths.dataset_dir(parsed.name) / row.path).convert("RGB")
    first = np.asarray(fn(row.image_id, img))
    copy = pickle.loads(pickle.dumps(fn))  # what a spawned DataLoader worker gets
    assert copy.store._data is None
    assert np.array_equal(np.asarray(copy(row.image_id, img)), first)


def test_dataset_applies_the_hook_before_the_transform(parsed):
    part = parsed.part("val")
    seen = []

    def transform(img):
        seen.append(np.asarray(img))
        return torch.zeros(1)

    ds = ManifestDataset(part, paths.dataset_dir(parsed.name), transform, image_fn=condition_fn(parsed, "val"))
    ds[0]
    assert len(np.unique(seen[0][:8, :8].reshape(-1, 3), axis=0)) == 1  # the corner is filled


def test_missing_label_maps_name_the_parse_command(tiny_dataset):
    with pytest.raises(FileNotFoundError, match="parse_garments"):
        condition_fn(tiny_dataset)


def test_unknown_or_clean_condition_is_refused(parsed):
    for bad in ("clean", "garment"):
        with pytest.raises(ValueError):
            occlusion.ConditionFn(bad, occlusion.parsing_path(parsed.name, "train"), {})


def test_run_name_and_training_under_a_condition(parsed, tiny_encoder):
    plain = FinetuneConfig(dataset=parsed.name, backbone="clip_vitb16", tag="category")
    cfg = FinetuneConfig(dataset=parsed.name, backbone="clip_vitb16", epochs=2, warmup_epochs=1, batch_size=8,
                         num_workers=0, input_condition="garment_only", tag="category")
    assert plain.run_name == "clip_vitb16_strong_category"  # existing runs keep their names
    assert cfg.run_name == "clip_vitb16_strong_epochs2_batch_size8_garmentonly_category"
    results = finetune.train(cfg)
    assert results["config"]["input_condition"] == "garment_only"
    saved = json.loads((paths.RESULTS_DIR / parsed.name / f"finetune_{cfg.run_name}.json").read_text())
    assert saved["test"]["brand"]["n"] == len(parsed.part("test"))
    assert (paths.CHECKPOINTS_DIR / parsed.name / f"{cfg.run_name}.pt").exists()
