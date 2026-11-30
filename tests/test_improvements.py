"""The improvement experiments' training options: category only for some heads (film_tasks), occlusion
augmentation (shoot_aug / head_aug), balanced sampling (sampler) and their run names."""

import json
import random

import numpy as np
import pytest
import torch
from PIL import Image

from thriftfindr import finetune, occlusion, paths
from thriftfindr.data import manifest
from thriftfindr.finetune import FinetuneConfig, MultiTaskModel

from test_input_condition import fake_maps


@pytest.fixture
def parsed(tiny_dataset):
    for s in manifest.SPLITS:
        occlusion.save_parsing(occlusion.parsing_path(tiny_dataset.name, s), fake_maps(tiny_dataset.part(s)),
                               occlusion.parser_meta(tiny_dataset.name))
    return tiny_dataset


def test_run_names_of_the_new_options():
    base = dict(dataset="fashiongen", backbone="clip_vitb16", tag="category")
    assert FinetuneConfig(**base).run_name == "clip_vitb16_strong_category"
    assert FinetuneConfig(**base, film_tasks="price").run_name == "clip_vitb16_strong_filmprice_category"
    assert FinetuneConfig(**base, shoot_aug=0.3, head_aug=0.2).run_name == \
        "clip_vitb16_strong_shootaug0.3_headaug0.2_category"
    assert FinetuneConfig(**base, sampler="brand").run_name == "clip_vitb16_strong_sampbrand_category"
    assert FinetuneConfig(**base, epochs=16).run_name == "clip_vitb16_strong_epochs16_category"
    assert FinetuneConfig(**base, grad_ckpt=True).run_name == "clip_vitb16_strong_category"  # runtime only


def test_film_tasks_route_the_unconditioned_feature_to_the_other_heads():
    torch.manual_seed(0)
    m = MultiTaskModel("clip_vitb16", {"brand": 3, "season": 2}, ("price",), {"category": 4},
                       encoder=torch.nn.Identity(), film_tasks=("price",))
    with torch.no_grad():
        m.film["category"].weight.normal_()  # a non-trivial conditioning
    f = torch.randn(5, 768)
    c = {"category": torch.tensor([0, 1, 2, 3, 0])}
    m.eval()
    out = m(f, c)
    g = m.condition(f, c)
    assert torch.allclose(out["brand"], m.heads["brand"](f)) and torch.allclose(out["season"], m.heads["season"](f))
    assert torch.allclose(out["price"], m.heads["price"](g).squeeze(-1))
    with pytest.raises(ValueError):
        m.heads_forward(g)  # brand needs f


def test_random_condition_fn_applies_each_condition_at_its_rate(parsed):
    row = parsed.part("train").iloc[0]
    img = Image.open(paths.dataset_dir(parsed.name) / row.path).convert("RGB")
    fn = occlusion.RandomConditionFn({"garment_only": 0.5, "no_head": 0.0},
                                     occlusion.parsing_path(parsed.name, "train"),
                                     dict(zip(parsed.df.image_id, parsed.df.category)))
    random.seed(0)
    raw = np.asarray(img)
    changed = [not np.array_equal(np.asarray(fn(row.image_id, img)), raw) for _ in range(400)]
    assert 0.4 < np.mean(changed) < 0.6
    with pytest.raises(ValueError):
        occlusion.RandomConditionFn({"garment_only": 0.7, "no_head": 0.6}, occlusion.parsing_path(parsed.name, "train"), {})


def test_training_with_augmentation_sampler_and_film_tasks(parsed, tiny_encoder):
    cfg = FinetuneConfig(dataset=parsed.name, backbone="clip_vitb16", epochs=2, warmup_epochs=1, batch_size=8,
                         num_workers=0, tag="category", film_tasks="price", shoot_aug=0.3, head_aug=0.2,
                         sampler="brand")
    results = finetune.train(cfg)
    assert results["config"]["film_tasks"] == "price" and results["config"]["sampler"] == "brand"
    saved = json.loads((paths.RESULTS_DIR / parsed.name / f"finetune_{cfg.run_name}.json").read_text())
    assert saved["test"]["brand"]["n"] == len(parsed.part("test"))
    model, ckpt = finetune.load_checkpoint(paths.CHECKPOINTS_DIR / parsed.name / f"{cfg.run_name}.pt", "cpu")
    assert model.film_tasks == ("price",)
