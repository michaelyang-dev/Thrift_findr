"""Shared fixtures: a tiny synthetic Fashion-Gen-like dataset under tmp_path and a tiny stand-in for CLIP, so
training, export and evaluation code runs end to end on the CPU in seconds, with no downloads and no GPU.

No fixture is autouse; a test opts in by naming one. tiny_dataset points every root of thriftfindr.paths, and
the module constants derived from them at import (scores.SCORES_DIR, analysis.SCORES_DIR), into tmp_path, so
nothing a test writes can reach the real data/ or outputs/ folders.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from thriftfindr import paths
from thriftfindr.data import manifest, registry

# The label reader uses Apple Vision by default on macOS; the tests exercise the portable EasyOCR path (with fake
# readers) unless a test sets THRIFTFINDR_OCR itself.
import os  # noqa: E402

os.environ.setdefault("THRIFTFINDR_OCR", "easyocr")

TINY = "tinygen"  # not "fashiongen": even a missed redirect could never overwrite real results
BRANDS = ("Comme des Garcons", "Helmut Lang", "Prada", "Raf Simons")  # 4 > 3 classes, so top-3 accuracy is reported
SEASONS = ("FW2016", "SS2016", "SS2017")
CATEGORIES = ("JACKETS & COATS", "TOPS")

# (brand, season, category) indices of each product; two photos per product, and the product is the split group.
# Train is imbalanced like Fashion-Gen (brands 10/8/8/6 photos), so the class-balanced loss weights are not all 1;
# val and test hold every brand and season.
PRODUCTS = {
    "train": [(0, 0, 0), (0, 1, 1), (0, 2, 0), (0, 0, 1), (0, 1, 0),
              (1, 1, 1), (1, 2, 0), (1, 0, 1), (1, 1, 0),
              (2, 2, 1), (2, 0, 0), (2, 1, 1), (2, 2, 0),
              (3, 0, 1), (3, 1, 0), (3, 2, 1)],
    "val": [(0, 0, 0), (1, 1, 1), (2, 2, 0), (3, 0, 1)],
    "test": [(0, 1, 1), (1, 2, 0), (2, 0, 1), (3, 1, 0)],
}
PALETTE = ((200, 60, 60), (60, 160, 70), (60, 80, 200), (210, 190, 60))  # one colour per brand
BASE_PRICE = (650.0, 420.0, 900.0, 380.0)  # USD per brand; jackets cost twice as much as tops


def photo(brand: int, season: int, seed: int, size: int = 64) -> Image.Image:
    """Brand sets the colour and season the stripe direction (so there is something to learn); seeded noise
    makes every photo different."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    stripes = np.sin((xx, yy, xx + yy)[season] * 0.8) > 0
    img = np.asarray(PALETTE[brand]) * (0.55 + 0.45 * stripes[..., None]) + rng.normal(0, 15, (size, size, 3))
    return Image.fromarray(img.clip(0, 255).astype(np.uint8))


def build_manifest(root: Path) -> pd.DataFrame:
    """Write the photos under root/images and return their manifest rows (48 images, 24 products)."""
    (root / "images").mkdir(parents=True, exist_ok=True)
    rows, rng = [], np.random.default_rng(0)
    for split, products in PRODUCTS.items():
        for b, s, c in products:
            pid = f"p{len(rows) // 2:02d}"
            price = round(BASE_PRICE[b] * (2.0 if c == 0 else 1.0) * rng.uniform(0.85, 1.15), 2)
            for shot in range(2):
                image_id = f"{pid}_{shot}"
                photo(b, s, seed=len(rows)).save(root / "images" / f"{image_id}.jpg", quality=90)
                rows.append({"image_id": image_id, "path": f"images/{image_id}.jpg", "dataset": TINY,
                             "brand": BRANDS[b], "era": SEASONS[s][2:], "group_id": pid, "split": split,
                             "subline": "", "year": int(SEASONS[s][2:]), "season": SEASONS[s], "price": price,
                             "category": CATEGORIES[c], "product_id": pid})
    return pd.DataFrame(rows)


@dataclass
class TinyData:
    """The tiny dataset of one test: its name, tmp_path, the manifest as manifest.load returns it, and
    use_outputs to give a run a fresh outputs folder."""

    name: str
    tmp: Path
    df: pd.DataFrame
    monkeypatch: pytest.MonkeyPatch

    @property
    def root(self) -> Path:
        return paths.dataset_dir(self.name)

    def part(self, split: str) -> pd.DataFrame:
        return self.df[self.df.split == split].reset_index(drop=True)

    def use_outputs(self, folder: str = "outputs") -> Path:
        """Point every output root (features, checkpoints, results, scores) at tmp/folder, e.g. to keep two
        runs of one configuration, which share file names, apart."""
        out = self.tmp / folder
        self.monkeypatch.setattr(paths, "OUTPUTS_DIR", out)
        for attr, sub in (("FEATURES_DIR", "features"), ("CHECKPOINTS_DIR", "checkpoints"),
                          ("RESULTS_DIR", "results"), ("FIGURES_DIR", "figures")):
            self.monkeypatch.setattr(paths, attr, out / sub)
        for module in ("thriftfindr.scores", "thriftfindr.analysis"):
            self.monkeypatch.setattr(sys.modules[module], "SCORES_DIR", out / "scores")
        return out


@pytest.fixture
def tiny_dataset(tmp_path, monkeypatch) -> TinyData:
    """48 synthetic 64 x 64 JPEGs of 24 products: 4 brands, 3 seasons, 2 categories (one with an ampersand,
    like JACKETS & COATS), positive prices, 32/8/8 train/val/test photos grouped by product; registered as a
    dataset (tasks brand + season, price regressed, category an input) with all paths under tmp_path and the
    device forced to the CPU."""
    from thriftfindr import analysis, scores  # noqa: F401  (imported before paths are patched: they copy them)

    monkeypatch.setenv("THRIFTFINDR_DEVICE", "cpu")
    monkeypatch.setattr(paths, "DATA_ROOT", tmp_path / "data")
    monkeypatch.setattr(paths, "RAW_DIR", tmp_path / "data" / "raw")
    monkeypatch.setattr(paths, "PROCESSED_DIR", tmp_path / "data" / "processed")
    monkeypatch.setitem(registry.DATASETS, TINY, registry.DatasetSpec(
        TINY, ("brand", "season"), "tiny synthetic stand-in for Fashion-Gen", hflip=True, price_col="price",
        regress=("price",), inputs=("category",)))
    df = build_manifest(paths.dataset_dir(TINY))
    manifest.save(df, TINY)
    assert manifest.validate(df, paths.dataset_dir(TINY)) == []
    data = TinyData(TINY, tmp_path, manifest.load(TINY), monkeypatch)
    data.use_outputs("outputs")
    return data


class TinyEncoder(nn.Module):
    """Stands in for CLIP ViT-B/16: a strided 3 x 3 convolution, 4 x 4 average pooling and a linear map to
    `dim` features. Its weights are seeded, so every load gives the same 'pretrained' encoder (as cached
    features assume), and building it leaves the global RNG alone; no BatchNorm, like CLIP."""

    def __init__(self, dim: int = 768, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.conv = nn.Parameter(torch.randn(8, 3, 3, 3, generator=g) / 5)
        self.proj = nn.Parameter(torch.randn(dim, 8 * 16, generator=g) / 11)
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(F.conv2d(x, self.conv, stride=2, padding=1))
        return F.linear(F.adaptive_avg_pool2d(h, 4).flatten(1), self.proj, self.bias)


@pytest.fixture
def tiny_encoder(monkeypatch):
    """TinyEncoder in place of every pretrained backbone (finetune, features and robustness load encoders
    through their own `load_encoder` name), 32 px crops for clip_vitb16 (feature size stays 768), the CPU,
    and one intra-op thread (the tensors are tiny, and a GPU job may need the cores). Yields the class."""
    from thriftfindr import features, finetune
    from thriftfindr.models import backbones

    monkeypatch.setenv("THRIFTFINDR_DEVICE", "cpu")
    for module in (finetune, features, sys.modules.get("thriftfindr.robustness")):
        if module is not None:
            monkeypatch.setattr(module, "load_encoder", lambda name: TinyEncoder(backbones.BACKBONES[name].feat_dim))
    monkeypatch.setitem(backbones.BACKBONES, "clip_vitb16",
                        replace(backbones.BACKBONES["clip_vitb16"], resize=32, crop=32))
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield TinyEncoder
    torch.set_num_threads(threads)


@pytest.fixture
def tiny_features(tiny_dataset, tiny_encoder) -> Path:
    """Cached frozen clip_vitb16 (TinyEncoder) features of every tiny image, as scripts/extract_features.py
    writes them."""
    from thriftfindr import features

    return features.extract(tiny_dataset.name, "clip_vitb16", batch_size=16, num_workers=0)
