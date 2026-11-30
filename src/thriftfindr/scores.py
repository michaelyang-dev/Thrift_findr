"""Full predictions and embeddings of a checkpoint, saved once and shared by every later analysis.

export(checkpoint) runs a frozen-heads or fine-tuned checkpoint over the requested splits and writes
outputs/scores/<dataset>/<run>.npz with, per split s:

    s_image_id     image ids, in manifest row order within the split
    s_feat         encoder feature f(x) (768-d for CLIP ViT-B/16), before the category conditioning
    s_cond_feat    the feature after FiLM conditioning on the inputs (equal to s_feat without inputs)
    s_<task>_prob  softmax probabilities per class task (columns follow `classes`)
    s_<col>_pred   regression predictions in original units (price in USD)

plus `meta`, a JSON string with run, dataset, backbone, classes, inputs and regression stats.
Frozen-heads checkpoints reuse the cached frozen features (outputs/features), which are exactly the
pretrained encoder's output, so they export in seconds; fine-tuned checkpoints run the encoder.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from thriftfindr import features, paths
from thriftfindr.data import manifest
from thriftfindr.data.dataset import ManifestDataset
from thriftfindr.data.transforms import eval_transform
from thriftfindr.finetune import load_checkpoint
from thriftfindr.models.backbones import BACKBONES, default_device

SCORES_DIR = paths.OUTPUTS_DIR / "scores"


def scores_path(dataset: str, run: str) -> Path:
    return SCORES_DIR / dataset / f"{run}.npz"


def _input_tensors(part: pd.DataFrame, vocab: dict[str, list[str]]) -> dict[str, torch.Tensor]:
    return {c: torch.as_tensor(part[c].map({v: i for i, v in enumerate(values)}).to_numpy().copy())
            for c, values in vocab.items()}


def _collect(model, batches, stats: dict, device) -> dict[str, np.ndarray]:
    """batches yields (encoder feature or image batch, input index dict, is_feature)."""
    out: dict[str, list] = {}
    model.eval()
    with torch.inference_mode():
        for x, inputs, is_feature in batches:
            x = x.to(device)
            inputs = {c: v.to(device) for c, v in inputs.items()}
            f = x if is_feature else model.encoder(x)
            g = model.condition(f, inputs)
            for t, o in model.heads_forward(g, f).items():
                if t in model.regress:
                    s = stats[t]
                    out.setdefault(f"{t}_pred", []).append(np.exp(s["mean"] + s["std"] * o.float().cpu().numpy()))
                else:
                    out.setdefault(f"{t}_prob", []).append(o.float().softmax(-1).cpu().numpy())
            out.setdefault("feat", []).append(f.float().cpu().numpy())
            out.setdefault("cond_feat", []).append(g.float().cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


def export(checkpoint, splits=("train", "val", "test"), batch_size: int = 128, num_workers: int = 4,
           run: str | None = None, overwrite: bool = False) -> Path:
    checkpoint = Path(checkpoint)
    run = run or checkpoint.stem
    cfg = torch.load(checkpoint, map_location="cpu", weights_only=False)["config"]
    dataset, backbone = cfg["dataset"], cfg["backbone"]
    out_path = scores_path(dataset, run)
    if out_path.exists() and not overwrite:
        return out_path
    # Frozen heads run on the cached features (exactly the pretrained encoder's output): no encoder needed.
    frozen = cfg.get("frozen_backbone", False) and features.features_path(dataset, backbone).exists()
    device = default_device()
    model, ckpt = load_checkpoint(checkpoint, device, encoder=torch.nn.Identity() if frozen else None)
    classes, vocab, stats = ckpt["classes"], ckpt.get("inputs", {}), ckpt.get("regress", {})
    df = manifest.load(dataset)
    arrays: dict[str, np.ndarray] = {}
    for s in splits:
        part = df[df.split == s].reset_index(drop=True)
        if frozen:
            X = torch.as_tensor(features.load(dataset, backbone, part))
            idx = _input_tensors(part, vocab)
            batches = ((X[i:i + 1024], {c: v[i:i + 1024] for c, v in idx.items()}, True)
                       for i in range(0, len(X), 1024))
        else:
            ds = ManifestDataset(part, paths.dataset_dir(dataset), eval_transform(BACKBONES[backbone]), vocab)
            loader = DataLoader(ds, batch_size=batch_size, num_workers=num_workers)
            batches = ((x, {c: ys[c] for c in vocab}, False)
                       for x, ys in tqdm(loader, desc=f"export {run} {s}", unit="batch"))
        for k, v in _collect(model, batches, stats, device).items():
            arrays[f"{s}_{k}"] = v.astype(np.float32)
        arrays[f"{s}_image_id"] = part.image_id.to_numpy().astype(str)
    meta = {"run": run, "dataset": dataset, "backbone": backbone, "checkpoint": str(checkpoint),
            "frozen_backbone": bool(cfg.get("frozen_backbone", False)), "classes": classes, "inputs": vocab,
            "regress": stats, "splits": list(splits), "config": cfg}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.stem + ".tmp.npz")
    np.savez(tmp, meta=json.dumps(meta), **arrays)
    tmp.replace(out_path)
    return out_path


def load(dataset: str, run: str) -> tuple[dict, dict[str, np.ndarray]]:
    """(meta, arrays) of an exported run; arrays keys as in the module docstring."""
    data = np.load(scores_path(dataset, run), allow_pickle=False)
    meta = json.loads(str(data["meta"]))
    return meta, {k: data[k] for k in data.files if k != "meta"}
