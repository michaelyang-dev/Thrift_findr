"""Fine-tune a pretrained backbone with one linear head per task: cross-entropy for class tasks, and
smooth-L1 on the standardized log value for regression columns (price), so the price loss is
relative: being $100 off on a $200 shirt costs as much as $1000 off on a $2000 coat.

Schedule: the first `warmup_epochs` train only the heads on a frozen backbone, then everything is
unfrozen with a 50x smaller backbone learning rate (linear probe then fine-tune, which Kumar et al.
2022 show distorts pretrained features less than fine-tuning from a random head). The epoch with
the best mean validation score (macro-F1 per class task, share within 25% per regression column) is
kept and evaluated once on the test split.
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from thriftfindr import evaluation, paths
from thriftfindr.data import manifest, registry
from thriftfindr.data.dataset import ManifestDataset, label_maps
from thriftfindr.data.transforms import eval_transform, seed_worker, train_transform
from thriftfindr.models.backbones import BACKBONES, default_device, load_encoder


@dataclass
class FinetuneConfig:
    dataset: str
    backbone: str = "dinov2_vits14"
    aug: str = "strong"  # none | light | strong (see data/transforms.py)
    epochs: int = 8
    warmup_epochs: int = 1
    batch_size: int = 64
    lr_head: float = 1e-3
    lr_backbone: float = 2e-5
    weight_decay: float = 0.05
    label_smoothing: float = 0.1
    regress_weight: float = 1.0  # weight of each regression loss relative to one cross-entropy
    probe_init: bool = False  # start each head from the fitted linear probe on cached frozen features
    ignore_inputs: bool = False  # ablation: image only, without the dataset's input columns (e.g. category)
    # Train and evaluate on photos under an occlusion condition (thriftfindr.occlusion.CONDITIONS), e.g.
    # garment_only: everything but the item's garment replaced by the studio background (needs the label maps
    # of every split from scripts/parse_garments.py). Empty: the photos as they are.
    input_condition: str = ""
    # Which heads see the category-conditioned feature g (comma-separated tasks, e.g. "price"); the other heads
    # get the encoder feature f. Empty: every head (the original model).
    film_tasks: str = ""
    # Training-only occlusion augmentation (needs the train label maps): each training photo is replaced by its
    # garment-only version with probability shoot_aug, else its head is painted out with probability head_aug,
    # so the model cannot rely on the photo shoot alone. Validation and test photos are unchanged.
    shoot_aug: float = 0.0
    head_aug: float = 0.0
    # "brand": draw training photos with probability inversely proportional to their house's count (balanced
    # batches) and drop the brand loss's class weights, which would otherwise correct twice. "": shuffle.
    sampler: str = ""
    num_workers: int = 6
    seed: int = 0
    tag: str = ""
    # Not part of the run name: they change speed and memory, not the method.
    amp: str = "none"  # none | bf16: autocast the forward pass (MPS / CUDA) to save memory and time
    # Split each batch into this many chunks: less memory, and the same update up to other dropout masks and
    # the class-weighted loss being normalized per chunk instead of per batch (a few % per sample).
    grad_accum: int = 1
    resume: bool = True  # continue from the run's last finished epoch if a resume file exists
    grad_ckpt: bool = False  # gradient checkpointing in the encoder: less memory, slower (large backbones)

    @property
    def run_name(self) -> str:
        """backbone_aug plus every setting that differs from the defaults, so variants never share files."""
        default = FinetuneConfig(dataset=self.dataset)
        parts = [self.backbone, self.aug]
        parts += [f"{f}{getattr(self, f)}" for f in ("epochs", "warmup_epochs", "batch_size", "lr_head",
                                                     "lr_backbone", "weight_decay", "label_smoothing",
                                                     "regress_weight", "seed")
                  if getattr(self, f) != getattr(default, f)]
        if self.probe_init:
            parts.append("probeinit")
        if self.ignore_inputs:
            parts.append("noinputs")
        if self.input_condition:
            parts.append(self.input_condition.replace("_", ""))
        if self.film_tasks:
            parts.append("film" + self.film_tasks.replace(",", ""))
        if self.shoot_aug:
            parts.append(f"shootaug{self.shoot_aug:g}")
        if self.head_aug:
            parts.append(f"headaug{self.head_aug:g}")
        if self.sampler:
            parts.append(f"samp{self.sampler}")
        if self.tag:
            parts.append(self.tag)
        return "_".join(parts)


class MultiTaskModel(nn.Module):
    """Encoder, then one linear head per task. Categorical inputs (e.g. the garment category) condition
    the image feature by FiLM, f * (1 + gamma[c]) + beta[c] (Perez et al. 2018), so each category can
    reweight which visual features the heads use; gamma and beta start at zero, i.e. image only."""

    def __init__(self, backbone: str, n_classes: dict[str, int], regress=(), inputs: dict[str, int] | None = None,
                 dropout: float = 0.1, encoder: nn.Module | None = None, film_tasks=()):
        super().__init__()
        self.film_tasks = tuple(film_tasks)  # heads that see g; empty: all
        self.encoder = encoder if encoder is not None else load_encoder(backbone)  # nn.Identity() on cached features
        self.regress = tuple(regress)
        self.inputs = tuple(inputs or {})
        dim = BACKBONES[backbone].feat_dim
        self.film = nn.ModuleDict({c: nn.Embedding(n, 2 * dim) for c, n in (inputs or {}).items()})
        for emb in self.film.values():
            nn.init.zeros_(emb.weight)
        outputs = {**n_classes, **{t: 1 for t in self.regress}}
        self.heads = nn.ModuleDict({t: nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, n))
                                    for t, n in outputs.items()})

    def condition(self, f: torch.Tensor, inputs: dict[str, torch.Tensor] | None = None) -> torch.Tensor:
        """Apply the FiLM conditioning of every input column to encoder features."""
        for c in self.inputs:
            gamma, beta = self.film[c](inputs[c]).chunk(2, dim=-1)
            f = f * (1 + gamma) + beta
        return f

    def heads_forward(self, g: torch.Tensor, f: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Head outputs from the conditioned feature g; heads outside film_tasks use the encoder feature f
        (which must then be given)."""
        out = {}
        for t, head in self.heads.items():
            x = g if not self.film_tasks or t in self.film_tasks else f
            if x is None:
                raise ValueError(f"head {t} uses the encoder feature: pass f to heads_forward")
            out[t] = head(x).squeeze(-1) if t in self.regress else head(x)
        return out

    def forward(self, x: torch.Tensor, inputs: dict[str, torch.Tensor] | None = None,
                return_features: bool = False):
        """Task outputs; with return_features also the encoder feature f and the conditioned feature g."""
        f = self.encoder(x)
        g = self.condition(f, inputs)
        out = self.heads_forward(g, f)
        return (out, f, g) if return_features else out


def load_checkpoint(path, device=None, encoder: nn.Module | None = None) -> tuple[MultiTaskModel, dict]:
    """Model in eval mode on `device`, plus the checkpoint (config, classes, inputs, regression stats).
    Checkpoints of heads trained on frozen features (heads.py) hold no encoder weights; the encoder is
    then the pretrained backbone the features came from, or `encoder` (e.g. nn.Identity() to run the
    heads on cached features)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    frozen = ckpt["config"].get("frozen_backbone", False)
    if encoder is not None and not frozen:
        raise ValueError("a fine-tuned checkpoint carries its own encoder weights; don't pass `encoder`")
    model = MultiTaskModel(ckpt["config"]["backbone"], {t: len(c) for t, c in ckpt["classes"].items()},
                           ckpt.get("regress", {}), {c: len(v) for c, v in ckpt.get("inputs", {}).items()},
                           encoder=encoder, film_tasks=_film_tasks(ckpt["config"]))
    missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=not frozen)
    if unexpected or any(not k.startswith("encoder.") for k in missing):
        raise RuntimeError(f"checkpoint does not match the model: missing {missing}, unexpected {unexpected}")
    return model.to(device or default_device()).eval(), ckpt


def _film_tasks(config: dict) -> tuple[str, ...]:
    return tuple(t for t in (config.get("film_tasks") or "").split(",") if t)


def balanced_weights(y: np.ndarray, n_classes: int) -> torch.Tensor:
    """n / (K * count_c), as sklearn's class_weight="balanced" used by the linear probe."""
    counts = np.bincount(y, minlength=n_classes).clip(min=1)
    return torch.tensor(len(y) / (n_classes * counts), dtype=torch.float32)


@torch.inference_mode()
def predict(model: MultiTaskModel, loader: DataLoader, device, regress_stats: dict | None = None) -> dict[str, np.ndarray]:
    """Class probabilities per class task; per regression column the predicted value in original units
    (needs the training mean / std of the log value, as stored in the checkpoint)."""
    model.eval()
    scores: dict[str, list] = {}
    for x, ys in loader:
        for t, out in model(x.to(device), {c: ys[c].to(device) for c in model.inputs}).items():
            if t in model.regress:
                if regress_stats is None:
                    continue
                s = regress_stats[t]
                scores.setdefault(t, []).append(np.exp(s["mean"] + s["std"] * out.float().cpu().numpy()))
            else:
                scores.setdefault(t, []).append(out.softmax(-1).float().cpu().numpy())
    return {t: np.concatenate(v) for t, v in scores.items()}


def evaluate_scores(scores, df: pd.DataFrame, classes, regress=()) -> dict:
    out = {}
    for t, names in classes.items():
        y = df[t].map({c: i for i, c in enumerate(names)}).to_numpy()
        out[t] = evaluation.classification_metrics(y, scores[t].argmax(1), len(names), scores[t],
                                                   df.group_id.to_numpy())
    for t in regress:
        y = pd.to_numeric(df[t], errors="coerce").to_numpy(dtype=float)
        ok = y > 0
        out[t] = evaluation.price_metrics(y[ok], scores[t][ok])
    return out


def selection_score(metrics: dict, classes, regress=()) -> float:
    return float(np.mean([metrics[t]["macro_f1"] for t in classes] + [metrics[t]["within_25pct"] for t in regress]))


def init_heads_from_probe(model: MultiTaskModel, cfg: FinetuneConfig, train_df: pd.DataFrame, classes) -> None:
    """Copy the linear probe (fit on cached frozen features with the C chosen in run_baselines.py)
    into each head, folding the probe's feature standardization into the weights."""
    from thriftfindr import baselines, features

    base = json.loads((paths.RESULTS_DIR / cfg.dataset / "baselines.json").read_text())
    X = features.load(cfg.dataset, cfg.backbone, train_df)
    for t, names in classes.items():
        y = train_df[t].map({c: i for i, c in enumerate(names)}).to_numpy()
        C = base["results"][cfg.backbone][t]["linear_probe"]["param"]
        scaler, clf = baselines.fit_linear_probe(X, y, X[:1], y[:1], Cs=(C,)).model
        W = clf.coef_ / scaler.scale_
        b = clf.intercept_ - (clf.coef_ * scaler.mean_ / scaler.scale_).sum(axis=1)
        if W.shape[0] == 1:  # binary probe has one logit z for class 1; logits [0, z] give the same softmax
            W, b = np.vstack([np.zeros_like(W), W]), np.concatenate([[0.0], b])
        linear = model.heads[t][-1]
        assert W.shape == tuple(linear.weight.shape), (W.shape, linear.weight.shape)
        linear.weight.data.copy_(torch.as_tensor(W, dtype=torch.float32))
        linear.bias.data.copy_(torch.as_tensor(b, dtype=torch.float32))


def _set_backbone_trainable(model: MultiTaskModel, trainable: bool) -> None:
    for p in model.encoder.parameters():
        p.requires_grad = trainable


# Settings that may differ between an interrupted run and its resumption.
_RUNTIME_FIELDS = ("num_workers", "resume", "grad_ckpt")


def resume_paths(cfg: FinetuneConfig):
    """Per-epoch training state of an unfinished run (model, optimizer, history) and its best epoch's
    weights; both are deleted once the run's checkpoint and results have been written."""
    d = paths.CHECKPOINTS_DIR / cfg.dataset
    return d / f"{cfg.run_name}.resume.pt", d / f"{cfg.run_name}.resume_best.pt"


def _same_run(saved: dict, cfg: FinetuneConfig) -> bool:
    now = {k: v for k, v in asdict(cfg).items() if k not in _RUNTIME_FIELDS}
    return {k: v for k, v in saved.items() if k not in _RUNTIME_FIELDS} == now


def _atomic_save(obj, path) -> None:
    """Write to a temporary file, then rename, so an interruption never leaves a truncated file."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def _chunk_targets(ys: dict[str, torch.Tensor], n: int) -> list[dict[str, torch.Tensor]]:
    chunks = {t: y.chunk(n) for t, y in ys.items()}
    return [{t: c[i] for t, c in chunks.items()} for i in range(len(next(iter(chunks.values()))))]


def _autocast(device: torch.device, amp: str):
    if amp == "none":
        return torch.autocast(device.type, enabled=False)
    if amp != "bf16":
        raise ValueError(f"unknown amp mode {amp!r}; choose none or bf16")
    return torch.autocast(device.type, dtype=torch.bfloat16)


def train(cfg: FinetuneConfig) -> dict:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)
    spec, bspec = registry.get(cfg.dataset), BACKBONES[cfg.backbone]
    df = manifest.load(cfg.dataset)
    classes = label_maps(df, spec.tasks)
    inputs = {} if cfg.ignore_inputs else label_maps(df, spec.inputs)
    root = paths.dataset_dir(cfg.dataset)
    parts = {s: df[df.split == s].reset_index(drop=True) for s in manifest.SPLITS}

    regress = spec.regress
    columns = {**classes, **inputs}  # the dataset yields class indices of the inputs alongside the targets
    image_fn = {s: None for s in manifest.SPLITS}
    if cfg.input_condition:
        from thriftfindr import occlusion

        categories = dict(zip(df.image_id, df.category))
        image_fn = {s: occlusion.ConditionFn(cfg.input_condition, occlusion.parsing_path(cfg.dataset, s), categories)
                    for s in manifest.SPLITS}
    if cfg.shoot_aug or cfg.head_aug:
        if cfg.input_condition:
            raise ValueError("occlusion augmentation and input_condition are exclusive")
        from thriftfindr import occlusion

        categories = dict(zip(df.image_id, df.category))
        image_fn["train"] = occlusion.RandomConditionFn({"garment_only": cfg.shoot_aug, "no_head": cfg.head_aug},
                                                        occlusion.parsing_path(cfg.dataset, "train"), categories)
    train_ds = ManifestDataset(parts["train"], root, train_transform(bspec, cfg.aug, spec.hflip), columns,
                               regress=regress, image_fn=image_fn["train"])
    sampler = None
    if cfg.sampler:
        if cfg.sampler not in classes:
            raise ValueError(f"sampler {cfg.sampler!r}: not a class task ({list(classes)})")
        y = train_ds.targets[cfg.sampler].numpy()
        w = 1.0 / np.bincount(y, minlength=len(classes[cfg.sampler])).clip(min=1)
        sampler = torch.utils.data.WeightedRandomSampler(torch.as_tensor(w[y], dtype=torch.double), len(y),
                                                         replacement=True,
                                                         generator=torch.Generator().manual_seed(cfg.seed))
    loaders = {"train": DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=sampler is None, sampler=sampler,
                                   drop_last=True, num_workers=cfg.num_workers,
                                   persistent_workers=cfg.num_workers > 0, worker_init_fn=seed_worker,
                                   generator=torch.Generator().manual_seed(cfg.seed))}
    for s in ("val", "test"):
        loaders[s] = DataLoader(ManifestDataset(parts[s], root, eval_transform(bspec), columns, regress=regress,
                                                image_fn=image_fn[s]),
                                batch_size=2 * cfg.batch_size, num_workers=cfg.num_workers)
    # mean / std of the log value on train, to standardize regression targets
    stats = {}
    for t in regress:
        y = train_ds.targets[t].numpy()
        y = y[np.isfinite(y)]
        stats[t] = {"mean": float(y.mean()), "std": float(y.std())}

    device = default_device()
    model = MultiTaskModel(cfg.backbone, {t: len(c) for t, c in classes.items()}, regress,
                           {c: len(v) for c, v in inputs.items()}, film_tasks=_film_tasks(asdict(cfg)))
    if cfg.grad_ckpt:
        inner = getattr(model.encoder, "model", None)
        if inner is None or not hasattr(inner, "gradient_checkpointing_enable"):
            raise ValueError(f"{cfg.backbone}: the encoder does not support gradient checkpointing")
        inner.gradient_checkpointing_enable()
    if cfg.probe_init:
        init_heads_from_probe(model, cfg, parts["train"], classes)
    model.to(device)
    criteria = {t: nn.CrossEntropyLoss(weight=None if t == cfg.sampler else
                                       balanced_weights(train_ds.targets[t].numpy(), len(c)).to(device),
                                       label_smoothing=cfg.label_smoothing) for t, c in classes.items()}

    def regression_loss(out, ys) -> torch.Tensor:
        loss = torch.zeros((), device=device)
        for t in regress:
            y = ys[t].to(device)
            ok = torch.isfinite(y)
            if ok.any():
                z = (y[ok] - stats[t]["mean"]) / stats[t]["std"]
                loss = loss + cfg.regress_weight * nn.functional.smooth_l1_loss(out[t][ok], z)
        return loss

    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": cfg.lr_backbone},
        {"params": [*model.heads.parameters(), *model.film.parameters()], "lr": cfg.lr_head},
    ], weight_decay=cfg.weight_decay)
    steps_per_epoch = len(loaders["train"])
    total, warm = cfg.epochs * steps_per_epoch, steps_per_epoch  # cosine decay after one epoch of linear warmup
    base_lrs = [g["lr"] for g in optimizer.param_groups]
    if cfg.batch_size % cfg.grad_accum:
        raise ValueError(f"batch_size {cfg.batch_size} is not divisible by grad_accum {cfg.grad_accum}")

    history, best = [], {"score": -1.0}
    step, start_epoch = 0, 0
    resume_path, resume_best_path = resume_paths(cfg)
    if cfg.resume and resume_path.exists():
        saved = torch.load(resume_path, map_location="cpu", weights_only=False)
        if not _same_run(saved["config"], cfg):
            raise RuntimeError(f"{resume_path} belongs to a run with other settings; delete it to start over")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        step, start_epoch, history = saved["step"], saved["epoch"], saved["history"]
        best = {"score": saved["best_score"], "epoch": saved["best_epoch"],
                "state": torch.load(resume_best_path, map_location="cpu", weights_only=True)}
        torch.set_rng_state(saved["rng"]["torch"])
        np.random.set_state(saved["rng"]["numpy"])
        random.setstate(saved["rng"]["python"])
        print(f"resuming {cfg.run_name} after epoch {start_epoch} (best so far: epoch {best['epoch']})", flush=True)

    for epoch in range(start_epoch, cfg.epochs):
        frozen = epoch < cfg.warmup_epochs
        _set_backbone_trainable(model, not frozen)
        model.train()
        if frozen:
            model.encoder.eval()  # keep BatchNorm statistics fixed while the backbone is frozen
        # Reseed per epoch: the same shuffle whether resumed or not (exactly so with num_workers=0; persistent
        # workers keep their own RNG streams, so a resumed run is equivalent rather than identical).
        loaders["train"].generator.manual_seed(cfg.seed * 1000 + epoch)
        if sampler is not None:
            sampler.generator.manual_seed(cfg.seed * 1000 + epoch)
        t0, losses = time.time(), []
        for x, ys in loaders["train"]:
            scale = min(1.0, (step + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, step / total)))
            for g, lr in zip(optimizer.param_groups, base_lrs):
                g["lr"] = lr * scale
            optimizer.zero_grad(set_to_none=True)
            loss_sum = 0.0
            for xc, yc in zip(x.chunk(cfg.grad_accum), _chunk_targets(ys, cfg.grad_accum)):
                with _autocast(device, cfg.amp):
                    out = model(xc.to(device), {c: yc[c].to(device) for c in inputs})
                out = {t: o.float() for t, o in out.items()}
                loss = sum(criteria[t](out[t], yc[t].to(device)) for t in classes) + regression_loss(out, yc)
                (loss / cfg.grad_accum).backward()
                loss_sum += loss.item() / cfg.grad_accum
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss_sum)
            step += 1
        val = evaluate_scores(predict(model, loaders["val"], device, stats), parts["val"], classes, regress)
        score = selection_score(val, classes, regress)
        history.append({"epoch": epoch + 1, "frozen_backbone": frozen, "train_loss": float(np.mean(losses)),
                        "val_score": score, "seconds": round(time.time() - t0, 1),
                        **{f"val_{t}_acc": val[t]["accuracy"] for t in classes},
                        **{f"val_{t}_mdape_pct": val[t]["mdape_pct"] for t in regress}})
        print(json.dumps(history[-1]), flush=True)
        resume_path.parent.mkdir(parents=True, exist_ok=True)
        if score > best["score"]:
            best = {"score": score, "epoch": epoch + 1,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
            _atomic_save(best["state"], resume_best_path)
        _atomic_save({"config": asdict(cfg), "epoch": epoch + 1, "step": step, "history": history,
                      "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                      "best_score": best["score"], "best_epoch": best["epoch"],
                      "rng": {"torch": torch.get_rng_state(), "numpy": np.random.get_state(),
                              "python": random.getstate()}}, resume_path)

    model.load_state_dict(best["state"])
    ckpt = paths.CHECKPOINTS_DIR / cfg.dataset / f"{cfg.run_name}.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": asdict(cfg), "classes": classes, "inputs": inputs, "regress": stats,
                "state_dict": best["state"]}, ckpt)

    scores = {s: predict(model, loaders[s], device, stats) for s in ("val", "test")}
    results = {"config": asdict(cfg), "classes": classes, "inputs": inputs, "regress": stats,
               "manifest_fingerprint": manifest.fingerprint(df, (*spec.tasks, *spec.inputs, *spec.regress)),
               "best_epoch": best["epoch"], "history": history,
               "val": evaluate_scores(scores["val"], parts["val"], classes, regress),
               "test": evaluate_scores(scores["test"], parts["test"], classes, regress),
               "checkpoint": str(ckpt.relative_to(paths.OUTPUTS_DIR))}
    if {"brand", "era"} <= set(classes):
        te = parts["test"]
        y = {t: te[t].map({c: i for i, c in enumerate(classes[t])}).to_numpy() for t in ("brand", "era")}
        b_ok = scores["test"]["brand"].argmax(1) == y["brand"]
        e_ok = scores["test"]["era"].argmax(1) == y["era"]
        results["test"]["joint"] = {
            "both_correct": float((b_ok & e_ok).mean()),
            "era_given_brand_correct": float(e_ok[b_ok].mean()),
            "era_accuracy_by_brand": evaluation.era_accuracy_by_brand(y["brand"], y["era"], e_ok, classes["brand"]),
        }

    out_dir = paths.RESULTS_DIR / cfg.dataset
    (out_dir / "predictions").mkdir(parents=True, exist_ok=True)
    pred = pd.DataFrame({"image_id": parts["test"].image_id})
    for c in spec.inputs:
        pred[c] = parts["test"][c]
    for t, names in classes.items():
        pred[f"{t}_true"] = parts["test"][t]
        pred[f"{t}_pred"] = np.asarray(names)[scores["test"][t].argmax(1)]
        pred[f"{t}_conf"] = scores["test"][t].max(1)
    for t in regress:
        pred[f"{t}_true"] = parts["test"][t]
        pred[f"{t}_pred"] = scores["test"][t].round(2)
    pred.to_csv(out_dir / "predictions" / f"finetune_{cfg.run_name}.csv", index=False)
    # The results JSON marks the run as done (scripts/run_queue.py), so write it atomically and last, and
    # only then drop the resume files: a kill before this point resumes instead of retraining.
    out = out_dir / f"finetune_{cfg.run_name}.json"
    out.with_name(out.name + ".tmp").write_text(json.dumps(results, indent=2))
    out.with_name(out.name + ".tmp").replace(out)
    for p in (resume_path, resume_best_path):
        p.unlink(missing_ok=True)
    return results
