"""Unattended fine-tuning (thriftfindr.finetune.train) on conftest.py's tiny dataset and stand-in encoder: a run
killed mid-epoch and resumed reproduces the uninterrupted run bit for bit, the resume files' life cycle,
gradient accumulation, bf16 autocast, and the files a finished run leaves behind. CPU only, ~1 s per run.

A kill is simulated by raising from a global optimizer step pre-hook (or from evaluate_scores). train()
catches nothing, so, as after a real kill, only what was already on disk survives. Exact reproduction holds
for num_workers=0 on the CPU, as here. With persistent DataLoader workers (num_workers > 0) a resumed run's
later epochs get other shuffles and augmentations than the uninterrupted run, and on MPS other dropout masks
(only the CPU RNG is saved): valid training, but not a bitwise copy.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch.optim.optimizer import register_optimizer_step_pre_hook
from torch.utils.data import DataLoader

from thriftfindr import finetune, paths
from thriftfindr.data import manifest
from thriftfindr.data.dataset import ManifestDataset
from thriftfindr.data.transforms import eval_transform
from thriftfindr.finetune import FinetuneConfig
from thriftfindr.models.backbones import BACKBONES

BATCH = 8
STEPS_PER_EPOCH = 32 // BATCH  # 32 training photos, drop_last


class Killed(Exception):
    """Stands in for the process dying (kill, power loss, out of memory)."""


@contextmanager
def optimizer_steps(kill_at: int | None = None):
    """Count the optimizer steps taken inside the block; the kill_at-th (1-based) raises Killed after its
    batch's backward pass, before the update."""
    calls: list[int] = []

    def hook(optimizer, args, kwargs):
        calls.append(len(calls) + 1)
        if calls[-1] == kill_at:
            raise Killed(f"killed at optimizer step {kill_at}")

    handle = register_optimizer_step_pre_hook(hook)
    try:
        yield calls
    finally:
        handle.remove()


def config(data, **kw) -> FinetuneConfig:
    return FinetuneConfig(**{"dataset": data.name, "backbone": "clip_vitb16", "epochs": 3, "warmup_epochs": 1,
                             "batch_size": BATCH, "num_workers": 0, **kw})


def files(cfg: FinetuneConfig) -> dict[str, Path]:
    """Every file a run writes, under the current output roots."""
    results = paths.RESULTS_DIR / cfg.dataset
    resume, resume_best = finetune.resume_paths(cfg)
    return {"ckpt": paths.CHECKPOINTS_DIR / cfg.dataset / f"{cfg.run_name}.pt",
            "json": results / f"finetune_{cfg.run_name}.json",
            "csv": results / "predictions" / f"finetune_{cfg.run_name}.csv",
            "resume": resume, "resume_best": resume_best}


def outputs(cfg: FinetuneConfig) -> tuple[dict, dict, pd.DataFrame]:
    f = files(cfg)
    return torch.load(f["ckpt"], weights_only=False), json.loads(f["json"].read_text()), pd.read_csv(f["csv"])


def untimed(history: list[dict]) -> list[dict]:
    return [{k: v for k, v in h.items() if k != "seconds"} for h in history]


def assert_same_run(a, b) -> None:
    """Bitwise-identical weights, metrics, history (except timings) and predictions."""
    (ckpt_a, res_a, pred_a), (ckpt_b, res_b, pred_b) = a, b
    sa, sb = ckpt_a["state_dict"], ckpt_b["state_dict"]
    assert sa.keys() == sb.keys()
    assert [k for k in sa if not torch.equal(sa[k], sb[k])] == []
    assert untimed(res_a["history"]) == untimed(res_b["history"])
    assert {k: v for k, v in res_a.items() if k != "history"} == {k: v for k, v in res_b.items() if k != "history"}
    pd.testing.assert_frame_equal(pred_a, pred_b)


@pytest.mark.parametrize("kill_at", [6, 10])  # in epoch 2 (the first unfrozen one) and in epoch 3 of 3
def test_resumed_run_reproduces_the_uninterrupted_run(tiny_dataset, tiny_encoder, capsys, kill_at):
    cfg = config(tiny_dataset)
    tiny_dataset.use_outputs("uninterrupted")
    finetune.train(cfg)
    reference = outputs(cfg)

    tiny_dataset.use_outputs("killed")
    f = files(cfg)
    with optimizer_steps(kill_at), pytest.raises(Killed):
        finetune.train(cfg)
    finished = (kill_at - 1) // STEPS_PER_EPOCH
    saved = torch.load(f["resume"], weights_only=False)
    assert (saved["epoch"], saved["step"], len(saved["history"])) == (finished, finished * STEPS_PER_EPOCH, finished)
    assert saved["config"] == asdict(cfg) and f["resume_best"].exists()
    assert not f["ckpt"].exists() and not f["json"].exists()
    capsys.readouterr()

    with optimizer_steps() as steps:
        finetune.train(cfg)
    assert len(steps) == (cfg.epochs - finished) * STEPS_PER_EPOCH  # finished epochs are not trained again
    assert f"resuming {cfg.run_name} after epoch {finished}" in capsys.readouterr().out
    assert_same_run(outputs(cfg), reference)
    assert not f["resume"].exists() and not f["resume_best"].exists()


def test_resume_refuses_a_run_with_other_settings(tiny_dataset, tiny_encoder, capsys):
    cfg = config(tiny_dataset)
    f = files(cfg)
    with optimizer_steps(kill_at=6), pytest.raises(Killed):
        finetune.train(cfg)
    saved = f["resume"].read_bytes()

    other = replace(cfg, grad_accum=2)  # not part of the run name, so it finds the same resume file
    assert other.run_name == cfg.run_name
    with pytest.raises(RuntimeError, match="belongs to a run with other settings; delete it to start over") as err:
        finetune.train(other)
    assert str(f["resume"]) in str(err.value)
    assert f["resume"].read_bytes() == saved and f["resume_best"].exists()  # refusing keeps the saved state

    # Runtime settings may differ between a killed run and its resumption; anything else may not.
    assert finetune._same_run(asdict(cfg), replace(cfg, num_workers=6, resume=False))
    assert not finetune._same_run(asdict(cfg), replace(cfg, amp="bf16"))

    capsys.readouterr()
    with optimizer_steps() as steps:  # resume=False starts over, ignores the saved state and finally deletes it
        finetune.train(replace(other, resume=False))
    assert len(steps) == cfg.epochs * STEPS_PER_EPOCH and "resuming" not in capsys.readouterr().out
    assert not f["resume"].exists() and not f["resume_best"].exists()


def test_resume_files_are_deleted_only_after_the_final_checkpoint_is_written(tiny_dataset, tiny_encoder, monkeypatch):
    cfg = config(tiny_dataset)
    f = files(cfg)
    saves, real_save = [], torch.save

    def save(obj, path, *args, **kwargs):
        real_save(obj, path, *args, **kwargs)
        saves.append((Path(path).name, f["resume"].exists(), f["resume_best"].exists()))

    monkeypatch.setattr(torch, "save", save)
    finetune.train(cfg)
    assert all(name.endswith(".pt.tmp") for name, *_ in saves[:-1])  # per-epoch state: write, then rename
    assert saves[-1] == (f["ckpt"].name, True, True)  # the checkpoint is written while both resume files exist
    assert not f["resume"].exists() and not f["resume_best"].exists()
    assert list(f["ckpt"].parent.glob("*.tmp")) == []


def test_kill_during_the_final_evaluation_does_not_retrain_from_scratch(tiny_dataset, tiny_encoder, monkeypatch):
    cfg = config(tiny_dataset)
    f = files(cfg)
    calls, evaluate = [], finetune.evaluate_scores

    def evaluate_or_die(*args, **kwargs):
        calls.append(1)
        if len(calls) == cfg.epochs + 1:  # the first evaluation after the last epoch
            raise Killed("killed during the final evaluation")
        return evaluate(*args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(finetune, "evaluate_scores", evaluate_or_die)
        with pytest.raises(Killed):
            finetune.train(cfg)
    assert f["ckpt"].exists() and not f["json"].exists()  # trained, but not done for run_queue.py (no results)
    with optimizer_steps() as steps:
        finetune.train(cfg)
    assert len(steps) <= STEPS_PER_EPOCH, f"the restarted run trained {len(steps)} steps: every epoch again"


@pytest.mark.parametrize("ignore_inputs", [False, True])
def test_finished_run_writes_checkpoint_results_and_predictions(tiny_dataset, tiny_encoder, ignore_inputs):
    cfg = config(tiny_dataset, epochs=2, ignore_inputs=ignore_inputs)
    returned = finetune.train(cfg)
    f = files(cfg)
    df = tiny_dataset.df
    classes = {t: sorted(df[t].unique()) for t in ("brand", "season")}
    res = json.loads(f["json"].read_text())
    assert res == json.loads(json.dumps(returned))
    assert set(res) == {"config", "classes", "inputs", "regress", "manifest_fingerprint", "best_epoch", "history",
                        "val", "test", "checkpoint"}
    assert res["config"] == asdict(cfg) and res["classes"] == classes and len(classes["brand"]) == 4
    assert res["inputs"] == ({} if ignore_inputs else {"category": sorted(df.category.unique())})
    assert res["manifest_fingerprint"] == manifest.fingerprint(df, ("brand", "season", "category", "price"))
    assert res["checkpoint"] == f"checkpoints/{cfg.dataset}/{cfg.run_name}.pt"
    log_price = np.log(tiny_dataset.part("train").price)
    assert res["regress"]["price"] == pytest.approx({"mean": log_price.mean(), "std": log_price.std(ddof=0)})

    history = res["history"]
    assert [(h["epoch"], h["frozen_backbone"]) for h in history] == [(1, True), (2, False)]
    assert set(history[0]) == {"epoch", "frozen_backbone", "train_loss", "val_score", "seconds", "val_brand_acc",
                               "val_season_acc", "val_price_mdape_pct"}
    val_scores = [h["val_score"] for h in history]
    assert res["best_epoch"] == 1 + int(np.argmax(val_scores))  # the first epoch with the best validation score
    assert finetune.selection_score(res["val"], classes, ("price",)) == pytest.approx(val_scores[res["best_epoch"] - 1])
    for split in ("val", "test"):
        m = res[split]
        assert set(m) == {"brand", "season", "price"}
        assert set(m["brand"]) == {"n", "accuracy", "macro_f1", "balanced_accuracy", "confusion", "top3_accuracy",
                                   "accuracy_ci95"}
        assert set(m["season"]) == set(m["brand"]) - {"top3_accuracy"}  # top-3 of 3 classes would always be 1
        assert set(m["price"]) == {"n", "mae", "median_ae", "mdape_pct", "within_25pct", "spearman"}
        assert m["brand"]["n"] == m["price"]["n"] == np.sum(m["season"]["confusion"]) == 8

    test = tiny_dataset.part("test")
    pred = pd.read_csv(f["csv"], keep_default_na=False)
    assert list(pred.columns) == ["image_id", "category", "brand_true", "brand_pred", "brand_conf", "season_true",
                                  "season_pred", "season_conf", "price_true", "price_pred"]
    # the category column is written for the image-only ablation too, so its errors can be split by category
    assert list(pred.image_id) == list(test.image_id) and list(pred.category) == list(test.category)
    assert list(pred.brand_true) == list(test.brand) and list(pred.season_true) == list(test.season)
    assert pred.price_true.tolist() == pytest.approx(test.price.tolist())
    assert pred.brand_pred.isin(classes["brand"]).all() and pred.season_pred.isin(classes["season"]).all()
    assert pred.brand_conf.between(1 / 4, 1).all() and pred.season_conf.between(1 / 3, 1).all()
    assert (pred.price_pred > 0).all()
    assert (pred.brand_pred == pred.brand_true).mean() == pytest.approx(res["test"]["brand"]["accuracy"])

    # The checkpoint holds the selected epoch's weights: reloaded, it reproduces the predictions.
    model, ckpt = finetune.load_checkpoint(f["ckpt"], "cpu")
    assert set(ckpt) == {"config", "classes", "inputs", "regress", "state_dict"} and ckpt["classes"] == classes
    assert model.inputs == (() if ignore_inputs else ("category",))
    ds = ManifestDataset(test, tiny_dataset.root, eval_transform(BACKBONES["clip_vitb16"]),
                         {**ckpt["classes"], **ckpt["inputs"]}, regress=("price",))
    scores = finetune.predict(model, DataLoader(ds, batch_size=16), "cpu", ckpt["regress"])
    assert list(np.asarray(classes["brand"])[scores["brand"].argmax(1)]) == list(pred.brand_pred)
    np.testing.assert_allclose(scores["brand"].max(1), pred.brand_conf, rtol=1e-6)
    np.testing.assert_allclose(scores["price"], pred.price_pred, atol=0.005 + 1e-6)  # the CSV rounds to cents


def test_bf16_autocast_trains_on_the_cpu_and_bad_settings_are_refused(tiny_dataset, tiny_encoder):
    res = finetune.train(config(tiny_dataset, epochs=2, amp="bf16"))
    assert np.isfinite([h["train_loss"] for h in res["history"]]).all()
    with pytest.raises(ValueError, match="unknown amp mode 'fp16'"):
        finetune.train(config(tiny_dataset, amp="fp16"))
    with pytest.raises(ValueError, match="batch_size 8 is not divisible by grad_accum 3"):
        finetune.train(config(tiny_dataset, grad_accum=3))


def test_class_weighted_cross_entropy_is_normalized_per_chunk():
    # CrossEntropyLoss(weight=w) averages a batch as sum(w_y * loss) / sum(w_y), so the mean of the chunks' losses
    # weights a sample by w_y / (n_chunks * its chunk's sum of w_y) instead of w_y / (the batch's sum of w_y): equal
    # only if every chunk has the same weight sum (e.g. all w = 1). Summed losses over the batch's weight sum are exact.
    logits, y = torch.randn(8, 4, generator=torch.Generator().manual_seed(0)), torch.tensor([0, 0, 0, 1, 2, 3, 3, 3])
    for w, same in ((torch.ones(4), True), (torch.tensor([0.5, 1.0, 2.0, 1.5]), False)):
        ce, ce_sum = (torch.nn.CrossEntropyLoss(weight=w, label_smoothing=0.1, reduction=r) for r in ("mean", "sum"))
        assert torch.isclose((ce(logits[:4], y[:4]) + ce(logits[4:], y[4:])) / 2, ce(logits, y)).item() == same
        assert torch.isclose((ce_sum(logits[:4], y[:4]) + ce_sum(logits[4:], y[4:])) / w[y].sum(), ce(logits, y))


def test_chunked_forward_draws_other_dropout_masks():
    # Each head draws its dropout mask per forward call, so two chunks consume the RNG head by head per chunk:
    # the second chunk gets masks a whole batch would not have drawn (same distribution, another sample).
    model = finetune.MultiTaskModel("clip_vitb16", {"brand": 4, "season": 3}, ("price",), encoder=torch.nn.Identity())
    model.train()
    g = torch.randn(8, 768, generator=torch.Generator().manual_seed(0))
    torch.manual_seed(0)
    whole = model.heads_forward(g)["brand"]
    torch.manual_seed(0)
    halves = [model.heads_forward(c)["brand"] for c in g.chunk(2)]
    assert not torch.allclose(halves[1], whole[4:])


def accumulation_gap(data, monkeypatch, weights: str, dropout: float) -> float:
    """|u1 - u2| / |u1| for the total weight updates u1, u2 of 3 epochs with batches of 8 taken whole
    (grad_accum=1) and as two chunks of 4 (grad_accum=2); class weights "balanced" (as trained) or "uniform"."""
    updates = []
    for accum in (1, 2):
        data.use_outputs(f"{weights}_{dropout}_accum{accum}")
        init = {}

        class Recorded(finetune.MultiTaskModel):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **{**kwargs, "dropout": dropout})
                init.update({k: v.clone() for k, v in self.state_dict().items()})

        with monkeypatch.context() as m:
            m.setattr(finetune, "MultiTaskModel", Recorded)
            epoch = iter(range(10))  # each epoch scores higher, so the last is kept whatever 8 val photos say
            m.setattr(finetune, "selection_score", lambda *args: float(next(epoch)))
            if weights == "uniform":
                m.setattr(finetune, "balanced_weights", lambda y, n: torch.ones(n))
            cfg = config(data, grad_accum=accum)
            finetune.train(cfg)
        final = torch.load(files(cfg)["ckpt"], weights_only=False)["state_dict"]
        updates.append(torch.cat([(final[k] - init[k]).flatten() for k in sorted(final)]))
    return float((updates[0] - updates[1]).norm() / updates[0].norm())


@pytest.mark.parametrize("weights, dropout, tolerance", [
    ("uniform", 0.0, 1e-5),  # the loss splits exactly over chunks: float rounding only (measured 2.6e-7)
    pytest.param("balanced", 0.0, 1e-5, marks=pytest.mark.xfail(strict=True, reason=(
        "finetune.py:268-269,326-327: the class-weighted cross-entropy is normalized per chunk, so --grad-accum 2 "
        "does not leave the update unchanged as configs/final_experiments.yaml says (measured gap 0.046)"))),
    ("balanced", 0.0, 0.25),  # close: only the per-chunk weight normalization differs (measured 0.046)
    ("balanced", 0.1, 0.6),  # as trained: other dropout masks as well, a different random draw (measured 0.28)
])
def test_grad_accum_update_gap(tiny_dataset, tiny_encoder, monkeypatch, weights, dropout, tolerance):
    assert accumulation_gap(tiny_dataset, monkeypatch, weights, dropout) < tolerance
