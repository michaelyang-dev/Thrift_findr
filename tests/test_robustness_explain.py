"""Tests for the corruption benchmark (robustness.py) and the visual explanations (explain.py).

CPU only and offline: tiny synthetic images and manifest, a pooled toy encoder for the benchmark, and a randomly
initialised two-block CLIP vision tower (transformers' own CLIPVisionModel, 32 px, 4 x 4 patches) for the explanations.
"""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torch import nn

from thriftfindr import explain, paths, robustness
from thriftfindr.data import manifest
from thriftfindr.data.dataset import ManifestDataset
from thriftfindr.data.transforms import eval_transform
from thriftfindr.finetune import MultiTaskModel, predict
from thriftfindr.models.backbones import BACKBONES

CLASSES = {"brand": ["A", "B", "C"], "season": ["FW2014", "SS2015"]}
INPUTS = {"category": ["PANTS", "TOPS"]}
REGRESS = {"price": {"mean": 6.0, "std": 0.8}}


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, paths.REPO_ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PoolEncoder(nn.Module):
    """Stands in for CLIP in the benchmark: 4 x 4 average pool of the 224 px input, then a linear map to 768-d."""

    def __init__(self):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(4)
        self.proj = nn.Linear(48, 768)

    def forward(self, x):
        return self.proj(self.pool(x).flatten(1))


class TinyCLIP(nn.Module):
    """Stands in for backbones.CLIPEncoder in the explanation tests (same .model attribute and pooler output); a 4 x 4
    patch grid (32 px images by default; image_size=224, patch_size=56 for the eval transform's crops)."""

    def __init__(self, image_size: int = 32, patch_size: int = 8):
        super().__init__()
        from transformers import CLIPVisionConfig, CLIPVisionModel

        self.model = CLIPVisionModel(CLIPVisionConfig(hidden_size=768, intermediate_size=64, num_hidden_layers=2,
                                                      num_attention_heads=4, image_size=image_size,
                                                      patch_size=patch_size))

    def forward(self, x):
        return self.model(pixel_values=x).pooler_output


def make_model(encoder: nn.Module) -> MultiTaskModel:
    torch.manual_seed(0)
    model = MultiTaskModel("clip_vitb16", {t: len(c) for t, c in CLASSES.items()}, tuple(REGRESS),
                           {c: len(v) for c, v in INPUTS.items()}, encoder=encoder)
    with torch.no_grad():  # FiLM starts at zero (image only); make the category matter
        model.film["category"].weight.normal_(0, 0.5)
    return model.eval()


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setenv("THRIFTFINDR_DEVICE", "cpu")  # default_device() honours it: never touch a GPU


@pytest.fixture
def tiny_clip():
    torch.manual_seed(0)
    return make_model(TinyCLIP())


@pytest.fixture
def images():
    g = torch.Generator().manual_seed(1)
    return torch.randn(3, 3, 32, 32, generator=g), {"category": torch.tensor([0, 1, 0])}


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    """A 16-image synthetic Fashion-Gen manifest (8 test images) under a temporary data root."""
    root = tmp_path / "processed" / "fashiongen"
    (root / "images").mkdir(parents=True)
    rng = np.random.default_rng(0)
    rows = []
    for i in range(16):
        path = f"images/{i}.jpg"
        Image.fromarray(rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)).save(root / path)
        rows.append({"image_id": f"p{i}_1", "path": path, "dataset": "fashiongen", "brand": "ABC"[i % 3],
                     "era": "2014", "group_id": f"p{i}", "split": ("train", "val", "test", "test")[i % 4],
                     "season": ("FW2014", "SS2015")[i % 2], "category": ("PANTS", "TOPS")[(i // 2) % 2],
                     "price": float(100 + 50 * i)})
    pd.DataFrame(rows).to_csv(root / "manifest.csv", index=False)
    monkeypatch.setattr(paths, "PROCESSED_DIR", tmp_path / "processed")
    return manifest.load("fashiongen")


# ---- robustness ---------------------------------------------------------------------------------------------------


def test_task_metrics_classes_and_price():
    df = pd.DataFrame({"brand": ["A", "B", "C", "A", "B"], "price": [100, 200, 400, 1000, np.nan]})
    brand = np.eye(3)[[0, 1, 0, 0, 1]]  # predictions A, B, A, A, B
    price = np.array([110.0, 300, 400, 500, 999])  # errors 10%, 50%, 0%, 50%; the last row has no true price
    m = robustness.task_metrics({"brand": brand, "price": price}, df, {"brand": CLASSES["brand"]}, ("price",))
    assert m["brand_accuracy"] == pytest.approx(0.8)
    # F1: A = 2 * (2/3) / (2/3 + 1) = 0.8, B = 1, C = 0 (never predicted) -> macro 0.6
    assert m["brand_macro_f1"] == pytest.approx(0.6)
    assert m["price_mdape_pct"] == pytest.approx(30.0)  # median of 10, 50, 0, 50
    assert m["price_within_25pct"] == pytest.approx(0.5)
    assert set(m) == {"brand_accuracy", "brand_macro_f1", "price_mdape_pct", "price_within_25pct"}


def test_eval_subset_is_fixed_random_and_in_manifest_order(dataset):
    test = dataset[dataset.split == "test"]
    assert len(robustness.eval_subset(dataset)) == len(test) == 8
    assert len(robustness.eval_subset(dataset, limit=100)) == 8
    sub = robustness.eval_subset(dataset, limit=3)
    assert len(sub) == 3 and set(sub.image_id) <= set(test.image_id)
    assert list(sub.image_id) == [i for i in test.image_id if i in set(sub.image_id)]  # manifest order
    assert list(sub.image_id) == list(robustness.eval_subset(dataset, limit=3).image_id)  # deterministic


def test_load_results_merge_rules(tmp_path):
    path = tmp_path / "rob.json"
    assert robustness.load_results(path, "fp", 10) == {"manifest_fingerprint": "fp", "n_test": 10, "runs": {},
                                                       "checkpoints": {}}
    saved = {"manifest_fingerprint": "fp", "n_test": 10, "runs": {"m": {"clean": {"0": {"brand_accuracy": 0.5}}}},
             "checkpoints": {"m": {"sha1": "abc"}}}
    robustness.write_json(path, saved)
    assert robustness.load_results(path, "fp", 10) == saved
    robustness.write_json(path, {k: v for k, v in saved.items() if k != "checkpoints"})  # a file from before
    assert robustness.load_results(path, "fp", 10) == {**saved, "checkpoints": {}}  # identities: none saved
    for fp, n in (("fp", 32), ("other", 10)):  # another test subset or manifest: never merged
        with pytest.raises(ValueError, match="overwrite"):
            robustness.load_results(path, fp, n)
        assert robustness.load_results(path, fp, n, overwrite=True)["runs"] == {}


def test_corruptions_are_seeded_by_image_id(dataset):
    test = dataset[dataset.split == "test"].reset_index(drop=True)
    tf = eval_transform(BACKBONES["clip_vitb16"])
    a = ManifestDataset(test, paths.dataset_dir("fashiongen"), tf, corruption=("glare", 2))
    b = ManifestDataset(test.iloc[::-1].reset_index(drop=True), paths.dataset_dir("fashiongen"), tf,
                        corruption=("glare", 2))
    assert torch.equal(a[0][0], b[len(test) - 1][0])  # same image, other row: identical corruption


def test_run_merges_resumes_and_scores_every_task(dataset, tmp_path, monkeypatch):
    model = make_model(PoolEncoder())
    ckpt = {"config": {"dataset": "fashiongen", "backbone": "clip_vitb16"}, "classes": CLASSES, "inputs": INPUTS,
            "regress": REGRESS}
    loads = []
    monkeypatch.setattr(robustness, "load_checkpoint",
                        lambda path, device: loads.append(path) or (model.to(device), ckpt))
    out = tmp_path / "robustness_final.json"
    conds = [("clean", 0), ("blur", 1), ("jpeg", 3)]
    kw = dict(dataset="fashiongen", limit=6, conditions=conds, batch_size=4, num_workers=0)
    (tmp_path / "toy.pt").write_bytes(b"weights of model A")  # the file is only hashed (load_checkpoint is mocked)

    res = robustness.run([tmp_path / "toy.pt"], out, **kw)
    saved = json.loads(out.read_text())
    assert saved == res and saved["n_test"] == 6 and len(loads) == 1
    assert saved["manifest_fingerprint"] == manifest.fingerprint(dataset, ("brand", "season", "category", "price"))
    assert {c: list(v) for c, v in saved["runs"]["toy"].items()} == {"clean": ["0"], "blur": ["1"], "jpeg": ["3"]}
    clean = saved["runs"]["toy"]["clean"]["0"]
    assert set(clean) == {"brand_accuracy", "brand_macro_f1", "season_accuracy", "season_macro_f1",
                          "price_mdape_pct", "price_within_25pct",  # + product-grouped bootstrap intervals
                          "brand_accuracy_ci95", "season_accuracy_ci95", "price_within_25pct_ci95"}
    # the clean entry equals scoring the same 6 images directly, category input and price included
    test = robustness.eval_subset(dataset, 6)
    ds = ManifestDataset(test, paths.dataset_dir("fashiongen"), eval_transform(BACKBONES["clip_vitb16"]),
                         {**CLASSES, **INPUTS})
    direct = predict(model, torch.utils.data.DataLoader(ds, batch_size=6), "cpu", REGRESS)
    expected = robustness.task_metrics(direct, test, CLASSES, ("price",), test.group_id)
    assert set(clean) == set(expected)
    assert all(np.allclose(clean[k], expected[k]) for k in expected)  # intervals are [low, high] lists

    robustness.run([tmp_path / "toy.pt"], out, **kw)  # everything saved: the model is not even loaded
    assert len(loads) == 1
    kw["conditions"] = [*conds, ("rotate", 2)]
    res = robustness.run([tmp_path / "toy.pt"], out, **kw)  # only the new condition is computed
    assert len(loads) == 2 and res["runs"]["toy"]["clean"]["0"] == clean and "rotate" in res["runs"]["toy"]

    calls = []
    real_predict = robustness.predict

    def flaky_predict(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("interrupted")
        return real_predict(*args, **kwargs)

    monkeypatch.setattr(robustness, "predict", flaky_predict)
    with pytest.raises(RuntimeError):
        robustness.run([tmp_path / "toy.pt"], out, overwrite=True, **kw)
    partial = json.loads(out.read_text())["runs"]["toy"]
    assert list(partial) == ["clean"]  # overwrite restarted the run; progress was saved after the first condition

    with pytest.raises(ValueError):  # another subset size must not be merged into this file
        robustness.run([tmp_path / "toy.pt"], out, **{**kw, "limit": 5})


@pytest.fixture
def outputs(dataset, tmp_path, monkeypatch):
    """Temporary outputs (checkpoints, results, scores) and report directory for scripts/eval_robustness_final.py,
    with load_checkpoint mocked (toy model; every load is recorded in model.loads); returns (main(*argv), checkpoint
    dir, results path, report dir, model)."""
    script = load_script("eval_robustness_final")
    model = make_model(PoolEncoder())
    model.loads = []
    ckpt = {"config": {"dataset": "fashiongen", "backbone": "clip_vitb16"}, "classes": CLASSES, "inputs": INPUTS,
            "regress": REGRESS}
    monkeypatch.setattr(robustness, "load_checkpoint",
                        lambda path, device: model.loads.append(Path(path).stem) or (model.to(device), dict(ckpt)))
    monkeypatch.setattr(paths, "CHECKPOINTS_DIR", tmp_path / "checkpoints")
    monkeypatch.setattr(paths, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(robustness.exported, "SCORES_DIR", tmp_path / "scores")
    monkeypatch.setattr(script, "FINAL_REPORT_DIR", tmp_path / "reports" / "final")
    (tmp_path / "checkpoints" / "fashiongen").mkdir(parents=True)

    def main(*argv):
        monkeypatch.setattr("sys.argv", ["eval_robustness_final.py", "--num-workers", "0", "--batch-size", "4", *argv])
        script.main()

    return (main, tmp_path / "checkpoints" / "fashiongen", robustness.results_path(), tmp_path / "reports" / "final",
            model)


def test_script_writes_report_and_marker_only_when_complete(outputs, capsys):
    main, ckpt_dir, results, report, _ = outputs
    marker = robustness.marker_path(results)
    assert marker.name == "robustness_final.complete"
    for run in ("heads_clip_vitb16", "clip_vitb16_strong_category"):
        (ckpt_dir / f"{run}.pt").write_bytes(run.encode())
    with pytest.raises(SystemExit) as stop:  # the image-only model is not trained yet: incomplete
        main()
    assert stop.value.code == 2 and "clip_vitb16_strong_noinputs_category: no checkpoint" in capsys.readouterr().out
    saved = json.loads(results.read_text())
    assert set(saved["runs"]) == {"heads_clip_vitb16", "clip_vitb16_strong_category"}
    assert all(len(robustness.CONDITIONS) == sum(map(len, r.values())) for r in saved["runs"].values())
    assert not marker.exists() and not report.exists()  # nothing the queue or the report could take for final

    (ckpt_dir / "clip_vitb16_strong_noinputs_category.pt").write_bytes(b"image only")
    main()  # resumes: only the new model is evaluated
    assert {p.name for p in (report / "figures").iterdir()} == {"robustness.pdf", "robustness.png"}
    assert "Fine-tuned, image only" in (report / "tables" / "robustness.tex").read_text()
    done = json.loads(marker.read_text())
    assert done["runs"] == list(robustness.RUN_LABELS) and done["n_test"] == 8
    assert len(done["conditions"]) == 19 and done["results_sha1"] == robustness._sha1(results)
    assert done["checkpoints"]["clip_vitb16_strong_noinputs_category"] == robustness.checkpoint_identity(
        ckpt_dir / "clip_vitb16_strong_noinputs_category.pt")

    before = results.read_bytes()
    main("--limit", "4")  # a smoke test: its own results file, no report assets, the marker untouched
    assert json.loads(results.with_name("robustness_final_limit4.json").read_text())["n_test"] == 4
    assert results.read_bytes() == before and marker.exists()
    for argv in (["--report-dir", str(report)], ["--out", str(results)]):
        with pytest.raises(SystemExit, match="never writes into"):
            main("--limit", "4", *argv)
    with pytest.raises(robustness.ResultsMismatch, match="never written"):  # the API refuses too
        robustness.run([ckpt_dir / "heads_clip_vitb16.pt"], results, limit=4)
    assert results.read_bytes() == before


def test_retrained_checkpoint_is_recomputed_and_clean_condition_checked(dataset, outputs, capsys):
    main, ckpt_dir, results, report, model = outputs
    for run in robustness.RUN_LABELS:
        (ckpt_dir / f"{run}.pt").write_bytes(run.encode())
    # the fine-tuned run's exported scores (= this model's clean predictions) and a results JSON that disagrees
    test = dataset[dataset.split == "test"].reset_index(drop=True)
    ds = ManifestDataset(test, paths.dataset_dir("fashiongen"), eval_transform(BACKBONES["clip_vitb16"]),
                         {**CLASSES, **INPUTS})
    direct = predict(model, torch.utils.data.DataLoader(ds, batch_size=8), "cpu", REGRESS)
    scores_file = robustness.exported.scores_path("fashiongen", "clip_vitb16_strong_category")
    scores_file.parent.mkdir(parents=True)
    np.savez(scores_file, meta=json.dumps({"classes": CLASSES, "regress": REGRESS}),
             test_image_id=test.image_id.to_numpy().astype(str), test_brand_prob=direct["brand"],
             test_season_prob=direct["season"], test_price_pred=direct["price"])
    acc = robustness.task_metrics(direct, test, CLASSES, ("price",))["brand_accuracy"]
    robustness.write_json(paths.RESULTS_DIR / "fashiongen" / "finetune_clip_vitb16_strong_category.json",
                          {"test": {"brand": {"n": 8, "accuracy": acc - 0.25}}})
    main()
    out = capsys.readouterr().out
    assert "clean check clip_vitb16_strong_category vs exported scores" in out and "brand_accuracy +0.00" in out
    assert "WARNING: large difference in brand_accuracy" in out  # vs the disagreeing results JSON: +25 points
    check = json.loads(results.read_text())["clean_check"]["clip_vitb16_strong_category"]
    assert [c["large"] for c in check.values()] == [[], ["brand_accuracy"]]
    marker = robustness.marker_path(results)
    assert json.loads(marker.read_text())["clean_check"]["clip_vitb16_strong_category"] == check

    (ckpt_dir / "heads_clip_vitb16.pt").write_bytes(b"retrained under the same name")
    with pytest.raises(SystemExit) as stop:  # the saved heads results no longer certify this checkpoint
        main("--plot-only")
    assert stop.value.code == 2 and not marker.exists()
    assert "heads_clip_vitb16: the results were not computed with" in capsys.readouterr().out
    model.loads.clear()
    main()  # only the retrained run is recomputed, from scratch
    assert model.loads == ["heads_clip_vitb16"]
    assert "saved results of heads_clip_vitb16" in capsys.readouterr().out and marker.exists()
    saved = json.loads(results.read_text())
    assert saved["checkpoints"]["heads_clip_vitb16"]["sha1"] == robustness._sha1(ckpt_dir / "heads_clip_vitb16.pt")
    assert set(saved["checkpoints"]["heads_clip_vitb16"]) == {"path", "size", "mtime", "modified", "sha1"}


def synthetic_results(runs) -> dict:
    out = {"manifest_fingerprint": "fp", "n_test": 2708, "runs": {}}
    for k, run in enumerate(runs):
        r = {"clean": {"0": {"brand_accuracy": 0.5 + 0.1 * k, "season_accuracy": 0.6, "price_mdape_pct": 30.0,
                             "price_within_25pct": 0.4}}}
        for kind in robustness.CORRUPTIONS:
            r[kind] = {str(s): {"brand_accuracy": 0.5 + 0.1 * k - 0.1 * s, "season_accuracy": 0.6 - 0.05 * s,
                                "price_mdape_pct": 30.0 + s, "price_within_25pct": 0.4 - 0.02 * s} for s in (1, 2, 3)}
        out["runs"][run] = r
    return out


def test_report_table_and_figure(tmp_path):
    from thriftfindr import viz

    results = synthetic_results(["heads_clip_vitb16", "clip_vitb16_strong_category", "some_other_run"])
    assert robustness.report_runs(results) == ["heads_clip_vitb16", "clip_vitb16_strong_category"]
    means = robustness.corruption_means(results["runs"]["heads_clip_vitb16"], "brand_accuracy")
    assert means["clean"] == pytest.approx(0.5) and means["blur"] == pytest.approx(0.3)
    assert means["mean"] == pytest.approx(0.3)
    tex = robustness.latex_table(results)
    assert "Frozen CLIP + category" in tex and "Fine-tuned + category" in tex
    assert "image only" not in tex and "some_other_run" not in tex
    assert "\\quad Frozen CLIP + category & 50.0 & 30.0" in tex  # clean, then blur averaged over severities
    assert "\\quad Fine-tuned + category & \\textbf{60.0}" in tex  # best clean brand accuracy in bold
    assert "$n$ = 2,708" in tex and "cannot be credited to fine-tuning alone" in tex and "bootstrap" not in tex
    for k, run in enumerate(robustness.report_runs(results)):  # with intervals: their largest half-width
        results["runs"][run]["clean"]["0"].update(brand_accuracy_ci95=[0.4, 0.46 + 0.01 * k],
                                                  season_accuracy_ci95=[0.5, 0.52])
    assert "at most $\\pm$3.5 points" in robustness.latex_table(results)
    viz.apply_style()
    fig = robustness.plot(results)
    assert len(fig.axes) == len(robustness.FIGURE_METRICS) * len(robustness.CORRUPTIONS)
    assert len(fig.axes[0].lines) == 2
    fig.savefig(tmp_path / "robustness.png", dpi=40)  # renders (viz.save is exercised by the script test)
    points = {"brand/majority_given_category": {"accuracy": 0.3}, "price/median_by_category": {"within_25pct": 0.2}}
    assert robustness.reference_lines(points) == {"brand_accuracy": 0.3, "price_within_25pct": 0.2}
    fig = robustness.plot(results, reference=robustness.reference_lines(points))
    assert len(fig.axes[0].lines) == 3 and len(fig.axes[6].lines) == 2  # no season reference given
    assert fig.legends[0].get_texts()[-1].get_text() == "no image (category only)"


def test_scripts_report_from_saved_results(tmp_path, capsys):
    script = load_script("eval_robustness_final")
    results = synthetic_results(["heads_clip_vitb16"])
    del results["runs"]["heads_clip_vitb16"]["dark"]  # a run still in progress
    assert "nan" in script.summary(results)
    script.report_assets(results, tmp_path, "fashiongen")
    assert (tmp_path / "figures" / "robustness.pdf").exists()
    assert "Frozen CLIP + category" in (tmp_path / "tables" / "robustness.tex").read_text()
    script.report_assets({"runs": {"other": {}}}, tmp_path / "none", "fashiongen")
    assert not (tmp_path / "none").exists() and "no figure" in capsys.readouterr().out

    undefined = {"mean": None}
    stage = {"randomized": "head", "grad_cam": undefined, "rollout": {"mean": 1.0}}
    text = load_script("explain").report({"sanity": {
        "n_images": 2, "between_images": {"grad_cam": {"mean": 0.1}, "rollout": undefined},
        "top1_vs_top2_class": {"grad_cam": {"mean": 0.0}}, "input_noise": {"grad_cam": undefined, "rollout": undefined},
        "randomization": [stage]}})
    assert "n/a" in text and "1.00" in text


# ---- explanations -------------------------------------------------------------------------------------------------


def test_grad_cam_shapes_and_range(tiny_clip, images):
    x, inputs = images
    cams, probs = explain.grad_cam(tiny_clip, x, inputs)
    assert cams.shape == (3, 4, 4) and probs.shape == (3, 3)
    assert torch.isfinite(cams).all() and (cams >= 0).all() and (cams.flatten(1).amax(1) > 0).all()
    assert torch.allclose(probs.sum(1), torch.ones(3))
    up = explain.upsample(cams, 32)
    assert up.shape == (3, 32, 32) and up.min() >= 0 and np.allclose(up.reshape(3, -1).max(1), 1)
    assert all(p.grad is None and p.requires_grad for p in tiny_clip.parameters())  # parameters left untouched


def test_grad_cam_on_last_block_output_is_degenerate(tiny_clip, images):
    # Only [CLS] of the last block reaches the heads: its patch tokens get exactly zero gradient.
    x, inputs = images
    cams, _ = explain.grad_cam(tiny_clip, x, inputs, layer=explain.blocks(tiny_clip)[-1])
    assert (cams == 0).all()
    check = explain.layer_check(tiny_clip, x, inputs, np.full((3, 32, 32, 3), 128, dtype=np.uint8))
    assert check["last block output"]["all_zero_maps"] == 3
    default = check["last block, LayerNorm 1 (default)"]
    assert default["all_zero_maps"] == 0 and default["foreground_energy"]["mean"] == pytest.approx(1.0)
    assert {"peak_on_high_norm_token", "mass_on_high_norm_tokens", "worse_than_uniform"} <= set(default)
    assert "attention rollout" in check and check["high_norm_token_share"]["n"] == 3
    high = explain.high_norm_tokens(tiny_clip, x)
    assert high.shape == (3, 16) and high.dtype == torch.bool


def test_grad_cam_matches_plain_autograd(tiny_clip, images):
    x, inputs = images
    layer, store = explain.default_layer(tiny_clip), {}

    def keep(module, args, output):
        output.retain_grad()
        store["tokens"] = output

    handle = layer.register_forward_hook(keep)
    logits = tiny_clip(x, inputs)["brand"]
    logits.gather(1, logits.argmax(1, keepdim=True)).sum().backward()
    handle.remove()
    tokens, grads = store["tokens"][:, 1:].detach(), store["tokens"].grad[:, 1:]
    expected = torch.relu((tokens * grads.mean(1, keepdim=True)).sum(-1)).reshape(3, 4, 4)
    tiny_clip.zero_grad(set_to_none=True)
    assert torch.allclose(explain.grad_cam(tiny_clip, x, inputs)[0], expected, rtol=1e-4, atol=1e-6)


def test_grad_cam_responds_to_input_target_and_category(tiny_clip, images):
    x, inputs = images
    cams, _ = explain.grad_cam(tiny_clip, x, inputs)
    x2 = x.clone()
    x2[0, :, :16, :16] += 3.0  # perturb one quadrant of the first image only
    cams2, _ = explain.grad_cam(tiny_clip, x2, inputs)
    assert not torch.allclose(cams[0], cams2[0])
    assert torch.allclose(cams[1:], cams2[1:], rtol=1e-4, atol=1e-6)  # images in a batch are explained independently
    other = explain.grad_cam(tiny_clip, x, inputs, target=[2, 2, 2])[0]
    fixed = explain.grad_cam(tiny_clip, x, inputs, target=[0, 0, 0])[0]
    assert not torch.allclose(other, fixed)
    flipped = explain.grad_cam(tiny_clip, x, {"category": 1 - inputs["category"]}, target=[0, 0, 0])[0]
    assert not torch.allclose(flipped, fixed)  # the FiLM conditioning on the category reaches the map
    price, value = explain.grad_cam(tiny_clip, x, inputs, task="price")  # regression output: no target needed
    assert price.shape == (3, 4, 4) and value.shape == (3,)


def test_attention_rollout_synthetic():
    t, k = 1 + 9, 5  # [CLS] + 3 x 3 patches; [CLS] attends to token k in every block
    eye = torch.eye(t).expand(2, 4, t, t)
    assert torch.allclose(explain.attention_rollout([eye, eye]), torch.zeros(2, 3, 3))
    a = torch.eye(t).repeat(2, 4, 1, 1)
    a[:, :, 0] = 0
    a[:, :, 0, k] = 1
    roll = explain.attention_rollout([a, a, a])
    assert roll.shape == (2, 3, 3) and int(roll[0].argmax()) == k - 1
    assert torch.allclose(roll.flatten(1).sum(1), torch.full((2,), 1 - 0.5 ** 3))  # mass that left [CLS]


def test_clip_rollout_uses_eager_attention_and_restores_it(tiny_clip, images):
    x, _ = images
    before = explain.clip_vision(tiny_clip).config._attn_implementation
    roll = explain.clip_rollout(tiny_clip, x)
    assert roll.shape == (3, 4, 4) and torch.isfinite(roll).all() and (roll > 0).all()
    assert explain.clip_vision(tiny_clip).config._attn_implementation == before


def test_randomization_changes_maps_and_restores_weights(tiny_clip, images):
    x, inputs = images
    state = {k: v.clone() for k, v in tiny_clip.state_dict().items()}
    cams, probs = explain.grad_cam(tiny_clip, x, inputs)
    stages = explain.cascade(tiny_clip, n_blocks=2)
    assert [name for name, _ in stages] == ["head", "head + last 1 block", "head + last 2 blocks"]
    with explain.randomized(stages[1][1]):
        changed = explain.grad_cam(tiny_clip, x, inputs, target=probs.argmax(1))[0]
        assert not torch.equal(tiny_clip.heads["brand"][1].weight, state["heads.brand.1.weight"])
    assert all(torch.equal(v, state[k]) for k, v in tiny_clip.state_dict().items())
    sims = [explain.rank_similarity(a, b) for a, b in zip(cams, changed)]
    assert np.isfinite(sims).any() and np.nanmax(sims) < 0.999

    s = explain.sanity_checks(tiny_clip, x, inputs, n_blocks=2)
    assert s["n_images"] == 3 and s["between_images"]["grad_cam"]["n"] == 3
    assert s["input_noise"]["grad_cam"]["n"] == 3 and s["input_noise"]["noise_std"] == 0.02
    assert len(s["randomization"]) == 3
    assert s["randomization"][0]["rollout"]["mean"] == pytest.approx(1.0)  # the head does not affect rollout
    assert all(torch.equal(v, state[k]) for k, v in tiny_clip.state_dict().items())


def test_rank_similarity_and_describe():
    a = np.arange(16.0).reshape(4, 4)
    assert explain.rank_similarity(a, a) == pytest.approx(1.0)
    assert explain.rank_similarity(a, -a) == pytest.approx(-1.0)
    assert np.isnan(explain.rank_similarity(a, np.zeros((4, 4))))
    d = explain.describe([0.2, 0.4, float("nan")])
    assert d["mean"] == pytest.approx(0.3) and d["n"] == 2 and d["n_undefined"] == 1
    assert explain.describe([float("nan")])["mean"] is None


def test_relative_between_image_checks_and_foreground_mask():
    prior = torch.arange(16.0).reshape(1, 4, 4).repeat(3, 1, 1)  # a fixed map that ignores the image
    assert np.allclose(explain.image_specificity(prior, prior), 0)
    g = torch.Generator().manual_seed(0)
    maps = torch.rand(4, 4, 4, generator=g)  # maps that follow each image, stable under a tiny retest change
    assert min(explain.image_specificity(maps, maps + 1e-4 * torch.rand(4, 4, 4, generator=g))) > 0.5
    assert min(explain.follows_own_foreground(maps, maps)) > 0.5
    # backdrop = near-white region connected to the border: a white panel enclosed by the garment is foreground
    img = np.full((32, 32, 3), 255, dtype=np.uint8)
    img[8:24, 8:24] = 30
    img[12:20, 12:20] = 252
    mask = explain.foreground_mask(img)
    assert mask[16, 16] and not mask[0, 0] and mask.mean() == pytest.approx(0.25)
    pooled = explain.pooled_masks([img], (4, 4))
    assert pooled.shape == (1, 4, 4) and float(pooled[0, 0, 0]) == 0 and float(pooled[0, 1, 1]) == 1


def test_interpret_scores_randomization_and_class_checks_not_between_images():
    def d(m):
        return {"mean": m}

    sanity = {"n_images": 12,  # shaped like the frozen model's numbers
              "between_images": {"grad_cam": d(0.02), "rollout": d(0.78), "foreground_mask": d(0.82)},
              "image_specificity": {"grad_cam": d(0.67), "rollout": d(0.17), "foreground_mask": d(0.18)},
              "top1_vs_top2_class": {"grad_cam": d(-0.04)},
              "input_noise": {"noise_std": 0.02, "grad_cam": d(0.69), "rollout": d(0.95)},
              "randomization": [{"randomized": "head", "grad_cam": d(-0.06), "rollout": d(1.0)},
                                {"randomized": "head + last 3 blocks", "grad_cam": d(0.08), "rollout": d(0.998)}]}
    layer_check = {"n_images": 64, "foreground_area": d(0.3),
                   "last block, LayerNorm 1 (default)": {"foreground_energy": d(0.45), "worse_than_uniform": d(0.25)}}
    out = explain.interpret(sanity, layer_check, [{"grad_cam_foreground_energy": v} for v in (0.3, 0.7, np.nan)])
    c = out["checks"]
    assert (c["randomization"]["grad_cam"], c["randomization"]["rollout"]) == (True, False)
    assert (c["class_sensitivity"]["grad_cam"], c["class_sensitivity"]["rollout"]) == (True, False)
    assert (c["image_specificity"]["grad_cam"], c["image_specificity"]["rollout"]) == (True, True)
    assert c["between_images"]["pass_fail"] is None
    assert "rollout maps are about as similar across images as the silhouettes" in c["between_images"]["statement"]
    assert "Grad-CAM maps are far less similar" in c["between_images"]["statement"]
    assert out["summary"].startswith("Grad-CAM passes both the randomization and the class-sensitivity check; "
                                     "rollout passes neither")
    assert "only moderately stable" in c["input_noise_control"]["statement"]
    assert "not on the garment" in out["foreground_energy"]["statement"]
    assert out["examples"] == {**out["examples"], "n": 2, "grad_cam_mostly_on_backdrop": 1}
    sanity["between_images"]["rollout"] = d(0.95)  # the wording follows the numbers
    assert "rollout maps are more similar" in explain.interpret(sanity)["checks"]["between_images"]["statement"]


def test_select_examples_one_correct_one_wrong_per_frequent_class():
    true = np.array([0, 0, 0, 0, 1, 1, 1, 2, 2, 3])
    pred = np.array([0, 0, 1, 2, 1, 0, 1, 2, 2, 3])
    picks = explain.select_examples(true, pred, n=6, seed=0)
    assert [(c, ok) for _, c, ok in picks] == [(0, True), (0, False), (1, True), (1, False), (2, True)]
    assert all((pred[r] == true[r]) == ok and true[r] == c for r, c, ok in picks)
    assert picks == explain.select_examples(true, pred, n=6, seed=0)
    assert len(explain.select_examples(true, pred, n=2)) == 2


@pytest.fixture
def accelerator(monkeypatch):
    """The 'meta' device standing in for MPS / CUDA (the tests never touch a GPU): like any non-CPU device it refuses
    Tensor.numpy() / np.asarray and binary ops with CPU tensors. Meta tensors hold no data, so explain._host -- the
    one way maps leave the device -- returns seeded random CPU values of the right shape for them."""
    device, real, g = torch.device("meta"), explain._host, torch.Generator().manual_seed(0)
    with pytest.raises(TypeError):  # the stand-in fails exactly as MPS did in the bug it guards against
        np.asarray(torch.ones(2, device=device))
    with pytest.raises(RuntimeError):
        torch.ones(2, device=device) + torch.ones(2)
    monkeypatch.setattr(explain, "_host", lambda t: real(t) if t.device.type == "cpu" else torch.rand(
        t.shape, generator=g))
    return device


def test_explanations_run_on_a_non_cpu_device(tiny_clip, images, accelerator):
    x, inputs = images
    model, x = tiny_clip.to(accelerator), x.to(accelerator)
    inputs = {k: v.to(accelerator) for k, v in inputs.items()}
    cams, probs = explain.grad_cam(model, x, inputs)
    out = [cams, probs, explain.clip_rollout(model, x), explain.high_norm_tokens(model, x),
           explain.grad_cam(model, x, inputs, target=torch.tensor([0, 1, 2]))[0]]  # a CPU target
    assert all(t.device.type == "cpu" for t in out) and cams.shape == (3, 4, 4)
    assert np.isfinite(explain.rank_similarity(cams[0], torch.rand(4, 4, device=accelerator)))
    assert explain.upsample(cams, 32).shape == (3, 32, 32)
    imgs = np.full((3, 32, 32, 3), 255, dtype=np.uint8)
    imgs[:, 8:24, 8:24] = 30
    s = explain.sanity_checks(model, x, inputs, n_blocks=2, images=imgs)
    assert s["n_images"] == 3 and len(s["randomization"]) == 3 and s["between_images"]["foreground_mask"]["n"] == 3
    check = explain.layer_check(model, x, inputs, imgs, batch_size=2)  # two chunks, mixed CPU masks / device input
    assert check["n_images"] == 3 and "attention rollout" in check
    assert explain.interpret(s, check)["checks"]["randomization"]["criterion"]
    assert all(p.device == accelerator for p in model.parameters())  # nothing was moved off the device


def test_randomized_draws_on_the_cpu_like_reset_parameters(tiny_clip):
    import copy

    head, ref = tiny_clip.heads["brand"], copy.deepcopy(tiny_clip.heads["brand"])
    trained = head[1].weight.detach().clone()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(3)
        ref[1].reset_parameters()
    state = torch.random.get_rng_state()
    with explain.randomized([head], seed=3):
        assert torch.equal(head[1].weight, ref[1].weight) and torch.equal(head[1].bias, ref[1].bias)
        assert not torch.equal(head[1].weight, trained)
    assert torch.equal(head[1].weight, trained) and torch.equal(torch.random.get_rng_state(), state)


def test_explain_script_on_a_non_cpu_device(dataset, tmp_path, monkeypatch, accelerator):
    """scripts/explain.py end to end with the model on the stand-in device, as the queue runs it on MPS."""
    script = load_script("explain")
    with torch.device(accelerator):
        model = make_model(TinyCLIP(image_size=224, patch_size=56))  # the eval transform's 224 px crops
    ckpt = {"config": {"dataset": "fashiongen", "backbone": "clip_vitb16"}, "classes": CLASSES, "inputs": INPUTS,
            "regress": REGRESS, "state_dict": {}}
    rng = np.random.default_rng(0)
    monkeypatch.setattr(script, "default_device", lambda: accelerator)
    monkeypatch.setattr(script, "load_checkpoint", lambda path, device: (model, dict(ckpt)))
    monkeypatch.setattr(script, "predict", lambda m, loader, device, *a: {  # finetune.predict moves to the CPU itself
        t: rng.dirichlet(np.ones(len(c)), len(loader.dataset)) for t, c in CLASSES.items()})
    checkpoint = tmp_path / "toy_explain.pt"
    checkpoint.write_bytes(b"weights")
    out = tmp_path / "explain_toy_explain.json"
    monkeypatch.setattr("sys.argv", ["explain.py", str(checkpoint), "--n", "4", "--layer-check", "4",
                                     "--out", str(tmp_path / "figures"), "--results", str(out)])
    script.main()
    result = json.loads(out.read_text())
    assert result["device"] == "meta" and result["run"] == "toy_explain" and len(result["examples"]) >= 2
    assert result["checkpoint"]["sha1"] == robustness.checkpoint_identity(checkpoint)["sha1"]
    assert result["layer_check_val"]["n_images"] == 4 and "interpretation" in result
    assert {p.name for p in (tmp_path / "figures").iterdir()} == {"explain_toy_explain_images.pdf",
                                                                  "explain_toy_explain_images.png"}
    # another run's images: own names, the run's own figure and JSON are kept
    monkeypatch.setattr(paths, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr("sys.argv", ["explain.py", str(checkpoint), "--examples-from", str(out), "--layer-check", "0",
                                     "--out", str(tmp_path / "figures")])
    script.main()
    on = json.loads((tmp_path / "results" / "fashiongen" / "explain_toy_explain_on_toy_explain.json").read_text())
    assert [e["image_id"] for e in on["examples"]] == [e["image_id"] for e in result["examples"]]
    assert "layer_check_val" not in on and json.loads(out.read_text()) == result
    assert {p.name for p in (tmp_path / "figures").iterdir()} >= {"explain_toy_explain_on_toy_explain_images.png",
                                                                  "explain_toy_explain_images.png"}


def test_foreground_energy_and_figure(tmp_path):
    from thriftfindr import viz

    img = np.full((32, 32, 3), 255, dtype=np.uint8)
    img[8:24, 8:24] = 30  # a dark garment on a white background
    mask = explain.foreground_mask(img)
    assert mask.mean() == pytest.approx(0.25)
    assert explain.energy_share(mask.astype(float), mask) == pytest.approx(1.0)
    assert explain.energy_share(np.ones((32, 32)), mask) == pytest.approx(0.25)
    heat = np.random.default_rng(0).random((32, 32))
    examples = [{"image": img, "cam": heat, "rollout": heat, "cls": c, "correct": ok, "caption": "pred: A (50%)"}
                for c in ("A", "B") for ok in (True, False)]
    viz.apply_style()
    fig = explain.figure(examples)
    assert len(fig.axes) == 2 * 6
    assert viz.save(fig, "explain_test_images", tmp_path).exists()
