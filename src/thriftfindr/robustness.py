"""Test-set metrics under fixed phone-photo corruptions (blur, glare, rotation, perspective, JPEG, low light).

Each test image's corruption is seeded by its image id (ManifestDataset), so every model sees identical corrupted
images whatever the row order or subset. evaluate_run scores one checkpoint (fine-tuned, or frozen heads with the
pretrained encoder re-attached) on every task, with the model's inputs (the garment category) passed as in training:
accuracy and macro-F1 per class task (with a product-grouped bootstrap interval for accuracy), MdAPE and the share
within 25% for price. run() merges the results of several checkpoints into one JSON file, condition by condition, so
an interrupted evaluation resumes where it stopped. The file records each run's checkpoint identity (path, size,
modification time, SHA-1): saved conditions are only reused for the very same weights, and a run whose checkpoint
changed (e.g. retrained under the same name) is recomputed from scratch, never mixed. After each run the clean
condition is compared with the run's own test metrics (exported scores, results JSON). report_problems() says
whether the file is the complete report evaluation (every report model whose checkpoint exists, at least the two
fine-tuned ones, all 19 conditions on the full test split, computed with the current checkpoints); only then do
scripts write the report figure, table and the completion marker (completion_marker). plot() and latex_table() turn
the file into the report figure and table.

evaluate_checkpoint / evaluate_frozen_probe are the midterm versions (class accuracy only, used by
scripts/eval_robustness.py).
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from thriftfindr import baselines, evaluation, features, paths, scores as exported
from thriftfindr.data import manifest, registry
from thriftfindr.data.dataset import ManifestDataset, label_maps
from thriftfindr.data.transforms import CORRUPTIONS, SEVERITIES, eval_transform
from thriftfindr.finetune import load_checkpoint, predict
from thriftfindr.models.backbones import BACKBONES, default_device, load_encoder

CONDITIONS = (("clean", 0), *((kind, sev) for kind in CORRUPTIONS for sev in SEVERITIES))
# The report's models, in plotting order (at most three: the validated palette has three colours).
RUN_LABELS = {"heads_clip_vitb16": "Frozen CLIP + category",
              "clip_vitb16_strong_category": "Fine-tuned + category",
              "clip_vitb16_strong_noinputs_category": "Fine-tuned, image only"}
# Both fine-tuned models must be in a complete report evaluation; the frozen heads whenever their checkpoint exists.
FINETUNED_RUNS = ("clip_vitb16_strong_category", "clip_vitb16_strong_noinputs_category")
CORRUPTION_NAMES = {c: ("JPEG" if c == "jpeg" else c.capitalize()) for c in CORRUPTIONS}
# Clean-condition metrics compared with the run's own test results, and the differences worth a warning
# (percentage points; the same images and weights should agree to an image or two, i.e. < 0.1 points).
CLEAN_CHECK = {"brand_accuracy": 0.5, "season_accuracy": 0.5, "price_mdape_pct": 0.5, "price_within_25pct": 0.5}
FIGURE_METRICS = (("brand_accuracy", "brand acc. (%)"), ("season_accuracy", "season acc. (%)"),
                  ("price_within_25pct", "price within 25% (%)"))
TABLE_METRICS = (("brand_accuracy", "Brand accuracy (\\%)", True), ("season_accuracy", "Season accuracy (\\%)", True),
                 ("price_mdape_pct", "Price MdAPE (\\%, lower is better)", False))


def _conditions(corruptions, severities):
    yield ("clean", 0)
    for kind in corruptions:
        for sev in severities:
            yield (kind, sev)


def _accuracies(scores: dict, df, classes) -> dict:
    return {t: float((scores[t].argmax(1) == df[t].map({c: i for i, c in enumerate(n)}).to_numpy()).mean())
            for t, n in classes.items()}


def _loader(test, dataset, backbone, classes, condition, batch_size, num_workers):
    corruption = None if condition[0] == "clean" else condition
    ds = ManifestDataset(test, paths.dataset_dir(dataset), eval_transform(BACKBONES[backbone]), classes,
                         corruption=corruption)
    return DataLoader(ds, batch_size=batch_size, num_workers=num_workers)


def _nest(flat: dict) -> dict:
    out: dict = {}
    for (kind, sev), acc in flat.items():
        out.setdefault(kind, {})[str(sev)] = acc
    return out


def evaluate_checkpoint(checkpoint, corruptions=CORRUPTIONS, severities=SEVERITIES,
                        batch_size: int = 128, num_workers: int = 6) -> dict:
    device = default_device()
    model, ckpt = load_checkpoint(checkpoint, device)
    cfg, classes = ckpt["config"], ckpt["classes"]
    columns = {**classes, **ckpt.get("inputs", {})}  # the loader must also yield the model's inputs
    df = manifest.load(cfg["dataset"])
    test = df[df.split == "test"].reset_index(drop=True)
    flat = {}
    for cond in tqdm(list(_conditions(corruptions, severities)),
                     desc=f"robustness {cfg['backbone']}_{cfg.get('aug', 'frozen')}"):  # heads checkpoints: no aug
        loader = _loader(test, cfg["dataset"], cfg["backbone"], columns, cond, batch_size, num_workers)
        flat[cond] = _accuracies(predict(model, loader, device), test, classes)
    return _nest(flat)


@torch.inference_mode()
def evaluate_frozen_probe(dataset: str, backbone: str, probe_C: dict[str, float], corruptions=CORRUPTIONS,
                          severities=SEVERITIES, batch_size: int = 128, num_workers: int = 6) -> dict:
    """Fit the linear probe on clean cached train features, then score corrupted test images."""
    spec = registry.get(dataset)
    df = manifest.load(dataset)
    classes = label_maps(df, spec.tasks)
    train, test = df[df.split == "train"], df[df.split == "test"].reset_index(drop=True)
    X_train = features.load(dataset, backbone, train)
    probes = {}
    for t, names in classes.items():
        y = train[t].map({c: i for i, c in enumerate(names)}).to_numpy()
        probes[t] = baselines.fit_linear_probe(X_train, y, X_train[:1], y[:1], Cs=(probe_C[t],))
    device = default_device()
    encoder = load_encoder(backbone).to(device).eval()
    flat = {}
    for cond in tqdm(list(_conditions(corruptions, severities)), desc=f"robustness {backbone}_frozen_probe"):
        loader = _loader(test, dataset, backbone, classes, cond, batch_size, num_workers)
        X = np.concatenate([encoder(x.to(device)).float().cpu().numpy() for x, _ in loader])
        flat[cond] = _accuracies({t: baselines.probe_scores(p, X) for t, p in probes.items()}, test, classes)
    return _nest(flat)


# ---- Final evaluation: every task, merged into one results file ------------------------------------------------


def eval_subset(df: pd.DataFrame, limit: int | None = None, seed: int = 0) -> pd.DataFrame:
    """Test rows to evaluate: all of them, or a fixed random `limit` of them kept in manifest order (the manifest
    is sorted by product, so its first rows would all be one brand)."""
    test = df[df.split == "test"].reset_index(drop=True)
    if limit is None or limit >= len(test):
        return test
    keep = np.sort(np.random.default_rng(seed).permutation(len(test))[:limit])
    return test.iloc[keep].reset_index(drop=True)


def task_metrics(scores: dict[str, np.ndarray], df: pd.DataFrame, classes: dict[str, list[str]],
                 regress=(), groups=None) -> dict[str, float]:
    """Flat metrics, e.g. brand_accuracy, brand_macro_f1, price_mdape_pct, price_within_25pct, with the definitions
    of evaluation.py (macro-F1 over all classes, price only where the true value is positive). With groups (one id
    per row, e.g. the product), also 95% bootstrap intervals that resample whole groups: <task>_accuracy_ci95 and
    <col>_within_25pct_ci95."""
    out = {}
    groups = None if groups is None else np.asarray(groups)
    for t, names in classes.items():
        y, pred = df[t].map({c: i for i, c in enumerate(names)}).to_numpy(), scores[t].argmax(1)
        out[f"{t}_accuracy"] = float((pred == y).mean())
        out[f"{t}_macro_f1"] = float(f1_score(y, pred, average="macro", labels=np.arange(len(names)),
                                              zero_division=0))
        if groups is not None:
            out[f"{t}_accuracy_ci95"] = evaluation.group_bootstrap_ci(pred == y, groups)
    for t in regress:
        y = pd.to_numeric(df[t], errors="coerce").to_numpy(dtype=float)
        ok = y > 0
        m = evaluation.price_metrics(y[ok], scores[t][ok])
        out[f"{t}_mdape_pct"], out[f"{t}_within_25pct"] = m["mdape_pct"], m["within_25pct"]
        if groups is not None:
            within = np.abs(scores[t][ok] - y[ok]) / y[ok] <= 0.25
            out[f"{t}_within_25pct_ci95"] = evaluation.group_bootstrap_ci(within, groups[ok])
    return out


def evaluate_run(checkpoint, test: pd.DataFrame, dataset: str, done: dict | None = None, conditions=CONDITIONS,
                 batch_size: int = 128, num_workers: int = 4, on_result=None) -> dict:
    """{condition: {severity: metrics}} of one checkpoint on the given test rows. Conditions already in `done` are
    kept, not recomputed (the caller makes sure they come from this checkpoint), and the model is only loaded if
    something is left; on_result(results) is called after every condition (to save progress)."""
    out = {kind: dict(sevs) for kind, sevs in (done or {}).items()}
    todo = [(kind, sev) for kind, sev in conditions if str(sev) not in out.get(kind, {})]
    if not todo:
        return out
    device = default_device()
    model, ckpt = load_checkpoint(checkpoint, device)
    ckpt.pop("state_dict", None)  # the weights live in the model now: don't keep a second copy in RAM
    cfg, classes = ckpt["config"], ckpt["classes"]
    if cfg["dataset"] != dataset:
        raise ValueError(f"{checkpoint} was trained on {cfg['dataset']!r}, not {dataset!r}")
    columns = {**classes, **ckpt.get("inputs", {})}  # the loader must also yield the model's inputs
    groups = test.group_id.to_numpy() if "group_id" in test else None
    for cond in tqdm(todo, desc=f"robustness {Path(checkpoint).stem}", unit="condition"):
        loader = _loader(test, dataset, cfg["backbone"], columns, cond, batch_size, num_workers)
        scores = predict(model, loader, device, ckpt.get("regress", {}))
        out.setdefault(cond[0], {})[str(cond[1])] = task_metrics(scores, test, classes, model.regress, groups)
        if on_result is not None:
            on_result(out)
    return out


class ResultsMismatch(ValueError):
    """Saved results that cannot be merged with this evaluation (another manifest or another test subset)."""


def load_results(path: Path, fingerprint: str, n_test: int, overwrite: bool = False) -> dict:
    """Saved results to extend, or an empty file. Results computed on another manifest or another number of test
    images cannot be merged: that is an error (ResultsMismatch) unless overwrite (then they are dropped), so a smoke
    test can never mix into, or silently wipe, a full evaluation."""
    fresh = {"manifest_fingerprint": fingerprint, "n_test": n_test, "runs": {}, "checkpoints": {}}
    if not Path(path).exists():
        return fresh
    saved = json.loads(Path(path).read_text())
    if (saved.get("manifest_fingerprint"), saved.get("n_test")) == (fingerprint, n_test):
        saved.setdefault("checkpoints", {})
        return saved
    if overwrite:
        return fresh
    raise ResultsMismatch(f"{path} holds results for manifest {saved.get('manifest_fingerprint')} on "
                          f"{saved.get('n_test')} test images, not {fingerprint} on {n_test}; pass overwrite "
                          "(--overwrite) to replace them, or write elsewhere (--out)")


def write_json(path: Path, obj) -> None:
    """Write to a temporary file, then rename, so an interruption never leaves a truncated file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def _shown(path: Path) -> str:
    """A path as stored in result files: relative to the repository when inside it."""
    path = Path(path).absolute()
    try:
        return str(path.relative_to(paths.REPO_ROOT))
    except ValueError:
        return str(path)


def _sha1(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


_SHA1_CACHE: dict[tuple, str] = {}


def checkpoint_identity(path) -> dict:
    """What identifies a checkpoint's weights: path, size, modification time and the SHA-1 of the file (the SHA-1
    decides; hashed once per file version and process, about a second for a fine-tuned checkpoint)."""
    path = Path(path)
    st = path.stat()
    key = (str(path.resolve()), st.st_size, st.st_mtime_ns)
    if key not in _SHA1_CACHE:
        _SHA1_CACHE[key] = _sha1(path)
    return {"path": _shown(path), "size": st.st_size, "mtime": st.st_mtime,
            "modified": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime)), "sha1": _SHA1_CACHE[key]}


def results_path(dataset: str = "fashiongen") -> Path:
    """The report's results file (outputs/results/<dataset>/robustness_final.json); its completion marker, the
    queue's done marker, is marker_path(results_path(dataset))."""
    return paths.RESULTS_DIR / dataset / "robustness_final.json"


def manifest_key(dataset: str, df: pd.DataFrame | None = None) -> tuple[str, int]:
    """(fingerprint of the manifest's task, input and regression columns, number of test images): what a complete
    report evaluation is computed on."""
    spec = registry.get(dataset)
    df = manifest.load(dataset) if df is None else df
    return manifest.fingerprint(df, (*spec.tasks, *spec.inputs, *spec.regress)), int((df.split == "test").sum())


def run(checkpoints, out_path: Path, dataset: str = "fashiongen", limit: int | None = None, overwrite: bool = False,
        conditions=CONDITIONS, **loader_kwargs) -> dict:
    """Evaluate every checkpoint (run name = file stem) and merge into out_path, saving after every condition.
    Saved conditions of a run are reused only if they were computed with the same checkpoint file (SHA-1); otherwise
    that run is recomputed from scratch, with a warning. After each run the clean condition is compared with the
    run's own test metrics (results['clean_check'], printed). A subset (limit) never goes into the report's file."""
    names = [Path(c).stem for c in checkpoints]
    if len(set(names)) < len(names):
        raise ValueError(f"two checkpoints share a run name (file stem): {names}")
    df = manifest.load(dataset)
    test = eval_subset(df, limit)
    if len(test) < int((df.split == "test").sum()) and Path(out_path).resolve() == results_path(dataset).resolve():
        raise ResultsMismatch(f"a subset of {len(test)} test images is never written to the report's results "
                              f"{_shown(out_path)}: write elsewhere (--out)")
    results = load_results(out_path, manifest_key(dataset, df)[0], len(test), overwrite)
    for checkpoint, name in zip(checkpoints, names):
        identity = checkpoint_identity(checkpoint)
        done = {} if overwrite else results["runs"].get(name, {})
        saved = results["checkpoints"].get(name)
        if done and (saved or {}).get("sha1") != identity["sha1"]:
            why = "no checkpoint identity was saved with them" if saved is None else \
                f"they were computed with {saved.get('path')} (SHA-1 {saved.get('sha1', '?')[:10]}, modified " \
                f"{saved.get('modified')}), not this file (SHA-1 {identity['sha1'][:10]}, modified " \
                f"{identity['modified']})"
            print(f"warning: the saved results of {name} in {out_path} are dropped and recomputed: {why}")
            done = {}
            results["runs"].pop(name, None)
            results["checkpoints"].pop(name, None)
            results.get("clean_check", {}).pop(name, None)
            write_json(out_path, results)

        def save(partial: dict, name: str = name, identity: dict = identity) -> None:
            results["runs"][name] = partial
            results["checkpoints"][name] = identity
            write_json(out_path, results)

        results["runs"][name] = evaluate_run(checkpoint, test, dataset, done, conditions, on_result=save,
                                             **loader_kwargs)
        results["checkpoints"][name] = identity
        clean = results["runs"][name].get("clean", {}).get("0")
        if clean:
            check = clean_check(clean, reference_metrics(name, test, dataset))
            results.setdefault("clean_check", {})[name] = check
            print(format_clean_check(name, check))
        write_json(out_path, results)
    return results


def reference_metrics(run_name: str, test: pd.DataFrame, dataset: str) -> dict[str, dict[str, float]]:
    """A run's own test metrics on exactly these rows, where available: recomputed from its exported scores
    (outputs/scores/<dataset>/<run>.npz; any test subset), and read from its results JSON (<run>.json for frozen
    heads, finetune_<run>.json for fine-tuned models; full test split only)."""
    out = {}
    path = exported.scores_path(dataset, run_name)
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            pos = {i: k for k, i in enumerate(data["test_image_id"]) if "test_image_id" in data.files} \
                if "test_image_id" in data.files else {}
            if pos and all(i in pos for i in test.image_id):
                rows = np.array([pos[i] for i in test.image_id])
                s = {t: data[f"test_{t}_prob"][rows] for t in meta["classes"]}
                s.update({t: data[f"test_{t}_pred"][rows] for t in meta.get("regress", {})})
                out[f"exported scores ({_shown(path)})"] = task_metrics(s, test, meta["classes"],
                                                                        tuple(meta.get("regress", {})))
    for name in (f"{run_name}.json", f"finetune_{run_name}.json"):
        path = paths.RESULTS_DIR / dataset / name
        if not path.exists():
            continue
        saved = json.loads(path.read_text()).get("test", {})
        flat = {}
        for t, m in saved.items():
            if not isinstance(m, dict) or m.get("n") != len(test):
                continue  # another test subset (or a summary entry such as 'joint')
            for key in ("accuracy", "macro_f1", "mdape_pct", "within_25pct"):
                if key in m:
                    flat[f"{t}_{key}"] = m[key]
        if flat:
            out[f"results JSON ({_shown(path)})"] = flat
    return out


def clean_check(clean: dict, references: dict[str, dict[str, float]]) -> dict:
    """Differences (percentage points) between the clean condition and each reference, for the CLEAN_CHECK
    metrics; 'large' lists the differences above their tolerance."""
    out = {}
    for source, ref in references.items():
        scale = {m: (1 if m.endswith("mdape_pct") else 100) for m in CLEAN_CHECK}
        diff = {m: scale[m] * (clean[m] - ref[m]) for m in CLEAN_CHECK if m in clean and m in ref}
        out[source] = {"reference": {m: ref[m] for m in diff}, "difference_pp": diff,
                       "large": sorted(m for m, d in diff.items() if abs(d) > CLEAN_CHECK[m])}
    return out


def format_clean_check(name: str, check: dict) -> str:
    if not check:
        return f"clean check {name}: no exported scores or results JSON to compare with"
    lines = []
    for source, c in check.items():
        diffs = ", ".join(f"{m} {d:+.2f}" for m, d in c["difference_pp"].items())
        lines.append(f"clean check {name} vs {source}: {diffs or 'no common metric'} (points)"
                     + (f"  WARNING: large difference in {', '.join(c['large'])}" if c["large"] else ""))
    return "\n".join(lines)


def report_problems(results: dict, fingerprint: str, n_test: int, checkpoint_dir: Path,
                    conditions=CONDITIONS) -> list[str]:
    """Why `results` are not (yet) the complete report evaluation; an empty list means complete: on the full test
    split of the current manifest, every report run (RUN_LABELS) whose checkpoint exists in checkpoint_dir, and at
    least the two fine-tuned ones (FINETUNED_RUNS), has every condition, computed with that very checkpoint file
    (SHA-1); a report run with results must still have its checkpoint."""
    problems = []
    if (results.get("manifest_fingerprint"), results.get("n_test")) != (fingerprint, n_test):
        problems.append(f"the results are for manifest {results.get('manifest_fingerprint')} on "
                        f"{results.get('n_test')} test images, not the full test split ({n_test} images) of "
                        f"{fingerprint}")
    runs, identities = results.get("runs", {}), results.get("checkpoints", {})
    for run in RUN_LABELS:
        path = Path(checkpoint_dir) / f"{run}.pt"
        if not path.exists():
            if run in FINETUNED_RUNS:
                problems.append(f"{run}: no checkpoint {_shown(path)} (yet)")
            elif run in runs:
                problems.append(f"{run}: has results but no checkpoint {_shown(path)} to verify them against")
            continue
        if run not in runs:
            problems.append(f"{run}: not evaluated")
            continue
        missing = [f"{kind}-{sev}" for kind, sev in conditions if str(sev) not in runs[run].get(kind, {})]
        if missing:
            problems.append(f"{run}: {len(missing)} of {len(conditions)} conditions missing "
                            f"({', '.join(missing[:4])}{', ...' if len(missing) > 4 else ''})")
        if identities.get(run, {}).get("sha1") != checkpoint_identity(path)["sha1"]:
            problems.append(f"{run}: the results were not computed with {_shown(path)} as it is now")
    return problems


def marker_path(out_path: Path) -> Path:
    """The completion marker of a results file: robustness_final.json -> robustness_final.complete."""
    return Path(out_path).with_suffix(".complete")


def completion_marker(results: dict, out_path: Path, conditions=CONDITIONS) -> dict:
    """Small JSON written next to a complete results file (report_problems() == []): what it certifies."""
    runs = [r for r in RUN_LABELS if r in results["runs"]]
    return {"results": _shown(out_path), "results_sha1": _sha1(Path(out_path)),
            "manifest_fingerprint": results["manifest_fingerprint"], "n_test": results["n_test"],
            "conditions": [[kind, sev] for kind, sev in conditions], "runs": runs,
            "checkpoints": {r: results["checkpoints"][r] for r in runs},
            "clean_check": {r: results.get("clean_check", {}).get(r) for r in runs},
            "written": time.strftime("%Y-%m-%d %H:%M:%S")}


# ---- Report figure and table ------------------------------------------------------------------------------------


def report_runs(results: dict) -> list[str]:
    """The report's models (RUN_LABELS) that have results, in plotting order."""
    return [r for r in RUN_LABELS if r in results["runs"]]


def _value(run: dict, kind: str, sev: int, metric: str) -> float:
    cond = "clean" if sev == 0 else kind
    return run.get(cond, {}).get(str(sev), {}).get(metric, np.nan)


def corruption_means(run: dict, metric: str, corruptions=CORRUPTIONS, severities=SEVERITIES) -> dict[str, float]:
    """Clean value, mean over severities per corruption, and the mean of those ("mean"); NaN where missing."""
    out = {"clean": _value(run, "clean", 0, metric)}
    for kind in corruptions:
        vals = [_value(run, kind, s, metric) for s in severities]
        out[kind] = float(np.mean(vals))  # NaN if a severity is missing: a partial mean would not be comparable
    out["mean"] = float(np.mean([out[k] for k in corruptions]))
    return out


def reference_lines(points: dict) -> dict[str, float]:
    """No-image reference per figure metric from reference_points.json: the majority class / median price given
    the category, i.e. what the category input alone achieves."""
    keys = {"brand_accuracy": ("brand/majority_given_category", "accuracy"),
            "season_accuracy": ("season/majority_given_category", "accuracy"),
            "price_within_25pct": ("price/median_by_category", "within_25pct")}
    return {m: points[k][f] for m, (k, f) in keys.items() if k in points}


def plot(results: dict, corruptions=CORRUPTIONS, metrics=FIGURE_METRICS, reference: dict | None = None):
    """Small multiples: one row per metric, one column per corruption, metric vs severity (0 = clean) per model;
    reference ({metric: value}, e.g. reference_lines) adds a dashed no-image line."""
    from thriftfindr import viz  # sets the Agg backend before pyplot loads

    import matplotlib.pyplot as plt

    runs, reference = report_runs(results), reference or {}
    fig, axes = plt.subplots(len(metrics), len(corruptions), figsize=(7.0, 1.3 * len(metrics) + 0.35),
                             sharex=True, sharey="row", squeeze=False)
    for i, (metric, ylabel) in enumerate(metrics):
        for j, kind in enumerate(corruptions):
            ax = axes[i][j]
            if metric in reference:
                ax.axhline(100 * reference[metric], color=viz.MUTED, linestyle="--", linewidth=0.8,
                           label="no image (category only)")
            for run, color, marker in zip(runs, viz.SERIES, viz.MARKERS):
                y = [100 * _value(results["runs"][run], kind, s, metric) for s in range(4)]
                ax.plot(range(4), y, color=color, marker=marker, markersize=3.5, linewidth=1.2,
                        label=RUN_LABELS[run])
            ax.set_xticks(range(4), ["0", "1", "2", "3"])
            if i == 0:
                ax.set_title(CORRUPTION_NAMES.get(kind, kind), loc="left")
            if i == len(metrics) - 1:
                ax.set_xlabel("severity")
        axes[i][0].set_ylabel(ylabel)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.22 / fig.get_figheight()), h_pad=0.6, w_pad=0.4)
    handles, labels = axes[0][0].get_legend_handles_labels()
    order = sorted(range(len(labels)), key=lambda k: labels[k].startswith("no image"))  # models first
    fig.legend([handles[k] for k in order], [labels[k] for k in order], loc="upper center",
               ncol=max(1, len(labels)), bbox_to_anchor=(0.5, 1.0))
    return fig


def latex_table(results: dict, corruptions=CORRUPTIONS) -> str:
    """Per model: clean, each corruption averaged over severities 1-3, and the mean of corruptions, for brand and
    season accuracy and price MdAPE; the best model per column in bold."""
    runs = report_runs(results)
    cols = ["clean", *corruptions, "mean"]
    lines = []
    for metric, title, higher_better in TABLE_METRICS:
        lines.append(f"\\multicolumn{{{len(cols) + 1}}}{{@{{}}l}}{{\\emph{{{title}}}}} \\\\")
        scale = 100 if metric.endswith(("accuracy", "within_25pct")) else 1
        vals = {r: corruption_means(results["runs"][r], metric, corruptions) for r in runs}
        best = {}
        for c in cols:
            finite = [scale * vals[r][c] for r in runs if np.isfinite(vals[r][c])]
            best[c] = (max if higher_better else min)(finite) if len(finite) > 1 else None
        for r in runs:
            cells = []
            for c in cols:
                v = scale * vals[r][c]
                cell = f"{v:.1f}" if np.isfinite(v) else "---"
                cells.append(f"\\textbf{{{cell}}}" if best[c] is not None and np.isfinite(v)
                             and round(v, 1) == round(best[c], 1) else cell)
            lines.append(f"\\quad {RUN_LABELS[r]} & " + " & ".join(cells) + " \\\\")
        lines[-1] += "\\midrule" if metric != TABLE_METRICS[-1][0] else ""
    head = " & ".join(["Clean", *(CORRUPTION_NAMES.get(k, k) for k in corruptions), "Mean"])
    n = results.get("n_test")
    caveats = []
    if any(r in FINETUNED_RUNS for r in runs):
        caveats.append("The fine-tuned models (seed 0 each) were trained with augmentations of the same "
                       "kinds (severity 1 lies within their range, except the sensor noise of low light)"
                       + (", the frozen model (its seed-0 heads) only on clean images, so the gap cannot be credited "
                          "to fine-tuning alone." if any(r not in FINETUNED_RUNS for r in runs) else "."))
    ci = [results["runs"][r].get("clean", {}).get("0", {}).get(f"{t}_accuracy_ci95") for r in runs
          for t in ("brand", "season")]
    if runs and all(ci):
        caveats.append(f"95\\% product-group bootstrap intervals of the clean accuracies are at most "
                       f"$\\pm${max(50 * (hi - lo) for lo, hi in ci):.1f} points.")
    return ("\\begin{table*}[t]\\centering\\small\n"
            f"\\caption{{Robustness to phone-photo corruptions on the Fashion-Gen test split ($n$ = {n:,} images). "
            "Clean, then each corruption averaged over severities 1--3, and the mean over the six corruptions. "
            "Corruptions are seeded per image, so every model sees the same corrupted photos; best model per column "
            "in bold. " + " ".join(caveats) + "}\\label{tab:robustness}\n"
            f"\\begin{{tabular}}{{@{{}}l{'c' * len(cols)}@{{}}}}\\toprule\n"
            f"Model & {head} \\\\\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\\end{table*}\n")
