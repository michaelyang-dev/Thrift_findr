"""Grad-CAM and attention-rollout maps of a checkpoint's brand predictions, with sanity checks.

python scripts/explain.py outputs/checkpoints/fashiongen/clip_vitb16_strong_category.pt --n 12
python scripts/explain.py outputs/checkpoints/fashiongen/clip_vitb16_strong_category.pt \
    --examples-from outputs/results/fashiongen/explain_heads_clip_vitb16.json    # the frozen model's images

For each of the n/2 brands most frequent in the split, one correct and one wrong brand prediction drawn with a fixed
seed (predictions from the run's exported scores in outputs/scores when they exist and agree with the checkpoint,
else computed). --examples-from explains the images of another run's explain JSON instead, in the same grid cells
(left: that run was right, right: it was wrong), so two models can be compared on identical photos. Maps are for the
predicted brand (--target true: for the true brand). Runs on MPS, CUDA or the CPU (THRIFTFINDR_DEVICE=cpu forces it).

Writes reports/final/figures/explain_<run>_images.{pdf,png} -- it shows Fashion-Gen images, so it is git-ignored and
must not be published -- and, last, outputs/results/<dataset>/explain_<run>.json: the checkpoint's identity, the
examples (with the share of each map's mass off the white backdrop), the sanity checks on them, the layer check on
validation images that confirms the hooked layer, and `interpretation`: which check each method passes, with the
criterion and the numbers (see the docstring of thriftfindr/explain.py). With --examples-from the name is
explain_<run>_on_<other run> (figure and JSON), so the run's own explanation is kept.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms as T

from thriftfindr import explain, paths, robustness, scores, viz
from thriftfindr.data import manifest
from thriftfindr.data.dataset import ManifestDataset
from thriftfindr.data.transforms import eval_transform
from thriftfindr.finetune import load_checkpoint, predict
from thriftfindr.models.backbones import BACKBONES, default_device

FINAL_FIGURES = paths.REPO_ROOT / "reports" / "final" / "figures"
SHORT = {"Comme des Garcons": "CDG", "Maison Margiela": "Margiela", "Yohji Yamamoto": "Yohji",
         "Junya Watanabe": "Junya", "Issey Miyake": "Issey", "Helmut Lang": "H. Lang", "Raf Simons": "Raf Simons"}
# Exported probabilities are trusted only if they agree with the checkpoint's own predictions on the explained
# images to this (numerical noise between devices or batch sizes is ~1e-4; a retrained model differs by far more).
PROB_TOLERANCE = 0.01


def exported_probs(ckpt: dict, run: str, part, split: str, task: str) -> np.ndarray | None:
    """Class probabilities of the split from the run's exported scores, if they exist and match the checkpoint's
    classes and the split's rows; else None."""
    path = scores.scores_path(ckpt["config"]["dataset"], run)
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
        key = f"{split}_{task}_prob"
        if (meta.get("classes") != ckpt["classes"] or key not in data.files
                or not np.array_equal(data[f"{split}_image_id"], part.image_id.to_numpy().astype(str))):
            print(f"{path} does not match the checkpoint's classes or the {split} split: predicting instead")
            return None
        return data[key]


def predicted_probs(model, ckpt: dict, part, task: str, device, batch_size: int) -> np.ndarray:
    """Class probabilities of every image of the split, computed with the model."""
    spec = BACKBONES[ckpt["config"]["backbone"]]
    ds = ManifestDataset(part, paths.dataset_dir(ckpt["config"]["dataset"]), eval_transform(spec),
                         {**ckpt["classes"], **ckpt.get("inputs", {})})
    return predict(model, DataLoader(ds, batch_size=batch_size), device)[task]


def load_batch(rows, ckpt: dict, device) -> tuple[torch.Tensor, dict, np.ndarray]:
    """Model input, category inputs and the image as the model sees it (resized and centre-cropped) for each row."""
    spec, vocab = BACKBONES[ckpt["config"]["backbone"]], ckpt.get("inputs", {})
    tf = eval_transform(spec)
    view = T.Compose(tf.transforms[:2])  # the resize + centre crop of the eval transform, without normalization
    imgs = [Image.open(paths.dataset_dir(ckpt["config"]["dataset"]) / p).convert("RGB") for p in rows.path]
    x = torch.stack([tf(im) for im in imgs]).to(device)
    inputs = {c: torch.tensor([v.index(s) for s in rows[c]], device=device) for c, v in vocab.items()}
    return x, inputs, np.stack([np.asarray(view(im)) for im in imgs])


def reference_picks(path: Path, part, index: dict, task: str) -> tuple[list[tuple[int, int, bool]], str]:
    """(row, class, correct for the reference run) of the examples of another run's explain JSON, and its run name."""
    ref = json.loads(Path(path).read_text())
    pos = {i: k for k, i in enumerate(part.image_id)}
    missing = [e["image_id"] for e in ref["examples"] if e["image_id"] not in pos]
    if missing or ref.get("task", task) != task:
        raise SystemExit(f"{path}: not the same task, or {len(missing)} of its images are not in this split")
    return [(pos[e["image_id"]], index[e["true"]], bool(e["correct"])) for e in ref["examples"]], ref["run"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--n", type=int, default=12, help="examples: one correct + one wrong per brand")
    parser.add_argument("--split", default="test", choices=manifest.SPLITS)
    parser.add_argument("--task", default="brand")
    parser.add_argument("--target", default="pred", choices=("pred", "true"), help="class the maps explain")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--examples-from", type=Path, metavar="JSON",
                        help="explain the images of another run's explain JSON (same split and task)")
    parser.add_argument("--layer-check", type=int, default=64, metavar="N",
                        help="validation images for the layer comparison (0: skip)")
    parser.add_argument("--no-rollout", action="store_true", help="leave the rollout column out of the figure")
    parser.add_argument("--batch-size", type=int, default=64, help="batch size if predictions must be computed")
    parser.add_argument("--out", type=Path, default=FINAL_FIGURES, help="directory for explain_<run>_images.{pdf,png}")
    parser.add_argument("--results", type=Path, help="JSON (default outputs/results/<dataset>/explain_<run>.json)")
    args = parser.parse_args()

    device = default_device()
    identity = robustness.checkpoint_identity(args.checkpoint)
    model, ckpt = load_checkpoint(args.checkpoint, device)
    ckpt.pop("state_dict", None)  # the weights live in the model now: don't keep a second copy in RAM
    run, dataset, names = args.checkpoint.stem, ckpt["config"]["dataset"], ckpt["classes"][args.task]
    df = manifest.load(dataset)
    part = df[df.split == args.split].reset_index(drop=True)
    index = {c: i for i, c in enumerate(names)}
    labels = part[args.task].map(index).to_numpy()

    def explain_picks(picks):
        rows = part.iloc[[r for r, _, _ in picks]].reset_index(drop=True)
        x, inputs, images = load_batch(rows, ckpt, device)
        true = torch.tensor([index[c] for c in rows[args.task]])
        cams, p = explain.grad_cam(model, x, inputs, args.task, target=true if args.target == "true" else None)
        return rows, x, inputs, images, cams, p.numpy()

    reference = None
    if args.examples_from:
        picks, reference = reference_picks(args.examples_from, part, index, args.task)
        source = f"examples of {reference}"
        rows, x, inputs, images, cams, p = explain_picks(picks)
    else:
        probs, source = exported_probs(ckpt, run, part, args.split, args.task), "exported scores"
        if probs is None:
            probs, source = predicted_probs(model, ckpt, part, args.task, device, args.batch_size), "computed"
        picks = explain.select_examples(labels, probs.argmax(1), args.n, args.seed)
        rows, x, inputs, images, cams, p = explain_picks(picks)
        gap = float(np.abs(p - probs[[r for r, _, _ in picks]]).max())
        if source == "exported scores" and gap > PROB_TOLERANCE:
            print(f"warning: the exported scores differ from {args.checkpoint}'s own predictions by up to {gap:.3f} "
                  "(an export of an earlier model?): predicting the split with the checkpoint instead")
            probs, source = predicted_probs(model, ckpt, part, args.task, device, args.batch_size), \
                "computed (the exported scores did not match the checkpoint)"
            picks = explain.select_examples(labels, probs.argmax(1), args.n, args.seed)
            rows, x, inputs, images, cams, p = explain_picks(picks)
        print(f"examples selected from {source} predictions")

    rolls = explain.clip_rollout(model, x)
    cam_up, roll_up = explain.upsample(cams, images.shape[1]), explain.upsample(rolls, images.shape[1])
    cam_mass = explain.upsample(cams, images.shape[1], normalize=False)
    roll_mass = explain.upsample(rolls, images.shape[1], normalize=False)
    examples, records = [], []
    for k, (row, (_, _, slot_correct)) in enumerate(zip(rows.itertuples(), picks)):
        pred = names[int(p[k].argmax())]
        correct = pred == getattr(row, args.task)
        if reference is None and correct != slot_correct:
            print(f"warning: {row.image_id}: prediction differs from the one the examples were selected by")
        mask = explain.foreground_mask(images[k])
        caption = f"pred: {SHORT.get(pred, pred)} ({100 * p[k].max():.0f}%)\n" + \
                  " / ".join(str(getattr(row, c)).lower() for c in ckpt.get("inputs", {}))
        examples.append({"image": images[k], "cam": cam_up[k], "cls": getattr(row, args.task), "correct": correct,
                         "slot": 0 if slot_correct else 1, "caption": caption.strip(),
                         **({} if args.no_rollout else {"rollout": roll_up[k]})})
        records.append({"image_id": row.image_id, "true": getattr(row, args.task), "pred": pred,
                        "conf": float(p[k].max()), "correct": bool(correct),
                        **({"correct_for_" + reference: bool(slot_correct)} if reference else {}),
                        **{c: getattr(row, c) for c in ckpt.get("inputs", {})},
                        "foreground_area": float(mask.mean()),
                        "grad_cam_foreground_energy": explain.energy_share(cam_mass[k], mask),
                        "rollout_foreground_energy": explain.energy_share(roll_mass[k], mask)})

    result = {"run": run, "checkpoint": identity, "device": str(device), "split": args.split, "task": args.task,
              "target": args.target, "seed": args.seed, "examples_selected_by": source,
              "layer": "last block, LayerNorm 1 (the second-to-last block's output, normalised); chosen in an "
                       "exploratory look at 8 test images, confirmed on the validation images of layer_check_val; "
                       "no reported number was tuned on it",
              "definitions": {
                  "rho": "Spearman rank correlation of two maps over the 14 x 14 patches",
                  "foreground": "pixels that are not the white backdrop (near-white region connected to the image "
                                "border): the person and the garment, skin, hair, face and shoes included",
                  "foreground_energy": "share of a map's mass on the foreground, i.e. off the white backdrop",
                  "image_specificity": "rho with the same image's map under imperceptible input noise minus the "
                                       "mean rho with the other images' maps (0: the map ignores the image)",
                  "follows_own_foreground": "rho of a map with its own image's foreground mask minus the mean rho "
                                            "with the other images' masks"},
              "examples": records,
              "sanity": explain.sanity_checks(model, x, inputs, args.task, seed=args.seed, images=images)}
    if args.layer_check:
        val = df[df.split == "val"].reset_index(drop=True)
        keep = np.sort(np.random.default_rng(args.seed).permutation(len(val))[:args.layer_check])
        vx, vinputs, vimages = load_batch(val.iloc[keep].reset_index(drop=True), ckpt, device)
        result["layer_check_val"] = explain.layer_check(model, vx, vinputs, vimages, args.task)
    result["interpretation"] = explain.interpret(result["sanity"], result.get("layer_check_val"), records)

    viz.apply_style()
    titles = (f"{reference}: correct", f"{reference}: wrong") if reference else ("correct prediction",
                                                                                 "wrong prediction")
    name = output_name(run, reference)
    print("wrote", viz.save(explain.figure(examples, column_titles=titles), f"{name}_images", args.out))
    out = args.results or paths.RESULTS_DIR / dataset / f"{name}.json"
    robustness.write_json(out, result)  # atomically and last: the JSON is the queue's done marker
    print("wrote", out)
    print(report(result))


def output_name(run: str, reference: str | None = None) -> str:
    """explain_<run>, or explain_<run>_on_<reference> for another run's images: the stem of the figure
    (<name>_images.{pdf,png}, git-ignored) and of the results JSON."""
    return f"explain_{run}" + (f"_on_{reference}" if reference else "")


def _mean(d) -> str:
    return "n/a" if not isinstance(d, dict) or d.get("mean") is None else f"{d['mean']:.2f}"


def report(result: dict) -> str:
    s = result["sanity"]
    between, spec = s["between_images"], s.get("image_specificity", {})
    lines = [f"mean Spearman rho over {s['n_images']} images (Grad-CAM | rollout | foreground masks):",
             f"  between images            {_mean(between['grad_cam'])} | {_mean(between['rollout'])} | "
             f"{_mean(between.get('foreground_mask'))}   (no pass/fail on centred catalog photos)",
             f"  image specificity         {_mean(spec.get('grad_cam'))} | {_mean(spec.get('rollout'))} | "
             f"{_mean(spec.get('foreground_mask'))}",
             f"  top-1 vs top-2 class      {_mean(s['top1_vs_top2_class']['grad_cam'])} | (class-agnostic)",
             f"  imperceptible input noise {_mean(s['input_noise']['grad_cam'])} | "
             f"{_mean(s['input_noise']['rollout'])}"]
    lines += [f"  randomized {r['randomized']:20s} {_mean(r['grad_cam'])} | {_mean(r['rollout'])}"
              for r in s["randomization"]]
    check = result.get("layer_check_val")
    if check:
        lines.append(f"layer check on {check['n_images']} validation images (foreground covers "
                     f"{_mean(check['foreground_area'])} of the image; high-norm tokens "
                     f"{_mean(check['high_norm_token_share'])} of patches):")
        for name, c in check.items():
            if isinstance(c, dict) and "foreground_energy" in c:
                lines.append(f"  {name:36s} zero maps {c['all_zero_maps']:3d}  foreground energy "
                             f"{_mean(c['foreground_energy'])}  peak on high-norm token "
                             f"{_mean(c['peak_on_high_norm_token'])}  mass on them "
                             f"{_mean(c['mass_on_high_norm_tokens'])}")
    interpretation = result.get("interpretation")
    if interpretation:
        lines.append("interpretation: " + interpretation["summary"])
        lines += [f"  {name}: {c['statement']}" for name, c in interpretation["checks"].items()]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
