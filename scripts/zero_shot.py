"""Zero-shot CLIP baselines for brand and season on Fashion-Gen: prompts instead of training labels, though
each task's prompt set is chosen on the labelled val split.
python scripts/zero_shot.py [--backbones clip_vitb16 laion_vitb32 fashionclip_vitb32] [--verify 4]
-> outputs/results/fashiongen/zero_shot.json and reports/final/tables/zero_shot.tex

Backbones (zeroshot.MODELS): OpenAI CLIP ViT-B/16, the backbone of the trained heads; LAION-2B CLIP ViT-B/32;
and FashionCLIP 2.0, which is that LAION model fine-tuned on Farfetch products whose text can name the brand.
FashionCLIP's rows are therefore listed apart as fashion-pretrained, not label-free. Only FashionCLIP minus
LAION isolates the fashion fine-tuning: against CLIP ViT-B/16, patch size and pretraining data differ too.
A backbone with cached features (scripts/extract_features.py) is scored from them and also gets few-label
linear probes. Any other backbone (laion_vitb32 always) has only its val and test images encoded, in memory
on the CPU. That takes a few minutes per backbone, and these backbones get no probes. Every result is
compared with no-image baselines from the train label frequencies, and with the label-trained heads and
fine-tuned runs in outputs/results/fashiongen. --verify checks, on a few images per backbone, that the visual
projection of the CLIPEncoder pooler output equals CLIPModel.get_image_features, and that cached features
match a fresh CPU pass. CPU only. A full run saves each finished stage (verification, zero-shot and few-shot
per backbone) to zero_shot.json.partial; the same command continues from there after an interruption (--fresh
starts over), and zero_shot.json and the table are written (atomically) only at the end.

python scripts/zero_shot.py --reuse-zero-shot
keeps the zero-shot, few-shot and verification results in the existing zero_shot.json. It recomputes only
the cheap parts (no-image baselines and label-trained readouts) and the table, which takes seconds, e.g.
after new fine-tuned runs land.

python scripts/zero_shot.py --smoke fashionclip_vitb32 [--n 2]
encodes n images per brand of val and of test in memory and runs the same scoring, as a quick check of a
backbone. Prints the result, writes nothing.
"""

import argparse
import hashlib
import json
import os
import time
from collections.abc import Callable
from pathlib import Path

os.environ.setdefault("THRIFTFINDR_DEVICE", "cpu")  # never compete with a training run for the GPU

import torch  # noqa: E402

from thriftfindr import features, paths, zeroshot  # noqa: E402
from thriftfindr.data import manifest, registry  # noqa: E402

TABLES = paths.REPO_ROOT / "reports" / "final" / "tables"
BACKBONE_NAMES = {b: m["label"] for b, m in zeroshot.MODELS.items()}
SHORT_NAMES = {"clip_vitb16": "CLIP", "laion_vitb32": "LAION", "fashionclip_vitb32": "FashionCLIP"}
SHOW_KS = ("1", "4", "16")  # few-shot rows in the table (all k are in the JSON)
METRICS = ("accuracy", "macro_f1", "top3_accuracy")  # table columns, per task
COMPARED = ("accuracy", "macro_f1", "balanced_accuracy", "top3_accuracy")  # caption's no-image comparison
METRIC_NAMES = {"accuracy": "accuracy", "macro_f1": "macro-F1", "balanced_accuracy": "balanced accuracy",
                "top3_accuracy": "top-3"}
NO_IMAGE_ROWS = (("majority", "Most common classes in train"),
                 ("majority_given_category", "Most common classes for the category"),
                 ("uniform", "Uniform random guess (expected)"))
NCOLS = 1 + len(zeroshot.TASKS) * len(METRICS)
ZERO_SHOT_HEADING = "Zero-shot: no training labels (prompt set chosen on the labelled val split)"
# The models with fashion_finetuned (only FashionCLIP) are never listed under the zero-shot heading. Headings must
# stay narrower than the table, or they widen its last column; the caption says how their prompt sets are chosen.
FASHION_HEADING = "Not label-free$^\\ddagger$: FashionCLIP, fine-tuned on brand-tagged Farfetch products"
REUSED = ("verification", "zero_shot", "few_shot_draws", "few_shot_sampling", "few_shot")  # --reuse-zero-shot


def pct(x) -> str:
    return "---" if x is None else f"{100 * x:.1f}"


def tex(name: str) -> str:
    return zeroshot.BRAND_NAMES.get(name, name).replace("ç", "\\c{c}").replace("&", "\\&")


def join(items: list[str], conj: str = "and") -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + f" {conj} " + items[-1]


def row(label: str, brand: dict | None, season: dict | None) -> str:
    """brand / season: {"accuracy", "macro_f1", "top3_accuracy"} as floats (missing or None: ---)."""
    return f"{label} & " + " & ".join(pct((d or {}).get(m)) for d in (brand, season) for m in METRICS) + " \\\\"


def heading(text: str, rule: bool = True) -> str:
    return ("\\midrule" if rule else "") + f"\\multicolumn{{{NCOLS}}}{{@{{}}l}}{{\\emph{{{text}}}}} \\\\"


def means(entry: dict) -> dict:
    return {m: v["mean"] for m, v in entry.items() if isinstance(v, dict) and "mean" in v}


def fashion_finetuned(backbone: str) -> bool:
    return zeroshot.MODELS.get(backbone, {}).get("fashion_finetuned", False)


def model_name(backbone: str) -> str:
    return BACKBONE_NAMES.get(backbone, backbone) + ("$^\\ddagger$" if fashion_finetuned(backbone) else "")


def zero_shot_rows(backbone: str, r: dict) -> list[tuple[str, dict, dict]]:
    """(label, brand test metrics, season test metrics) of a zero-shot model's rows: the val-selected prompt
    sets without and with the category, and the latter prior-corrected."""
    sel = {t: {v: r[t]["prompt_sets"][s]["test"] for v, s in r[t]["selected"].items()} for t in zeroshot.TASKS}
    corr = {t: r[t]["prior_corrected"]["category"]["test"] for t in zeroshot.TASKS}
    name = model_name(backbone)
    return [(f"{name}, image only", sel["brand"]["image_only"], sel["season"]["image_only"]),
            (f"{name} + category", sel["brand"]["category"], sel["season"]["category"]),
            (f"{name} + category, prior-corrected$^\\dagger$", corr["brand"], corr["season"])]


def readout_label(r: dict) -> str:
    kind = "frozen + linear heads" if r["frozen_backbone"] else "fine-tuned"
    inputs = " + category" if r["uses_category"] else ", image only"
    n = len(r["runs"])
    return f"{BACKBONE_NAMES.get(r['backbone'], r['backbone'])} {kind}{inputs} ({n} seed{'s' * (n > 1)})"


def ordered_readouts(results: dict) -> list[dict]:
    return sorted(results["trained_readouts"].values(),
                  key=lambda r: (not r["frozen_backbone"], r["backbone"], r["uses_category"]))


def versus_no_image(who: str, rows: list[tuple[str, dict, dict]], no_image: dict) -> str:
    """On which metrics (COMPARED, per task) every one, some or none of the given rows is strictly better
    than the strongest no-image row on that metric: the worst row's value where every one is, the best
    row's value otherwise, each against the strongest no-image value."""
    groups: dict[str, list[tuple[str, str]]] = {"all": [], "some": [], "none": []}
    for i, t in enumerate(zeroshot.TASKS):
        for m in COMPARED:
            vals = [r[1 + i].get(m) for r in rows]
            refs = [no_image[t][key].get(m) for key, _ in NO_IMAGE_ROWS]
            if not vals or None in vals or None in refs:
                continue
            ref = max(refs)
            wins = sum(v > ref for v in vals)
            q = "all" if wins == len(vals) else "none" if wins == 0 else "some"
            groups[q].append((f"{t} {METRIC_NAMES[m]}", f"{pct(min(vals) if q == 'all' else max(vals))} vs {pct(ref)}"))
    clauses = []
    for q, verb, which, conj in (("all", "every one is better on", "worst row", "and"),
                                 ("some", "some are better on", "best row", "and"),
                                 ("none", "none is better on", "best row", "or")):
        if groups[q]:
            names, values = zip(*groups[q])
            clauses.append(f"{verb} {join(list(names), conj)} ({which}: {join(list(values))})")
    return f"{who}, against the strongest no-image row: " + "; ".join(clauses) + "." if clauses else ""


def accuracy_gap(zs: dict, a: str, b: str) -> str:
    """Test accuracy of a minus b, in points, for brand / season, image only and + category."""
    def acc(x, t, v):
        return zs[x][t]["prompt_sets"][zs[x][t]["selected"][v]]["test"]["accuracy"]
    parts = [f"{label}: {' / '.join(f'{100 * (acc(a, t, v) - acc(b, t, v)):+.1f}' for t in zeroshot.TASKS)}"
             for v, label in (("image_only", "image only"), ("category", "+ category"))]
    return "; ".join(parts)


def confound_sentence(zs: dict) -> str:
    """What the FashionCLIP and LAION rows can and cannot be compared with."""
    differ = ("in architecture (32- instead of 16-pixel patches) and pretraining data (LAION-2B instead of OpenAI's "
              "400M web image-text pairs)")
    fc, base = "fashionclip_vitb32", zeroshot.MODELS["fashionclip_vitb32"]["base_model"]
    if fc in zs and base in zs:
        return (f"FashionCLIP and its base model, LAION CLIP ViT-B/32, both differ from CLIP ViT-B/16 {differ}, so a "
                "gap between FashionCLIP and CLIP ViT-B/16 confounds these with the fashion fine-tuning; only "
                "FashionCLIP minus LAION measures the fine-tuning (accuracy points, brand / season: "
                f"{accuracy_gap(zs, fc, base)}).")
    if fc in zs:
        return (f"FashionCLIP differs from CLIP ViT-B/16 {differ} as well as by its fashion fine-tuning, so the gap "
                "between them confounds the three.")
    if base in zs:
        return f"LAION CLIP ViT-B/32 differs from CLIP ViT-B/16 {differ}."
    return ""


def season_sentence(results: dict) -> str:
    """Spring/summer-vs-fall/winter and year accuracy of every label-free zero-shot model (image only /
    + category), against the no-image guesses that know as much (the category, or nothing)."""
    free = [b for b in results["zero_shot"] if not fashion_finetuned(b)]
    if not free:
        return ""

    def both(b: str, key: str) -> str:
        br = results["zero_shot"][b]["season"]["season_breakdown"]
        return f"{pct(br['image_only'][key])} / {pct(br['category'][key])}\\%"

    halves = join([both(b, "half_accuracy") + (" of test images" if i == 0 else "") + f" ({BACKBONE_NAMES[b]})"
                   for i, b in enumerate(free)])
    maj, cat = results["season_no_image"]["majority"], results["season_no_image"]["majority_given_category"]
    return (f"Zero-shot, image only / + category, tells spring/summer from fall/winter for {halves}, and gets the "
            f"year for {join([both(b, 'year_accuracy') for b in free])}. Without the image, always guessing the most "
            f"common half and year of the image's category in train gets {pct(cat['half_accuracy'])}\\% and "
            f"{pct(cat['year_accuracy'])}\\%, and the overall most common ones ({maj['half']}, {maj['year']}) get "
            f"{pct(maj['half_accuracy'])}\\% and {pct(maj['year_accuracy'])}\\%.")


def fixed_c_sentence(results: dict) -> str:
    """How much choosing the probes' C on the labelled val split changes their mean accuracy."""
    pairs = [(e["accuracy"]["mean"], e["fixed_C"]) for fs in results.get("few_shot", {}).values()
             for t in zeroshot.TASKS for e in fs.get(t, {}).values() if "fixed_C" in e]
    if not pairs:
        return ""
    gap = max(abs(a - f["accuracy"]["mean"]) for a, f in pairs)
    return (f"Fixing the probes' $C$ at {pairs[0][1]['C']:g} instead, which needs no val labels, changes their mean "
            f"accuracy by at most {100 * gap:.1f} points (every $k$, both tasks).")


def caption_text(results: dict) -> str:
    zs, ni, n_test = results["zero_shot"], results["no_image"], results["no_image"]["brand"]["majority"]["n"]
    n_sets = {f: sum(zeroshot.uses_category(s) == f for s in zeroshot.PROMPT_SETS["brand"].values())
              for f in (False, True)}
    fashion = [b for b in zs if fashion_finetuned(b)]
    prompted = "Zero-shot and FashionCLIP rows" if fashion else "Zero-shot rows"
    parts = [f"Zero-shot classification on the Fashion-Gen test split (\\%, {n_test:,} images), against no-image "
             "baselines, few-label probes and the label-trained models. Top-3: the true class is among the three "
             "highest scores. The first two no-image rows rank the classes by train frequency, overall or within "
             "the image's category (top-1: the most common class; top-3: the three most common); the uniform row "
             "gives the expected accuracy and top-3 of uniform random guessing and the macro-F1 of its expected "
             f"confusion matrix. {prompted} fit nothing on Fashion-Gen labels, but each row's prompt set is the best "
             f"of {n_sets[False]} (image only) or {n_sets[True]} (+ category) candidates by macro-F1 on the "
             f"{results['n_val_labels']:,} labelled val images. $^\\dagger$Predicted probabilities divided by the mean "
             "prediction over the val images (no labels)."]
    free = [r for b in zs if not fashion_finetuned(b) for r in zero_shot_rows(b, zs[b])]
    parts.append(versus_no_image("Label-free zero-shot rows", free, ni))
    if fashion:
        parts.append("$^\\ddagger$FashionCLIP 2.0 starts from the LAION CLIP ViT-B/32 weights and is fine-tuned "
                     "contrastively on product photos of the Farfetch catalogue (over 800k products of more than 3,000 "
                     "brands) with captions that include brand names. Its brand scores therefore partly reflect brand "
                     "supervision carried over from another retailer, and its rows are not label-free zero-shot.")
        parts.append(versus_no_image("FashionCLIP rows", [r for b in fashion for r in zero_shot_rows(b, zs[b])], ni))
    parts += [confound_sentence(zs), season_sentence(results)]
    if results.get("few_shot"):
        parts.append(f"$^\\S$Image only; mean of {results['few_shot_draws']} draws, each of $k$ random train products "
                     "per class and one random image of each; $C$ chosen by macro-F1 on the labelled val images.")
        parts.append(fixed_c_sentence(results))
    return " ".join(p for p in parts if p)


def table(results: dict) -> str:
    zs, ni = results["zero_shot"], results["no_image"]
    lines = [heading("No image: train label frequencies, or uniform guessing", rule=False)]
    lines += [row(label, ni["brand"][key], ni["season"][key]) for key, label in NO_IMAGE_ROWS]
    free = [b for b in zs if not fashion_finetuned(b)]
    fashion = [b for b in zs if fashion_finetuned(b)]
    if free:
        lines.append(heading(ZERO_SHOT_HEADING))
        lines += [row(*r) for b in free for r in zero_shot_rows(b, zs[b])]
    if fashion:
        lines.append(heading(FASHION_HEADING))
        lines += [row(*r) for b in fashion for r in zero_shot_rows(b, zs[b])]
    for b, fs in results.get("few_shot", {}).items():
        lines.append(heading(f"$k$-shot linear probe on frozen {model_name(b)} ($C$ chosen on labelled val)$^\\S$"))
        lines += [row(f"$k = {k}$", means(fs["brand"][k]), means(fs["season"][k])) for k in SHOW_KS if k in fs["brand"]]
    readouts = ordered_readouts(results)
    if readouts:
        lines.append(heading(f"All {results['n_train_labels']:,} labelled training images"))
        lines += [row(readout_label(r), means(r["brand"]), means(r["season"])) for r in readouts]
    n_cls = {t: len(results["classes"][t]) for t in zeroshot.TASKS}
    main = ("\\begin{table*}[t]\\centering\\small\n"
            f"\\caption{{{caption_text(results)}}}\\label{{tab:zero_shot}}\n"
            f"\\setlength{{\\tabcolsep}}{{4pt}}\\begin{{tabular}}{{@{{}}l{'c' * (NCOLS - 1)}@{{}}}}\\toprule\n"
            f"& \\multicolumn{{3}}{{c}}{{Brand ({n_cls['brand']})}} "
            f"& \\multicolumn{{3}}{{c}}{{Season ({n_cls['season']})}} \\\\\\cmidrule(lr){{2-4}}\\cmidrule(l){{5-7}}\n"
            "Method & Acc. & F1 & Top-3 & Acc. & F1 & Top-3 \\\\\\midrule\n" + "\n".join(lines) +
            "\n\\bottomrule\\end{tabular}\\end{table*}\n")
    return main + per_brand_table(results)


def per_brand_table(results: dict) -> str:
    """Test recall per brand: zero-shot (+ category, val-selected prompts) against the trained models."""
    zs = results["zero_shot"]
    if not zs:
        return ""
    cols = [(("``ZS'' " if fashion_finetuned(b) else "ZS ") + SHORT_NAMES.get(b, BACKBONE_NAMES[b].split()[0]),
             r["brand"]["per_class"]["category"]) for b, r in zs.items()]
    readouts = [r for r in ordered_readouts(results) if r["uses_category"]]
    first_backbone = next(iter(zs))
    first = zs[first_backbone]["brand"]["per_class"]["category"]
    lines = []
    for name in sorted(first, key=lambda n: -first[n]["n"]):
        zs_cells = " & ".join(pct(pc[name]["recall"]) for _, pc in cols)
        wrong = first[name]["confused_with"]
        mistaken = f"{tex(wrong[0][0])} ({pct(wrong[0][1])})" if wrong else "---"
        trained = "".join(f" & {pct(r['brand']['recall'][name])}" for r in readouts)
        lines.append(f"{tex(name)} & {first[name]['n']} & {zs_cells} & {mistaken}{trained} \\\\")
    head = ("Brand & $n$ & " + " & ".join(c for c, _ in cols) + f" & ZS {SHORT_NAMES.get(first_backbone, '')} most "
            "often predicted as" + "".join(" & " + ("Frozen heads" if r["frozen_backbone"] else "Fine-tuned")
                                          for r in readouts) + " \\\\")
    names = "; ".join(f"{SHORT_NAMES.get(b, b)}: {BACKBONE_NAMES[b]}" for b in zs)
    caveat = (" ``ZS'' FashionCLIP was fine-tuned on brand-tagged Farfetch products (Table~\\ref{tab:zero_shot}), "
              "so it is not label-free." if any(map(fashion_finetuned, zs)) else "")
    return ("\\begin{table*}[t]\\centering\\small\n"
            "\\caption{Per-brand test recall (\\%) with the category input: zero-shot (ZS, val-selected prompts; "
            f"{names}) against the label-trained models (mean over seeds). In brackets: the most frequent wrong "
            f"prediction of zero-shot {BACKBONE_NAMES[first_backbone]}, as a share of the brand's images.{caveat}}}"
            "\\label{tab:zero_shot_brands}\n"
            f"\\setlength{{\\tabcolsep}}{{4pt}}"
            f"\\begin{{tabular}}{{@{{}}lr{'c' * len(cols)}l{'c' * len(readouts)}@{{}}}}"
            "\\toprule\n" + head + "\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\\end{table*}\n")


def summary(results: dict) -> None:
    for t, by_key in results.get("no_image", {}).items():
        for key, _ in NO_IMAGE_ROWS:
            m = by_key[key]
            print(f"{'no image':20s} {t:6s} {key:24s} test acc {m['accuracy']:.3f} F1 {m['macro_f1']:.3f} "
                  f"top3 {m.get('top3_accuracy', float('nan')):.3f}")
    for b, r in results["zero_shot"].items():
        for t in zeroshot.TASKS:
            for v, s in r[t]["selected"].items():
                val, test = r[t]["prompt_sets"][s]["val"], r[t]["prompt_sets"][s]["test"]
                corr = r[t]["prior_corrected"][v]["test"]
                print(f"{b:20s} {t:6s} {v:10s} {s:18s} val F1 {val['macro_f1']:.3f} | test acc {test['accuracy']:.3f} "
                      f"F1 {test['macro_f1']:.3f} top3 {test['top3_accuracy']:.3f} | prior-corrected acc "
                      f"{corr['accuracy']:.3f} F1 {corr['macro_f1']:.3f}")
    for b, fs in results.get("few_shot", {}).items():
        for t, by_k in fs.items():
            accs = "  ".join(f"k={k}: {v['accuracy']['mean']:.3f}" for k, v in by_k.items())
            print(f"{b:20s} {t:6s} few-shot acc {accs}")


def reference_mismatches(results: dict, tol: float = 1e-9) -> list[str]:
    """Where the no-image accuracy / macro-F1 differ from scripts/reference_points.py's (they should not)."""
    out = []
    for t in zeroshot.TASKS:
        for key, _ in NO_IMAGE_ROWS:
            ref = results["reference_points"].get(f"{t}/{key}", {})
            ours = results["no_image"][t][key]
            out += [f"{t}/{key} {m}: {ref[m]:.4f} in reference_points.json, {ours[m]:.4f} here"
                    for m in ("accuracy", "macro_f1") if m in ref and abs(ref[m] - ours[m]) > tol]
    return out


def atomic_write(path: Path, text: str) -> None:
    """Write through a temporary file and a rename, so an interrupted run never leaves a half-written file."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def code_version() -> str:
    """Hash of the code the stage results depend on, so a checkpoint never outlives a change to it."""
    from thriftfindr import baselines, evaluation

    return hashlib.sha1(b"".join(Path(m.__file__).read_bytes() for m in (zeroshot, baselines, evaluation))).hexdigest()


class Checkpoint:
    """Results of the finished stages of a full run (verification, zero-shot and few-shot per backbone),
    saved after each stage. A run with the same key (manifest, settings, code) continues from them after an
    interruption; zero_shot.json is written only at the end, after which the checkpoint is deleted."""

    def __init__(self, path: Path, key: dict, fresh: bool = False):
        self.path, self.key, self.parts = path, key, {}
        if fresh or not path.exists():
            return
        try:
            saved = json.loads(path.read_text())
        except json.JSONDecodeError:
            saved = {}
        if saved.get("key") == key:
            self.parts = saved["parts"]
            print(f"resuming from {path}: {', '.join(self.parts)} already done", flush=True)
        else:
            print(f"ignoring {path}: written by a run with other settings or code", flush=True)

    def stage(self, name: str, compute: Callable[[], dict]) -> dict:
        if name not in self.parts:
            start = time.time()
            self.parts[name] = compute()
            atomic_write(self.path, json.dumps({"key": self.key, "parts": self.parts}))
            print(f"{name}: done in {time.time() - start:.0f} s (checkpointed)", flush=True)
        return self.parts[name]

    def done(self) -> None:
        self.path.unlink(missing_ok=True)


def zero_shot_backbone(backbone: str, df, encode: bool, batch_size: int) -> dict:
    """evaluate_backbone on the cached features, or on val + test images encoded now in memory."""
    feats = None
    if encode:
        start = time.time()
        feats = zeroshot.encode_splits(backbone, df, batch_size=batch_size)
        print(f"{backbone}: no cached features; encoded {sum(map(len, feats.values())):,} val + test images in "
              f"memory in {time.time() - start:.0f} s", flush=True)
    return zeroshot.evaluate_backbone(backbone, df, feats)


def smoke(backbone: str, df, n: int) -> None:
    sub = df[df.split.isin(["val", "test"])].groupby(["split", "brand"]).head(n).reset_index(drop=True)
    feats = zeroshot.encode_splits(backbone, sub)
    r = zeroshot.evaluate_backbone(backbone, sub, feats, classes={t: sorted(df[t].unique()) for t in zeroshot.TASKS},
                                   categories=sorted(df.category.unique()))
    print(f"{backbone}: {len(sub)} images encoded in memory, logit scale {r['logit_scale']:.2f}, "
          f"embedding dim {r['embed_dim']}")
    summary({"zero_shot": {backbone: r}})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backbones", nargs="+", choices=zeroshot.ZERO_SHOT_BACKBONES,
                        help="default: all; those without cached features are encoded in memory (val + test)")
    parser.add_argument("--verify", type=int, default=4, help="images for the projection check per backbone (0: skip)")
    parser.add_argument("--draws", type=int, default=5, help="random draws per k for the few-shot probes")
    parser.add_argument("--reuse-zero-shot", action="store_true",
                        help="keep the zero-shot, few-shot and verification results of the existing JSON")
    parser.add_argument("--fresh", action="store_true",
                        help="ignore the checkpoint of an interrupted full run (zero_shot.json.partial)")
    parser.add_argument("--smoke", choices=zeroshot.ZERO_SHOT_BACKBONES)
    parser.add_argument("--n", type=int, default=2, help="--smoke: images per brand and split")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads (leave the rest to a training run)")
    parser.add_argument("--batch-size", type=int, default=32, help="batch size when encoding uncached backbones")
    parser.add_argument("--tables", type=Path, default=TABLES, help="directory for zero_shot.tex")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    df = manifest.load("fashiongen")
    if args.smoke:
        return smoke(args.smoke, df, args.n)

    spec = registry.get("fashiongen")
    out = paths.RESULTS_DIR / "fashiongen" / "zero_shot.json"
    fingerprint = manifest.fingerprint(df, (*spec.tasks, *spec.inputs, *spec.regress))
    classes = {t: sorted(df[t].unique()) for t in zeroshot.TASKS}
    ref_path = paths.RESULTS_DIR / "fashiongen" / "reference_points.json"
    results = {
        "manifest_fingerprint": fingerprint,
        "n_train_labels": int((df.split == "train").sum()), "n_val_labels": int((df.split == "val").sum()),
        "classes": classes, "category_nouns": zeroshot.CATEGORY_NOUNS, "brand_names": zeroshot.BRAND_NAMES,
        "models": zeroshot.MODELS,
        "reference_points": json.loads(ref_path.read_text()) if ref_path.exists() else {},
        "no_image": zeroshot.no_image_baselines(df, classes),
        "season_no_image": zeroshot.season_no_image(df, classes["season"]),
        "season_prior_breakdown": zeroshot.prior_season_breakdown(df, classes["season"]),
    }
    checkpoint = None
    if args.reuse_zero_shot:
        old = json.loads(out.read_text())
        if old.get("manifest_fingerprint") != fingerprint:
            raise SystemExit(f"{out} was computed on another manifest; run without --reuse-zero-shot")
        results |= {k: old[k] for k in REUSED if k in old}
    else:
        backbones = args.backbones or list(zeroshot.ZERO_SHOT_BACKBONES)
        cached = [b for b in backbones if features.features_path("fashiongen", b).exists()]
        checkpoint = Checkpoint(out.with_name(out.name + ".partial"),
                                {"manifest_fingerprint": fingerprint, "cached": cached, "verify": args.verify,
                                 "draws": args.draws, "code": code_version()}, fresh=args.fresh)
        results["verification"] = ({b: checkpoint.stage(f"verification/{b}",
                                                        lambda b=b: zeroshot.verify(b, n=args.verify))
                                    for b in backbones} if args.verify else {})
        results["zero_shot"] = {b: checkpoint.stage(f"zero_shot/{b}", lambda b=b: zero_shot_backbone(
            b, df, b not in cached, args.batch_size)) for b in backbones}
        results["few_shot_draws"] = args.draws
        results["few_shot_sampling"] = ("k distinct train products per class drawn uniformly at random, one random "
                                        "image of each; C chosen on the labelled val split (fixed_C: C fixed)")
        results["few_shot"] = {b: checkpoint.stage(f"few_shot/{b}", lambda b=b: zeroshot.few_shot_backbone(
            b, df, draws=args.draws)) for b in cached}
    results["trained_readouts"] = zeroshot.trained_readouts(classes)
    for problem in reference_mismatches(results):
        print("warning: no-image baseline differs from reference_points.json:", problem)
    atomic_write(out, json.dumps(results, indent=2))
    args.tables.mkdir(parents=True, exist_ok=True)
    atomic_write(args.tables / "zero_shot.tex", table(results))
    if checkpoint is not None:
        checkpoint.done()
    for b, v in results.get("verification", {}).items():
        print(f"{b:20s} projection max |diff| {v['projection_max_abs_diff']:.2e}"
              + (f", cache vs fresh CPU pass max |diff| {v['cached_max_abs_diff']:.2e}"
                 if "cached_max_abs_diff" in v else ""))
    summary(results)
    print(f"wrote {out} and {args.tables / 'zero_shot.tex'}")


if __name__ == "__main__":
    main()
