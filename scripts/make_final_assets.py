"""Final-report tables and figures for Fashion-Gen, from saved results only (no model is run).

python scripts/make_final_assets.py [--out-dir reports/final] [--summary PATH]

Writes tables/main.tex, tables/per_brand.tex (+ per_brand_frozen.tex and per_brand_finetuned.tex once
both families exist) and figures/{confusion,per_brand,multiview,calibration,training_curves}.{pdf,png}
under the output directory, and final_summary.json with every number they show, the runs of each family,
bootstrap intervals over test products and the temperatures the demo app reads. The summary replaces
outputs/results/fashiongen/final_summary.json (the demo's file) only for the default output directory;
with any other --out-dir it goes to <out-dir>/final_summary.json, so a preview never touches the demo's
temperatures (--summary PATH sets the file explicitly). It is written atomically.

Runs are found by name and grouped into model families (thriftfindr.analysis.FAMILIES), so fine-tuned runs
are picked up as soon as their result JSON exists (for the score-based analyses: once their scores are
exported); run JSONs that match no family are listed in the summary's warnings. The family the figures
show is chosen on validation, and every figure aggregates over that family's seeds as the tables do.
"""

from __future__ import annotations

import argparse
import json
import re
import os
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from thriftfindr import analysis, paths, viz
from thriftfindr.data import manifest, registry

DATASET = "fashiongen"
TASKS = ("brand", "season")
CATEGORY_FAMILIES = ("frozen_category", "finetuned_category")  # the model takes the category: the main models
COLUMNS = (("brand_acc", "Brand", "Acc."), ("brand_f1", "Brand", "F1"), ("season_acc", "Season", "Acc."),
           ("season_f1", "Season", "F1"), ("price_mdape", "MSRP", "MdAPE $\\downarrow$"),
           ("price_within25", "MSRP", "$\\leq$25\\%"))  # (metric, column group, column header)
COLORS = {"frozen_category": viz.SERIES[0], "finetuned_category": viz.SERIES[1],
          "finetuned_image": viz.SERIES[2], "frozen_image": viz.MUTED}
MARKER = {"frozen_category": "o", "finetuned_category": "s", "finetuned_image": "^", "frozen_image": "D"}
SHORT = {"Comme des Garcons": "CDG", "Maison Margiela": "Margiela", "Yohji Yamamoto": "Yohji",
         "Junya Watanabe": "Junya", "Issey Miyake": "Issey", "Helmut Lang": "H. Lang", "Raf Simons": "Raf"}
PRICE_METHODS = {  # rows of price_retrieval.json (written by scripts of the price component)
    "knn_any_k5": "Nearest neighbours, any category ($k$=5)",
    "knn_same_category_k5": "Nearest neighbours, same category ($k$=5)",
    "knn_any": "Nearest neighbours, any category ($k$={k})",
    "knn_same_category": "Nearest neighbours, same category ($k$={k})",
    "fusion": "Price head + same-category neighbours ($k$={k}, $w$={weight})",
}
EMBEDDINGS = {"frozen": "frozen CLIP", "finetuned": "fine-tuned CLIP"}
# The multi-view curve is plotted for the k that most products have, so every point averages over (almost)
# the same products; larger k (on Fashion-Gen 97 and 8 of 651 test products) are only in the summary.
MIN_PRODUCT_SHARE_PLOT = 0.5
DEFAULT_OUT_DIR = paths.REPO_ROOT / "reports" / "final"
FIGURES = ("confusion", "per_brand", "multiview", "calibration", "training_curves")
# Bootstrap over test product groups, drawn as evaluation.group_bootstrap_ci draws them (2000 resamples, seed
# 0), so a run's accuracy interval equals its result JSON's accuracy_ci95.
N_BOOT, BOOT_SEED = 2000, 0
COMPARISONS = {  # paired bootstrap of the difference family a - family b, when both have exported runs
    "finetuned_vs_frozen_category": ("finetuned_category", "frozen_category"),
    "finetuned_vs_frozen_image": ("finetuned_image", "frozen_image"),
    "category_vs_image_frozen": ("frozen_category", "frozen_image"),
    "category_vs_image_finetuned": ("finetuned_category", "finetuned_image"),
}
SEED_STD = "population standard deviation (ddof\\,=\\,0, as in the midterm)"
MIN_BIN_COUNT = 10  # reliability bins with fewer test predictions are not drawn (they still count in the ECE)

# The midterm report's numbers (test, %), checked against what is recomputed here.
MIDTERM_TABLE1 = {
    "majority": (28.8, 5.0, 17.2, 3.3, 44.5, 26.4),
    "majority_given_category": (30.5, 9.0, 18.0, 6.2, 38.6, 30.5),
    "frozen_image": (55.2, 52.3, 58.5, 59.0, 34.2, 37.1),
    "frozen_category": (55.0, 52.4, 58.9, 59.7, 30.8, 41.0),
    "knn_any_k5": (None, None, None, None, 33.8, 39.4),
    "knn_same_category_k5": (None, None, None, None, 28.5, 45.0),
    "oracle": (None, None, None, None, 27.9, 45.8),
}
MIDTERM_APPENDIX = {  # frozen + category: accuracy, its std, precision, F1, mistaken for (share %), test images
    "Raf Simons": (69.6, 1.9, 60.4, 64.6, (("Undercover", 8), ("Junya Watanabe", 6)), 203),
    "Yohji Yamamoto": (67.7, 1.7, 34.9, 46.0, (("Issey Miyake", 11), ("Undercover", 6)), 168),
    "Issey Miyake": (66.7, 1.5, 43.2, 52.4, (("Yohji Yamamoto", 12), ("Helmut Lang", 5)), 147),
    "Undercover": (62.5, 1.3, 22.1, 32.6, (("Helmut Lang", 10), ("Junya Watanabe", 10)), 97),
    "Helmut Lang": (58.3, 0.5, 57.9, 58.1, (("Yohji Yamamoto", 11), ("Maison Margiela", 9)), 405),
    "Prada": (58.0, 0.6, 57.6, 57.8, (("Undercover", 10), ("Helmut Lang", 7)), 131),
    "Comme des Garcons": (56.8, 1.0, 84.9, 68.0, (("Yohji Yamamoto", 12), ("Undercover", 7)), 779),
    "Junya Watanabe": (52.8, 2.4, 36.4, 43.1, (("Undercover", 15), ("Comme des Garcons", 10)), 180),
    "Maison Margiela": (37.9, 0.6, 70.2, 49.2, (("Helmut Lang", 15), ("Undercover", 12)), 598),
}


def load_json(path: Path):
    """Contents of a result file; None if it is absent or still being written by another script."""
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return None
    except json.JSONDecodeError:
        print(f"skipping {path.name}: not valid JSON (still being written?)")
        return None


def jsonable(x):
    """Plain JSON types, as they read back: string keys, and NaN as null."""
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [jsonable(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return None if np.isnan(x) else float(x)
    return x


def write_atomic(path: Path, text: str) -> None:
    """Write via a temporary file in the same folder and a rename, so a reader (the demo) never sees a
    half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def remove_outputs(folder: Path, name: str, suffixes=(".pdf", ".png")) -> list[str]:
    """Delete an asset that this build does not produce, so no file left by an earlier build shows other
    runs than the summary describes; returns the names of the deleted files."""
    removed = []
    for suffix in suffixes:
        p = Path(folder) / f"{name}{suffix}"
        if p.exists():
            p.unlink()
            removed.append(p.name)
    return removed


def summary_target(out_dir: Path, summary: Path | None = None) -> Path:
    """Where the command line writes final_summary.json: `summary` if given; the demo's file
    (outputs/results/fashiongen/) for the default output directory; else inside out_dir."""
    if summary is not None:
        return Path(summary)
    if Path(out_dir).resolve() == DEFAULT_OUT_DIR.resolve():
        return paths.RESULTS_DIR / DATASET / "final_summary.json"
    return Path(out_dir) / "final_summary.json"


def tex_name(name: str) -> str:
    return name.replace("Garcons", "Gar\\c{c}ons")


def cell(stat: dict | None) -> str:
    """A table entry: the mean, with the std over seeds when there are several; --- when absent."""
    if stat is None:
        return "---"
    if stat.get("n", 1) < 2:
        return f"{stat['mean']:.1f}"
    return f"{stat['mean']:.1f}\\,{{\\scriptsize$\\pm${stat['std']:.1f}}}"


def seeds_text(n: int) -> str:
    return "one training seed" if n == 1 else f"{n} training seeds"


def fit_to_width(tabular: str) -> str:
    """The tabular, scaled down to the line width only if it is wider (a one-column layout, a wider font or
    longer row labels); graphicx is needed only then, and without it the table is set at its natural width."""
    return ("\\setbox0=\\hbox{" + tabular + "}%\n"
            "\\ifdim\\wd0>\\linewidth\\relax\\ifdefined\\resizebox\\resizebox{\\linewidth}{!}{\\usebox0}"
            "\\else\\usebox0\\fi\\else\\usebox0\\fi\n")


# ----- main results table -----------------------------------------------------------------------------

def reference_rows(ref: dict) -> list[dict]:
    """The no-image rows of reference_points.json."""
    def row(key, label, cls, price):
        cells = {"brand_acc": 100 * ref[f"brand/{cls}"]["accuracy"], "brand_f1": 100 * ref[f"brand/{cls}"]["macro_f1"],
                 "season_acc": 100 * ref[f"season/{cls}"]["accuracy"],
                 "season_f1": 100 * ref[f"season/{cls}"]["macro_f1"],
                 "price_mdape": ref[f"price/{price}"]["mdape_pct"],
                 "price_within25": 100 * ref[f"price/{price}"]["within_25pct"]}
        return {"key": key, "label": label, "kind": "no_image", "cells": {k: {"mean": v} for k, v in cells.items()}}
    return [row("majority", "Most common overall (no image)", "majority", "global_median"),
            row("majority_given_category", "Most common for category (no image)", "majority_given_category",
                "median_by_category")]


def price_cells(m: dict) -> dict:
    return {"price_mdape": {"mean": m["mdape_pct"]}, "price_within25": {"mean": 100 * m["within_25pct"]}}


def price_rows(price: dict, run_family: dict[str, str]) -> list[dict]:
    """Price-only rows of price_retrieval.json: k = 5 nearest neighbours on the frozen embedding (the
    midterm's rows), then the method chosen on validation there (unless it is the price head, which
    the model rows already show). An embedding is named after the run whose scores it comes from
    (its "source_run", else its own name)."""
    runs = price.get("runs", {})
    family = {r: run_family.get(e.get("source_run", r), "") for r, e in runs.items()}
    frozen = next((r for f in ("frozen_category", "frozen_image") for r in runs if family[r] == f), None)
    picks = [(frozen, m) for m in ("knn_any_k5", "knn_same_category_k5") if frozen and m in runs[frozen]]
    best = price.get("best") or {}
    if best.get("method") in runs.get(best.get("run"), {}) and best["method"] != "head" and not any(
            r == best["run"] and runs[r][m]["test"] == runs[r][best["method"]]["test"] for r, m in picks):
        picks.append((best["run"], best["method"]))
    rows = []
    for run, method in picks:
        entry = runs[run][method]
        fam = family[run]
        if fam.startswith("finetuned"):  # name the model: its head and its features are both used
            embedding = analysis.FAMILIES[fam][0].replace("Fine-tuned", "fine-tuned") + ": its head and"
        else:
            embedding = EMBEDDINGS.get(fam.split("_")[0]) or runs[run].get("label") or run.replace("_", "\\_")
        k = entry.get("k") or (runs[run].get("knn_same_category") or {}).get("k")  # fusion uses the run's same-category k
        label = PRICE_METHODS.get(method, method.replace("_", " ")).format(k=k, weight=entry.get("weight"))
        rows.append({"key": method if run == frozen else f"best_{method}", "label": label, "embedding": embedding,
                     "kind": "price_only", "run": run, "source_run": runs[run].get("source_run", run),
                     "method": method, **{p: entry[p] for p in ("k", "weight") if p in entry},
                     "cells": price_cells(entry["test"])})
    return rows


def spread_note(seeds: list[int], halfwidth: dict[str, float]) -> str:
    """Caption sentences on what the model rows' +- is, and how it compares to the test-set uncertainty."""
    if not seeds:
        note = ""
    elif seeds == [1]:
        note = "Model rows: one training seed each."
    elif len(seeds) == 1:
        note = f"Model rows: mean $\\pm$ {SEED_STD} over {seeds[0]} training seeds."
    else:
        note = (f"Model rows: mean $\\pm$ {SEED_STD} over the number of training seeds in brackets"
                + (" (no $\\pm$ for a single seed)" if 1 in seeds else "") + ".")
    parts = [f"$\\pm${halfwidth[m]:.1f} ({name})" for m, name in
             (("brand_acc", "brand accuracy"), ("season_acc", "season accuracy"), ("price_mdape", "MdAPE"))
             if m in halfwidth]
    if parts:
        listed = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
        note += (" This spread is training-seed variation only; the test sample adds more: a single run's 95\\% "
                 if seeds and seeds != [1] else " A single run's 95\\% ")
        note += f"bootstrap interval over test products is about {listed} points."
    return note


def main_table(rows: list[dict], n_images: int, n_products: int, halfwidth: dict[str, float] | None = None) -> str:
    seeds = sorted({r["n_seeds"] for r in rows if r["kind"] == "model"})
    lines, kind, embedding = [], None, None
    for r in rows:
        if kind is not None and r["kind"] != kind:
            lines[-1] += "\\midrule"
        kind = r["kind"]
        if kind == "price_only" and r["embedding"] != embedding:  # price-only rows grouped by embedding
            embedding = r["embedding"]
            lines.append(f"\\multicolumn{{{len(COLUMNS) + 1}}}{{l}}{{\\emph{{Price only, {embedding} features}}}} \\\\")
        label = ("\\quad " if kind == "price_only" else "") + r["label"] \
            + (f" ({r['n_seeds']})" if kind == "model" and len(seeds) > 1 else "")
        cells = [cell(r["cells"].get(k)) for k, *_ in COLUMNS]
        if r["kind"] == "oracle":
            label, cells = f"\\emph{{{label}}}", [c if c == "---" else f"\\emph{{{c}}}" for c in cells]
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    groups, rules, start = [], [], 2
    for g in dict.fromkeys(g for _, g, _ in COLUMNS):  # column groups in order
        span = sum(1 for _, h, _ in COLUMNS if h == g)
        groups.append(f"\\multicolumn{{{span}}}{{c}}{{{g}}}")
        rules.append(f"\\cmidrule(lr){{{start}-{start + span - 1}}}")
        start += span
    fusion = (" The fusion is $\\exp(w \\log p_{\\mathrm{head}} + (1-w) \\log p_{k\\mathrm{NN}})$, with $w$ chosen "
              "on validation." if any(r.get("method") == "fusion" for r in rows) else "")
    best_rows = [r for r in rows if r.get("kind") == "price_only" and str(r.get("key", "")).startswith("best_")]
    if best_rows:  # one run, not a seed mean: say which, since the model rows above are means over seeds
        m = re.search(r"_seed(\d+)", best_rows[0].get("run") or "")
        fusion += (f" The fine-tuned price-only rows are the single run with the lowest validation MdAPE (seed "
                   f"{m.group(1) if m else 0}; Table~\\ref{{tab:price}} gives the means over seeds).")
    fusion += (" No-image rows predict the most common training class and the median training MSRP, overall or "
               "within the query's category.")
    tabular = ("\\begin{tabular}{l" + "c" * len(COLUMNS) + "}\\toprule\n"
               " & " + " & ".join(groups) + " \\\\" + "".join(rules) + "\n"
               "Method & " + " & ".join(h for *_, h in COLUMNS) + " \\\\\\midrule\n"
               + "\n".join(lines) + "\n\\bottomrule\\end{tabular}")
    return ("\\begin{table*}[t]\\centering\\small\n"
            f"\\caption{{Fashion-Gen test results ({n_images:,} images of {n_products:,} products; \\%). "
            f"{spread_note(seeds, halfwidth or {})} MdAPE = median absolute percentage error of the "
            "predicted MSRP (lower is better); $\\leq$25\\% = share of predictions within 25\\% of the true MSRP. "
            "Nearest neighbours: similarity-weighted geometric mean MSRP of the $k$ most similar training items "
            f"(same category: only items of the query's category).{fusion} The last row looks up the median MSRP "
            "of the \\emph{true} brand and category, so it is a reference for a perfect brand classifier, not a "
            "baseline.}\\label{tab:main}\n"
            "\\setlength{\\tabcolsep}{4pt}%\n" + fit_to_width(tabular) + "\\end{table*}\n")


# ----- per-brand table --------------------------------------------------------------------------------

def per_brand_table(rows: list[dict], family: str, n_seeds: int, label: str) -> str:
    lines = [f"{i} & {tex_name(r['class'])} & {cell(r['accuracy'])} & {r['precision']:.1f} & {r['f1']:.1f} & "
             + ", ".join(f"{tex_name(m['class'])} ({m['share']:.0f}\\%)" for m in r["mistaken_for"])
             + f" & {r['n_test']} \\\\" for i, r in enumerate(rows, 1)]
    model = analysis.FAMILIES[family][0]
    if n_seeds > 1:
        how = (f"accuracy (recall) mean $\\pm$ {SEED_STD} over seeds; precision and F1 averaged over seeds; the two "
               "brands each house is most often mistaken for, with the share of its test images (confusion "
               "matrices summed over seeds)")
    else:
        how = ("accuracy (recall), precision and F1; the two brands each house is most often mistaken for, with "
               "the share of its test images")
    tabular = ("\\begin{tabular}{rlccclr}\\toprule\n"
               "\\# & Brand & Accuracy & Precision & F1 & Most often mistaken for & Test images \\\\\\midrule\n"
               + "\n".join(lines) + "\n\\bottomrule\\end{tabular}")
    return ("\\begin{table*}[t]\\centering\\small\n"
            f"\\caption{{Per-brand test results of the {model[0].lower() + model[1:]} model (\\%, "
            f"{seeds_text(n_seeds)}): {how}.}}\\label{{{label}}}\n" + fit_to_width(tabular) + "\\end{table*}\n")


# ----- figures ----------------------------------------------------------------------------------------

def shown_model(family: str, n_runs: int) -> str:
    """Figure heading naming the model a figure shows: the main family is chosen automatically and can
    change between builds (e.g. once a fine-tuned run beats the frozen one on validation)."""
    seeds = "one training seed" if n_runs == 1 else f"{n_runs} training seeds pooled"
    return f"{analysis.FAMILIES[family][0]}, test split, {seeds}"


def heading(fig, text: str) -> None:
    fig.suptitle(text, x=0.01, ha="left", fontsize=8, color=viz.INK2)


def confusion_figure(runs: dict[str, dict], family: str, out: Path) -> dict:
    """Brand and season (chronological) test confusion matrices of a family, summed over its runs and
    row-normalised: each cell is the mean share over seeds, as in the per-brand table."""
    brands, brand_cm = analysis.confusions(runs, "brand")
    names, season_cms = analysis.confusions(runs, "season")
    order = analysis.chronological(names)
    season_cm = analysis.reorder(season_cms.sum(0), order)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 3.4))
    viz.confusion(a1, brand_cm.sum(0), [SHORT.get(c, c) for c in brands], "Brand (row-normalised %)")
    viz.confusion(a2, season_cm, [names[i] for i in order], "Season (chronological order)")
    heading(fig, shown_model(family, len(runs)))
    fig.tight_layout()
    viz.save(fig, "confusion", out)
    return {"family": family, "label": shown_model(family, len(runs)), "runs": list(runs), "n_seeds": len(runs),
            "aggregation": "test confusion matrices summed over the runs and row-normalised (the mean share over "
                           "seeds, as per_brand.tex)",
            "brand_classes": brands, "brand": brand_cm.sum(0), "season_order": [names[i] for i in order],
            "season_chronological": season_cm}


def per_brand_figure(tables: dict[str, list[dict]], n_seeds: dict[str, int], main_family: str, out: Path) -> None:
    families = [f for f in CATEGORY_FAMILIES if f in tables]
    order = [r["class"] for r in tables[main_family]]
    n_test = {r["class"]: r["n_test"] for r in tables[main_family]}
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    height = 0.8 / len(families)
    for j, f in enumerate(families):
        by = {r["class"]: r["accuracy"] for r in tables[f]}
        y = np.arange(len(order)) + (j - (len(families) - 1) / 2) * height
        ax.barh(y, [by[c]["mean"] for c in order], height=height * 0.92, color=COLORS[f],
                xerr=[by[c]["std"] for c in order] if n_seeds[f] > 1 else None,
                label=f"{analysis.FAMILIES[f][0]} ({seeds_text(n_seeds[f]).replace('training ', '')})",
                error_kw={"elinewidth": 0.7, "capsize": 1.5, "ecolor": viz.INK2})
    ax.set_yticks(range(len(order)), [f"{c.replace('Garcons', 'Garçons')} ({n_test[c]})" for c in order])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    several = any(n_seeds[f] > 1 for f in families)
    ax.set_xlabel("test accuracy (%), mean ± std over seeds" if several else "test accuracy (%)")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1)
    viz.save(fig, "per_brand", out)


def multiview_figure(families: dict[str, dict], out: Path) -> list[int]:
    panels = (("brand_acc", "brand accuracy (%)"), ("season_acc", "season accuracy (%)"),
              ("price_mdape", "MSRP MdAPE (%)"))
    by_k = next(iter(families.values()))["by_k"]
    n = {int(k): v["n_products"]["mean"] for k, v in by_k.items()}
    ks = [k for k in sorted(n) if n[k] >= MIN_PRODUCT_SHARE_PLOT * n[1]]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.1))
    for ax, (m, ylabel) in zip(axes, panels):
        for f, stats in families.items():
            points = [stats["by_k"][k][m] for k in ks]
            seeds = len(stats["runs"])
            label = analysis.FAMILIES[f][0] + (f": mean ± std over {seeds} seeds" if seeds > 1 else ": one seed")
            ax.errorbar(ks, [p["mean"] for p in points], yerr=[p["std"] for p in points] if seeds > 1 else None,
                        color=COLORS[f], marker=MARKER[f], markersize=3.5, capsize=2, elinewidth=0.7, label=label)
        lo, hi = min(n[k] for k in ks), max(n[k] for k in ks)
        ax.set_xticks(ks)
        ax.set_xlabel(f"photos per product ({lo:.0f} products)" if lo == hi else
                      f"photos per product ({lo:.0f}-{hi:.0f} products)")
        ax.set_ylabel(ylabel)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=len(families),
               bbox_to_anchor=(0.5, 0.93))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    viz.save(fig, "multiview", out)
    return ks


def calibration_figure(runs: dict[str, dict], cal: dict[str, dict], family: str, out: Path, n_bins: int) -> dict:
    """Reliability diagrams of a family's test predictions, pooled over its runs (each scaled by its own
    validation temperature), before and after temperature scaling; bins with fewer than MIN_BIN_COUNT
    predictions are not drawn. The legend gives the mean +- std over runs of the test ECE and the
    temperature, the family numbers of calibration_metrics. Only called for the family the other figures
    show: build() draws no calibration figure rather than one of another family."""
    fig, axes = plt.subplots(1, 2, figsize=(4.6, 2.4))
    several = len(runs) > 1
    shown = {"family": family, "label": shown_model(family, len(runs)), "runs": list(runs), "n_seeds": len(runs),
             "aggregation": "reliability of the test predictions of all runs pooled (each run scaled by its own "
                            "temperature); legend: mean +- population std over runs of the test ECE, and the mean T",
             "min_bin_count": MIN_BIN_COUNT,
             "bins_drawn": f"bins with fewer than {MIN_BIN_COUNT} predictions are not drawn (a single image would "
                           "plot as 0% or 100%); the ECE counts every bin, weighted by its size",
             "temperature": {}, "test_ece_before": {}, "test_ece_after": {}, "reliability": {}}

    def pm(stat, digits):
        return f"{stat['mean']:.{digits}f}" + (f" ± {stat['std']:.{digits}f}" if several else "")

    for ax, t in zip(axes, TASKS):
        y = np.concatenate([d["y"][t] for d in runs.values()])
        temp = shown["temperature"][t] = analysis.mean_std([cal[r][t]["temperature"] for r in runs])
        curves = (("before", np.concatenate([d["prob"][t] for d in runs.values()]), viz.SERIES[0], "o",
                   "raw"),
                  ("after", np.concatenate([analysis.temperature_scale(d["prob"][t], cal[r][t]["temperature"])
                                            for r, d in runs.items()]), viz.SERIES[1], "s",
                   f"T = {temp['mean']:.2f}" + (" (mean)" if several else "")))
        for name, p, color, marker, what in curves:
            r = analysis.reliability(p, y, n_bins)
            ok = r["count"] >= MIN_BIN_COUNT
            e = shown[f"test_ece_{name}"][t] = analysis.mean_std([cal[run][t][f"test_ece_{name}"] for run in runs])
            ax.plot(100 * r["confidence"][ok], 100 * r["accuracy"][ok], color=color, marker=marker, markersize=3,
                    linewidth=1.0, label=f"{what}: ECE {pm(e, 1)}%")
            shown["reliability"][f"{t}_{name}"] = r
        ax.plot([0, 100], [0, 100], color=viz.MUTED, linewidth=0.8, linestyle="--")
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.set_aspect("equal")
        ax.set_xlabel("top-1 confidence (%)")
        ax.set_ylabel("accuracy (%)")
        ax.set_title(t.capitalize(), loc="left")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3))  # under the axes: the curves fill the square
    heading(fig, shown_model(family, len(runs)))
    fig.tight_layout()
    viz.save(fig, "calibration", out)
    return shown


def training_curves_figure(families: dict[str, dict[str, dict]], out: Path) -> list[str] | None:
    tuned = {f: runs for f, runs in families.items() if f.startswith("finetuned")}
    if not tuned:
        return None
    panels = (("val_brand_acc", ("brand", "accuracy"), 100, "val brand accuracy (%)"),
              ("val_season_acc", ("season", "accuracy"), 100, "val season accuracy (%)"),
              ("val_price_mdape_pct", ("price", "mdape_pct"), 1, "val MSRP MdAPE (%)"))
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.2))
    warm = max((e["epoch"] for runs in tuned.values() for r in runs.values() for e in r["history"]
                if e.get("frozen_backbone")), default=0)
    for ax, (key, (task, metric), scale, ylabel) in zip(axes, panels):
        if warm:
            ax.axvspan(0.5, warm + 0.5, color=viz.GRID, alpha=0.7, linewidth=0,
                       label="frozen warm-up" if ax is axes[0] else None)
        for f, runs in tuned.items():
            for i, r in enumerate(runs.values()):
                h = [e for e in r["history"] if key in e]
                ax.plot([e["epoch"] for e in h], [scale * e[key] for e in h], color=COLORS[f], marker=MARKER[f],
                        markersize=2.5, linewidth=1.0, alpha=1.0 if i == 0 else 0.6,
                        label=analysis.FAMILIES[f][0] if i == 0 and ax is axes[0] else None)
                best = [e for e in h if e["epoch"] == r.get("best_epoch")]
                if best:
                    ax.plot(best[0]["epoch"], scale * best[0][key], marker="o", markersize=6, markerfacecolor="none",
                            color=COLORS[f], linewidth=0)
        if "frozen_category" in families:
            ref = np.mean([r["val"][task][metric] for r in families["frozen_category"].values()])
            ax.axhline(scale * ref, color=viz.MUTED, linewidth=0.8, linestyle="--",
                       label="frozen CLIP + category" if ax is axes[0] else None)
        ax.set_xlabel("epoch")
        ax.set_ylabel(ylabel)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.92))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    viz.save(fig, "training_curves", out)
    return [run for runs in tuned.values() for run in runs]


# ----- checks -----------------------------------------------------------------------------------------

def check_midterm(rows: list[dict], frozen_brands: list[dict] | None) -> dict:
    """Compare the recomputed rows with the midterm report, at the precision it printed."""
    checks = []
    by_key = {r["key"]: r for r in rows}
    for key, expected in MIDTERM_TABLE1.items():
        for (metric, *_), want in zip(COLUMNS, expected):
            got = by_key.get(key, {}).get("cells", {}).get(metric)
            if want is not None:
                checks.append({"what": f"table1/{key}/{metric}", "midterm": want,
                               "now": None if got is None else got["mean"]})
    for r in frozen_brands or []:
        want = MIDTERM_APPENDIX.get(r["class"])
        if want is None:
            continue
        acc, std, prec, f1, confused, n = want
        now = (r["accuracy"]["mean"], r["accuracy"]["std"], r["precision"], r["f1"])
        for name, w, g in zip(("accuracy", "accuracy_std", "precision", "f1"), (acc, std, prec, f1), now):
            checks.append({"what": f"appendix/{r['class']}/{name}", "midterm": w, "now": g})
        checks.append({"what": f"appendix/{r['class']}/mistaken_for", "midterm": [list(c) for c in confused],
                       "now": [[m["class"], int(f"{m['share']:.0f}")] for m in r["mistaken_for"]]})
        checks.append({"what": f"appendix/{r['class']}/n_test", "midterm": n, "now": r["n_test"]})
    for c in checks:
        if isinstance(c["midterm"], float):
            c["match"] = c["now"] is not None and f"{c['now']:.1f}" == f"{c['midterm']:.1f}"
        else:
            c["match"] = c["now"] == c["midterm"]
    available = [c for c in checks if c["now"] is not None]
    return {"n_checked": len(available), "n_match": sum(c["match"] for c in available),
            "not_available": [c["what"] for c in checks if c["now"] is None],
            "mismatches": [c for c in available if not c["match"]], "checks": checks}


def fingerprints(df, ref: dict | None, families: dict) -> dict:
    spec = registry.get(DATASET)
    fp = manifest.fingerprint(df, (*spec.tasks, *spec.inputs, *spec.regress))
    others = {"reference_points.json": (ref or {}).get("manifest_fingerprint")}
    others.update({run: r.get("manifest_fingerprint") for runs in families.values() for run, r in runs.items()})
    recorded = {k: v for k, v in others.items() if v is not None}
    return {"manifest": fp, "mismatched": {k: v for k, v in recorded.items() if v != fp},
            "not_recorded": sorted(k for k, v in others.items() if v is None)}


# ----- score-based analyses ---------------------------------------------------------------------------

def score_analyses(families: dict[str, dict[str, dict]], df, n_bins: int) -> dict:
    """Season errors, multi-view aggregation and calibration of every exported run, plus a check that the
    exported scores give the accuracies of the run's result JSON. "test_data" (not saved) holds each run's
    test probabilities, labels, prices and product groups in the manifest's test order, for the bootstrap
    and the calibration figure."""
    out = {"season": {}, "multiview": {}, "calibration": {}, "calibration_metrics": {}, "consistency": {},
           "missing_scores": [], "confusion_chronological": {}, "test_data": {}}
    split_ids = {s: df.loc[df.split == s, "image_id"].astype(str).to_numpy() for s in ("val", "test")}
    for runs in families.values():
        for run, res in runs.items():
            loaded = analysis.load_scores(DATASET, run)
            if loaded is None:
                out["missing_scores"].append(run)
                continue
            meta, arr = loaded
            if meta["classes"] != res["classes"]:
                raise ValueError(f"{run}: exported classes differ from the result JSON")
            rows, y = {}, {}
            for s in ("val", "test"):
                ids = arr[f"{s}_image_id"].astype(str)
                if len(ids) != len(split_ids[s]) or set(ids) != set(split_ids[s]):
                    raise ValueError(f"{run}: exported {s} ids are not the manifest's {s} split")
                rows[s] = analysis.rows_for(df, ids)
                y[s] = {t: analysis.class_indices(rows[s], t, meta["classes"][t]) for t in TASKS}
            test, price = rows["test"], rows["test"].price.to_numpy(dtype=float)
            ape = np.abs(arr["test_price_pred"] - price) / price
            out["consistency"][run] = {
                **{f"{t}_acc_diff": 100 * float((arr[f"test_{t}_prob"].argmax(1) == y["test"][t]).mean()
                                                - res["test"][t]["accuracy"]) for t in TASKS},
                "price_mdape_diff": 100 * float(np.median(ape)) - res["test"]["price"]["mdape_pct"]}
            names = meta["classes"]["season"]
            out["season"][run] = analysis.season_errors(arr["test_season_prob"], y["test"]["season"], names)
            out["confusion_chronological"][run] = analysis.reorder(res["test"]["season"]["confusion"],
                                                                   analysis.chronological(names))
            out["multiview"][run] = analysis.multiview({t: arr[f"test_{t}_prob"] for t in TASKS}, y["test"],
                                                       test.product_id, arr["test_price_pred"], price)
            cal = {t: analysis.calibration(arr[f"val_{t}_prob"], y["val"][t], arr[f"test_{t}_prob"], y["test"][t],
                                           n_bins) for t in TASKS}
            out["calibration_metrics"][run] = cal
            out["calibration"][run] = {t: cal[t]["temperature"] for t in TASKS}
            pos = pd.Index(test.image_id.astype(str)).get_indexer(split_ids["test"])
            out["test_data"][run] = {"prob": {t: arr[f"test_{t}_prob"][pos] for t in TASKS},
                                     "y": {t: y["test"][t][pos] for t in TASKS},
                                     "price_pred": arr["test_price_pred"][pos], "price_true": price[pos],
                                     "group": test.group_id.astype(str).to_numpy()[pos]}
    return out


def by_family(per_run: dict[str, dict], families: dict[str, dict]) -> dict:
    """analysis.aggregate over each family's runs that have an entry."""
    out = {}
    for f, runs in families.items():
        items = [per_run[r] for r in runs if r in per_run]
        if items:
            out[f] = {"runs": [r for r in runs if r in per_run], **analysis.aggregate(items)}
    return out


def bootstrap_analyses(test_data: dict[str, dict], families: dict[str, dict[str, dict]], n_boot: int = N_BOOT,
                       seed: int = BOOT_SEED) -> dict:
    """95% intervals from resampling whole test product groups: of every exported run's headline numbers,
    of each family's mean over its exported runs, and of the differences between families in COMPARISONS
    (paired: all runs are scored on the same resamples). A run without exported scores gets the accuracy
    intervals of its result JSON (the same resamples)."""
    out = {"method": f"percentile 95% intervals from {n_boot} resamples of whole test product groups (group_id, "
                     "the split unit: a product's photos, and products sharing a near-identical photo, stay "
                     f"together), drawn as evaluation.group_bootstrap_ci draws them (seed {seed}); every run is "
                     "scored on the same resamples, so differences are paired. Computed from the exported scores; "
                     "a run not exported yet has only its result JSON's accuracy intervals (source result_json).",
           "n_boot": n_boot, "seed": seed, "runs": {}, "families": {}, "differences": {}}
    exported = [r for runs in families.values() for r in runs if r in test_data]
    draws, point = {}, {}
    if exported:
        inverse, counts = analysis.bootstrap_counts(test_data[exported[0]]["group"], n_boot, seed)
        ones = np.ones((1, counts.shape[1]), dtype=np.int32)
        for r in exported:
            d = test_data[r]
            if not np.array_equal(d["group"], test_data[exported[0]]["group"]):
                raise ValueError(f"{r}: test images are not in the order of the other runs")
            args = (d["prob"], d["y"], d["price_pred"], d["price_true"])
            draws[r] = analysis.resample_metrics(inverse, counts, *args)
            point[r] = {m: float(v[0]) for m, v in analysis.resample_metrics(inverse, ones, *args).items()}
    metrics = [m for m in analysis.METRICS if all(m in point[r] for r in point)]
    for runs in families.values():
        for r, res in runs.items():
            if r in draws:
                out["runs"][r] = {"source": "scores",
                                  **{m: {"value": point[r][m], "ci95": analysis.ci95(draws[r][m])} for m in metrics}}
            else:
                out["runs"][r] = {"source": "result_json",
                                  **{f"{t}_acc": {"value": 100 * res["test"][t]["accuracy"],
                                                  "ci95": [100 * v for v in res["test"][t]["accuracy_ci95"]]}
                                     for t in TASKS if "accuracy_ci95" in res["test"][t]}}
    for f, runs in families.items():
        used = [r for r in runs if r in draws]
        if used:
            out["families"][f] = {"runs": used, **{
                m: {"mean": float(np.mean([point[r][m] for r in used])),
                    "ci95": analysis.ci95(np.mean([draws[r][m] for r in used], axis=0))} for m in metrics}}
    for key, (a, b) in COMPARISONS.items():
        if a in out["families"] and b in out["families"]:
            ra, rb = out["families"][a]["runs"], out["families"][b]["runs"]
            out["differences"][key] = {
                "a": a, "b": b, "what": f"{analysis.FAMILIES[a][0]} minus {analysis.FAMILIES[b][0]} (points)",
                "runs_a": ra, "runs_b": rb,
                **{m: {"diff": out["families"][a][m]["mean"] - out["families"][b][m]["mean"],
                       "ci95": analysis.ci95(np.mean([draws[r][m] for r in ra], axis=0)
                                             - np.mean([draws[r][m] for r in rb], axis=0))} for m in metrics}}
    halfwidth = {}
    for m in metrics or ("brand_acc", "season_acc"):
        widths = [(e[m]["ci95"][1] - e[m]["ci95"][0]) / 2 for e in out["runs"].values() if m in e]
        if widths:
            halfwidth[m] = float(np.mean(widths))
    out["mean_ci95_halfwidth"] = halfwidth
    return out


# ----- main -------------------------------------------------------------------------------------------

def build(out_dir: Path, n_bins: int = 15, summary_path: Path | None = None, n_boot: int = N_BOOT) -> dict:
    """Write the tables and figures under out_dir and the summary to summary_path (default: summary_target,
    i.e. the demo's outputs/results/fashiongen/final_summary.json only for the default out_dir, else
    <out_dir>/final_summary.json, so a preview build never replaces the demo's temperatures). Returns the
    summary."""
    results_dir = paths.RESULTS_DIR / DATASET
    summary_path = Path(summary_path) if summary_path else summary_target(out_dir)
    tables, figures = Path(out_dir) / "tables", Path(out_dir) / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    notes: list[str] = []

    def warn(message: str) -> None:
        notes.append(message)
        print(f"warning: {message}")

    families = analysis.discover(results_dir)
    if not families:
        raise SystemExit(f"no runs of {list(analysis.FAMILIES)} in {results_dir}")
    unmatched = analysis.unmatched_runs(results_dir)
    for stem in unmatched:
        warn(f"{stem}.json matches no model family (a run off the fixed recipe?): left out of every table and figure")
    run_family = {run: f for f, runs in families.items() for run in runs}
    ref = load_json(results_dir / "reference_points.json")
    price = load_json(results_dir / "price_retrieval.json")
    for name, content, rows_left_out in (("reference_points.json", ref, "no-image and true-brand rows"),
                                         ("price_retrieval.json", price, "price-only rows")):
        if content is None:
            warn(f"{name} is missing or unreadable (still being written?): the main table has no {rows_left_out}")
    df = manifest.load(DATASET)
    test = df[df.split == "test"]

    fam_summary = {f: {"label": analysis.FAMILIES[f][0], "runs": list(runs),
                       "seeds": [r["config"].get("seed", 0) for r in runs.values()], "n_seeds": len(runs),
                       "test": analysis.family_stats(runs, "test"), "val": analysis.family_stats(runs, "val"),
                       "val_score": analysis.mean_std([analysis.val_score(r) for r in runs.values()]),
                       "run_val_scores": {run: analysis.val_score(r) for run, r in runs.items()}}
                   for f, runs in families.items()}
    candidates = [f for f in CATEGORY_FAMILIES if f in families] or list(families)
    main_family = max(candidates, key=lambda f: fam_summary[f]["val_score"]["mean"])
    best_run = max(families[main_family], key=lambda run: fam_summary[main_family]["run_val_scores"][run])

    scored = score_analyses(families, df, n_bins)
    test_data = scored.pop("test_data")
    boot = bootstrap_analyses(test_data, families, n_boot)
    for run, entry in boot["runs"].items():  # the bootstrap's own numbers must give the result JSON's
        res = families[run_family[run]][run]
        if entry["source"] == "scores":
            scored["consistency"][run].update({
                **{f"{t}_f1_diff": entry[f"{t}_f1"]["value"] - 100 * res["test"][t]["macro_f1"] for t in TASKS},
                "price_within25_diff": entry["price_within25"]["value"] - 100 * res["test"]["price"]["within_25pct"],
                **{f"{t}_acc_ci95_diff": max(abs(a - 100 * b) for a, b in zip(entry[f"{t}_acc"]["ci95"],
                                                                             res["test"][t]["accuracy_ci95"]))
                   for t in TASKS if "accuracy_ci95" in res["test"][t]}})  # the same resamples
    season_fam = by_family(scored["season"], families)
    multiview_fam = by_family(scored["multiview"], families)
    calibration_fam = by_family(scored["calibration_metrics"], families)
    if scored["missing_scores"]:
        warn("not exported yet, so left out of the score-based analyses (season errors, multi-view, calibration, "
             "bootstrap): " + ", ".join(scored["missing_scores"]))

    # Main table: no-image references, model families, price-only rows, the true-brand oracle.
    rows = reference_rows(ref) if ref else []
    rows += [{"key": f, "label": s["label"], "kind": "model", "n_seeds": s["n_seeds"], "runs": s["runs"],
              "cells": s["test"]} for f, s in fam_summary.items()]
    if price:
        rows += price_rows(price, run_family)
    if ref:
        oracle = ref["price/median_by_true_brand_and_category"]
        rows.append({"key": "oracle", "label": "Median price of true brand + category", "kind": "oracle",
                     "cells": price_cells(oracle)})
    (tables / "main.tex").write_text(main_table(rows, len(test), test.product_id.nunique(),
                                                boot["mean_ci95_halfwidth"]))

    # Per-brand tables of the families that take the category.
    per_brand = {f: analysis.per_class_table(families[f], "brand") for f in CATEGORY_FAMILIES if f in families}
    table_family = main_family if main_family in per_brand else next(iter(per_brand), None)
    if table_family:
        (tables / "per_brand.tex").write_text(
            per_brand_table(per_brand[table_family], table_family, len(families[table_family]), "tab:per_brand"))
    else:
        remove_outputs(tables, "per_brand", (".tex",))
    for f in CATEGORY_FAMILIES:
        tag = f.split("_")[0]
        if len(per_brand) == len(CATEGORY_FAMILIES):
            (tables / f"per_brand_{tag}.tex").write_text(
                per_brand_table(per_brand[f], f, len(families[f]), f"tab:per_brand_{tag}"))
        else:
            remove_outputs(tables, f"per_brand_{tag}", (".tex",))

    # Figures, all of the main family (chosen on validation) and aggregated over its seeds like the tables.
    viz.apply_style()
    shown = {"confusion": confusion_figure(families[main_family], main_family, figures),
             "training_curves": training_curves_figure(families, figures)}
    if table_family:
        per_brand_figure(per_brand, {f: len(families[f]) for f in per_brand}, table_family, figures)
        shown["per_brand"] = list(per_brand)
    plotted = {f: multiview_fam[f] for f in CATEGORY_FAMILIES if f in multiview_fam}
    if plotted:
        shown["multiview"] = {"families": list(plotted), "k": multiview_figure(plotted, figures),
                              "min_product_share": MIN_PRODUCT_SHARE_PLOT,
                              "runs": {f: s["runs"] for f, s in plotted.items()},
                              "error_bars": "population std over the family's exported runs (none for one run)"}
        if main_family not in plotted:
            warn(f"multiview figure: the main family {main_family} has no exported scores yet; it shows "
                 f"{', '.join(plotted)} only")
    exported = {r: test_data[r] for r in families[main_family] if r in test_data}
    if exported:
        shown["calibration"] = calibration_figure(exported, scored["calibration_metrics"], main_family, figures,
                                                  n_bins)
    else:
        shown["calibration"] = None
        warn(f"calibration figure not drawn: no run of the main family {main_family} has exported scores yet "
             "(scripts/export_predictions.py); it is never drawn for another family than the other figures")
    for name in FIGURES:
        if shown.get(name) is None and (removed := remove_outputs(figures, name)):
            warn(f"removed {', '.join(removed)} of an earlier build, which this build does not draw")

    fp = fingerprints(df, ref, families)
    if fp["mismatched"]:
        warn(f"manifest fingerprint mismatch: {fp['mismatched']}")
    bad = {r: d for r, d in scored["consistency"].items() if max(abs(v) for v in d.values()) > 0.5}
    if bad:
        warn(f"exported scores disagree with the result JSON by > 0.5 points: {bad}")

    seasons = next(r for runs in families.values() for r in runs.values())["classes"]["season"]
    summary = {
        "dataset": DATASET,
        "units": "percent, except NLL (nats), temperatures and counts; std = population std (ddof=0) over seeds "
                 "(training-seed variation only); ci95 = 95% bootstrap interval over test product groups",
        "fingerprint": fp,
        "test": {"n_images": len(test), "n_products": int(test.product_id.nunique())},
        "families": fam_summary,
        "selection": {"criterion": "mean validation score as in training: macro-F1 of brand and season and share "
                                   "of MSRP predictions within 25%",
                      "candidates": candidates, "main_family": main_family, "best_run": best_run,
                      "per_brand_table_family": table_family},
        "main_table": rows,
        "per_brand": per_brand,
        "season": {"chronological_order": sorted(seasons, key=analysis.season_key),
                   "definition": "errors_within_one_year = share of wrong top-1 seasons with |season year of the "
                                 "prediction - season year of the truth| <= 1",
                   "definitions": {
                       "errors_within_one_year": "share of wrong top-1 seasons whose season-year label is at most "
                                                 "one from the truth's (the midterm's definition; SS2016 -> FW2017 "
                                                 "counts, although 18 months apart)",
                       "errors_within_two_halves": "share of wrong top-1 seasons at most two half-season steps from "
                                                   "the truth in calendar order (SS2016 -> FW2015 ... SS2017), i.e. "
                                                   "within twelve months",
                       "errors_within_one_year_if_uniform": "chance level of errors_within_one_year: the share if "
                                                            "each error fell uniformly on the other seasons",
                       "errors_within_two_halves_if_uniform": "chance level of errors_within_two_halves, likewise",
                       "errors_same_year": "share of wrong top-1 seasons in the right year but the wrong half"},
                   "runs": scored["season"], "families": season_fam,
                   "confusion_chronological": scored["confusion_chronological"]},
        "multiview": {"aggregation": "mean class probabilities and geometric-mean price over a product's photos; "
                                     "k photos drawn at random 20 times (seeds 0-19) among products with >= k",
                      "runs": scored["multiview"], "families": multiview_fam},
        "calibration": scored["calibration"],
        "calibration_metrics": {"n_bins": n_bins, "fit": "temperature minimizing validation NLL",
                                "runs": scored["calibration_metrics"], "families": calibration_fam},
        "bootstrap": boot,
        "consistency": scored["consistency"],
        "missing_scores": scored["missing_scores"],
        "unmatched_runs": unmatched,
        "price_retrieval": price is not None,
        "midterm_check": check_midterm(rows, per_brand.get("frozen_category")),
        "figures": shown,
        "warnings": notes,
    }
    summary = jsonable(summary)
    write_atomic(summary_path, json.dumps(summary, indent=1))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR,
                        help="folder for tables/ and figures/ (default: reports/final)")
    parser.add_argument("--summary", type=Path, default=None,
                        help="final_summary.json to write (default: outputs/results/fashiongen/final_summary.json, "
                             "which the demo reads, for the default --out-dir; else <out-dir>/final_summary.json)")
    args = parser.parse_args()
    target = summary_target(args.out_dir, args.summary)
    s = build(args.out_dir, summary_path=target)
    for f, fam in s["families"].items():
        t = fam["test"]
        print(f"{fam['label']:28s} {fam['n_seeds']} seed(s)  brand {t['brand_acc']['mean']:.1f}  season "
              f"{t['season_acc']['mean']:.1f}  MdAPE {t['price_mdape']['mean']:.1f}  val score {fam['val_score']['mean']:.3f}")
    print(f"main family (val): {s['selection']['main_family']}, best run: {s['selection']['best_run']}")
    for key, d in s["bootstrap"]["differences"].items():
        print(f"{key}: " + ", ".join(f"{m} {d[m]['diff']:+.1f} [{d[m]['ci95'][0]:+.1f}, {d[m]['ci95'][1]:+.1f}]"
                                     for m in ("brand_acc", "season_acc", "price_mdape") if m in d))
    m = s["midterm_check"]
    print(f"midterm check: {m['n_match']}/{m['n_checked']} numbers reproduce")
    for c in m["mismatches"]:
        print(f"  {c['what']}: midterm {c['midterm']}, now {c['now']}")
    print("tables:", sorted(p.name for p in (args.out_dir / "tables").glob("*.tex")))
    print("figures:", sorted(p.name for p in (args.out_dir / "figures").glob("*.pdf")))
    print(f"summary: {target}" + (f" ({len(s['warnings'])} warnings, listed in it)" if s["warnings"] else ""))


if __name__ == "__main__":
    main()
