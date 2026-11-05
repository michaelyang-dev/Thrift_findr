"""Slide-sized versions of three report figures, from saved results only (no model is loaded).

python scripts/make_slide_figures.py [--out-dir reports/final/figures]

The report's figures are drawn for a 7-inch two-column page; scaled onto a 16:9 slide their text shrinks to 2-5 pt.
This script redraws them at about the size the slides show them (reports/final/slides/slides.tex), with text at
7-8 pt (the Grad-CAM grid's labels at 5-6 pt), and never touches a figure the report uses:

  confusion_slides.{pdf,png}   brand and season confusion matrices, from final_summary.json (the matrices that
                               scripts/make_final_assets.py saved for confusion.pdf), drawn with viz.confusion
  robustness_slides.{pdf,png}  house and season accuracy under the phone-photo corruptions, frozen vs fine-tuned
                               (both with the category), from robustness_final.json and reference_points.json
  explain_compare_slides_images.{pdf,png}
                               the twelve Grad-CAM comparisons of explain_compare_images.png (made by
                               scripts/explain_compare.py) in 3 rows instead of 6, with larger labels; it shows
                               Fashion-Gen photos, so it is named *_images.* and git-ignored like its source

Grad-CAM maps are not saved anywhere but in explain_compare_images.png, so the third figure crops the photo and
the two maps of each example from that PNG; the labels are redrawn from the two models' explain JSONs, after
checking that the PNG's orange (wrong) labels agree with them. thriftfindr.robustness imports torch (about 450 MB),
so its panel layout (robustness.plot) is redrawn here from the saved JSON instead of imported.
Rerun after scripts/make_final_assets.py, scripts/eval_robustness_final.py or scripts/explain_compare.py.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from thriftfindr import paths, viz

RESULTS = paths.RESULTS_DIR / "fashiongen"
FIGURES = paths.REPO_ROOT / "reports" / "final" / "figures"
# The deck's colours (slides.tex): sea for the frozen model, rust for the fine-tuned one, stone for references.
SEA, RUST, STONE = "#2A78D6", "#B5462E", "#6B6B6B"
ROBUSTNESS_RUNS = {"heads_clip_vitb16": ("Frozen CLIP + category", SEA, "o"),
                   "clip_vitb16_strong_category": ("Fine-tuned + category", RUST, "s")}
ROBUSTNESS_METRICS = (("brand_accuracy", "house", "brand/majority_given_category"),  # rows of accuracy (%)
                      ("season_accuracy", "season", "season/majority_given_category"))
SLIDE_STYLE = {"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5,
               "ytick.labelsize": 7.5, "legend.fontsize": 8, "savefig.pad_inches": 0.02}
# The colour explain_compare.py gives wrong predictions (viz.SERIES[1]), as RGB.
WRONG_RGB = tuple(int(viz.SERIES[1][i:i + 2], 16) for i in (1, 3, 5))


class FigureError(Exception):
    """A slide figure cannot be built from the saved results as they are (the others still are)."""


def load_assets_module():
    """scripts/make_final_assets.py as a module (for its house short names and figure heading)."""
    spec = importlib.util.spec_from_file_location("make_final_assets", Path(__file__).with_name("make_final_assets.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        print(f"skipping: {path} not found")
    except json.JSONDecodeError:
        print(f"skipping: {path} is not valid JSON (still being written?)")
    return None


def style() -> None:
    viz.apply_style()
    plt.rcParams.update(SLIDE_STYLE)


def confusion_figure(summary: dict, assets, out: Path) -> Path:
    """The two matrices of confusion.pdf at the width of the slide's figure column (about 3.8 in)."""
    c = summary["figures"]["confusion"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.85, 2.3))
    viz.confusion(a1, c["brand"], [assets.SHORT.get(b, b) for b in c["brand_classes"]], "House (row-normalised %)")
    viz.confusion(a2, c["season_chronological"], c["season_order"], "Season (chronological)")
    for ax in (a1, a2):
        for t in ax.texts:  # cell values (viz.confusion sets 6.5 pt)
            t.set_fontsize(7)
        ax.tick_params(labelsize=7)
        ax.title.set_fontsize(8)
    a2.set_ylabel("")
    assets.heading(fig, c["label"])
    fig.tight_layout(w_pad=0.6)
    return viz.save(fig, "confusion_slides", out)


def robustness_figure(results: dict, reference: dict, out: Path) -> Path:
    """House and season accuracy vs severity (0 = clean), one panel per corruption: robustness.plot's layout
    without the price row and the image-only model, as wide as the slide's text."""
    runs = [r for r in ROBUSTNESS_RUNS if r in results["runs"]]
    if not runs:
        raise FigureError(f"robustness results have none of {', '.join(ROBUSTNESS_RUNS)}")
    kinds = [k for k in results["runs"][runs[0]] if k != "clean"]
    for run in runs:  # the file is written condition by condition: draw only complete runs
        r = results["runs"][run]
        if "0" not in r.get("clean", {}) or any(sorted(r.get(k, {}), key=int) != ["1", "2", "3"] for k in kinds):
            raise FigureError(f"robustness results of {run} are incomplete")
    fig, axes = plt.subplots(len(ROBUSTNESS_METRICS), len(kinds), figsize=(5.5, 2.2), sharex=True, sharey="row",
                             squeeze=False)
    for i, (metric, ylabel, ref_key) in enumerate(ROBUSTNESS_METRICS):
        for j, kind in enumerate(kinds):
            ax = axes[i][j]
            if ref_key in reference:
                ax.axhline(100 * reference[ref_key]["accuracy"], color=STONE, linestyle="--", linewidth=0.8,
                           label="no image (category only)")
            for run in runs:
                label, color, marker = ROBUSTNESS_RUNS[run]
                r = results["runs"][run]
                y = [r["clean"]["0"][metric]] + [r[kind][s][metric] for s in sorted(r[kind], key=int)]
                ax.plot(range(len(y)), 100 * np.asarray(y), color=color, marker=marker, markersize=3.5,
                        linewidth=1.3, label=label)
            ax.set_xticks(range(4), ["0", "1", "2", "3"])
            if i == 0:
                ax.set_title("JPEG" if kind == "jpeg" else kind.capitalize(), loc="left")
            if i == len(ROBUSTNESS_METRICS) - 1:
                ax.set_xlabel("severity")
        axes[i][0].set_ylabel(ylabel)
    fig.supylabel("accuracy (%)", fontsize=plt.rcParams["axes.labelsize"], color=viz.INK2, x=0.005)
    fig.tight_layout(rect=(0.025, 0, 1, 1 - 0.24 / fig.get_figheight()), h_pad=0.5, w_pad=0.3)
    handles, labels = axes[0][0].get_legend_handles_labels()
    order = sorted(range(len(labels)), key=lambda k: labels[k].startswith("no image"))  # models first
    fig.legend([handles[k] for k in order], [labels[k] for k in order], loc="upper center", ncol=len(labels),
               bbox_to_anchor=(0.5, 1.0))
    return viz.save(fig, "robustness_slides", out)


def runs_of(mask: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    """[start, stop) of the runs of True in a 1-d mask that are at least min_len long."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(np.int16), [0]])))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2]) if b - a >= min_len]


def explain_cells(img: np.ndarray, n: int) -> list[dict[str, tuple[int, int, int, int]]]:
    """Pixel boxes (left, top, right, bottom) of the photo and the two maps of each example in
    explain_compare_images.png, in the script's order (example i: row i % rows, block i // rows). A map cell
    is grey everywhere (the photo is shown in mid-grey tones under the map), so the map columns are the
    columns that are mostly non-white; the photo column sits one cell pitch left of the frozen map."""
    nonwhite = np.abs(img.astype(np.int16) - 255).sum(2) > 12
    cols = runs_of(nonwhite.mean(0) > 0.5, 100)
    if len(cols) % 2 or not cols:
        raise FigureError(f"explain_compare_images.png: found {len(cols)} map columns, expected two per block")
    rows = runs_of(nonwhite[:, (cols[0][0] + cols[0][1]) // 2], 100)
    if len(cols) // 2 * len(rows) < n:
        raise FigureError(f"explain_compare_images.png has {len(cols) // 2 * len(rows)} cells for {n} examples")
    cells = []
    for i in range(n):
        (fx0, fx1), (tx0, tx1) = cols[2 * (i // len(rows))], cols[2 * (i // len(rows)) + 1]
        y0, y1 = rows[i % len(rows)]
        px0 = fx0 - (tx0 - fx0)
        cells.append({"photo": (px0, y0, px0 + fx1 - fx0, y1), "frozen": (fx0, y0, fx1, y1),
                      "tuned": (tx0, y0, tx1, y1)})
    return cells


def label_is_wrong(img: np.ndarray, box: tuple[int, int, int, int]) -> bool:
    """Whether the label under a cell is drawn in the wrong-prediction orange (else it is ink)."""
    x0, _, x1, y1 = box
    strip = img[y1 + 2:y1 + 50, x0:x1].astype(np.int16)
    return bool((np.abs(strip - np.array(WRONG_RGB)).sum(-1) < 60).sum() >= 10)


def photo_half_width(img: np.ndarray, boxes: list[tuple[int, int, int, int]], margin: float = 0.06) -> int:
    """Half-width (pixels) of a centred crop that keeps the person in every photo: the photos only show the
    garment in colour, and their sides are white backdrop, so the slide gives that width to the maps instead."""
    half = 0
    for x0, y0, x1, y1 in boxes:
        person = np.flatnonzero((np.abs(img[y0:y1, x0:x1].astype(np.int16) - 255).sum(2) > 40).mean(0) > 0.003)
        centre = (x1 - x0) / 2
        if len(person):
            half = max(half, int(np.ceil(max(centre - person.min(), person.max() + 1 - centre))))
    size = boxes[0][2] - boxes[0][0]
    return min(size // 2, max(half + int(margin * size), int(0.375 * size)))  # at least 3/4 of a map: room for labels


def fit_labels(fig, labels: list, clearance_pt: float = 3.5) -> None:
    """Shrink any label wider than its cell plus the gap to the next cell, less clearance_pt, so neighbouring
    labels never touch (only long names such as Undercover shrink, and only slightly)."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    px = fig.dpi / 72
    for text, ax, gap in labels:
        room = ax.get_window_extent(renderer).width + gap - clearance_pt * px
        width = text.get_window_extent(renderer).width
        if width > room:
            text.set_fontsize(text.get_fontsize() * room / width)


def explain_figure(png: Path, frozen: dict, tuned: dict, assets, out: Path, rows: int = 3) -> Path:
    source = Image.open(png).convert("RGB")
    img = np.asarray(source)
    ex_f, ex_t = frozen["examples"], {e["image_id"]: e for e in tuned["examples"]}
    if [e["image_id"] for e in ex_f] != [e["image_id"] for e in tuned["examples"]]:
        raise FigureError("the two explain JSONs explain different photos")
    cells = explain_cells(img, len(ex_f))
    for e, c in zip(ex_f, cells):  # the PNG must show these predictions (else rerun scripts/explain_compare.py)
        for key, ok in (("frozen", e["correct"]), ("tuned", ex_t[e["image_id"]]["correct"])):
            if label_is_wrong(img, c[key]) == bool(ok):
                raise FigureError(f"{png.name} does not match the explain JSONs ({e['image_id']}, {key}): "
                                 "rerun scripts/explain_compare.py")
    half = photo_half_width(img, [c["photo"] for c in cells])
    for c in cells:
        x0, y0, x1, y1 = c["photo"]
        mid = (x0 + x1) // 2
        c["photo"] = (mid - half, y0, mid + half, y1)
    size = cells[0]["frozen"][2] - cells[0]["frozen"][0]
    blocks = -(-len(ex_f) // rows)
    ratios = sum(([2 * half / size, 1, 1, 0.16] for _ in range(blocks)), [])[:-1]
    # Grid about 1.8 in tall, so the slide keeps room for its text below; the height makes each row exactly one
    # map tall (gridspec spacing is a fraction of the mean column width / row height), with room for the labels.
    width, wspace, hspace, top, bottom = 4.95, 0.06, 0.3, 0.12, 0.1
    cell = len(ratios) * width / (len(ratios) + wspace * (len(ratios) - 1)) / sum(ratios)
    height = cell * (rows + hspace * (rows - 1)) + top + bottom
    fig, axes = plt.subplots(rows, len(ratios), figsize=(width, height), squeeze=False,
                             gridspec_kw={"width_ratios": ratios, "wspace": wspace, "hspace": hspace, "left": 0,
                                          "right": 1, "bottom": bottom / height, "top": 1 - top / height})
    for ax in axes.ravel():
        ax.axis("off")
    short, labels = assets.SHORT, []
    gap = wspace * width / (len(ratios) + wspace * (len(ratios) - 1)) * fig.dpi  # pixels between two cells
    for i, (e, c) in enumerate(zip(ex_f, cells)):
        r, c0 = i // blocks, 4 * (i % blocks)
        t = ex_t[e["image_id"]]
        for k, (key, house, ok) in enumerate((("photo", e["true"], True), ("frozen", e["pred"], e["correct"]),
                                              ("tuned", t["pred"], t["correct"]))):
            ax = axes[r][c0 + k]
            ax.imshow(source.crop(c[key]))
            labels.append((ax.text(0.5, -0.04, short.get(house, house), transform=ax.transAxes, ha="center",
                                   va="top", fontsize=5.7, color=viz.INK if ok else viz.SERIES[1]), ax, gap))
    for b in range(blocks):
        for k, title in enumerate(("photo", "frozen", "fine-tuned")):
            axes[0][4 * b + k].set_title(title, fontsize=5.9, color=viz.INK2, pad=2.5)
    fit_labels(fig, labels)
    return viz.save(fig, "explain_compare_slides_images", out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=FIGURES)
    args = parser.parse_args()
    if args.out_dir.resolve() == FIGURES.resolve():
        print("writing *_slides figures next to the report's (which are left as they are)")
    assets = load_assets_module()
    style()
    failed = []

    def build(name: str, make) -> None:
        try:
            print("wrote", make())
        except FigureError as e:  # leave that figure as it is and still build the others
            failed.append(name)
            print(f"not written: {name}: {e}")

    summary = read_json(RESULTS / "final_summary.json")
    if summary and (summary.get("figures") or {}).get("confusion"):
        build("confusion_slides", lambda: confusion_figure(summary, assets, args.out_dir))
    rob = read_json(RESULTS / "robustness_final.json")
    if rob:
        ref = read_json(RESULTS / "reference_points.json") or {}
        if ref.get("manifest_fingerprint") != rob.get("manifest_fingerprint"):
            print("reference_points.json is for another manifest: no reference line")
            ref = {}
        build("robustness_slides", lambda: robustness_figure(rob, ref, args.out_dir))
    png = FIGURES / "explain_compare_images.png"
    frozen = read_json(RESULTS / "explain_heads_clip_vitb16.json")
    tuned = read_json(RESULTS / "explain_clip_vitb16_strong_category_on_heads_clip_vitb16.json")
    if not png.exists():
        print(f"skipping: {png} not found (scripts/explain_compare.py writes it)")
    elif frozen and tuned:
        build("explain_compare_slides_images", lambda: explain_figure(png, frozen, tuned, assets, args.out_dir))
    if failed:
        raise SystemExit(f"failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
