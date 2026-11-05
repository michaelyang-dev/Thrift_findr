"""Does the model look at the garment? Score the test photos with parts of them removed (thriftfindr.occlusion).

python scripts/eval_occlusion.py --num-workers 3        # the queue's job (GPU): every report run that has a checkpoint
python scripts/eval_occlusion.py --report-only          # figure and tables again from the saved results
python scripts/eval_occlusion.py --limit 6 --parsing <scratch>/test_parsing.npz --out <scratch>/occlusion.json \
    --report-dir <scratch>/report --checkpoints outputs/checkpoints/fashiongen/heads_clip_vitb16.pt   # smoke test

Evaluates every one of outputs/checkpoints/<dataset>/{heads_clip_vitb16, clip_vitb16_strong_category,
clip_vitb16_strong_noinputs_category}.pt that exists (or --checkpoints), with the category input as in training,
under every condition (clean, no_head, no_shoes_legs, garment_only, no_garment) built from the clothes parser's label
maps (scripts/parse_garments.py). Results go to outputs/results/<dataset>/occlusion.json, saved after every (run,
condition) with the per-image predictions and the checkpoint's identity (path, size, mtime, SHA-1), so an
interrupted evaluation resumes. Then the figure reports/final/figures/occlusion.{pdf,png}, the example photos
reports/final/figures/occlusion_examples_images.{pdf,png} (dataset images: not committed) and the table
reports/final/tables/occlusion.tex.

occlusion.complete (the queue's done marker) is written next to the results only when the full test split was
evaluated under every condition for every report run whose checkpoint exists (at least clip_vitb16_strong_category),
with the checkpoint files as they are now; otherwise a stale marker is removed. --limit N evaluates a fixed random N
test photos (those parse_garments.py --limit N parses) and needs --out, so a smoke test never touches the real
results; its report assets are written only with --report-dir, which must not be the report's own folder.
"""

import argparse
import json
import sys
import traceback
from pathlib import Path

import numpy as np

from thriftfindr import occlusion, paths

REPORT_DIR = paths.REPO_ROOT / "reports" / "final"
SHORT_BRANDS = {"Comme des Garcons": "CdG", "Helmut Lang": "Helmut Lang", "Issey Miyake": "Miyake",
                "Junya Watanabe": "Junya W.", "Maison Margiela": "Margiela", "Raf Simons": "Raf Simons",
                "Yohji Yamamoto": "Yohji Y."}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="fashiongen")
    parser.add_argument("--checkpoints", nargs="+", type=Path,
                        help="default: the report runs (occlusion.RUN_LABELS) whose checkpoints exist")
    parser.add_argument("--parsing", type=Path, help="label maps; default outputs/masks/<dataset>/test_parsing.npz")
    parser.add_argument("--out", type=Path, help="default outputs/results/<dataset>/occlusion.json")
    parser.add_argument("--report-dir", type=Path,
                        help=f"figures/ and tables/ go here (default {REPORT_DIR.relative_to(paths.REPO_ROOT)}; "
                             "with --limit only if given)")
    parser.add_argument("--limit", type=int, help="evaluate a fixed random subset of this many test photos")
    parser.add_argument("--conditions", nargs="+", default=list(occlusion.CONDITIONS), choices=occlusion.CONDITIONS)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--n-boot", type=int, default=2000, help="bootstrap resamples per interval")
    parser.add_argument("--examples", type=int, default=4, help="example photos in the examples figure")
    parser.add_argument("--overwrite", action="store_true",
                        help="replace saved results computed with other weights, masks or test photos")
    parser.add_argument("--report-only", action="store_true", help="no evaluation: assets from the saved results")
    return parser.parse_args(argv)


def checkpoint_dir(dataset: str) -> Path:
    return paths.CHECKPOINTS_DIR / dataset


def default_checkpoints(dataset: str) -> list[Path]:
    """The report runs' checkpoints that exist, in plotting order."""
    return [p for p in (checkpoint_dir(dataset) / f"{r}.pt" for r in occlusion.RUN_LABELS) if p.exists()]


def same_file(a: Path, b: Path) -> bool:
    return Path(a).resolve() == Path(b).resolve()


def update_marker(results: dict, out: Path, dataset: str) -> list[str]:
    """Write the completion marker if the results are complete (occlusion.completeness, checked against the
    checkpoint files as they are now), else remove a stale one; returns the problems (empty: complete)."""
    expected = {p.stem: p for p in default_checkpoints(dataset)}
    identities = {r: occlusion.file_identity(p) for r, p in expected.items()}
    problems = occlusion.completeness(results, list(expected), identities)
    marker = occlusion.marker_path(out)
    if problems:
        if marker.exists():
            marker.unlink()
            print(f"removed the stale marker {marker}")
    else:
        occlusion.write_json(marker, occlusion.completion_marker(results, out))
    return problems


def short_brand(name: str) -> str:
    return SHORT_BRANDS.get(name, name)


def example_entries(results: dict, df, rows, parsing: Path, n: int, dataset: str) -> tuple[str, list[dict]]:
    """The examples figure's rows (occlusion.examples_figure): photos fixed by a seed, never by the predictions,
    with the brand predicted under every condition by the main run (else the first report run)."""
    from PIL import Image

    store = occlusion.ParsingStore(parsing)
    keys = occlusion.breakdown_keys(rows, df)
    picks = occlusion.select_examples(rows, keys, store.ids(), n)
    runs = occlusion.report_runs(results) or list(results["runs"])
    shown = occlusion.MAIN_RUN if occlusion.MAIN_RUN in runs else runs[0]
    entry = results["runs"][shown]
    root = paths.dataset_dir(dataset)
    out = []
    for i in picks:
        r = rows.iloc[i]
        labels = store[r.image_id]
        img = Image.open(root / r.path).convert("RGB")
        images = {c: np.asarray(occlusion.apply_condition(img, labels, c, r.category)[0]) for c in occlusion.CONDITIONS}
        captions = {}
        for c in occlusion.CONDITIONS:
            pred = entry["conditions"].get(c, {}).get("predictions")
            if pred is not None:
                brand = entry["classes"]["brand"][pred["brand_pred"][i]]
                captions[c] = (short_brand(brand), brand == r.brand)
        out.append({"images": images, "roles": occlusion.role_image(labels, r.category), "captions": captions,
                    "label": f"{short_brand(r.brand)}\n{r.category.lower()}\n{keys['view'][i]} (pose "
                             f"{occlusion.pose_of(r.image_id)})"})
    store.close()
    return shown, out


def write_report(results: dict, out: Path, parsing: Path, report_dir: Path, dataset: str, n_examples: int) -> None:
    from thriftfindr import viz
    from thriftfindr.data import manifest

    viz.apply_style()
    points_path = paths.RESULTS_DIR / dataset / "reference_points.json"
    floors = occlusion.reference_floors(json.loads(points_path.read_text())) if points_path.exists() else None
    if occlusion.report_runs(results):
        fig = occlusion.plot(results, floors=floors)
        print(f"wrote {viz.save(fig, 'occlusion', report_dir / 'figures')}")
        table = report_dir / "tables" / "occlusion.tex"
        table.parent.mkdir(parents=True, exist_ok=True)
        table.write_text(occlusion.latex_table(results, floors=floors))
        print(f"wrote {table}")
    else:
        print("no report run has results yet: no figure or table")
    df = manifest.load(dataset)
    rows = occlusion.subset(df, "test", None if results["full_test"] else results["n_test"])
    if occlusion.ids_sha1(rows) != results["image_ids_sha1"]:
        raise ValueError(f"{out} was computed on other test photos than the manifest's now")
    if n_examples and results["runs"] and parsing.exists():
        shown, examples = example_entries(results, df, rows, parsing, n_examples, dataset)
        if examples:
            fig = occlusion.examples_figure(examples)
            print(f"wrote {viz.save(fig, 'occlusion_examples_images', report_dir / 'figures')} "
                  f"(predictions of {shown})")


def summary(results: dict) -> str:
    lines = []
    for r, entry in results["runs"].items():
        for c in occlusion.CONDITIONS:
            m = entry["conditions"].get(c, {}).get("metrics", {}).get("all")
            if m is None:
                continue
            price = m.get("price_mdape_pct")
            lines.append(f"  {r:38s} {c:14s} brand {100 * m['brand_accuracy']:5.1f}  season "
                         f"{100 * m['season_accuracy']:5.1f}" + ("" if price is None else f"  MdAPE {price:5.1f}"))
    return "\n".join(lines)


def main(argv=None) -> list[str]:
    args = parse_args(argv)
    default_out = paths.RESULTS_DIR / args.dataset / "occlusion.json"
    out = args.out or default_out
    parsing = args.parsing or occlusion.parsing_path(args.dataset, "test")
    if args.limit is not None and same_file(out, default_out):
        raise SystemExit("--limit evaluates a subset: pass --out too, so the real results are never touched")
    if args.limit is not None and args.report_dir is not None and same_file(args.report_dir, REPORT_DIR):
        raise SystemExit("--limit: pass a --report-dir other than the report's, or none")
    report_dir = args.report_dir or (None if args.limit is not None else REPORT_DIR)

    if args.report_only:
        results = json.loads(out.read_text())
    else:
        checkpoints = args.checkpoints or default_checkpoints(args.dataset)
        if not checkpoints:
            raise SystemExit(f"no checkpoint of {list(occlusion.RUN_LABELS)} in {checkpoint_dir(args.dataset)}")
        if not parsing.exists():
            raise SystemExit(f"no label maps at {parsing}: run scripts/parse_garments.py first")
        results = occlusion.run(checkpoints, out, parsing, args.dataset, args.limit, args.overwrite, args.conditions,
                                args.batch_size, args.num_workers, args.n_boot)
        print(f"wrote {out}")
    print(summary(results))
    for r, entry in results["runs"].items():
        if entry.get("clean_vs_exported"):
            print(f"  {r}: clean predictions agree with its exported scores on "
                  + ", ".join(f"{k.removesuffix('_agreement')} {100 * v:.1f}%"
                              for k, v in entry["clean_vs_exported"].items() if k.endswith("_agreement")))
    problems = update_marker(results, out, args.dataset)  # before the assets: they never decide the marker
    if problems:
        print(f"not complete, no marker: {'; '.join(problems)}")
    else:
        print(f"complete: wrote {occlusion.marker_path(out)}")
    if report_dir is not None:
        try:
            write_report(results, out, parsing, report_dir, args.dataset, args.examples)
        except Exception:  # the results are saved; the assets can be rebuilt on the CPU with --report-only
            traceback.print_exc()
            print("the report assets failed; fix and rerun with --report-only")
    return problems


if __name__ == "__main__":
    main()
    sys.exit(0)
