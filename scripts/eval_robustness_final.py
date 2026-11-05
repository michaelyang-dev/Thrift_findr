"""Robustness of the final models to phone-photo corruptions, on every task (brand, season, price).

python scripts/eval_robustness_final.py                      # the report's models whose checkpoints exist
python scripts/eval_robustness_final.py --checkpoints outputs/checkpoints/fashiongen/clip_vitb16_strong_category.pt
python scripts/eval_robustness_final.py --plot-only          # figure + table from the saved results only
python scripts/eval_robustness_final.py --limit 16 --report-dir /tmp/rob   # smoke test, own files only

Evaluates the test split clean and under every corruption x severity (data/transforms.py) and merges the results into
outputs/results/fashiongen/robustness_final.json: progress is saved after every condition, so an interrupted run
resumes. Saved conditions are reused only for the very same checkpoint file (path, size, modification time and SHA-1
are stored per run); a run whose checkpoint changed, e.g. was retrained under the same name, is recomputed from
scratch with a warning (--overwrite recomputes everything). After each run its clean condition is compared with the
run's own exported scores / results JSON, and the differences are printed.

Only a complete evaluation -- every report model whose checkpoint exists (RUN_LABELS in thriftfindr/robustness.py),
at least both fine-tuned ones, with all 19 conditions on the full test split and computed with the current
checkpoints -- writes reports/final/figures/robustness.{pdf,png}, reports/final/tables/robustness.tex and, last, the
completion marker outputs/results/fashiongen/robustness_final.complete (the queue's done marker: a small JSON with
the runs, their checkpoint identities, n_test and the conditions). Otherwise the script lists what is missing,
removes a stale marker and exits with status 2; with --report-dir (anywhere but reports/final) it still writes a
preview of the figure and table there.
--limit N evaluates a fixed random subset of N test images, a smoke test: its results go to
outputs/results/<dataset>/robustness_final_limit<N>.json (or --out), never into the report's results, and its
figure and table only to an explicit --report-dir outside reports/final.
"""

import argparse
import json
from pathlib import Path

from thriftfindr import paths, robustness, viz
from thriftfindr.data.transforms import CORRUPTIONS

FINAL_REPORT_DIR = paths.REPO_ROOT / "reports" / "final"
INCOMPLETE = 2  # exit status: results saved, but not (yet) the complete report evaluation


def summary(results: dict) -> str:
    lines = [f"n_test = {results['n_test']}"]
    for metric in ("brand_accuracy", "season_accuracy", "price_mdape_pct", "price_within_25pct"):
        scale = 1 if metric.endswith("mdape_pct") else 100
        lines.append(f"\n{metric} (corruptions: mean over severities 1-3)")
        lines.append(f"{'run':40s} {'clean':>6s} " + " ".join(f"{c:>11s}" for c in CORRUPTIONS) + f" {'mean':>6s}")
        for name, run in results["runs"].items():
            m = robustness.corruption_means(run, metric)
            lines.append(f"{name:40s} {scale * m['clean']:6.1f} "
                         + " ".join(f"{scale * m[c]:11.1f}" for c in CORRUPTIONS) + f" {scale * m['mean']:6.1f}")
    return "\n".join(lines)


def report_assets(results: dict, report_dir: Path, dataset: str) -> None:
    """The figure and table of the report's models that have results (written as they are: main() decides when)."""
    if not robustness.report_runs(results):
        print(f"none of the report's models ({', '.join(robustness.RUN_LABELS)}) has results: no figure or table")
        return
    ref_path = paths.RESULTS_DIR / dataset / "reference_points.json"
    ref = json.loads(ref_path.read_text()) if ref_path.exists() else {}
    if ref and ref.get("manifest_fingerprint") != results["manifest_fingerprint"]:
        print(f"{ref_path} is for another manifest: no reference line")
        ref = {}
    viz.apply_style()
    fig = robustness.plot(results, reference=robustness.reference_lines(ref))
    print("wrote", viz.save(fig, "robustness", report_dir / "figures"))
    table = report_dir / "tables" / "robustness.tex"
    table.parent.mkdir(parents=True, exist_ok=True)
    table.write_text(robustness.latex_table(results))
    print("wrote", table)


def inside(path: Path, root: Path) -> bool:
    path, root = Path(path).resolve(), Path(root).resolve()
    return path == root or root in path.parents


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="fashiongen")
    parser.add_argument("--checkpoints", nargs="*", type=Path, help="default: the report's models that exist")
    parser.add_argument("--limit", type=int, help="smoke test: a fixed random subset of this many test images")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true", help="recompute conditions that are already saved")
    parser.add_argument("--plot-only", action="store_true", help="only redraw the figure and table")
    parser.add_argument("--out", type=Path, help="results JSON (default outputs/results/<dataset>/robustness_final"
                                                 ".json; with --limit robustness_final_limit<N>.json)")
    parser.add_argument("--report-dir", type=Path, help="figures/ and tables/ go here (default reports/final; "
                                                        "with --limit: none unless given)")
    args = parser.parse_args()
    final_out = robustness.results_path(args.dataset)
    if args.limit is not None:
        out, report_dir = args.out or final_out.with_name(f"robustness_final_limit{args.limit}.json"), args.report_dir
        if out.resolve() == final_out.resolve():
            raise SystemExit(f"--limit: a smoke test never writes into the report's results {final_out}")
        if report_dir is not None and inside(report_dir, FINAL_REPORT_DIR):
            raise SystemExit(f"--limit: a smoke test never writes into {FINAL_REPORT_DIR}")
    else:
        out, report_dir = args.out or final_out, args.report_dir or FINAL_REPORT_DIR

    if args.plot_only:
        if not out.exists():
            raise SystemExit(f"{out} does not exist yet")
        results = json.loads(out.read_text())
    else:
        ckpts = args.checkpoints or [paths.CHECKPOINTS_DIR / args.dataset / f"{r}.pt" for r in robustness.RUN_LABELS]
        for c in ckpts:
            if not c.exists():
                print(f"skipping {c}: no such checkpoint (yet)")
        ckpts = [c for c in ckpts if c.exists()]
        if not ckpts:
            raise SystemExit("no checkpoint to evaluate")
        try:
            results = robustness.run(ckpts, out, args.dataset, args.limit, args.overwrite,
                                     batch_size=args.batch_size, num_workers=args.num_workers)
        except robustness.ResultsMismatch as e:  # `out` holds results for another manifest or test subset
            raise SystemExit(str(e))
        print("wrote", out)
    print(summary(results))

    fingerprint, n_test = robustness.manifest_key(args.dataset)
    problems = robustness.report_problems(results, fingerprint, n_test, paths.CHECKPOINTS_DIR / args.dataset)
    marker = robustness.marker_path(out)
    if not problems:
        if report_dir is not None:
            report_assets(results, report_dir, args.dataset)
        robustness.write_json(marker, robustness.completion_marker(results, out))  # last: certifies everything above
        print(f"complete ({', '.join(robustness.report_runs(results))}; {results['n_test']} test images): wrote "
              f"{marker}")
        return
    print("not the complete report evaluation (yet):\n  " + "\n  ".join(problems))
    if marker.exists():
        marker.unlink()
        print("removed the stale completion marker", marker)
    if report_dir is not None and not inside(report_dir, FINAL_REPORT_DIR):
        print(f"preview in {report_dir}:")
        report_assets(results, report_dir, args.dataset)
    else:
        print(f"no figure, table or completion marker written to {FINAL_REPORT_DIR} (they need the complete "
              "evaluation; pass --report-dir elsewhere for a preview)")
    if args.limit is None:
        raise SystemExit(INCOMPLETE)


if __name__ == "__main__":
    main()
