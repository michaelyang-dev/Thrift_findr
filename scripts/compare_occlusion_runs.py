"""Paired comparison of two runs of the occlusion study on the same test photos, condition by condition.

python scripts/compare_occlusion_runs.py RUN REFERENCE [--conditions garment_only clean] [--out PATH]

Reads the per-image predictions that scripts/eval_occlusion.py saved in outputs/results/<dataset>/occlusion.json
and writes, per condition and class task, both runs' accuracy and RUN minus REFERENCE with a 95% interval that
resamples whole product groups (both runs scored on the same resampled photos, as for the change from the clean
photo), and both runs' price MdAPE, to outputs/results/<dataset>/occlusion_compare_<RUN>__<REFERENCE>.json.
Made for the model trained on garment-only photos against the model trained on full photos: both shown the
same garment-only photos. The price difference (MdAPE points) gets a paired interval from the same resampled
groups. With --table PATH it also writes the report's LaTeX table of the two runs on the garment-only and the
full test photos (python scripts/compare_occlusion_runs.py clip_vitb16_strong_garmentonly_category
clip_vitb16_strong_category --table reports/final/tables/garment_only.tex).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from thriftfindr import evaluation, occlusion, paths


def correctness(entry: dict, condition: str, rows: pd.DataFrame) -> dict[str, np.ndarray]:
    """{task: per-image 0/1} of a run under one condition (its saved predictions, in rows' order)."""
    p = entry["conditions"][condition]["predictions"]
    return {t: (np.asarray(p[f"{t}_pred"]) == rows[t].map({c: i for i, c in enumerate(names)}).to_numpy())
            .astype(float) for t, names in entry["classes"].items()}


def paired_mdape_ci(ape_a: np.ndarray, ape_b: np.ndarray, groups: np.ndarray, n_boot: int = 2000,
                    seed: int = 0) -> list[float]:
    """95% interval of MdAPE(a) - MdAPE(b) (points) over bootstrap resamples of whole groups, both runs scored on the
    same resampled photos (the resampling of price_retrieval.mdape_difference)."""
    _, inv = np.unique(np.asarray(groups), return_inverse=True)
    n_groups = inv.max() + 1
    rng = np.random.default_rng(seed)
    copies = np.stack([np.bincount(rng.integers(0, n_groups, n_groups), minlength=n_groups)
                       for _ in range(n_boot)])[:, inv]

    def mdape(ape):  # the median of each resample, from the copies of every photo (two middle order statistics)
        order = np.argsort(ape)
        v, c = ape[order], np.cumsum(copies[:, order], axis=1)
        n = c[:, -1:]
        lo, hi = (c < (n + 1) // 2).sum(1), (c < n // 2 + 1).sum(1)
        return 100 * (v[lo] + v[hi]) / 2

    d = mdape(ape_a) - mdape(ape_b)
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def compare(results: dict, rows: pd.DataFrame, run: str, reference: str, conditions, n_boot: int = 2000) -> dict:
    runs = results["runs"]
    for r in (run, reference):
        if r not in runs:
            raise SystemExit(f"{r} is not in the occlusion results (runs: {', '.join(runs)})")
    a, b = runs[run], runs[reference]
    if a["classes"] != b["classes"]:
        raise SystemExit(f"{run} and {reference} predict different classes")
    if occlusion.ids_sha1(rows) != results["image_ids_sha1"]:
        raise SystemExit("the occlusion results were computed on other test photos than the manifest's test split")
    groups = rows.group_id.to_numpy()
    price_true = pd.to_numeric(rows["price"], errors="coerce").to_numpy(dtype=float) if "price" in rows else None
    out = {"run": run, "reference": reference, "labels": {run: a.get("label"), reference: b.get("label")},
           "checkpoints": {run: a["checkpoint"], reference: b["checkpoint"]}, "n": int(len(rows)),
           "n_groups": int(len(np.unique(groups))), "n_boot": n_boot, "conditions": {}}
    for cond in conditions:
        missing = [r for r, e in ((run, a), (reference, b)) if cond not in e["conditions"]]
        if missing:
            raise SystemExit(f"{', '.join(missing)}: condition {cond} not evaluated")
        ca, cb = correctness(a, cond, rows), correctness(b, cond, rows)
        entry = {}
        for t in a["classes"]:
            d = ca[t] - cb[t]
            entry[t] = {"run_accuracy": float(ca[t].mean()), "reference_accuracy": float(cb[t].mean()),
                        "difference": float(d.mean()),
                        "difference_ci95": evaluation.group_bootstrap_ci(d, groups, n_boot)}
        if price_true is not None and all("price_pred" in e["conditions"][cond]["predictions"] for e in (a, b)):
            ok = np.isfinite(price_true) & (price_true > 0)
            ape = {}
            for who, e in (("run", a), ("reference", b)):
                pred = np.asarray(e["conditions"][cond]["predictions"]["price_pred"], dtype=float)
                entry.setdefault("price", {})[f"{who}_mdape_pct"] = \
                    occlusion._price_summary(price_true, pred)["price_mdape_pct"]
                ape[who] = np.abs(pred[ok] - price_true[ok]) / price_true[ok]
            entry["price"]["difference"] = entry["price"]["run_mdape_pct"] - entry["price"]["reference_mdape_pct"]
            entry["price"]["difference_ci95"] = paired_mdape_ci(ape["run"], ape["reference"], groups[ok], n_boot)
        out["conditions"][cond] = entry
    return out


def latex_table(out: dict) -> str:
    """The report's table: both runs on the garment-only and the full test photos (rows: test photos x metric;
    columns: full-photo training, garment-only training, paired difference with its interval)."""
    conds = [c for c in ("garment_only", "clean") if c in out["conditions"]]
    heads = {"garment_only": "Garment only", "clean": "Full photo"}
    metrics = (("brand", "House", 100, "accuracy"), ("season", "Season", 100, "accuracy"), ("price", "MdAPE", 1, "mdape_pct"))

    def signed(x: float) -> str:
        return "0.0" if round(x, 1) == 0 else f"${'+' if x > 0 else '-'}${abs(x):.1f}"

    rows = []
    for c in conds:
        e = out["conditions"][c]
        for i, (t, name, scale, key) in enumerate(metrics):
            lo, hi = e[t]["difference_ci95"]
            rows.append(f"{heads[c] if i == 0 else ''} & {name} & {scale * e[t]['reference_' + key]:.1f} & "
                        f"{scale * e[t]['run_' + key]:.1f} & {signed(scale * e[t]['difference'])} "
                        f"{{\\scriptsize[{signed(scale * lo)}, {signed(scale * hi)}]}} \\\\")
        rows[-1] += "\\midrule" if c != conds[-1] else ""
    return ("\\begin{table}[t]\\centering\\footnotesize\n"
            "\\caption{The same fine-tuning recipe trained on the full photos or on garment-only photos (the parser's "
            "garment on the white backdrop), both scored on the same test photos: house and season accuracy (\\%) and "
            "MdAPE (\\%, lower is better). Difference: garment-only minus full-photo training, with a 95\\% interval "
            f"that resamples whole product groups ({out['n']:,} photos, {out['n_groups']} groups). Seed 0 of each "
            "model.}\\label{tab:garment_only}\n"
            "\\setlength{\\tabcolsep}{3pt}\\begin{tabular}{@{}llccl@{}}\\toprule\n"
            "Test photo & & \\multicolumn{2}{c}{Trained on} & \\\\\\cmidrule(lr){3-4}\n"
            " & & full & garment only & Difference \\\\\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n")


def main(argv=None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("reference")
    parser.add_argument("--conditions", nargs="+", default=list(occlusion.CONDITIONS), choices=occlusion.CONDITIONS)
    parser.add_argument("--dataset", default="fashiongen")
    parser.add_argument("--results", type=Path, help="default outputs/results/<dataset>/occlusion.json")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--table", type=Path, help="also write the LaTeX table (garment_only and clean conditions)")
    args = parser.parse_args(argv)
    from thriftfindr.data import manifest

    src = args.results or paths.RESULTS_DIR / args.dataset / "occlusion.json"
    results = json.loads(src.read_text())
    if not results.get("full_test"):
        raise SystemExit(f"{src} holds a subset of the test split, not the full test split")
    rows = occlusion.subset(manifest.load(args.dataset), "test")
    out = compare(results, rows, args.run, args.reference, args.conditions, args.n_boot)
    path = args.out or paths.RESULTS_DIR / args.dataset / f"occlusion_compare_{args.run}__{args.reference}.json"
    occlusion.write_json(path, out)
    if args.table:
        args.table.write_text(latex_table(out))
        print("wrote", args.table)
    for cond, entry in out["conditions"].items():
        print(f"{cond:14s} " + "  ".join(
            f"{t} {100 * e['run_accuracy']:.1f} vs {100 * e['reference_accuracy']:.1f} "
            f"({100 * e['difference']:+.1f} [{100 * e['difference_ci95'][0]:+.1f}, {100 * e['difference_ci95'][1]:+.1f}])"
            for t, e in entry.items() if t != "price"))
    print("wrote", path)
    return path


if __name__ == "__main__":
    main()
    sys.exit(0)
