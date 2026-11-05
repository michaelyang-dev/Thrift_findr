"""Test results by pose, from the exported scores alone (thriftfindr.occlusion.pose_analysis). CPU, seconds.

python scripts/pose_analysis.py

The pose is the suffix of the image id: 1, 2, 3 the front, side and back crops of the garment on a fashion model; 4 the
full-body outfit shot of a product with four photos (reused for every product of the look; another garment can cover
the catalogued one); on products with five or six photos the outfit shot is the last one and the others are extra
crops or close-ups ("view" separates the two). For every run of every model family (thriftfindr.analysis.FAMILIES:
frozen_image, frozen_category, finetuned_image, finetuned_category) whose test scores are exported
(outputs/scores/<dataset>/<run>.npz): brand and season accuracy and the price's MdAPE per pose (1, 2, 3, 4, 5+) and
per view, with the number of photos; per family the mean and std over seeds, group-bootstrap intervals and the outfit
shot minus front crop gap. Every run's overall accuracy is checked against its own result JSON.

Writes outputs/results/<dataset>/pose_analysis.json and reports/final/tables/pose.tex, the table by view (front,
side, back, outfit, extra: the breakdown the report's Pose* numbers and the outfit-minus-front gap use).
"""

import argparse
from pathlib import Path

from thriftfindr import analysis, occlusion, paths
from thriftfindr.data import manifest, registry

TABLE = paths.REPO_ROOT / "reports" / "final" / "tables" / "pose.tex"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="fashiongen")
    parser.add_argument("--out", type=Path, help="default outputs/results/<dataset>/pose_analysis.json")
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--n-boot", type=int, default=2000)
    return parser.parse_args(argv)


def json_check(result: dict, families: dict) -> dict:
    """Per run: overall brand / season accuracy from the exported scores minus the run's own result JSON (points)."""
    out = {}
    for runs in families.values():
        for run_name, saved in runs.items():
            mine = result["runs"].get(run_name, {}).get("all")
            if mine is None:
                continue
            out[run_name] = {f"{t}_acc_diff": round(mine[f"{t}_acc"] - 100 * saved["test"][t]["accuracy"], 4)
                             for t in ("brand", "season") if f"{t}_acc" in mine and t in saved.get("test", {})}
    return out


def main(argv=None) -> dict:
    args = parse_args(argv)
    out = args.out or paths.RESULTS_DIR / args.dataset / "pose_analysis.json"
    spec = registry.get(args.dataset)
    df = manifest.load(args.dataset)
    families = analysis.discover(paths.RESULTS_DIR / args.dataset)
    labels = {f: label for f, (label, _) in analysis.FAMILIES.items()}
    result = occlusion.pose_analysis(df, families, analysis.load_scores, labels, args.dataset, args.n_boot)
    result["manifest_fingerprint"] = manifest.fingerprint(df, (*spec.tasks, *spec.inputs, *spec.regress))
    result["check_vs_result_json"] = json_check(result, families)
    bad = {r: c for r, c in result["check_vs_result_json"].items() if any(abs(v) > 0.05 for v in c.values())}
    if bad:
        raise SystemExit(f"exported scores disagree with the runs' result JSONs: {bad}")
    occlusion.write_json(out, result)
    print(f"wrote {out}")
    if result["families"]:
        args.table.parent.mkdir(parents=True, exist_ok=True)
        args.table.write_text(occlusion.pose_table(result, by="view"))
        print(f"wrote {args.table}")
    if result["missing_scores"]:
        print(f"no exported scores yet: {', '.join(result['missing_scores'])}")
    print("photos per pose: " + ", ".join(f"{k} {v:,}" for k, v in result["n_images"]["pose"].items()))
    print("photos per view: " + ", ".join(f"{k} {v:,}" for k, v in result["n_images"]["view"].items()))
    for family, fam in result["families"].items():
        print(f"{fam['label']} ({fam['n_seeds']} seed{'s' * (fam['n_seeds'] > 1)}):")
        for metric, name in (("brand_acc", "brand"), ("season_acc", "season"), ("price_mdape", "MdAPE")):
            cells = [f"{v} {fam['view'][v][metric]['mean']:5.1f}" for v in occlusion.VIEWS
                     if metric in fam["view"].get(v, {})]
            if metric in fam["all"]:
                print(f"  {name:6s} " + "  ".join(cells) + f"  all {fam['all'][metric]['mean']:5.1f}")
        d = fam.get("outfit_minus_front", {}).get("brand_acc")
        if d:
            print(f"  outfit shot minus front crop, brand: {d['diff']:+.1f} points "
                  f"[{d['ci95'][0]:+.1f}, {d['ci95'][1]:+.1f}]")
    return result


if __name__ == "__main__":
    main()
