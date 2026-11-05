"""Add a model outside the report's three to the occlusion results, e.g. the model trained on garment-only photos.

python scripts/eval_occlusion_run.py CHECKPOINT [--num-workers 3]

Runs scripts/eval_occlusion.py on the report's checkpoints plus CHECKPOINT into the usual
outputs/results/fashiongen/occlusion.json (the report's runs are already complete and are skipped; their
figure, table and marker stay as they are, since they only show the report's runs), then writes
outputs/results/fashiongen/occlusion_<run>.done once CHECKPOINT has every condition on the full test split:
the queue's done marker for this job.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_occlusion  # noqa: E402

from thriftfindr import occlusion, paths  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--num-workers", default="3")
    args = parser.parse_args()
    report = [str(p) for p in eval_occlusion.default_checkpoints("fashiongen")]
    eval_occlusion.main(["--checkpoints", *report, str(args.checkpoint), "--num-workers", args.num_workers])
    results = json.loads((paths.RESULTS_DIR / "fashiongen" / "occlusion.json").read_text())
    entry = results["runs"].get(args.checkpoint.stem, {})
    missing = [c for c in occlusion.CONDITIONS if c not in set(entry.get("conditions", {}))]
    if missing or not results.get("full_test"):
        raise SystemExit(f"{args.checkpoint.stem}: incomplete ({', '.join(missing) or 'not the full test split'})")
    done = paths.RESULTS_DIR / "fashiongen" / f"occlusion_{args.checkpoint.stem}.done"
    done.write_text(json.dumps({"run": args.checkpoint.stem, "checkpoint": entry["checkpoint"]}, indent=2) + "\n")
    print("wrote", done)


if __name__ == "__main__":
    main()
