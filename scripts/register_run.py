"""Make one exported fine-tuned run servable by the app WITHOUT rewriting the team's shared result files.

python scripts/register_run.py RUN [RUN ...]

scripts/price_retrieval.py and scripts/make_final_assets.py rebuild price_retrieval.json and final_summary.json (and
the report's figures) from whatever scores are exported locally, which would drop the entries of runs exported on
another machine. This script computes the same per-run settings with the same functions and ADDS them under the
run's name, leaving every other entry as it is:
  - price_retrieval.json["runs"][RUN]: price_retrieval.evaluate_run (embedding, k, fusion weight, calibrated range);
  - final_summary.json["calibration"][RUN]: temperature per class task, fitted on val (analysis.fit_temperature);
  - label_conditioning_<RUN>.json: scripts/label_conditioning.py (brand-conditioned pricing).
Prints the run's test metrics from its exported scores (brand / season accuracy, fused price MdAPE).
"""

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import price_retrieval as pr  # noqa: E402

from thriftfindr import analysis, paths, price  # noqa: E402
from thriftfindr.data import manifest  # noqa: E402

RESULTS = paths.RESULTS_DIR / "fashiongen"


def _merge(path: Path, keys: tuple[str, ...], value) -> None:
    """Set data[keys...] = value in a JSON file, keeping its indentation (so its diff shows only the new entry)."""
    text = path.read_text() if path.exists() else "{}"
    m = re.match(r"\{\n( +)", text)
    indent = len(m.group(1)) if m else 2
    data = json.loads(text)
    node = data
    for k in keys[:-1]:
        node = node.setdefault(k, {})
    node[keys[-1]] = value
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(data, indent=indent))
    tmp.replace(path)


def register(run: str) -> dict:
    d, fingerprint = pr.load_data()
    entry, test, _ = pr.evaluate_run(run, run, d)
    _merge(RESULTS / "price_retrieval.json", ("runs", run), entry)

    df = manifest.load("fashiongen").set_index("image_id")
    temps, acc = {}, {}
    with np.load(price.scores_file(run)) as s:
        for task in ("brand", "season"):
            classes = sorted(df[task].dropna().unique())
            y = {sp: df.loc[s[f"{sp}_image_id"], task].map({c: i for i, c in enumerate(classes)}).to_numpy()
                 for sp in ("val", "test")}
            temps[task] = analysis.fit_temperature(s[f"val_{task}_prob"], y["val"])
            acc[task] = float((s[f"test_{task}_prob"].argmax(1) == y["test"]).mean())
    _merge(RESULTS / "final_summary.json", ("calibration", run), temps)
    subprocess.run([sys.executable, str(Path(__file__).parent / "label_conditioning.py"), "--run", run], check=True,
                   stdout=subprocess.DEVNULL)
    lc = json.loads((RESULTS / f"label_conditioning_{run}.json").read_text())["price"]
    out = {"run": run, "manifest_fingerprint": fingerprint, "test_brand_acc": acc["brand"],
           "test_season_acc": acc["season"], "temperatures": temps,
           "price_test_mdape": {"head": entry["head"]["test"]["mdape_pct"],
                                "knn_same_category": entry["knn_same_category"]["test"]["mdape_pct"],
                                "fusion": entry["fusion"]["test"]["mdape_pct"],
                                "fusion_with_label_brand": lc["same_category_and_brand"]["test_mdape"]},
           "price_settings": {"embedding": entry["embedding"], "k": entry["knn_same_category"]["k"],
                              "weight": entry["fusion"]["weight"]}}
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    for r in sys.argv[1:] or ["clip_vitb16_strong_category"]:
        register(r)
