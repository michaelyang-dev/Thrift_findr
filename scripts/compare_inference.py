"""Compare inference options offline from scripts/export_conditions.py outputs (CPU, seconds).

python scripts/compare_inference.py RUN [RUN ...] [--name NAME]

On the test split, for each photo condition (clean = catalog photo, garment_only = the stand-in for a real photo of a
garment alone): brand / season accuracy and price-head MdAPE of
  single      the first run, the photo only
  +mirror     the photo and its mirror image averaged
  ensemble    all runs averaged (with the mirror if it helped on val)
  +offsets    per-brand additive offsets on the log-probabilities fitted on VAL of the same condition (ensemble_eval)
Temperatures are fitted per run on val clean photos (as the app's). Per-option choices are made on val only.
Writes outputs/results/fashiongen/improve/compare_<name>.json, including the chosen brand offsets per condition.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ensemble_eval import fit_offsets  # noqa: E402
from export_conditions import OUT as COND_DIR  # noqa: E402

from thriftfindr import analysis, paths  # noqa: E402
from thriftfindr.data import manifest  # noqa: E402

TASKS = ("brand", "season")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--name")
    ap.add_argument("--dir", type=Path, default=COND_DIR, help="where the export_conditions npz files are")
    args = ap.parse_args()
    df = manifest.load("fashiongen").set_index("image_id")
    data = [dict(np.load(args.dir / f"{r}.npz")) for r in args.runs]
    classes = json.loads(str(data[0]["meta"]))["classes"]
    conds = sorted({k.split("_plain_")[0].split("_", 1)[1] for k in data[0] if "_plain_" in k})
    y, price = {}, {}
    for s in ("val", "test"):
        ids = data[0][f"{s}_image_id"]
        y[s] = {t: df.loc[ids, t].map({c: i for i, c in enumerate(classes[t])}).to_numpy() for t in TASKS}
        price[s] = df.loc[ids, "price"].to_numpy(float)
    # temperature per run and task, fitted on val clean photos
    T = [{t: analysis.fit_temperature(d[f"val_clean_plain_{t}"], y["val"][t]) for t in TASKS} for d in data]

    def probs(s, cond, members, mirror):
        """Mean over member runs (indices into data) of temperature-scaled probabilities, with the mirror image
        averaged in when mirror; price: mean log price."""
        out = {}
        for t in TASKS:
            acc = 0
            for j in members:
                p = analysis.temperature_scale(data[j][f"{s}_{cond}_plain_{t}"], T[j][t])
                if mirror:
                    p = (p + analysis.temperature_scale(data[j][f"{s}_{cond}_mirror_{t}"], T[j][t])) / 2
                acc = acc + p
            out[t] = acc / len(members)
        views = ("plain", "mirror") if mirror else ("plain",)
        out["price"] = np.exp(np.mean([data[j][f"{s}_{cond}_{v}_price"] for j in members for v in views], axis=0))
        return out

    def score(s, p, offsets=None):
        r = {}
        for t in TASKS:
            lg = np.log(np.clip(p[t], 1e-12, None)) + (offsets if (t == "brand" and offsets is not None) else 0)
            r[f"{t}_acc"] = float((lg.argmax(1) == y[s][t]).mean() * 100)
        r["price_head_mdape"] = float(np.median(np.abs(p["price"] - price[s]) / price[s]) * 100)
        return r

    res = {"runs": args.runs, "temperatures": T}
    for cond in conds:
        rc = {}
        rc["single"] = score("test", probs("test", cond, [0], False))
        mir_val = score("val", probs("val", cond, [0], True))["brand_acc"] > score(
            "val", probs("val", cond, [0], False))["brand_acc"]
        rc["+mirror"] = score("test", probs("test", cond, [0], True))
        rc["mirror_helps_on_val"] = bool(mir_val)
        ens_t = probs("test", cond, list(range(len(data))), mir_val)
        ens_v = probs("val", cond, list(range(len(data))), mir_val)
        if len(data) > 1:
            rc["ensemble"] = score("test", ens_t)
        off, _ = fit_offsets(np.log(np.clip(ens_v["brand"], 1e-12, None)), y["val"]["brand"], "accuracy")
        rc["+offsets"] = score("test", ens_t, off)
        rc["offsets"] = dict(zip(classes["brand"], np.round(off, 3).tolist()))
        res[cond] = rc
        print(cond, json.dumps({k: v for k, v in rc.items() if k != "offsets"}))
    name = args.name or "_".join(args.runs)
    dest = paths.RESULTS_DIR / "fashiongen" / "improve" / f"compare_{name}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(res, indent=1))
    print("wrote", dest)


if __name__ == "__main__":
    main()
