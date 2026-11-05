import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from thriftfindr import occlusion


def _load_script():
    path = Path(__file__).parents[1] / "scripts" / "compare_occlusion_runs.py"
    spec = importlib.util.spec_from_file_location("compare_occlusion_runs", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


CLASSES = {"brand": ["A", "B"], "season": ["SS2016", "FW2016"]}


def _world():
    # 8 photos of 4 products; true brand A,A,B,B,A,A,B,B and season SS everywhere.
    rows = pd.DataFrame({"image_id": [f"{i // 2}_{i % 2 + 1}" for i in range(8)], "group_id": [i // 2 for i in range(8)],
                         "brand": list("AABBAABB"), "season": ["SS2016"] * 8, "price": [100.0] * 8})

    def entry(brand_pred, season_pred, price_pred):
        preds = {"brand_pred": brand_pred, "season_pred": season_pred, "price_pred": price_pred}
        return {"label": "x", "checkpoint": {"sha1": "0"}, "classes": CLASSES,
                "conditions": {"garment_only": {"predictions": preds}, "clean": {"predictions": preds}}}

    results = {"image_ids_sha1": occlusion.ids_sha1(rows), "full_test": True, "runs": {
        # run: brand right on all 8, season right on 4; reference: brand right on 4 (the A photos), season on 8
        "run": entry([0, 0, 1, 1, 0, 0, 1, 1], [0, 0, 0, 0, 1, 1, 1, 1], [100.0] * 4 + [150.0] * 4),
        "reference": entry([0] * 8, [0] * 8, [120.0] * 8)}}
    return rows, results


def test_paired_difference_per_condition_and_task():
    script = _load_script()
    rows, results = _world()
    out = script.compare(results, rows, "run", "reference", ["garment_only", "clean"], n_boot=500)
    b = out["conditions"]["garment_only"]["brand"]
    assert (b["run_accuracy"], b["reference_accuracy"], b["difference"]) == (1.0, 0.5, 0.5)
    lo, hi = b["difference_ci95"]
    assert 0 <= lo <= 0.5 <= hi <= 1  # groups resampled: the B products are where the two runs differ
    s = out["conditions"]["clean"]["season"]
    assert s["difference"] == -0.5 and s["difference_ci95"][1] <= 0
    price = out["conditions"]["garment_only"]["price"]
    assert price["run_mdape_pct"] == pytest.approx(25.0) and price["reference_mdape_pct"] == pytest.approx(20.0)
    assert (out["n"], out["n_groups"]) == (8, 4)


def test_refuses_other_photos_missing_runs_and_conditions():
    script = _load_script()
    rows, results = _world()
    with pytest.raises(SystemExit, match="other test photos"):
        script.compare(results, rows.iloc[::-1].reset_index(drop=True), "run", "reference", ["clean"])
    with pytest.raises(SystemExit, match="not in the occlusion results"):
        script.compare(results, rows, "run", "nobody", ["clean"])
    del results["runs"]["reference"]["conditions"]["clean"]
    with pytest.raises(SystemExit, match="condition clean not evaluated"):
        script.compare(results, rows, "run", "reference", ["clean"])
    results["runs"]["reference"]["classes"] = {"brand": ["A", "B", "C"]}
    with pytest.raises(SystemExit, match="different classes"):
        script.compare(results, rows, "run", "reference", ["garment_only"])
