"""scripts/eval_runway.py without a model: the season subset, padding, the table and the resume logic of main(),
with brand_season_probs stubbed out and the manifests replaced by a tiny synthetic runway set."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image


def _load_script():
    path = Path(__file__).parents[1] / "scripts" / "eval_runway.py"
    spec = importlib.util.spec_from_file_location("eval_runway", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


er = _load_script()
BRANDS = ["A", "B", "P"]  # the checkpoint's houses; P (like Prada) has no runway photos
# (brand, era, season, year, photos): one show per row. The 1990s are two shows of house A only, like the real
# set's two-house 1990s.
SHOWS = [("A", "1990s", "SS", 1997, 1), ("A", "1990s", "AW", 1998, 1), ("A", "2000s", "SS", 2003, 1),
         ("B", "2000s", "AW", 2005, 5), ("A", "2010s", "SS", 2014, 2), ("B", "2010s", "AW", 2014, 2),
         ("B", "2010s", "SS", 2015, 1), ("A", "2010s", "AW", 2016, 1)]


def runway() -> pd.DataFrame:
    rows = []
    for brand, era, season, year, n in SHOWS:
        for i in range(n):
            rows.append({"image_id": f"{brand}{season}{year}_{i}", "path": f"images/{brand}{season}{year}_{i}.jpg",
                         "brand": brand, "era": era, "season": season, "year": year, "split": "test",
                         "group_id": f"{brand}|{season}|{year}|Womenswear"})
    return pd.DataFrame(rows)


def fashiongen() -> pd.DataFrame:
    # Catalog seasons FW2014, SS2014 and SS2015 (label_maps sorts them alphabetically, as the checkpoints do).
    return pd.DataFrame({"brand": BRANDS, "season": ["SS2014", "FW2014", "SS2015"], "split": "train",
                         "category": "TOPS"})


def probs_for(df: pd.DataFrame, brand_pred: int = 0) -> dict:
    """Every photo predicted as brand `brand_pred` and as its own true season (when it has one)."""
    seasons = sorted(fashiongen().season)
    brand = np.zeros((len(df), len(BRANDS)))
    brand[:, brand_pred] = 1
    season = np.full((len(df), len(seasons)), 0.1)
    for i, s in enumerate(er.season_labels(df)):
        if s in seasons:
            season[i, seasons.index(s)] = 1
    return {"brand": brand, "season": season, "classes": {"brand": BRANDS, "season": seasons}, "seed": 0}


def test_season_subset_is_the_photos_score_tests_in_chronological_order():
    df = runway()
    vocab = sorted(fashiongen().season)
    sub = er.season_subset(df, vocab)
    assert sub["seasons"] == {"SS2014": 2, "FW2014": 2, "SS2015": 1}  # FW2016 is outside the vocabulary
    assert list(sub["seasons"]) == ["SS2014", "FW2014", "SS2015"]
    assert (sub["first"], sub["last"], sub["n_seasons"], sub["n_shows"]) == ("SS2014", "SS2015", 3, 3)
    assert sub["brands"] == ["A", "B"] and sub["vocabulary"] == ["SS2014", "FW2014", "SS2015"]
    res = er.score(probs_for(df), df)
    assert res["season_2014_2018"]["n"] == sum(sub["seasons"].values())
    assert res["season_2014_2018"]["n_shows"] == sub["n_shows"]
    assert res["season_2014_2018"]["accuracy"] == 1.0


def test_pad_to_square_keeps_the_photo_and_fills_with_the_border_colour():
    img = Image.new("RGB", (20, 30), (10, 20, 30))
    img.paste((200, 0, 0), (5, 5, 15, 25))
    out = er.pad_to_square("x", img)
    assert out.size == (30, 30)
    a = np.asarray(out)
    assert (a[:, :5] == (10, 20, 30)).all() and (a[:, 25:] == (10, 20, 30)).all()
    assert (a[:, 5:25] == np.asarray(img)).all()  # the photo itself is untouched, centred
    square = Image.new("RGB", (8, 8))
    assert er.pad_to_square("x", square) is square


def test_load_runs_never_reuses_another_framing_or_manifest(tmp_path):
    path = tmp_path / "r.json"
    path.write_text(json.dumps({"manifest_fingerprint": "f", "runs": {"a": {"x": 1}}}))  # older file: no pad key
    assert er.load_runs(path, "f", pad=False) == {"a": {"x": 1}}
    assert er.load_runs(path, "f", pad=True) == {}
    assert er.load_runs(path, "g", pad=False) == {}
    path.write_text(json.dumps({"manifest_fingerprint": "f", "pad": True, "runs": {"a": {"pad": True}, "b": {}}}))
    assert er.load_runs(path, "f", pad=True) == {"a": {"pad": True}}  # a run without the flag is a cropped one
    assert er.load_runs(path, "f", pad=False) == {}
    assert er.load_runs(tmp_path / "missing.json", "f", pad=False) == {}


def _results(df: pd.DataFrame, **runs) -> dict:
    out = {"manifest_fingerprint": "f", "eras": er.era_summary(df),
           "season_subset": er.season_subset(df, sorted(fashiongen().season)), "runs": {}}
    for name, brand_pred in runs.items():
        out["runs"][name] = er.score(probs_for(df, brand_pred), df)
    return out


def test_table_pools_the_early_decades_and_adds_the_padded_column():
    df = runway()
    results = _results(df, heads_clip_vitb16=0, clip_vitb16_strong_category=1)
    tex = er.table(results)
    assert "Padded" not in tex and r"\emph{Frozen CLIP}" in tex and r"\emph{Fine-tuned CLIP}" in tex
    rows = [line.rstrip(" \\").split(" & ") for line in tex.splitlines() if line.startswith(r"\quad")]
    # Frozen + category answers A everywhere: 6 of 14 photos overall; <2010 pools per photo the 1990s (2 of 2)
    # and the 2000s (1 of 6), 3 of 8 (not 58.3, the mean of the two decades); the 2010s 3 of 6.
    assert rows[0][0] == r"\quad + category" and rows[0][1].startswith("42.9 ")
    assert rows[0][2:4] == ["37.5", "50.0"]
    assert rows[1][2:4] == ["62.5", "50.0"]  # answers B: 5 of 8 before 2010
    assert tex.count("{\\scriptsize 14}") == 2 and "{\\scriptsize 8}" in tex and "{\\scriptsize 5}" in tex
    assert "Each row is one training run (seed 0)" in tex
    assert "$<$2010: shows of 1997--2005 (the 2 shows of the 1990s are by A only); 2010s: shows of 2014--2016" in tex
    assert "the periods also differ in their mix of houses" in tex
    assert "from SS2014 to SS2015, 3 of the catalog's 3 seasons" in tex
    padded = {"pad": True, "runs": {"heads_clip_vitb16": {"n_images": len(df), "9way": {"accuracy": 0.25}}}}
    tex = er.table(results, padded)
    header = next(line for line in tex.splitlines() if line.startswith("Model &"))
    assert header.split(" & ")[:3] == ["Model", "Brand", "Padded"]
    rows = [line.split(" & ") for line in tex.splitlines() if line.startswith(r"\quad")]
    assert rows[0][2] == "25.0" and rows[1][2] == "---"  # the fine-tuned model has no padded result yet
    assert r"\emph{Padded}" in tex and r"\multicolumn{7}" in tex


@pytest.fixture
def world(tmp_path, monkeypatch):
    """main() on the synthetic runway set: outputs in tmp_path and a stub that records each model it scores."""
    monkeypatch.setattr(er, "OUT", tmp_path / "transfer.json")
    monkeypatch.setattr(er, "PAD_OUT", tmp_path / "transfer_padded.json")
    monkeypatch.setattr(er, "TABLE", tmp_path / "runway.tex")
    monkeypatch.setattr(er.manifest, "load", lambda name: fashiongen() if name == "fashiongen" else runway())
    calls = []

    def stub(ckpt, df, batch_size, num_workers, pad=False):
        if getattr(stub, "fail_on", None) == ckpt.stem:
            raise RuntimeError("out of memory")
        calls.append((ckpt.stem, pad))
        return probs_for(df, brand_pred=1 if pad else 0)

    monkeypatch.setattr(er, "brand_season_probs", stub)
    ckpts = []
    for name in ("heads_clip_vitb16", "clip_vitb16_strong_category"):
        (tmp_path / f"{name}.pt").write_bytes(name.encode())
        ckpts.append(str(tmp_path / f"{name}.pt"))

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["eval_runway.py", "--checkpoints", *ckpts, *args])
        er.main()

    return tmp_path, calls, stub, run


def test_main_resumes_rescores_changed_checkpoints_and_keeps_the_framings_apart(world):
    tmp_path, calls, stub, run = world
    run()
    assert calls == [("heads_clip_vitb16", False), ("clip_vitb16_strong_category", False)]
    saved = json.loads((tmp_path / "transfer.json").read_text())
    assert saved["pad"] is False and saved["season_subset"]["last"] == "SS2015" and "1990s" in saved["eras"]
    assert "Padded" not in (tmp_path / "runway.tex").read_text()
    run()
    assert len(calls) == 2  # every run up to date: nothing scored, but the file is rewritten
    run("--pad")  # the cropped results are never reused as padded ones
    assert calls[2:] == [("heads_clip_vitb16", True), ("clip_vitb16_strong_category", True)]
    padded = json.loads((tmp_path / "transfer_padded.json").read_text())
    assert padded["pad"] is True and all(r["pad"] for r in padded["runs"].values())
    tex = (tmp_path / "runway.tex").read_text()  # still the cropped table, now with the padded column
    assert "Padded" in tex and json.loads((tmp_path / "transfer.json").read_text())["runs"] == saved["runs"]
    (tmp_path / "runway.tex").unlink()
    run()
    assert len(calls) == 4 and "Padded" in (tmp_path / "runway.tex").read_text()
    (tmp_path / "heads_clip_vitb16.pt").write_bytes(b"retrained")
    run()
    assert calls[4:] == [("heads_clip_vitb16", False)]


def test_a_crash_leaves_no_results_file_and_the_rerun_resumes(world):
    tmp_path, calls, stub, run = world
    stub.fail_on = "clip_vitb16_strong_category"
    with pytest.raises(RuntimeError):
        run("--pad")
    assert not (tmp_path / "transfer_padded.json").exists()  # the queue would count an existing output as done
    assert (tmp_path / "transfer_padded.json.partial").exists()
    stub.fail_on = None
    run("--pad")
    assert calls == [("heads_clip_vitb16", True), ("clip_vitb16_strong_category", True)]
    assert set(json.loads((tmp_path / "transfer_padded.json").read_text())["runs"]) == {
        "heads_clip_vitb16", "clip_vitb16_strong_category"}
    assert not (tmp_path / "transfer_padded.json.partial").exists()
    assert not (tmp_path / "runway.tex").exists()  # no cropped results yet, so no table


def test_main_refuses_to_mix_up_the_two_results_files(world):
    tmp_path, calls, stub, run = world
    with pytest.raises(SystemExit, match="centre-cropped"):
        run("--pad", "--out", str(tmp_path / "transfer.json"))
    with pytest.raises(SystemExit, match="padded"):
        run("--out", str(tmp_path / "transfer_padded.json"))
    with pytest.raises(SystemExit, match="--limit needs --out"):
        run("--pad", "--limit", "3")
    assert calls == []
