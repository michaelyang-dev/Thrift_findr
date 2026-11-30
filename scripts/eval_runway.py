"""Out-of-domain test: Fashion-Gen-trained models on real runway photos of the same houses.

python scripts/eval_runway.py [--checkpoints CKPT ...] [--pad] [--batch-size 64] [--num-workers 3] [--limit N]
                              [--out PATH]

Europeana "Catwalk Pictures" runway photos (built by scripts/build_europeana_runway.py; In Copyright,
research use only) of the eight houses both datasets share, from the 1990s to the 2010s. Nothing is trained
on them, so every image of the eight houses (all splits) is a test image. This measures two shifts at once:
a new photographic domain (runway, not catalog) and, for the 1990s/2000s, eras the model never saw.

Reported per checkpoint: brand accuracy over the eight houses, overall and per decade, with 95% intervals
from a bootstrap over runway shows; "9-way" counts a Prada prediction (absent from runway data) as wrong,
"8-way" renormalizes over the shared houses. Photos of shows in the catalog's season vocabulary (SS/FW
2014-2018) also give an exact-season test. Two blocks describe the photos from the manifest alone, so they
are rewritten even when every run is up to date: "season_subset" (which of the catalog's seasons occur, with
their photos, shows and houses) and "eras" (photos, shows, collection years and houses of each decade).
A runway look has no single garment category, so models with the category input average their
predictions over all categories, weighted by the categories' training frequency.

Runway photos are 2:3 portraits, so the eval transform's centre crop keeps the middle two-thirds of the
height and cuts off head and feet. --pad first pads each photo to a square, filled with the median colour of
its border pixels, so the whole look is seen; its results go to fashiongen_transfer_padded.json (with
"pad": true), and the table gains a "Padded" column whenever that file exists. Either mode rebuilds
reports/final/tables/runway.tex from the cropped results, plus that column.

A results file appears only once every checkpoint is scored, because the experiment queue counts a job as
done when its output exists; until then progress is kept in <out>.partial, from which a rerun resumes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from thriftfindr import evaluation, paths
from thriftfindr.data import manifest
from thriftfindr.data.dataset import ManifestDataset, label_maps
from thriftfindr.data.transforms import eval_transform
from thriftfindr.finetune import load_checkpoint
from thriftfindr.models.backbones import BACKBONES, default_device

DEFAULT_CHECKPOINTS = ("heads_clip_vitb16_noinputs", "heads_clip_vitb16", "clip_vitb16_strong_noinputs_category",
                       "clip_vitb16_strong_category")  # all training seed 0
# Table rows under group headings; a run not listed here follows under its own name.
GROUPS = (("Frozen CLIP", (("heads_clip_vitb16_noinputs", "image only"), ("heads_clip_vitb16", "+ category"))),
          ("Fine-tuned CLIP", (("clip_vitb16_strong_noinputs_category", "image only"),
                               ("clip_vitb16_strong_category", "+ category"))))
# Table columns of brand accuracy by period. The 1990s photos are a few shows by two houses, too few to read
# on their own, so they are pooled with the 2000s.
PERIODS = (("$<$2010", ("1990s", "2000s")), ("2010s", ("2010s",)))
OUT = paths.RESULTS_DIR / "europeana_runway" / "fashiongen_transfer.json"
PAD_OUT = OUT.with_name("fashiongen_transfer_padded.json")
TABLE = paths.REPO_ROOT / "reports" / "final" / "tables" / "runway.tex"


def identity(path: Path) -> dict:
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    st = path.stat()
    path = path.resolve()
    rel = path.relative_to(paths.REPO_ROOT) if path.is_relative_to(paths.REPO_ROOT) else path
    return {"path": str(rel), "size": st.st_size, "sha1": h.hexdigest()}


def pad_to_square(_image_id: str, img: Image.Image) -> Image.Image:
    """The photo centred on a square filled with the median colour of its border pixels (ManifestDataset's
    image_fn), so the eval transform's centre crop keeps the whole look instead of the middle of a portrait."""
    w, h = img.size
    if w == h:
        return img
    a = np.asarray(img.convert("RGB"))
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    s = max(w, h)
    out = Image.new("RGB", (s, s), tuple(int(round(v)) for v in np.median(border, axis=0)))
    out.paste(img.convert("RGB"), ((s - w) // 2, (s - h) // 2))
    return out


@torch.inference_mode()
def brand_season_probs(ckpt_path: Path, df, batch_size: int, num_workers: int, pad: bool = False) -> dict:
    """Brand and season probabilities per runway image; category models are averaged over categories."""
    device = default_device()
    model, ckpt = load_checkpoint(ckpt_path, device)
    spec = BACKBONES[ckpt["config"]["backbone"]]
    ds = ManifestDataset(df, paths.dataset_dir("europeana_runway"), eval_transform(spec),
                         image_fn=pad_to_square if pad else None)
    loader = DataLoader(ds, batch_size=batch_size, num_workers=num_workers)
    vocab = ckpt.get("inputs", {}).get("category")
    if vocab:  # training frequency of each category, the prior to average over
        fg = manifest.load("fashiongen")
        freq = fg[fg.split == "train"].category.value_counts(normalize=True)
        prior = torch.tensor([freq.get(c, 0.0) for c in vocab], device=device, dtype=torch.float32)
    out = {"brand": [], "season": []}
    for x, _ in tqdm(loader, desc=ckpt_path.stem, unit="batch"):
        f = model.encoder(x.to(device))
        if vocab:
            probs = {t: 0 for t in out}
            for i in range(len(vocab)):
                c = torch.full((len(f),), i, device=device, dtype=torch.long)
                o = model.heads_forward(model.condition(f, {"category": c}), f)
                for t in out:
                    probs[t] = probs[t] + prior[i] * o[t].float().softmax(-1)
        else:
            o = model.heads_forward(model.condition(f, {}), f)
            probs = {t: o[t].float().softmax(-1) for t in out}
        for t in out:
            out[t].append(probs[t].cpu().numpy())
    return {t: np.concatenate(v) for t, v in out.items()} | {"classes": ckpt["classes"],
                                                             "seed": ckpt["config"].get("seed")}


def season_labels(df: pd.DataFrame) -> np.ndarray:
    """Each photo's show season in the catalog's notation (SS2014, FW2014, ...)."""
    return (df.season.map({"SS": "SS", "AW": "FW"}).fillna("") + df.year.astype("Int64").astype(str)).to_numpy()


def chronological(season: str) -> tuple[int, bool]:
    """Sort key of a catalog season: by year, spring-summer before fall-winter."""
    return int(season[2:]), season[:2] != "SS"


def season_subset(df: pd.DataFrame, seasons) -> dict:
    """The photos of the exact-season test (score()'s mask: shows in the catalog's season vocabulary)."""
    lab = season_labels(df)
    m = np.isin(lab, list(seasons))
    counts = pd.Series(lab[m]).value_counts()
    order = sorted(counts.index, key=chronological)
    return {"seasons": {s: int(counts[s]) for s in order}, "first": order[0] if order else None,
            "last": order[-1] if order else None, "n_seasons": len(order), "n_shows": int(df.group_id[m].nunique()),
            "brands": sorted(set(df.brand[m])), "vocabulary": sorted(seasons, key=chronological)}


def era_summary(df: pd.DataFrame) -> dict:
    """Photos, shows, collection years and houses (with their photos) of each decade."""
    return {era: {"n": int(len(g)), "n_shows": int(g.group_id.nunique()), "first_year": int(g.year.min()),
                  "last_year": int(g.year.max()), "brands": sorted(set(g.brand)),
                  "by_brand": {b: int(n) for b, n in g.brand.value_counts().sort_index().items()}}
            for era, g in df.groupby("era")}


def score(probs: dict, df) -> dict:
    brands = probs["classes"]["brand"]
    shared = [b for b in brands if b in set(df.brand)]
    y = df.brand.map({b: i for i, b in enumerate(brands)}).to_numpy()
    p9 = probs["brand"]
    p8 = p9.copy()
    p8[:, [i for i, b in enumerate(brands) if b not in shared]] = 0
    groups = df.group_id.to_numpy()
    res = {"n_images": int(len(df)), "n_shows": int(df.group_id.nunique()), "shared_brands": shared}
    for name, p in (("9way", p9), ("8way", p8)):
        ok = p.argmax(1) == y
        res[name] = {"accuracy": float(ok.mean()), "ci95": evaluation.group_bootstrap_ci(ok, groups),
                     "by_decade": {}, "by_brand": {}}
        for era, m in df.groupby("era").groups.items():
            m = df.index.get_indexer(m)
            res[name]["by_decade"][era] = {"n": int(len(m)), "accuracy": float(ok[m].mean()),
                                          "ci95": evaluation.group_bootstrap_ci(ok[m], groups[m])}
        for b, m in df.groupby("brand").groups.items():
            m = df.index.get_indexer(m)
            res[name]["by_brand"][b] = {"n": int(len(m)), "accuracy": float(ok[m].mean())}
        pred = np.asarray(brands)[p.argmax(1)]
        res[name]["predicted_share"] = {b: float((pred == b).mean()) for b in brands}
    # Exact season for shows inside the model's season vocabulary (SS/FW 2014-2018).
    seasons = probs["classes"]["season"]
    lab = season_labels(df)
    m = np.isin(lab, seasons)
    if m.any():
        ys = np.array([seasons.index(s) for s in lab[m]])
        ok = probs["season"][m].argmax(1) == ys
        yp = np.array([int(seasons[i][2:]) for i in probs["season"][m].argmax(1)])
        res["season_2014_2018"] = {"n": int(m.sum()), "n_shows": int(len(set(groups[m]))), "accuracy": float(ok.mean()),
                                   "ci95": evaluation.group_bootstrap_ci(ok, groups[m]),
                                   "year_accuracy": float((yp == df.year.to_numpy()[m]).mean()),
                                   "chance_majority": float(np.bincount(ys).max() / len(ys))}
    return res


def pooled(by_decade: dict, eras) -> float | None:
    """Accuracy over several decades, from each decade's accuracy and photo count (None if none is there)."""
    parts = [by_decade[e] for e in eras if e in by_decade]
    n = sum(p["n"] for p in parts)
    return sum(p["n"] * p["accuracy"] for p in parts) / n if n else None


def tex_name(name: str) -> str:
    return name.replace("Garcons", "Gar\\c{c}ons")


def period_note(label: str, members, eras: dict) -> str:
    """Caption text for one period column: its collection years, and any of its decades that has only a few
    of the period's houses."""
    present = {e: eras[e] for e in members if e in eras}
    if not present:
        return ""
    houses = set().union(*(e["brands"] for e in present.values()))
    thin = [f"the {e['n_shows']} shows of the {era} are by " + " and ".join(map(tex_name, e["brands"])) + " only"
            for era, e in present.items() if len(e["brands"]) <= len(houses) // 2]
    years = f"{min(e['first_year'] for e in present.values())}--{max(e['last_year'] for e in present.values())}"
    return f"{label}: shows of {years}" + (f" ({'; '.join(thin)})" if thin else "")


def house_mix_differs(eras: dict, threshold: float = 0.02) -> bool:
    """Whether the periods differ by more than `threshold` in some house's share of their photos."""
    mix = {label: pd.DataFrame([eras[e].get("by_brand", {}) for e in members if e in eras]).sum()
           for label, members in PERIODS}
    shares = pd.DataFrame({k: v / v.sum() for k, v in mix.items() if v.sum()}).fillna(0)
    return shares.shape[1] > 1 and bool((shares.max(axis=1) - shares.min(axis=1)).max() > threshold)


def table(results: dict, padded: dict | None = None) -> str:
    """The LaTeX table of the centre-cropped results; `padded` (results of --pad on the same photos) adds the
    Padded column of 9-way brand accuracy."""
    runs, pad_runs = results["runs"], (padded or {}).get("runs", {})
    any_run = next(iter(runs.values()))
    eras, sub = results.get("eras", {}), results.get("season_subset", {})

    def pct(x):
        return "---" if x is None else f"{100 * x:.1f}"

    def row(run: str, label: str) -> str:
        r, a = runs[run], runs[run]["9way"]
        cells = [f"{pct(a['accuracy'])} \\ci{{{100 * a['ci95'][0]:.1f}}}{{{100 * a['ci95'][1]:.1f}}}"]
        if pad_runs:
            cells.append(pct(pad_runs.get(run, {}).get("9way", {}).get("accuracy")))
        cells += [pct(pooled(a["by_decade"], members)) for _, members in PERIODS]
        cells += [pct(r["8way"]["accuracy"]), pct(r.get("season_2014_2018", {}).get("accuracy"))]
        return f"{label} & " + " & ".join(cells) + " \\\\"

    heads = ["Brand"] + (["Padded"] if pad_runs else []) + [label for label, _ in PERIODS] + ["8-way", "Season"]
    dec = any_run["9way"]["by_decade"]
    n_season = sum(sub.get("seasons", {}).values()) or any_run.get("season_2014_2018", {}).get("n", 0)
    counts = ([any_run["n_images"]] + ([next(iter(pad_runs.values()))["n_images"]] if pad_runs else [])
              + [sum(dec[e]["n"] for e in members if e in dec) for _, members in PERIODS]
              + [any_run["n_images"], n_season])
    ncol = 1 + len(heads)
    lines, listed = [], set()
    for group, members in GROUPS:
        members = [(run, label) for run, label in members if run in runs]
        if members:
            lines.append(f"\\multicolumn{{{ncol}}}{{@{{}}l}}{{\\emph{{{group}}}}} \\\\")
            lines += [row(run, f"\\quad {label}") for run, label in members]
            listed |= {run for run, _ in members}
    lines += [row(run, run.replace("_", "\\_")) for run in runs if run not in listed]

    seeds = {r.get("seed", 0 if run in DEFAULT_CHECKPOINTS else None) for run, r in runs.items()}
    periods = "; ".join(filter(None, (period_note(label, members, eras) for label, members in PERIODS)))
    if periods and house_mix_differs(eras):
        periods += "; the periods also differ in their mix of houses"
    caption = (
        "Out-of-domain test on real runway photos (Europeana, 8 houses shared with Fashion-Gen; no training on "
        f"them; {any_run['n_images']:,} photos of {any_run['n_shows']} shows; photo count under each column). Brand "
        "accuracy (\\%) with 95\\% show-bootstrap intervals; a Prada prediction counts as wrong except in the 8-way "
        "column. " + ("Each row is one training run (seed 0); " if seeds == {0} else "Each row is one training run; ")
        + "category models average over categories, weighted by training frequency. Like every test photo, the "
        "photos are centre-cropped to a square, which cuts off the head and feet of most looks"
        + ("; \\emph{Padded}: 9-way brand accuracy with each photo padded to a square instead (filled with the "
           "median colour of its border)" if pad_runs
           else "") + ". " + (f"{periods}. " if periods else ""))
    if sub.get("n_seasons"):
        vocab = sub.get("vocabulary", [])
        caption += (f"Season: exact season on the photos of the {sub['n_shows']} shows ({len(sub['brands'])} houses) "
                    f"from {sub['first']} to {sub['last']}"
                    + (f", {sub['n_seasons']} of the catalog's {len(vocab)} seasons." if vocab else "."))
    return ("\\begin{table}[t]\\centering\\footnotesize\n"
            f"\\caption{{{caption.strip()}}}\\label{{tab:runway}}\n"
            f"\\setlength{{\\tabcolsep}}{{2.5pt}}\\begin{{tabular}}{{@{{}}l{'c' * len(heads)}@{{}}}}\\toprule\n"
            "Model & " + " & ".join(heads) + " \\\\\n"
            " & " + " & ".join(f"{{\\scriptsize {c:,}}}" for c in counts) + " \\\\\\midrule\n"
            + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\\end{table}\n")


def load_runs(path: Path, fp: str, pad: bool) -> dict:
    """The saved runs of `path` that were scored on this manifest with this framing ({} if none)."""
    saved = json.loads(path.read_text()) if path.exists() else {}
    if saved.get("manifest_fingerprint") != fp or saved.get("pad", False) != pad:
        return {}
    return {k: r for k, r in saved.get("runs", {}).items() if r.get("pad", False) == pad}


def padded_results(results: dict) -> dict | None:
    """The --pad results on the same photos as `results`, if they exist."""
    if not PAD_OUT.exists():
        return None
    padded = json.loads(PAD_OUT.read_text())
    if padded.get("pad") and padded.get("manifest_fingerprint") == results["manifest_fingerprint"]:
        return padded
    print(f"ignoring {PAD_OUT.name}: scored on another manifest")
    return None


def write_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoints", nargs="*", type=Path)
    parser.add_argument("--pad", action="store_true",
                        help="pad each photo to a square (median border colour) instead of centre-cropping it")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=3)
    parser.add_argument("--limit", type=int, help="smoke test on a seeded subset (writes only to --out)")
    parser.add_argument("--out", type=Path, help=f"default {OUT.name}, or {PAD_OUT.name} with --pad")
    args = parser.parse_args()
    out = (args.out or (PAD_OUT if args.pad else OUT)).resolve()
    canonical = (OUT.resolve(), PAD_OUT.resolve())
    if args.limit and out in canonical:
        raise SystemExit("--limit needs --out, so a smoke test never overwrites the real results")
    if out == canonical[0 if args.pad else 1]:
        raise SystemExit(f"{out.name} holds the {'centre-cropped' if args.pad else 'padded'} results; "
                         f"{'drop' if args.pad else 'add'} --pad or pass another --out")

    fg = manifest.load("fashiongen")
    df = manifest.load("europeana_runway")
    df = df[df.brand.isin(set(fg.brand))].reset_index(drop=True)
    if args.limit:
        df = df.sample(min(args.limit, len(df)), random_state=0).reset_index(drop=True)
    ckpts = args.checkpoints or [paths.CHECKPOINTS_DIR / "fashiongen" / f"{r}.pt" for r in DEFAULT_CHECKPOINTS]
    absent = [c for c in ckpts if not c.exists()]
    if absent and not args.limit:  # a results file must hold every model, or the queue marks a partial job done
        raise SystemExit("missing checkpoints: " + ", ".join(map(str, absent)))
    ckpts = [c for c in ckpts if c.exists()]
    fp = manifest.fingerprint(df, ("brand", "era"))
    partial = out.with_name(out.name + ".partial")
    # The checkpoints' season classes come from the whole Fashion-Gen manifest (label_maps in heads.py and
    # finetune.py), so this is the vocabulary score() tests against.
    sub = season_subset(df, label_maps(fg, ["season"])["season"])
    results = {"manifest_fingerprint": fp, "pad": args.pad, "eras": era_summary(df), "season_subset": sub,
               "runs": load_runs(out, fp, args.pad) | load_runs(partial, fp, args.pad)}
    for c in ckpts:
        ident = identity(c)
        prev = results["runs"].get(c.stem, {})
        if prev.get("checkpoint") == ident and prev.get("pad", False) == args.pad:
            print(f"{c.stem}: up to date")
            continue
        probs = brand_season_probs(c, df, args.batch_size, args.num_workers, pad=args.pad)
        r = score(probs, df)
        r.update(checkpoint=ident, pad=args.pad, seed=probs["seed"])
        results["runs"][c.stem] = r
        write_json(results, partial)  # a crash loses at most the checkpoint being scored
        print(f"{c.stem}: brand {100 * r['9way']['accuracy']:.1f}% (8-way {100 * r['8way']['accuracy']:.1f}%), "
              + ", ".join(f"{e} {100 * v['accuracy']:.1f}%" for e, v in r["9way"]["by_decade"].items()))
    n_season = sum(sub["seasons"].values())
    for run, r in results["runs"].items():
        if r.get("season_2014_2018", {}).get("n", 0) != n_season:
            print(f"warning: {run} tested the season on {r.get('season_2014_2018', {}).get('n', 0)} photos, "
                  f"season_subset describes {n_season}")
    write_json(results, out)
    partial.unlink(missing_ok=True)
    print(f"wrote {out} (season test: {n_season} photos of {sub['n_shows']} shows, {sub['first']} to {sub['last']})")
    if args.limit or out not in canonical:
        return
    # The table always shows the centre-cropped results, plus the padded column once those exist.
    main_results = results if not args.pad else (json.loads(OUT.read_text()) if OUT.exists() else None)
    if main_results and main_results.get("runs"):
        tmp = TABLE.with_name(TABLE.name + ".tmp")
        tmp.write_text(table(main_results, padded_results(main_results)))
        tmp.replace(TABLE)
        print("wrote", TABLE)


if __name__ == "__main__":
    main()
