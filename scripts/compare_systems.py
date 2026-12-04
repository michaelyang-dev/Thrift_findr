"""Does combining the two lines of work help? Compares the team's deployed system with the improved one, on the
same test photos, paired per photo, with 95% bootstrap intervals over products (CPU, minutes).

python scripts/compare_systems.py [--real]

A. Image model, test split (2,708 photos), clean catalog photos and garment-only photos (everything but the garment
   painted out: the stand-in for a thrift photo of a garment alone). Brand and season accuracy, price-head MdAPE.
     team      the deployed clip_vitb16_strong_category: its per-photo predictions in occlusion.json (made on the
               team's machine with its checkpoint and masks)
     team_go   the team's garment-only fine-tune (same file)
     ours      serving.json: its runs, temperatures fitted on val clean photos, mirror, ensemble, brand offsets
               (from scripts/export_conditions.py outputs)
   Our garment-only photos use masks parsed here (same parser and revision; see --mask-check in the log).
B. Price when the label names the brand (the true brand stands in for a correct read), clean test photos, for
   serving.json's run: settings from label_conditioning (k, weight; range of the category comparables) vs Alex's
   label_aware_eval procedure (k, weight, and a range scaled on val for the brand's comparables); and with the
   sub-line. MdAPE, share within 25%, coverage of the range (target 50%).
C. (--real) Our own garments the way a reseller uses the app (front photo + neck label, garment type detected):
   the improved models vs the local stand-in for the team's model (outputs/checkpoints/fashiongen/
   clip_vitb16_strong_category.pt: the same recipe, an earlier training, NOT the deployed file).
Writes outputs/results/fashiongen/improve/compare_systems.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import label_aware_eval as lae  # noqa: E402
from export_conditions import OUT as COND_DIR  # noqa: E402

from thriftfindr import analysis, paths, price  # noqa: E402
from thriftfindr.data import manifest  # noqa: E402

RES = paths.RESULTS_DIR / "fashiongen"
TASKS = ("brand", "season")
CONDS = ("clean", "garment_only")
N_BOOT = 2000


def boot_diff(groups, a, b, stat, n=N_BOOT, seed=0):
    """95% interval of stat(a) - stat(b) over products resampled with replacement (a, b: per-photo arrays)."""
    rng = np.random.default_rng(seed)
    prods = np.unique(groups)
    pos = {p: np.flatnonzero(groups == p) for p in prods}
    d = []
    for _ in range(n):
        rows = np.concatenate([pos[p] for p in rng.choice(prods, len(prods))])
        d.append(stat(a[rows], rows) - stat(b[rows], rows))
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def part_a(df, serving) -> dict:
    occ = json.loads((RES / "occlusion.json").read_text())
    runs = [serving["run"], *serving.get("ensemble", [])]
    data = [np.load(COND_DIR / f"{r}.npz") for r in runs]
    classes = json.loads(str(data[0]["meta"]))["classes"]
    ids = data[0]["test_image_id"]
    from thriftfindr import occlusion

    test_rows = occlusion.subset(manifest.load("fashiongen"), "test", None)
    if occlusion.ids_sha1(test_rows) != occ["image_ids_sha1"] or list(test_rows.image_id) != list(ids):
        raise SystemExit("occlusion.json and the exports were made on other test photos or in another order")
    rows = df.loc[ids]
    y = {t: rows[t].to_numpy() for t in TASKS}
    usd = rows.price.to_numpy(float)
    groups = rows.group_id.to_numpy()
    yv = {t: df.loc[data[0]["val_image_id"], t].map({c: i for i, c in enumerate(classes[t])}).to_numpy() for t in TASKS}
    T = [{t: analysis.fit_temperature(d[f"val_clean_plain_{t}"], yv[t]) for t in TASKS} for d in data]
    views = ("plain", "mirror") if serving.get("mirror") else ("plain",)

    def ours(cond):
        out = {}
        for t in TASKS:
            p = np.mean([analysis.temperature_scale(d[f"test_{cond}_{v}_{t}"], T[j][t])
                         for j, d in enumerate(data) for v in views], axis=0)
            lg = np.log(np.clip(p, 1e-12, None))
            off = (serving.get("brand_offsets") or {}).get(cond) if t == "brand" else None
            if off:
                lg = lg + np.array([off.get(c, 0.0) for c in classes[t]])
            out[t] = np.array(classes[t])[lg.argmax(1)]
        out["price"] = np.exp(np.mean([d[f"test_{cond}_{v}_price"] for d in data for v in views], axis=0))
        return out

    def team(run, cond):
        pr, cl = occ["runs"][run]["conditions"][cond]["predictions"], occ["runs"][run]["classes"]
        return {"brand": np.array(cl["brand"])[pr["brand_pred"]], "season": np.array(cl["season"])[pr["season_pred"]],
                "price": np.asarray(pr["price_pred"], float)}

    ape = lambda p, rows_=slice(None): np.median(np.abs(p - usd[rows_]) / usd[rows_]) * 100  # noqa: E731
    res = {"n_test": int(len(ids)), "runs": runs}
    for cond in CONDS:
        systems = {"team": team("clip_vitb16_strong_category", cond),
                   "team_go": team("clip_vitb16_strong_garmentonly_category", cond), "ours": ours(cond)}
        rc = {}
        for name, s in systems.items():
            rc[name] = {"brand_acc": float((s["brand"] == y["brand"]).mean() * 100),
                        "season_acc": float((s["season"] == y["season"]).mean() * 100),
                        "price_head_mdape": float(ape(s["price"]))}
        o, t = systems["ours"], systems["team"]
        rc["ours_minus_team_ci95"] = {
            "brand_acc": boot_diff(groups, (o["brand"] == y["brand"]) * 100.0, (t["brand"] == y["brand"]) * 100.0,
                                   lambda a, r: a.mean()),
            "season_acc": boot_diff(groups, (o["season"] == y["season"]) * 100.0,
                                    (t["season"] == y["season"]) * 100.0, lambda a, r: a.mean()),
            "price_head_mdape": boot_diff(groups, o["price"], t["price"], lambda a, r: ape(a, r))}
        res[cond] = rc
    return res


def _knn(tr, q, k, key, ik, scale):
    gi = np.asarray(tr[key], str)
    gq = np.asarray(q[key], str)
    idx, sims = price.neighbours(tr["feat"], q["feat"], max(k, ik), gi, gq)
    est = price.knn_estimate(tr["price"], idx[:, :k], sims[:, :k])
    lo, hi = price.log_interval(tr["price"], idx[:, :ik], sims[:, :ik], scale)
    return est, lo, hi


def part_b(df, serving) -> dict:
    run = serving["run"]
    with np.load(price.scores_file(run)) as z:
        data = {k: z[k] for k in z.files}
    sp = {}
    for s in ("train", "val", "test"):
        r = df.loc[data[f"{s}_image_id"]]
        cat, brand, sub = (r[c].to_numpy().astype(str) for c in ("category", "brand", "subline"))
        sp[s] = {"feat": price._normalize(data[f"{s}_feat"]), "head": data[f"{s}_price_pred"].astype(float),
                 "price": r.price.to_numpy(float), "cat": cat, "cb": np.char.add(np.char.add(cat, "|"), brand),
                 "cbs": np.char.add(np.char.add(np.char.add(np.char.add(cat, "|"), brand), "|"), sub)}
    tr, va, te = sp["train"], sp["val"], sp["test"]
    lc = json.loads((RES / f"label_conditioning_{run}.json").read_text())["price"]
    iv = json.loads((RES / "price_retrieval.json").read_text())["runs"][run]["interval"]

    def evaluate(key, k, w, ik, scale):
        est_k, lo, hi = _knn(tr, te, k, key, ik, scale)
        est = price.fuse(te["head"], est_k, w)
        lo, hi = np.minimum(lo, np.log(est)), np.maximum(hi, np.log(est))
        return {"k": k, "weight": w, "interval_k": ik, "scale": float(scale),
                "test_mdape": lae.mdape(te["price"], est), "test_within25": lae.within(te["price"], est) * 100,
                "test_coverage": price.coverage(np.log(te["price"]), lo, hi) * 100}

    def val_scale(key, k, w, ik):
        est_k, lo, hi = _knn(tr, va, k, key, ik, 1.0)
        est = price.fuse(va["head"], est_k, w)
        lo, hi = np.minimum(lo, np.log(est)), np.maximum(hi, np.log(est))
        return price.interval_scale(np.log(va["price"]), lo, hi, 0.5) or 1.0

    out = {"run": run, "embedding": "feat (as label_conditioning and label_aware_eval)"}
    out["category_only"] = evaluate("cat", lc["same_category"]["k"], lc["same_category"]["head_weight"], iv["k"],
                                    iv["scale"])
    b = lc["same_category_and_brand"]
    out["brand_ours"] = evaluate("cb", b["k"], b["head_weight"], iv["k"], iv["scale"])
    alex = lae.run_one(run, df)["brand_known"]
    out["brand_alex_method"] = evaluate("cb", alex["k"], alex["weight"], alex["interval_k"], alex["scale"])
    ik = max(b["k"], 5)
    out["brand_ours_k_alex_range"] = evaluate("cb", b["k"], b["head_weight"], ik,
                                              val_scale("cb", b["k"], b["head_weight"], ik))
    s = lc.get("same_category_and_subline")
    if s:
        out["subline_ours"] = evaluate("cbs", s["k"], s["head_weight"], iv["k"], iv["scale"])
        ik = max(s["k"], 5)
        out["subline_alex_range"] = evaluate("cbs", s["k"], s["head_weight"], ik,
                                             val_scale("cbs", s["k"], s["head_weight"], ik))
    team = json.loads((RES / "label_aware.json").read_text())["runs"].get("clip_vitb16_strong_category", {})
    out["team_reference_from_label_aware_json"] = {"current": team.get("current"), "brand_known": team.get("brand_known")}
    return out


def part_c() -> dict:
    import warnings

    import real_use_case as ruc
    from thriftfindr.inference import AUTO_CATEGORY, ThriftFindr

    truth_price = {"cdg-001": 80.0, "cdgshirt-002": 84.0}  # web retail references (docs/improvement_log.md)
    out = {}
    systems = {"ours (serving.json)": None,
               "team stand-in (local clip_vitb16_strong_category.pt)":
                   str(paths.CHECKPOINTS_DIR / "fashiongen" / "clip_vitb16_strong_category.pt")}
    for name, ckpt in systems.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tf = ThriftFindr(ckpt) if ckpt else ThriftFindr()
        rows = {}
        for gid, (front, label, truth) in ruc.FRONT_AND_LABEL.items():
            care = ruc.IMG / f"{gid}_care.jpg"
            labels = [ruc.IMG / label] + ([care] if care.exists() else [])
            r = tf.predict([ruc.IMG / front], AUTO_CATEGORY, labels, top_k=3, n_comparables=0)
            f, p = r["final"], r["price"]
            img_rank = [d["name"] for d in r["brand"]]
            rows[gid] = {"type": r["category"]["name"], "type_ok": r["category"]["name"] == truth["category"],
                         "photo_brand_top3": img_rank, "photo_brand_ok_top1": img_rank[0] == truth["brand"],
                         "final_brand": f["brand"], "final_brand_ok": f["brand"] == truth["brand"],
                         "season": f.get("season"), "year_range": f.get("year_range"),
                         "price": p["estimate"], "range": [p["low"], p["high"]],
                         "photo_only_price": (p.get("image_only") or {}).get("estimate"),
                         "comparables": [p.get("comparables_brand"), p.get("subline")],
                         "retail_reference": truth_price.get(gid)}
            print(f"{name[:12]:12s} {gid:13s} type {rows[gid]['type']} | photo {img_rank[0]} | final {f['brand']} | "
                  f"{f.get('season')} {f.get('year_range')} | ${p['estimate']:,.0f} (${p['low']:,.0f}-${p['high']:,.0f}) "
                  f"ref {truth_price.get(gid)}", flush=True)
        out[name] = rows
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real", action="store_true", help="also part C (loads the models; minutes)")
    args = ap.parse_args()
    df = manifest.load("fashiongen").set_index("image_id")
    serving = json.loads((RES / "serving.json").read_text())
    res = {"A_image_model": part_a(df, serving)}
    a = res["A_image_model"]
    for cond in CONDS:
        print(cond, {k: {m: round(v, 1) for m, v in s.items()} for k, s in a[cond].items() if k != "ours_minus_team_ci95"},
              "ours-team 95% CI", {m: [round(x, 1) for x in v] for m, v in a[cond]["ours_minus_team_ci95"].items()})
    res["B_price_with_label"] = part_b(df, serving)
    for k, v in res["B_price_with_label"].items():
        if isinstance(v, dict) and "test_mdape" in v:
            print(f"{k:28s} MdAPE {v['test_mdape']:.1f}  within25 {v['test_within25']:.1f}%  range coverage "
                  f"{v['test_coverage']:.1f}%")
    if args.real:
        res["C_real_photos"] = part_c()
    dest = RES / "improve" / "compare_systems.json"
    dest.write_text(json.dumps(res, indent=1, default=str))
    print("wrote", dest)


if __name__ == "__main__":
    main()
