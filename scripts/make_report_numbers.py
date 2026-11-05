"""Write reports/final/numbers.tex: one LaTeX macro per number quoted in the final report's text.

python scripts/make_report_numbers.py
The prose never types a result by hand: it uses these macros, generated from the result files that also
feed the tables (outputs/results/fashiongen/{final_summary,price_retrieval,reference_points,...}.json).
A number that does not exist yet (e.g. a run still training) is rendered as a bold "??", and listed.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from thriftfindr import analysis, paths

RESULTS = paths.RESULTS_DIR / "fashiongen"
OUT = paths.REPO_ROOT / "reports" / "final" / "numbers.tex"
MISSING = r"\textbf{??}"


def load(name: str, base: Path = RESULTS):
    path = base / name
    return json.loads(path.read_text()) if path.exists() else None


def get(d, *keys):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def demo_run() -> str:
    """The fine-tuned category run the demo serves (inference.choose_checkpoint), or seed 0's if it serves another."""
    default = "clip_vitb16_strong_category"
    try:
        import warnings

        from thriftfindr import inference
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # runs that are not ready yet are expected while seeds export
            run = inference.choose_checkpoint()[1]["run"]
    except Exception as e:  # never let the demo's choice break the numbers
        print(f"demo_run: {type(e).__name__}: {e}; using {default}")
        return default
    return run if analysis.family_of("finetune_" + run) == "finetuned_category" else default


def fmt(x, digits: int = 1, scale: float = 1.0) -> str | None:
    return None if x is None else f"{scale * x:.{digits}f}"


def sfmt(x, digits: int = 1, scale: float = 1.0) -> str | None:
    """A signed difference with a typographic sign ($+$1.2 / $-$1.2); one that rounds to zero is plain 0.0."""
    if x is None:
        return None
    v = round(scale * x, digits)
    if v == 0:
        return f"{0:.{digits}f}"
    return f"${'+' if v > 0 else '-'}${abs(v):.{digits}f}"


def main() -> None:
    macros: dict[str, str | None] = {}
    s = load("final_summary.json") or {}
    ref = load("reference_points.json") or {}
    price = load("price_retrieval.json") or {}

    fam = {"FRImg": "frozen_image", "FRCat": "frozen_category", "FTImg": "finetuned_image", "FTCat": "finetuned_category"}
    for prefix, family in fam.items():
        t = get(s, "families", family, "test")
        macros[f"{prefix}Seeds"] = str(get(s, "families", family, "n_seeds") or 0)  # numeric: \\ifnum tests it
        for key, name in (("brand_acc", "BrandAcc"), ("brand_f1", "BrandFone"), ("season_acc", "SeasonAcc"),
                          ("season_f1", "SeasonFone"), ("price_mdape", "PriceMdAPE"), ("price_within25", "PriceWithin")):
            macros[prefix + name] = fmt(get(t, key, "mean"))
            macros[prefix + name + "Std"] = fmt(get(t, key, "std"))
        mv = get(s, "multiview", "families", family, "product_all_views")
        macros[f"MV{prefix}BrandAcc"] = fmt(get(mv, "brand_acc", "mean"))
        macros[f"MV{prefix}SeasonAcc"] = fmt(get(mv, "season_acc", "mean"))
        macros[f"MV{prefix}PriceMdAPE"] = fmt(get(mv, "price_mdape", "mean"))
        se = get(s, "season", "families", family)
        macros[f"Season{prefix}WithinOneYear"] = fmt(get(se, "errors_within_one_year", "mean"))
        macros[f"Season{prefix}WithinOneYearChance"] = fmt(get(se, "errors_within_one_year_if_uniform", "mean"))
        macros[f"Season{prefix}SameYearWrongHalf"] = fmt(get(se, "errors_same_year", "mean"))
        macros[f"Season{prefix}YearAcc"] = fmt(get(se, "year_accuracy_summed", "mean") or get(se, "year_accuracy_top1", "mean"))
        macros[f"Season{prefix}HalfAcc"] = fmt(get(se, "half_accuracy_summed", "mean") or get(se, "half_accuracy", "mean"))
        cal = get(s, "calibration_metrics", "families", family)
        for task, name in (("brand", "Brand"), ("season", "Season")):
            macros[f"Cal{prefix}{name}T"] = fmt(get(cal, task, "temperature", "mean"), 2)
            macros[f"Cal{prefix}{name}ECEBefore"] = fmt(get(cal, task, "test_ece_before", "mean"))
            macros[f"Cal{prefix}{name}ECEAfter"] = fmt(get(cal, task, "test_ece_after", "mean"))

    # The headline multi-view numbers are those of the main model family (chosen on validation).
    main = get(s, "selection", "main_family") or "frozen_category"
    mv = get(s, "multiview", "families", main, "product_all_views")
    macros["MVBrandAcc"] = fmt(get(mv, "brand_acc", "mean"))
    macros["MVSeasonAcc"] = fmt(get(mv, "season_acc", "mean"))

    for key, name in (("brand/majority", "MajBrand"), ("brand/majority_given_category", "MajCatBrand"),
                      ("season/majority", "MajSeason"), ("season/majority_given_category", "MajCatSeason")):
        macros[name + "Acc"] = fmt(get(ref, key, "accuracy"), scale=100)
    for key, name in (("price/global_median", "PriceGlobalMedian"), ("price/median_by_category", "PriceCatMedian"),
                      ("price/median_by_true_brand_and_category", "PriceOracle")):
        macros[name + "MdAPE"] = fmt(get(ref, key, "mdape_pct"))
        macros[name + "Within"] = fmt(get(ref, key, "within_25pct"), scale=100)

    best = get(price, "best") or {}
    macros["PriceBestMdAPE"] = fmt(get(best, "test", "mdape_pct"))
    macros["PriceBestWithin"] = fmt(get(best, "test", "within_25pct"), scale=100)
    macros["PriceBestSpearman"] = fmt(get(best, "test", "spearman"), 2)
    macros["PriceBestK"] = None if best.get("k") is None else str(best["k"])
    macros["PriceBestWeight"] = fmt(best.get("weight"), 1)
    run = get(price, "runs", best.get("run")) if best else None
    for key, name in (("knn_any_k5", "PriceKnnAnyKfive"), ("knn_same_category_k5", "PriceKnnSameKfive"),
                      ("head", "PriceHead"), ("fusion", "PriceFusion")):
        macros[name + "MdAPE"] = fmt(get(run, key, "test", "mdape_pct"))
        macros[name + "Within"] = fmt(get(run, key, "test", "within_25pct"), scale=100)
    frozen = get(price, "runs", "frozen_clip")
    macros["PriceFRKnnSameKfiveMdAPE"] = fmt(get(frozen, "knn_same_category_k5", "test", "mdape_pct"))
    macros["PriceFRKnnAnyKfiveMdAPE"] = fmt(get(frozen, "knn_any_k5", "test", "mdape_pct"))
    iv = get(run, "interval")
    macros["PriceIntervalCoverage"] = fmt(get(iv, "test_coverage"), scale=100)
    macros["PriceIntervalRatio"] = fmt(get(iv, "test_median_width_ratio"), 2)
    macros["PriceIntervalK"] = None if get(iv, "k") is None else str(get(iv, "k"))
    macros["PriceIntervalScale"] = fmt(get(iv, "scale"), 2)
    unc = get(iv, "uncalibrated")
    macros["PriceIntervalUncalCoverage"] = fmt(unc.get("test_coverage") if isinstance(unc, dict) else unc, scale=100)
    # The best price model against its own same-category comparables alone (paired product bootstrap).
    d = get(best, "test_mdape_difference", "vs_own_knn_same_category") or {}
    macros["PriceBestVsKnn"] = sfmt(d.get("diff"))
    ci = d.get("ci95") or [None, None]
    macros["PriceBestVsKnnLo"], macros["PriceBestVsKnnHi"] = sfmt(ci[0]), sfmt(ci[1])
    macros["PriceBestKnnSameMdAPE"] = fmt(get(run, "knn_same_category", "test", "mdape_pct"))
    # The category model that the demo serves (inference.choose_checkpoint: the ready fine-tuned category run with
    # the best validation score, which can become seed 1 or 2), with its own validation-chosen retrieval settings.
    served = demo_run()
    ftc = get(price, "runs", served)
    seed = re.search(r"_seed(\d+)", served)
    macros["PriceFTCatSeed"] = seed.group(1) if seed else "0"
    # 1 when the demo's run is also the best price model (the text then says so instead of contrasting them)
    macros["PriceBestIsDemo"] = "1" if best.get("run") == served and best.get("method") == "fusion" else "0"
    macros["PriceFTCatFusionMdAPE"] = fmt(get(ftc, "fusion", "test", "mdape_pct"))
    macros["PriceFTCatFusionWeight"] = fmt(get(ftc, "fusion", "weight"), 1)
    macros["PriceFTCatKnnK"] = None if get(ftc, "knn_same_category", "k") is None else str(get(ftc, "knn_same_category", "k"))
    macros["PriceFTCatIntervalCoverage"] = fmt(get(ftc, "interval", "test_coverage"), scale=100)
    macros["PriceFTCatIntervalK"] = None if get(ftc, "interval", "k") is None else str(get(ftc, "interval", "k"))
    macros["PriceFTCatIntervalScale"] = fmt(get(ftc, "interval", "scale"), 2)
    macros["PriceFTCatNSeeds"] = str(len(get(price, "seed_summary", "clip_vitb16_strong_category", "runs") or []) or 1)
    # Seed spread of the frozen families (all their test metrics) against the test-set uncertainty (the mean
    # 95% bootstrap half-width of brand and season accuracy), for the Statistics paragraph.
    spread = [(v["std"], max(v["values"]) - min(v["values"])) for f in ("frozen_image", "frozen_category")
              for v in (get(s, "families", f, "test") or {}).values() if isinstance(v, dict) and v.get("values")]
    macros["FRSeedStdMax"] = fmt(max(x[0] for x in spread)) if spread else None
    macros["FRSeedRangeMax"] = fmt(max(x[1] for x in spread)) if spread else None
    hw = get(s, "bootstrap", "mean_ci95_halfwidth") or {}
    macros["TestAccHalfWidth"] = fmt((hw["brand_acc"] + hw["season_acc"]) / 2) if {"brand_acc", "season_acc"} <= set(hw) else None
    # Which model the best price row is (it can change as seeds are exported): its family label and seed.
    best_run = best.get("source_run") or best.get("run")
    best_family = (analysis.family_of("finetune_" + best_run) or analysis.family_of(best_run)) if best_run else None
    macros["PriceBestModel"] = analysis.FAMILIES[best_family][0] if best_family else None
    seed = re.search(r"_seed(\d+)", best_run or "")
    macros["PriceBestSeed"] = (seed.group(1) if seed else "0") if best_run else None
    phrase = {"finetuned_image": "image-only fine-tuned model", "finetuned_category": "fine-tuned model with the category input",
              "frozen_image": "image-only frozen model", "frozen_category": "frozen model with the category input"}
    best_group = re.sub(r"_seed\d+", "", best.get("run") or "")
    n_best = len(get(price, "seed_summary", best_group, "runs") or []) or 1
    macros["PriceBestNSeeds"] = str(n_best) if best_run else None
    ss_mean = get(price, "seed_summary", best_group, best.get("method") or "", "mdape_pct", "mean")
    macros["PriceBestSeedMean"] = fmt(ss_mean) if ss_mean is not None else macros["PriceBestMdAPE"]
    macros["PriceBestValMdAPE"] = fmt(get(best, "val", "mdape_pct"))
    w = best.get("weight")
    macros["PriceBestWeightLittle"] = None if w is None else ("1" if w <= 0.2 else "0")  # "a little of its head"
    macros["PriceBestUsesCategory"] = None if not best_family else ("1" if best_family.endswith("category") else "0")
    # Which retrieval feature validation picked, over the runs that have a distinct FiLM-conditioned one.
    choice = [e.get("embedding") for e in (price.get("runs") or {}).values() if len(e.get("embedding_val_mdape") or {}) > 1]
    macros["PriceEmbChoices"] = str(len(choice))
    macros["PriceEmbFWins"] = str(sum(c == "feat" for c in choice))
    macros["PriceBestModelPhrase"] = (phrase[best_family] + ("" if macros["PriceBestSeed"] == "0" and n_best < 2 else
                                      f" (seed~{macros['PriceBestSeed']})")) if best_family in phrase else None
    # Same-category comparables with the seed-0 fine-tuned models' features (k chosen on validation).
    # (the mean over seeds once a model has several, as Table tab:price shows it).
    for run, prefix in (("clip_vitb16_strong_noinputs_category", "FTImg"), ("clip_vitb16_strong_category", "FTCat")):
        mean = get(price, "seed_summary", run, "knn_same_category", "mdape_pct", "mean")
        macros[f"Price{prefix}KnnSameMdAPE"] = fmt(mean if mean is not None else
                                                   get(price, "runs", run, "knn_same_category", "test", "mdape_pct"))
    # Where the best price model errs: top and bottom deciles of the true price, worst categories.
    deciles = get(price, "breakdown", "by_true_price_decile") or []
    if deciles:
        top, bottom = deciles[-1], deciles[0]
        macros["PriceTopDecileLow"] = f"{top['low']:,.0f}".replace(",", "{,}")
        macros["PriceTopDecileBias"] = fmt(abs(top["median_signed_pct"]), 0)
        macros["PriceBottomDecileBias"] = fmt(abs(bottom["median_signed_pct"]), 0)
    cats = get(price, "breakdown", "by_category") or {}
    big = sorted(((v["mdape_pct"], k) for k, v in cats.items() if v["n"] >= 30), reverse=True)[:3]
    if big:
        names = [k.lower().replace("&", "\\&") for _, k in big]
        macros["PriceWorstCategories"] = f"{names[0]}, {names[1]} and {names[2]}" if len(names) == 3 else ", ".join(names)

    # Paired product-level bootstrap of the key differences (points; negative MdAPE = better).
    names = {"finetuned_vs_frozen_category": "DiffFTvsFRCat", "finetuned_vs_frozen_image": "DiffFTvsFRImg",
             "category_vs_image_frozen": "DiffCatvsImgFR", "category_vs_image_finetuned": "DiffCatvsImgFT"}
    for key, name in names.items():
        for metric, m in (("brand_acc", "Brand"), ("season_acc", "Season"), ("price_mdape", "Price")):
            d = get(s, "bootstrap", "differences", key, metric)
            macros[f"{name}{m}"] = sfmt(get(d, "diff"))
            ci = get(d, "ci95") or [None, None]
            macros[f"{name}{m}Lo"], macros[f"{name}{m}Hi"] = sfmt(ci[0]), sfmt(ci[1])
            macros[f"{name}{m}Abs"] = fmt(abs(get(d, "diff"))) if get(d, "diff") is not None else None
            # 1 when the 95% interval excludes zero, so wording such as "no measurable change" follows the data
            macros[f"{name}{m}Sig"] = None if ci[0] is None else ("1" if ci[0] > 0 or ci[1] < 0 else "0")
    flags = [macros.get(f"DiffCatvsImg{w}{m}Sig") for w in ("FR", "FT") for m in ("Brand", "Season")]
    macros["CatInputAccNull"] = None if None in flags else ("1" if set(flags) == {"0"} else "0")
    for prefix, family in fam.items():
        se = get(s, "season", "families", family)
        macros[f"Season{prefix}WithinTwoHalves"] = fmt(get(se, "errors_within_two_halves", "mean"))
        macros[f"Season{prefix}WithinTwoHalvesChance"] = fmt(get(se, "errors_within_two_halves_if_uniform", "mean"))
        macros[f"Season{prefix}YearAccSummed"] = fmt(get(se, "year_accuracy_summed", "mean"))
        macros[f"Season{prefix}MeanAbsYearErr"] = fmt(get(se, "mean_abs_year_error", "mean"), 2)

    # Per-brand accuracy extremes of the main (fine-tuned + category) family, and Margiela frozen vs fine-tuned.
    for prefix, family in (("FTCat", "finetuned_category"), ("FRCat", "frozen_category")):
        rows = get(s, "per_brand", family) or []
        accs = {r["class"]: r["accuracy"]["mean"] for r in rows}
        if accs:
            best, worst = max(accs, key=accs.get), min(accs, key=accs.get)
            macros[f"PB{prefix}BestBrand"], macros[f"PB{prefix}BestAcc"] = best, fmt(accs[best])
            macros[f"PB{prefix}WorstBrand"], macros[f"PB{prefix}WorstAcc"] = worst, fmt(accs[worst])
        for brand, short in (("Maison Margiela", "Margiela"), ("Undercover", "Undercover"), ("Raf Simons", "Raf")):
            macros[f"PB{prefix}{short}Acc"] = fmt(accs.get(brand))
        prec = {r["class"]: r.get("precision") for r in rows}
        macros[f"PB{prefix}UndercoverPrec"] = fmt(prec.get("Undercover"), digits=0)
        # the houses whose accuracy does not rise with fine-tuning are named in the text; count them here
        if prefix == "FTCat":
            fr_acc = {r["class"]: r["accuracy"]["mean"] for r in (get(s, "per_brand", "frozen_category") or [])}
            macros["PBNoGainCount"] = str(sum(accs[c] <= fr_acc.get(c, -1) + 0.05 for c in accs)) if fr_acc else None

    # Accuracy by photo pose (1 front, 2 side, 3 back, 4 outfit shot).
    pose = load("pose_analysis.json") or {}
    for prefix, family in fam.items():
        # by view, not by image-id suffix: on products with 5-6 photos the outfit shot is suffix 5 or 6
        by = get(pose, "families", family, "view") or {}
        for p, word in (("front", "Front"), ("side", "Side"), ("back", "Back"), ("outfit", "Outfit")):
            for metric, m in (("brand_acc", "Brand"), ("price_mdape", "Price")):
                macros[f"Pose{prefix}{word}{m}"] = fmt(get(by, p, metric, "mean"))

    # Outfit shot minus front crop (view breakdown, paired product bootstrap), and the garment's share of the frame.
    for prefix, family in fam.items():
        d = get(pose, "families", family, "outfit_minus_front") or {}
        for metric, m in (("brand_acc", "Brand"), ("season_acc", "Season")):
            macros[f"Pose{prefix}OutfitMinusFront{m}"] = sfmt(get(d, metric, "diff"))
            ci = get(d, metric, "ci95") or [None, None]
            macros[f"Pose{prefix}OutfitMinusFront{m}Lo"], macros[f"Pose{prefix}OutfitMinusFront{m}Hi"] = sfmt(ci[0]), sfmt(ci[1])
    occ_target = get(load("occlusion.json") or {}, "mask_stats", "target", "view") or {}
    for view, word in (("front", "Front"), ("outfit", "Outfit")):
        macros[f"OccTargetArea{word}"] = fmt(get(occ_target, view, "target_pct"))

    # Multi-view: one random photo per product (the k = 1 point of the curve), to compare per product.
    for prefix, family in fam.items():
        one = get(s, "multiview", "families", family, "by_k", "1")
        macros[f"MV{prefix}OneViewBrandAcc"] = fmt(get(one, "brand_acc", "mean"))
        macros[f"MV{prefix}OneViewSeasonAcc"] = fmt(get(one, "season_acc", "mean"))

    # Frozen backbones (per-task linear probe; k-NN price, any category).
    base = load("baselines.json") or {}
    for bb, name in (("clip_vitb16", "CLIP"), ("dinov2_vits14", "DINO"), ("resnet50", "ResNet"),
                     ("fashionclip_vitb32", "FashionCLIP")):
        for task, t in (("brand", "Brand"), ("season", "Season")):
            macros[f"Probe{name}{t}Acc"] = fmt(get(base, "results", bb, task, "linear_probe", "test", "accuracy"), scale=100)
        macros[f"Knn{name}PriceMdAPE"] = fmt(get(base, "price", bb, "knn", "test", "mdape_pct"))
    # Fine-tuned + category minus the stronger frozen baseline (per-task linear probe on frozen CLIP).
    for task, t in (("brand", "Brand"), ("season", "Season")):
        ft = get(s, "families", "finetuned_category", "test", f"{task}_acc", "mean")
        probe = get(base, "results", "clip_vitb16", task, "linear_probe", "test", "accuracy")
        macros[f"FTvsProbe{t}"] = fmt(round(ft, 1) - round(100 * probe, 1)) if ft is not None and probe is not None else None

    # Zero-shot brand accuracy (prompt set chosen on validation).
    zs = load("zero_shot.json") or {}
    for bb, name in (("clip_vitb16", "CLIP"), ("laion_vitb32", "LAION"), ("fashionclip_vitb32", "FashionCLIP")):
        b = get(zs, "zero_shot", bb, "brand")
        sel = get(b, "selected", "image_only")
        macros[f"ZS{name}BrandAcc"] = fmt(get(b, "prompt_sets", sel, "test", "accuracy"), scale=100) if sel else None
        macros[f"ZS{name}BrandFone"] = fmt(get(b, "prompt_sets", sel, "test", "macro_f1"), scale=100) if sel else None

    # Synthetic label benchmark (development set seed 0, held-out set seed 3) and real label photos.
    labels = paths.RESULTS_DIR / "synthetic_labels"
    for fname, name in (("ocr_benchmark.json", "Dev"), ("ocr_benchmark_heldout.json", "Held")):
        o = load(fname, labels) or {}
        macros[f"OCR{name}CleanBrandCov"] = fmt(get(o, "clean", "brand", "coverage"), scale=100)
        macros[f"OCR{name}CleanBrandPrec"] = fmt(get(o, "clean", "brand", "precision"), scale=100)
        macros[f"OCR{name}CleanSeason"] = fmt(get(o, "clean", "date", "season_accuracy"), scale=100)
        macros[f"OCR{name}CorruptBrandCov"] = fmt(get(o, "all_corrupted", "brand", "coverage"), scale=100)
        macros[f"OCR{name}CorruptSeason"] = fmt(get(o, "all_corrupted", "date", "season_accuracy"), scale=100)
        macros[f"OCR{name}N"] = None if not o else str(o.get("n_images"))
    real = load("ocr.json", paths.RESULTS_DIR / "secondhand_labels") or {}
    macros["LabelOCRCoverage"] = fmt(real.get("ocr_coverage"), scale=100)
    macros["LabelOCRPrecision"] = fmt(real.get("ocr_precision"), scale=100)
    macros["LabelProbeAcc"] = fmt(get(real, "image_only", "accuracy"), scale=100)
    macros["LabelProbeOCRAcc"] = fmt(get(real, "ocr_then_image", "accuracy"), scale=100)
    ft = get(real, "ocr_then_finetuned", "clip_vitb16_strong") or {}
    macros["LabelFTAcc"] = fmt(get(ft, "image_only", "accuracy"), scale=100)
    macros["LabelFTOCRAcc"] = fmt(get(ft, "ocr_then_image", "accuracy"), scale=100)
    lb = load("baselines.json", paths.RESULTS_DIR / "secondhand_labels") or {}
    for bb, name in (("clip_vitb16", "CLIP"), ("dinov2_vits14", "DINO"), ("resnet50", "ResNet")):
        macros[f"Label{name}ProbeAcc"] = fmt(get(lb, "results", bb, "brand", "linear_probe", "test", "accuracy"), scale=100)

    # Robustness: clean and the mean over the six corruptions x severities 1-3.
    rob = load("robustness_final.json") or {}
    for run, prefix in (("heads_clip_vitb16", "FRCat"), ("clip_vitb16_strong_category", "FTCat"),
                        ("clip_vitb16_strong_noinputs_category", "FTImg")):
        r = get(rob, "runs", run) or {}
        for metric, m, scale in (("brand_accuracy", "Brand", 100), ("season_accuracy", "Season", 100),
                                 ("price_mdape_pct", "Price", 1)):
            macros[f"Rob{prefix}{m}Clean"] = fmt(get(r, "clean", "0", metric), scale=scale)
            vals = [v[metric] for c, sev in r.items() if c != "clean" for v in sev.values() if metric in v]
            macros[f"Rob{prefix}{m}Mean"] = fmt(sum(vals) / len(vals), scale=scale) if vals else None
            for c in ("blur", "jpeg", "dark"):
                macros[f"Rob{prefix}{m}{c.capitalize()}Three"] = fmt(get(r, c, "3", metric), scale=scale)

    # Occlusion study: accuracy under each condition and the paired change from the clean photo.
    occ = load("occlusion.json") or {}
    cond_names = {"clean": "Clean", "no_head": "NoHead", "no_shoes_legs": "NoShoes", "garment_only": "GarmentOnly",
                  "no_garment": "NoGarment"}
    for run, prefix in (("heads_clip_vitb16", "FRCat"), ("clip_vitb16_strong_category", "FTCat"),
                        ("clip_vitb16_strong_noinputs_category", "FTImg"),
                        ("clip_vitb16_strong_garmentonly_category", "GOCat")):
        for cond, cname in cond_names.items():
            m = get(occ, "runs", run, "conditions", cond, "metrics", "all")
            macros[f"Occ{prefix}{cname}Brand"] = fmt(get(m, "brand_accuracy"), scale=100)
            macros[f"Occ{prefix}{cname}Season"] = fmt(get(m, "season_accuracy"), scale=100)
            macros[f"Occ{prefix}{cname}Price"] = fmt(get(m, "price_mdape_pct"))
            macros[f"Occ{prefix}{cname}BrandChange"] = sfmt(get(m, "brand_change"), scale=100)
            macros[f"Occ{prefix}{cname}SeasonChange"] = sfmt(get(m, "season_change"), scale=100)
            # losses as positive numbers, for "costs X points"
            macros[f"Occ{prefix}{cname}BrandDrop"] = fmt(-get(m, "brand_change"), scale=100) if get(m, "brand_change") is not None else None
            macros[f"Occ{prefix}{cname}SeasonDrop"] = fmt(-get(m, "season_change"), scale=100) if get(m, "season_change") is not None else None
    for cond, cname in cond_names.items():
        # share of the person's (non-background) pixels that the condition removes, as in the table
        macros[f"Occ{cname}Removed"] = fmt(get(occ, "mask_stats", "conditions", cond, "all", "removed_person_pct"), 0)

    # Grad-CAM mass off the white backdrop (person + garment) at the default layer, 64 validation photos.
    for run, prefix in (("heads_clip_vitb16", "FR"), ("clip_vitb16_strong_category", "FT")):
        lc = get(load(f"explain_{run}.json") or {}, "layer_check_val") or {}
        layer = next((v for k, v in lc.items() if "(default)" in k), {})
        macros[f"Explain{prefix}Foreground"] = fmt(get(layer, "foreground_energy", "mean"), scale=100, digits=0)
        macros["ExplainForegroundArea"] = fmt(get(lc, "foreground_area", "mean"), scale=100, digits=0)
    cmp_ex = get(load("explain_clip_vitb16_strong_category_on_heads_clip_vitb16.json") or {}, "examples") or []
    macros["ExplainCmpN"] = str(len(cmp_ex)) if cmp_ex else None
    macros["ExplainCmpFTRight"] = str(sum(bool(e.get("correct")) for e in cmp_ex)) if cmp_ex else None
    # Fine-tuned runs of Table 1 whose selection score was highest at the last epoch (method.tex).
    fams = analysis.discover(RESULTS)
    ft_runs = [r for f in ("finetuned_image", "finetuned_category") for r in fams.get(f, {}).values()]
    macros["FTRuns"] = str(len(ft_runs))
    macros["FTRunsBestLast"] = str(sum(r.get("best_epoch") == r["config"].get("epochs") for r in ft_runs))
    for fam_key, prefix in (("finetuned_category", "FTCat"), ("finetuned_image", "FTImg")):
        vals = get(s, "families", fam_key, "test", "brand_acc", "values") or []
        macros[f"{prefix}BrandAccRange"] = fmt(max(vals) - min(vals)) if len(vals) > 1 else None
    # Seed pairs: runs with the same seed share their data order and augmentations, so the seed effect largely
    # cancels in the category-minus-image difference; d = image only minus category, per pair.
    def by_seed(fam_key):
        f = get(s, "families", fam_key) or {}
        return dict(zip(f.get("seeds") or [], get(f, "test", "brand_acc", "values") or []))
    cat, img = by_seed("finetuned_category"), by_seed("finetuned_image")
    d = [img[k] - cat[k] for k in sorted(set(cat) & set(img))]
    macros["FTBrandSeedPairs"] = str(len(d))
    macros["FTBrandSeedPairsImgAhead"] = str(sum(x > 0 for x in d))
    all_ahead = bool(d) and all(x > 0 for x in d)
    macros["FTBrandSeedPairDiffMin"] = fmt(min(d)) if all_ahead else None
    macros["FTBrandSeedPairDiffMax"] = fmt(max(d)) if all_ahead else None
    # Re-listed styles (scripts/twin_analysis.py): test photos whose style the training catalog also lists in another
    # colour at the same price, and the headline numbers with and without them.
    tw = load("twins.json") or {}
    if tw:
        macros["TwinPhotoShare"] = fmt(tw["twin_photos"] / tw["n_test_photos"], scale=100)
        macros["TwinProducts"] = str(tw["twin_products"])
    for sub, word in (("twin", "Twin"), ("no_twin", "NoTwin")):
        for fam, prefix in (("finetuned_category", "FTCat"), ("frozen_category", "FRCat")):
            for task, tname in (("brand", "Brand"), ("season", "Season")):
                macros[f"{word}{prefix}{tname}Acc"] = fmt(get(tw, "accuracy", fam, sub, task, "accuracy"), scale=100)
        pr = get(tw, "price", sub) or {}
        macros[f"Price{word}Best"] = fmt(pr.get("best_mdape_pct"))
        if sub == "no_twin":
            for task, tname in (("brand", "Brand"), ("season", "Season")):
                no = get(tw, "accuracy", "finetuned_category", "no_twin", task, "accuracy")
                al = get(tw, "accuracy", "finetuned_category", "all", task, "accuracy")
                macros[f"NoTwinGap{tname}"] = fmt(al - no, scale=100) if no is not None and al is not None else None
        macros[f"Price{word}Oracle"] = fmt(pr.get("oracle_mdape_pct"))
        macros[f"Price{word}Diff"] = sfmt(pr.get("difference"))
        ci = pr.get("difference_ci95") or [None, None]
        macros[f"Price{word}DiffLo"], macros[f"Price{word}DiffHi"] = sfmt(ci[0]), sfmt(ci[1])
        # 1 when the paired interval excludes zero (the text then says "beyond test noise" rather than "within it")
        macros[f"Price{word}DiffSig"] = None if ci[0] is None else ("1" if ci[0] > 0 or ci[1] < 0 else "0")
    # Low-level shortcut: the colour statistics of the image border predict the season (the backdrop is pure white,
    # so the signal is the fashion model and outfit where they touch the frame).
    sc = load("shortcuts.json") or {}
    macros["ShortcutBorderSeason"] = fmt(get(sc, "features", "border_colour", "season", "accuracy"), scale=100)
    macros["ShortcutThumbSeason"] = fmt(get(sc, "features", "thumbnail_8x8", "season", "accuracy"), scale=100)

    # Garment-only training (its own results JSON is evaluated on garment-only photos).
    go = load("finetune_clip_vitb16_strong_garmentonly_category.json") or {}
    macros["GOTrainBrandAcc"] = fmt(get(go, "test", "brand", "accuracy"), scale=100)
    macros["GOTrainSeasonAcc"] = fmt(get(go, "test", "season", "accuracy"), scale=100)
    macros["GOTrainPriceMdAPE"] = fmt(get(go, "test", "price", "mdape_pct"))
    # ... and against the model trained on full photos, both shown the same photos (paired group bootstrap).
    gc = load("occlusion_compare_clip_vitb16_strong_garmentonly_category__clip_vitb16_strong_category.json") or {}
    for cond, cname in (("garment_only", "GarmentOnly"), ("clean", "Clean")):
        for task, tname in (("brand", "Brand"), ("season", "Season")):
            d = get(gc, "conditions", cond, task)
            macros[f"GOvsFT{cname}{tname}"] = sfmt(get(d, "difference"), scale=100)
            macros[f"GOvsFT{cname}{tname}Abs"] = fmt(abs(get(d, "difference")), scale=100) if get(d, "difference") is not None else None
            ci = get(d, "difference_ci95") or [None, None]
            macros[f"GOvsFT{cname}{tname}Lo"], macros[f"GOvsFT{cname}{tname}Hi"] = sfmt(ci[0], scale=100), sfmt(ci[1], scale=100)
        d = get(gc, "conditions", cond, "price")  # MdAPE points, paired interval over the same resampled groups
        macros[f"GOvsFT{cname}Price"] = sfmt(get(d, "difference"))
        ci = get(d, "difference_ci95") or [None, None]
        macros[f"GOvsFT{cname}PriceLo"], macros[f"GOvsFT{cname}PriceHi"] = sfmt(ci[0]), sfmt(ci[1])

    # Runway transfer (Europeana catwalk photos of the eight shared houses; 9-way, Prada counts as wrong).
    rw = load("fashiongen_transfer.json", paths.RESULTS_DIR / "europeana_runway") or {}
    for run, prefix in (("heads_clip_vitb16_noinputs", "FRImg"), ("heads_clip_vitb16", "FRCat"),
                        ("clip_vitb16_strong_noinputs_category", "FTImg"), ("clip_vitb16_strong_category", "FTCat")):
        r = get(rw, "runs", run)
        macros[f"Runway{prefix}Brand"] = fmt(get(r, "9way", "accuracy"), scale=100)
        macros[f"Runway{prefix}BrandEight"] = fmt(get(r, "8way", "accuracy"), scale=100)
        for era, word in (("1990s", "Nineties"), ("2000s", "Aughts"), ("2010s", "Tens")):  # no digits in macro names
            macros[f"Runway{prefix}Brand{word}"] = fmt(get(r, "9way", "by_decade", era, "accuracy"), scale=100)
        # The table's "<2010" column: the 1990s (a few shows by two houses) pooled with the 2000s, per photo.
        early = [d for e in ("1990s", "2000s") if (d := get(r, "9way", "by_decade", e))]
        n_early = sum(d["n"] for d in early)
        macros[f"Runway{prefix}BrandEarly"] = (fmt(sum(d["n"] * d["accuracy"] for d in early) / n_early, scale=100)
                                               if n_early else None)
        macros[f"Runway{prefix}Season"] = fmt(get(r, "season_2014_2018", "accuracy"), scale=100)
    ftc = get(rw, "runs", "clip_vitb16_strong_category")
    macros["RunwaySeasonMajority"] = fmt(get(ftc, "season_2014_2018", "chance_majority"), scale=100)
    n = get(ftc, "season_2014_2018", "n_shows")
    macros["RunwaySeasonNShows"] = None if n is None else str(n)
    # Which catalog seasons the exact-season test covers (the runway photos end in 2016); eval_runway.py writes
    # this block from the manifest: {"seasons": {season: photos}, "first", "last", "n_seasons", "n_shows",
    # "brands", "vocabulary"}.
    sub = get(rw, "season_subset") or {}
    macros["RunwaySeasonFirst"], macros["RunwaySeasonLast"] = sub.get("first"), sub.get("last")
    macros["RunwaySeasonNSeasons"] = None if sub.get("n_seasons") is None else str(sub["n_seasons"])
    macros["RunwaySeasonNHouses"] = str(len(sub["brands"])) if sub.get("brands") else None
    # The frozen model's default answer on runway photos: it names Yohji Yamamoto for about half of them.
    frc = get(rw, "runs", "heads_clip_vitb16")
    macros["RunwayFRCatYohjiShare"] = fmt(get(frc, "9way", "predicted_share", "Yohji Yamamoto"), scale=100, digits=0)
    macros["RunwayFRCatYohjiRecall"] = fmt(get(frc, "9way", "by_brand", "Yohji Yamamoto", "accuracy"), scale=100)
    # The same test with every photo padded to a square instead of centre-cropped (head and feet kept):
    # eval_runway.py --pad, same JSON layout. Like the table's Padded column, only if scored on the same photos.
    rp = load("fashiongen_transfer_padded.json", paths.RESULTS_DIR / "europeana_runway") or {}
    if rp.get("manifest_fingerprint") != rw.get("manifest_fingerprint"):
        rp = {}
    for run, prefix in (("heads_clip_vitb16_noinputs", "FRImg"), ("heads_clip_vitb16", "FRCat"),
                        ("clip_vitb16_strong_noinputs_category", "FTImg"), ("clip_vitb16_strong_category", "FTCat")):
        r = get(rp, "runs", run)
        macros[f"RunwayPad{prefix}Brand"] = fmt(get(r, "9way", "accuracy"), scale=100)
        macros[f"RunwayPad{prefix}BrandEight"] = fmt(get(r, "8way", "accuracy"), scale=100)
        macros[f"RunwayPad{prefix}Season"] = fmt(get(r, "season_2014_2018", "accuracy"), scale=100)
    runs4 = ("heads_clip_vitb16_noinputs", "heads_clip_vitb16", "clip_vitb16_strong_noinputs_category",
             "clip_vitb16_strong_category")
    acc = [(get(rp, "runs", r, "9way", "accuracy"), get(rw, "runs", r, "9way", "accuracy")) for r in runs4]
    macros["RunwayPadBrandMaxMove"] = (fmt(max(abs(a - b) for a, b in acc), scale=100)
                                       if all(None not in ab for ab in acc) else None)
    his = [get(rp, "runs", r, "season_2014_2018", "ci95") for r in runs4]
    macros["RunwayPadSeasonHiMax"] = fmt(max(h[1] for h in his), scale=100) if all(his) else None
    macros["RunwayPadFRCatYohjiShare"] = fmt(get(rp, "runs", "heads_clip_vitb16", "9way", "predicted_share",
                                                 "Yohji Yamamoto"), scale=100, digits=0)
    macros["RunwayFTCatPradaShare"] = fmt(get(ftc, "9way", "predicted_share", "Prada"), scale=100, digits=0)
    any_run = next(iter(get(rw, "runs").values()), {}) if get(rw, "runs") else {}
    macros["RunwayNImages"] = f"{any_run['n_images']:,}" if any_run else None
    macros["RunwayNShows"] = str(any_run["n_shows"]) if any_run else None
    macros["RunwayNSeason"] = str(get(any_run, "season_2014_2018", "n")) if get(any_run, "season_2014_2018") else None
    n = get(any_run, "9way", "by_decade", "2010s", "n")
    macros["RunwayNTens"] = None if n is None else f"{n:,}"  # photos of the 2010s shows
    macros["RunwayMajorityShare"] = None
    if any_run:
        counts = get(any_run, "9way", "by_brand") or {}
        tot = sum(v["n"] for v in counts.values())
        macros["RunwayMajorityShare"] = fmt(max(v["n"] for v in counts.values()) / tot, scale=100) if tot else None

    missing = sorted(k for k, v in macros.items() if v is None)
    lines = ["% Generated by scripts/make_report_numbers.py from the result files; do not edit by hand."]
    lines += [f"\\newcommand{{\\{k}}}{{{MISSING if v is None else v}}}" for k, v in sorted(macros.items())]
    tmp = OUT.with_name(OUT.name + ".tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(OUT)
    print(f"wrote {OUT} ({len(macros)} macros, {len(missing)} not available yet)")
    if missing:
        print("missing:", ", ".join(missing))


if __name__ == "__main__":
    main()
