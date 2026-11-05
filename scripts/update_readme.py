"""Rewrite the results block of README.md from reports/final/numbers.tex, like the report, slides and webpage.

python scripts/update_readme.py

Replaces everything between the lines <!-- results:start --> and <!-- results:end --> with the results table
and the key findings, built from the macros (scripts/make_report_numbers.py), so the README never shows
numbers the report does not (dataset counts are typed, as in data.tex). Leaves the README untouched (exit 1) if a number it needs is not available.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_webpage  # noqa: E402  (its macro parser: one place that reads numbers.tex for non-LaTeX output)

README = Path(__file__).resolve().parents[1] / "README.md"
START, END = "<!-- results:start -->", "<!-- results:end -->"


def block(m) -> str:
    def seeds(n: str) -> str:
        return "one training seed so far" if int(n) < 2 else f"mean of {n} seeds"

    ft_note = (f"Fine-tuned models: {seeds(m['FTCatSeeds'])}" if m["FTCatSeeds"] == m["FTImgSeeds"] else
               f"Fine-tuned + category: {seeds(m['FTCatSeeds'])}; image only: {seeds(m['FTImgSeeds'])}")
    lines = [
        f"## Results (Fashion-Gen test split: 2,708 photos of 651 products)",
        "",
        "| Model | Brand acc. (9 houses) | Season acc. (9 seasons) | MSRP median error |",
        "|---|---|---|---|",
        f"| No image, most common for the category | {m['MajCatBrandAcc']}% | {m['MajCatSeasonAcc']}% | "
        f"{m['PriceCatMedianMdAPE']}% |",
        f"| Frozen CLIP ViT-B/16 + category (midterm, {m['FRCatSeeds']} seeds) | {m['FRCatBrandAcc']}% | "
        f"{m['FRCatSeasonAcc']}% | {m['FRCatPriceMdAPE']}% |",
        f"| **Fine-tuned CLIP ViT-B/16 + category** | **{m['FTCatBrandAcc']}%** | **{m['FTCatSeasonAcc']}%** | "
        f"{m['FTCatPriceMdAPE']}% |",
        f"| ... per product, all its photos averaged (651 products; one random photo: {m['MVFTCatOneViewBrandAcc']}% / "
        f"{m['MVFTCatOneViewSeasonAcc']}%) | {m['MVFTCatBrandAcc']}% | {m['MVFTCatSeasonAcc']}% | "
        f"{m['MVFTCatPriceMdAPE']}% |",
        f"| Price head + same-category comparables ({make_webpage.lower_first(m['PriceBestModel'])}"
        + (f", seed {m['PriceBestSeed']}, chosen on validation; mean over its seeds: {m['PriceBestSeedMean']}%"
           if int(m["PriceBestNSeeds"]) > 1 else "") + f") | | | **{m['PriceBestMdAPE']}%** |",
        "",
        f"{ft_note}; see the report for intervals, per-house results, calibration and robustness. The category "
        + ("input does not measurably change brand or season accuracy but improves price" if m["CatInputAccNull"] == "1"
           else (f"input lowers fine-tuned house accuracy by about {m['DiffCatvsImgFTBrandAbs']} points (in every seed pair) "
                 "but improves price" if m["DiffCatvsImgFTBrandSig"] == "1" else
                 "input changes brand and season accuracy little but improves price"))
        + ", most of all on full-body "
        f"outfit shots (MdAPE {m['PoseFTImgOutfitPrice']}% -> {m['PoseFTCatOutfitPrice']}%), where it tells the model "
        f"which garment is being priced. {m['TwinPhotoShare']}% of the test photos show a style that the training "
        f"catalog also sells in another colour; without them the fine-tuned model scores {m['NoTwinFTCatBrandAcc']}% "
        f"(house) and {m['NoTwinFTCatSeasonAcc']}% (season), and the comparables' edge over the true house and "
        f"category's median price mostly disappears ({m['PriceNoTwinBest']}% vs. {m['PriceNoTwinOracle']}%).",
        "",
        "What the model reads, and where it fails (seed-0 models, as in the report's occlusion and runway tests):",
        "",
        f"- **The season comes mostly from the photo shoot, not the garment.** With the garment painted out, the "
        f"fine-tuned model still gets the season right {m['OccFTCatNoGarmentSeason']}% of the time (full photo: "
        f"{m['OccFTCatCleanSeason']}%); with only the garment, "
        f"{m['OccFTCatGarmentOnlySeason']}% (no image: {m['MajCatSeasonAcc']}%).",
    ]
    if m.have("OccGOCatGarmentOnlyBrand", "OccGOCatGarmentOnlySeason", "OccGOCatGarmentOnlyPrice"):
        lines.append(f"- **Trained on garment-only photos**, the same recipe names the house {m['OccGOCatGarmentOnlyBrand']}% "
                     f"of the time from the garment alone, prices it with a {m['OccGOCatGarmentOnlyPrice']}% median "
                     f"error, but gets the season only {m['OccGOCatGarmentOnlySeason']}%.")
    if m.have("RunwayFTCatBrand", "RunwayMajorityShare"):
        lines.append(f"- **On real runway photos** of eight of the houses the catalog-trained models barely beat always "
                     f"naming the most common house ({m['RunwayFTCatBrand']}% vs. {m['RunwayMajorityShare']}%).")
    return "\n".join(lines)


def main() -> int:
    m = make_webpage.numbers()
    try:
        new = block(m)
    except KeyError as e:
        print(f"README not updated: missing macro {e}")
        return 1
    if make_webpage.MISSING in new:
        print("README not updated: a number it shows is not available yet")
        return 1
    text = README.read_text(encoding="utf-8")
    if START not in text or END not in text:
        print(f"README not updated: markers {START} / {END} not found")
        return 1
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    README.write_text(head + START + "\n" + new + "\n" + END + tail, encoding="utf-8")
    print("updated", README)
    return 0


if __name__ == "__main__":
    sys.exit(main())
