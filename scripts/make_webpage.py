"""Build the project webpage, docs/index.html, from the report's generated numbers and figures.

python scripts/make_webpage.py
Numbers come from reports/final/numbers.tex (scripts/make_report_numbers.py), so the page always agrees with
the report; figures are copied from reports/final/figures into docs/assets, and plots the page no longer shows
are removed from there. Only our own plots are used: the page shows no dataset images (Fashion-Gen is
licensed for research only), so docs/ (index.html, assets/, real_photos.md) can be served as is, e.g. by
GitHub Pages from the docs/ folder; docs/_config.yml keeps the team's progress notes off the site.

Text that depends on how far the experiments are is computed from the macros: the seed note (the remaining
fine-tuning seeds come in one model at a time), the best price model, the seasons of the runway season test,
the model trained on garment-only photos (shown once its paired comparison with the full-photo model exists)
and the claims that rest on intervals more seeds can move. The page is not written while a number it would
show is missing ("??" in numbers.tex) or LaTeX would leak into it.
"""

from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
NUMBERS = REPO / "reports" / "final" / "numbers.tex"
FIGURES = REPO / "reports" / "final" / "figures"
DOCS = REPO / "docs"
FIGS = ["confusion", "multiview", "price_scatter", "robustness", "occlusion", "synthetic_labels"]  # all the page shows
REPO_URL = "https://github.com/michaelyang-dev/Thrift_findr"
MISSING = "??"
CATEGORY_MODEL = "Fine-tuned CLIP + category"  # the model of the pipeline (and of the demo)
# \PriceBestModel (a model family's label in the report) as a noun phrase
MODEL_NOUN = {"Frozen CLIP, image only": "the image-only frozen model",
              "Frozen CLIP + category": "the frozen category model",
              "Fine-tuned CLIP, image only": "the image-only fine-tuned model",
              CATEGORY_MODEL: "the fine-tuned category model"}
WORDS = "zero one two three four five six seven eight nine".split()
# The model fine-tuned on garment-only photos, against the full-photo model on the same photos (paired).
GO_SHOWN = ("OccGOCatGarmentOnlyBrand", "OccGOCatGarmentOnlySeason", "GOvsFTGarmentOnlyBrand",
            "GOvsFTGarmentOnlyBrandLo", "GOvsFTGarmentOnlyBrandHi", "GOvsFTGarmentOnlySeason",
            "GOvsFTGarmentOnlySeasonLo", "GOvsFTGarmentOnlySeasonHi", "OccGOCatGarmentOnlyPrice", "OccFTCatCleanPrice",
            "GOvsFTGarmentOnlyBrandAbs", "OccFTCatGarmentOnlyBrandDrop", "PriceCatMedianMdAPE")
GO_CLEAN = ("OccGOCatCleanBrand", "OccGOCatCleanSeason", "GOvsFTCleanBrand", "GOvsFTCleanBrandLo",
            "GOvsFTCleanBrandHi", "GOvsFTCleanSeason", "GOvsFTCleanSeasonLo", "GOvsFTCleanSeasonHi")


class Macros(dict):
    """Macro name -> value as HTML text. Reading one as m[name] records it as shown on the page."""

    def __init__(self, values: dict[str, str]):
        super().__init__(values)
        self.used: set[str] = set()

    def __getitem__(self, name: str) -> str:
        self.used.add(name)
        return super().__getitem__(name)

    def have(self, *names: str) -> bool:
        """Whether all of these are available (without recording them as shown)."""
        return all(self.get(n, MISSING) != MISSING for n in names)


class Fields(dict):
    """The template's fields: the computed texts, then the macros."""

    def __init__(self, macros: Macros, computed: dict[str, str]):
        super().__init__(computed)
        self.macros = macros

    def __missing__(self, name: str) -> str:
        return self.macros[name]


def numbers() -> Macros:
    """Macro name -> value as HTML text ($-$ -> minus sign, {,} -> comma, \\& -> &amp;; MISSING if not
    available yet)."""
    out = {}
    for name, value in re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}$", NUMBERS.read_text(encoding="utf-8"),
                                  flags=re.M):
        v = value.replace("$-$", "\u2212").replace("$+$", "+").replace("{,}", ",").replace("\\&", "&amp;")
        out[name] = MISSING if "textbf{??}" in v else v
    return Macros(out)


def lower_first(s: str) -> str:
    return s[:1].lower() + s[1:]


def value(s: str) -> float:
    """A macro's number as numbers() gives it (minus sign U+2212, "+0.9", "1,340") as a float."""
    return float(s.replace("\u2212", "-").replace(",", ""))


def category_effect(m: Macros) -> str:
    """What the category input changes in the fine-tuned model (paired bootstrap over test products, category
    minus image only): worded as a finding only while the intervals support it, which more seeds can change."""
    def interval(name: str) -> tuple[float, float]:
        return value(m[name + "Lo"]), value(m[name + "Hi"])

    need = [f"DiffCatvsImgFT{t}{end}" for t in ("Brand", "Season", "Price") for end in ("", "Lo", "Hi")]
    if not m.have(*need):
        return " ".join(m[n] for n in need)  # never written: the missing numbers are reported instead
    brand, season, price = (interval(f"DiffCatvsImgFT{t}") for t in ("Brand", "Season", "Price"))
    if brand[0] <= 0 <= brand[1] and season[0] <= 0 <= season[1] and price[1] < 0:
        return (f"The category input does not measurably change house or season accuracy but improves the price "
                f"head ({m['DiffCatvsImgFTPrice']} MdAPE points): in a full-body outfit shot it says which garment "
                f"is being priced.")
    return (f"With the category input instead of the image alone, the fine-tuned model's house accuracy changes by "
            f"{m['DiffCatvsImgFTBrand']} points (95% interval {m['DiffCatvsImgFTBrandLo']} to "
            f"{m['DiffCatvsImgFTBrandHi']}), its season accuracy by {m['DiffCatvsImgFTSeason']} "
            f"({m['DiffCatvsImgFTSeasonLo']} to {m['DiffCatvsImgFTSeasonHi']}) and its price head's MdAPE by "
            f"{m['DiffCatvsImgFTPrice']} ({m['DiffCatvsImgFTPriceLo']} to {m['DiffCatvsImgFTPriceHi']})"
            + (f"; runs with the same seed share their data order and augmentations, and the image-only model's house "
               f"accuracy is higher in all {m['FTBrandSeedPairs']} seed pairs" if m.have("FTBrandSeedPairs")
               and m["FTBrandSeedPairs"] == m["FTBrandSeedPairsImgAhead"] and m["DiffCatvsImgFTBrandSig"] == "1" else "")
            + " (the intervals cover test-sample variation only).")


def word(n: str) -> str:
    return WORDS[int(n)] if n.isdigit() and int(n) < len(WORDS) else n


def seeds(n: int, more_to_come: bool) -> str:
    if n > 1:
        return f"mean of {n} training seeds"
    return "one training seed so far" if more_to_come else "one training seed"


def seed_note(m: Macros) -> str:
    """Which numbers average several training seeds, from the seed counts, so that it stays true while the
    remaining fine-tuning seeds come in: the category model's first, so for a while the two fine-tuned models
    have different counts (the report switches its wording the same way)."""
    def family(name: str, cat: int, img: int, more_to_come: bool) -> str:
        if cat == img:
            return f"{name} models: {seeds(cat, more_to_come)}"
        return f"{name} + category: {seeds(cat, more_to_come)}; {name}, image only: {seeds(img, more_to_come)}"

    ft_cat, ft_img = int(m["FTCatSeeds"]), int(m["FTImgSeeds"])
    note = (f"{family('frozen', int(m['FRCatSeeds']), int(m['FRImgSeeds']), False)}; "
            f"{family('fine-tuned', ft_cat, ft_img, True)}. The robustness, occlusion, Grad-CAM and runway results "
            "use the seed-0 run of each model")
    # Price numbers are never a seed mean: price_retrieval.py picks one run (and method) on validation, and the
    # demo serves the category run with the best validation score; say which runs they are once there are seeds.
    if m["PriceBestNSeeds"] != "1" or m["PriceBestSeed"] != "0":
        best = f"the seed-{m['PriceBestSeed']} run of {lower_first(m['PriceBestModel'])}, chosen on validation"
        if m["PriceBestIsDemo"] == "1":
            note += f"; the best price model, which the demo also serves, is {best}"
        else:
            note += (f"; the best price model is {best}, and the demo serves the category model's seed-"
                     f"{m['PriceFTCatSeed']} run, the best on validation")
    return note[:1].upper() + note[1:] + "."


def price_texts(m: Macros) -> dict[str, str]:
    """The best price model (\\PriceBestModel, which can change as more seeds are exported) in the stat card,
    the results table, the scatter caption and the pricing paragraph."""
    best = m["PriceBestModel"]
    noun = MODEL_NOUN.get(best, lower_first(best))
    weight = m["PriceBestWeight"]  # share of the price head; 0 and 1 are the comparables or the head alone
    if weight == "0.0":
        label, what = "comparables", f"the comparables of {noun}"
        how = f"uses the comparables of {noun}"
    elif weight == "1.0":
        label, what = "price head", f"the price head of {noun}"
        how = f"uses the price head of {noun}"
    else:
        label = "price head + same-category comparables"
        what = f"{noun}'s same-category comparables blended with its price head"
        how = f"blends the same-category comparables of {noun} with its price head (weight {weight} on the head)"
    rows = [f'<tr><td>{best}: {label}</td><td class="n">&ndash;</td><td class="n">&ndash;</td>'
            f'<td class="n">{m["PriceBestMdAPE"]}%</td></tr>']
    text = (f"Comparables work better within the item's category: with frozen CLIP features, the five most "
            f"similar training items of the same category give a median error of {m['PriceFRKnnSameKfiveMdAPE']}%, "
            f"those of any category {m['PriceFRKnnAnyKfiveMdAPE']}%. The best price model, chosen on validation, "
            f"{how}: a median error of <b>{m['PriceBestMdAPE']}%</b> ({m['PriceBestWithin']}% of items within 25% "
            f"of the retail price), "
            + ("better than" if m.have("PriceBestMdAPE", "PriceOracleMdAPE")
               and value(m["PriceBestMdAPE"]) < value(m["PriceOracleMdAPE"]) else "against")
            + f" looking up the median price of the item's <i>true</i> brand and category "
            f"({m['PriceOracleMdAPE']}%)."
            + (f" Most of that edge comes from the {m['TwinPhotoShare']}% of test photos whose style the catalog "
               f"also sells in another colour; on the other photos the difference is small ({m['PriceNoTwinBest']}% vs. "
               f"{m['PriceNoTwinOracle']}%), and an archive piece in a thrift store will rarely have such a twin."
               if m.have("TwinPhotoShare", "PriceNoTwinBest", "PriceNoTwinOracle") else "")
            + f" The comparables' spread gives a calibrated range that holds "
            f"{m['PriceIntervalCoverage']}% of test prices for a nominal 50%.")
    if best != CATEGORY_MODEL:  # the pipeline's own model, with the retrieval settings chosen for it
        rows.append(f'<tr><td>{CATEGORY_MODEL}: price head + same-category comparables</td><td class="n">&ndash;</td>'
                    f'<td class="n">&ndash;</td><td class="n">{m["PriceFTCatFusionMdAPE"]}%</td></tr>')
        text += (f" The fine-tuned category model of the pipeline above reaches {m['PriceFTCatFusionMdAPE']}% with "
                 f"its own retrieval settings, and its range holds {m['PriceFTCatIntervalCoverage']}% of test "
                 f"prices.")
    return {"price_card": f"best price model: {lower_first(best)}", "price_rows": "\n".join(rows),
            "price_scatter": what, "price_text": text}


def runway_season(m: Macros) -> str:
    """The exact-season test covers only the runway seasons inside the catalog's nine (SS2014-SS2016: the
    runway photos end in 2016); their range is named once eval_runway.py writes it."""
    if m.have("RunwaySeasonFirst", "RunwaySeasonLast"):
        shows = f"shows from {m['RunwaySeasonFirst']} to {m['RunwaySeasonLast']}"
        if m.have("RunwaySeasonNSeasons"):
            shows += f" ({word(m['RunwaySeasonNSeasons'])} of the catalog's nine seasons)"
    else:
        shows = "shows that fall in the catalog's seasons"
    return (f"On the {m['RunwayNSeason']} photos of the {m['RunwaySeasonNShows']} {shows}, the exact season is "
            f"right only {m['RunwayFTCatSeason']}% of the time for the fine-tuned model and {m['RunwayFRCatSeason']}% "
            f"for the frozen one (always guessing their most common season: {m['RunwaySeasonMajority']}%).")


def runway_padded(m: Macros) -> str:
    """The rerun with every photo padded to a square (head and feet kept), once it exists."""
    if not m.have("RunwayPadFTCatBrand", "RunwayPadFRCatBrand", "RunwayPadFTCatSeason"):
        return ""
    return (f" Padding the photos to a square instead of centre-cropping them, so that head and feet stay in view, "
            f"leaves the house accuracy where it was ({m['RunwayPadFTCatBrand']}% fine-tuned, "
            f"{m['RunwayPadFRCatBrand']}% frozen) and the fine-tuned model&rsquo;s season at "
            f"{m['RunwayPadFTCatSeason']}%: the crop is not the reason.")


def garment_only(m: Macros) -> str:
    """The model fine-tuned on garment-only photos, once its paired comparison exists (numbers only)."""
    if not m.have(*GO_SHOWN):
        return ""

    def diff(name: str) -> str:
        return f"{m[name]} points (95% interval {m[name + 'Lo']} to {m[name + 'Hi']})"

    text = (f"<p><b>Trained on garment-only photos.</b> Fine-tuned with the same recipe on garment-only versions "
            f"of the training photos, a model names the house of {m['OccGOCatGarmentOnlyBrand']}% and the season of "
            f"{m['OccGOCatGarmentOnlySeason']}% of the garment-only test photos, against "
            f"{m['OccFTCatGarmentOnlyBrand']}% and {m['OccFTCatGarmentOnlySeason']}% for the model trained on full "
            f"photos: a paired difference (garment-only minus full-photo model) of {diff('GOvsFTGarmentOnlyBrand')} for the house and "
            f"{diff('GOvsFTGarmentOnlySeason')} for the season.")
    if m.have(*GO_CLEAN):
        text += (f" On the full test photos it gets {m['OccGOCatCleanBrand']}% house and {m['OccGOCatCleanSeason']}% "
                 f"season accuracy, against {m['OccFTCatCleanBrand']}% and {m['OccFTCatCleanSeason']}%: a paired "
                 f"difference of {diff('GOvsFTCleanBrand')} and {diff('GOvsFTCleanSeason')}.")
    text += (f" So a good part of the full-photo model&rsquo;s house drop on garment-only photos "
             f"({m['GOvsFTGarmentOnlyBrandAbs']} of its {m['OccFTCatGarmentOnlyBrandDrop']} points, from unrounded accuracies) came from the "
             f"unfamiliar input, or from garment cues that a model seeing the whole photo never had to learn, and the "
             f"garment carries most of the price (MdAPE {m['OccGOCatGarmentOnlyPrice']}% from "
             f"the garment alone, {m['OccFTCatCleanPrice']}% from the full photo, {m['PriceCatMedianMdAPE']}% for the "
             f"category&rsquo;s median price), but little of the season: most of the season signal lies outside the "
             f"garment, in the photo shoot.")
    return text + "</p>"


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Thrift Findr</title>
<meta name="description" content="Recognizing the house, season and value of archive garments from a photo.">
<style>
:root {{ --ink:#1c1c1c; --muted:#6b6b6b; --rust:#b5462e; --line:#e4e2de; --card:#f5f4f2; --bg:#ffffff; }}
@media (prefers-color-scheme: dark) {{
  :root {{ --ink:#ecebe8; --muted:#a3a19c; --rust:#e0734f; --line:#34322f; --card:#232220; --bg:#161514; }}
}}
* {{ box-sizing: border-box; }}
body {{ margin:0; background:var(--bg); color:var(--ink);
  font:16px/1.6 -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif; }}
main {{ max-width: 980px; margin: 0 auto; padding: 0 20px 64px; }}
header {{ padding: 64px 0 28px; border-bottom: 1px solid var(--line); }}
h1 {{ font-size: 44px; line-height: 1.1; margin: 0 0 8px; letter-spacing: -0.5px; }}
h2 {{ font-size: 24px; margin: 48px 0 12px; }}
.lede {{ font-size: 19px; color: var(--muted); margin: 0 0 16px; max-width: 760px; }}
.meta a, a {{ color: var(--rust); text-decoration: none; }}
a:hover {{ text-decoration: underline; }}
.houses {{ color: var(--muted); font-size: 14px; }}
.stats {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 14px; margin: 28px 0 8px; }}
.stat {{ background: var(--card); border-radius: 10px; padding: 18px; }}
.stat b {{ display:block; font-size: 34px; color: var(--rust); line-height: 1.1; }}
.stat span {{ font-size: 14px; color: var(--muted); }}
figure {{ margin: 18px 0; }}
figure img {{ width: 100%; height: auto; background: #fff; border-radius: 8px; border: 1px solid var(--line); }}
figcaption {{ font-size: 14px; color: var(--muted); margin-top: 6px; }}
.two {{ display:grid; grid-template-columns: 1fr 1fr; gap: 22px; align-items: start; }}
@media (max-width: 720px) {{ .two {{ grid-template-columns: 1fr; }} h1 {{ font-size: 34px; }} }}
table {{ border-collapse: collapse; width: 100%; font-size: 15px; }}
th, td {{ text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--line); }}
td.n, th.n {{ text-align: right; font-variant-numeric: tabular-nums; }}
.flow {{ display:flex; flex-wrap: wrap; gap: 8px; align-items: center; margin: 14px 0; font-size: 14px; }}
.flow div {{ background: var(--card); border-radius: 8px; padding: 8px 12px; }}
.flow .dark {{ background: var(--ink); color: var(--bg); }}
.flow i {{ color: var(--muted); font-style: normal; }}
footer {{ margin-top: 56px; padding-top: 18px; border-top: 1px solid var(--line); font-size: 13px; color: var(--muted); }}
</style>
</head>
<body>
<main>
<header>
  <h1>Thrift Findr</h1>
  <p class="lede">Recognizing the house, season and value of archive garments from a photo and its category,
  with comparable catalog items and a label reader.</p>
  <p class="meta">Alex Ryan &middot; Michael Yang &middot; course final project &middot;
  <a href="{repo}">code</a> &middot; report and slides: LaTeX source in <code>reports/final/</code> (the compiled
  PDFs are not public because some figures show Fashion-Gen photos)</p>
  <p class="houses">Comme des Gar&ccedil;ons &middot; Maison Margiela &middot; Undercover &middot; Yohji Yamamoto &middot;
  Junya Watanabe &middot; Issey Miyake &middot; Helmut Lang &middot; Raf Simons &middot; Prada</p>
</header>

<div class="stats">
  <div class="stat"><b>{FTCatBrandAcc}%</b><span>house out of nine (frozen CLIP: {FRCatBrandAcc}%)</span></div>
  <div class="stat"><b>{FTCatSeasonAcc}%</b><span>season out of nine, SS2014&ndash;SS2018 (frozen: {FRCatSeasonAcc}%)</span></div>
  <div class="stat"><b>{MVFTCatBrandAcc}%</b><span>house with all photos of a product ({MVFTCatSeasonAcc}% season)</span></div>
  <div class="stat"><b>{PriceBestMdAPE}%</b><span>median error of the retail-price estimate ({price_card})</span></div>
</div>
<p style="font-size:14px;color:var(--muted)">Fashion-Gen test split (2,708 photos of 651 products). {seed_note}
Prices are original retail prices (MSRP), not resale values.</p>

<h2>What it does</h2>
<div class="flow">
  <div>photo(s) + category</div><i>&rarr;</i><div class="dark">CLIP ViT-B/16 + FiLM(category)</div><i>&rarr;</i>
  <div>house &middot; season &middot; price</div><i>+</i><div>5 most similar catalog items</div>
</div>
<div class="flow">
  <div>label photo</div><i>&rarr;</i><div class="dark">OCR + date-code parser</div><i>&rarr;</i><div>brand / date confirmation</div>
</div>
<p>Collecting resale listings automatically is not possible (resale sites block it), so we use an 18,959-photo
subset of <b>Fashion-Gen</b> (SSENSE catalog photos of nine archive houses with their selling season and retail
price; 13,542 of them for training), split so that no product (or shared photo) is in more than one split. A CLIP
ViT-B/16 is fine-tuned with one head per task; the garment category conditions the features through FiLM. Prices
also come from <b>comparables</b>: the most similar training items of the same category, as a reseller would price
an item.</p>

<h2>Results</h2>
<table>
<tr><th>Model</th><th class="n">House</th><th class="n">Season</th><th class="n">Price error (MdAPE)</th></tr>
<tr><td>Most common for the category (no image)</td><td class="n">{MajCatBrandAcc}%</td><td class="n">{MajCatSeasonAcc}%</td><td class="n">{PriceCatMedianMdAPE}%</td></tr>
<tr><td>Frozen CLIP + category (midterm)</td><td class="n">{FRCatBrandAcc}%</td><td class="n">{FRCatSeasonAcc}%</td><td class="n">{FRCatPriceMdAPE}%</td></tr>
<tr><td>Fine-tuned CLIP, image only</td><td class="n">{FTImgBrandAcc}%</td><td class="n">{FTImgSeasonAcc}%</td><td class="n">{FTImgPriceMdAPE}%</td></tr>
<tr><td><b>Fine-tuned CLIP + category</b></td><td class="n">{FTCatBrandAcc}%</td><td class="n">{FTCatSeasonAcc}%</td><td class="n">{FTCatPriceMdAPE}%</td></tr>
{price_rows}
</table>
<p>{category_effect}</p>

<div class="two">
<figure><img src="assets/confusion.png" alt="Confusion matrices of house and season predictions">
<figcaption>Confusions: Junya Watanabe (a Comme des Gar&ccedil;ons line) is taken for Comme des Gar&ccedil;ons;
Issey Miyake and Yohji Yamamoto are confused both ways, and so are Maison Margiela and Helmut Lang; Undercover and
Maison Margiela are the most common wrong answers. Of the season errors, {SeasonFTCatWithinTwoHalves}% are within a
year.</figcaption></figure>
<figure><img src="assets/multiview.png" alt="Accuracy as more photos of a product are combined">
<figcaption>Combining several photos of an item helps: {MVFTCatOneViewBrandAcc}% &rarr; {MVFTCatBrandAcc}% house
accuracy per product.</figcaption></figure>
</div>

<h2>Pricing by comparables</h2>
<div class="two">
<figure><img src="assets/price_scatter.png" alt="Predicted versus true retail price">
<figcaption>Predicted vs. true retail price (MSRP) of the test items for the best price model ({price_scatter}), log
scales; dashed: &plusmn;25%.</figcaption></figure>
<div><p>{price_text}</p></div>
</div>

<h2>More robust to simulated phone-photo corruptions</h2>
<figure><img src="assets/robustness.png" alt="Accuracy under blur, glare, rotation, perspective, JPEG and low light">
<figcaption>Averaged over six corruptions and three severities, the house accuracy of fine-tuned + category goes from
{RobFTCatBrandClean}% to {RobFTCatBrandMean}%, that of frozen CLIP + category (its seed-0 heads) from
{RobFRCatBrandClean}% to {RobFRCatBrandMean}% (one run each). The fine-tuned models were trained with augmentations
of the same kinds, so the gap cannot be credited to fine-tuning alone.</figcaption></figure>

<h2>Does the model look at the garment?</h2>
<div class="two">
<figure><img src="assets/occlusion.png" alt="Accuracy when parts of the photo are removed">
<figcaption>A clothes parser segments every test photo; we repaint the head, the shoes and legs, everything but the
garment, or the garment itself in the studio colour.</figcaption></figure>
<div><p>Not enough. With the garment painted out the fine-tuned model still gets the season right
<b>{OccFTCatNoGarmentSeason}%</b> of the time. With only the garment it falls to <b>{OccFTCatGarmentOnlySeason}%</b>,
no better than the colour of the photo's border alone predicts ({ShortcutBorderSeason}%; on the white backdrop that
cue is the fashion model and outfit where they touch the frame, which garment-only photos paint out); a lone garment on a blank background is also out of distribution for a model that has only seen garments on
people, so this drop overstates how little the garment tells. Without the fashion model's head, season accuracy
drops to {OccFTCatNoHeadSeason}%. The <b>season is read from the catalog's photo shoot</b>, the house partly too,
cues a garment on a hanger does not have. Grad-CAM agrees only in part: on 64 validation photos, the fine-tuned
model's maps for its predicted house put {ExplainFTForeground}% of their mass on the person and garment, which fill
about {ExplainForegroundArea}% of the photo (frozen: {ExplainFRForeground}%).</p></div>
</div>
{garment_only}

<h2>Out of the catalog: runway photos</h2>
<p>On {RunwayNImages} real runway photos of eight of the nine houses (Europeana, late 1990s to 2010s), the
catalog-trained models barely beat always naming the most common house: <b>{RunwayFTCatBrand}%</b> (fine-tuned)
and {RunwayFRCatBrand}% (frozen) against {RunwayMajorityShare}%. {runway_season}{runway_padded} The models learned the catalog as
much as the clothes.</p>

<h2>Reading the label</h2>
<div class="two">
<div><p>On the 332 test photos of real second-hand labels (11 high-street brands), OCR names the brand for
{LabelOCRCoverage}% of the labels and {ocr_precision}; letting it override the image model lifts the brand accuracy
of a CLIP ViT-B/16 fine-tuned on the training split of the same label dataset from {LabelFTAcc}% to
{LabelFTOCRAcc}%. For the archive houses we also decode
printed date codes (the &ldquo;AD&rdquo; year and season letter of Comme des Gar&ccedil;ons and Junya Watanabe, Margiela,
Undercover and, mostly as candidate seasons, Yohji Yamamoto).
On rendered labels (held-out set) the reader names the house for {OCRHeldCleanBrandCov}% of clean labels at
{OCRHeldCleanBrandPrec}% precision and decodes the exact season for {OCRHeldCleanSeason}% of dated care tags; real
archive labels are still to be tested.</p></div>
<figure><img src="assets/synthetic_labels.png" alt="Rendered labels and what the reader extracted">
<figcaption>Rendered labels from the development set, on which the reader's rules were developed, and what the
reader extracted; the rendered-label numbers in the text come from a separate held-out set.</figcaption></figure>
</div>

<h2>Limitations and next steps</h2>
<ul>
<li>Catalog photos are not thrift-store photos, and the model relies on the photo shoot; next: our own labelled
thrift-store photos (an evaluation harness, <code>scripts/eval_real.py</code>, and a photo guide,
<code>docs/real_photos.md</code>, are ready){garment_only_next}.</li>
<li>Retail price (MSRP) is not resale value; next: resale prices from sold listings.</li>
<li>The season is when SSENSE sold an item (2014&ndash;2018), not when it was made; printed date codes on labels are
the better signal for older pieces.</li>
</ul>

<footer>Fashion-Gen (Rostamzadeh et al. 2018) is licensed for non-commercial research; this page shows no dataset
images. Code: <a href="{repo}">{repo}</a>.</footer>
</main>
</body>
</html>
"""


def build(m: Macros) -> str:
    """The page's HTML from the macros."""
    go = garment_only(m)
    # as the report's conclusion: a next step until its results are shown, then a result
    go_next = (" and testing the garment-only model on real photos of a garment on its own" if go
               else " and training on garment-only photos (a first experiment is under way)")
    computed = {"repo": REPO_URL, "seed_note": seed_note(m), "runway_season": runway_season(m), "runway_padded": runway_padded(m),
                "category_effect": category_effect(m), "garment_only": go, "garment_only_next": go_next,
                "ocr_precision": ("is never wrong when it does" if m["LabelOCRPrecision"] == "100.0"
                                  else f"is right {m['LabelOCRPrecision']}% of the time when it does"),
                **price_texts(m)}
    html = PAGE.format_map(Fields(m, computed))
    return html.replace("``", "&ldquo;").replace("''", "&rdquo;")


def problems(html: str, m: Macros) -> list[str]:
    """Why the page must not be written: numbers it shows that are not available yet, LaTeX left in it, or
    plots it shows that FIGS does not copy."""
    out = []
    missing = sorted(n for n in m.used if m.get(n) == MISSING)
    if missing:
        out.append("numbers not available yet: " + ", ".join(missing))
    elif MISSING in html:
        out.append(f"'{MISSING}' in the page")
    leaks = sorted(set(re.findall(r"\\[A-Za-z]+|\\.|\$", html)))
    if leaks:
        out.append("LaTeX in the page: " + " ".join(leaks))
    shown = set(re.findall(r'src="assets/([\w-]+)\.png"', html))
    if shown != set(FIGS):
        out.append(f"the page shows {sorted(shown)} but FIGS copies {sorted(FIGS)}")
    for name in FIGS:
        if not (FIGURES / f"{name}.png").exists() and not (DOCS / "assets" / f"{name}.png").exists():
            out.append(f"figure missing: {FIGURES / name}.png")
    return out


def main() -> None:
    m = numbers()
    html = build(m)
    bad = problems(html, m)
    if bad:
        print("docs/index.html not written:\n  " + "\n  ".join(bad), file=sys.stderr)
        raise SystemExit(1)
    assets = DOCS / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    for name in FIGS:
        src = FIGURES / f"{name}.png"
        if src.exists():
            shutil.copy2(src, assets / src.name)
        else:
            print(f"warning: {src} is missing; keeping the copy in {assets}", file=sys.stderr)
    stale = sorted(p for p in assets.glob("*.png") if p.stem not in FIGS)
    for p in stale:
        p.unlink()
    (DOCS / "index.html").write_text(html, encoding="utf-8")
    pending = [what for what, shown in (
        ("garment-only training (until its paired comparison exists)", m.have(*GO_SHOWN)),
        ("the runway season range (until eval_runway.py writes it)", m.have("RunwaySeasonFirst", "RunwaySeasonLast")))
        if not shown]
    print(f"wrote {DOCS / 'index.html'}" + (f"; removed unused {', '.join(p.name for p in stale)}" if stale else "")
          + (f"; not shown yet: {'; '.join(pending)}" if pending else ""))


if __name__ == "__main__":
    main()
