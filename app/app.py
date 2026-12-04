"""Thrift Findr demo: photos of a second-hand garment and its category (plus label close-ups, optionally) ->
likely brand, season and original retail price, the most similar catalog items, and what the label says.

python app/app.py [--checkpoint PATH] [--port 7860] [--share] [--no-ocr]

The model and its retrieval index load once at start-up (thriftfindr.inference.ThriftFindr; by default the
run with the best validation score among those whose results are complete, else the frozen-CLIP heads). Run
it locally: the comparables are Fashion-Gen training images, which are for research only, so the app must
not be deployed publicly (see app/README.md).
"""

from __future__ import annotations

import argparse
import html

import gradio as gr
import pandas as pd

from thriftfindr import paths
from thriftfindr.inference import AUTO_CATEGORY, DATE_MIN_CONFIDENCE, ThriftFindr, friendly, season_key

SAMPLES = paths.REPO_ROOT / "samples" / "raw"
BACKBONE_NAMES = {"clip_vitb16": "CLIP ViT-B/16 (Radford et al. 2021)",
                  "dinov2_vits14": "DINOv2 ViT-S/14 (Oquab et al. 2024)", "resnet50": "ResNet-50 (He et al. 2016)",
                  "fashionclip_vitb32": "FashionCLIP 2.0 (Chia et al. 2022)"}
SELECTION = {"explicit": "given with --checkpoint", "default": "best validation score among the complete runs",
             "fallback": "fallback: no run has all its result files yet"}


def _backbone(finder) -> str:
    return BACKBONE_NAMES.get(finder.backbone, finder.backbone)


def _season_span(finder) -> tuple[str, str]:
    seasons = sorted(finder.classes["season"], key=season_key)
    return seasons[0], seasons[-1]


def how_it_works(finder: ThriftFindr) -> str:
    """The method, as used by this model and its settings."""
    r = finder.retrieval
    encoder = f"{_backbone(finder)}, " + ("kept frozen as pretrained" if finder.frozen else "fine-tuned")
    first, last = _season_span(finder)
    n_brands = len(finder.classes["brand"])
    if "category" in finder.inputs:
        category = "The garment category you pick conditions the image feature (FiLM: each category scales and shifts it). "
    else:
        category = "This model does not take the category; the app uses it only to choose the comparables. "
    calibrated = ("temperature-calibrated on the validation split" if finder.temperature_source == "final_summary.json"
                  else "not recalibrated (there are no calibration temperatures for this run)")
    if r.get("coverage"):
        interval = (f"scaled on the validation split so that it held the true price for {100 * r['coverage']:.0f}% "
                    "of the items")
    else:
        interval = "as is (not calibrated for this run)"
    embedding = "image embeddings" if r["embedding"] == "feat" else "image embeddings after the category FiLM"
    return f"""
**Brand, season and price.** Each photo is resized and centre-cropped to a square (shown under "What the model
sees") and passed through {encoder}. The model was trained on {len(finder.catalog):,} Fashion-Gen (SSENSE
catalog) photos of {n_brands} archive houses. {category}One linear head per task then predicts the brand, the
season ({first} to {last}) and the retail price. With several photos the predictions are averaged. The
probabilities are {calibrated}, and a year's probability is the sum of its seasons' probabilities.

**Comparables.** The price is also estimated the way a reseller would. The app finds the {r['k']} most
similar training photos of the same category (cosine similarity of the {embedding}) and takes the
similarity-weighted geometric mean of their prices. The estimate blends this with the price head in log
space, with weight {r['weight']:.1f} on the head. The range is the comparables' weighted interquartile price
range ({r['interval_k']} photos), {interval}, and widened if needed to include the estimate.

**Label reading.** EasyOCR reads close-ups of the brand label or care tag, and the text is matched against
the houses' names and label spellings. A confident match overrides the image model. Printed years and date
codes are decoded; a confident date of the brand's own house sets the season and year, even outside the
seasons the image model knows.

**Limits.** The image model only knows {n_brands} houses and the seasons {first} to {last}. Prices are retail
(MSRP) from the SSENSE catalog, not resale values. It was trained on studio photos on white, so plain, bright,
sharp photos work best.
"""


def footer(finder: ThriftFindr) -> str:
    """Which run is served, how it was chosen, and every setting with its source."""
    r, e = finder.retrieval, html.escape
    how = SELECTION.get(finder.selection.get("how"), finder.selection.get("how"))
    parts = [f"Model {finder.run} ({'frozen' if finder.frozen else 'fine-tuned'} {_backbone(finder)}; {how})",
             f"{len(finder.catalog):,} training photos to compare with",
             f"retrieval on {r['embedding']}, k = {r['k']}, head weight {r['weight']:.1f}, range of {r['interval_k']} "
             f"photos x {r['scale']:.2f} ({r['source']})",
             "temperatures " + ", ".join(f"{t} {v:.2f}" for t, v in finder.temperature.items())
             + f" ({finder.temperature_source})"]
    notes = "".join(f"<br>Note: {e(n)}" for n in finder.settings_notes)
    return "<small>" + " &middot; ".join(e(p) for p in parts) + notes + "</small>"


def _paths(gallery) -> list[str]:
    """File paths of a gallery input (a list of (path, caption) pairs, or None)."""
    return [item[0] if isinstance(item, (tuple, list)) else item for item in gallery or []]


def _probs(entries: list[dict]) -> dict[str, float]:
    return {e["name"]: e["prob"] for e in entries}


def summary_md(res: dict) -> str:
    """Headline: final brand, season and price, and where each comes from. Without a label date the top
    season and the top year (its two seasons added) can differ, so both are given with their probabilities."""
    f, p, e = res["final"], res["price"], html.escape
    if not res["season"]:  # a label photo alone: everything comes from the label and the catalog
        c = res.get("category") or {}
        kind = f"{e(friendly(c['name']))} read on the label" if c.get("source") == "label" else (
            e(friendly(c["name"])) if c.get("name") else "garment type unknown")
        when = f"era {e(str(f['era']))} on the label" if f.get("era") else "no date read"
        price = (f"${f['price']:,.0f}" if f.get("price") is not None else "no price")
        rng = (f", likely ${p['low']:,.0f}-${p['high']:,.0f}" if p.get("low") is not None else "")
        return (f"## {e(str(f['brand'] or 'Brand not read'))} &middot; {price}\n"
                f"From one label photo: {kind} &middot; {when} &middot; median retail price of that brand's items of "
                f"this type in the catalog{rng}")
    top = res["brand"][0]["prob"]
    brand = "read on the label" if f["brand_source"] == "ocr" else f"{100 * top:.0f}% from the photo"
    rng = f.get("year_range")
    span = f"{rng[0]}-{rng[1]}" if rng and rng[0] != rng[1] else None
    if f.get("season_source") == "ocr":
        when = f"season {f['season']} read on the label"
    elif f.get("season_source") == "ocr+image":
        when = f"the label dates it to {f.get('date_note', '').split(';')[0].removeprefix('label: ')}; " \
               f"{f['season']} by the photo's look"
    elif span and f.get("year") is None:
        when = f"made {span} by the label (the photo model only knows 2014-2018)"
    elif span:
        when = f"made {span} by the label; likeliest year from the photo {f['year']}"
    elif f.get("year_source") == "ocr":
        when = f"year {f['year']} read on the label, " + (
            "its likeliest season from the photo" if f.get("season") else "season unknown")
    else:
        y = res["year"][0]
        when = f"season {100 * res['season'][0]['prob']:.0f}%, likeliest year {y['name']} ({100 * y['prob']:.0f}%)"
    era = f.get("era")
    if era and era not in (f.get("season"), str(f.get("year"))):
        confidence = ((res.get("ocr") or {}).get("date") or {}).get("confidence") or 0
        when += (f", era {era} on the label" if confidence >= DATE_MIN_CONFIDENCE else
                 f", the label hints at era {era} (uncertain)")
    head = f.get("season") or (str(f["year"]) if f.get("year") is not None else (span or "season unknown"))
    c = res.get("category") or {}
    kind = ""
    if c.get("source") == "image" and c.get("top"):
        kind = f"{e(friendly(c['name']))} ({100 * c['top'][0]['prob']:.0f}% from the photo) &middot; "
    return (f"## {e(str(f['brand']))} &middot; {e(head)} &middot; ${f['price']:,.0f}\n"
            f"{kind}Brand {brand} &middot; {e(when)} &middot; estimated original retail price, likely "
            f"${p['low']:,.0f}-${p['high']:,.0f}")


def price_md(res: dict) -> str:
    p, r = res["price"], res["model"]["retrieval"]
    if p.get("head") is None:  # a label photo alone
        if p.get("estimate") is None:
            return "**No price**: the brand or the garment type could not be read on the label; choose the type."
        b = html.escape(str(p.get("comparables_brand") or "every brand"))
        return (f"**Retail price (MSRP) estimate: ${p['estimate']:,.0f}**, likely ${p['low']:,.0f}-${p['high']:,.0f}  \n"
                f"The median retail price of {p['n_products']} {b} products of this type in the catalog, their middle "
                "half as the range (no garment photo, so no visual comparables).  \n"
                "*This is what the garment cost new at retail (SSENSE, 2014-2018), not its resale value.*")
    if r.get("coverage"):
        test = (f" ({100 * r['test_coverage']:.0f}% on test, before the range is widened to include the estimate)"
                if r.get("test_coverage") is not None else "")
        meaning = (f"the range was calibrated on the validation split to hold the true price for "
                   f"{100 * r['coverage']:.0f}% of items{test}")
    else:
        meaning = "the range is the comparables' interquartile price range (not calibrated for this run)"
    if p.get("comparables_brand"):
        b = p["comparables_brand"]
        who = html.escape(f"{b} {p['subline']}" if p.get("subline") and p["subline"] != b else b)
        io = p.get("image_only") or {}
        return (f"**Retail price (MSRP) estimate: ${p['estimate']:,.0f}**, likely ${p['low']:,.0f}-${p['high']:,.0f}  \n"
                f"The label says {who}, so the comparables are the most similar {who} items of this type "
                f"(${p['knn']:,.0f}), blended with the price head (${p['head']:,.0f}); settings and range chosen on the "
                f"validation split. From the photo alone: ${io.get('estimate', p['estimate']):,.0f}.  \n"
                "*This is what the garment cost new at retail (SSENSE, 2014-2018), not its resale value; second-hand "
                "prices are usually a fraction of it.*")
    return (f"**Retail price (MSRP) estimate: ${p['estimate']:,.0f}**, likely ${p['low']:,.0f}-${p['high']:,.0f}  \n"
            f"price head ${p['head']:,.0f} &middot; {r['k']} most similar catalog photos ${p['knn']:,.0f} &middot; "
            f"blended with head weight {r['weight']:.1f}; {meaning}  \n"
            "*This is what the garment cost new at retail (SSENSE, 2014-2018), not its resale value; second-hand "
            "prices are usually a fraction of it.*")


def split_evidence(text: str, sep: str = "; ") -> list[str]:
    """label_reader's evidence string -> its parts. The parts are joined with '; ', which also appears
    inside their parentheses ('(Comme des Garcons; AD year ...)'), so only separators outside brackets
    split; if the brackets don't balance (OCR text with a stray one), only the date part is split off."""
    parts, depth, start, i = [], 0, 0, 0
    while i < len(text):
        c = text[i]
        if c in "([":
            depth += 1
        elif c in ")]":
            depth -= 1
        elif depth == 0 and text.startswith(sep, i):
            parts.append(text[start:i])
            i += len(sep)
            start = i
            continue
        i += 1
    parts.append(text[start:])
    if depth != 0:
        head, _, date = text.partition(f"{sep}date: ")
        parts = head.split(sep) + ([f"date: {date}"] if date else [])
    return [s.strip() for s in parts if s.strip()]


def ocr_md(res: dict, n_labels: int) -> str:
    """What label_reader read and concluded, and whether it decided the brand and the date."""
    o, f = res["ocr"], res["final"]
    if not n_labels:
        return "*Add a close-up of the brand label or care tag to read the brand and date directly.*"
    if o is None:
        return "*The label could not be read (see the notes on the photos).*"
    text = o.get("text") or []
    text = " | ".join(map(str, text)) if isinstance(text, (list, tuple)) else str(text)
    parts = o.get("evidence_parts")
    parts = [str(p) for p in parts] if isinstance(parts, (list, tuple)) else split_evidence(str(o.get("evidence") or ""))
    evidence = "\n".join(f"- {html.escape(p)}" for p in parts)
    decided = [f"**Brand:** {html.escape(str(f['brand_note']))}"] if f.get("brand_note") else []
    date = o.get("date") or {}
    if date:
        used = f.get("date_note") or ("sets the year" if f.get("year_source") == "ocr" else "not used")
        decided.append(f"**Date:** confidence {date.get('confidence') or 0:.2f}, {html.escape(str(used))}")
    blocks = (f"**Text read:** `{html.escape(text[:300]) or '(nothing)'}`", evidence, "  \n".join(decided))
    return "\n\n".join(b for b in blocks if b)


def warnings_md(res: dict) -> str:
    return "\n".join(f"- {html.escape(w)}" for w in res["warnings"]) or "No problems found with the photos."


def views(res: dict) -> list[tuple]:
    """What the model sees of each garment photo, captioned with the share of the photo it keeps."""
    qs = [q for q in res["quality"]["photos"] if q["kind"] == "garment"]
    return [(img, f"Garment photo {q['index']}: centre square, {100 * q['kept']:.0f}% of the photo")
            for img, q in zip(res.get("views") or [], qs)]


def make_handler(finder: ThriftFindr):
    def identify(garments, category, labels):
        if not garments and not labels:
            raise gr.Error("Add a photo of the garment, or of its label.")
        category = category or AUTO_CATEGORY  # nothing chosen: the app detects the garment type
        label_paths = _paths(labels)
        try:
            res = finder.predict(_paths(garments), category, label_paths, top_k=3, n_comparables=5,
                                 return_views=True)
        except OSError as e:  # no garment photo PIL can open, e.g. an iPhone HEIC photo
            raise gr.Error(f"Could not open the garment photos ({e}). Use JPEG or PNG: on an iPhone, set Settings > "
                           "Camera > Formats to Most Compatible.")
        comps = [(c["path"], f"{c['brand']} · {c['season']} · ${c['price']:,.0f}") for c in res["comparables"]]
        return (summary_md(res), _probs(res["brand"]), _probs(res["season"]), _probs(res["year"]), price_md(res),
                comps, ocr_md(res, len(label_paths)), warnings_md(res), views(res))
    return identify


def examples(categories: list[str]) -> list[list]:
    """The sample Fashion-Gen test images (not committed) with their categories, where present."""
    csv = SAMPLES / "inputs.csv"
    if not csv.exists():
        return []
    rows = pd.read_csv(csv, dtype=str)
    return [[[str(SAMPLES / "fashiongen" / r.file)], r.category] for r in rows.itertuples()
            if (SAMPLES / "fashiongen" / r.file).exists() and r.category in categories]


def build(finder: ThriftFindr) -> gr.Blocks:
    with gr.Blocks(title="Thrift Findr") as demo:
        gr.Markdown("# Thrift Findr\nPhotograph a second-hand garment, say what it is, and get its likely brand, "
                    "season and original retail price, with the most similar catalog items and what its label says.")
        with gr.Row():
            with gr.Column(scale=2):
                garments = gr.Gallery(label="Garment photos (front first; more views help)", type="filepath",
                                      file_types=["image"], interactive=True, columns=3, height=260,
                                      object_fit="contain")
                category = gr.Dropdown(choices=[("Detect from the photo", AUTO_CATEGORY)]
                                       + [(friendly(c), c) for c in finder.categories], value=AUTO_CATEGORY,
                                       label="Garment type")
                labels = gr.Gallery(label="Label / care-tag close-ups (optional)", type="filepath",
                                    file_types=["image"], interactive=True, columns=3, height=180,
                                    object_fit="contain")
                button = gr.Button("Identify", variant="primary")
                seen = gr.Gallery(label="What the model sees: only the centre square of each garment photo, so keep "
                                        "the whole garment inside it", columns=4, height=170, object_fit="contain",
                                  interactive=False)
            with gr.Column(scale=3):
                summary = gr.Markdown()
                with gr.Row():
                    brand = gr.Label(num_top_classes=3, label="Brand")
                    season = gr.Label(num_top_classes=3, label="Season")
                    year = gr.Label(num_top_classes=3, label="Year")
                price = gr.Markdown()
                comps = gr.Gallery(label="Comparable catalog items (same category, training set)", columns=5,
                                   height=240, object_fit="contain", interactive=False)
                with gr.Accordion("Label reading", open=True):
                    ocr = gr.Markdown()
                with gr.Accordion("Notes on the photos", open=True):
                    notes = gr.Markdown()
        samples = examples(finder.categories)
        if samples:
            gr.Examples(samples, inputs=[garments, category], label="Catalog test photos (never seen in training)")
        with gr.Accordion("How it works", open=False):
            gr.Markdown(how_it_works(finder))
        gr.Markdown(footer(finder))
        button.click(make_handler(finder), [garments, category, labels],
                     [summary, brand, season, year, price, comps, ocr, notes, seen], api_name="identify")
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", help="default: the best complete run (see thriftfindr.inference), else "
                                             "heads_clip_vitb16")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="public link: shows research-only catalog images")
    parser.add_argument("--no-ocr", action="store_true", help="don't read label photos")
    args = parser.parse_args()
    finder = ThriftFindr(args.checkpoint, ocr=not args.no_ocr)
    print(f"loaded {finder.run} on {finder.device}; {len(finder.catalog):,} comparables", flush=True)
    for note in finder.settings_notes:
        print("note:", note, flush=True)
    if args.share:
        print("warning: --share makes the Fashion-Gen training images in the comparables public", flush=True)
    build(finder).launch(server_name="127.0.0.1", server_port=args.port, share=args.share,
                         allowed_paths=[str(paths.dataset_dir(finder.dataset)), str(SAMPLES)])


if __name__ == "__main__":
    main()
