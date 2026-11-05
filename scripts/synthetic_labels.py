"""Synthetic label benchmark: render brand labels and care tags, corrupt or turn them, read them back with OCR.

python scripts/synthetic_labels.py [--set development|heldout] [--threads 4] [--reuse-ocr]
python scripts/synthetic_labels.py --seed N [--per-cell MAIN CARE] [--tag NAME] [--out PATH]   # a custom run
A sanity check of the label-reading pipeline (thriftfindr.label_reader: EasyOCR, brand aliases,
date-code parsers) on labels we render ourselves with macOS fonts: clean, turned 90/180/270 degrees, and
under the robustness corruptions (blur, glare, rotate, perspective, JPEG, dark; severities 1-3). The text on
every label is known, so this measures the pipeline, not accuracy on real label photos.

Two report sets (SETS). The development set (seed 0, the default) is the one the reader's rules were
developed and checked on, so its numbers are optimistic. The held-out set (seed 3, fewer labels per
corrupted cell to keep the CPU run short) was rendered and read once, with the final rules. (Seeds 1 and 2
are not held out: a code review read seed 1 and its failures motivated fixes; a first held-out run on seed
2 exposed a regression, fixed since; its reads are kept as a custom run, ocr_benchmark_seed2.json.) Each set
writes its own results file in
outputs/results/synthetic_labels/ (metrics plus every OCR read; --reuse-ocr re-scores the saved reads and
runs EasyOCR only on photos without one). Either set rewrites reports/final/tables/ocr_synthetic.tex from
both sets' results files; the development set also draws reports/final/figures/synthetic_labels.{pdf,png}
(our own renders, safe to publish). A custom run (--seed) writes only its own results file, never these.
The OCR loop saves a checkpoint every few photos (<results>.partial.json) and resumes from it after an
interruption.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import textwrap
import time
from importlib import metadata
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from thriftfindr import datecodes, label_reader, paths, viz
from thriftfindr.data.transforms import CORRUPTIONS, SEVERITIES, corrupt

RESULTS = paths.RESULTS_DIR / "synthetic_labels"
TABLE = paths.REPO_ROOT / "reports" / "final" / "tables" / "ocr_synthetic.tex"
FIGURES = paths.REPO_ROOT / "reports" / "final" / "figures"
SETS = {  # the report sets: seed, labels per corrupted (corruption, severity) cell, results file
    "development": {"seed": 0, "per_cell": {"main": 4, "care": 6}, "out": RESULTS / "ocr_benchmark.json"},
    "heldout": {"seed": 3, "per_cell": {"main": 1, "care": 2}, "out": RESULTS / "ocr_benchmark_heldout.json"},
}
SET_NOTES = {
    "development": "Development set (seed 0): the reader's rules (two-pass merge, line grouping, look-alike fixes, "
                   "the CDG care-tag rule, the orientation step, the context rules for generic-looking codes) were "
                   "developed and checked on these images, so its numbers are optimistic.",
    "heldout": "Held-out set (seed 3): rendered and read once with the final rules, after all development; no rule "
               "was changed after it was read. Seeds 1 and 2 are not held out: a code review read seed 1 and its "
               "failures motivated fixes; a first held-out run on seed 2 exposed a regression (a CDG code whose "
               "garment letter O was read as 0, PO-0879, taken for a purchase-order number), which was fixed, so its "
               "reads are kept as a custom run (ocr_benchmark_seed2.json).",
}
NOTE = ("Synthetic sanity check: labels rendered by scripts/synthetic_labels.py with system fonts and known text, "
        "read with EasyOCR + thriftfindr.label_reader. It tests the pipeline (OCR robustness, photo orientation, alias "
        "matching, date-code parsing) under controlled corruptions; it is not an estimate of accuracy on real label "
        "photos. It is also partly circular: the main labels print the matcher's own alias strings and the care codes "
        "come from encoders that mirror the decoders, so the printed-text row is high by construction, and it has no "
        "labels of other brands.")
CONDITIONS = [("clean", 0)] + [(k, s) for k in CORRUPTIONS for s in SEVERITIES]
PER_CELL = SETS["development"]["per_cell"]  # labels per corrupted (kind, severity) cell; every label is also read clean
TURNS = (90, 180, 270)  # whole-photo turns (counter-clockwise): every label is also read turned once, cycling
THRESHOLDS = (0.6, 0.7, 0.8, 0.9, 1.0)  # reported for information only; the default 0.8 is not tuned here
CHECKPOINT_EVERY = 10  # photos between OCR checkpoints
FONT_DIRS = (Path("/System/Library/Fonts"), Path("/System/Library/Fonts/Supplemental"))
FONTS = {  # role -> (file, face index); faces checked with ImageFont.truetype(...).getname()
    "serif": [("Didot.ttc", 0), ("Bodoni 72.ttc", 0), ("Times.ttc", 0), ("Baskerville.ttc", 0)],
    "sans": [("Helvetica.ttc", 1), ("Futura.ttc", 0), ("GillSans.ttc", 0), ("Avenir Next.ttc", 5)],
    "condensed": [("Avenir Next Condensed.ttc", 0), ("DIN Condensed Bold.ttf", 0), ("Arial Narrow Bold.ttf", 0)],
    "script": [("Apple Chancery.ttf", 0)],
    "tag": [("Helvetica.ttc", 0), ("Arial Narrow.ttf", 0), ("Courier New.ttf", 0), ("Avenir Next Condensed.ttc", 5)],
}
HOUSE_FONTS = {"Comme des Garcons": ("serif", "sans"), "Junya Watanabe": ("sans", "serif"),
               "Maison Margiela": ("sans",), "Undercover": ("condensed", "sans"), "Yohji Yamamoto": ("serif", "script"),
               "Issey Miyake": ("sans",), "Helmut Lang": ("condensed", "sans"), "Raf Simons": ("sans", "condensed"),
               "Prada": ("serif",)}
WOVEN = [("#121212", "#d9b24c"), ("#101010", "#f0efe9"), ("#f3efe6", "#161616"), ("#fbfbf8", "#1d1d1d"),
         ("#1c2a44", "#ebe6d6"), ("#6f6f6c", "#f6f6f3")]  # (ground, thread): light-on-dark and dark-on-light
FABRICS = ["#2b2b2e", "#4a4f5a", "#8c8577", "#c9c2b4", "#1f3a2e", "#5a2d2d", "#e4e1da"]
GRID = ["0 1 2 3 4 5 6 7 8 9", "10 11 12 13 14 15 16", "17 18 19 20 21 22 23"]
MAIN_LABELS = [
    ("Comme des Garcons", ["COMME des GARÇONS"]), ("Comme des Garcons", ["COMME des GARÇONS", "HOMME PLUS"]),
    ("Comme des Garcons", ["PLAY", "COMME des GARÇONS"]), ("Junya Watanabe", ["JUNYA WATANABE", "COMME des GARÇONS"]),
    ("Junya Watanabe", ["eYe", "COMME des GARÇONS", "JUNYA WATANABE MAN"]),
    ("Maison Margiela", GRID),  # the numbered line label carries no name at all
    ("Maison Margiela", ["MM6", "Maison Margiela"]), ("Maison Margiela", ["Maison Margiela", "PARIS"]),
    ("Undercover", ["UNDERCOVER"]), ("Undercover", ["UNDERCOVERISM"]), ("Yohji Yamamoto", ["Yohji Yamamoto"]),
    ("Yohji Yamamoto", ["Yohji Yamamoto", "POUR HOMME"]), ("Yohji Yamamoto", ["Y's"]),  # weak alias: should abstain
    ("Issey Miyake", ["ISSEY MIYAKE"]), ("Issey Miyake", ["PLEATS PLEASE", "ISSEY MIYAKE"]),
    ("Helmut Lang", ["HELMUT LANG"]), ("Helmut Lang", ["HELMUT LANG", "NEW YORK"]), ("Raf Simons", ["RAF SIMONS"]),
    ("Prada", ["PRADA", "MILANO"]), ("Prada", ["PRADA", "MILANO", "DAL 1913"]),
]
FIBRES = ["100% COTTON", "COTTON 100%", "WOOL 100%", "POLYESTER 100%", "WOOL 80% NYLON 20%", "100% WOOL", "RAYON 100%"]


# --- label specs: the text printed and what it should decode to (encoders follow configs/brand_eras.yaml) ---

def cdg_letter(half: str, year: int, rng) -> str:
    """Season letter for a CDG season: pairs AW2001-AW2003 (A/B = SS2001 ...), then M = SS2004 ... T = AW2007,
    A = SS2008 ... T = AW2017, A = SS2018 ... ."""
    if year <= 2003:
        return chr(65 + 2 * (2 * (year - 2001) + (half == "FW")) + int(rng.integers(2)))
    base = 1998 if year <= 2007 else 2008 if year <= 2017 else 2018
    return chr(65 + 2 * (year - base) + (half == "FW"))


def ad_year(half: str, year: int) -> int:
    return year if half == "FW" else year - 1  # AD = production year: SS goods are made the year before


def _season(rng, first: tuple[str, int], last: tuple[str, int]) -> tuple[str, int]:
    seasons = [(h, y) for y in range(first[1], last[1] + 1) for h in ("SS", "FW")
               if (y, h == "FW") >= (first[1], first[0] == "FW") and (y, h == "FW") <= (last[1], last[0] == "FW")]
    return seasons[int(rng.integers(len(seasons)))]


def pick(rng, seq):
    return seq[int(rng.integers(len(seq)))]


def _digits(rng, n: int) -> str:
    return "".join(str(d) for d in rng.integers(0, 10, n))


def _care(brand: str, lines: list[str], season: tuple[str, int] | None, unique: bool = True) -> dict:
    return {"kind": "care", "brand": brand, "lines": lines, "season": datecodes.season_name(*season) if season else None,
            "unique": unique and season is not None}


def _cdg_tag(rng, line: str, house_line: str, brand: str, first, last) -> dict:
    half, year = _season(rng, first, last)
    code = f"{line}{cdg_letter(half, year, rng)}-{pick(rng, list('JCNTOSPB'))}{_digits(rng, 3)}"
    body = [code, f"AD{ad_year(half, year)}", pick(rng, FIBRES), "MADE IN JAPAN", house_line, pick(rng, ["S", "M", "L"])]
    return _care(brand, body, (half, year))


def care_specs(rng) -> list[dict]:
    company = "COMME des GARCONS CO.,LTD."
    out = [_cdg_tag(rng, line, company, "Comme des Garcons", first, last) for line, first, last in [
        ("G", ("SS", 2001), ("FW", 2003)), ("P", ("SS", 2004), ("FW", 2007)), ("H", ("SS", 2008), ("FW", 2017)),
        ("T", ("SS", 2008), ("FW", 2017)), ("R", ("SS", 2018), ("FW", 2026))]]
    for line in ("G", "P"):  # pre-2001 codes: [line][garment]-[0 = AW / 1 = SS][4 digits][size]
        half, year = _season(rng, ("FW", 1988), ("FW", 2000))
        size = pick(rng, ["S", "M", "L"])
        code = f"{line}{pick(rng, list('JTSPB'))}-{0 if half == 'FW' else 1}{_digits(rng, 4)}{size}"
        out.append(_care("Comme des Garcons", ["COMME des GARCONS", code, f"AD{ad_year(half, year)}", pick(rng, FIBRES),
                                               "MADE IN JAPAN", size], (half, year)))
    half, year = _season(rng, ("SS", 2003), ("FW", 2020))  # SHIRT: S/W + (year + 8) + digits
    out.append(_care("Comme des Garcons", ["COMME des GARCONS SHIRT", f"{'S' if half == 'SS' else 'W'}{year - 1992:02d}"
                                           f"{_digits(rng, 3)}", "MADE IN FRANCE", "100% COTTON"], (half, year)))
    junya = "JUNYA WATANABE COMME des GARCONS"
    out += [_cdg_tag(rng, line, text, "Junya Watanabe", first, last) for line, text, first, last in [
        ("J", junya, ("SS", 2002), ("FW", 2011)), ("W", junya, ("SS", 2012), ("FW", 2021)),
        ("J", company, ("SS", 2008), ("FW", 2017)), ("W", company, ("SS", 2004), ("FW", 2016))]]  # J/W line only
    half, year = _season(rng, ("SS", 1999), ("SS", 2001))  # Margiela COMM. number, 3-digit form
    out.append(_care("Maison Margiela", ["MARTIN MARGIELA", f"COMM. {_digits(rng, 5)}/{year % 100:02d}{1 + (half == 'FW')}",
                                         "MADE IN ITALY", pick(rng, FIBRES)], (half, year)))
    half, year = _season(rng, ("FW", 2001), ("FW", 2009))  # 4-digit form: last three digits of the year + season
    out.append(_care("Maison Margiela", ["MARTIN MARGIELA", "PRODOTTO DA: STAFF INTERNATIONAL S.P.A.",
                                         f"COMM. {_digits(rng, 5)}/{year % 1000:03d}{1 + (half == 'FW')}", "MADE IN ITALY"],
                     (half, year)))
    half, year = _season(rng, ("FW", 2010), ("FW", 2014))
    out.append(_care("Maison Margiela", ["Maison Martin Margiela", "PARIS", f"02CA/{year}/{_digits(rng, 5)} - {year} "
                                         f"0{1 + (half == 'FW')}", "MADE IN ITALY", pick(rng, FIBRES)], (half, year)))
    half, year = _season(rng, ("SS", 2015), ("FW", 2025))
    out.append(_care("Maison Margiela", ["Maison Margiela", "PARIS", f"S{_digits(rng, 2)}AM{_digits(rng, 4)}",
                                         f"{year} 0{1 + (half == 'FW')}", "MADE IN ITALY"], (half, year)))
    half, year = _season(rng, ("SS", 1989), ("FW", 1992))  # printed season label, no house name
    out.append(_care("Maison Margiela", ["COLLECTION", "PRINTEMPS ETE" if half == "SS" else "AUTOMNE HIVER",
                                         str(year) if half == "SS" else f"{year}-{year + 1}"], (half, year)))
    for prefix, name in (("UC", "UNDERCOVER"), ("UC", "UNDERCOVER"), ("US", "the Shepherd UNDERCOVER")):
        half, year = _season(rng, ("FW", 2015), ("FW", 2020))  # 'UC' + season letter P = AW2015 ... Z = AW2020
        letter = chr(65 + 2 * (year - 2008) + (half == "FW"))
        code = f"{prefix}{letter}{pick(rng, list('4918'))}{_digits(rng, 3)}-{_digits(rng, 1)}"
        out.append(_care("Undercover", [name, code, "MADE IN JAPAN", pick(rng, FIBRES), f"SIZE {rng.integers(1, 5)}"],
                         (half, year)))
    for _ in range(2):
        half, year = _season(rng, ("SS", 2021), ("FW", 2026))  # 'UC' + 1/2 + year letter A = 2021
        code = f"UC{1 + (half == 'FW')}{chr(65 + year - 2021)}{pick(rng, list('4918'))}{_digits(rng, 3)}"
        out.append(_care("Undercover", ["UNDERCOVER", code, "MADE IN JAPAN", pick(rng, FIBRES)], (half, year)))
    letters = datecodes.yohji_letters()
    for letter in ("W", "H"):  # W = SS2018 or AW2026 (ambiguous), H = SS2019 only
        half, year = letters[letter][int(rng.integers(len(letters[letter])))]
        code = f"H{letter}-{pick(rng, list('JPTKB'))}{_digits(rng, 2)}-{_digits(rng, 3)}"
        out.append(_care("Yohji Yamamoto", ["Yohji Yamamoto", "POUR HOMME", code, "MADE IN JAPAN", "WOOL 100%", "2"],
                         (half, year), unique=len(letters[letter]) == 1))
    out += [_care("Prada", ["PRADA", "MADE IN ITALY", "100% POLYESTER", "40"], None),
            _care("Helmut Lang", ["HELMUT LANG", "MADE IN ITALY", "100% WOOL", "SIZE 2"], None),
            _care("Raf Simons", ["RAF SIMONS", "MADE IN ITALY", "100% COTTON", "46"], None),
            _care("Issey Miyake", ["ISSEY MIYAKE INC.", "MADE IN JAPAN", "POLYESTER 100%", "2"], None)]
    return out


def make_specs(seed: int = 0) -> list[dict]:
    """Every base label: {"id", "kind" (main / care), "brand", "lines" (printed text), "season" (truth or None),
    "unique" (whether the printed code pins that one season)}. Seeded, no rendering."""
    rng = np.random.default_rng(seed)
    specs = [{"kind": "main", "brand": b, "lines": lines, "season": None, "unique": False} for b, lines in MAIN_LABELS]
    specs += care_specs(rng)
    return [{"id": i, **s} for i, s in enumerate(specs)]


# --- rendering ----------------------------------------------------------------------------------------

def load_font(choice: tuple[str, int], size: int) -> ImageFont.ImageFont:
    for d in FONT_DIRS:
        if (d / choice[0]).exists():
            return ImageFont.truetype(str(d / choice[0]), size, index=choice[1])
    return ImageFont.load_default(size)  # other systems: Pillow's bundled font


def _hex(color: str) -> np.ndarray:
    return np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)], dtype=np.float32)


def _texture(img: Image.Image, rng, weave: float, noise: float, blur: float) -> Image.Image:
    """Woven or printed fabric look: a fine thread grid, grain noise and soft edges."""
    a = np.asarray(img, dtype=np.float32)
    yy, xx = np.mgrid[0:a.shape[0], 0:a.shape[1]]
    grid = np.sin(2 * np.pi * xx / 3.0) * np.sin(2 * np.pi * yy / 2.5)
    a = a + weave * grid[..., None] + rng.normal(0, noise, a.shape[:2])[..., None]
    return Image.fromarray(a.clip(0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(blur))


def _draw_lines(img: Image.Image, lines: list[str], fonts: list[ImageFont.ImageFont], fill, align: str = "center",
                gap: float = 0.25, circle: str | None = None) -> None:
    """Centre the block of lines vertically; circle one token (the line number on the Margiela grid)."""
    draw = ImageDraw.Draw(img)
    boxes = [draw.textbbox((0, 0), t, font=f) for t, f in zip(lines, fonts)]
    heights = [b[3] - b[1] for b in boxes]
    step = gap * max(heights)
    y = (img.height - sum(heights) - step * (len(lines) - 1)) / 2
    for text, font, box, h in zip(lines, fonts, boxes, heights):
        x = (img.width - (box[2] - box[0])) / 2 if align == "center" else 0.08 * img.width
        draw.text((x - box[0], y - box[1]), text, font=font, fill=fill)
        tokens = text.split(" ")
        if circle in tokens:
            k = tokens.index(circle)
            left = x + draw.textlength(" ".join(tokens[:k]) + (" " if k else ""), font=font)
            draw.ellipse((left - 5, y - 5, left + draw.textlength(circle, font=font) + 5, y + h + 5), outline=fill, width=2)
        y += h + step


def _fit(lines: list[str], choice, width: int, height: int, big: float = 0.42, small: float = 0.5) -> list:
    """Fonts for a wordmark (first line) and smaller sub-line text that fit width x height."""
    size = int(big * height)
    while size > 12:
        sizes = [size] + [max(16, int(size * small))] * (len(lines) - 1)
        fonts = [load_font(choice, s) for s in sizes]
        widths = [f.getbbox(t)[2] - f.getbbox(t)[0] for t, f in zip(lines, fonts)]
        if max(widths) <= 0.86 * width and sum(sizes) * 1.3 <= 0.85 * height:
            return fonts
        size = int(size * 0.92)
    return [load_font(choice, 12)] * len(lines)


def _on_fabric(label: Image.Image, rng, margin: int) -> Image.Image:
    """Paste the label, slightly rotated with a soft shadow, on a knit-textured garment background."""
    w, h = label.width + 2 * margin, label.height + 2 * margin
    base = _hex(FABRICS[int(rng.integers(len(FABRICS)))])
    knit = rng.normal(0, 7, (h, w)) + 6 * np.sin(2 * np.pi * np.arange(w) / 5.0)[None, :]
    canvas = Image.fromarray((base + knit[..., None]).clip(0, 255).astype(np.uint8)).convert("RGBA")
    tilted = label.convert("RGBA").rotate(float(rng.uniform(-4, 4)), resample=Image.BICUBIC, expand=True)
    shadow = Image.new("RGBA", tilted.size, (0, 0, 0, 0))
    shadow.putalpha(tilted.getchannel("A").point(lambda v: v * 0.45))
    x, y = (w - tilted.width) // 2, (h - tilted.height) // 2
    canvas.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(6)), (x + 5, y + 6))
    canvas.alpha_composite(tilted, (x, y))
    return canvas.convert("RGB")


def render(spec: dict, seed: int = 0) -> Image.Image:
    """Deterministic image of one label spec."""
    rng = np.random.default_rng([seed, spec["id"], 7])
    if spec["kind"] == "main":
        grid = spec["lines"] == GRID
        ground, thread = ("#fbfbf8", "#1d1d1d") if grid else WOVEN[int(rng.integers(len(WOVEN)))]
        w, h = (int(rng.integers(440, 500)), 210) if grid else (int(rng.integers(420, 520)), int(rng.integers(150, 200)))
        role = "sans" if grid else pick(rng, HOUSE_FONTS[spec["brand"]])
        choice = FONTS[role][int(rng.integers(len(FONTS[role])))]
        label = Image.new("RGB", (w, h), ground)
        fonts = [load_font(choice, 30)] * 3 if grid else _fit(spec["lines"], choice, w, h)
        _draw_lines(label, spec["lines"], fonts, thread, circle="10" if grid else None)
        label = _texture(label, rng, weave=9.0, noise=5.0, blur=0.7)
        return _on_fabric(label, rng, margin=int(rng.integers(45, 70)))
    choice = FONTS["tag"][int(rng.integers(len(FONTS["tag"])))]
    size = int(rng.integers(19, 24))
    font = load_font(choice, size)
    w = max(300, max(int(font.getlength(t)) for t in spec["lines"]) + 50)
    label = Image.new("RGB", (w, int(len(spec["lines"]) * size * 1.6 + 50)), pick(rng, ["#fbfaf6", "#f4efe2", "#ffffff"]))
    _draw_lines(label, spec["lines"], [font] * len(spec["lines"]), "#1b1b1b", align=pick(rng, ["center", "left"]),
                gap=0.6)
    label = _texture(label, rng, weave=4.0, noise=4.0, blur=0.45)
    return _on_fabric(label, rng, margin=int(rng.integers(35, 55)))


def jobs(specs: list[dict], per_cell: dict[str, int] | None = None) -> list[tuple[int, str, int, int]]:
    """(spec id, corruption, severity, turned): every label clean; every label clean and turned once (TURNS in
    turn within each kind, so each angle gets about a third of the main labels and of the care tags); and
    per_cell (default PER_CELL) labels of each kind per corrupted cell, rotating through the labels so each
    appears in about the same number of cells."""
    per_cell = per_cell or PER_CELL
    out = [(s["id"], "clean", 0, 0) for s in specs]
    for kind in per_cell:
        ids = [s["id"] for s in specs if s["kind"] == kind]
        out += [(i, "clean", 0, TURNS[k % len(TURNS)]) for k, i in enumerate(ids)]
    for kind, per in per_cell.items():
        ids = [s["id"] for s in specs if s["kind"] == kind]
        for c, (corruption, sev) in enumerate(CONDITIONS[1:]):
            out += [(ids[(c * per + j) % len(ids)], corruption, sev, 0) for j in range(per)]
    return out


TRANSPOSE = {90: Image.Transpose.ROTATE_90, 180: Image.Transpose.ROTATE_180, 270: Image.Transpose.ROTATE_270}


def image_for(spec: dict, corruption: str, severity: int, seed: int, turned: int = 0) -> Image.Image:
    """The photo of one job: the render, corrupted, then turned by `turned` degrees counter-clockwise."""
    img = render(spec, seed)
    if corruption != "clean":
        rng = np.random.default_rng([seed, spec["id"], CORRUPTIONS.index(corruption), severity])
        img = corrupt(img, corruption, severity, rng)
    return img.transpose(TRANSPOSE[turned]) if turned else img


# --- scoring ------------------------------------------------------------------------------------------

VARIANTS = ("merged", "rotated", "upright")  # label_reader default; rotated pass only (= thriftfindr.ocr); upright only


def predict(lines: list[str], full: bool = True) -> dict:
    """The reader's answers; full adds the brand scores (for the threshold sweep) and the evidence text."""
    res = label_reader.read_text(lines)
    date = res["date"] or {}
    out = {"brand": res["brand"], "season": date.get("season"), "year": date.get("year"),
           "candidates": date.get("candidates", []), "era": date.get("era_class")}
    if full:
        out |= {"brand_score": res["brand_score"], "evidence": res["evidence"],
                "brand_candidates": {b: round(v, 3) for b, v in res["brand_candidates"].items()}}
    return out


def record(spec: dict, corruption: str, severity: int, passes: dict, turned: int = 0) -> dict:
    """Truth, both OCR passes (with the reader's own "turn" of the photo, absent in reads saved before the
    orientation step) and the reader's output for each variant of the passes."""
    year = int(spec["season"][2:]) if spec["season"] else None
    variants = {"merged": label_reader.merge_passes(passes), "rotated": passes["rotated"], "upright": passes["upright"]}
    return {"id": spec["id"], "kind": spec["kind"], "brand": spec["brand"], "season": spec["season"],
            "unique": spec["unique"], "era": datecodes.era_class(spec["brand"], (year, year)) if year else None,
            "corruption": corruption, "severity": severity, "turned": turned, "passes": passes,
            **{v: predict(lines, full=v == "merged") for v, lines in variants.items()}}


def _mean(values) -> float | None:
    values = list(values)
    return float(np.mean(values)) if values else None


def brand_metrics(recs: list[dict], variant: str = "merged", threshold: float | None = None) -> dict:
    """Coverage (OCR answers), precision (correct among answers) and accuracy (abstaining counts as wrong)."""
    pred = [r[variant]["brand"] if threshold is None else label_reader.decide(r[variant]["brand_candidates"], threshold)
            for r in recs]
    answered = [(p, r["brand"]) for p, r in zip(pred, recs) if p is not None]
    correct = sum(p == b for p, b in answered)
    return {"n": len(recs), "coverage": _mean(p is not None for p in pred),
            "precision": correct / len(answered) if answered else None, "accuracy": correct / len(recs) if recs else None}


def date_metrics(recs: list[dict], variant: str = "merged") -> dict:
    """On care tags whose printed code pins one season: exact season / year, coverage, and how often the true
    season is among the candidates; era accuracy where the house has proposed classes."""
    coded = [(r, r[variant]) for r in recs if r["unique"]]
    with_era = [(r, p) for r, p in coded if r["era"]]
    return {"n": len(coded), "season_accuracy": _mean(p["season"] == r["season"] for r, p in coded),
            "year_accuracy": _mean(p["year"] == int(r["season"][2:]) for r, p in coded),
            "season_coverage": _mean(p["season"] is not None for _, p in coded),
            "candidate_recall": _mean(r["season"] in p["candidates"] for r, p in coded),
            "era_accuracy": _mean(p["era"] == r["era"] for r, p in with_era), "n_era": len(with_era)}


def block(recs: list[dict], variant: str = "merged") -> dict:
    main, care = [r for r in recs if r["kind"] == "main"], [r for r in recs if r["kind"] == "care"]
    return {"brand": brand_metrics(recs, variant), "brand_main": brand_metrics(main, variant),
            "brand_care": brand_metrics(care, variant), "date": date_metrics(recs, variant)}


def orientation(recs: list[dict]) -> dict:
    """How the reader turned the photos, on reads made with the orientation step (reads saved before it have
    no "turn"): turned photos turned back exactly, and photos as taken left as they were."""
    turned = [r for r in recs if r["turned"] and "turn" in r["passes"]]
    as_taken = [r for r in recs if not r["turned"] and "turn" in r["passes"]]
    return {"turned": {"n": len(turned), "turned_back": _mean(r["passes"]["turn"] == (360 - r["turned"]) % 360
                                                              for r in turned)},
            "as_taken": {"n": len(as_taken), "turned_by_reader": _mean(r["passes"]["turn"] != 0 for r in as_taken)}}


def summarize(recs: list[dict], specs: list[dict]) -> dict:
    """Metrics per condition for the default reader, the two OCR passes on their own, and "printed_text": the
    reader on the printed lines themselves (perfect OCR), the ceiling set by labels that do not name their
    house or whose code is ambiguous. "clean" and the severity blocks are photos as taken; "turned" the clean
    photos turned 90/180/270 degrees."""
    clean = [r for r in recs if r["corruption"] == "clean" and not r["turned"]]
    turned = [r for r in recs if r["turned"]]
    corrupted = [r for r in recs if r["corruption"] != "clean"]
    out = {"printed_text": block([record(s, "printed", 0, {"rotated": [], "upright": s["lines"]}) for s in specs]),
           "clean": block(clean), "turned": block(turned),
           "by_turn": {str(t): block([r for r in turned if r["turned"] == t]) for t in TURNS},
           "all_corrupted": block(corrupted),
           "by_corruption": {k: block([r for r in corrupted if r["corruption"] == k]) for k in CORRUPTIONS},
           "by_severity": {str(s): block([r for r in recs if r["severity"] == s and not r["turned"]])
                           for s in (0, *SEVERITIES)},
           "by_condition": {k: {str(s): block([r for r in corrupted if (r["corruption"], r["severity"]) == (k, s)])
                                for s in SEVERITIES} for k in CORRUPTIONS},
           "ocr_passes": {v: {"clean": block(clean, v), "turned": block(turned, v), "all_corrupted": block(corrupted, v)}
                          for v in VARIANTS},
           "orientation": orientation(recs)}
    undated = [r for r in recs if r["season"] is None]
    out["false_season_rate"] = {"n": len(undated), "rate": _mean(r["merged"]["season"] is not None for r in undated)}
    ambiguous = [r for r in recs if r["season"] and not r["unique"]]
    out["ambiguous_codes"] = {"n": len(ambiguous),
                              "candidate_recall": _mean(r["season"] in r["merged"]["candidates"] for r in ambiguous),
                              "season_output_rate": _mean(r["merged"]["season"] is not None for r in ambiguous)}
    out["threshold_sweep"] = {str(t): brand_metrics(recs, threshold=t) for t in THRESHOLDS}
    return out


# --- report assets -----------------------------------------------------------------------------------

def pct(x: float | None) -> str:
    return "--" if x is None else f"{100 * x:.1f}"


NAMES = {c: ("JPEG" if c == "jpeg" else c.capitalize()) for c in CORRUPTIONS}
TABLE_ROWS = (  # (row label, keys into a summary, rule after the row)
    [("Printed text (no OCR)", ("printed_text",), True), ("Clean", ("clean",), True)]
    + [(f"Turned ${t}^\\circ$", ("by_turn", str(t)), t == TURNS[-1]) for t in TURNS]
    + [(NAMES[c], ("by_corruption", c), c == CORRUPTIONS[-1]) for c in CORRUPTIONS]
    + [("All corrupted", ("all_corrupted",), True),
       ("\\quad rotated pass only", ("ocr_passes", "rotated", "all_corrupted"), False),
       ("\\quad upright pass only", ("ocr_passes", "upright", "all_corrupted"), False)])


def _get(summary: dict, keys: tuple) -> dict:
    for k in keys:
        summary = summary[k]
    return summary


def write_table(results: dict[str, dict]) -> None:
    """The report table from the results of each report set (SETS name -> results JSON), side by side, with
    the number of images (n) and of images with a dated care tag (n dated) behind every percentage."""
    sets = [(name, res) for name, res in results.items() if res]
    blocks = [[_get(res, keys) for _, keys, _ in TABLE_ROWS] for _, res in sets]
    with_year = any(b["date"]["year_accuracy"] != b["date"]["season_accuracy"] for bs in blocks for b in bs)
    width = 7 if with_year else 6

    def cells(b: dict) -> str:
        br, d = b["brand"], b["date"]
        out = [str(br["n"]), pct(br["coverage"]), pct(br["precision"]), pct(br["accuracy"]), str(d["n"]),
               pct(d["season_accuracy"])] + ([pct(d["year_accuracy"])] if with_year else [])
        return " & ".join(out)

    rows = []
    for k, (label, _, rule) in enumerate(TABLE_ROWS):
        if label.startswith("\\quad") and not rows[-1].startswith("\\quad"):
            rows.append(f"\\multicolumn{{{1 + width * len(sets)}}}{{@{{}}l}}{{\\emph{{Corrupted images, one OCR pass "
                        "only}} \\\\")
        rows.append(f"{label} & " + " & ".join(cells(bs[k]) for bs in blocks) + " \\\\" + ("\\midrule" if rule else ""))
    head = " & ".join(f"\\multicolumn{{{width}}}{{c}}{{{'Development' if name == 'development' else 'Held-out'} "
                      f"(seed {res['config']['seed']}, {res['n_images']} images)}}" for name, res in sets)
    rules = "".join(f"\\cmidrule(lr){{{2 + width * i}-{1 + width * (i + 1)}}}" for i in range(len(sets)))
    columns = " & ".join(["$n$ & Cov. & Prec. & Acc. & $n$ dated & Season" + (" & Year" if with_year else "")] * len(sets))
    described = {"development": f"the development set (seed {SETS['development']['seed']}), on which the reader's rules "
                                "were developed, so its numbers are optimistic",
                 "heldout": f"the held-out set (seed {SETS['heldout']['seed']}, fewer labels per corrupted cell), rendered "
                            "and read once with the final rules (a first held-out run on seed 2 exposed one regression, "
                            "fixed before this run)"}
    env = "table*" if len(sets) > 1 else "table"
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    TABLE.write_text(
        f"\\begin{{{env}}}[t]\\centering\\footnotesize\n"
        "\\caption{Synthetic label benchmark: labels rendered with known text, read by EasyOCR and our label reader; a "
        "sanity check of the pipeline, not real-world accuracy, and partly circular (the main labels print the "
        "matcher's own aliases and the care codes mirror the decoders, so the printed-text row is high by "
        f"construction). Columns: {'; '.join(described[name] for name, _ in sets)}. Brand: share of images where "
        "OCR names a house (coverage), accuracy of those answers (precision) and overall (abstaining counts as wrong), "
        f"threshold {label_reader.MATCH_THRESHOLD}; $n$ images. Date: exact season"
        + (" and year" if with_year else " (the year is right exactly when the season is)")
        + " on the $n$ dated images, care tags whose printed code fixes one season. Turned: the clean photo turned "
        "by 90, 180 or 270 degrees (each label once). Each corruption pools severities 1--3. The reader merges two "
        "recognition passes; the last rows use one pass only.}\\label{tab:ocr_synthetic}\n"
        f"\\setlength{{\\tabcolsep}}{{3pt}}\\begin{{tabular}}{{@{{}}l{'r' * (width * len(sets))}@{{}}}}\\toprule\n"
        f" & {head} \\\\{rules}\n"
        f"Condition & {columns} \\\\\\midrule\n"
        + "\n".join(rows) + f"\n\\bottomrule\\end{{tabular}}\\end{{{env}}}\n")


def _verdict(pred, truth) -> str:
    return "abstained" if pred is None else ("correct" if pred == truth else "wrong")


FIGURE_SLOTS = [("main", "clean"), ("care", "clean"), ("main", "turned"), ("care", "turned"), ("main", "glare"),
                ("care", "perspective"), ("main", "rotate"), ("care", "jpeg"), ("care", "blur"), ("main", "dark"),
                ("care", "dark"), ("main", "blur")]


def condition(r: dict) -> str:
    """'turned' for a turned photo, else its corruption ('clean' included)."""
    return "turned" if r.get("turned") else r["corruption"]


def pick_examples(recs: list[dict], n: int = 8) -> list[dict]:
    """The first brand failure and the first date failure (so the figure shows what goes wrong), then one
    read per slot in FIGURE_SLOTS (severity 2 and a sideways turn preferred, a house not shown yet where
    possible)."""
    brand_fail = next((r for r in recs if r["merged"]["brand"] != r["brand"]), None)
    date_fail = next((r for r in recs if r["unique"] and r["merged"]["season"] != r["season"] and r is not brand_fail), None)
    chosen = [r for r in (brand_fail, date_fail) if r]
    for kind, cond in FIGURE_SLOTS:
        if len(chosen) == n:
            break
        pool = sorted((r for r in recs if r["kind"] == kind and condition(r) == cond and r not in chosen),
                      key=lambda r: (r["brand"] in {c["brand"] for c in chosen}, r["severity"] != 2,
                                     r.get("turned") == 180, r["id"]))
        chosen += pool[:1]
    order = ["clean", "turned", *CORRUPTIONS]
    return sorted(chosen, key=lambda r: (order.index(condition(r)), r["kind"], r["id"]))


def _padded(img: Image.Image, size=(640, 480)) -> Image.Image:
    """Fit into a fixed 4:3 frame so every panel has the same size."""
    img = img.copy()
    img.thumbnail(size)
    frame = Image.new("RGB", size, "#ffffff")
    frame.paste(img, ((size[0] - img.width) // 2, (size[1] - img.height) // 2))
    return frame


def _caption(r: dict, width: int = 28) -> str:
    p = r["merged"]
    if r.get("turned"):
        turn = r["passes"].get("turn")
        cond = f"turned {r['turned']}°" + (f", read turned back {turn}°" if turn is not None else "")
    else:
        cond = "clean" if r["corruption"] == "clean" else f"{r['corruption']}, severity {r['severity']}"
    read = " | ".join(label_reader.merge_passes(r["passes"])) or "(nothing)"
    parts = [f"{r['kind']} label, {cond}", f"brand: {p['brand'] or '-'} ({_verdict(p['brand'], r['brand'])})"]
    if p["brand"] != r["brand"]:
        parts.append(f"  true: {r['brand']}")
    if r["season"]:
        got = p["season"] or (" or ".join(p["candidates"]) if 0 < len(p["candidates"]) <= 2 else "-")
        parts.append(f"season: {got} ({_verdict(p['season'], r['season']) if r['unique'] else 'ambiguous'})")
        if p["season"] != r["season"]:
            parts.append(f"  true: {r['season']}")
    wrap = [textwrap.wrap(t, width, subsequent_indent="  ") for t in parts]  # every line fits its column
    read_lines = textwrap.wrap(f"read: {read}", width, max_lines=3, placeholder=" ...")
    return "\n".join(line for lines in [wrap[0], read_lines, *wrap[1:]] for line in lines)


def write_figure(recs: list[dict], specs: list[dict], seed: int) -> None:
    import matplotlib.pyplot as plt

    viz.apply_style()
    examples = pick_examples(recs)
    rows = (len(examples) + 1) // 2
    fig = plt.figure(figsize=(7.0, 1.45 * rows))
    grid = fig.add_gridspec(rows, 4, width_ratios=[1.0, 1.05, 1.0, 1.05], wspace=0.06, hspace=0.12)
    for k, r in enumerate(examples):
        ax_img, ax_txt = fig.add_subplot(grid[k // 2, 2 * (k % 2)]), fig.add_subplot(grid[k // 2, 2 * (k % 2) + 1])
        ax_img.imshow(_padded(image_for(specs[r["id"]], r["corruption"], r["severity"], seed, r.get("turned", 0))))
        for ax in (ax_img, ax_txt):
            ax.axis("off")
        ax_txt.text(0.04, 0.96, _caption(r), transform=ax_txt.transAxes, va="top", fontsize=6.0, color=viz.INK,
                    linespacing=1.25)
    viz.save(fig, "synthetic_labels", FIGURES)


# --- main ---------------------------------------------------------------------------------------------

def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def _load(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def _key(r: dict) -> tuple:
    return r["id"], r["corruption"], r["severity"], r.get("turned", 0)


def reader_fingerprint() -> str:
    """SHA-1 (12 hex) of label_reader.py, which holds the OCR steps: a checkpoint of another version is not resumed."""
    return hashlib.sha1(Path(label_reader.__file__).read_bytes()).hexdigest()[:12]


def ocr_all(todo: list[tuple], specs: list[dict], seed: int, reuse: dict, partial: Path, threads: int = 4,
            gpu: bool = False) -> tuple[list[dict], dict]:
    """OCR passes for every job: read now (EasyOCR), resumed from the checkpoint `partial` of an interrupted run
    (same seed and OCR code), or else taken from `reuse` (reads saved in the results file). The checkpoint is
    rewritten every CHECKPOINT_EVERY photos. Returns (passes, OCR bookkeeping for the results file)."""
    fingerprint, done, resumed_s = reader_fingerprint(), {}, 0.0
    if partial.exists():
        cp = json.loads(partial.read_text())
        if cp.get("seed") == seed and cp.get("label_reader") == fingerprint:
            done, resumed_s = {tuple(k): v for k, v in cp["reads"]}, float(cp.get("runtime_s", 0.0))
    resumed = sum(j in done for j in todo)
    missing = [j for j in todo if j not in done and j not in reuse]
    start = time.time()
    if missing:
        import torch
        from tqdm import tqdm

        torch.set_num_threads(threads)
        reader = label_reader.get_reader(gpu=gpu)
        for k, (i, c, s, t) in enumerate(tqdm(missing, desc="OCR"), 1):
            done[(i, c, s, t)] = label_reader.ocr_passes(image_for(specs[i], c, s, seed, t), reader)
            if k % CHECKPOINT_EVERY == 0 or k == len(missing):
                _atomic_write(partial, json.dumps({"seed": seed, "label_reader": fingerprint,
                                                   "runtime_s": resumed_s + time.time() - start,
                                                   "reads": [[list(key), v] for key, v in done.items()]}))
    passes = [done[j] if j in done else reuse[j] for j in todo]
    n_fresh = sum(j in done for j in todo)
    return passes, {"fresh_reads": n_fresh, "resumed_reads": resumed, "reused_reads": len(todo) - n_fresh,
                    "fresh_runtime_s": round(resumed_s + time.time() - start, 1), "label_reader_sha1": fingerprint}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", choices=list(SETS), help="report set to run (default: development)")
    parser.add_argument("--seed", type=int, help="a custom run with this seed: writes its own results file only")
    parser.add_argument("--per-cell", type=int, nargs=2, metavar=("MAIN", "CARE"),
                        help=f"custom run: labels per corrupted cell (default {PER_CELL['main']} {PER_CELL['care']})")
    parser.add_argument("--tag", help="custom run: its name (default seed<N>), used in the default results file name")
    parser.add_argument("--out", type=Path, help="custom run: results file (default ocr_benchmark_<tag>.json)")
    parser.add_argument("--threads", type=int, default=4, help="torch CPU threads for EasyOCR")
    parser.add_argument("--gpu", action="store_true", help="run EasyOCR on the GPU (default CPU)")
    parser.add_argument("--reuse-ocr", action="store_true",
                        help="re-score the OCR reads saved in the results file; run EasyOCR only on photos without one")
    args = parser.parse_args()
    custom = args.seed is not None
    if custom and args.set:
        parser.error("--set and --seed exclude each other: a report set has a fixed seed")
    if not custom and (args.per_cell or args.tag or args.out):
        parser.error("--per-cell, --tag and --out are for custom runs (--seed); a report set has fixed settings")
    if custom:
        name, seed = args.tag or f"seed{args.seed}", args.seed
        per_cell = dict(zip(("main", "care"), args.per_cell)) if args.per_cell else dict(PER_CELL)
        out = args.out or RESULTS / f"ocr_benchmark_{name}.json"
        if out.resolve() in {s["out"].resolve() for s in SETS.values()}:
            parser.error(f"{out} is a report set's results file, which custom runs never write")
    else:
        name = args.set or "development"
        seed, per_cell, out = SETS[name]["seed"], dict(SETS[name]["per_cell"]), SETS[name]["out"]

    specs = make_specs(seed)
    todo = jobs(specs, per_cell)
    previous = _load(out) if args.reuse_ocr else None
    reuse = {_key(r): r["passes"] for r in previous["records"]} if previous and previous["config"]["seed"] == seed else {}
    partial = out.with_name(out.stem + ".partial.json")
    passes, ocr = ocr_all(todo, specs, seed, reuse, partial, args.threads, args.gpu)
    if ocr["reused_reads"]:
        ocr["reused_note"] = ("reads saved in the previous results file; those without a 'turn' in their passes were "
                              "made before the orientation step (photos as taken, which it rarely turns: see "
                              "orientation.as_taken in a fresh run)")
        ocr["previous_runtime_s"] = previous.get("runtime_s")
    recs = [record(specs[i], c, s, ps, t) for (i, c, s, t), ps in zip(todo, passes)]
    summary = summarize(recs, specs)
    result = {"note": NOTE, "set": name, "set_note": SET_NOTES.get(name, f"Custom run '{name}' (seed {seed}): not a "
                                                                        "report set."),
              "config": {"seed": seed, "n_labels": {k: sum(s["kind"] == k for s in specs) for k in per_cell},
                         "per_cell": per_cell, "turns": list(TURNS), "corruptions": list(CORRUPTIONS),
                         "severities": list(SEVERITIES), "threshold": label_reader.MATCH_THRESHOLD,
                         "rotation_info": label_reader.ROTATIONS, "sideways": label_reader.SIDEWAYS,
                         "upside_down": label_reader.UPSIDE_DOWN, "easyocr": metadata.version("easyocr"), "fonts": FONTS,
                         "torch_threads": args.threads, "ocr": ocr},
              "n_images": len(recs), "runtime_s": ocr["fresh_runtime_s"], **summary, "records": recs}
    _atomic_write(out, json.dumps(result, indent=1, ensure_ascii=False))
    partial.unlink(missing_ok=True)
    if not custom:
        write_table({n: result if n == name else _load(SETS[n]["out"]) for n in SETS})
        if name == "development":
            write_figure(recs, specs, seed)
    c, t, a, o = summary["clean"], summary["turned"], summary["all_corrupted"], summary["orientation"]
    print(f"{name} (seed {seed}): {len(recs)} images ({ocr['fresh_reads']} read now in {ocr['fresh_runtime_s']:.0f} s, "
          f"{ocr['reused_reads']} reused) -> {out}")
    for label, b in (("clean", c), ("turned", t), ("corrupted", a)):
        print(f"  {label}: brand coverage {pct(b['brand']['coverage'])}%, precision {pct(b['brand']['precision'])}% "
              f"(n {b['brand']['n']}); season {pct(b['date']['season_accuracy'])}% (n {b['date']['n']})")
    print(f"  orientation: turned back {pct(o['turned']['turned_back'])}% of {o['turned']['n']} turned photos; "
          f"turned {pct(o['as_taken']['turned_by_reader'])}% of {o['as_taken']['n']} photos as taken")


if __name__ == "__main__":
    main()
