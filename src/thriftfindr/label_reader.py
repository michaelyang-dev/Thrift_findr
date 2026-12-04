"""Read a garment's labels: OCR -> brand (the nine Fashion-Gen houses) and printed date evidence.

A sideways or upside-down photo is turned upright first (ocr_passes: chosen by the shape of the detected
text boxes and by recognition confidence). EasyOCR then detects the text boxes once and reads each twice:
upright, and as thriftfindr.ocr does (also tried at 90/180/270 degrees, the most confident reading kept),
because a confident misreading of a rotated crop can replace a correct upright one (a style code read as
'3'); both readings are kept, upright first, and the boxes of one printed line, which EasyOCR often returns
word by word, are joined into lines. Brand names are matched over runs of adjacent tokens within a line
(datecodes.phrase_score: thriftfindr.ocr's fuzzy matching for long names, at most one wrong letter for
short ones, which have many real neighbours such as Simons or Marella), extended with the houses' sub-line
names and label spellings; date codes are decoded by thriftfindr.datecodes.
Two houses print another house's name, so containment is resolved explicitly: Junya Watanabe labels
(and the care tags of every CDG line) print COMME des GARCONS, so a Junya read, or a care-tag code
whose line letter is J/W/U, explains the CDG match away; Miu Miu and Y-3 labels veto Prada and Yohji
Yamamoto (sister labels outside the classes). fuse() trusts a confident OCR brand over the image model.
"""

from __future__ import annotations

import os
import unicodedata
import re
from functools import cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from thriftfindr import datecodes
from thriftfindr.ocr import normalize

FASHIONGEN_BRANDS = ("Comme des Garcons", "Helmut Lang", "Issey Miyake", "Junya Watanabe", "Maison Margiela",
                     "Prada", "Raf Simons", "Undercover", "Yohji Yamamoto")
# Chosen on the validation label photos of the earlier experiment (scripts/run_ocr.py, candidates 0.6-1.0):
# at 0.8 OCR answered 34% of the test labels and was never wrong (outputs/results/secondhand_labels/ocr.json).
MATCH_THRESHOLD = 0.8
ROTATIONS = [90, 180, 270]  # label photos are often sideways or upside down
MAX_SIDE = 1600  # longer photo side passed to EasyOCR (CPU time grows with the pixel count)
MIN_SIDE = 8  # photos with a shorter side hold no readable text (and EasyOCR's detector fails on them)
BATCH = 16  # recognition batch for the rotated pass (same text as batch 1, checked on synthetic labels; faster)
# Aliases up to EXACT_LEN characters must equal a token run (one wrong letter in PRADA, PARADE, already scores
# 0.8); up to NEAR_EXACT_LEN they may have one wrong character; see datecodes.phrase_score.
EXACT_LEN, NEAR_EXACT_LEN = datecodes.EXACT_LEN, datecodes.NEAR_EXACT_LEN
WEAK = 0.6  # generic sub-line words and the "Y's" mark support a read but never decide it alone
CONTAIN_MIN = 0.7  # a Junya read this good explains a COMME des GARCONS match on the same label
LINE_GAP = 0.5  # boxes whose vertical centres differ by less than this many box heights share a line
ANGLE_TOL = 15.0  # degrees: boxes tilted this close to the photo's dominant text angle can share its lines
# Photo orientation. Lines are only joined across boxes of horizontal text, so a sideways or upside-down
# photo is turned before it is read: when most detected text (by box length) is in boxes taller than wide,
# the photo is also read turned 90 and 270 degrees; when the rotated pass reads it UPSIDE_DOWN times more
# confidently than the upright pass, also turned 180 degrees. The most confident upright reading (summed
# confidence x characters; the photo as taken included) is kept, so a false alarm costs time, not text.
SIDEWAYS = 0.5
UPSIDE_DOWN = 1.5

# (alias, weight, exact). Longer label forms are covered by partial matching (UNDERCOVERISM, JOHN UNDERCOVER,
# MM6 MAISON MARGIELA, MAISON MARTIN MARGIELA, ISSEY MIYAKE MEN, Yohji Yamamoto POUR HOMME, COMME des GARCONS
# HOMME PLUS / SHIRT / PLAY ...); accents are folded first, so GARCONS and GARÇONS match alike. The bare
# MARGIELA (for a name split over two lines) is exact: one letter away are other labels (MARIELA, MARGIELLA).
ALIASES = {
    "Comme des Garcons": [("COMME des GARCONS", 1.0, False), ("CDG", 1.0, True), ("HOMME PLUS", 1.0, True),
                          ("noir kei ninomiya", 1.0, False), ("PLAY", WEAK, True), ("SHIRT", WEAK, True),
                          ("TRICOT", WEAK, True)],
    "Junya Watanabe": [("JUNYA WATANABE", 1.0, False)],
    "Maison Margiela": [("MAISON MARGIELA", 1.0, False), ("MARTIN MARGIELA", 1.0, False), ("MARGIELA", 1.0, True),
                        ("MM6", 1.0, True)],
    "Undercover": [("UNDERCOVER", 1.0, False), ("UNDERCOVERISM", 1.0, False)],
    "Yohji Yamamoto": [("YOHJI YAMAMOTO", 1.0, False), ("Y's", WEAK, True)],
    # HOMME PLISSE and HOMME PLUS are matched exactly: fuzzily they score 0.8-0.89 against each other.
    "Issey Miyake": [("ISSEY MIYAKE", 1.0, False), ("PLEATS PLEASE", 1.0, False), ("HOMME PLISSE", 1.0, True)],
    "Helmut Lang": [("HELMUT LANG", 1.0, False)],
    "Raf Simons": [("RAF SIMONS", 1.0, False)],
    "Prada": [("PRADA", 1.0, True)],
}
VETOES = {"Prada": ("MIU MIU",), "Yohji Yamamoto": ("Y-3",)}  # sister labels, not the class
CONTAINS = {"Junya Watanabe": "Comme des Garcons"}  # the first house's labels also print the second's name
# Words of the first house's name: one of them read next to the second house's name (a Junya label whose
# words were read as separate lines) leaves the second's match weak evidence.
NAME_PARTS = {"Junya Watanabe": ("JUNYA", "WATANABE")}
COMPANY = re.compile(r"GARC[O0]NS\W*C[O0]\b|\bL+[TI]D\b")  # COMME des GARCONS CO.,LTD. as OCR reads it


def text_scores(lines: list[str], brands) -> dict[str, tuple[float, str]]:
    """Brand -> (best alias score x weight, OCR line it was read in), each alias scored by
    datecodes.phrase_score over the token runs of each line. Brands without listed aliases are matched by
    their own name."""
    runs = datecodes.phrase_runs(lines)
    out = {}
    for brand in brands:
        best = (0.0, "")
        for alias, weight, exact in ALIASES.get(brand, [(brand, 1.0, False)]):
            score, i = datecodes.best_match(lines, alias, exact, runs)
            if weight * score > best[0]:
                best = (round(weight * score, 4), lines[i])
        out[brand] = best
    return out


def resolve_text(found: dict[str, tuple[float, str]], lines: list[str]) -> list[str]:
    """Vetoes and containment, in place on text_scores() output; returns notes on what changed."""
    notes = []
    for brand, vetoes in VETOES.items():
        read = any(datecodes.mentions(lines, v, MATCH_THRESHOLD) for v in vetoes)
        if read and found.get(brand, (0,))[0] >= CONTAIN_MIN:
            found[brand] = (0.0, "")
            notes.append(f"{' / '.join(vetoes)} read: a sister label, not {brand}")
    for inner, outer in CONTAINS.items():
        if outer not in found or found[outer][0] < CONTAIN_MIN:
            continue
        parts = NAME_PARTS.get(inner, ())
        if found.get(inner, (0,))[0] >= CONTAIN_MIN:
            found[outer] = (0.0, "")
            notes.append(f"{inner} labels also print {outer}: that match is explained by the {inner} read")
        elif found[outer][0] > WEAK and any(datecodes.mentions(lines, p, MATCH_THRESHOLD) for p in parts):
            found[outer] = (WEAK, found[outer][1])
            notes.append(f"{' or '.join(parts)} read next to {outer}: possibly a {inner} label, which prints "
                         f"{outer} too, so weak evidence")
    return notes


def _house_name_score(photos: list[list[str]]) -> float:
    """COMME des GARCONS as read where it tells the house: not as the company name (COMME des GARCONS
    CO.,LTD.) and not on a photo of a CDG-house care tag (an AD year, D-TK9210 or a code of the house) whose
    style code has no line letter; the care tags of every CDG-house line, Junya Watanabe's included, print it."""
    cdg = "Comme des Garcons"
    plain = []
    for lines in photos:
        tag = datecodes.parse_cdg(lines)
        if tag is None or tag.line is not None:
            plain += [t for t in lines if not COMPANY.search(datecodes.clean(t))]
    return text_scores(plain, [cdg])[cdg][0]


def resolve_code(found: dict[str, tuple[float, str]], date: datecodes.DateEvidence | None,
                 lines: list[str], photos: list[list[str]] | None = None) -> list[str]:
    """The care-tag style code's line letter decides between the two CDG-house classes. J/W/U turns a COMME
    des GARCONS read into Junya Watanabe. Without a line letter, COMME des GARCONS read only on a CDG-house
    care tag or as the company name (_house_name_score) cannot tell Comme des Garcons from Junya Watanabe,
    whose care tags print the same, so it only counts as weak evidence. photos: the lines of each photo
    (default: all lines one photo), so a main label photographed on its own still decides."""
    junya, cdg = "Junya Watanabe", "Comme des Garcons"
    if cdg not in found:
        return []
    if date is not None and date.brand_hint == junya and junya in found and found[cdg][0] > found[junya][0]:
        found[junya], found[cdg] = found[cdg], (0.0, "")
        return [f"care-tag code {date.evidence[0]} has a Junya Watanabe line letter: COMME des GARCONS is the "
                "house name"]
    if date is not None and date.line is not None:  # a CDG-house line letter was read: it has decided
        return []
    if found[cdg][0] > WEAK:
        plain = _house_name_score(photos or [lines])
        if plain < CONTAIN_MIN and plain < found[cdg][0]:  # the read came from care-tag photos or company lines
            found[cdg] = (WEAK, found[cdg][1])
            return ["COMME des GARCONS on a CDG-house care tag without the style code's line letter (Junya "
                    "Watanabe's care tags print it too): weak evidence"]
    return []


def decide(scores: dict[str, float], threshold: float = MATCH_THRESHOLD) -> str | None:
    """Top brand if its score clears threshold and no other brand ties it (ties abstain, as in ocr.match)."""
    ranked = sorted(scores.values(), reverse=True)
    if not ranked or ranked[0] < threshold or (len(ranked) > 1 and ranked[1] == ranked[0]):
        return None
    return max(scores, key=scores.get)


def _date_text(date: datecodes.DateEvidence) -> str:
    if date.season:
        when = date.season
    elif date.candidates:
        when = " or ".join(date.candidates) if len(date.candidates) <= 5 else \
            f"{date.candidates[0]} ... {date.candidates[-1]} ({len(date.candidates)} seasons)"
    else:
        when = f"{date.year_range[0]}-{date.year_range[1]}" if date.year_range else "undated"
    era = f", era {date.era_class}" if date.era_class and not date.season else ""
    return f"date: {' + '.join(date.evidence)} -> {when}{era} ({date.brand_hint}; {date.note})"


def read_text(lines: list[str], brands=None, threshold: float = MATCH_THRESHOLD) -> dict:
    """Brand and date evidence from OCR text lines (read_label without the OCR; the lines count as one photo)."""
    return _read([list(lines)], brands, threshold)


# Sub-lines (the catalog's `subline` column) a label names. Sub-line prices differ several-fold within a house
# (CDG PLAY tops: median $115, CDG main line: $375), so the price uses the sub-line's comparables when the label
# names one. Phrases: (phrase, sub-line); matched as datecodes.mentions (fuzzy for long phrases, exact for short).
# CDG's line words (SHIRT, PLAY, GIRL, ...) are common English words, so they count only in a line that also
# reads GARCONS (the line's label prints COMME des GARCONS SHIRT, PLAY COMME des GARCONS, ...).
SUBLINE_PHRASES = {
    "Comme des Garcons": [("HOMME PLUS", "Homme Plus")],  # CdG CdG: CDG_LINE_WORDS
    "Maison Margiela": [("MM6", "MM6")],
    "Issey Miyake": [("PLEATS PLEASE", "Pleats Please"), ("HOMME PLISSE", "Homme Plisse"),
                     ("ISSEY MIYAKE MEN", "Men")],
    "Junya Watanabe": [("MAN PINK", "Man Pink")],
    "Undercover": [("JOHN UNDERCOVER", "John Undercover")],
    "Raf Simons": [("STERLING RUBY", "Sterling Ruby")],
}
CDG_LINE_WORDS = re.compile(r"GARCONS\W+(SHIRT|PLAY|GIRL|COMME)\b|\b(PLAY|TRICOT)\W+COMME\b")
CDG_WORD_SUBLINE = {"SHIRT": "Shirt", "PLAY": "Play", "GIRL": "Girl", "TRICOT": "Tricot",
                    "COMME": "Comme des Garcons Comme des Garcons"}  # COMME des GARCONS COMME des GARCONS
# Care-tag line letters that name one catalog sub-line (datecodes.CDG_LINES). S is left out: post-2001 S codes
# (SZ-T028) are printed by other lines than SHIRT, whose own codes are S + 5 digits.
CDG_LETTER_SUBLINE = {"F": "Shirt", "A": "Play", "P": "Homme Plus", "N": "Girl", "T": "Tricot",
                      "R": "Comme des Garcons Comme des Garcons", "U": "Man Pink"}


def read_subline(brand: str | None, lines: list[str], date: dict | None = None) -> tuple[str | None, str]:
    """(catalog sub-line or None, how it was read) of a garment of `brand` from its label lines and care-tag code:
    a phrase the label prints first, then a CDG line letter."""
    if brand is None:
        return None, ""
    for phrase, sub in SUBLINE_PHRASES.get(brand, []):
        if datecodes.mentions(lines, phrase, MATCH_THRESHOLD):
            return sub, f"label reads {phrase}"
    if brand == "Comme des Garcons":
        for t in lines:
            m = CDG_LINE_WORDS.search(datecodes.clean(t))
            if m:
                word = m.group(1) or m.group(2)
                return CDG_WORD_SUBLINE[word], f"label reads '{t}'"
    line = (date or {}).get("line")
    letter = next((k for k in CDG_LETTER_SUBLINE if line is not None and datecodes.CDG_LINES[k] == line), None)
    if line == datecodes.CDG_LINES["S"] and not any(re.search(r"\bF[A-Z]-", datecodes.clean(t)) for t in lines):
        letter = None  # SHIRT read from an S code only: ambiguous (see CDG_LETTER_SUBLINE)
    if brand in ("Comme des Garcons", "Junya Watanabe") and letter is not None:
        sub = CDG_LETTER_SUBLINE[letter]
        if (sub == "Man Pink") == (brand == "Junya Watanabe"):
            return sub, f"care-tag line letter {letter}"
    return None, ""


def _read(photos: list[list[str]], brands=None, threshold: float = MATCH_THRESHOLD) -> dict:
    """read_text over the lines of several photos of one garment (which photo a line is on matters only for
    the CDG care-tag rule, resolve_code)."""
    lines = [t for p in photos for t in p]
    found = text_scores(lines, list(brands or FASHIONGEN_BRANDS))
    notes = resolve_text(found, lines)
    date = datecodes.parse(lines, brand=decide({b: s for b, (s, _) in found.items()}, threshold))
    notes += resolve_code(found, date, lines, photos)
    scores = dict(sorted(((b, s) for b, (s, _) in found.items()), key=lambda kv: -kv[1]))
    brand = decide(scores, threshold)
    top = next(iter(scores), None)
    if brand:
        parts = [f"brand: {brand} (score {scores[brand]:.2f}) from '{found[brand][1]}'"]
    elif top and scores[top] > 0:
        parts = [f"brand: abstained (best {top} {scores[top]:.2f} from '{found[top][1]}'; threshold "
                 f"{threshold:.2f}, ties abstain)"]
    else:
        parts = ["brand: no brand name read"]
    parts += notes + ([_date_text(date)] if date else [])
    subline, how = read_subline(brand, lines, date.to_dict() if date else None)
    if subline:
        parts.append(f"sub-line: {subline} ({how})")
    return {"text": list(lines), "brand": brand, "subline": subline, "brand_score": float(scores[top]) if top else 0.0,
            "brand_candidates": scores, "date": date.to_dict() if date else None,
            "era": (date.season or date.era_class) if date else None, "evidence": "; ".join(parts)}


@cache
def _easyocr_reader(gpu: bool):
    import certifi
    import easyocr

    os.environ.setdefault("SSL_CERT_FILE", certifi.where())  # model download via urllib, as in ocr.py
    return easyocr.Reader(["en"], gpu=gpu, verbose=False)


def get_reader(gpu: bool = False):
    """EasyOCR English reader, created on first use and cached per gpu flag (weights ~100 MB, downloaded once)."""
    return _easyocr_reader(bool(gpu))


# Garment-type words printed on labels (care tags list the product for import rules, often in several languages),
# mapped to Fashion-Gen categories. Lower case; matched as whole words after OCR, with a fuzzy fallback.
GARMENT_WORDS = {
    "TOPS": ("t-shirt", "tshirt", "tee", "tank top", "top", "футболка", "майка", "maglietta", "maglia", "camiseta"),
    "SHIRTS": ("shirt", "blouse", "рубашка", "chemise", "camicia", "camisa", "hemd"),
    "SWEATERS": ("sweater", "jumper", "pullover", "cardigan", "hoodie", "sweatshirt", "knit", "свитер", "джемпер",
                 "толстовка", "кардиган", "pull", "maglione", "felpa"),
    "JACKETS & COATS": ("jacket", "coat", "parka", "blouson", "куртка", "пальто", "жакет", "veste", "manteau",
                        "giacca", "cappotto", "giubbotto", "jacke", "mantel"),
    "SUITS & BLAZERS": ("blazer", "suit", "пиджак", "костюм", "giacca da abito"),
    "PANTS": ("pants", "trousers", "брюки", "pantalon", "pantaloni", "hose"),
    "JEANS": ("jeans", "denim pants", "джинсы"),
    "SHORTS": ("shorts", "шорты"),
    "SKIRTS": ("skirt", "юбка", "jupe", "gonna", "rock"),
    "DRESSES": ("dress", "платье", "robe", "abito", "vestito", "kleid"),
    "JUMPSUITS": ("jumpsuit", "overall", "комбинезон", "combinaison", "tuta"),
}
# Sub-line names that contain a garment word but name a line, not the garment (CDG SHIRT makes T-shirts too).
LINE_NAMES = re.compile(r"garc[o0]ns\s*[-=:]*\s*shirt|\bcdg\s*shirt|\bplay\s*shirt")
TYPE_MATCH = 0.8  # fuzzy match of an OCR word to a garment word (difflib ratio), for words of 5+ letters
# OCR often reads Cyrillic letters as look-alike Latin ones (A for А, P for Р) or symbols.
_LOOKALIKE = str.maketrans("ABCEHKMOPTXYaceopxy", "АВСЕНКМОРТХУасеорху")


def garment_type_from_text(lines: list[str], categories=None) -> dict | None:
    """The garment type a label's text names: {"category", "word" (as read), "matched" (the dictionary word),
    "score"} for the best match at or above TYPE_MATCH, or None. Exact whole-word matches win; long words (5+
    letters) also match fuzzily, which tolerates OCR noise such as "@УТБОЛ*А" for "футболка" (T-shirt).
    Short words (tee, top, robe, rock, pull, hose) need an exact match."""
    import difflib

    allowed = set(categories) if categories is not None else set(GARMENT_WORDS)
    text = LINE_NAMES.sub(" ", " ".join(lines).lower())
    best = None
    for cat, words in GARMENT_WORDS.items():
        if cat not in allowed:
            continue
        for w in words:
            if re.search(rf"(?<![\w-]){re.escape(w)}(?![\w-])", text):
                cand = {"category": cat, "word": w, "matched": w, "score": 1.0}
                if best is None or (cand["score"], len(w)) > (best["score"], len(best["matched"])):
                    best = cand
    if best is not None:
        return best
    tokens = re.findall(r"[^\s\d:;,./]+", text)
    for tok in tokens:
        clean = re.sub(r"[^\w-]", "", tok)
        variants = {v for v in (clean, clean.translate(_LOOKALIKE)) if len(v) >= 4}
        if not variants:
            continue
        for cat, words in GARMENT_WORDS.items():
            if cat not in allowed:
                continue
            for w in words:
                if len(w) < 5 or " " in w:
                    continue
                score = max(difflib.SequenceMatcher(None, v, w).ratio() for v in variants if v)
                if score >= TYPE_MATCH and (best is None or score > best["score"]):
                    best = {"category": cat, "word": tok, "matched": w, "score": round(score, 3)}
    return best


@cache
def _multilingual_reader(gpu: bool):
    import certifi
    import easyocr

    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    return easyocr.Reader(["ru", "en"], gpu=gpu, verbose=False)


def read_garment_type(images, categories=None, gpu: bool = False, reader=None,
                      max_side: int = MAX_SIDE) -> dict | None:
    """garment_type_from_text on the labels read with a Russian + English EasyOCR reader (care tags of imported
    clothes often name the product in Russian; the model, ~15 MB, downloads once). Adds "text": the lines read."""
    imgs = _as_list(images)
    if not imgs:
        return None
    reader = reader or _multilingual_reader(bool(gpu))
    lines = [line for img in imgs for line in ocr_lines(img, reader, max_side)]
    found = garment_type_from_text(lines, categories)
    return {**found, "text": lines} if found else None


# --- Apple Vision backend (macOS) -------------------------------------------------------------------------------
# Japanese house and company names as printed on care tags (katakana, spaces and middle dots removed) and the
# Latin line each stands for, so the alias and containment rules above apply unchanged. The CDG company name
# becomes the company line (COMME des GARCONS CO.,LTD.), which _house_name_score already treats as weak
# evidence: the care tags of every CDG-house line, Junya Watanabe's included, print it.
JAPANESE_NAMES = (
    ("コムデギャルソン", "COMME des GARCONS CO.,LTD."),
    ("ジュンヤワタナベ", "JUNYA WATANABE"),
    ("マルジェラジャパン", "MARGIELA JAPAN"),
    ("メゾンマルジェラ", "MAISON MARGIELA"),
    ("マルタンマルジェラ", "MARTIN MARGIELA"),
    ("ヨウジヤマモト", "YOHJI YAMAMOTO"),
    ("イッセイミヤケ", "ISSEY MIYAKE"),
    ("三宅デザイン事務所", "ISSEY MIYAKE"),
    ("プリーツプリーズ", "PLEATS PLEASE"),
    ("アンダーカバー", "UNDERCOVER"),
    ("ヘルムートラング", "HELMUT LANG"),
    ("ラフシモンズ", "RAF SIMONS"),
    ("プラダ", "PRADA"),
)
VISION_PASSES = (("en-US", "fr-FR", "it-IT"), ("ja-JP", "en-US"))  # Latin print first, then Japanese
VISION_TURNS = (0, 90, 270, 180)
GARBLED = re.compile("[\u0400-\u04ff\ue000-\uf8ff]")  # Cyrillic or private-use characters in a Latin-pass line


def ocr_backend() -> str:
    """'vision' (Apple Vision, macOS with pyobjc-framework-Vision) or 'easyocr'. THRIFTFINDR_OCR=easyocr forces
    EasyOCR; the default ('auto') uses Vision where it is available."""
    choice = os.environ.get("THRIFTFINDR_OCR", "auto").lower()
    if choice == "easyocr":
        return "easyocr"
    from thriftfindr import vision_ocr

    if choice == "vision" and not vision_ocr.available():
        raise RuntimeError("THRIFTFINDR_OCR=vision needs macOS and pyobjc-framework-Vision")
    return "vision" if vision_ocr.available() else "easyocr"


def _japanese_lines(lines: list[str]) -> list[str]:
    """Latin stand-ins for the Japanese house / company names read in lines (JAPANESE_NAMES)."""
    out = []
    for t in lines:
        folded = re.sub(r"[\s・･·\.]", "", unicodedata.normalize("NFKC", t))
        out += [latin for kana, latin in JAPANESE_NAMES if kana in folded and latin not in out]
    return out


def vision_lines(image, max_side: int = MAX_SIDE) -> list[str]:
    """Text lines of one photo with Apple Vision: the photo is read at each of VISION_TURNS with Latin languages
    and the most confident turn is kept (summed confidence x characters, as for EasyOCR); that turn is read again
    with Japanese first. Returns the Latin lines, then Japanese-pass lines they lack, then Latin stand-ins for
    Japanese house names (_japanese_lines). Text is NFKC-normalised (full-width letters and digits)."""
    from thriftfindr import vision_ocr

    img = _to_pil(image)
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side))
    if min(img.size) < MIN_SIDE:
        return []
    best = None
    for turn in VISION_TURNS:
        view = img if turn == 0 else img.rotate(turn, expand=True)
        res = vision_ocr.readtext(view, VISION_PASSES[0])
        if best is None or _confidence(res) > _confidence(best[1]):
            best = (view, res)
        if turn == 0 and tall_share([r[0] for r in res]) <= SIDEWAYS and _confidence(res) > 0:
            break  # upright text read: no need to turn
    view, latin = best
    japanese = vision_ocr.readtext(view, VISION_PASSES[1])
    clean = lambda rs: [unicodedata.normalize("NFKC", t).replace("・", "-").strip() for t in group_lines(rs)]
    # The Latin pass reads Japanese print as look-alike Cyrillic or private-use glyphs ('BлSHa477'), which the date
    # decoder could take for a style code: such lines are dropped (the Japanese pass reads them properly).
    lines = [t for t in clean(latin) if t and not GARBLED.search(t)]
    lines += [t for t in clean(japanese) if t and t not in lines]
    return lines + [t for t in _japanese_lines(lines) if t not in lines]


def _rgb(im: Image.Image) -> Image.Image:
    """RGB copy; transparency is laid on white (a label cut out on a transparent background keeps its text)."""
    if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        return Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")
    return im.convert("RGB")


def _to_pil(image) -> Image.Image:
    """An RGB copy of a path (turned as its EXIF orientation says, as phone photos need), PIL image or array
    (uint8, or floats in 0-1 or 0-255); the caller's image is never resized in place."""
    if isinstance(image, (str, Path)):
        with Image.open(image) as im:
            return _rgb(ImageOps.exif_transpose(im))
    if isinstance(image, np.ndarray):
        arr = image
        if arr.dtype.kind in "fb":
            arr = arr.astype(float) * (255.0 if arr.size and float(np.nanmax(arr)) <= 1.0 else 1.0)
            arr = np.nan_to_num(arr).clip(0, 255).round().astype(np.uint8)
        return _rgb(Image.fromarray(arr))
    return _rgb(image)


def _as_list(images) -> list:
    if images is None:
        return []
    if isinstance(images, (str, Path, Image.Image, np.ndarray)):
        return [images]
    return list(images)


def _points(box) -> bool:
    """Whether box is EasyOCR's four (x, y) corners, clockwise from the top left."""
    try:
        return len(box) == 4 and all(len(pt) == 2 for pt in box)
    except TypeError:
        return False


def group_lines(results) -> list[str]:
    """EasyOCR (box, text, confidence) results -> text lines, top to bottom. EasyOCR often returns the words
    of one printed line as separate boxes ('JUNYA' | 'WATANABE', 'COMM.' | '22760/0091'), which matching
    within a line would never join. So the photo's tilt is undone (the median top-edge angle of the boxes
    wider than tall), and boxes within ANGLE_TOL of that angle whose vertical centres then lie within LINE_GAP
    box heights of each other form one line, read left to right; other boxes stay lines of their own."""
    if not all(_points(box) for box, *_ in results):
        return [text for _, text, *_ in results]  # no usable boxes (e.g. a test double): keep the order
    pts = [np.asarray(box, dtype=float)[:4] for box, *_ in results]
    angles = [np.degrees(np.arctan2(p[1, 1] - p[0, 1], p[1, 0] - p[0, 0])) for p in pts]
    wide = [a for a, p in zip(angles, pts) if np.linalg.norm(p[1] - p[0]) >= np.linalg.norm(p[3] - p[0])]
    tilt = float(np.median(wide)) if wide else 0.0
    c, s = np.cos(np.radians(tilt)), np.sin(np.radians(tilt))
    items = []
    for p, angle, (_, text, *_) in zip(pts, angles, results):
        x, y = p[:, 0] * c + p[:, 1] * s, p[:, 1] * c - p[:, 0] * s  # coordinates with the tilt undone
        items.append((y.mean(), np.ptp(y), x.mean(), abs(angle - tilt) <= ANGLE_TOL, text))
    rows: list[list] = []  # [centre y, height, aligned, [(centre x, text)]]
    for y, h, x, aligned, text in sorted(items, key=lambda it: it[0]):
        if aligned and rows and rows[-1][2] and abs(y - rows[-1][0]) <= LINE_GAP * max(h, rows[-1][1]):
            rows[-1][3].append((x, text))
        else:
            rows.append([y, h, aligned, [(x, text)]])
    return [" ".join(t for _, t in sorted(words)) for *_, words in rows]


def _sides(box) -> tuple[float, float]:
    """(width, height) of an EasyOCR detection: [x_min, x_max, y_min, y_max] or four corner points."""
    if _points(box):
        p = np.asarray(box, dtype=float)
        return float(np.linalg.norm(p[1] - p[0])), float(np.linalg.norm(p[3] - p[0]))
    x0, x1, y0, y1 = (float(v) for v in box[:4])
    return x1 - x0, y1 - y0


def tall_share(boxes) -> float:
    """Share of the detected text, by box length (the longer side), in boxes taller than wide."""
    sides = [_sides(b) for b in boxes]
    total = sum(max(w, h) for w, h in sides)
    return sum(h for w, h in sides if h > w) / total if total > 0 else 0.0


def _confidence(results) -> float:
    """Summed confidence x characters of EasyOCR results (box, text, confidence)."""
    return sum(float(r[2]) * len(normalize(str(r[1]))) for r in results)


def _detect_upright(arr: np.ndarray, reader):
    """(boxes, upright reading) of one photo array, or None when no text box is detected."""
    horizontal, free = reader.detect(arr)
    boxes = (horizontal[0], free[0])
    return (boxes, reader.recognize(arr, *boxes)) if boxes[0] or boxes[1] else None


def ocr_passes(image, reader, max_side: int = MAX_SIDE) -> dict:
    """Two readings of one photo from a single text detection, grouped into lines (group_lines): "rotated",
    each box as thriftfindr.ocr reads it (also tried at 90/180/270 degrees, the most confident reading kept),
    and "upright", each box as is; "turn": the degrees (counter-clockwise) the photo was turned first to put
    its text upright (0, 90, 180, 270; see SIDEWAYS). A reader with only readtext() gives the rotated
    reading of the photo as taken alone."""
    img = _to_pil(image)
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side))
    arr = np.asarray(img)
    if min(arr.shape[:2]) < MIN_SIDE:
        return {"rotated": [], "upright": [], "turn": 0}
    if not (hasattr(reader, "detect") and hasattr(reader, "recognize")):
        return {"rotated": group_lines(reader.readtext(arr, rotation_info=ROTATIONS)), "upright": [], "turn": 0}
    first = _detect_upright(arr, reader)
    if first is None:
        return {"rotated": [], "upright": [], "turn": 0}
    views = {0: (arr, *first)}  # turn -> (photo array, boxes, upright reading)
    sideways = tall_share(first[0][0] + first[0][1]) > SIDEWAYS
    for turn in (90, 270) if sideways else ():
        turned = np.ascontiguousarray(np.rot90(arr, turn // 90))
        if (got := _detect_upright(turned, reader)) is not None:
            views[turn] = (turned, *got)
    turn = max(views, key=lambda t: _confidence(views[t][2]))
    view, boxes, upright = views[turn]
    rotated = reader.recognize(view, *boxes, rotation_info=ROTATIONS, batch_size=BATCH)
    if not sideways and _confidence(rotated) > UPSIDE_DOWN * _confidence(upright):
        turned = np.ascontiguousarray(np.rot90(arr, 2))
        got = _detect_upright(turned, reader)
        if got is not None and _confidence(got[1]) > _confidence(upright):
            turn, (view, boxes, upright) = 180, (turned, *got)
            rotated = reader.recognize(view, *boxes, rotation_info=ROTATIONS, batch_size=BATCH)
    return {"rotated": group_lines(rotated), "upright": group_lines(upright), "turn": turn}


def merge_passes(passes: dict) -> list[str]:
    """The upright reading plus every rotated line it lacks. The photo is turned upright first (ocr_passes),
    so the upright reading comes first: its lines stay in order for codes printed over several lines (a
    Margiela season label), and on upright text a confident misreading of a rotated crop (a style code read
    as '3') can only add a line. The rotated reading adds boxes printed at another angle."""
    upright = list(passes.get("upright") or [])
    return upright + [t for t in dict.fromkeys(passes.get("rotated") or []) if t not in upright]


def ocr_lines(image, reader, max_side: int = MAX_SIDE) -> list[str]:
    """Text lines of one photo (both passes of ocr_passes, merged)."""
    return merge_passes(ocr_passes(image, reader, max_side))


def read_label(images, brands=None, reader=None, gpu: bool = False, threshold: float = MATCH_THRESHOLD,
               max_side: int = MAX_SIDE) -> dict:
    """OCR the photos of one garment's labels (PIL images, RGB arrays or paths; e.g. main label + care tag)
    and read them. Returns {"text": OCR lines, "brand": class or None (abstains below threshold or on a tie),
    "brand_score", "brand_candidates": {brand: score after the containment rules}, "date": a
    datecodes.DateEvidence as a dict or None, "era": its season, else its era class, "evidence": a
    readable account}. reader: an easyocr.Reader (or anything with its detect() and recognize(), or just
    readtext()); default a cached English reader on the CPU unless gpu=True."""
    imgs = _as_list(images)
    if imgs and reader is None and ocr_backend() == "vision":
        return _read([vision_lines(img, max_side) for img in imgs], brands, threshold)
    if imgs and reader is None:
        reader = get_reader(gpu)
    return _read([ocr_lines(img, reader, max_side) for img in imgs], brands, threshold)


def fuse(image_probs: dict[str, float], ocr_result: dict | None,
         threshold: float = MATCH_THRESHOLD) -> tuple[str | None, str, str]:
    """Final brand from the image model's class probabilities and a read_label() result: the OCR brand
    when its score clears threshold (unique, and one of the model's classes), else the image model's top
    class. Returns (brand, source in {"ocr", "image"}, note)."""
    image_brand = max(image_probs, key=image_probs.get) if image_probs else None
    scores = (ocr_result or {}).get("brand_candidates") or {}
    ocr_brand = decide(scores, threshold)
    if ocr_brand is not None and (not image_probs or ocr_brand in image_probs):
        read = f"OCR read {ocr_brand} ({scores[ocr_brand]:.2f} >= {threshold:.2f})"
        if image_brand is None:
            return ocr_brand, "ocr", read + "; no image prediction"
        if ocr_brand == image_brand:
            return ocr_brand, "ocr", read + "; the image model agrees"
        p = image_probs[image_brand]
        return ocr_brand, "ocr", f"{read}, overriding the image model's {image_brand} (p = {p:.2f})"
    if ocr_brand is not None:
        note = f"OCR read {ocr_brand}, which is not one of the image model's classes"
    elif scores and max(scores.values()) > 0:
        best = max(scores, key=scores.get)
        note = f"OCR abstained (best {best} {scores[best]:.2f} < {threshold:.2f}, or a tie)"
    else:
        note = "no brand name read"
    return image_brand, "image", note + "; image model's top class"
