"""Printed date codes on archive labels -> season evidence, following configs/brand_eras.yaml.

Four of the nine houses print something that dates the garment. Comme des Garcons (every sub-line,
and Junya Watanabe, which uses the house system) prints an AD production year and a style code whose
second character is a season letter (before 2001, a season digit after the hyphen); Maison Margiela
printed season labels (to c. 1993), a care-tag COMM. number (1999-SS2010) and "YYYY 01/02" (from
AW2010); Undercover's product code went through seven formats; Yohji Yamamoto's code carries a season
letter that repeats across decades. Each parser encodes the yaml's rules for one house (sources and
confidence per era are in the yaml) and tolerates OCR noise: every character is coerced to the class
its position requires (O/0, I/1, S/5, Z/2, B/8, G/6) and hyphens and spaces are optional. Formats that
look like ordinary label text are read only with the house's context (its name read, or the brand given):
SHIRT's S/W codes, pre-2001 CDG codes (or an AD year), Margiela's season labels and 'YYYY 01' codes, and
Undercover's formats 1-5. When the evidence fits several seasons, all are returned as candidates and
season stays None. brand_hint always names the house whose system decoded the date.
Seasons are named like the Fashion-Gen classes: SS = spring/summer, FW = autumn/winter (the yaml's AW).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass
from functools import cache

import yaml

from thriftfindr import paths
from thriftfindr.ocr import MAX_JOIN, normalize, partial_ratio

ERAS_YAML = paths.REPO_ROOT / "configs" / "brand_eras.yaml"
LATEST = 2027  # CDG cycle 3 predicts S = SS2027 and T = AW2027 (unconfirmed); nothing later is printed yet
CONFIDENCE = {"high": 0.9, "medium": 0.6, "low": 0.3}  # the yaml's per-era ratings as numbers
HALVED = 0.5  # confidence factor when two pieces of evidence disagree or only the rare reading fits

# Characters OCR may put in a letter / digit position of a code, and how to coerce them.
LET, DIG = "A-Z012568", "0-9OQDIL|SZBG"
TO_LETTER = str.maketrans("012568", "OIZSGB")
TO_DIGIT = str.maketrans("OQDIL|SZBG", "0001115286")
SEP = r"\s?-?\s?"  # the hyphen inside a code is often dropped or read with spaces around it
MAX_FIXES = {"cdg": 1, "long": 2}  # coerced characters allowed per code: CDG codes are short, others longer


@dataclass
class DateEvidence:
    brand_hint: str                     # house class the code belongs to (Junya Watanabe for CDG lines J/W/U)
    season: str | None                  # "SS2011" / "FW2009" when exactly one season fits
    year: int | None                    # that season's (collection) year, not the production year
    year_range: tuple[int, int] | None  # earliest and latest year consistent with the evidence
    candidates: list[str]               # every season consistent with the evidence, oldest first
    era_class: str | None               # proposed_classes label when the whole range falls in one class
    evidence: list[str]                 # the OCR strings that were decoded
    confidence: float                   # yaml rating of the rule used (0.9/0.6/0.3), halved on conflicts
    line: str | None = None             # sub-line named by the code, e.g. "Homme Plus"
    note: str = ""                      # how the date was decoded

    def to_dict(self) -> dict:
        return asdict(self)


def clean(line: str) -> str:
    """Upper-case ASCII; en dashes, underscores and tildes (frequent OCR readings of '-') become '-', and runs
    of whitespace (OCR spacing is noise: 'COM.   58238/992') one space."""
    text = "".join(c for c in unicodedata.normalize("NFKD", line) if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", re.sub(r"[‐‑‒–—―−~_]", "-", text.upper()))


# Matching a phrase (a house name, a distributor) in OCR text. Fuzzy matching is what makes misread names
# count, but a short name has many real neighbours (SIMONS, MARIELA, MARELLA are other labels), so how close a
# reading must be grows with the phrase's length (label_reader's MATCH_THRESHOLD was chosen for long names).
EXACT_LEN = 5        # phrases this short must equal the text exactly (one wrong letter in PRADA gives PARADE)
NEAR_EXACT_LEN = 10  # phrases this short may differ from the text by at most one character
NEAR_MISS = 0.6      # score cap for a short phrase read with two or more wrong characters (weak evidence)
SPACED_MIN = 4       # this many one-character tokens in a row are one letter-spaced word (C O M M E)


def _tokens(line: str) -> list[str]:
    """Normalised tokens of one line; SPACED_MIN or more one-character tokens in a row are merged into one
    letter-spaced word (woven wordmarks are often letter-spaced, and EasyOCR then returns one box per letter)."""
    out, spaced = [], []
    for token in (normalize(t) for t in clean(line).split()):
        if len(token) == 1:
            spaced.append(token)
            continue
        out += ["".join(spaced)] if len(spaced) >= SPACED_MIN else spaced
        out, spaced = out + ([token] if token else []), []
    return out + (["".join(spaced)] if len(spaced) >= SPACED_MIN else spaced)


def phrase_runs(lines: list[str]) -> dict[str, list[tuple[int, int]]]:
    """Runs of up to MAX_JOIN adjacent tokens within a line, normalised -> [(line index, tokens joined)];
    each run is also kept with digits read as look-alike letters (C0MME -> COMME)."""
    out: dict[str, list[tuple[int, int]]] = {}
    for i, line in enumerate(lines):
        tokens = _tokens(line)
        for a in range(len(tokens)):
            for b in range(a + 1, min(a + MAX_JOIN, len(tokens)) + 1):
                run = "".join(tokens[a:b])
                for r in dict.fromkeys((run, run.translate(TO_LETTER))):
                    out.setdefault(r, []).append((i, b - a))
    return out


def edits_in(target: str, text: str) -> int:
    """Fewest one-character edits (substitution, insertion, deletion) that make target appear in text."""
    prev = [0] * (len(text) + 1)  # the match may start anywhere in text ...
    for i, a in enumerate(target, 1):
        cur = [i]
        for j, b in enumerate(text, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a != b)))
        prev = cur
    return min(prev)  # ... and end anywhere


def phrase_score(phrase: str, run: str, tokens: int = 1, exact: bool = False) -> float:
    """How well one normalised token run (joined from `tokens` OCR tokens) reads phrase, 0-1. Phrases of
    EXACT_LEN characters or fewer (or exact ones) must equal the run, joined from at most as many tokens as
    the phrase has words (so 'MM 6' or 'C D G' do not read MM6 or CDG). Longer phrases are matched fuzzily
    (thriftfindr.ocr.partial_ratio) but a run shorter than the phrase scores at most the share of it that it
    covers (SIMONS is 6/9 of RAF SIMONS), and phrases of up to NEAR_EXACT_LEN characters read with two or
    more wrong characters score at most NEAR_MISS (MARIELLA is not MARGIELA)."""
    target = normalize(clean(phrase))
    if not target or not run:
        return 0.0
    if exact or len(target) <= EXACT_LEN:
        return float(run == target and tokens <= len(clean(phrase).split()))
    score = min(partial_ratio(target, run), len(run) / len(target))
    if len(target) <= NEAR_EXACT_LEN and score > NEAR_MISS and edits_in(target, run) > 1:
        score = NEAR_MISS
    return score


def best_match(lines: list[str], phrase: str, exact: bool = False,
               runs: dict[str, list[tuple[int, int]]] | None = None) -> tuple[float, int | None]:
    """(best phrase_score over the token runs of lines, index of the line it was read in, or None)."""
    runs = phrase_runs(lines) if runs is None else runs
    best: tuple[float, int | None] = (0.0, None)
    for run, where in runs.items():
        for i, n in where:
            if (score := phrase_score(phrase, run, n, exact)) > best[0]:
                best = (score, i)
    return best


def mentions(lines: list[str], phrase: str, min_ratio: float = 0.85, exact: bool = False) -> bool:
    """Whether the OCR text contains phrase within one line (phrase_score of at least min_ratio)."""
    return best_match(lines, phrase, exact)[0] >= min_ratio


def season_name(half: str, year: int) -> str:
    return f"{half}{year}"


def season_key(name: str) -> tuple[int, bool]:
    return int(name[2:]), name.startswith("FW")


@cache
def proposed_classes() -> dict[str, list[tuple[str, int, float]]]:
    """House -> [(label, first year, last year)] from the yaml; a label ending in '-' is open-ended."""
    raw = yaml.safe_load(ERAS_YAML.read_text())["proposed_classes"]
    return {house: [(c["label"], c["years"][0], float("inf") if c["label"].endswith("-") else c["years"][1])
                    for c in classes] for house, classes in raw.items()}


CLASS_HOUSE = {"Junya Watanabe": "Comme des Garcons"}  # Junya codes follow the CDG house system and its eras


def era_class(brand: str, year_range: tuple[int, int] | None) -> str | None:
    """The proposed class that contains the whole year range (None if the range straddles a class
    boundary or the house has no proposed classes)."""
    if year_range is None:
        return None
    for label, lo, hi in proposed_classes().get(CLASS_HOUSE.get(brand, brand), []):
        if lo <= year_range[0] and year_range[1] <= hi:
            return label
    return None


def _result(brand: str, seasons, evidence: list[str], confidence: float, notes: list[str],
            year_range: tuple[int, int] | None = None, line: str | None = None) -> DateEvidence:
    cands = sorted({season_name(h, y) for h, y in seasons}, key=season_key)
    if cands:
        years = [int(c[2:]) for c in cands]
        year_range = (min(years), max(years))
    only = cands[0] if len(cands) == 1 else None
    year = int(only[2:]) if only else (year_range[0] if year_range and year_range[0] == year_range[1] else None)
    return DateEvidence(brand, only, year, year_range, cands, era_class(brand, year_range),
                        list(dict.fromkeys(evidence)), round(confidence, 3), line, "; ".join(dict.fromkeys(notes)))


def _fixes(raw: str, fixed: str) -> int:
    """Characters coerced to fit a code (MAX_FIXES). O read for 0 is free: in most fonts the two are one
    glyph, so it says nothing about whether the text is a code (HI-S5OO is HI-S500)."""
    return sum(a != b and (a, b) != ("O", "0") for a, b in zip(raw, fixed))


def _matches(pattern: re.Pattern, lines: list[str], decode) -> list[tuple[int, tuple[int, int, int], dict]]:
    """Every (overlapping) match of pattern in each line that decode accepts: (fixes, span, value).
    Patterns wrap the whole code in a lookahead group 1 so that overlapping candidates are all seen."""
    out = []
    for i, line in enumerate(lines):
        for m in pattern.finditer(line):
            got = decode(m)
            if got is not None:
                out.append((got[0], (i, m.start(1), m.end(1)), got[1]))
    return out


def _non_overlapping(found: list) -> list[dict]:
    """Where matches overlap keep the one with the fewest coerced characters, then the longest."""
    kept = []
    for fixes, span, value in sorted(found, key=lambda f: (f[0], f[1][1] - f[1][2], f[1])):
        if all(span[0] != s[0] or span[2] <= s[1] or s[2] <= span[1] for _, s, _ in kept):
            kept.append((fixes, span, value))
    return [v for _, _, v in sorted(kept, key=lambda f: f[1])]


# --- Comme des Garcons house (incl. Junya Watanabe) -------------------------------------------------

CDG_LINES = {  # line letters (Truss; geeksblog; bazzstore), the first character of the style code
    "G": "Comme des Garcons", "R": "Comme des Garcons Comme des Garcons / robe de chambre",
    "T": "tricot Comme des Garcons (Tao from SS2022)", "3": "tao Comme des Garcons / Noir Kei Ninomiya",
    "P": "Homme Plus", "H": "Homme", "D": "Homme Deux", "I": "Homme Homme", "J": "Junya Watanabe",
    "W": "Junya Watanabe MAN / eYe", "U": "Junya Watanabe MAN PINK", "A": "PLAY (Noir before 2001)",
    "1": "BLACK Comme des Garcons", "N": "Comme des Garcons GIRL", "E": "Ganryu (export main line before 2001)",
    "B": "parfums", "O": "non-collection goods", "V": "non-collection goods", "F": "SHIRT", "S": "SHIRT",
    "X": "Homme Plus export (before 2001)",
}
JUNYA_LINES = frozenset("JWU")
CDG_LINE_YEARS = {"F": (2021, LATEST), "W": (2001, LATEST), "U": (2003, 2005)}  # documented line dates
CDG_GARMENTS = frozenset("JCNVTOSPBAUK")  # J jacket, C coat, N knit, V vest, T top, O dress, S skirt, ...
NO_SEASON = {"Z": "Z = staple item, no season", "X": "X = fixed letter (PLAY from AD2023, other goods)"}

POST2001 = re.compile(rf"(?=((?<![A-Z0-9])([A-Z0-9])([{LET}]){SEP}([{LET}])([{DIG}]{{3}}))(?![0-9]))")
# Pre-2001 codes end in a size letter or 0 (PJ-10033, without one, is accepted only with its hyphen). Their
# shape (two characters + six digits) is common on other tags, so they are read only next to an AD year or
# D-TK9210 or with the house's name, never from digits alone (10123450), and never after the abbreviations
# RN (US registration number), NO (number) or PO (purchase order), which read like lines R, N and P.
PRE2001 = re.compile(rf"(?=((?<![A-Z0-9])([A-Z0-9])([{LET}])(\s?-?\s?)([01OIL|])([{DIG}]{{4}})([SML0O5]?))(?![A-Z0-9]))")
NOT_CODES = frozenset({"RN", "NO", "PO"})
# SHIRT's S/W codes (S25102) look like any S/W/5 + 5 digits, so they are read only on a label that names
# COMME des GARCONS and SHIRT (the line's label reads COMME des GARCONS SHIRT); 'DRESS SHIRT' is not enough.
SHIRT_CODE = re.compile(rf"(?=((?<![A-Z0-9])([SW5])([{DIG}]{{5}}))(?![0-9]))")
CDG_NAME = "COMME des GARCONS"
AD_YEAR = re.compile(rf"(?<![A-Z])[A4]\s?\.?\s?[DO]\s?\.?\s?([{DIG}]{{4}})(?![0-9])")
D_TK = re.compile(rf"D{SEP}TK\s?([{DIG}]{{4}})")


def cdg_letter_seasons(letter: str) -> list[tuple[str, int]]:
    """Every (half, year) a post-2001 CDG season letter can stand for (yaml decoder): pairs in the first
    series (A/B = SS2001, C/D = AW2001 ... K/L = AW2003), then one letter per season M = SS2004 ... T = AW2007,
    A = SS2008 ... T = AW2017, and A = SS2018 again (S = SS2027, T = AW2027 predicted)."""
    i = ord(letter) - ord("A")
    if not 0 <= i <= 19:
        return []

    def single(base: int) -> tuple[str, int]:
        return ("SS" if i % 2 == 0 else "FW"), base + i // 2

    first = (("SS" if (i // 2) % 2 == 0 else "FW"), 2001 + i // 4) if i <= 11 else single(1998)
    return [s for s in (first, single(2008), single(2018)) if s[1] <= LATEST]


def _ad_fit(half: str, year: int, ad: int) -> str | None:
    """'usual' when the AD (production) year is the normal one for the season (AW goods the same year,
    SS goods the previous year), 'rare' for SS goods made in the same year (note.com), else None."""
    if (half == "FW" and ad == year) or (half == "SS" and ad == year - 1):
        return "usual"
    return "rare" if half == "SS" and ad == year else None


def _ad_seasons(ads: list[int]) -> set[tuple[str, int]]:
    return {("FW", ad) for ad in ads} | {("SS", ad + 1) for ad in ads}


def _line_letter(raw: str) -> str:
    return raw if raw in "13" else raw.translate(TO_LETTER)


def _abbreviation(m: re.Match) -> bool:
    """Whether a code match is one of NOT_CODES followed by digits only (RN 0123, PO-12345)."""
    return m.group(2) + m.group(3) in NOT_CODES and re.sub(r"\W", "", m.group(1)[2:]).isdigit()


def _cdg_post(m: re.Match) -> tuple[int, dict] | None:
    raw, line, key, garment, digits = m.group(1), _line_letter(m.group(2)), *m.group(3, 4, 5)
    key, garment, digits = key.translate(TO_LETTER), garment.translate(TO_LETTER), digits.translate(TO_DIGIT)
    fixes = _fixes("".join(m.group(2, 3, 4, 5)), line + key + garment + digits)
    if line not in CDG_LINES or garment not in CDG_GARMENTS or not digits.isdigit() or fixes > MAX_FIXES["cdg"]:
        return None
    return fixes, {"kind": "post2001", "raw": raw.strip(), "code": f"{line}{key}-{garment}{digits}", "line": line,
                   "key": key, "abbreviation": _abbreviation(m)}


def _cdg_pre(m: re.Match) -> tuple[int, dict] | None:
    raw, line, garment, sep, half, digits, size = m.group(1), _line_letter(m.group(2)), *m.group(3, 4, 5, 6, 7)
    prefix = m.group(2) + m.group(3)
    garment, half, digits = garment.translate(TO_LETTER), half.translate(TO_DIGIT), digits.translate(TO_DIGIT)
    size = {"O": "0", "5": "S"}.get(size, size)  # 0 read as O, S read as 5
    fixes = _fixes("".join(m.group(2, 3, 5, 6, 7)), line + garment + half + digits + size)
    if (line not in CDG_LINES or not garment.isalpha() or not digits.isdigit() or fixes > MAX_FIXES["cdg"]
            or not (size or "-" in sep) or prefix in NOT_CODES or prefix.isdigit()):  # RN 104950, 10123450
        return None
    return fixes, {"kind": "pre2001", "raw": raw.strip(), "code": f"{line}{garment}-{half}{digits}{size}",
                   "line": line, "key": half}


def _cdg_shirt(m: re.Match) -> tuple[int, dict] | None:
    key, digits = m.group(2).replace("5", "S"), m.group(3).translate(TO_DIGIT)
    year = 2000 + int(digits[:2]) - 8 if digits.isdigit() else 0
    fixes = _fixes(m.group(2) + m.group(3), key + digits)
    if not 2001 <= year <= 2020 or fixes > MAX_FIXES["cdg"]:
        return None
    return fixes, {"kind": "shirt", "raw": m.group(1), "code": key + digits, "line": "S",
                                        "key": key, "year": year}


def _cdg_seasons(code: dict, ads: list[int]) -> tuple[set[tuple[str, int]], float, str]:
    """(seasons, confidence, note) for one decoded code, using the AD years when there are any."""
    kind, key, conf = code["kind"], code["key"], CONFIDENCE["high"]
    if kind == "shirt":
        return ({("SS" if key == "S" else "FW", code["year"])}, CONFIDENCE["medium"],
                f"SHIRT code {code['code']}: S/W + (year + 8)")
    if kind == "pre2001":
        half = "FW" if key == "0" else "SS"
        if not ads:
            first = 1981 if half == "FW" else 1982  # typed codes from AW1981; the old format lasts into 2001
            return ({(half, y) for y in range(first, first + 21)}, CONFIDENCE["medium"],
                    f"pre-2001 code {code['code']} ({half} by its season digit) without AD year")
        if not all(1988 <= ad <= 2001 for ad in ads):
            conf *= HALVED
        return ({(half, ad + (half == "SS")) for ad in ads}, conf,
                f"pre-2001 code {code['code']}: digit {key} = {'AW' if key == '0' else 'SS'}, AD N -> "
                f"{'AW N' if key == '0' else 'SS N+1'}")
    if key in NO_SEASON or not "A" <= key <= "T":
        why = NO_SEASON.get(key, f"second letter {key} is not a season letter")
        if not ads and code["line"] in CDG_LINE_YEARS:  # no AD year: the line's documented years bound the date
            lo, hi = CDG_LINE_YEARS[code["line"]]
            return ({(h, y) for y in range(lo, hi + 1) for h in ("SS", "FW")}, CONFIDENCE["medium"],
                    f"{code['code']}: {why}; line {code['line']} ({CDG_LINES[code['line']]}) made {lo}-{hi}")
        return _ad_seasons(ads), conf, f"{code['code']}: {why}" + ("; AD year only" if ads else "")
    lo, hi = CDG_LINE_YEARS.get(code["line"], (2001, LATEST))
    letter = [s for s in cdg_letter_seasons(key) if lo <= s[1] <= hi]
    if not letter:  # the line did not exist in any season the letter names: keep them all, trust less
        letter, conf = cdg_letter_seasons(key), conf * HALVED
    if not ads:
        return set(letter), conf, f"season letter {key} without AD year: one candidate per letter cycle"
    usual = {s for s in letter for ad in ads if _ad_fit(*s, ad) == "usual"}
    if usual:
        return usual, conf, f"season letter {key} + AD year"
    rare = {s for s in letter for ad in ads if _ad_fit(*s, ad) == "rare"}
    if rare:  # SS made the same year is rare; the next letter (the same year's FW) misread as this one is not
        return (rare | {("FW", y) for _, y in rare}, conf * HALVED,
                f"season letter {key} + AD year fits only SS made the same year (rare), or FW of that year "
                "with the letter misread")
    return set(letter), conf * HALVED, f"AD year does not fit season letter {key}"


def parse_cdg(lines: list[str], context: bool = False) -> DateEvidence | None:
    """AD year, style code and D-TK9210 on Comme des Garcons / Junya Watanabe care tags. Post-2001 codes are
    specific enough to read anywhere; pre-2001 codes need an AD year, D-TK9210 or the house (context, or
    COMME des GARCONS read), and SHIRT's S/W codes need COMME des GARCONS and SHIRT on the label."""
    text = [clean(t) for t in lines]
    joined = " ".join(text)
    ads = [(m.group(0).strip(), int(y)) for m in AD_YEAR.finditer(joined)
           if (y := m.group(1).translate(TO_DIGIT)).isdigit() and 1988 <= int(y) <= LATEST]
    dtk = [m.group(0) for m in D_TK.finditer(joined) if m.group(1).translate(TO_DIGIT) == "9210"]
    named = mentions(lines, CDG_NAME)
    house = bool(ads or dtk or context or named)
    # A post-2001 code shaped like an abbreviation + number (RN 0123, NO 0123) is one only on a CDG-house tag:
    # there PO-0879 is Homme Plus season O with the garment letter O read as 0.
    found = [f for f in _matches(POST2001, text, _cdg_post) if house or not f[2]["abbreviation"]]
    if house:
        found += _matches(PRE2001, text, _cdg_pre)
    if named and mentions(lines, "SHIRT"):
        found += _matches(SHIRT_CODE, text, _cdg_shirt)
    codes = _non_overlapping(found)
    if not (codes or ads or dtk):
        return None
    ad_years = sorted({y for _, y in ads})
    evidence = [c["raw"] for c in codes] + [a for a, _ in ads] + dtk
    decoded = [(code, *_cdg_seasons(code, ad_years)) for code in codes]  # (code, seasons, confidence, note)
    notes, conf, seasons = [d[3] for d in decoded], CONFIDENCE["high"], None
    dated = [d for d in decoded if d[1]]
    if dated:
        # Codes that agree: the seasons they share, rated by the best-fitting one (a misread code that is still
        # consistent costs nothing). Codes that disagree (often one code read twice, once misread): the best
        # fit's seasons (all of the equally good fits' seasons on a tie), at half its confidence.
        seasons = set.intersection(*(d[1] for d in dated))
        conf = max(d[2] for d in dated)
        if not seasons:
            best = [d for d in dated if d[2] == conf]
            seasons, conf = set().union(*(d[1] for d in best)), conf * HALVED
            notes.append(f"codes disagree ({', '.join(d[0]['code'] for d in dated)}): kept "
                         + (f"{best[0][0]['code']}, the best fit" if len(best) == 1 else "every equally good fit"))
    elif decoded:
        conf = min(d[2] for d in decoded)
    if seasons is None:
        seasons = _ad_seasons(ad_years)
        if ad_years:
            notes.append("AD (production) year only: AW of that year or SS of the next")
    year_range = None
    if dtk:
        inside = {s for s in seasons if 1984 <= s[1] <= 1998}
        if not seasons:
            year_range, conf = (1984, 1998), min(conf, CONFIDENCE["medium"])
            notes.append("D-TK9210 printed on Japanese care labels c. SS1984-SS1998")
        elif inside:
            seasons = inside
            notes.append("D-TK9210 (c. SS1984-SS1998) narrows the candidates")
        else:
            conf *= HALVED
            notes.append("D-TK9210 (c. SS1984-SS1998) conflicts with the code")
    lead = max(dated, key=lambda d: d[2])[0] if dated else (codes[0] if codes else None)  # the best-fitting code
    line = lead["line"] if lead else None
    brand = "Junya Watanabe" if line in JUNYA_LINES else "Comme des Garcons"
    return _result(brand, seasons, evidence, conf, notes, year_range, CDG_LINES.get(line))


# --- Maison Margiela ------------------------------------------------------------------------------

MARGIELA_LABEL = (  # printed season labels 1988-c.1993; NGV transcribes AUTOMNE as AUTUMNE, so accept both
    (re.compile(r"PRINT[EF]MP[S5]?\W{0,3}(?:E\s?T\s?E\W{0,3})?(19[89]\d)"), "SS"),
    (re.compile(r"AUT[OU]M[NM]E\W{0,3}(?:H\s?I\s?V\s?E\s?R\W{0,3})?(19[89]\d)"), "FW"),
)
# A comma is a misread slash; COMM. is often read with one M (COM. 58238/992).
COMM = re.compile(r"C[O0]MM?\b\W{0,3}((?:[0-9OQDIL|]+[\s/.,-]{0,2}){1,3})")
YEAR_HALF = re.compile(r"(?<![0-9])(20[12][0-9])\s?[-/.]?\s?0\s?([12])(?![0-9])")
D_HG = re.compile(rf"D{SEP}HG\s?([{DIG}]{{4}})")
MARGIELA_PHRASES = (  # (phrases that must all be read, years, confidence, note) from the yaml's Margiela entries
    (("MARTIN", "MARGIELA"), (1988, 2015), "medium", "'Martin' dropped from the house name in 2015"),
    (("ORIZZONTI",), (1998, 2001), "medium", "Japan distributor Orizzonti, AW1998-AW2001"),
    (("KOKONOE",), (2000, 2001), "medium", "Japan distributor KOKONOE CO.,LTD., AW2000-AW2001"),
    (("MARGIELA JAPAN",), (2018, LATEST), "medium", "Japan distributor Margiela Japan, from SS2018"),
)
GRID_MIN = 10  # distinct numbers 0-23 that make a label the numbered line grid ...
GRID_RUN = 5  # ... with at least this many consecutive ones (a size row 0 2 4 ... 22 is not the grid)
# The house's names as label_reader matches them (the bare MARGIELA exactly): with one of them, the 0-23 grid
# or brand context, a label is Margiela's, which the generic season labels and 'YYYY 01' codes need.
MARGIELA_NAMES = (("MAISON MARGIELA", False), ("MARTIN MARGIELA", False), ("MARGIELA", True), ("MM6", True))


def _comm_season(raw: str) -> tuple[str, int] | None:
    """COMM. number -> season: the last three digits are YY + 1 (SS) or 2 (AW), which also covers the
    four-digit form (0042 = AW2004) and 00101 = SS2010 (geeksblog, Truss)."""
    groups = [g for g in re.findall(r"\d+", raw.translate(TO_DIGIT)) if len(g) >= 3]
    if not groups:
        return None
    yy, half = int(groups[-1][-3:-1]), groups[-1][-1]
    year = 1900 + yy if yy >= 90 else 2000 + yy
    if half not in "12" or not 1999 <= year <= 2010 or (year, half) == (2010, "2"):
        return None
    return ("SS" if half == "1" else "FW"), year


def _consecutive(run: str) -> list[int]:
    """A grid row read without spaces -> its numbers: '0123456789' -> [0, ..., 9], '10111213' -> [10, ..., 13].
    Only runs starting like a row (0, 10, 17) count, so serial numbers such as 12345 do not."""
    for start in (0, 10, 17):
        out, i, n = [], 0, start
        while i < len(run) and run.startswith(str(n), i) and n <= 23:
            out.append(n)
            i, n = i + len(str(n)), n + 1
        if i == len(run) and len(out) >= 3:
            return out
    return []


def grid_numbers(lines: list[str]) -> set[int]:
    """Numbers 0-23 in the text, as separate tokens or run together (the Margiela 0-23 line grid)."""
    nums = set()
    for line in lines:
        for run in re.findall(r"\d+", clean(line)):
            nums.update(_consecutive(run) or ([int(run)] if len(run) <= 2 and int(run) <= 23 else []))
    return nums


def is_grid(lines: list[str]) -> bool:
    """Whether the text is the numbered 0-23 line label: GRID_MIN numbers, GRID_RUN of them consecutive."""
    nums = grid_numbers(lines)
    longest = max((next(k for k in range(25) if n + k not in nums) for n in nums if n - 1 not in nums), default=0)
    return len(nums) >= GRID_MIN and longest >= GRID_RUN


def parse_margiela(lines: list[str], context: bool = False) -> DateEvidence | None:
    """Season labels, COMM. numbers and 'YYYY 01/02' codes (exact seasons), plus label cues that bound the
    year: the 0-23 grid (from 1997), 'Martin' in the name (to 2015) or not (from 2015), Japan distributor
    tags. Season labels ('COLLECTION / AUTOMNE HIVER / 1991') and 'YYYY 01/02' are generic French text and
    numbers, so they are only read with Margiela context (brand given, or MARGIELA_NAMES or the grid read)."""
    text = [clean(t) for t in lines]
    joined = " ".join(text)
    high, medium, low = CONFIDENCE["high"], CONFIDENCE["medium"], CONFIDENCE["low"]
    grid = is_grid(lines)
    house = context or grid or any(mentions(lines, name, exact=e) for name, e in MARGIELA_NAMES)
    exact = [(half, int(m.group(1)), m.group(0), high, "printed season label (1988-c.1993)")
             for pattern, half in MARGIELA_LABEL for m in pattern.finditer(joined)
             if house and 1988 <= int(m.group(1)) <= 1996]
    exact += [(*s, m.group(0).strip(), medium, "care-tag COMM. number: last digits = year + season (SS1999-SS2010)")
              for m in COMM.finditer(joined) if (s := _comm_season(m.group(1)))]
    if house:
        exact += [("SS" if m.group(2) == "1" else "FW", int(m.group(1)), m.group(0), medium,
                   "care code 'YYYY 01' (SS) / 'YYYY 02' (AW), from AW2010")
                  for m in YEAR_HALF.finditer(joined) if 2010 <= int(m.group(1)) < LATEST]
    ranges = [(1997, LATEST, "numbered 0-23 label", high, "numbered 0-23 line label (from 1997)")] if grid else []
    ranges += [(1996, 1998, m.group(0), medium, "Japan distributor tag D-HG1118, AW1996-SS1998")
               for m in D_HG.finditer(joined) if m.group(1).translate(TO_DIGIT) == "1118"]
    ranges += [(*years, " ".join(phrases), CONFIDENCE[level], note) for phrases, years, level, note in MARGIELA_PHRASES
               if all(mentions(lines, p) for p in phrases)]
    if mentions(lines, "MAISON MARGIELA") and not mentions(lines, "MARTIN"):
        ranges.append((2015, LATEST, "MAISON MARGIELA", low,
                       "'Maison Margiela' without 'Martin' (from 2015; the switch season is unresolved)"))
    if not exact and not ranges:
        return None
    seasons = {(h, y) for h, y, *_ in exact}
    conf = min([c for *_, c, _ in exact] or [1.0]) * (HALVED if len(seasons) > 1 else 1.0)
    evidence, notes = [e[2] for e in exact], [e[4] for e in exact]
    lo, hi = 1988, LATEST
    for rlo, rhi, raw, level, note in sorted(ranges, key=lambda r: -r[3]):  # most reliable cue first
        nlo, nhi = max(lo, rlo), min(hi, rhi)
        if nlo > nhi or (seasons and not any(nlo <= y <= nhi for _, y in seasons)):
            notes.append(f"ignored, conflicts with stronger evidence: {note}")
            continue
        lo, hi = nlo, nhi
        evidence.append(raw)
        notes.append(note)
        if not exact:
            conf = min(conf, level)
    seasons = {s for s in seasons if lo <= s[1] <= hi}
    line = "MM6" if mentions(lines, "MM6", exact=True) else None
    return _result("Maison Margiela", seasons, evidence, conf, notes, None if seasons else (lo, hi), line)


# --- Undercover -----------------------------------------------------------------------------------

BLOCK = rf"[{DIG}][0-9A-Z][{DIG}]{{2}}"  # 4 characters; the 2nd marks the category (0-9, A, E, F, W)
UC_F7 = re.compile(rf"(?=((?<![A-Z0-9])U\s?([CSPI])\s?([12IL|Z])\s?([A-F8])\s?({BLOCK})(?:\s?-\s?[0-9])?)(?![0-9]))")
UC_F6 = re.compile(rf"(?=((?<![A-Z0-9])U\s?([CS])\s?([P-Z25])\s?({BLOCK})(?:\s?-\s?[0-9])?)(?![0-9]))")
UC_PREFIX = {"UC": None, "US": "the Shepherd UNDERCOVER", "UP": "pre-collection",
             "UI": "UI line (possibly the revived UNDERCOVERISM, unverified)"}
UC_1999_2004 = {"C": ("SS", 1999), "Q": ("FW", 1999), "K": ("SS", 2000), "D": ("FW", 2000), "Z": ("SS", 2001),
                "S": ("FW", 2001), "J": ("SS", 2002), "M": ("FW", 2002), "U": ("SS", 2003), "V": ("FW", 2003),
                "E": ("SS", 2004), "B": ("FW", 2004)}
UC_TOKEN_FORMATS = (  # formats 1-5 (single source, geeksblog), only read with Undercover context
    (re.compile(r"[A-Z0-9]{2}([0-9])([SW])[A-Z0-9]{4}"), "medium",
     "8-character code: 3rd = year digit, 4th = S/W (to SS1998)"),
    (re.compile(r"([CQKDZSJMUVEB])([0-9]{2,3})"), "low",
     "letter + 2-3 digits, irregular season letter (SS1999-AW2004)"),
    (re.compile(r"([567])([SA])[0-9]{2,5}(?:-[0-9])?"), "low", "year digit + S/A (SS2005-AW2007)"),
    (re.compile(r"([A-O])[0-9]{4}(?:-[0-9])?"), "medium", "leading season letter A = SS2008 ... O = SS2015"),
    (re.compile(r"([A-Z]{2})([L-O])[0-9]{4}(?:-[0-9])?"), "medium",
     "John / Sue UNDERCOVER: season letter third (AW2013-SS2015)"),
)


def _uc_letter_season(letter: str) -> tuple[str, int]:
    """One letter per season from A = SS2008 (format 5) through Z = AW2020 (format 6)."""
    i = ord(letter) - ord("A")
    return ("SS" if i % 2 == 0 else "FW"), 2008 + i // 2


def _uc_block(raw: str) -> str | None:
    fixed = raw[0].translate(TO_DIGIT) + (raw[1] if raw[1] in "AEFW" else raw[1].translate(TO_DIGIT)) + \
        raw[2:].translate(TO_DIGIT)
    return fixed if (fixed[0] + fixed[2:]).isdigit() and (fixed[1].isdigit() or fixed[1] in "AEFW") else None


def _uc7(m: re.Match) -> tuple[int, dict] | None:
    prefix, half, letter, raw_block = m.group(2, 3, 4, 5)
    half, letter, block = half.translate(TO_DIGIT), letter.translate(TO_LETTER), _uc_block(raw_block)
    if half not in "12" or block is None:
        return None
    fixes = _fixes(m.group(3) + m.group(4) + raw_block, half + letter + block)
    if fixes > MAX_FIXES["long"]:
        return None
    return fixes, {"raw": m.group(1), "code": f"U{prefix}{half}{letter}{block}", "prefix": "U" + prefix,
                   "season": ("SS" if half == "1" else "FW", 2021 + ord(letter) - ord("A")), "level": "high",
                   "note": "'U?' + 1 (SS) / 2 (AW) + year letter A = 2021 (from SS2021)"}


def _uc6(m: re.Match) -> tuple[int, dict] | None:
    prefix, letter, raw_block = m.group(2, 3, 4)
    letter, block = letter.translate(TO_LETTER), _uc_block(raw_block)
    fixes = _fixes(m.group(3) + raw_block, letter + block) if block else 0
    if block is None or fixes > MAX_FIXES["long"]:
        return None
    return fixes, {
        "raw": m.group(1), "code": f"U{prefix}{letter}{block}", "prefix": "U" + prefix,
        "season": _uc_letter_season(letter), "level": "high",
        "note": "'UC'/'US' + season letter P = AW2015 ... Z = AW2020 (AW2015-AW2020)"}


def _uc_token_season(k: int, m: re.Match) -> tuple[str, int] | None:
    if k == 0:  # 199X, only up to SS1998 (AW1998 codes are digits only)
        year = 1990 + int(m.group(1))
        return None if year > 1998 or (year, m.group(2)) == (1998, "W") else ("SS" if m.group(2) == "S" else "FW", year)
    if k == 1:
        return UC_1999_2004[m.group(1)]
    if k == 2:
        return ("SS" if m.group(2) == "S" else "FW"), 2000 + int(m.group(1))
    if k == 3:
        return _uc_letter_season(m.group(1))
    return None if m.group(1) in UC_PREFIX else _uc_letter_season(m.group(2))


# Formats 1-5 look like many other tokens (M65, S123, a bust size B83), so a token counts only where a code
# is printed: alone on its line, or after a code word (STYLE / No. / ART. / CODE); bust sizes never count.
UC_CODE_WORDS = frozenset({"STYLE", "NO", "ART", "CODE", "ITEM"})
BODY_SIZE = re.compile(r"[BWH][0-9]{2}")  # Japanese body measurements: B83 W64 H91


def _uc_code_tokens(text: list[str]) -> list[str]:
    """Tokens that stand where a product code is printed (see UC_CODE_WORDS)."""
    out = []
    for line in text:
        tokens = [t.strip(".,;:()[]#") for t in line.split()]
        tokens = [t for t in tokens if t]
        out += tokens if len(tokens) == 1 else [t for prev, t in zip(tokens, tokens[1:]) if prev in UC_CODE_WORDS]
    return [t for t in out if not BODY_SIZE.fullmatch(t)]


def _uc_token(token: str) -> dict | None:
    for k, (pattern, level, note) in enumerate(UC_TOKEN_FORMATS):
        if (m := pattern.fullmatch(token)) and (season := _uc_token_season(k, m)):
            return {"raw": token, "code": token, "prefix": None, "season": season, "level": level, "note": note}
    return None


def parse_undercover(lines: list[str], context: bool = False) -> DateEvidence | None:
    """Undercover product codes: 'UC'-style codes from AW2015 (formats 6-7, confirmed by retailer and
    official-store codes) always; the older, less specific formats 1-5 only with Undercover context and
    where a code is printed (_uc_code_tokens)."""
    text = [clean(t) for t in lines]
    codes = _non_overlapping(_matches(UC_F7, text, _uc7) + _matches(UC_F6, text, _uc6))
    if not codes and (context or mentions(lines, "UNDERCOVER")):
        codes = [c for t in _uc_code_tokens(text) if (c := _uc_token(t))]
    if not codes:
        return None
    seasons = {c["season"] for c in codes}
    conf = min(CONFIDENCE[c["level"]] for c in codes) * (HALVED if len(seasons) > 1 else 1.0)
    line = UC_PREFIX.get(codes[0]["prefix"]) if codes[0]["prefix"] else None
    return _result("Undercover", seasons, [c["raw"] for c in codes], conf, [c["note"] for c in codes], line=line)


# --- Yohji Yamamoto -------------------------------------------------------------------------------

YOHJI_TABLE = (  # season letters, verbatim from the yaml (Truss SS1993-AW2020, geeksblog SS1992-AW2026)
    "SS92 Z, AW92 S, SS93 O, AW93 P, SS94 T, AW94 V, SS95 B, AW95 E, SS96 F, AW96 G, SS97 U, AW97 I, SS98 J, AW98 Y, "
    "SS99 C, AW99 N, SS00 B, AW00 T, SS01 X, AW01 V, SS02 E, AW02 M, SS03 Q, AW03 U, SS04 Z, AW04 J, SS05 Y, AW05 N, "
    "SS06 R, AW06 B, SS07 T, AW07 X, SS08 M, AW08 E, SS09 V, AW09 Z, SS10 J, AW10 C, SS11 O, AW11 P, SS12 B, AW12 D, "
    "SS13 X, AW13 Q, SS14 G, AW14 F, SS15 U, AW15 Y, SS16 O, AW16 R, SS17 D, AW17 K, SS18 W, AW18 V, SS19 H, AW19 C, "
    "SS20 N, AW20 R, SS21 D, AW21 X, SS22 G, AW22 V or E, SS23 Z, AW23 J, SS24 S, AW24 O, SS25 P, AW25 M or L, "
    "SS26 K, AW26 W")
YOHJI_LINES = {"F": "women's", "H": "Pour Homme", "M": "Y's men's"}
YOHJI = re.compile(rf"(?=((?<![A-Z0-9])([FHM])([{LET}]){SEP}([{LET}])([{DIG}]{{2}}){SEP}([{DIG}]{{3}})"
                   rf"(?:\s?-\s?[0-9])?)(?![0-9]))")


@cache
def yohji_letters() -> dict[str, list[tuple[str, int]]]:
    out: dict[str, list[tuple[str, int]]] = {}
    for entry in YOHJI_TABLE.split(", "):
        when, letters = entry.split(" ", 1)
        yy = int(when[2:])
        for letter in letters.split(" or "):
            out.setdefault(letter, []).append(("SS" if when[:2] == "SS" else "FW", 1900 + yy if yy >= 90 else 2000 + yy))
    return out


def _yohji(m: re.Match) -> tuple[int, dict] | None:
    line, key, item, d2, d3 = m.group(2), *m.group(3, 4, 5, 6)
    key, item, d2, d3 = key.translate(TO_LETTER), item.translate(TO_LETTER), d2.translate(TO_DIGIT), d3.translate(TO_DIGIT)
    fixes = _fixes("".join(m.group(3, 4, 5, 6)), key + item + d2 + d3)
    if key not in yohji_letters() or not item.isalpha() or not (d2 + d3).isdigit() or fixes > MAX_FIXES["long"]:
        return None
    return fixes, {"raw": m.group(1), "code": f"{line}{key}-{item}{d2}-{d3}", "line": line, "key": key}


def parse_yohji(lines: list[str], context: bool = False) -> DateEvidence | None:
    """[line][season letter]-[item][2 digits]-[3 digits] product codes (no codes before SS1992). A letter
    names up to five seasons; the yaml narrows them with visual cues (logo, size format, care printing)
    that text alone does not give, so all candidates are returned."""
    codes = _non_overlapping(_matches(YOHJI, [clean(t) for t in lines], _yohji))
    if not codes:
        return None
    seasons = set(yohji_letters()[codes[0]["key"]])
    for code in codes[1:]:
        seasons &= set(yohji_letters()[code["key"]]) or seasons
    notes = [f"season letter {codes[0]['key']} (letters repeat across decades)"]
    return _result("Yohji Yamamoto", seasons, [c["raw"] for c in codes], CONFIDENCE["medium"], notes,
                   line=YOHJI_LINES[codes[0]["line"]])


# --- entry point ----------------------------------------------------------------------------------

PARSERS = {"Comme des Garcons": parse_cdg, "Junya Watanabe": parse_cdg, "Maison Margiela": parse_margiela,
           "Undercover": parse_undercover, "Yohji Yamamoto": parse_yohji}


def _specificity(r: DateEvidence) -> tuple:
    return r.season is not None, -(len(r.candidates) or 99), r.confidence


def parse(lines: list[str] | str, brand: str | None = None) -> DateEvidence | None:
    """Date evidence in OCR text lines. With a brand (a class name) only that house's parser runs, with its
    context-dependent formats enabled; without one every parser runs and the most specific result wins.
    Houses without a printed date system (Helmut Lang, Issey Miyake, Prada, Raf Simons) give None."""
    lines = lines.splitlines() if isinstance(lines, str) else list(lines)
    if brand is not None:
        return PARSERS[brand](lines, context=True) if brand in PARSERS else None
    found = [r for f in dict.fromkeys(PARSERS.values()) if (r := f(lines))]
    return max(found, key=_specificity, default=None)
