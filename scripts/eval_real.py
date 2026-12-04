"""Evaluate Thrift Findr on our own thrift-store photos (how to shoot and label them: docs/real_photos.md).

python scripts/eval_real.py [--labels data/real/labels.csv] [--images data/real/images] [--out outputs/real]
                            [--checkpoint PATH] [--no-ocr] [--limit N]

The labels CSV has one row per photo, with the columns of configs/real_photos_template.csv (only item_id,
file and photo_type are required; header case and spaces don't matter). An item's fields (category, brand,
season, year, prices, source) may be filled on any one of its rows, and its notes on several. Every item is
checked field by field before the model runs: a value that can't be read (e.g. a price that isn't a number)
is left blank and listed under "problems", spellings that were normalized (AW16 -> FW2016, CDG -> Comme des
Garcons, jacket -> JACKETS & COATS) under "notes"; an item without a category the model knows is skipped.
Each item is predicted once, from all its garment photos plus its label and care-tag photos (a photo that
can't be opened is left out). The notes on the photos (blurry, dark, ...) are printed under each item.
Writes to --out (git-ignored, since the photos may be private): predictions.csv (one row per item),
metrics.json (the model and every setting it used, with their sources; brand accuracy and top-3 from the
image alone and with OCR, season and year accuracy, price error against the resale price and the resale /
retail ratio; the problems and notes) and report.html (one card per item: thumbnails with the centre square
the model sees, predictions vs truth, comparables).
"""

from __future__ import annotations

import argparse
import base64
import difflib
import html
import io
import json
import math
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.stats import spearmanr

from thriftfindr import paths
from thriftfindr.evaluation import group_bootstrap_ci
from thriftfindr.inference import ThriftFindr, open_image, season_year

COLUMNS = ["item_id", "file", "photo_type", "category", "brand", "season", "year", "price_paid", "resale_price",
           "source", "notes"]
REQUIRED = ["item_id", "file", "photo_type"]
ITEM_FIELDS = COLUMNS[3:]
PHOTO_TYPES = {"garment": "garments", "label": "labels", "care_tag": "labels"}
PHOTO_TYPE_ALIASES = {"front": "garment", "back": "garment", "photo": "garment", "brand_label": "label",
                      "main_label": "label", "neck_label": "label", "care": "care_tag", "caretag": "care_tag",
                      "care_label": "care_tag", "tag": "care_tag"}
# Common garment names -> Fashion-Gen category (folded, singular). Applied only when the CSV's category is not
# one of the model's own names; every mapping is reported.
CATEGORY_SYNONYMS = {
    "dress": "DRESSES", "gown": "DRESSES",
    "jacket": "JACKETS & COATS", "coat": "JACKETS & COATS", "jacketcoat": "JACKETS & COATS",
    "jacketandcoat": "JACKETS & COATS", "outerwear": "JACKETS & COATS", "parka": "JACKETS & COATS",
    "bomber": "JACKETS & COATS", "blouson": "JACKETS & COATS", "trenchcoat": "JACKETS & COATS",
    "jean": "JEANS", "denim": "JEANS",
    "jumpsuit": "JUMPSUITS", "overall": "JUMPSUITS", "boilersuit": "JUMPSUITS",
    "pant": "PANTS", "trouser": "PANTS", "slack": "PANTS", "chino": "PANTS", "sweatpant": "PANTS",
    "shirt": "SHIRTS", "blouse": "SHIRTS",
    "short": "SHORTS",
    "skirt": "SKIRTS",
    "suit": "SUITS & BLAZERS", "blazer": "SUITS & BLAZERS", "suitandblazer": "SUITS & BLAZERS",
    "suitblazer": "SUITS & BLAZERS", "tuxedo": "SUITS & BLAZERS",
    "sweater": "SWEATERS", "knit": "SWEATERS", "knitwear": "SWEATERS", "cardigan": "SWEATERS",
    "pullover": "SWEATERS", "sweatshirt": "SWEATERS", "hoodie": "SWEATERS",
    "top": "TOPS", "tshirt": "TOPS", "tee": "TOPS", "tank": "TOPS", "tanktop": "TOPS", "polo": "TOPS",
    "camisole": "TOPS",
}
# Sub-lines and label spellings counted under their house, as Fashion-Gen files them (docs/real_photos.md);
# folded. Matched as a prefix ("cdg..." = CDG Homme Plus, CDG Play, ...) or anywhere in the folded name.
BRAND_PREFIXES = {"cdg": "Comme des Garcons", "mm6": "Maison Margiela"}
BRAND_ALIASES = {"commedesgarcons": "Comme des Garcons", "hommeplus": "Comme des Garcons",
                 "noirkeininomiya": "Comme des Garcons", "margiela": "Maison Margiela",
                 "pleatsplease": "Issey Miyake", "hommeplisse": "Issey Miyake", "isseymiyake": "Issey Miyake"}
# A house's short name written alone (the whole folded name), counted as the house with a note.
SHORT_NAMES = {"commedes": "Comme des Garcons", "helmut": "Helmut Lang", "issey": "Issey Miyake",
               "junya": "Junya Watanabe", "raf": "Raf Simons", "yohji": "Yohji Yamamoto"}
SISTER_LABELS = ("miumiu", "y3")  # Miu Miu (Prada's sister label) and Y-3 (adidas x Yohji) are not the classes
CLOSE_NAME = 0.8  # a brand this similar (difflib ratio, folded) to a class name is reported as a likely typo
CENTURY = 30  # a two-digit year up to this is 20xx, above it 19xx (FW98 = FW1998)
SEASON_HALVES = {"ss": "SS", "spring": "SS", "summer": "SS", "springsummer": "SS",  # after removing ' &/-'
                 "fw": "FW", "aw": "FW", "fall": "FW", "autumn": "FW", "winter": "FW", "fallwinter": "FW",
                 "autumnwinter": "FW"}
SEASON_RE = re.compile(r"(?i)^(?P<half>s/s|f/w|a/w|ss|fw|aw|spring\s*[/&-]?\s*summer|(?:fall|autumn)\s*[/&-]?\s*"
                       r"winter|spring|summer|fall|autumn|winter)\s*[-/' ]?\s*(?P<year>\d{4}|\d{2})$")
SEASON_RE_YEAR_FIRST = re.compile(r"(?i)^(?P<year>\d{4})\s*[-/ ]?\s*(?P<half>ss|fw|aw)$")


def _fold(s: str) -> str:
    """Lower case without accents or punctuation: 'Comme des Garçons' -> 'commedesgarcons'."""
    return re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower())


def _header(c: str) -> str:
    """'Item ID ' -> 'item_id', 'Photo-Type' -> 'photo_type'."""
    return re.sub(r"[\s\-]+", "_", str(c).strip().lower())


def _full_year(y: int) -> int:
    return y if y >= 100 else (2000 + y if y <= CENTURY else 1900 + y)


def parse_season(raw: str) -> tuple[str | None, str | None]:
    """(season as SS/FW + four-digit year, error): 'FW2016', 'AW16', 'aw 2016', 'S/S 16', 'Fall/Winter 2016',
    '2016FW' all read; blank is (None, None)."""
    s = raw.strip()
    if not s:
        return None, None
    m = SEASON_RE.fullmatch(s) or SEASON_RE_YEAR_FIRST.fullmatch(s)
    if not m:
        return None, f"season {raw!r} not understood (write e.g. SS2016 or FW2016)"
    half = SEASON_HALVES[re.sub(r"[\s&/-]", "", m["half"].lower())]
    return f"{half}{_full_year(int(m['year']))}", None


def parse_year(raw: str) -> tuple[int | None, str | None]:
    """(four-digit year, error); '2016.0' (a spreadsheet export) reads as 2016."""
    s = raw.strip()
    if not s:
        return None, None
    m = re.fullmatch(r"(\d{4})(?:\.0+)?", s)
    if not m:
        return None, f"year {raw!r} is not a four-digit year"
    return int(m[1]), None


def parse_usd(raw: str, column: str) -> tuple[float, str | None]:
    """(amount in USD or NaN, error): '45', '$45', '45 USD', 'US$1,200' read; other currencies don't."""
    s = re.sub(r"(?i)us\$|usd|\$|,|\s", "", raw)
    if not s:
        return float("nan"), None if not raw.strip() else f"{column} {raw!r} is not a USD amount"
    try:
        v = float(s)
    except ValueError:
        return float("nan"), f"{column} {raw!r} is not a USD amount (numbers only, in USD)"
    if not math.isfinite(v) or v < 0:
        return float("nan"), f"{column} {raw!r} is not a USD amount"
    return v, None


def parse_category(raw: str, finder) -> tuple[str | None, str | None]:
    """(the model's category, message): its own names in any letter case silently; a common garment name
    (CATEGORY_SYNONYMS, singular or plural) with a note; else None with the reason."""
    if not raw.strip():
        return None, "no category (column 'category'): the model needs one"
    try:
        return finder.canonical_category(raw), None
    except ValueError:
        pass
    f = _fold(raw.replace("&", " and "))
    for key in (f, f[:-2] if f.endswith("es") else None, f[:-1] if f.endswith("s") else None):
        cat = CATEGORY_SYNONYMS.get(key) if key else None
        if cat in finder.categories:
            return cat, f"category {raw!r} read as {cat}"
    by_fold = {_fold(c.replace("&", " and ")): c for c in finder.categories}
    if f in by_fold:
        return by_fold[f], f"category {raw!r} read as {by_fold[f]}"
    return None, f"unknown category {raw!r} (column 'category'; use one of {', '.join(finder.categories)})"


def parse_brand(raw: str, classes) -> tuple[str, bool, str | None]:
    """(brand, one of the model's classes?, note). Exact names in any spelling of accents and punctuation map
    silently; sub-lines and label spellings (CDG..., MM6, Maison Martin Margiela, Pleats Please, Junya Watanabe
    for any name containing it) map to their house with a note; Miu Miu and Y-3 stay other brands; a name close
    to a class name is kept as written, with a note that it may be a typo."""
    if not raw.strip():
        return "", False, None
    by_fold = {_fold(b): b for b in classes}
    f = _fold(raw)
    if f in by_fold:
        return by_fold[f], True, None
    if any(f.startswith(s) or s in f for s in SISTER_LABELS):
        return raw, False, f"brand {raw!r} is a sister label, counted as another brand"
    if "junyawatanabe" in f and "Junya Watanabe" in classes:
        return "Junya Watanabe", True, f"brand {raw!r} counted as Junya Watanabe"
    if SHORT_NAMES.get(f) in classes:
        return SHORT_NAMES[f], True, f"brand {raw!r} counted as {SHORT_NAMES[f]} (short name)"
    found = {b for k, b in by_fold.items() if k in f}
    found |= {b for p, b in BRAND_PREFIXES.items() if f.startswith(p) and b in classes}
    found |= {b for a, b in BRAND_ALIASES.items() if a in f and b in classes}
    if len(found) == 1:
        brand = found.pop()
        return brand, True, f"brand {raw!r} counted as {brand} (sub-line or label spelling)"
    if len(found) > 1:
        return raw, False, f"brand {raw!r} names several houses ({', '.join(sorted(found))}): counted as another brand"
    close = max(classes, key=lambda b: difflib.SequenceMatcher(None, f, _fold(b)).ratio())
    if difflib.SequenceMatcher(None, f, _fold(close)).ratio() >= CLOSE_NAME:
        return raw, False, f"brand {raw!r} is close to {close} but counted as another brand: fix the CSV if it is {close}"
    return raw, False, None


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    """Every cell a stripped string (works on pandas 2.0, which lacks DataFrame.map)."""
    return df.astype(str).apply(lambda col: col.str.strip())


def load_items(labels: Path, images: Path) -> tuple[list[dict], list[str]]:
    """One dict per item (photo paths by kind plus the item fields: each the first non-empty value among the
    item's rows; the notes of all its rows joined), and the problems found (rows without an item id or file,
    unknown photo types, missing photos, fields given twice with different values), which are skipped."""
    df = pd.read_csv(labels, dtype=str, keep_default_na=False, encoding="utf-8-sig")  # Excel / Sheets add a BOM
    df.columns = [_header(c) for c in df.columns]
    missing = [c for c in REQUIRED if c not in df]
    if missing:
        raise SystemExit(f"{labels}: missing columns {missing}; see configs/real_photos_template.csv")
    df = _clean(df.reindex(columns=COLUMNS, fill_value=""))
    df = df[(df != "").any(axis=1)]  # fully blank rows (spreadsheets add them) are not problems
    items, problems = [], []
    for n, row in df[(df.item_id == "") | (df.file == "")].iterrows():
        what = f"file {row.file!r}" if row.file else f"item {row.item_id!r}"
        problems.append(f"row {n + 2}: no {'item_id' if not row.item_id else 'file'} ({what}), skipped")
    for item_id, rows in df[(df.item_id != "") & (df.file != "")].groupby("item_id", sort=False):
        item = {"item_id": item_id, "garments": [], "labels": []}
        for c in ITEM_FIELDS:
            values = list(dict.fromkeys(v for v in rows[c] if v))
            if c == "notes":
                item[c] = " | ".join(values)
                continue
            item[c] = values[0] if values else ""
            if len(values) > 1:
                problems.append(f"{item_id}: column {c!r} differs between the item's rows ({', '.join(map(repr, values))});"
                                f" using {values[0]!r}")
        for file, raw in zip(rows.file, rows.photo_type):
            kind = _header(raw)
            kind = PHOTO_TYPE_ALIASES.get(kind, kind)
            path = images / file
            if kind not in PHOTO_TYPES:
                problems.append(f"{item_id}: unknown photo_type {raw!r} for {file} (use garment, label or care_tag); "
                                "photo skipped")
            elif not path.is_file():
                problems.append(f"{item_id}: missing photo {path}; photo skipped")
            else:
                item[PHOTO_TYPES[kind]].append(path)
        if item["garments"]:
            items.append(item)
        else:
            problems.append(f"{item_id}: no garment photo, item skipped")
    return items, problems


def parse_item(item: dict, finder) -> tuple[dict | None, list[str], list[str]]:
    """The item's category in the model's vocabulary and its ground truth, checked field by field before the
    model runs: (fields, problems, notes), fields None if the item can't be predicted (no usable category).
    A value that can't be read is left blank, with a problem naming the column and the value."""
    iid, problems, notes = item["item_id"], [], []

    def report(msg: str | None, bucket: list[str]) -> None:
        if msg:
            bucket.append(f"{iid}: {msg}")

    category, msg = parse_category(item["category"], finder)
    if category is None:
        report(f"{msg}; item skipped", problems)
        return None, problems, notes
    report(msg, notes)
    brand, in_vocab, msg = parse_brand(item["brand"], list(finder.classes["brand"]))
    report(msg, notes)
    season, msg = parse_season(item["season"])
    year, year_msg = parse_year(item["year"])
    bare_year = parse_year(item["season"])[0] if msg else None  # a year alone in the season column
    if bare_year is not None and (not item["year"].strip() or year == bare_year):
        report(f"season {item['season']!r} has no SS/FW: read as year {bare_year}, season left blank", notes)
        year = bare_year
    else:
        report(msg and f"{msg}; left blank", problems)
    if season and season != item["season"].strip():
        report(f"season {item['season']!r} read as {season}", notes)
    report(year_msg and f"{year_msg}; left blank", problems)
    if season and year is not None and season_year(season) != year:
        report(f"season {season} and year {year} disagree ({season} is the {season_year(season)} collection); both "
               "left blank", problems)
        season = year = None
    if year is None and season:
        year = season_year(season)
    paid, msg = parse_usd(item["price_paid"], "price_paid")
    report(msg and f"{msg}; left blank", problems)
    resale, msg = parse_usd(item["resale_price"], "resale_price")
    report(msg and f"{msg}; left blank", problems)
    return {"category": category, "brand_true": brand, "brand_in_vocab": in_vocab, "season_true": season or "",
            "season_in_vocab": bool(season) and season in finder.classes["season"], "year_true": year,
            "price_paid": paid, "resale_price": resale}, problems, notes


def _text(v) -> str:
    """OCR text on one line, whether read_label gives a string or a list of lines."""
    return " ".join(" ".join(map(str, v)) if isinstance(v, (list, tuple)) else str(v or "").split())


def _date(d) -> str:
    """A label_reader date on one line: 'FW2016 (0.90)', 'SS2003|FW2012 (0.45)' or '2015-2027 (0.30)'."""
    if not isinstance(d, dict):
        return str(d or "")
    when = d.get("season") or "|".join(d.get("candidates") or []) or "-".join(map(str, d.get("year_range") or []))
    return f"{when} ({d.get('confidence') or 0:.2f})"


def predict_item(finder, item: dict, fields: dict | None = None) -> tuple[dict, dict]:
    """One predictions.csv row and the full predict() result (fields: parse_item's, parsed here if not given;
    ValueError if the item has no usable category)."""
    if fields is None:
        fields, problems, _ = parse_item(item, finder)
        if fields is None:
            raise ValueError("; ".join(problems))
    res = finder.predict(item["garments"], fields["category"], item["labels"], top_k=3, n_comparables=5)
    final, ocr, p = res["final"], res["ocr"] or {}, res["price"]
    used = res["quality"]["photos"]
    row = {"item_id": item["item_id"], "category": fields["category"],
           "n_garment_photos": sum(q["kind"] == "garment" for q in used),
           "n_label_photos": sum(q["kind"] == "label" for q in used),
           **{k: v for k, v in fields.items() if k != "category"},
           "brand_pred": res["brand"][0]["name"], "brand_prob": res["brand"][0]["prob"],
           "brand_top3": "|".join(b["name"] for b in res["brand"]),
           "brand_final": final["brand"], "brand_source": final["brand_source"],
           "season_pred": res["season"][0]["name"], "season_final": final.get("season") or "",
           "season_source": final.get("season_source") or "",
           "year_pred": int(res["year"][0]["name"]), "year_final": final.get("year"),
           "year_source": final.get("year_source", "image"), "era_ocr": final.get("era"),
           "year_range_low": (final.get("year_range") or (None, None))[0],
           "year_range_high": (final.get("year_range") or (None, None))[1],
           "date_note": final.get("date_note") or "",
           "ocr_text": _text(ocr.get("text")), "ocr_brand": ocr.get("brand"),
           "ocr_date": _date(ocr.get("date")),
           "price_head": p["head"], "price_knn": p["knn"], "price_estimate": p["estimate"],
           "price_low": p["low"], "price_high": p["high"],
           "photo_flags": "|".join(sorted({f for q in used for f in q["flags"]})),
           "warnings": " | ".join(res["warnings"]), "source": item["source"], "notes": item["notes"]}
    return row, res


def photo_problems(item: dict, res: dict) -> list[str]:
    """The item's photos that predict() could not open."""
    files = {"garment": item["garments"], "label": item["labels"]}
    return [f"{item['item_id']}: {u['kind']} photo {Path(files[u['kind']][u['index'] - 1]).name} could not be opened "
            f"({u['error']}); photo skipped" for u in res["quality"].get("unreadable", [])]


def _mean(x) -> float | None:
    x = np.asarray(x, dtype=float)
    return float(x.mean()) if len(x) else None


def _median(x) -> float | None:
    x = np.asarray(x, dtype=float)
    return float(np.median(x)) if len(x) else None


def metrics(pred: pd.DataFrame) -> dict:
    """Brand accuracy (image only / with OCR) and top-3 over items with one of the model's brands; season and
    year accuracy (also over the items whose season / year the image model knows); and price error against the
    resale price. The model predicts retail MSRP, so the resale / estimate ratio is reported too, plus the error
    and the share inside the price range after scaling by the leave-one-out median of that ratio."""
    out: dict = {"n_items": int(len(pred))}
    b = pred[pred.brand_in_vocab]
    out["brand"] = {
        "n": int(len(b)),
        "n_other_brand": int(((pred.brand_true != "") & ~pred.brand_in_vocab).sum()),
        "accuracy_image": _mean(b.brand_pred == b.brand_true),
        "top3_image": _mean([t in s.split("|") for t, s in zip(b.brand_true, b.brand_top3)]),
        "accuracy_with_ocr": _mean(b.brand_final == b.brand_true),
        "ocr_used": _mean(b.brand_source == "ocr"),
        "accuracy_image_ci95": group_bootstrap_ci(b.brand_pred == b.brand_true, b.item_id) if len(b) > 1 else None,
        "by_brand": {k: {"n": int(len(g)), "accuracy_image": _mean(g.brand_pred == g.brand_true),
                         "accuracy_with_ocr": _mean(g.brand_final == g.brand_true)}
                     for k, g in b.groupby("brand_true")},
    }
    s = pred[pred.season_true.astype(str).str.fullmatch(r"(SS|FW)\d{4}")]
    known = s[s.season_in_vocab.astype(bool)]
    out["season"] = {"n": int(len(s)), "n_in_training_seasons": int(len(known)),
                     "accuracy_image": _mean(s.season_pred == s.season_true),
                     "accuracy_final": _mean(s.season_final == s.season_true),
                     "accuracy_image_in_training_seasons": _mean(known.season_pred == known.season_true),
                     "label_season_used": _mean(s.season_source == "ocr")}
    y = pred[pred.year_true.notna()]
    yt = y.year_true.astype(float)
    yf = pd.to_numeric(y.year_final, errors="coerce")
    out["year"] = {"n": int(len(y)), "n_in_training_years": int(yt.between(2014, 2018).sum()),
                   "accuracy_image": _mean(y.year_pred == yt),
                   "within_one_image": _mean((y.year_pred - yt).abs() <= 1),
                   "accuracy_final": _mean(yf == yt),
                   "within_one_final": _mean((yf - yt).abs() <= 1),
                   "label_year_used": _mean(y.year_source.isin(["ocr", "ocr+image"])),
                   # the true year inside the final answer: its year, else the label's range when no year is given
                   "in_final_range": _mean(
                       (yf == yt) | (yf.isna() & (pd.to_numeric(y.year_range_low, errors="coerce") <= yt)
                                     & (yt <= pd.to_numeric(y.year_range_high, errors="coerce"))))}
    r = pred[pred.resale_price > 0]
    ratio = (r.resale_price / r.price_estimate).to_numpy()
    loo = np.array([np.median(np.delete(ratio, i)) for i in range(len(ratio))]) if len(ratio) > 1 else None
    out["price"] = {
        "n_resale": int(len(r)),
        "mdape_vs_resale_pct": _median(100 * (r.price_estimate - r.resale_price).abs() / r.resale_price),
        "median_resale_to_estimate": _median(ratio),
        "mdape_vs_resale_rescaled_pct": None if loo is None else
        _median(100 * np.abs(loo * r.price_estimate - r.resale_price) / r.resale_price),
        # The range is calibrated to hold the MSRP of 50% of catalog items; scaled by the same leave-one-out ratio
        # it is a resale range. (Compared with the MSRP range itself, resale prices would mostly measure the
        # resale discount.)
        "resale_within_rescaled_range": None if loo is None else
        _mean((loo * r.price_low <= r.resale_price) & (r.resale_price <= loo * r.price_high)),
        "spearman_vs_resale": float(spearmanr(r.price_estimate, r.resale_price).statistic)
        if len(r) > 2 and r.price_estimate.nunique() > 1 and r.resale_price.nunique() > 1 else None,
        "n_paid": int((pred.price_paid > 0).sum()),
        "median_paid_to_estimate": _median((pred.price_paid / pred.price_estimate)[pred.price_paid > 0]),
    }
    flags = [f for fs in pred.photo_flags for f in fs.split("|") if f]
    out["photo_flags"] = {f: flags.count(f) for f in sorted(set(flags))}
    return out


def _thumb(path, size: int, q: dict | None = None) -> str:
    """JPEG data URI of a photo, longer side `size`; with a garment photo's quality entry, the centre square
    the model sees is drawn on it."""
    img = Image.open(path)
    img.draft("RGB", (2 * size, 2 * size))  # decode big JPEGs at a reduced scale
    img = open_image(img)
    img.thumbnail((size, size))
    if q and q.get("crop"):
        s = img.width / q["width"]
        ImageDraw.Draw(img).rectangle([round(v * s) for v in q["crop"]], outline=(255, 64, 0), width=3)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _ok(pred, true) -> str:
    return "" if true in ("", None) or (isinstance(true, float) and np.isnan(true)) else (
        "ok" if pred == true else "bad")


CSS = """body{font:14px/1.45 -apple-system,Helvetica,Arial,sans-serif;margin:24px;color:#0b0b0b;background:#fafaf7}
h1{font-size:20px}h2{font-size:16px}table{border-collapse:collapse}
td,th{padding:3px 10px;text-align:left;border-bottom:1px solid #e1e0d9;vertical-align:top}
.card{background:#fff;border:1px solid #e1e0d9;border-radius:8px;padding:14px;margin:14px 0}
.photos img{height:150px;margin-right:6px;border-radius:4px}.comps img{height:90px;border-radius:4px}
.comps figure{display:inline-block;margin:0 8px 0 0;font-size:11px;color:#52514e;width:110px;vertical-align:top}
.ok{color:#1a7f4b;font-weight:600}.bad{color:#c2410c;font-weight:600}.warn{color:#8a5a00;font-size:12px}
.muted{color:#898781}"""


def settings_rows(model: dict) -> list[tuple[str, str]]:
    """The model block of metrics.json as (setting, value) rows for the report."""
    r, sel = model["retrieval"], model.get("selection") or {}
    how = {"explicit": "given with --checkpoint", "default": "best validation score among the complete runs",
           "fallback": "fallback (no run has all its result files)"}.get(sel.get("how"), str(sel.get("how")))
    coverage = f", calibrated to {100 * r['coverage']:.0f}% coverage on val" if r.get("coverage") else ", not calibrated"
    rows = [("model", f"{model['run']} ({'frozen' if model.get('frozen_backbone') else 'fine-tuned'} "
                      f"{model.get('backbone', '')}); {how}"),
            ("retrieval", f"{r['embedding']}, k = {r['k']}, head weight {r['weight']:.1f}, range of {r['interval_k']} "
                          f"photos x {r['scale']:.2f}{coverage} (source: {r['source']})"),
            ("temperatures", ", ".join(f"{t} {v:.2f}" for t, v in model["temperature"].items())
             + f" (source: {model.get('temperature_source', '?')})"),
            ("label reading (OCR)", "on" if model.get("ocr", True) else "off")]
    if model.get("dark_threshold") is not None:
        rows.append(("dark-photo threshold", f"{model['dark_threshold']:.0f}/255"))
    rows += [("note", n) for n in model.get("notes") or []]
    return rows


def write_report(path: Path, rows: list[dict], results: list[dict], items: list[dict], m: dict) -> None:
    """Self-contained HTML (thumbnails embedded), one card per item, after the model's settings, the summary and
    the problems."""
    e = html.escape
    pct = lambda v: "-" if v is None else f"{100 * v:.1f}%"  # noqa: E731
    summary = [("items", m["n_items"]), ("items with one of the model's brands", m["brand"]["n"]),
               ("brand accuracy, image only", pct(m["brand"]["accuracy_image"])),
               ("brand top-3, image only", pct(m["brand"]["top3_image"])),
               ("brand accuracy, with OCR", pct(m["brand"]["accuracy_with_ocr"])),
               ("season accuracy (label date, else image)", pct(m["season"]["accuracy_final"])),
               ("year accuracy (label date, else image)", pct(m["year"]["accuracy_final"])),
               ("year within one", pct(m["year"]["within_one_final"])),
               ("median resale price / estimated MSRP", "-" if m["price"]["median_resale_to_estimate"] is None
                else f"{m['price']['median_resale_to_estimate']:.2f}")]
    table = lambda pairs: "<table>" + "".join(  # noqa: E731
        f"<tr><th>{e(str(k))}</th><td>{e(str(v))}</td></tr>" for k, v in pairs) + "</table>"
    parts = [f"<!doctype html><meta charset='utf-8'><title>Thrift Findr: real photos</title><style>{CSS}</style>",
             "<h1>Thrift Findr on our own photos</h1><p class='muted'>Prices are retail (MSRP) estimates, not resale "
             "values. Comparables are Fashion-Gen training images: keep this file private. The orange square on "
             "each garment photo is the centre square the model sees.</p>",
             "<h2>Model and settings</h2>" + table(settings_rows(m["model"])),
             "<h2>Summary</h2>" + table(summary)]
    if m.get("problems") or m.get("notes"):
        parts.append("<h2>Problems and notes on the CSV</h2>" + "".join(
            f"<div class='warn'>{e(p)}</div>" for p in m.get("problems", []))
            + "".join(f"<div class='muted'>{e(n)}</div>" for n in m.get("notes", [])))
    for row, res, item in zip(rows, results, items):
        files = {"garment": item["garments"], "label": item["labels"]}
        photos = "".join(f"<img src='{_thumb(files[q['kind']][q['index'] - 1], 300, q)}'>"
                         for q in res["quality"]["photos"])
        brands = ", ".join(f"{e(b['name'])} {b['prob']:.0%}" for b in res["brand"])
        comps = "".join(f"<figure><img src='{_thumb(c['path'], 180)}'><figcaption>{e(c['brand'])}<br>"
                        f"{e(c['season'])} &middot; ${c['price']:,.0f}</figcaption></figure>"
                        for c in res["comparables"])
        ocr = (f"<div>OCR: <code>{e(row['ocr_text'][:200])}</code> &rarr; brand {e(str(row['ocr_brand']))}, "
               f"date {e(str(row['ocr_date']))} {e(row['date_note'])}</div>") if res["ocr"] else ""
        warn = "".join(f"<div class='warn'>{e(w)}</div>" for w in res["warnings"])
        price = (f"${row['price_estimate']:,.0f} (${row['price_low']:,.0f}-${row['price_high']:,.0f}; head "
                 f"${row['price_head']:,.0f}, comparables ${row['price_knn']:,.0f})")
        paid = " / ".join(f"{k} ${row[c]:,.0f}" for k, c in (("paid", "price_paid"), ("resale", "resale_price"))
                          if row[c] > 0)
        sources = f"season {row['season_source'] or '-'}, year {row['year_source']}"
        parts.append(
            f"<div class='card'><b>{e(row['item_id'])}</b> <span class='muted'>{e(row['category'])} &middot; "
            f"{e(row['source'])} {e(row['notes'])}</span><div class='photos'>{photos}</div><table>"
            f"<tr><th></th><th>prediction</th><th>truth</th></tr>"
            f"<tr><td>brand</td><td class='{_ok(row['brand_final'], row['brand_true'])}'>{e(row['brand_final'])} "
            f"({e(row['brand_source'])})<br><span class='muted'>image: {brands}</span></td>"
            f"<td>{e(row['brand_true'])}</td></tr>"
            f"<tr><td>season / year</td><td class='{_ok(row['year_final'], row['year_true'])}'>"
            f"{e(row['season_final'] or '-')} / {row['year_final']} <span class='muted'>({e(sources)})</span></td>"
            f"<td>{e(row['season_true'])} / {row['year_true'] if row['year_true'] is not None else ''}</td></tr>"
            f"<tr><td>price</td><td>{price}</td><td>{paid}</td></tr></table>{ocr}{warn}"
            f"<div class='comps'>{comps}</div></div>")
    path.write_text("\n".join(parts))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", type=Path, default=paths.DATA_ROOT / "real" / "labels.csv")
    parser.add_argument("--images", type=Path, default=paths.DATA_ROOT / "real" / "images")
    parser.add_argument("--out", type=Path, default=paths.OUTPUTS_DIR / "real")
    parser.add_argument("--checkpoint", help="default: the best complete run (thriftfindr.inference)")
    parser.add_argument("--no-ocr", action="store_true", help="image model only")
    parser.add_argument("--limit", type=int, help="only the first N items (a quick check)")
    args = parser.parse_args(argv)

    if not args.labels.exists():
        raise SystemExit(f"no labels CSV at {args.labels}: start from configs/real_photos_template.csv "
                         "(see docs/real_photos.md)")
    items, problems = load_items(args.labels, args.images)
    if not items:
        raise SystemExit("no item has a usable garment photo:\n" + "\n".join(problems))
    items = items[:args.limit] if args.limit else items
    finder = ThriftFindr(args.checkpoint, ocr=not args.no_ocr)
    for note in finder.settings_notes:
        print("note:", note, flush=True)
    rows, results, done, notes = [], [], [], []
    for item in items:
        fields, item_problems, item_notes = parse_item(item, finder)
        problems += item_problems
        notes += item_notes
        if fields is None:
            continue
        try:
            row, res = predict_item(finder, item, fields)
        except (ValueError, OSError) as err:  # e.g. no garment photo PIL can open (HEIC)
            problems.append(f"{item['item_id']}: {err}; item skipped")
            continue
        problems += photo_problems(item, res)
        rows.append(row)
        results.append(res)
        done.append(item)
        print(f"{row['item_id']}: {row['brand_final']} ({row['brand_source']}), {row['season_final'] or row['year_final']}"
              f", ${row['price_estimate']:,.0f} | truth {row['brand_true'] or '-'} {row['season_true'] or row['year_true'] or ''}",
              flush=True)
        for w in res["warnings"]:
            print(f"    note: {w}", flush=True)
    if not rows:
        raise SystemExit("no item could be predicted:\n" + "\n".join(problems))
    pred = pd.DataFrame(rows)
    m = {"model": {**finder.settings(), "ocr": not args.no_ocr}, **metrics(pred), "problems": problems,
         "notes": notes}
    args.out.mkdir(parents=True, exist_ok=True)
    pred.to_csv(args.out / "predictions.csv", index=False)
    (args.out / "metrics.json").write_text(json.dumps(m, indent=2, default=str))
    write_report(args.out / "report.html", rows, results, done, m)
    for p in problems:
        print("problem:", p)
    for n in notes:
        print("read as:", n)
    print(json.dumps({k: m[k] for k in ("n_items", "brand", "season", "year", "price")}, indent=2, default=str))


if __name__ == "__main__":
    main()
