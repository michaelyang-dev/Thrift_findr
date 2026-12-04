"""Thrift Findr inference: photos of one garment, its category and optional label photos -> brand, season
and year, retail price with a range, comparable catalog items, and what the label says.

ThriftFindr loads a checkpoint and its retrieval index (the TRAIN split of the run's exported scores, see
scores.py) once. predict() runs the model on every garment photo with the evaluation transform, so a photo
is treated exactly as in training and evaluation: the model sees the centre square of each photo
(model_view()). With several photos it averages the views: the mean of the temperature-scaled class
probabilities and the geometric-mean price (analysis.multiview averages the uncalibrated probabilities; the
two agree for a single photo). Prices come from price.comparables() and price.fuse(), the method evaluated
by scripts/price_retrieval.py.

The run and its settings. default_checkpoint() chooses by mean validation score among the frozen-CLIP heads
(heads_clip_vitb16) and the fine-tuned runs with the category input, counting only runs that are ready to
serve (readiness()): checkpoint, exported scores of all splits, an entry in price_retrieval.json
(retrieval embedding, k, fusion weight, the range's k and scale, all chosen on val) and calibration
temperatures in final_summary.json. A run without those entries would run with T = 1 and DEFAULT_RETRIEVAL,
settings the report doesn't describe, so it is skipped with a warning. An explicit checkpoint is used as
given, and any default setting it falls back to is listed in ThriftFindr.settings_notes. Every setting used,
with its source, is in ThriftFindr.settings() (shown by the app, written to metrics.json by eval_real).
Used by app/app.py and scripts/eval_real.py.
"""

from __future__ import annotations

import json
import re
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torchvision import transforms as T

from thriftfindr import paths, price
from thriftfindr.baselines import _normalize
from thriftfindr.data import manifest
from thriftfindr.data.transforms import eval_transform
from thriftfindr.finetune import load_checkpoint, selection_score
from thriftfindr.models.backbones import BACKBONES, default_device

DATASET = "fashiongen"
FALLBACK_RUN = price.FROZEN_RUN  # frozen CLIP + category heads: small, and always exported
# The midterm's same-category kNN (k = 5) blended evenly with the price head, and its plain interquartile range.
DEFAULT_RETRIEVAL = {"embedding": "feat", "k": 5, "weight": 0.5, "interval_k": 5, "scale": 1.0, "coverage": None,
                     "test_coverage": None}

# Photo checks. Garment photos are measured as grayscale resized to 256 px on the shorter side (Fashion-Gen's
# size). Sharpness = variance of the Laplacian: on 400 random TRAIN images (seed 0) its 1st percentile is 146
# (median 355), and a Gaussian blur of radius 1 px takes a typical training image from ~330 to ~40.
BLUR_THRESHOLD = 146.0
# Mean grey level of the same 400 images: 181-245, median 218 (studio shots on white). The dark thresholds
# apply the "dark" corruption of our robustness benchmark (data/transforms.corrupt) to that median: x0.6
# (severity 1) = 131 for models that never saw dimmed photos (the frozen-CLIP heads, or fine-tuning with
# light or no augmentation), and x0.4 (severity 2) = 87 for models fine-tuned with the strong augmentation,
# whose brightness jitter already dims photos to x0.6. They are a heuristic, not tuned: the only measurement
# is the midterm draft's benchmark (an earlier manifest without the category input, test split; see
# outputs/results/fashiongen/legacy_midterm_draft/robustness.json), where frozen CLIP + a linear probe fell
# from 57% to 34% brand accuracy at severity 1, and the fine-tuned model from 65% to 64% (severity 1) and 59%
# (severity 2).
DARK_THRESHOLD = 131.0
DARK_THRESHOLD_AUGMENTED = 87.0
BRIGHT_THRESHOLD = 246.0  # brighter than any of the sampled training photos
MIN_SIDE = 224  # the model sees a 224 x 224 centre crop; smaller photos are upscaled
# The model sees only the centre square of every photo (model_view()): a 4:3 or 16:9 phone photo keeps 75%
# or 56% of its area, which the app shows instead of warning. Only photos more than twice as long as wide
# (panoramas, screenshots) are flagged: the square keeps less than half of them.
MAX_ASPECT = 2.0
# Label photos get none of these flags: OCR reads them at up to label_reader.MAX_SIDE (1600 px), where the
# 256-px garment thresholds mean nothing, and no threshold has been set on real label photos. (On the
# synthetic labels, outputs/results/synthetic_labels/ocr_benchmark.json, OCR coped with dim light and glare
# but not with blur.) Instead predict() says so when OCR reads no text at all.
# On val, heads_clip_vitb16's top brand was right 32% of the time when its calibrated probability was below 0.4
# (30% of images) and 65% of the time above (uncalibrated: 36% of 45% of the images, and 70%). Measured for
# that run only; for another run 0.4 is a heuristic.
LOW_CONFIDENCE = 0.4
# A price head and comparables more than 1.5x apart disagree by more than either's typical error (val MdAPE
# 26-29% for the head and the same-category kNN of both the frozen and the fine-tuned run, price_retrieval.json),
# so the estimate between them is uncertain (a heuristic, not tuned).
PRICE_DISAGREEMENT = 1.5
# A decoded label date sets the season and year only from datecodes' "medium" rating up (high 0.9, medium 0.6,
# halved when readings disagree), and only if its code belongs to the final brand's house (date_fits_brand);
# weaker decodes are shown as evidence.
DATE_MIN_CONFIDENCE = 0.6
# Houses whose labels share one date-code system (as datecodes.CLASS_HOUSE): Junya Watanabe is made by
# Comme des Garcons and its care tags are dated the same way.
SHARED_DATE_SYSTEM = {"Junya Watanabe": "Comme des Garcons"}
SEASON_NAME = re.compile(r"(SS|FW)\d{4}")

MESSAGES = {
    "blurry": "{what} looks blurry (sharpness {blur:.0f}; 99% of the training photos are above {t:.0f}): hold the "
              "camera still, tap to focus and use more light.",
    "dark": "{what} is darker than the catalog photos the model learned from (brightness {brightness:.0f}/255; "
            "they are 181-245, and this model is flagged below {dark:.0f}): use daylight or a brighter room.",
    "bright": "{what} is washed out (brightness {brightness:.0f}/255, brighter than any training photo): avoid "
              "flash and direct light.",
    "small": "{what} is only {width} x {height} px; the model looks at 224 x 224, so use the original photo.",
    "cropped": "{what} ({width} x {height}) is long and narrow: the centre square the model sees keeps less than "
               "half of it, so crop it to a square around the garment.",
    "unreadable": "{what} could not be opened ({error}) and was left out: use JPEG or PNG (on an iPhone, set "
                  "Settings > Camera > Formats to Most Compatible).",
    "no_text": "No text could be read on the label photos: retake them close up and in focus (tap the label), "
               "with the whole label in the frame and no glare.",
}


def _read_json(path: Path) -> dict:
    """A results file, or {} if it is missing or still being written."""
    try:
        return json.loads(path.read_text()) if path.exists() else {}
    except json.JSONDecodeError:
        return {}


def val_score(result: dict) -> float:
    """Model-selection score of a result JSON: mean of val macro-F1 per class task and share within 25% per
    regression column (finetune.selection_score)."""
    return selection_score(result["val"], result["classes"], result.get("regress", {}))


def calibration_entry(run: str, dataset: str = DATASET) -> dict | None:
    """The run's calibration temperatures in final_summary.json ({task: T}), None if it has none."""
    e = (_read_json(paths.RESULTS_DIR / dataset / "final_summary.json").get("calibration") or {}).get(run)
    return e if isinstance(e, dict) and e else None


def retrieval_entry(run: str, dataset: str = DATASET) -> dict | None:
    """The run's entry in price_retrieval.json (its "frozen_clip" entry is heads_clip_vitb16's), None if none."""
    runs = _read_json(paths.RESULTS_DIR / dataset / "price_retrieval.json").get("runs") or {}
    return next((e for name, e in runs.items() if isinstance(e, dict) and e.get("source_run", name) == run), None)


def temperatures(run: str, tasks, dataset: str = DATASET) -> dict[str, float]:
    """Calibration temperature per class task (fit on val, see analysis.calibration), else 1."""
    cal = calibration_entry(run, dataset) or {}
    return {t: float(cal.get(t) or 1.0) for t in tasks}


def retrieval_settings(run: str, dataset: str = DATASET) -> dict:
    """How `run` prices by retrieval, as scripts/price_retrieval.py chose it on val (price_retrieval.json, the
    run's entry): the embedding, k of the same-category kNN price, the fusion weight (the price head's share in
    log space, as price.fuse), and k and scale of the price range with its target coverage; "source" says where
    they come from. DEFAULT_RETRIEVAL (source "default") if the file has no entry for the run."""
    e = retrieval_entry(run, dataset)
    if e is None:
        return {**DEFAULT_RETRIEVAL, "source": "default"}
    iv = e.get("interval") or {}
    k = int(e["knn_same_category"]["k"])
    return {"embedding": e["embedding"], "k": k, "weight": float(e["fusion"]["weight"]),
            "interval_k": int(iv.get("k", k)), "scale": float(iv.get("scale") or 1.0),
            "coverage": iv.get("target_coverage"), "test_coverage": iv.get("test_coverage"),
            "source": "price_retrieval.json"}


def _npz_keys(path: Path) -> set[str] | None:
    """Array names of an exported npz (read from the zip directory only); None if missing or unreadable."""
    try:
        with np.load(path) as data:
            return set(data.files)
    except (OSError, ValueError, EOFError, zipfile.BadZipFile):
        return None


SPLITS = ("train", "val", "test")


def readiness(run: str, dataset: str = DATASET) -> list[str]:
    """What `run` lacks to be served with the settings the report describes ([] = ready): its checkpoint,
    exported scores of all three splits (TRAIN in the retrieval embedding: the index; val and test are what
    the retrieval settings and temperatures were fit and evaluated on), an entry in price_retrieval.json and
    calibration temperatures in final_summary.json; each with how to make it."""
    ckpt = paths.CHECKPOINTS_DIR / dataset / f"{run}.pt"
    missing = [] if ckpt.exists() else [f"its checkpoint {ckpt.name}"]
    entry = retrieval_entry(run, dataset)
    keys = _npz_keys(price.scores_file(run, dataset))
    need = {f"{s}_image_id" for s in SPLITS} | {f"train_{(entry or {}).get('embedding', 'feat')}"}
    if keys is None:
        missing.append(f"exported scores (run scripts/export_predictions.py {ckpt})")
    elif not need <= keys:
        missing.append(f"{', '.join(sorted(need - keys))} in its exported scores (re-export all splits: "
                       f"scripts/export_predictions.py {ckpt})")
    if entry is None:
        missing.append("an entry in price_retrieval.json (run scripts/price_retrieval.py)")
    if calibration_entry(run, dataset) is None:
        missing.append("calibration temperatures in final_summary.json (run scripts/make_final_assets.py)")
    return missing


def choose_checkpoint(dataset: str = DATASET) -> tuple[Path, dict]:
    """(checkpoint, how it was chosen): the run with the best mean val score (val_score) among heads_clip_vitb16
    and the fine-tuned runs with the category input (finetune_*_category.json, not *_noinputs_*) that are
    ready (readiness()); a fine-tuned run that isn't ready is skipped with a warning. Runs trained on edited
    photos (an input_condition such as garment_only, for the occlusion study) are left out silently: the demo
    shows the model whole photos. If none is ready, the frozen-CLIP heads, with whatever settings exist for
    them."""
    results = paths.RESULTS_DIR / dataset
    runs = [(FALLBACK_RUN, results / f"{FALLBACK_RUN}.json")]
    runs += [(f.stem.removeprefix("finetune_"), f) for f in sorted(results.glob("finetune_*_category.json"))
             if "noinputs" not in f.stem]
    scores, skipped = {}, {}
    for run, f in runs:
        try:
            saved = json.loads(f.read_text()) if f.exists() else None
        except json.JSONDecodeError:  # still being written
            saved = None
        if isinstance(saved, dict) and (saved.get("config") or {}).get("input_condition"):
            continue
        missing = readiness(run, dataset)
        try:
            score = val_score(saved) if saved is not None else None
        except (KeyError, TypeError):  # not a training result
            score = None
        if score is None:
            missing.append(f"a readable result file {f.name}")
        if missing:
            skipped[run] = missing
        else:
            scores[run] = score
    chosen = max(scores, key=scores.get) if scores else FALLBACK_RUN
    notes = [f"{run} is not used: it lacks {'; '.join(m)}. Using {chosen}." for run, m in skipped.items()
             if run != FALLBACK_RUN]
    for n in notes:
        warnings.warn(n, stacklevel=2)
    info = {"how": "default" if scores else "fallback", "run": chosen, "val_scores": scores, "skipped": skipped,
            "notes": notes}
    return paths.CHECKPOINTS_DIR / dataset / f"{chosen}.pt", info


def default_checkpoint(dataset: str = DATASET) -> Path:
    """The checkpoint choose_checkpoint() picks."""
    return choose_checkpoint(dataset)[0]


def dark_threshold(config: dict) -> float:
    """Brightness below which a garment photo is flagged for a model with this checkpoint config: x0.4 of the
    median training photo for models fine-tuned with the strong augmentation (it dims photos to x0.6), else
    x0.6 (see DARK_THRESHOLD)."""
    tuned = not config.get("frozen_backbone", False) and config.get("aug") == "strong"
    return DARK_THRESHOLD_AUGMENTED if tuned else DARK_THRESHOLD


def load_catalog(index: price.PriceIndex, dataset: str = DATASET) -> pd.DataFrame:
    """Manifest rows of the index (absolute image path, brand, season, category, price, name, product id)."""
    df = manifest.load(dataset).set_index("image_id").loc[index.image_id].reset_index()
    root = paths.dataset_dir(dataset)
    return pd.DataFrame({
        "image_id": df.image_id.astype(str), "path": [str(root / p) for p in df.path], "brand": df.brand,
        "season": df.season, "category": df.category, "price": df.price.astype(float), "name": df.name,
        "product_id": df.product_id if "product_id" in df else df.image_id})


AUTO_CATEGORY = "auto"  # predict(category=AUTO_CATEGORY) predicts the garment type from the photos
TYPE_PROBE_C = 10.0  # chosen on val (frozen-CLIP probe: val 75.6%)
# Zero-shot CLIP prompts per Fashion-Gen category, averaged over the templates (Radford et al. 2021, Sec. 3.1.4).
TYPE_NAMES = {"DRESSES": ["a dress"], "JACKETS & COATS": ["a jacket", "a coat"], "JEANS": ["jeans"],
              "JUMPSUITS": ["a jumpsuit"], "PANTS": ["pants", "trousers"],
              "SHIRTS": ["a button-up shirt", "a collared shirt"], "SHORTS": ["shorts"], "SKIRTS": ["a skirt"],
              "SUITS & BLAZERS": ["a blazer", "a suit jacket"], "SWEATERS": ["a sweater", "a hoodie", "a sweatshirt"],
              "TOPS": ["a t-shirt", "a tank top", "a top"]}
TYPE_TEMPLATES = ("a photo of {}.", "a photo of {} laid flat.", "a product photo of {}.",
                  "a photo of a person wearing {}.")
# Log-linear weight of the probe against zero-shot CLIP. The probe alone is best on catalog photos (test 75.5%,
# front views 85.7%) but learned the catalog's look; zero-shot CLIP (52.1% / 62.1%) knows garments in any
# setting. An equal weight keeps 71.0% / 82.3% on catalog test photos and names our own three flat-lay T-shirts
# as tops, which the probe alone does not for one of them (chosen after seeing that, so not an unbiased test).
TYPE_PROBE_WEIGHT = 0.5


def _zero_shot_parts(classes: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """(visual projection (d_embed, d_pooler), class text embeddings (n_classes, d_embed)) of CLIP ViT-B/16."""
    from transformers import CLIPModel, CLIPTokenizer

    src = BACKBONES["clip_vitb16"].source
    model, tok = CLIPModel.from_pretrained(src).eval(), CLIPTokenizer.from_pretrained(src)
    rows = []
    with torch.inference_mode():
        for c in classes:
            texts = [t.format(n) for n in TYPE_NAMES[c] for t in TYPE_TEMPLATES]
            out = model.get_text_features(**tok(texts, padding=True, return_tensors="pt"))
            e = _normalize((out if isinstance(out, torch.Tensor) else out.pooler_output).numpy()).mean(0)
            rows.append(e / np.linalg.norm(e))
        return model.visual_projection.weight.detach().numpy(), np.stack(rows)


def label_aware_settings(run: str, dataset: str = DATASET) -> dict | None:
    """Price settings for when the label names the brand (outputs/results/fashiongen/label_aware.json, written by
    scripts/label_aware_eval.py): comparables k, fusion weight, range k and scale, chosen on val."""
    f = paths.OUTPUTS_DIR / "results" / dataset / "label_aware.json"
    if not f.exists():
        return None
    return json.loads(f.read_text()).get("runs", {}).get(run, {}).get("brand_known")


class GarmentTyper:
    """The garment type (Fashion-Gen category) from photos, with the pretrained (frozen) CLIP ViT-B/16 image
    encoder: a logistic regression trained on the TRAIN split's cached features
    (outputs/features/<dataset>/clip_vitb16.npz), combined log-linearly with zero-shot CLIP (TYPE_PROBE_WEIGHT).
    The frozen encoder is used because the fine-tuned one was given the category during training and encodes it
    less well (a probe on it: 70.8%). The probe and the text embeddings are cached in
    outputs/results/<dataset>/garment_type_probe.npz."""

    def __init__(self, device: torch.device, dataset: str = DATASET):
        from sklearn.linear_model import LogisticRegression

        from thriftfindr.models import backbones

        cache = paths.OUTPUTS_DIR / "results" / dataset / "garment_type_probe.npz"
        keys = {"classes", "coef", "intercept", "projection", "text"}
        z = dict(np.load(cache, allow_pickle=False)) if cache.exists() else {}
        if set(z) != keys:
            with np.load(paths.FEATURES_DIR / dataset / "clip_vitb16.npz", allow_pickle=True) as f:
                X, ids = _normalize(f["features"]), f["image_id"]
            df = manifest.load(dataset).set_index("image_id").loc[ids]
            train = (df.split == "train").to_numpy()
            clf = LogisticRegression(C=TYPE_PROBE_C, max_iter=3000).fit(X[train], df.category.to_numpy()[train])
            projection, text = _zero_shot_parts(list(clf.classes_))
            z = {"classes": np.array(clf.classes_, dtype=str), "coef": clf.coef_, "intercept": clf.intercept_,
                 "projection": projection, "text": text}
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache, **z)
        self.classes = [str(c) for c in z["classes"]]
        self.coef, self.intercept, self.projection, self.text = z["coef"], z["intercept"], z["projection"], z["text"]
        self.device = device
        self.encoder = backbones.load_encoder("clip_vitb16").to(device).eval()
        self.transform = eval_transform(BACKBONES["clip_vitb16"])

    @staticmethod
    def _log_softmax(logits: np.ndarray) -> np.ndarray:
        z = logits - logits.max(1, keepdims=True)
        return z - np.log(np.exp(z).sum(1, keepdims=True))

    @torch.inference_mode()
    def probs(self, images: list[Image.Image]) -> dict[str, float]:
        """Category probabilities, averaged over the photos."""
        x = torch.stack([self.transform(im) for im in images]).to(self.device)
        pooled = self.encoder(x).float().cpu().numpy()
        probe = self._log_softmax(_normalize(pooled) @ self.coef.T + self.intercept)
        zero_shot = self._log_softmax(100.0 * _normalize(pooled @ self.projection.T) @ self.text.T)
        p = np.exp(self._log_softmax(TYPE_PROBE_WEIGHT * probe + (1 - TYPE_PROBE_WEIGHT) * zero_shot)).mean(0)
        return dict(zip(self.classes, map(float, p)))


def open_image(img: Image.Image | str | Path) -> Image.Image:
    """RGB image upright: phone photos store their rotation in EXIF, which PIL ignores. Transparent pixels (a
    background-removed cut-out) become white, like Fashion-Gen's studio background, instead of black."""
    img = Image.open(img) if isinstance(img, (str, Path)) else img
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "PA", "RGBa", "La") or "transparency" in img.info:
        img = Image.alpha_composite(Image.new("RGBA", img.size, (255, 255, 255, 255)), img.convert("RGBA"))
    return img.convert("RGB")


def laplacian_variance(gray: np.ndarray) -> float:
    g = gray.astype(np.float64)
    lap = g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4 * g[1:-1, 1:-1]
    return float(lap.var())


def photo_quality(img: Image.Image) -> dict:
    """Sharpness (variance of the Laplacian) and mean brightness of the 256-px grayscale photo, and its size.
    Large photos are shrunk by area averaging, which keeps edges as sharp as the 256 px grid allows."""
    g = img.convert("L")
    s = 256 / min(g.size)
    if s != 1:
        g = g.resize((max(1, round(g.width * s)), max(1, round(g.height * s))), Image.BOX if s < 1 else Image.BILINEAR)
    a = np.asarray(g)
    return {"blur": laplacian_variance(a), "brightness": float(a.mean()), "width": img.width, "height": img.height}


def centre_square(width: int, height: int) -> tuple[int, int, int, int]:
    """(left, top, right, bottom) of the centre square the model sees, in the photo's pixels (the evaluation
    transform resizes the shorter side and crops the centre)."""
    s = min(width, height)
    left, top = (width - s) // 2, (height - s) // 2
    return left, top, left + s, top + s


def quality_flags(q: dict, garment: bool = True, dark: float = DARK_THRESHOLD) -> list[str]:
    """Problems of a garment photo against the training photos (see the thresholds above); label photos get
    none."""
    if not garment:
        return []
    flags = []
    if q["blur"] < BLUR_THRESHOLD:
        flags.append("blurry")
    if q["brightness"] < dark:
        flags.append("dark")
    elif q["brightness"] > BRIGHT_THRESHOLD:
        flags.append("bright")
    if min(q["width"], q["height"]) < MIN_SIDE:
        flags.append("small")
    if max(q["width"], q["height"]) > MAX_ASPECT * min(q["width"], q["height"]):
        flags.append("cropped")
    return flags


def check_photos(garments: list, labels: list = (), dark: float = DARK_THRESHOLD) -> tuple[dict, list[str]]:
    """Quality of every photo with a note per problem. Entries that are None (photos that could not be opened)
    are skipped but keep their number. Garment photos also get the centre square the model sees ("crop") and
    the share of the photo it keeps ("kept"). The summary is over the garment photos (lowest sharpness, mean
    brightness, smallest side)."""
    photos, notes = [], []
    for kind, imgs in (("garment", garments), ("label", labels)):
        for i, img in enumerate(imgs, 1):
            if img is None:
                continue
            q = {"kind": kind, "index": i, **photo_quality(img)}
            if kind == "garment":
                q["crop"] = list(centre_square(img.width, img.height))
                q["kept"] = min(img.size) / max(img.size)
            q["flags"] = quality_flags(q, garment=kind == "garment", dark=dark)
            photos.append(q)
            notes += [MESSAGES[f].format(what=f"{kind.capitalize()} photo {i}", t=BLUR_THRESHOLD, dark=dark, **q)
                      for f in q["flags"]]
    g = [p for p in photos if p["kind"] == "garment"]
    summary = {"blur": min((p["blur"] for p in g), default=None),
               "brightness": float(np.mean([p["brightness"] for p in g])) if g else None,
               "min_side": min((min(p["width"], p["height"]) for p in g), default=None), "photos": photos}
    return summary, notes


def season_year(season: str) -> int:
    return int(re.search(r"\d{4}", season).group())


def season_key(season: str) -> tuple[int, bool]:
    """Chronological sort key: SS2016 < FW2016 < SS2017."""
    return season_year(season), season.upper().startswith("FW")


def year_probs(season_probs, seasons: list[str]) -> dict[str, float]:
    """Season probabilities summed per year (FW2016 and SS2016 -> 2016)."""
    out: dict[str, float] = {}
    for s, p in zip(seasons, season_probs):
        y = str(season_year(s))
        out[y] = out.get(y, 0.0) + float(p)
    return out


def top(probs: dict[str, float], k: int) -> list[dict]:
    return [{"name": n, "prob": p} for n, p in sorted(probs.items(), key=lambda kv: -kv[1])[:k]]


def friendly(category: str) -> str:
    """'JACKETS & COATS' -> 'Jackets & coats'."""
    return category.capitalize()


def label_date(ocr: dict | None) -> tuple[str | None, int | None]:
    """(season, year) that the label's date evidence (label_reader / datecodes) pins down, if it is rated
    at least DATE_MIN_CONFIDENCE: the season when exactly one fits (the year is then its year), else the year
    when one does. Whether it belongs to the garment's brand is checked separately (date_fits_brand)."""
    date = (ocr or {}).get("date")
    if not isinstance(date, dict) or (date.get("confidence") or 0) < DATE_MIN_CONFIDENCE:
        return None, None
    season = date.get("season")
    if isinstance(season, str) and SEASON_NAME.fullmatch(season):
        return season, season_year(season)
    year, (lo, hi) = date.get("year"), date.get("year_range") or (None, None)
    year = year if year is not None else (lo if lo is not None and lo == hi else None)
    return None, None if year is None else int(year)


def date_fits_brand(date: dict | None, brand: str | None) -> bool:
    """Whether a label date (label_reader's "date") was decoded with the dating system of `brand`'s house:
    its brand_hint is the brand, or shares its date codes (Comme des Garcons and Junya Watanabe)."""
    hint = (date or {}).get("brand_hint")
    return bool(hint) and brand is not None and SHARED_DATE_SYSTEM.get(hint, hint) == SHARED_DATE_SYSTEM.get(brand, brand)


def date_text(date: dict) -> str:
    """A label date in a few words: its season, its candidate seasons, or its year range."""
    if date.get("season"):
        return str(date["season"])
    cands = [str(c) for c in date.get("candidates") or []]
    if cands:
        return " or ".join(cands) if len(cands) <= 3 else f"{cands[0]} ... {cands[-1]} ({len(cands)} seasons)"
    lo, hi = (date.get("year_range") or (None, None))[:2]
    return "undated" if lo is None else (str(lo) if lo == hi else f"{lo}-{hi}")


def ocr_era(ocr: dict | None) -> str | None:
    """The label's era (its decoded season, else the era class of brand_eras.yaml), whatever its confidence."""
    era = (ocr or {}).get("era")
    return str(era) if era else None


class ThriftFindr:
    """Model + retrieval index, loaded once; predict() answers for one garment."""

    def __init__(self, checkpoint: str | None = None, device: str | None = None, ocr: bool = True):
        if checkpoint:
            self.checkpoint, self.selection = Path(checkpoint), {"how": "explicit", "notes": []}
        else:
            self.checkpoint, self.selection = choose_checkpoint()
        self.run = self.checkpoint.stem
        self.device = torch.device(device) if device else default_device()
        self.model, ckpt = load_checkpoint(self.checkpoint, self.device)
        cfg = ckpt["config"]
        self.dataset, self.frozen = cfg["dataset"], bool(cfg.get("frozen_backbone", False))
        self.backbone, self.aug = cfg["backbone"], None if self.frozen else cfg.get("aug")
        self.inputs = tuple(self.model.inputs)
        self.classes, self.stats = ckpt["classes"], ckpt.get("regress", {})
        self.transform = eval_transform(BACKBONES[cfg["backbone"]])
        # The PIL steps of the transform (resize, centre crop): exactly what the model sees.
        view = []
        for t in self.transform.transforms:
            if isinstance(t, T.ToTensor):
                break
            view.append(t)
        self._view = T.Compose(view)
        self.dark_threshold = dark_threshold(cfg)
        self.temperature = temperatures(self.run, self.classes, self.dataset)
        self.temperature_source = "final_summary.json" if calibration_entry(self.run, self.dataset) else "default"
        self.retrieval = retrieval_settings(self.run, self.dataset)
        self.settings_notes = list(self.selection.get("notes", []))
        if self.temperature_source == "default":
            self._note(f"{self.run} has no calibration temperatures in final_summary.json, so its probabilities are "
                       f"not calibrated (T = 1) and the low-confidence cut-off ({LOW_CONFIDENCE}) was set on "
                       "calibrated ones; run scripts/make_final_assets.py.")
        if self.retrieval["source"] == "default":
            self._note(f"{self.run} has no entry in price_retrieval.json, so prices use the midterm's defaults (k = 5, "
                       "head weight 0.5, the uncalibrated interquartile range), not settings chosen on validation; run "
                       "scripts/price_retrieval.py.")
        keys = _npz_keys(price.scores_file(self.run, self.dataset))
        if keys is None:
            raise FileNotFoundError(f"{self.run} has no exported scores (its retrieval index); run "
                                    f"scripts/export_predictions.py {self.checkpoint}")
        need = {"train_image_id", f"train_{self.retrieval['embedding']}"}
        if not need <= keys:
            raise ValueError(f"{self.run}'s exported scores lack {sorted(need - keys)}: the train split is the retrieval "
                             f"index; re-export all splits with scripts/export_predictions.py {self.checkpoint}")
        self.index = price.load_index(self.run, self.retrieval["embedding"], self.dataset)
        self.catalog = load_catalog(self.index, self.dataset)
        # The vocabulary of the model's category input; image-only models still use the category to pick
        # same-category comparables.
        self.categories = list(ckpt.get("inputs", {}).get("category", sorted(set(self.index.category))))
        self.label_price = label_aware_settings(self.run, self.dataset)
        self._typer = None  # GarmentTyper, loaded on the first predict() without a category
        self.ocr = ocr
        self._reader = None  # None = label_reader's cached EasyOCR reader (loaded on the first label photo)

    def _note(self, text: str) -> None:
        warnings.warn(text, stacklevel=3)
        self.settings_notes.append(text)

    def settings(self) -> dict:
        """Every setting predict() uses and where it comes from (JSON-ready)."""
        return {"checkpoint": str(self.checkpoint), "run": self.run, "selection": self.selection,
                "backbone": self.backbone, "frozen_backbone": self.frozen, "aug": self.aug, "inputs": list(self.inputs),
                "temperature": self.temperature, "temperature_source": self.temperature_source,
                "retrieval": self.retrieval, "dark_threshold": self.dark_threshold, "notes": self.settings_notes}

    def canonical_category(self, category: str) -> str:
        for c in self.categories:
            if c.casefold() == str(category).strip().casefold():
                return c
        raise ValueError(f"unknown category {category!r}; choose from {self.categories}")

    def model_view(self, img: Image.Image) -> Image.Image:
        """What the model sees of a photo (opened with open_image): its centre square at the model's size."""
        return self._view(img)

    @torch.inference_mode()
    def _forward(self, images: list[Image.Image], category: str) -> tuple[dict, float, np.ndarray]:
        """Calibrated class probabilities averaged over the views, the price head (geometric mean over the
        views) and the query embedding (mean of the L2-normalized per-view embeddings, renormalized)."""
        x = torch.stack([self.transform(im) for im in images]).to(self.device)
        cat = torch.full((len(images),), self.categories.index(category), dtype=torch.long, device=self.device)
        out, f, g = self.model(x, {c: cat for c in self.model.inputs}, return_features=True)
        probs = {t: (out[t].float() / self.temperature[t]).softmax(-1).mean(0).cpu().numpy() for t in self.classes}
        s = self.stats["price"]
        head = float(np.exp(s["mean"] + s["std"] * out["price"].float().mean().item()))
        q = _normalize((f if self.retrieval["embedding"] == "feat" else g).float().cpu().numpy()).mean(0)
        return probs, head, (q / np.linalg.norm(q).clip(min=1e-12)).astype(np.float32)

    def _price(self, q: np.ndarray, category: str, head: float, n: int,
               brand: str | None = None) -> tuple[dict, list[dict]]:
        """Fused price; its range, the calibrated interval of the same-category comparables (widened to
        contain the estimate when the price head pulls it outside); and the n most similar distinct
        products of the category. With `brand` (the label's, read by OCR) the comparables are the category's
        items of that brand, with the settings of label_aware.json (all of the category if the brand has
        none there)."""
        groups, key = self.index.category, np.array([category])
        if brand is not None and self.label_price:
            gb = np.char.add(np.char.add(self.index.category.astype(str), "|"), self.catalog.brand.to_numpy(str))
            if (gb == f"{category}|{brand}").any():
                groups, key = gb, np.array([f"{category}|{brand}"])
            else:
                brand = None
        else:
            brand = None
        if brand is None:
            r = self.retrieval
            k, ik, scale, weight = r["k"], r["interval_k"], r["scale"], r["weight"]
        else:
            r = self.label_price
            k, ik, scale, weight = r["k"], r["interval_k"], r["scale"], r["weight"]
        m = max(k, ik)
        idx, sims = price.neighbours(self.index.feats, q[None], m, groups, key)
        knn = float(price.knn_estimate(self.index.price, idx[:, :k], sims[:, :k])[0])
        lo, hi = price.log_interval(self.index.price, idx[:, :ik], sims[:, :ik], scale)
        low, high = float(np.exp(lo[0])), float(np.exp(hi[0]))
        estimate = float(price.fuse(head, knn, weight))
        p = {"head": head, "knn": knn, "estimate": estimate, "low": min(low, estimate), "high": max(high, estimate),
             "comparables_brand": brand}
        # Training products have ~4 photos each: look a few photos deep to show n distinct products.
        comparables, seen = [], set()
        if n <= 0:
            return p, comparables
        idx, sims = price.neighbours(self.index.feats, q[None], 8 * n, groups, key)
        for i, sim in zip(idx[0], sims[0]):
            if i < 0:  # the category has fewer photos than asked for
                break
            row = self.catalog.iloc[i]
            if row.product_id in seen:
                continue
            seen.add(row.product_id)
            comparables.append({"image_id": row.image_id, "path": row.path, "brand": row.brand,
                                "season": row.season, "category": row.category, "price": float(row.price),
                                "name": row["name"], "similarity": float(sim)})
            if len(comparables) == n:
                break
        return p, comparables

    def _read_labels(self, labels: list[Image.Image], image_probs: dict[str, float]):
        """(read_label result, fuse result, None), or (None, None, warning) if label reading is off or fails."""
        if not self.ocr:
            return None, None, "Label photos were given but label reading (OCR) is turned off."
        try:  # imported lazily: OCR is optional and must never break a prediction
            from thriftfindr import label_reader

            result = label_reader.read_label(labels, brands=list(self.classes["brand"]), reader=self._reader,
                                             gpu=False)
            return result, label_reader.fuse(image_probs, result), None
        except Exception as e:  # noqa: BLE001 - a missing module, an OCR model download, a bad photo, ...
            return None, None, f"Label reading unavailable ({type(e).__name__}: {e}); brand from the image only."

    @staticmethod
    def _open_all(given, kind: str, notes: list[str], unreadable: list[dict]) -> list[Image.Image | None]:
        """open_image of every photo; None (with a note) for one that can't be opened, e.g. an iPhone HEIC."""
        out = []
        for i, im in enumerate(given, 1):
            try:
                out.append(open_image(im))
            except (OSError, ValueError, Image.DecompressionBombError) as e:
                out.append(None)
                unreadable.append({"kind": kind, "index": i, "error": f"{type(e).__name__}: {e}"})
                notes.append(MESSAGES["unreadable"].format(what=f"{kind.capitalize()} photo {i}", error=e))
        return out

    def _dating(self, ocr: dict | None, brand: str, season_p: dict[str, float], years: dict[str, float],
                notes: list[str]) -> dict:
        """Final season and year: the image model's top season and top year, unless the label's date is
        confident and belongs to the brand's house; then the label's season (whether or not the image model
        knows it) and its year, or, when the label gives only a year, the image model's likeliest season of
        that year (None if it knows no season of that year)."""
        out = {"season": max(season_p, key=season_p.get), "season_source": "image",
               "year": int(max(years, key=years.get)), "year_source": "image", "era": None, "date_note": None}
        date = (ocr or {}).get("date")
        if not isinstance(date, dict):
            return out
        when, conf = date_text(date), float(date.get("confidence") or 0)
        label_season, label_year = label_date(ocr)
        if not date_fits_brand(date, brand):
            hint = date.get("brand_hint") or "another house"
            out["date_note"] = f"a {hint} date code ({when}) but the brand is {brand}: not used"
            if label_year is not None:
                notes.append(f"The label has a {hint} date code ({when}), but the brand is {brand}, so the season and "
                             f"year are the image model's. If the garment is {hint}, the label dates it to {when}.")
            return out
        out["era"] = ocr_era(ocr)
        if label_year is None:
            out["date_note"] = (f"too uncertain to use (confidence {conf:.2f} < {DATE_MIN_CONFIDENCE:.2f})"
                                if conf < DATE_MIN_CONFIDENCE else f"fits {when}: no single year, so not used")
            return out
        known = sorted(season_p, key=season_key)
        out.update(year=label_year, year_source="ocr")
        if label_season is not None:
            out.update(season=label_season, season_source="ocr")
            out["date_note"] = f"sets the season and year (confidence {conf:.2f})"
            if label_season not in season_p:
                notes.append(f"The label dates the garment to {label_season}, a season the image model doesn't know "
                             f"(it knows {known[0]}-{known[-1]}), so ignore its season and year probabilities.")
            return out
        same = {s: v for s, v in season_p.items() if season_year(s) == label_year}
        if same:
            out.update(season=max(same, key=same.get), season_source="image+ocr")
            out["date_note"] = f"sets the year (confidence {conf:.2f}); the season of that year is the image model's"
        else:
            out.update(season=None, season_source=None)
            out["date_note"] = f"sets the year (confidence {conf:.2f}); the season is unknown"
            notes.append(f"The label dates the garment to {label_year}, a year the image model doesn't know (it knows "
                         f"{known[0]}-{known[-1]}), so the season is unknown; ignore its season and year probabilities.")
        return out

    def _predict_label_only(self, label_images: list, category: str | None, top_k: int, n: int) -> dict:
        """Everything from label photos alone (no garment photo): brand and date read on the label, garment type
        given or read on the label (care tags often name the product, e.g. in Russian), and the price from the
        catalog: the median retail price of that brand's TRAIN products of that type, their 25th-75th percentile
        as the range ("true brand + category median" in the report: 27.9% MdAPE on test), and the n products
        closest to that median as comparables. The image model is not used: a photo of a label shows no
        garment."""
        notes, unreadable = [], []
        labels = [im for im in self._open_all(label_images, "label", notes, unreadable) if im is not None]
        if not labels:
            raise OSError(f"no label photo could be opened ({unreadable[0]['error']}); use JPEG or PNG")
        quality, photo_notes = check_photos([], labels)
        quality["unreadable"] = unreadable
        notes += photo_notes
        ocr, brand, note = None, None, None
        if not self.ocr:
            notes.append("Label reading (OCR) is turned off, so a label photo alone tells nothing.")
        else:
            from thriftfindr import label_reader

            ocr = label_reader.read_label(labels, brands=list(self.classes["brand"]), reader=self._reader, gpu=False)
            if ocr.get("brand"):
                brand, note = ocr["brand"], f"OCR read {ocr['brand']} ({ocr['brand_score']:.2f})"
            else:
                notes.append("No brand could be read on the label photos.")
        if category is not None:
            category = self.canonical_category(category)
            garment_type = {"name": category, "source": "given", "top": []}
        else:
            found = None
            if self.ocr:
                from thriftfindr import label_reader

                found = label_reader.read_garment_type(labels, categories=self.categories)
            if found:
                category = found["category"]
                garment_type = {"name": category, "source": "label", "top": [],
                                "evidence": f"read '{found['word']}' ({found['matched']}, {found['score']:.2f})"}
            else:
                garment_type = {"name": None, "source": None, "top": []}
                notes.append("The label does not name the garment type: choose it to get a price.")
        label_season, label_year = label_date(ocr)
        date = (ocr or {}).get("date") or {}
        fits = date_fits_brand(date, brand) if date else False
        dating = {"season": label_season if fits else None, "season_source": "ocr" if fits and label_season else None,
                  "year": label_year if fits else None, "year_source": "ocr" if fits and label_year else None,
                  "era": ocr_era(ocr) if fits else None,
                  "date_note": (f"read {date_text(date)} (confidence {float(date.get('confidence') or 0):.2f})"
                                if date else None)}
        cat = self.catalog
        rows = cat[cat.category == category] if category else cat.iloc[:0]
        if brand is not None and len(rows[rows.brand == brand]):
            rows = rows[rows.brand == brand]
        elif category and brand is not None:
            notes.append(f"The catalog has no {brand} {friendly(category).lower()}; the price is over every brand.")
        products = rows.drop_duplicates("product_id")
        p = {"head": None, "knn": None, "estimate": None, "low": None, "high": None, "image_only": None,
             "comparables_brand": brand if brand is not None and (rows.brand == brand).any() else None,
             "source": "catalog median of the label's brand and type", "n_products": int(len(products))}
        comparables = []
        if len(products):
            lo, med, hi = np.percentile(products.price.to_numpy(float), [25, 50, 75])
            p.update(estimate=float(med), knn=float(med), low=float(lo), high=float(hi))
            near = products.assign(d=(np.log(products.price) - np.log(med)).abs()).sort_values("d").head(n)
            comparables = [{"image_id": r.image_id, "path": r.path, "brand": r.brand, "season": r.season,
                            "category": r.category, "price": float(r.price), "name": r["name"], "similarity": None}
                           for _, r in near.iterrows()]
        brand_top = top((ocr or {}).get("brand_candidates") or {}, top_k) if ocr else []
        return {"category": garment_type, "brand": brand_top, "season": [], "year": [], "price": p,
                "comparables": comparables, "ocr": ocr,
                "final": {"brand": brand, "brand_source": "ocr" if brand else None, "brand_note": note, **dating,
                          "price": p["estimate"]},
                "warnings": notes, "quality": quality, "model": self.settings()}

    def predict(self, garment_images: list, category: str, label_images: list = (), top_k: int = 3,
                n_comparables: int = 5, return_views: bool = False) -> dict:
        """One garment from its photos (PIL images or paths, front first), its category (any letter case) and
        optional label / care-tag photos: top-k brand, season and year with probabilities; price (head, kNN,
        estimate, low, high in USD); comparables; the label reading; the final answer with where each part
        comes from; photo warnings and quality; and the model and settings used. A photo that can't be
        opened is left out with a warning (OSError if no garment photo opens). return_views adds "views":
        what the model sees of each garment photo that opened (PIL images, model_view())."""
        auto = category is None or str(category).strip().casefold() == AUTO_CATEGORY
        if not garment_images:
            if label_images:
                return self._predict_label_only(label_images, None if auto else category, top_k, n_comparables)
            raise ValueError("predict() needs at least one garment photo (or, alone, a label photo)")
        if not auto:
            category = self.canonical_category(category)
        notes, unreadable = [], []
        garments = self._open_all(garment_images, "garment", notes, unreadable)
        labels = self._open_all(label_images, "label", notes, unreadable)
        if all(g is None for g in garments):
            raise OSError(f"no garment photo could be opened ({unreadable[0]['error']}); use JPEG or PNG")
        quality, photo_notes = check_photos(garments, labels, dark=self.dark_threshold)
        quality["unreadable"] = unreadable
        notes += photo_notes
        garments, labels = [g for g in garments if g is not None], [im for im in labels if im is not None]
        if auto:
            if self._typer is None:
                self._typer = GarmentTyper(self.device, self.dataset)
            type_p = {c: v for c, v in self._typer.probs(garments).items() if c in self.categories}
            category = max(type_p, key=type_p.get)
            garment_type = {"name": category, "source": "image", "top": top(type_p, top_k)}
        else:
            garment_type = {"name": category, "source": "given", "top": []}
        probs, head, q = self._forward(garments, category)
        brand_p = dict(zip(self.classes["brand"], map(float, probs["brand"])))
        season_p = dict(zip(self.classes["season"], map(float, probs["season"])))
        years = year_probs(probs["season"], self.classes["season"])
        p_image, _ = self._price(q, category, head, 0)

        brand, source, note, ocr = max(brand_p, key=brand_p.get), "image", None, None
        if labels:
            ocr, fused, problem = self._read_labels(labels, brand_p)
            if problem:
                notes.append(problem)
            else:
                brand, source, note = fused
                if not ocr.get("text"):
                    notes.append(MESSAGES["no_text"])
        if source == "image" and brand_p[brand] < LOW_CONFIDENCE:
            notes.append(f"Low confidence: the top brand has only {100 * brand_p[brand]:.0f}% probability, so "
                         "treat it as a guess; a clear photo of the brand label helps.")
        dating = self._dating(ocr, brand, season_p, years, notes)
        # A brand read on the label narrows the comparables to that brand's items of the category.
        p, comparables = self._price(q, category, head, n_comparables, brand if source == "ocr" else None)
        p["image_only"] = {k: p_image[k] for k in ("knn", "estimate", "low", "high")}
        if max(head, p["knn"]) > PRICE_DISAGREEMENT * min(head, p["knn"]):
            notes.append(f"The price head (${head:,.0f}) and the comparable items (${p['knn']:,.0f}) disagree, so "
                         "the price is uncertain.")
        res = {
            "category": garment_type,
            "brand": top(brand_p, top_k), "season": top(season_p, top_k), "year": top(years, top_k),
            "price": p, "comparables": comparables, "ocr": ocr,
            "final": {"brand": brand, "brand_source": source, "brand_note": note, **dating, "price": p["estimate"]},
            "warnings": notes, "quality": quality, "model": self.settings(),
        }
        if return_views:
            res["views"] = [self.model_view(g) for g in garments]
        return res
