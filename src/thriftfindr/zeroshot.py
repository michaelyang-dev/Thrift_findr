"""Zero-shot brand and season classification with a CLIP text tower. No training label is used to fit
anything, but the labelled val split does choose each task's prompt set (macro-F1); test is scored once
per set.

Each class is described by a prompt ensemble (Radford et al. 2021, Sec. 3.1.4): the normalized mean of
the L2-normalized text embeddings of several templates. With the category input, every (class, category)
pair gets its own embedding ("a photo of a jacket or coat by Prada.") and an image is compared only with
the embeddings of its own category, the zero-shot counterpart of the heads' FiLM conditioning.

Image embeddings are the checkpoint's visual projection of the pooler features, which is exactly
CLIPModel.get_image_features (verify() checks this on real images). The pooler features are the cached ones
(outputs/features) when they exist; otherwise only the val and test images are encoded, in memory. Zero-shot
scoring is then a linear readout of the same frozen feature as the trained heads, with weights from text
instead of labels.

Models (MODELS): OpenAI CLIP ViT-B/16, the backbone of the trained heads; LAION-2B CLIP ViT-B/32; and
FashionCLIP 2.0, which is that LAION model fine-tuned contrastively on Farfetch products whose text can name
the brand. FashionCLIP is therefore not label-free zero-shot for brands: some brand supervision carries
over from another retailer's catalogue. Against CLIP ViT-B/16 it also differs in patch size and pretraining
data, so only FashionCLIP minus LAION ViT-B/32 isolates the fashion fine-tuning. LAION ViT-B/32 is not a
feature-extraction backbone, so it has a local spec (LOCAL_SPECS) and is always encoded in memory.

Several references put the numbers in context. No-image baselines rank the classes by train frequency,
overall or within the category, for top-1 and top-3. A prior correction divides out the mean predicted
class distribution over the val images (no labels). Linear probes are trained on k labelled images per
class (one image each of k random products; C chosen on the labelled val split). Everything runs on the
CPU: zero-shot scoring takes seconds, encoding val and test takes a few minutes per uncached backbone, and
the few-shot probes take about a minute.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.special import softmax
from torch.utils.data import DataLoader

from thriftfindr import baselines, evaluation, features, paths
from thriftfindr.data import manifest
from thriftfindr.data.dataset import ManifestDataset
from thriftfindr.data.transforms import eval_transform
from thriftfindr.models.backbones import BACKBONES, CLIP_MEAN, CLIP_STD, BackboneSpec, CLIPEncoder

# Zero-shot-only checkpoints. They are not in backbones.BACKBONES (no cached features, heads or fine-tuning),
# so their val and test images are encoded in memory. LAION-2B CLIP ViT-B/32 is FashionCLIP 2.0's base model.
# Its preprocessor_config.json matches FashionCLIP's: shorter side 224, centre crop 224, bicubic, CLIP mean/std.
LOCAL_SPECS = {
    "laion_vitb32": BackboneSpec("laion_vitb32", "laion/CLIP-ViT-B-32-laion2B-s34B-b79K", 768, 224, 224,
                                 CLIP_MEAN, CLIP_STD, "bicubic"),
}
# What each zero-shot model was trained on. FashionCLIP's training text names brands, so its rows are never
# presented as label-free zero-shot.
MODELS = {
    "clip_vitb16": {"label": "CLIP ViT-B/16", "fashion_finetuned": False,
                    "pretraining": "OpenAI CLIP: 400M web image-text pairs"},
    "laion_vitb32": {"label": "LAION CLIP ViT-B/32", "fashion_finetuned": False,
                     "pretraining": "OpenCLIP on LAION-2B web image-text pairs; the base model of FashionCLIP 2.0"},
    "fashionclip_vitb32": {"label": "FashionCLIP ViT-B/32", "fashion_finetuned": True, "base_model": "laion_vitb32",
                           "pretraining": "FashionCLIP 2.0: starts from the LAION CLIP ViT-B/32 weights, fine-tuned "
                                          "contrastively on Farfetch catalogue products (over 800k products of more "
                                          "than 3k brands) whose captions include brand names"},
}
ZERO_SHOT_BACKBONES = tuple(MODELS)  # CLIP checkpoints that come with a text tower
TASKS = ("brand", "season")
FEW_SHOT_KS = (1, 2, 4, 8, 16, 32)
SUMMARY_METRICS = ("accuracy", "macro_f1", "balanced_accuracy", "top3_accuracy")  # averaged over draws / seeds

# Fashion-Gen category -> noun phrase for "a photo of a {category} by {brand}."
CATEGORY_NOUNS = {
    "DRESSES": "dress", "JACKETS & COATS": "jacket or coat", "JEANS": "pair of jeans", "JUMPSUITS": "jumpsuit",
    "PANTS": "pair of pants", "SHIRTS": "shirt", "SHORTS": "pair of shorts", "SKIRTS": "skirt",
    "SUITS & BLAZERS": "suit or blazer", "SWEATERS": "sweater", "TOPS": "top",
}
BRAND_NAMES = {"Comme des Garcons": "Comme des Garçons"}  # house spelling in prompts; others as in the manifest
SEASON_HALVES = {"SS": "spring/summer", "FW": "fall/winter"}

# Prompt sets per task. Slots: {brand}; {season} = "spring/summer 2016", {code} = "SS16"; {category}.
_BRAND_IMAGE = ("{brand} clothing.", "a garment designed by {brand}.", "a photo of clothing by {brand}.",
                "a product photo of a {brand} garment.", "fashion by {brand}.")
_BRAND_CATEGORY = ("a photo of a {category} by {brand}.", "a {brand} {category}.", "a {category} designed by {brand}.",
                   "a product photo of a {category} from {brand}.", "{brand} {category}.")
_SEASON_IMAGE = ("clothing from the {season} collection.", "a garment from the {season} season.",
                 "fashion from {season}.", "a photo of clothing from the {code} collection.", "{code} collection.")
_SEASON_CATEGORY = ("a {category} from the {season} collection.", "a photo of a {category} from {season}.",
                    "a {category} from the {code} collection.",
                    "a product photo of a {category} from the {season} season.", "{season} {category}.")
PROMPT_SETS = {
    "brand": {"name": ("{brand}",), "image_ensemble": _BRAND_IMAGE, "category": _BRAND_CATEGORY[:1],
              "category_ensemble": _BRAND_CATEGORY, "full_ensemble": _BRAND_CATEGORY + _BRAND_IMAGE},
    "season": {"name": ("{season}",), "image_ensemble": _SEASON_IMAGE, "category": _SEASON_CATEGORY[:1],
               "category_ensemble": _SEASON_CATEGORY, "full_ensemble": _SEASON_CATEGORY + _SEASON_IMAGE},
}


def backbone_spec(name: str) -> BackboneSpec:
    """Spec of a zero-shot backbone: backbones.BACKBONES, or LOCAL_SPECS for the zero-shot-only checkpoints."""
    return BACKBONES[name] if name in BACKBONES else LOCAL_SPECS[name]


def category_noun(category: str) -> str:
    """Prompt phrase for a garment category, e.g. "JACKETS & COATS" -> "jacket or coat"."""
    return CATEGORY_NOUNS.get(category, category.lower())


def class_slots(task: str, names) -> list[dict[str, str]]:
    """Template fields of every class of a task, e.g. "SS2016" -> season "spring/summer 2016", code "SS16"."""
    if task == "brand":
        return [{"brand": BRAND_NAMES.get(n, n)} for n in names]
    if task == "season":
        return [{"season": f"{SEASON_HALVES[n[:2]]} {n[2:]}", "code": n[:2] + n[-2:]} for n in names]
    raise KeyError(f"no prompts for task {task!r}")


def uses_category(templates) -> bool:
    return any("{category}" in t for t in templates)


def normalize(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(min=1e-12)


def prompts(templates, slots: list[dict], categories) -> list[list[list[str]]]:
    """prompts[k][c] = every template filled in for category k and class c; one pseudo-category (k = 0)
    when no template mentions the category."""
    nouns = [category_noun(c) for c in categories] if uses_category(templates) else [""]
    return [[[t.format(category=noun, **s) for t in templates] for s in slots] for noun in nouns]


def ensemble_embeddings(encode: Callable[[list[str]], np.ndarray], templates, slots: list[dict],
                        categories) -> np.ndarray:
    """(n_categories or 1, n_classes, d) class embeddings: per category and class the normalized mean of
    the normalized embeddings of every template. encode maps a list of prompts to one row each."""
    grid = prompts(templates, slots, categories)
    unique = sorted({p for per_cat in grid for per_cls in per_cat for p in per_cls})
    emb = dict(zip(unique, normalize(np.asarray(encode(unique), dtype=np.float32))))
    return normalize(np.array([[np.mean([emb[p] for p in per_cls], axis=0) for per_cls in per_cat]
                               for per_cat in grid]))


def zero_shot_probs(img: np.ndarray, class_emb: np.ndarray, category_idx, logit_scale: float) -> np.ndarray:
    """Softmax over classes of logit_scale * cosine(image, class embedding for the image's category);
    a single category slice is shared by every image. img rows must be L2-normalized."""
    idx = np.asarray(category_idx) if len(class_emb) > 1 else np.zeros(len(img), dtype=int)
    if not np.isin(idx, np.arange(len(class_emb))).all():
        raise ValueError("every image needs the index of its category in the prompt vocabulary")
    logits = np.empty((len(img), class_emb.shape[1]), dtype=np.float32)
    for k in np.unique(idx):
        logits[idx == k] = img[idx == k] @ class_emb[k].T
    return softmax(logit_scale * logits, axis=1)


def prior_corrected(probs: np.ndarray, prior: np.ndarray) -> np.ndarray:
    """Divide out the model's own class prior and renormalize (one step of Saerens et al. 2002 towards a
    uniform prior). prior = mean predicted distribution over unlabelled images: no label is used."""
    p = probs / np.asarray(prior).clip(min=1e-12)
    return p / p.sum(axis=1, keepdims=True)


def memoize(encode: Callable[[list[str]], np.ndarray]) -> Callable[[list[str]], np.ndarray]:
    """Encode every distinct prompt once, however many prompt sets share it."""
    cache: dict[str, np.ndarray] = {}

    def wrapped(batch: list[str]) -> np.ndarray:
        new = [p for p in dict.fromkeys(batch) if p not in cache]
        if new:
            cache.update(zip(new, encode(new)))
        return np.stack([cache[p] for p in batch])

    return wrapped


def per_class(confusion, names) -> dict[str, dict]:
    """Recall, precision, F1, count and the two most frequent wrong predictions of every true class."""
    cm = np.asarray(confusion, dtype=float)
    out = {}
    for i, name in enumerate(names):
        n, tp, predicted = cm[i].sum(), cm[i, i], cm[:, i].sum()
        rec = tp / n if n else 0.0
        prec = tp / predicted if predicted else 0.0
        wrong = sorted(((cm[i, j] / n, names[j]) for j in range(len(names)) if j != i and cm[i, j]), reverse=True)
        out[name] = {"n": int(n), "recall": float(rec), "precision": float(prec),
                     "f1": float(2 * rec * prec / (rec + prec)) if rec + prec else 0.0,
                     "confused_with": [[other, float(share)] for share, other in wrong[:2]]}
    return out


def season_breakdown(joint, names) -> dict[str, float]:
    """Year accuracy, spring/summer-vs-fall/winter accuracy and the share of wrong seasons at most one
    year off, from a (true x predicted) joint count or probability matrix over season classes such as
    "SS2016": the confusion matrix, or outer(test prior, train prior) for guessing from the label prior."""
    J = np.asarray(joint, dtype=float)
    J = J / J.sum()
    year = np.array([int(n[2:]) for n in names])
    half = np.array([n[:2] for n in names])
    off = ~np.eye(len(names), dtype=bool)
    near = np.abs(year[:, None] - year[None, :]) <= 1
    return {"year_accuracy": float(J[year[:, None] == year[None, :]].sum()),
            "half_accuracy": float(J[half[:, None] == half[None, :]].sum()),
            "errors_within_one_year": float(J[off & near].sum() / J[off].sum())}


def prior_season_breakdown(df: pd.DataFrame, names) -> dict[str, float]:
    """season_breakdown of guessing seasons from the train label prior, independently of the image."""
    p_train = df[df.split == "train"].season.value_counts(normalize=True).reindex(names, fill_value=0).to_numpy()
    p_test = df[df.split == "test"].season.value_counts(normalize=True).reindex(names, fill_value=0).to_numpy()
    return season_breakdown(np.outer(p_test, p_train), names)


def season_no_image(df: pd.DataFrame, names) -> dict:
    """Spring/summer-vs-fall/winter ("half") and year accuracy on test without the image. Three guesses:
    from the train season prior (expected values, prior_season_breakdown); always the most common half and
    the most common year in train; and the most common half and year of the image's category in train. The
    two constant guesses are the best of their kind for each sub-question. Ties go to the first label in
    sorted order (pandas mode)."""
    tr, te = df[df.split == "train"], df[df.split == "test"]
    out = {"prior_guess": prior_season_breakdown(df, names), "majority": {}, "majority_given_category": {}}
    for part, sl in (("half", slice(0, 2)), ("year", slice(2, None))):
        truth = te.season.str[sl]
        top = tr.season.str[sl].mode()[0]
        by_cat = tr.groupby("category").season.agg(lambda s: s.str[sl].mode()[0])
        out["majority"] |= {part: top, f"{part}_accuracy": float((truth == top).mean())}
        out["majority_given_category"] |= {
            f"{part}_by_category": by_cat.to_dict(),
            f"{part}_accuracy": float((truth == te.category.map(by_cat).fillna(top)).mean())}
    return out


def frequency_ranking(counts, tie_break=None) -> np.ndarray:
    """Class indices from the most to the least frequent. Ties go to the higher tie_break count (e.g. the
    overall train frequency), then to the lower class index."""
    counts = np.asarray(counts, dtype=float)
    second = np.zeros_like(counts) if tie_break is None else np.asarray(tie_break, dtype=float)
    return np.lexsort((np.arange(len(counts)), -second, -counts))


def ranking_scores(ranking) -> np.ndarray:
    """Distinct class scores for a ranking: n for its first class, down to 1 for its last. Top-k metrics then
    take exactly the ranking's first k classes."""
    scores = np.empty(len(ranking))
    scores[np.asarray(ranking)] = np.arange(len(ranking), 0, -1)
    return scores


def no_image_baselines(df: pd.DataFrame, classes: dict[str, list[str]]) -> dict:
    """What train label frequencies get on the test split without looking at the image, scored like the
    models (accuracy, macro-F1, balanced accuracy, top-3, confusion matrix).
    "majority": classes ranked by train frequency, so top-1 is the most common class and top-3 the three
    most common. "majority_given_category": the same ranking within the image's category (ties and classes
    missing from it are ordered by overall frequency). "uniform": uniform random guessing, with its expected
    accuracy, balanced accuracy and top-3, and the macro-F1 of its expected confusion matrix (every class
    predicted for 1/n of each true class: precision = the class's test share, recall = 1/n)."""
    tr, te = df[df.split == "train"], df[df.split == "test"].reset_index(drop=True)
    out = {}
    for t, names in classes.items():
        n, index = len(names), {c: i for i, c in enumerate(names)}
        overall = np.bincount(tr[t].map(index).to_numpy(dtype=int), minlength=n)
        rank = frequency_ranking(overall)
        by_cat = {c: frequency_ranking(np.bincount(g[t].map(index).to_numpy(dtype=int), minlength=n), overall)
                  for c, g in tr.groupby("category")}
        y = te[t].map(index).to_numpy(dtype=int)
        scores = {"majority": np.tile(ranking_scores(rank), (len(te), 1)),
                  "majority_given_category": np.stack([ranking_scores(by_cat.get(c, rank)) for c in te.category])}
        share = np.bincount(y, minlength=n) / len(y)
        res = {"uniform": {"n": int(len(y)), "accuracy": 1 / n, "balanced_accuracy": 1 / n,
                           "macro_f1": float(np.mean(2 * share / n / (share + 1 / n))),
                           **({"top3_accuracy": 3 / n} if n > 3 else {})}}
        for name, s in scores.items():
            res[name] = evaluation.classification_metrics(y, s.argmax(1), n, s, te.group_id.to_numpy())
        res["majority"]["top3_classes"] = [names[i] for i in rank[:3]]
        res["majority_given_category"]["top3_classes"] = {c: [names[i] for i in r[:3]] for c, r in by_cat.items()}
        out[t] = res
    return out


def evaluate_task(task: str, names, encode, logit_scale: float, data: dict[str, dict], categories) -> dict:
    """Score every prompt set of a task on val and test (data[split] = {"img", "y", "category", "groups"}).
    The best set by val macro-F1 is selected among the sets without and with the category; for those two
    the test per-class results and the prior-corrected test scores (prior from the unlabelled val images)
    are kept too."""
    slots = class_slots(task, names)
    sets, probs = {}, {}
    for name, templates in PROMPT_SETS[task].items():
        emb = ensemble_embeddings(encode, templates, slots, categories)
        grid = prompts(templates, slots, categories)
        res = {"uses_category": uses_category(templates), "templates": list(templates),
               "n_prompts": len({p for per_cat in grid for per_cls in per_cat for p in per_cls})}
        for split, d in data.items():
            probs[name, split] = p = zero_shot_probs(d["img"], emb, d["category"], logit_scale)
            res[split] = evaluation.classification_metrics(d["y"], p.argmax(1), len(names), p, d["groups"])
        sets[name] = res
    best = lambda cands: max(cands, key=lambda k: sets[k]["val"]["macro_f1"])  # noqa: E731
    selected = {"image_only": best([k for k in sets if not sets[k]["uses_category"]]),
                "category": best([k for k in sets if sets[k]["uses_category"]])}
    out = {"prompt_sets": sets, "selected": selected,
           "per_class": {v: per_class(sets[s]["test"]["confusion"], names) for v, s in selected.items()},
           "prior_corrected": {}}
    for v, s in selected.items():
        prior = probs[s, "val"].mean(axis=0)
        p = prior_corrected(probs[s, "test"], prior)
        out["prior_corrected"][v] = {"val_prior": prior.tolist(), "test": evaluation.classification_metrics(
            data["test"]["y"], p.argmax(1), len(names), p, data["test"]["groups"])}
    if task == "season":
        out["season_breakdown"] = {v: season_breakdown(sets[s]["test"]["confusion"], names)
                                   for v, s in selected.items()}
    return out


def load_clip(model_id: str, vision: bool = False):
    """CLIPModel (CPU, eval) and its tokenizer. The vision tower is dropped unless asked for: the cached
    pooler features replace it and only the visual projection is needed."""
    from transformers import AutoTokenizer, CLIPModel

    model = CLIPModel.from_pretrained(model_id).eval()
    if not vision:
        del model.vision_model
    return model, AutoTokenizer.from_pretrained(model_id)


def hub_revision(model_id: str) -> str | None:
    """Commit of the cached Hugging Face snapshot (refs/main), so results name the exact weights used:
    patrickjohncyh/fashion-clip replaced its weights with FashionCLIP 2.0 in 2023."""
    from huggingface_hub.constants import HF_HUB_CACHE

    ref = Path(HF_HUB_CACHE) / f"models--{model_id.replace('/', '--')}" / "refs" / "main"
    return ref.read_text().strip() if ref.exists() else None


def _pooled(out) -> torch.Tensor:
    """get_*_features return a tensor in transformers 4 and a model output (projected pooler_output) in 5."""
    return out if isinstance(out, torch.Tensor) else out.pooler_output


@torch.inference_mode()
def encode_text(model, tokenizer, batch: list[str], batch_size: int = 128) -> np.ndarray:
    """L2-normalized projected text embeddings, one row per prompt."""
    out = []
    for s in range(0, len(batch), batch_size):
        tok = tokenizer(batch[s:s + batch_size], padding=True, truncation=True, return_tensors="pt",
                        max_length=model.config.text_config.max_position_embeddings)
        out.append(_pooled(model.get_text_features(input_ids=tok["input_ids"],
                                                   attention_mask=tok["attention_mask"])).float().numpy())
    return normalize(np.concatenate(out))


def image_embeddings(feats: np.ndarray, projection: np.ndarray) -> np.ndarray:
    """L2-normalized joint-space image embeddings from pooler features: normalize(feats @ W_visual^T)."""
    return normalize(np.asarray(feats, dtype=np.float32) @ projection.T)


@torch.inference_mode()
def encode_images(backbone: str, df: pd.DataFrame, root: Path | None = None, batch_size: int = 16) -> np.ndarray:
    """Pooler features of df's images computed now on the CPU, as features.extract would cache them
    (CLIPEncoder, eval transform): for backbones whose features are not cached."""
    spec = backbone_spec(backbone)
    ds = ManifestDataset(df, root or paths.dataset_dir("fashiongen"), eval_transform(spec))
    encoder = CLIPEncoder(spec.source).eval()
    return np.concatenate([encoder(x).float().numpy() for x, _ in DataLoader(ds, batch_size=batch_size)])


def encode_splits(backbone: str, df: pd.DataFrame, splits=("val", "test"), root: Path | None = None,
                  batch_size: int = 32) -> dict[str, np.ndarray]:
    """encode_images for df's rows of each split, keyed by split and in the row order of df[df.split == split],
    which is the form evaluate_backbone's feats take. Zero-shot needs only val and test, so an uncached
    backbone never needs the whole dataset encoded."""
    sub = df[df.split.isin(splits)].reset_index(drop=True)
    X = encode_images(backbone, sub, root, batch_size)
    return {s: X[(sub.split == s).to_numpy()] for s in splits}


def projection_gap(vision: torch.nn.Module, model, pixel_values: torch.Tensor) -> float:
    """Max |visual_projection(CLIPEncoder pooler output) - CLIPModel.get_image_features|: zero when the
    cached pooler features can stand in for the full model's image embeddings."""
    with torch.inference_mode():
        ours = model.visual_projection(vision(pixel_values))
        ref = _pooled(model.get_image_features(pixel_values=pixel_values))
    return float((ours - ref).abs().max())


def verify(backbone: str, dataset: str = "fashiongen", n: int = 4) -> dict:
    """On n images (one per brand) on the CPU: the projection check above, and how far the cached features
    (computed on another device) are from a fresh pass of the same encoder, if they are cached."""
    spec = backbone_spec(backbone)
    df = manifest.load(dataset)
    sample = df.drop_duplicates("brand").head(n).reset_index(drop=True)
    root = paths.dataset_dir(dataset)
    x = torch.stack([eval_transform(spec)(Image.open(root / p).convert("RGB")) for p in sample.path])
    vision = CLIPEncoder(spec.source).eval()
    model, _ = load_clip(spec.source, vision=True)
    with torch.inference_mode():
        pooled = vision(x).numpy()
        projected = model.visual_projection(torch.as_tensor(pooled)).numpy()
    out = {"model_id": spec.source, "revision": hub_revision(spec.source), "image_ids": sample.image_id.tolist(),
           "feature_dim": int(pooled.shape[1]),
           "projected_dim": int(projected.shape[1]), "projection_max_abs_diff": projection_gap(vision, model, x),
           "projected_max_abs": float(np.abs(projected).max())}
    if features.features_path(dataset, backbone).exists():
        cached = features.load(dataset, backbone, sample)
        out["cached_max_abs_diff"] = float(np.abs(cached - pooled).max())
        out["cached_min_cosine"] = float((normalize(cached) * normalize(pooled)).sum(1).min())
    return out


def evaluate_backbone(backbone: str, df: pd.DataFrame, feats: dict[str, np.ndarray] | None = None,
                      dataset: str = "fashiongen", classes: dict[str, list[str]] | None = None,
                      categories: list[str] | None = None) -> dict:
    """Zero-shot results of one backbone on every task, over df's val (prompt-set choice) and test rows.
    feats[split] are pooler features in the row order of df's split (default: the cached features; see
    encode_splits otherwise); classes and categories default to the sorted values in df."""
    spec = backbone_spec(backbone)
    model, tokenizer = load_clip(spec.source)
    projection = model.visual_projection.weight.detach().numpy()
    logit_scale = float(model.logit_scale.detach().exp())
    encode = memoize(lambda batch: encode_text(model, tokenizer, batch))
    categories = categories or sorted(df.category.unique())
    classes = classes or {t: sorted(df[t].unique()) for t in TASKS}
    data = {}
    for split in ("val", "test"):
        part = df[df.split == split].reset_index(drop=True)
        X = feats[split] if feats is not None else features.load(dataset, backbone, part)
        data[split] = {"img": image_embeddings(X, projection), "groups": part.group_id.to_numpy(),
                       "category": part.category.map({c: i for i, c in enumerate(categories)}).to_numpy(),
                       "y": {t: part[t].map({c: i for i, c in enumerate(names)}).to_numpy()
                             for t, names in classes.items()}}
    out = {"model_id": spec.source, "revision": hub_revision(spec.source), "model": MODELS.get(backbone, {}),
           "features": "cached" if feats is None else "encoded in memory",
           "logit_scale": logit_scale, "embed_dim": int(projection.shape[0]), "classes": classes,
           "categories": categories}
    for t, names in classes.items():
        out[t] = evaluate_task(t, names, encode, logit_scale, {s: {**d, "y": d["y"][t]} for s, d in data.items()},
                               categories)
    return out


def sample_k_shot(y: np.ndarray, groups: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Row indices of k images per class: k distinct groups (products) of the class drawn uniformly at random,
    so every product is equally likely however many photos it has, then one random image of each (fewer if
    the class has fewer than k groups)."""
    picked = []
    for c in np.unique(y):
        rows = np.flatnonzero(y == c)
        for g in rng.permutation(np.unique(groups[rows]))[:k]:
            picked.append(rng.choice(rows[groups[rows] == g]))
    return np.asarray(picked, dtype=int)


def few_shot(X: dict[str, np.ndarray], y: dict[str, np.ndarray], train_groups: np.ndarray, test_groups: np.ndarray,
             n_classes: int, ks=FEW_SHOT_KS, draws: int = 5, seed: int = 0, fixed_c: float = 1.0) -> dict:
    """Linear probes (baselines.fit_linear_probe) trained on k labelled train images per class
    (sample_k_shot), image only, over `draws` random draws: what the zero-shot prompts are worth in labels.
    As for the full-data probes, C is chosen by macro-F1 on the labelled val split, which a user with only
    k labels would not have. "fixed_C" therefore refits every draw with C = fixed_c, which uses no val label,
    to show how much that choice adds; "C" lists the val-chosen C of each draw."""
    rng = np.random.default_rng(seed)
    out = {}
    for k in ks:
        runs, fixed, chosen = [], [], []
        for _ in range(draws):
            idx = sample_k_shot(y["train"], train_groups, k, rng)
            for Cs, store in ((baselines.PROBE_CS, runs), ((fixed_c,), fixed)):
                fitted = baselines.fit_linear_probe(X["train"][idx], y["train"][idx], X["val"], y["val"], Cs=Cs)
                p = baselines.probe_scores(fitted, X["test"])
                store.append(evaluation.classification_metrics(y["test"], p.argmax(1), n_classes, p, test_groups))
                if store is runs:
                    chosen.append(float(fitted.param))
        out[str(k)] = {"n_train": int(len(idx)), **_summarize(runs), "C": chosen,
                       "fixed_C": {"C": fixed_c, **_summarize(fixed)}}
    return out


def _summarize(runs: list[dict]) -> dict:
    return {m: _mean_std([r[m] for r in runs]) for m in SUMMARY_METRICS if m in runs[0]}


def few_shot_backbone(backbone: str, df: pd.DataFrame, dataset: str = "fashiongen", **kwargs) -> dict:
    """few_shot() on the cached features of a backbone, for every task."""
    parts = {s: df[df.split == s].reset_index(drop=True) for s in manifest.SPLITS}
    X = {s: features.load(dataset, backbone, p) for s, p in parts.items()}
    out = {}
    for t in TASKS:
        names = sorted(df[t].unique())
        y = {s: p[t].map({c: i for i, c in enumerate(names)}).to_numpy() for s, p in parts.items()}
        out[t] = few_shot(X, y, parts["train"].group_id.to_numpy(), parts["test"].group_id.to_numpy(), len(names),
                          **kwargs)
    return out


def _mean_std(values) -> dict:
    v = np.asarray(values, dtype=float)
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else None, "values": v.tolist()}


def trained_readouts(classes: dict[str, list[str]], results_dir: Path | None = None) -> dict:
    """Test metrics of the label-trained models on the same classes, averaged over seeds: heads on frozen
    features (heads_*.json) and fine-tuned models (finetune_*.json), grouped by run name without the seed
    (std: sample std over seeds). Runs over other classes, e.g. the midterm's era task, and runs trained and
    tested on edited photos (an input_condition such as garment_only) are skipped."""
    results_dir = results_dir or paths.RESULTS_DIR / "fashiongen"
    groups: dict[str, list[tuple[str, dict]]] = {}
    for pattern in ("heads_*.json", "finetune_*.json"):
        for f in sorted(results_dir.glob(pattern)):
            r = json.loads(f.read_text())
            if (r.get("config") or {}).get("input_condition"):
                continue
            if "test" in r and all(r.get("classes", {}).get(t) == names for t, names in classes.items()):
                groups.setdefault(re.sub(r"_seed\d+", "", f.stem), []).append((f.stem, r))
    out = {}
    for key, runs in groups.items():
        cfg = runs[0][1]["config"]
        entry = {"runs": [name for name, _ in runs], "backbone": cfg["backbone"],
                 "frozen_backbone": bool(cfg.get("frozen_backbone", False)),
                 "uses_category": bool(runs[0][1].get("inputs"))}
        for t, names in classes.items():
            tests = [r["test"][t] for _, r in runs]
            entry[t] = {m: _mean_std([x[m] for x in tests]) for m in SUMMARY_METRICS if all(m in x for x in tests)}
            recalls = [per_class(x["confusion"], names) for x in tests]
            entry[t]["recall"] = {n: float(np.mean([r[n]["recall"] for r in recalls])) for n in names}
            if t == "season":
                parts = [season_breakdown(x["confusion"], names) for x in tests]
                entry[t]["season_breakdown"] = {k: float(np.mean([p[k] for p in parts])) for k in parts[0]}
        out[key] = entry
    return out
