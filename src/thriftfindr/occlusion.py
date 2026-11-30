"""Does the model look at the garment? Occlusion conditions from a clothes parser, their evaluation, and the
breakdown of the test photos by pose.

Every Fashion-Gen photo shows the garment worn by a fashion model in a white studio. The suffix of the image id
is the pose: 1 a front crop, 2 a side crop, 3 a back crop. The last photo of a product with four or more photos
is a full-body outfit shot, reused for every product of the look, in which the catalogued garment can be covered
by another one; on products with five or six photos the poses between 3 and the last are extra crops or face
close-ups (VIEWS; checked by eye on 40 test products with five or six photos). A thrift-store photo has no model,
hair or styling, so whatever a model reads from those will not transfer.

Parsing: scripts/parse_garments.py runs the public SegFormer-B2 clothes parser (PARSER_ID at PARSER_REVISION,
18 LABELS) on the test photos and stores one uint8 label map per image at the photo's native size (256 x 256:
the logits are upsampled bilinearly, then argmax) in a compressed npz keyed by image id (ParsingStore).

Conditions (CONDITIONS) are applied at 256 px, before the usual eval transform, by apply_condition. Removed pixels
are replaced by the photo's own studio background colour, the median colour of its background pixels
(FALLBACK_FILL when fewer than 1% of the pixels are background):

    clean          the photo as it is
    no_head        hat, hair, sunglasses and face removed
    no_shoes_legs  shoes and bare legs removed (the frozen model's Grad-CAM maps often sit on shoes)
    garment_only   everything but the target garment removed: the garment alone on a blank studio
                   background, the closest this data gets to a photo of a garment on a hanger
    no_garment     the target garment removed, everything else kept. A control: brand accuracy well above
                   the no-image floor without the garment comes from the styling, the fashion model or the
                   shoot, not from the garment

The target garment is every label the item's category can be parsed as (TARGET_LABELS). The parser names garment
types, not garments, and it is not consistent between them on this data:
  - upper garments (tops, sweaters, shirts, jackets & coats, suits & blazers): upper-clothes, plus dress (long
    tops and coats can come out as dress), scarf (scarf collars, hoods, draped necklines; three products have a
    built-in scarf) and belt (belted coats; 20 products are named "belted ...");
  - lower garments (pants, jeans, shorts, skirts): pants and skirt together (the parser calls the same culottes
    pants in the front crop and skirt in the side crop), plus dress and belt;
  - dresses and jumpsuits: dress plus upper-clothes, skirt and pants (a dress is often split into a top and a
    skirt, and there is no jumpsuit label), belt and scarf.
Ambiguous labels go to the target because a piece of the garment left behind in no_garment would be read as
styling, the one error that control must not make; they cover little area (label_stats). In an outfit shot a
garment of the same type worn over or under the catalogued one (a jacket over the top) is part of the target
too: garment_only keeps it and no_garment removes it.

Removed regions are dilated by DILATE_PX pixels (a disk), so no outline of them stays behind, but never into the
target garment when the condition keeps it. garment_only removes the exact complement of the target: dilating
would shave the garment's edge, and what it would remove around the garment is mostly white background anyway.
Everything is deterministic: the same photo and label map always give the same image.

Evaluation (run): each checkpoint is scored under every condition on the test split, with the category input as
in training: brand / season accuracy with a 95% bootstrap interval that resamples whole groups (group_id: all
photos of a product, merged with products that share a near-duplicate photo, such as the outfit shot of a look;
stricter than resampling product_id alone), the change from the clean photo with a paired interval, price MdAPE
and the share within 25%, overall and per pose (1, 2, 3, 4+: EVAL_POSES), view and garment group.
Results are saved after every (run, condition) with the per-image predictions, the checkpoint's identity (path,
size, mtime, SHA-1) and the parsing's content digest, so an interrupted evaluation resumes and results of other
weights or other masks are never merged. pose_analysis gives the per-pose breakdown from exported scores alone.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from thriftfindr import evaluation, paths

PARSER_ID = "mattmdjaga/segformer_b2_clothes"
PARSER_REVISION = "584abc1e1d260e23c0fc627c5217a09b2b461046"  # the commit the report's label maps come from
LABELS = ("Background", "Hat", "Hair", "Sunglasses", "Upper-clothes", "Skirt", "Pants", "Dress", "Belt", "Left-shoe",
          "Right-shoe", "Face", "Left-leg", "Right-leg", "Left-arm", "Right-arm", "Bag", "Scarf")
(BACKGROUND, HAT, HAIR, SUNGLASSES, UPPER, SKIRT, PANTS, DRESS, BELT, LEFT_SHOE, RIGHT_SHOE, FACE, LEFT_LEG,
 RIGHT_LEG, LEFT_ARM, RIGHT_ARM, BAG, SCARF) = range(len(LABELS))

HEAD = (HAT, HAIR, SUNGLASSES, FACE)
SHOES_LEGS = (LEFT_SHOE, RIGHT_SHOE, LEFT_LEG, RIGHT_LEG)
CATEGORY_GROUPS = {
    "upper": ("TOPS", "SWEATERS", "SHIRTS", "JACKETS & COATS", "SUITS & BLAZERS"),
    "lower": ("PANTS", "JEANS", "SHORTS", "SKIRTS"),
    "one_piece": ("DRESSES", "JUMPSUITS"),
}
GROUP_OF = {c: g for g, cats in CATEGORY_GROUPS.items() for c in cats}
TARGET_LABELS = {
    "upper": (UPPER, DRESS, BELT, SCARF),
    "lower": (SKIRT, PANTS, DRESS, BELT),
    "one_piece": (UPPER, SKIRT, PANTS, DRESS, BELT, SCARF),
}
CONDITIONS = ("clean", "no_head", "no_shoes_legs", "garment_only", "no_garment")
CONDITION_NAMES = {"clean": "Clean photo", "no_head": "No head", "no_shoes_legs": "No shoes / legs",
                   "garment_only": "Garment only", "no_garment": "No garment"}
DILATE_PX = 3
FALLBACK_FILL = (245, 245, 245)  # light grey, if a photo has too little background to take its colour from
MIN_BACKGROUND_SHARE = 0.01

POSES = ("1", "2", "3", "4", "5+")  # pose_analysis: poses 5 and 6 pooled
EVAL_POSES = ("1", "2", "3", "4+")  # the occlusion evaluation: poses 4-6 pooled (mostly outfit shots)
VIEWS = ("front", "side", "back", "outfit", "extra")
VIEW_NAMES = {"front": "front crop (pose 1)", "side": "side crop (pose 2)", "back": "back crop (pose 3)",
              "outfit": "full-body outfit shot (last photo of a product with >= 4)",
              "extra": "extra crop or close-up (poses between 3 and the last)"}

# The report's models, in plotting order (at most three: the validated palette has three colours).
RUN_LABELS = {"heads_clip_vitb16": "Frozen + category",  # all CLIP ViT-B/16
              "clip_vitb16_strong_category": "Fine-tuned + category",
              "clip_vitb16_strong_noinputs_category": "Fine-tuned, image only"}
MAIN_RUN = "clip_vitb16_strong_category"
META_KEY = "__meta__"


# ---- poses ----------------------------------------------------------------------------------------------------


def pose_of(image_id: str) -> int:
    """The pose number: the suffix of a Fashion-Gen image id ("87532_4" -> 4)."""
    m = re.fullmatch(r".+_(\d+)", str(image_id))
    if m is None:
        raise ValueError(f"image id {image_id!r} has no _<pose> suffix")
    return int(m.group(1))


def pose_bucket(pose: int, top: int = 5) -> str:
    """The pose as a string, with every pose from `top` on pooled: top=5 gives "1" .. "4", "5+" (POSES), top=4
    gives "1" .. "3", "4+" (EVAL_POSES)."""
    return f"{top}+" if pose >= top else str(pose)


def views(df: pd.DataFrame) -> pd.Series:
    """The view of every row (VIEWS): poses 1-3 are the front / side / back crops; among poses 4 and up, the
    product's last photo is the outfit shot and the others are extra crops. Pass the full manifest (or whole
    products): the last pose is taken over the rows given."""
    pose = df.image_id.map(pose_of)
    product = df["product_id"] if "product_id" in df else df.group_id
    last = pose.groupby(product).transform("max")
    out = np.where(pose == 1, "front", np.where(pose == 2, "side", np.where(pose == 3, "back",
                                                                            np.where(pose == last, "outfit", "extra"))))
    return pd.Series(out, index=df.index, name="view")


def breakdown_keys(rows: pd.DataFrame, full: pd.DataFrame | None = None, top_pose: int = 4) -> dict[str, np.ndarray]:
    """Per row its pose bucket (pose_bucket with `top_pose`), view (computed on `full`, default rows) and garment
    group (CATEGORY_GROUPS)."""
    full = rows if full is None else full
    view = views(full).set_axis(full.image_id.to_numpy()).reindex(rows.image_id.to_numpy())
    if view.isna().any():
        raise KeyError(f"{int(view.isna().sum())} rows are not in the manifest given as `full`")
    out = {"pose": np.array([pose_bucket(pose_of(i), top_pose) for i in rows.image_id], dtype=object).astype(str),
           "view": view.to_numpy(dtype=str)}
    if "category" in rows:
        out["group"] = np.array([GROUP_OF.get(c, "other") for c in rows.category])
    return out


# ---- masks and conditions -------------------------------------------------------------------------------------


def target_labels(category: str) -> tuple[int, ...]:
    """Parser labels of the target garment for an item of this category (TARGET_LABELS)."""
    if category not in GROUP_OF:
        raise ValueError(f"no target garment defined for category {category!r}; add it to CATEGORY_GROUPS")
    return TARGET_LABELS[GROUP_OF[category]]


def disk(radius: int) -> np.ndarray:
    yy, xx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    return xx ** 2 + yy ** 2 <= radius ** 2


def dilate(mask: np.ndarray, radius: int = DILATE_PX) -> np.ndarray:
    """Binary dilation by a disk of `radius` pixels (0: unchanged)."""
    from scipy.ndimage import binary_dilation

    mask = np.asarray(mask, dtype=bool)
    if radius <= 0 or not mask.any():
        return mask.copy()
    return binary_dilation(mask, structure=disk(radius))


def condition_mask(labels: np.ndarray, condition: str, category: str, dilate_px: int = DILATE_PX) -> np.ndarray:
    """Boolean mask of the pixels `condition` replaces in a photo with this label map (see the module docstring)."""
    labels = np.asarray(labels)
    if condition == "clean":
        return np.zeros(labels.shape, dtype=bool)
    target = np.isin(labels, target_labels(category))
    if condition == "garment_only":
        return ~target
    if condition == "no_garment":
        return dilate(target, dilate_px)
    parts = {"no_head": HEAD, "no_shoes_legs": SHOES_LEGS}.get(condition)
    if parts is None:
        raise ValueError(f"unknown condition {condition!r}; choose from {CONDITIONS}")
    return dilate(np.isin(labels, parts), dilate_px) & ~target


def fill_colour(image: np.ndarray, labels: np.ndarray) -> tuple[int, int, int]:
    """The photo's studio background colour: the per-channel median of its background pixels, or FALLBACK_FILL if
    fewer than MIN_BACKGROUND_SHARE of the pixels are background."""
    bg = np.asarray(labels) == BACKGROUND
    if bg.mean() < MIN_BACKGROUND_SHARE:
        return FALLBACK_FILL
    return tuple(int(v) for v in np.round(np.median(np.asarray(image)[bg], axis=0)))


def fit_labels(labels: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """The label map at an image's (width, height), by nearest-neighbour resizing if it differs."""
    labels = np.asarray(labels, dtype=np.uint8)
    if labels.shape[::-1] == tuple(size):
        return labels
    return np.asarray(Image.fromarray(labels).resize(tuple(size), Image.NEAREST))


def apply_condition(image, labels: np.ndarray, condition: str, category: str,
                    dilate_px: int = DILATE_PX) -> tuple[Image.Image, float]:
    """The photo under `condition` (an RGB PIL image) and the share of its pixels that were replaced."""
    img = np.asarray(image.convert("RGB") if isinstance(image, Image.Image) else image, dtype=np.uint8)
    labels = fit_labels(labels, (img.shape[1], img.shape[0]))
    mask = condition_mask(labels, condition, category, dilate_px)
    out = img.copy()
    if mask.any():
        out[mask] = fill_colour(img, labels)
    return Image.fromarray(out), float(mask.mean())


def condition_spec(dilate_px: int = DILATE_PX) -> dict:
    """Everything that defines the conditions; results computed under another spec are never merged."""
    names = lambda ids: [LABELS[i] for i in ids]  # noqa: E731
    return {"conditions": list(CONDITIONS), "head": names(HEAD), "shoes_legs": names(SHOES_LEGS),
            "category_groups": {g: list(c) for g, c in CATEGORY_GROUPS.items()},
            "target_labels": {g: names(t) for g, t in TARGET_LABELS.items()}, "dilate_px": dilate_px,
            "fill": f"median colour of the photo's background pixels; {list(FALLBACK_FILL)} if under "
                    f"{MIN_BACKGROUND_SHARE:.0%} of the pixels are background",
            "resolution": "conditions at the photo's 256 px, before the eval transform"}


# ---- label maps on disk ---------------------------------------------------------------------------------------


def parsing_path(dataset: str, split: str) -> Path:
    return paths.OUTPUTS_DIR / "masks" / dataset / f"{split}_parsing.npz"


def partial_path(path: Path) -> Path:
    """Where scripts/parse_garments.py keeps the maps of an unfinished run (the final file marks it done)."""
    path = Path(path)
    return path.with_name(path.name.removesuffix(".npz") + ".partial.npz")


def parser_meta(dataset: str) -> dict:
    """What a label-map file must agree on to be extended or merged."""
    return {"model_id": PARSER_ID, "revision": PARSER_REVISION, "labels": list(LABELS), "dataset": dataset}


def compatible(meta: dict, expected: dict) -> bool:
    return all(meta.get(k) == v for k, v in expected.items())


def content_digest(maps) -> str:
    """SHA-1 over the image ids and label maps in id order (unlike the file's, independent of zip timestamps).
    `maps` is any mapping from image id to label map; it is read one map at a time."""
    h = hashlib.sha1()
    for image_id in sorted(maps.keys()):
        a = np.ascontiguousarray(maps[image_id], dtype=np.uint8)
        h.update(f"{image_id}:{a.shape}".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def save_parsing(path: Path, maps: dict[str, np.ndarray], meta: dict) -> Path:
    """Write the label maps (uint8, keyed by image id) and their metadata to a compressed npz, atomically."""
    path = Path(path)
    if META_KEY in maps:
        raise ValueError(f"{META_KEY} is reserved")
    meta = {**meta, "n_images": len(maps), "content_sha1": content_digest(maps)}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name.removesuffix(".npz") + ".tmp.npz")  # savez only keeps names ending in .npz
    np.savez_compressed(tmp, **{META_KEY: np.array(json.dumps(meta))},
                        **{k: np.asarray(v, dtype=np.uint8) for k, v in maps.items()})
    os.replace(tmp, path)
    return path


def read_meta(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        return json.loads(str(data[META_KEY]))


def load_parsing(path: Path) -> tuple[dict, dict[str, np.ndarray]]:
    """(meta, {image_id: label map}) of a whole file."""
    with np.load(path, allow_pickle=False) as data:
        return (json.loads(str(data[META_KEY])),
                {k: data[k] for k in data.files if k != META_KEY})


class ParsingStore:
    """Read-only, lazy access to a label-map file by image id. The file is opened on first use, in each process
    that uses it (DataLoader workers get a closed copy), so a store costs no memory until it is read."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._data = None
        self._digest = None

    def __getstate__(self):
        return {"path": self.path, "_data": None, "_digest": self._digest}

    def _open(self):
        if self._data is None:
            self._data = np.load(self.path, allow_pickle=False)
        return self._data

    def ids(self) -> set[str]:
        return set(self._open().files) - {META_KEY}

    def keys(self) -> set[str]:
        return self.ids()

    def meta(self) -> dict:
        return json.loads(str(self._open()[META_KEY]))

    def __getitem__(self, image_id: str) -> np.ndarray:
        return self._open()[str(image_id)]

    def __contains__(self, image_id: str) -> bool:
        return str(image_id) in self._open().files

    def close(self) -> None:
        if self._data is not None:
            self._data.close()
            self._data = None

    def digest(self) -> str:
        """content_digest of every map in the file (decompressed one at a time; computed once per store)."""
        if self._digest is None:
            self._digest = content_digest(self)
        return self._digest


# ---- parser ---------------------------------------------------------------------------------------------------


def load_parser(device):
    """The SegFormer clothes parser and its image processor, at the pinned revision (offline once cached)."""
    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

    processor = SegformerImageProcessor.from_pretrained(PARSER_ID, revision=PARSER_REVISION)
    model = SegformerForSemanticSegmentation.from_pretrained(PARSER_ID, revision=PARSER_REVISION)
    return model.to(device).eval(), processor


def parse_images(model, processor, images: list[Image.Image], device) -> list[np.ndarray]:
    """uint8 label map of each image at its own size: the processor's input (512 px), logits upsampled bilinearly
    to the image size, argmax (as on the model card)."""
    import torch
    from torch.nn import functional as F

    with torch.inference_mode():
        x = processor(images=images, return_tensors="pt")["pixel_values"].to(device)
        logits = model(pixel_values=x).logits
        out = []
        for img, lg in zip(images, logits):
            up = F.interpolate(lg[None].float(), size=(img.height, img.width), mode="bilinear", align_corners=False)
            out.append(up.argmax(1)[0].to(torch.uint8).cpu().numpy())
    return out


# ---- evaluation -----------------------------------------------------------------------------------------------


def subset(df: pd.DataFrame, split: str = "test", limit: int | None = None, seed: int = 0) -> pd.DataFrame:
    """Rows of a split: all of them, or a fixed random `limit` of them in manifest order (the manifest is sorted by
    product, so its first rows would all be one brand); for the test split the same rows as
    robustness.eval_subset."""
    part = df[df.split == split].reset_index(drop=True)
    if limit is None or limit >= len(part):
        return part
    keep = np.sort(np.random.default_rng(seed).permutation(len(part))[:limit])
    return part.iloc[keep].reset_index(drop=True)


class ConditionFn:
    """Per-image hook for data.dataset.ManifestDataset(image_fn=...): the photo under `condition`, from the label
    maps of one split, e.g. to train on garment-only photos. Picklable: each DataLoader worker opens the label
    maps lazily (ParsingStore)."""

    def __init__(self, condition: str, parsing: Path, categories: dict[str, str], dilate_px: int = DILATE_PX):
        if condition not in CONDITIONS or condition == "clean":
            raise ValueError(f"unknown condition {condition!r}; choose from {CONDITIONS[1:]}")
        if not Path(parsing).exists():
            raise FileNotFoundError(f"{parsing}: run scripts/parse_garments.py for this split first")
        self.condition, self.store, self.dilate_px = condition, ParsingStore(parsing), dilate_px
        self.categories = dict(categories)

    def __call__(self, image_id: str, image: Image.Image) -> Image.Image:
        return apply_condition(image, self.store[image_id], self.condition, self.categories[image_id],
                               self.dilate_px)[0]


class RandomConditionFn:
    """Per-image training augmentation for ManifestDataset(image_fn=...): with the given probabilities the photo
    is shown under one occlusion condition (e.g. {"garment_only": 0.3, "no_head": 0.2}), else as it is. Draws
    from Python's random module, which data.transforms.seed_worker seeds per DataLoader worker."""

    def __init__(self, probs: dict[str, float], parsing: Path, categories: dict[str, str], dilate_px: int = DILATE_PX):
        self.probs = {c: float(p) for c, p in probs.items() if p}
        for c in self.probs:
            if c not in CONDITIONS or c == "clean":
                raise ValueError(f"unknown condition {c!r}; choose from {CONDITIONS[1:]}")
        if not 0 <= sum(self.probs.values()) <= 1:
            raise ValueError(f"probabilities {self.probs} must sum to at most 1")
        if not Path(parsing).exists():
            raise FileNotFoundError(f"{parsing}: run scripts/parse_garments.py for this split first")
        self.store, self.dilate_px, self.categories = ParsingStore(parsing), dilate_px, dict(categories)

    def __call__(self, image_id: str, image: Image.Image) -> Image.Image:
        import random

        u, acc = random.random(), 0.0
        for condition, p in self.probs.items():
            acc += p
            if u < acc:
                return apply_condition(image, self.store[image_id], condition, self.categories[image_id],
                                       self.dilate_px)[0]
        return image


class ConditionDataset:
    """Photos under one condition, as the model sees them: yields (eval-transformed image, {column: class index}),
    like data.dataset.ManifestDataset (DataLoader only needs __len__ and __getitem__)."""

    def __init__(self, rows: pd.DataFrame, root: Path, transform, columns: dict[str, list[str]], condition: str,
                 parsing: Path | None, dilate_px: int = DILATE_PX):
        if condition not in CONDITIONS:
            raise ValueError(f"unknown condition {condition!r}; choose from {CONDITIONS}")
        if condition != "clean" and parsing is None:
            raise ValueError(f"{condition} needs label maps")
        self.paths = [Path(root) / p for p in rows.path]
        self.ids = list(rows.image_id)
        self.categories = list(rows.category) if "category" in rows else [None] * len(rows)
        self.targets = {c: rows[c].map({v: i for i, v in enumerate(names)}).to_numpy() for c, names in columns.items()}
        for c, y in self.targets.items():
            if pd.isna(y).any():
                raise ValueError(f"{int(pd.isna(y).sum())} {c} values are not among the model's classes")
        self.transform, self.condition, self.dilate_px = transform, condition, dilate_px
        self.store = None if parsing is None else ParsingStore(parsing)

    def __len__(self) -> int:
        return len(self.paths)

    def image(self, i: int) -> Image.Image:
        img = Image.open(self.paths[i]).convert("RGB")
        if self.condition == "clean":
            return img
        return apply_condition(img, self.store[self.ids[i]], self.condition, self.categories[i], self.dilate_px)[0]

    def __getitem__(self, i: int):
        return self.transform(self.image(i)), {c: int(y[i]) for c, y in self.targets.items()}


_SHA1_CACHE: dict[tuple, str] = {}


def file_identity(path: Path) -> dict:
    """Path (relative to the repository when inside it), size, mtime and SHA-1 of a file (hashed once per file
    version and process)."""
    path = Path(path)
    st = path.stat()
    key = (str(path.resolve()), st.st_size, st.st_mtime_ns)
    if key not in _SHA1_CACHE:
        h = hashlib.sha1()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        _SHA1_CACHE[key] = h.hexdigest()
    try:
        shown = str(path.resolve().relative_to(paths.REPO_ROOT))
    except ValueError:
        shown = str(path.resolve())
    return {"path": shown, "size": st.st_size, "mtime": st.st_mtime, "sha1": _SHA1_CACHE[key]}


def predict_condition(model, ckpt: dict, rows: pd.DataFrame, dataset: str, condition: str, parsing: Path | None,
                      device, batch_size: int = 64, num_workers: int = 4) -> dict[str, list]:
    """Per-image predictions under one condition: {task}_pred class indices, {column}_pred regression values."""
    from torch.utils.data import DataLoader

    from thriftfindr.data.transforms import eval_transform
    from thriftfindr.finetune import predict
    from thriftfindr.models.backbones import BACKBONES

    columns = {**ckpt["classes"], **ckpt.get("inputs", {})}  # the loader also yields the model's inputs
    ds = ConditionDataset(rows, paths.dataset_dir(dataset), eval_transform(BACKBONES[ckpt["config"]["backbone"]]),
                          columns, condition, parsing)
    scores = predict(model, DataLoader(ds, batch_size=batch_size, num_workers=num_workers), device,
                     ckpt.get("regress", {}))
    out = {f"{t}_pred": scores[t].argmax(1).astype(int).tolist() for t in ckpt["classes"]}
    out.update({f"{t}_pred": np.round(scores[t].astype(float), 2).tolist() for t in ckpt.get("regress", {})})
    return out


def _price_summary(true: np.ndarray, pred: np.ndarray) -> dict:
    """MdAPE (%) and share within 25% over rows with a positive true price (evaluation.price_metrics' definitions)."""
    ok = np.isfinite(true) & (true > 0)
    if not ok.any():
        return {"price_mdape_pct": None, "price_within_25pct": None}
    ape = np.abs(pred[ok] - true[ok]) / true[ok]
    return {"price_mdape_pct": float(100 * np.median(ape)), "price_within_25pct": float((ape <= 0.25).mean())}


def subset_metrics(correct: dict[str, np.ndarray], groups: np.ndarray, price_true=None, price_pred=None,
                   clean: dict[str, np.ndarray] | None = None, n_boot: int = 2000) -> dict:
    """Accuracy per class task with a group-bootstrap 95% interval; with `clean` (per-image correctness on the
    clean photos) also the change from clean and its paired interval (same groups resampled); price MdAPE."""
    groups = np.asarray(groups)
    out = {"n": int(len(groups)), "n_groups": int(len(np.unique(groups)))}
    for t, c in correct.items():
        c = np.asarray(c, dtype=float)
        out[f"{t}_accuracy"] = float(c.mean()) if len(c) else None
        out[f"{t}_ci95"] = evaluation.group_bootstrap_ci(c, groups, n_boot) if len(c) else None
        if clean is not None:
            d = c - np.asarray(clean[t], dtype=float)
            out[f"{t}_change"] = float(d.mean()) if len(d) else None
            out[f"{t}_change_ci95"] = evaluation.group_bootstrap_ci(d, groups, n_boot) if len(d) else None
    if price_true is not None:
        out.update(_price_summary(np.asarray(price_true, dtype=float), np.asarray(price_pred, dtype=float)))
    return out


def breakdown(correct: dict[str, np.ndarray], groups: np.ndarray, keys: dict[str, np.ndarray], price_true=None,
              price_pred=None, clean=None, n_boot: int = 2000) -> dict:
    """subset_metrics overall ("all") and for every value of every breakdown key (pose, view, group)."""
    def sub(m):
        return subset_metrics({t: c[m] for t, c in correct.items()}, groups[m],
                              None if price_true is None else price_true[m],
                              None if price_pred is None else price_pred[m],
                              None if clean is None else {t: c[m] for t, c in clean.items()}, n_boot)

    groups = np.asarray(groups)
    out = {"all": sub(np.ones(len(groups), dtype=bool))}
    for name, values in keys.items():
        out[name] = {v: sub(values == v) for v in ordered_values(name, values)}
    return out


KEY_ORDER = {"pose": ("1", "2", "3", "4", "4+", "5+"), "view": VIEWS, "group": (*CATEGORY_GROUPS, "other")}


def ordered_values(name: str, values) -> list[str]:
    """The values of a breakdown key that occur, in KEY_ORDER (unknown ones sorted, after)."""
    present = set(np.asarray(values).tolist())
    known = KEY_ORDER.get(name, ())
    return [v for v in known if v in present] + sorted(present - set(known))


def run_metrics(entry: dict, rows: pd.DataFrame, keys: dict[str, np.ndarray], n_boot: int = 2000) -> dict:
    """breakdown() of every evaluated condition of a run, from its saved per-image predictions."""
    correct_of = {}
    for cond, saved in entry["conditions"].items():
        p = saved["predictions"]
        correct_of[cond] = {t: np.asarray(p[f"{t}_pred"]) == rows[t].map({c: i for i, c in enumerate(n)}).to_numpy()
                            for t, n in entry["classes"].items()}
    price_true = pd.to_numeric(rows["price"], errors="coerce").to_numpy(dtype=float) if "price" in rows else None
    out = {}
    for cond, saved in entry["conditions"].items():
        p = saved["predictions"]
        price_pred = np.asarray(p["price_pred"], dtype=float) if "price_pred" in p and price_true is not None else None
        clean = correct_of.get("clean") if cond != "clean" else None
        out[cond] = breakdown(correct_of[cond], rows.group_id.to_numpy(), keys,
                              price_true if price_pred is not None else None, price_pred, clean, n_boot)
    return out


def mask_statistics(rows: pd.DataFrame, store: ParsingStore, keys: dict[str, np.ndarray], conditions=CONDITIONS,
                    dilate_px: int = DILATE_PX) -> dict:
    """Model-independent: per condition the mean share of pixels replaced (of the image and of the non-background
    'person' pixels) and the share of images left unchanged; the target garment's share of the image; and per
    category / view the mean share of each parser label and how often it is present (>= 0.1% of the pixels)."""
    n = len(rows)
    removed = {c: np.zeros(n) for c in conditions}
    removed_person = {c: np.full(n, np.nan) for c in conditions}
    target, target_person = np.zeros(n), np.full(n, np.nan)
    hist = np.zeros((n, len(LABELS)))
    for k, (image_id, category) in enumerate(zip(rows.image_id, rows.category)):
        labels = store[image_id]
        person = labels != BACKGROUND
        hist[k] = np.bincount(labels.ravel(), minlength=len(LABELS))[:len(LABELS)] / labels.size
        t = np.isin(labels, target_labels(category))
        target[k] = t.mean()
        if person.any():
            target_person[k] = (t & person).sum() / person.sum()
        for c in conditions:
            m = condition_mask(labels, c, category, dilate_px)
            removed[c][k] = m.mean()
            if person.any():
                removed_person[c][k] = (m & person).sum() / person.sum()

    def pct(v, m):
        v = v[m]
        return None if not np.isfinite(v).any() else float(100 * np.nanmean(v))

    def by_key(fn):
        out = {"all": fn(np.ones(n, dtype=bool))}
        for name, values in keys.items():
            out[name] = {v: fn(values == v) for v in ordered_values(name, values)}
        return out

    def label_shares(m):
        return {"pixels_pct": {LABELS[i]: float(100 * hist[m, i].mean()) for i in range(len(LABELS))},
                "present_pct": {LABELS[i]: float(100 * (hist[m, i] >= 0.001).mean()) for i in range(len(LABELS))},
                "n": int(m.sum())}

    cats = rows.category.to_numpy()
    return {
        "conditions": {c: by_key(lambda m, c=c: {"removed_pct": pct(removed[c], m),
                                                 "removed_person_pct": pct(removed_person[c], m),
                                                 "unchanged_pct": pct((removed[c] == 0).astype(float), m),
                                                 "n": int(m.sum())}) for c in conditions},
        "target": by_key(lambda m: {"target_pct": pct(target, m), "target_person_pct": pct(target_person, m),
                                    "no_target_pct": pct((target == 0).astype(float), m), "n": int(m.sum())}),
        "labels": {"all": label_shares(np.ones(n, dtype=bool)),
                   "category": {c: label_shares(cats == c) for c in sorted(set(cats))},
                   **{name: {v: label_shares(values == v) for v in ordered_values(name, values)}
                      for name, values in keys.items() if name == "view"}},
    }


def ids_sha1(rows: pd.DataFrame) -> str:
    """Identity of an evaluated subset: SHA-1 of its image ids in order."""
    return hashlib.sha1("\n".join(rows.image_id).encode()).hexdigest()


def results_header(df: pd.DataFrame, rows: pd.DataFrame, dataset: str, parsing: Path, store: ParsingStore,
                   fingerprint: str) -> dict:
    """What saved results must agree on to be extended: manifest, test images, label maps and condition spec."""
    meta = store.meta()
    return {"dataset": dataset, "manifest_fingerprint": fingerprint, "n_test": int(len(rows)),
            "full_test": bool(len(rows) == int((df.split == "test").sum())),
            "image_ids_sha1": ids_sha1(rows),
            "parsing": {"path": file_identity(parsing)["path"], "model_id": meta.get("model_id"),
                        "revision": meta.get("revision"), "content_sha1": store.digest()},
            "spec": condition_spec()}


HEADER_KEYS = ("dataset", "manifest_fingerprint", "n_test", "image_ids_sha1", "spec")


def same_header(saved: dict, header: dict) -> bool:
    return (all(saved.get(k) == header[k] for k in HEADER_KEYS)
            and saved.get("parsing", {}).get("content_sha1") == header["parsing"]["content_sha1"])


def load_results(path: Path, header: dict, overwrite: bool = False) -> dict:
    """Saved results to extend, or a fresh file. Results for another manifest, test subset, label-map file or
    condition definition cannot be merged: that is an error unless overwrite (then they are dropped)."""
    fresh = {**header, "runs": {}}
    path = Path(path)
    if not path.exists():
        return fresh
    saved = json.loads(path.read_text())
    if same_header(saved, header):
        return {**saved, **{k: header[k] for k in ("parsing", "full_test")}}
    if overwrite:
        return fresh
    diff = [k for k in HEADER_KEYS if saved.get(k) != header[k]]
    if saved.get("parsing", {}).get("content_sha1") != header["parsing"]["content_sha1"]:
        diff.append("parsing (label maps)")
    raise ValueError(f"{path} holds results that differ in {', '.join(diff)}; pass overwrite (--overwrite) to replace "
                     "them, or write elsewhere (--out)")


def dumps(obj, indent: int = 2, level: int = 0) -> str:
    """JSON with nested objects indented but lists of numbers on one line (per-image predictions stay compact)."""
    pad, inner = " " * (indent * level), " " * (indent * (level + 1))
    if isinstance(obj, dict) and obj:
        items = [f"{inner}{json.dumps(str(k))}: {dumps(v, indent, level + 1)}" for k, v in obj.items()]
        return "{\n" + ",\n".join(items) + "\n" + pad + "}"
    if isinstance(obj, (list, tuple)) and obj and any(isinstance(v, (dict, list, tuple)) for v in obj):
        return "[\n" + ",\n".join(inner + dumps(v, indent, level + 1) for v in obj) + "\n" + pad + "]"
    return json.dumps(obj)


def write_json(path: Path, obj) -> None:
    """Write to a temporary file, then rename, so an interruption never leaves a truncated file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(dumps(obj) + "\n")
    tmp.replace(path)


def exported_agreement(dataset: str, run: str, rows: pd.DataFrame, entry: dict) -> dict | None:
    """Share of test images whose clean brand / season prediction equals the run's exported scores (outputs/scores),
    a check that the right weights were evaluated; None if the run has no export or no clean condition."""
    from thriftfindr import scores

    path = scores.scores_path(dataset, run)
    if not path.exists() or "clean" not in entry["conditions"]:
        return None
    with np.load(path, allow_pickle=False) as data:
        if "test_image_id" not in data.files:
            return None
        pos = pd.Series(np.arange(len(data["test_image_id"])), index=data["test_image_id"].astype(str))
        idx = pos.reindex(rows.image_id.to_numpy())
        if idx.isna().any():
            return None
        idx = idx.to_numpy(dtype=int)
        out = {"n": int(len(idx))}
        for t in entry["classes"]:
            key = f"test_{t}_prob"
            if key in data.files:
                out[f"{t}_agreement"] = float((data[key][idx].argmax(1)
                                               == np.asarray(entry["conditions"]["clean"]["predictions"][f"{t}_pred"])).mean())
    return out


def load_model(checkpoint, device):
    """(model in eval mode on device, checkpoint dict without the weights) of a saved run, by
    finetune.load_checkpoint (a frozen-heads checkpoint gets the pretrained encoder). Tests replace this."""
    from thriftfindr.finetune import load_checkpoint

    model, ckpt = load_checkpoint(checkpoint, device)
    ckpt.pop("state_dict", None)  # the weights are in the model; the CPU copy would only cost memory
    return model, ckpt


def run(checkpoints, out_path: Path, parsing: Path, dataset: str = "fashiongen", limit: int | None = None,
        overwrite: bool = False, conditions=CONDITIONS, batch_size: int = 64, num_workers: int = 4,
        n_boot: int = 2000, log=print) -> dict:
    """Evaluate every checkpoint (run name = file stem) under every condition and merge into out_path, saving after
    every (run, condition), so an interrupted evaluation resumes with the next condition. A run saved from a
    checkpoint file with another SHA-1 is an error unless overwrite (then it is recomputed); results for another
    manifest, test subset, label-map content or condition definition are never merged (load_results)."""
    import gc

    import torch

    from thriftfindr.data import manifest, registry
    from thriftfindr.models.backbones import default_device

    names = [Path(c).stem for c in checkpoints]
    if len(set(names)) < len(names):
        raise ValueError(f"two checkpoints share a run name (file stem): {names}")
    unknown = [c for c in conditions if c not in CONDITIONS]
    if unknown:
        raise ValueError(f"unknown conditions {unknown}; choose from {CONDITIONS}")
    spec = registry.get(dataset)
    df = manifest.load(dataset)
    rows = subset(df, "test", limit)
    store = ParsingStore(parsing)
    missing = sorted(set(rows.image_id) - store.ids())
    if missing:
        raise ValueError(f"{len(missing)} of the {len(rows)} test images have no label map in {parsing} "
                         f"(e.g. {missing[:3]}); run scripts/parse_garments.py first")
    fingerprint = manifest.fingerprint(df, (*spec.tasks, *spec.inputs, *spec.regress))
    results = load_results(out_path, results_header(df, rows, dataset, parsing, store, fingerprint), overwrite)
    keys = breakdown_keys(rows, df)
    results["n_images"] = {name: {v: int((values == v).sum()) for v in ordered_values(name, values)}
                           for name, values in keys.items()}
    if set(CONDITIONS) - set(results.get("mask_stats", {}).get("conditions", {})):
        log(f"mask statistics of {len(rows)} label maps")
        results["mask_stats"] = mask_statistics(rows, store, keys, CONDITIONS)
    write_json(out_path, results)
    store.close()

    for checkpoint, name in zip(checkpoints, names):
        ident = file_identity(checkpoint)
        entry = results["runs"].get(name)
        if entry is not None and entry["checkpoint"]["sha1"] != ident["sha1"]:
            if not overwrite:
                raise ValueError(f"{out_path} holds {name} results of another checkpoint file (SHA-1 "
                                 f"{entry['checkpoint']['sha1'][:12]}, now {ident['sha1'][:12]}); pass overwrite "
                                 "(--overwrite) to recompute them")
            log(f"{name}: the saved results came from another checkpoint file; recomputing them")
            entry = None
            results["runs"].pop(name, None)
            write_json(out_path, results)
        todo = [c for c in conditions if entry is None or c not in entry["conditions"]]
        if todo:
            device = default_device()
            model, ckpt = load_model(checkpoint, device)
            if ckpt["config"]["dataset"] != dataset:
                raise ValueError(f"{checkpoint} was trained on {ckpt['config']['dataset']!r}, not {dataset!r}")
            if entry is None:
                entry = {"label": RUN_LABELS.get(name, name), "checkpoint": ident, "classes": ckpt["classes"],
                         "inputs": list(ckpt.get("inputs", {})), "regress": list(ckpt.get("regress", {})),
                         "conditions": {}}
            for cond in todo:
                log(f"{name}: {cond} on {len(rows)} test images")
                entry["conditions"][cond] = {"predictions": predict_condition(
                    model, ckpt, rows, dataset, cond, parsing, device, batch_size, num_workers)}
                entry["checkpoint"] = ident
                for c, m in run_metrics(entry, rows, keys, n_boot).items():
                    entry["conditions"][c]["metrics"] = m
                results["runs"][name] = entry
                write_json(out_path, results)
            del model
            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
        entry["checkpoint"] = ident  # same weights; the path or mtime may have changed
        entry["clean_vs_exported"] = exported_agreement(dataset, name, rows, entry)
        results["runs"][name] = entry
        write_json(out_path, results)
    return results


def completeness(results: dict, expected_runs, identities: dict | None = None, main_run: str = MAIN_RUN) -> list[str]:
    """Why results are not yet the final ones (empty list: complete): they must cover the full test split, include
    main_run, hold every condition of every expected run (the report's runs whose checkpoints exist) and, given
    identities ({run: file_identity of its checkpoint now}), have been computed from those very files."""
    problems = []
    if not results.get("full_test"):
        problems.append(f"only {results.get('n_test')} of the test images were evaluated")
    expected = list(dict.fromkeys(expected_runs))
    if main_run not in expected:
        problems.append(f"{main_run} has no checkpoint yet")
    for run_name in expected:
        entry = results.get("runs", {}).get(run_name)
        done = set(entry["conditions"]) if entry else set()
        missing = [c for c in CONDITIONS if c not in done]
        if missing:
            problems.append(f"{run_name} lacks {', '.join(missing)}")
        now = (identities or {}).get(run_name)
        if entry and now is not None and entry["checkpoint"]["sha1"] != now["sha1"]:
            problems.append(f"{run_name}: the results were computed with another checkpoint file than "
                            f"{now['path']}")
    return problems


def marker_path(out_path: Path) -> Path:
    """The completion marker of a results file: occlusion.json -> occlusion.complete."""
    return Path(out_path).with_suffix(".complete")


def completion_marker(results: dict, out_path: Path) -> dict:
    """What the marker written next to complete results (completeness() == []) certifies."""
    import time

    runs = report_runs(results)
    return {"results": file_identity(out_path), "manifest_fingerprint": results["manifest_fingerprint"],
            "n_test": results["n_test"], "conditions": list(CONDITIONS), "runs": runs,
            "checkpoints": {r: results["runs"][r]["checkpoint"] for r in runs},
            "parsing": results["parsing"], "written": time.strftime("%Y-%m-%d %H:%M:%S")}


# ---- report figure and table ----------------------------------------------------------------------------------


def report_runs(results: dict) -> list[str]:
    """The report's models (RUN_LABELS) that have results, in plotting order."""
    return [r for r in RUN_LABELS if r in results.get("runs", {})]


def run_label(results: dict, run_name: str) -> str:
    """A run's name in figures and tables: RUN_LABELS as it is now, else the label saved with its results."""
    return RUN_LABELS.get(run_name) or results["runs"][run_name].get("label", run_name)


def metric(results: dict, run_name: str, cond: str, key: str, breakdown_name: str | None = None,
           value: str | None = None):
    """One saved number, e.g. metric(r, run, "no_head", "brand_accuracy", "pose", "4"); None if absent."""
    m = results["runs"].get(run_name, {}).get("conditions", {}).get(cond, {}).get("metrics")
    if m is None:
        return None
    m = m["all"] if breakdown_name is None else m.get(breakdown_name, {}).get(value)
    return None if m is None else m.get(key)


def reference_floors(points: dict) -> dict[str, dict[str, float]]:
    """No-image reference per run kind from reference_points.json: the most common brand / season and the median
    price of the item's category for the category models, and overall ones for the image-only model."""
    def get(key, field):
        return points.get(key, {}).get(field)

    cat = {"brand_accuracy": get("brand/majority_given_category", "accuracy"),
           "season_accuracy": get("season/majority_given_category", "accuracy"),
           "price_mdape_pct": get("price/median_by_category", "mdape_pct")}
    img = {"brand_accuracy": get("brand/majority", "accuracy"), "season_accuracy": get("season/majority", "accuracy"),
           "price_mdape_pct": get("price/global_median", "mdape_pct")}
    return {"category": cat, "image_only": img}


def run_floor(results: dict, run_name: str, floors: dict) -> dict:
    return floors["category" if results["runs"][run_name].get("inputs") else "image_only"]


def plot(results: dict, conditions=CONDITIONS, floors: dict | None = None,
         tasks=(("brand", "brand accuracy (%)"), ("season", "season accuracy (%)"))):
    """Dot plot, one panel per task: accuracy under each condition per model, with group-bootstrap 95% intervals;
    floors (reference_floors) adds the no-image level of the category models as a dashed line."""
    from thriftfindr import viz  # sets the Agg backend before pyplot loads

    import matplotlib.pyplot as plt

    runs = report_runs(results)
    if len(runs) > len(viz.SERIES):
        raise ValueError(f"at most {len(viz.SERIES)} series fit the validated palette")
    fig, axes = plt.subplots(len(tasks), 1, figsize=(3.35, 1.55 * len(tasks) + 0.55), sharex=True, squeeze=False)
    x = np.arange(len(conditions))
    width = 0.22
    for ax, (task, ylabel) in zip(axes[:, 0], tasks):
        floor = (floors or {}).get("category", {}).get(f"{task}_accuracy")
        if floor is not None and any(results["runs"][r].get("inputs") for r in runs):
            ax.axhline(100 * floor, color=viz.MUTED, linestyle="--", linewidth=0.8, label="no image (category only)")
        for k, (run_name, color, marker) in enumerate(zip(runs, viz.SERIES, viz.MARKERS)):
            off = (k - (len(runs) - 1) / 2) * width
            ys, lo, hi = [], [], []
            for cond in conditions:
                v = metric(results, run_name, cond, f"{task}_accuracy")
                ci = metric(results, run_name, cond, f"{task}_ci95") or [np.nan, np.nan]
                ys.append(np.nan if v is None else 100 * v)
                lo.append(np.nan if v is None else 100 * (v - ci[0]))
                hi.append(np.nan if v is None else 100 * (ci[1] - v))
            ax.errorbar(x + off, ys, yerr=[lo, hi], fmt=marker, color=color, markersize=3.5, elinewidth=0.9,
                        capsize=1.5, label=run_label(results, run_name))
        ax.set_ylabel(ylabel)
    axes[-1, 0].set_xticks(x, [CONDITION_NAMES[c].replace("Clean photo", "Clean") for c in conditions],
                           rotation=20, ha="right")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.42 / fig.get_figheight()), h_pad=0.5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    order = sorted(range(len(labels)), key=lambda k: labels[k].startswith("no image"))
    fig.legend([handles[k] for k in order], [labels[k] for k in order], loc="upper center", ncol=2,
               bbox_to_anchor=(0.5, 1.0), columnspacing=1.0, handletextpad=0.4)
    return fig


def _fmt(v, scale: float = 100, digits: int = 1) -> str:
    return "---" if v is None or not np.isfinite(v) else f"{scale * v:.{digits}f}"


def latex_table(results: dict, conditions=CONDITIONS, floors: dict | None = None) -> str:
    """Per condition: share of person pixels removed, then per model brand accuracy (with its group-bootstrap 95%
    interval), season accuracy and price MdAPE; a last row with the no-image floor of each model."""
    runs = report_runs(results)
    head1 = " & ".join(f"\\multicolumn{{3}}{{c}}{{{run_label(results, r)}}}" for r in runs)
    rules = "".join(f"\\cmidrule(lr){{{3 + 3 * k}-{5 + 3 * k}}}" for k in range(len(runs)))
    head2 = " & ".join(["Brand", "Season", "MdAPE$\\downarrow$"] * len(runs))
    lines = []
    stats = results.get("mask_stats", {}).get("conditions", {})
    for cond in conditions:
        removed = stats.get(cond, {}).get("all", {}).get("removed_person_pct")
        cells = [CONDITION_NAMES[cond], _fmt(removed, 1, 0) if cond != "clean" else "0"]
        for r in runs:
            b, ci = metric(results, r, cond, "brand_accuracy"), metric(results, r, cond, "brand_ci95")
            brand = _fmt(b) + (f"\\,\\ci{{{_fmt(ci[0])}}}{{{_fmt(ci[1])}}}" if b is not None and ci else "")
            cells += [brand, _fmt(metric(results, r, cond, "season_accuracy")),
                      _fmt(metric(results, r, cond, "price_mdape_pct"), 1)]
        lines.append(" & ".join(cells) + " \\\\")
    if floors:
        cells = ["\\emph{No image}", "---"]
        for r in runs:
            f = run_floor(results, r, floors)
            cells += [f"\\emph{{{_fmt(f.get('brand_accuracy'))}}}", f"\\emph{{{_fmt(f.get('season_accuracy'))}}}",
                      f"\\emph{{{_fmt(f.get('price_mdape_pct'), 1)}}}"]
        lines.append("\\midrule\n" + " & ".join(cells) + " \\\\")
    n = results.get("n_test")
    poses = [p for p in EVAL_POSES if p in results.get("n_images", {}).get("pose", {})]
    pose_lines = []
    if poses:
        counts = results["n_images"]["pose"]
        pose_lines.append("\\midrule\n\\multicolumn{2}{@{}l}{\\emph{Brand accuracy by pose}} & "
                          + " & ".join(f"\\multicolumn{{3}}{{c}}{{{' / '.join(poses)}}}" for _ in runs) + " \\\\")
        pose_lines.append("\\multicolumn{2}{@{}l}{\\quad photos} & " + " & ".join(
            f"\\multicolumn{{3}}{{c}}{{\\scriptsize {' / '.join(f'{counts[p]:,}' for p in poses)}}}" for _ in runs)
            + " \\\\")
        for cond in conditions:
            cells = [f"\\quad {CONDITION_NAMES[cond]}", ""]
            for r in runs:
                vals = [_fmt(metric(results, r, cond, "brand_accuracy", "pose", p), 100, 0) for p in poses]
                cells.append(f"\\multicolumn{{3}}{{c}}{{{' / '.join(vals)}}}")
            pose_lines.append(" & ".join(cells) + " \\\\")
    return ("\\begin{table*}[t]\\centering\\small\n"
            f"\\caption{{Occlusion study on the Fashion-Gen test split ($n$ = {n:,} photos; frozen: the seed-0 heads, "
            "fine-tuned: seed 0 each). A clothes parser "
            "(SegFormer-B2) segments each photo; the removed pixels are painted in the photo's own studio background "
            "colour before the model sees it. Removed = mean share of the non-background pixels replaced (\\%); "
            f"No garment removes the garment dilated by {DILATE_PX}\\,px and Garment only its exact complement, so "
            "their Removed shares add to slightly more than 100. The "
            "target garment is every parser label the item's category can come out as. Brand and season accuracy "
            "(\\%), brand with 95\\% intervals that resample whole product groups (season intervals in Fig.~\\ref{fig:occlusion}; products that share a photo stay "
            "together); MdAPE = median absolute percentage error of the price. \\emph{No image}: the most common "
            "brand and season and the median price of the item's category (for the image-only model: overall). "
            "Bottom: brand accuracy by pose (image-id suffix: 1, 2, 3 the front, side and back crops; 4+ mostly the "
            "full-body outfit shot, where other garments can cover the item).}\\label{tab:occlusion}\n"
            f"\\setlength{{\\tabcolsep}}{{3pt}}\\begin{{tabular}}{{@{{}}lc{'ccc' * len(runs)}@{{}}}}\\toprule\n"
            f" & & {head1} \\\\{rules}\n"
            f"Condition & Removed & {head2} \\\\\\midrule\n" + "\n".join(lines + pose_lines)
            + "\n\\bottomrule\\end{tabular}\\end{table*}\n")


def select_examples(rows: pd.DataFrame, keys: dict[str, np.ndarray], available: set[str], n: int = 4,
                    seed: int = 0) -> list[int]:
    """Row indices of up to n example photos, fixed by a seed and never by the predictions: a front crop of an upper
    garment, an outfit shot, a crop of a lower garment and one of a dress or jumpsuit, then any others."""
    rng = np.random.default_rng(seed)
    ok = rows.image_id.isin(available).to_numpy()
    wants = [(keys["view"] == "front") & (keys["group"] == "upper"), keys["view"] == "outfit",
             np.isin(keys["view"], ["front", "side"]) & (keys["group"] == "lower"),
             np.isin(keys["view"], ["front", "side"]) & (keys["group"] == "one_piece")]
    picks: list[int] = []
    for want in wants + [np.ones(len(rows), dtype=bool)] * n:
        cand = [i for i in np.flatnonzero(want & ok) if i not in picks]
        if cand and len(picks) < n:
            picks.append(int(rng.choice(cand)))
    return picks


ROLE_COLOURS = {"target garment": "#2a78d6", "head": "#eb6834", "shoes / legs": "#1baf7a",
                "rest of the person": "#c3c2b7"}


def role_image(labels: np.ndarray, category: str) -> np.ndarray:
    """The label map coloured by what the conditions do with each pixel (ROLE_COLOURS; background white)."""
    out = np.full((*labels.shape, 3), 255, dtype=np.uint8)
    hexrgb = {k: tuple(int(v[i:i + 2], 16) for i in (1, 3, 5)) for k, v in ROLE_COLOURS.items()}
    out[labels != BACKGROUND] = hexrgb["rest of the person"]
    out[np.isin(labels, SHOES_LEGS)] = hexrgb["shoes / legs"]
    out[np.isin(labels, HEAD)] = hexrgb["head"]
    out[np.isin(labels, target_labels(category))] = hexrgb["target garment"]
    return out


def examples_figure(examples: list[dict], conditions=CONDITIONS):
    """One row per example photo: its parsing coloured by role, then the photo under every condition. Each example:
    images {condition: (H, W, 3) uint8}, roles (H, W, 3), label (row title), captions {condition: (text, correct)}
    with the shown model's prediction (wrong ones in orange)."""
    from thriftfindr import viz

    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    ncol = 1 + len(conditions)
    cell = 6.9 / (ncol + 0.9)
    fig, axes = plt.subplots(len(examples), ncol, figsize=(cell * (ncol + 0.9), cell * 1.2 * len(examples) + 0.45),
                             squeeze=False, gridspec_kw={"wspace": 0.04, "hspace": 0.3})
    for ax in axes.ravel():
        ax.axis("off")
    for r, e in enumerate(examples):
        axes[r][0].imshow(e["roles"])
        for c, cond in enumerate(conditions, start=1):
            axes[r][c].imshow(e["images"][cond])
            text, correct = e.get("captions", {}).get(cond, ("", True))
            axes[r][c].text(0.5, -0.03, text, transform=axes[r][c].transAxes, ha="center", va="top", fontsize=5.8,
                            color=viz.INK if correct else viz.SERIES[1])
        axes[r][0].text(-0.06, 0.5, e["label"], transform=axes[r][0].transAxes, ha="right", va="center",
                        fontsize=6.2)
    for c, title in enumerate(["parsing"] + [CONDITION_NAMES[k] for k in conditions]):
        axes[0][c].set_title(title, fontsize=6.8, color=viz.INK2, pad=3)
    fig.legend([Patch(color=v) for v in ROLE_COLOURS.values()], list(ROLE_COLOURS), loc="lower center",
               ncol=len(ROLE_COLOURS), bbox_to_anchor=(0.5, 0.0), fontsize=6.5)
    fig.subplots_adjust(bottom=0.3 / fig.get_figheight() + 0.02)
    return fig


# ---- per-pose breakdown from exported scores ---------------------------------------------------------------


def subset_difference_ci(values, groups, a, b, n_boot: int = 2000, seed: int = 0) -> list[float]:
    """95% interval of mean(values[a]) - mean(values[b]) when whole groups are resampled (both subsets drawn from the
    same resampled groups, so photos of one product stay paired)."""
    values, groups = np.asarray(values, dtype=float), np.asarray(groups)
    _, codes = np.unique(groups, return_inverse=True)
    g = int(codes.max()) + 1
    sums = [np.bincount(codes[m], weights=values[m], minlength=g) for m in (a, b)]
    sizes = [np.bincount(codes[m], minlength=g) for m in (a, b)]
    draws = np.random.default_rng(seed).integers(0, g, size=(n_boot, g))
    with np.errstate(invalid="ignore", divide="ignore"):
        diff = sums[0][draws].sum(1) / sizes[0][draws].sum(1) - sums[1][draws].sum(1) / sizes[1][draws].sum(1)
    return [float(np.nanpercentile(diff, 2.5)), float(np.nanpercentile(diff, 97.5))]


def image_outcomes(arrays: dict, meta: dict, df: pd.DataFrame, split: str = "test") -> pd.DataFrame:
    """Per exported image of a split: brand / season correctness and the price's absolute percentage error,
    indexed by image id."""
    ids = np.asarray(arrays[f"{split}_image_id"]).astype(str)
    rows = df.set_index("image_id").reindex(ids)
    if rows.split.isna().any():
        raise KeyError(f"{int(rows.split.isna().sum())} exported image ids are not in the manifest")
    out = pd.DataFrame(index=pd.Index(ids, name="image_id"))
    for t, names in meta["classes"].items():
        key = f"{split}_{t}_prob"
        if key in arrays:
            y = rows[t].map({c: i for i, c in enumerate(names)})
            if y.isna().any():
                raise ValueError(f"{int(y.isna().sum())} {t} labels are not among the run's classes")
            out[f"{t}_correct"] = (arrays[key].argmax(1) == y.to_numpy(dtype=int)).astype(float)
    if f"{split}_price_pred" in arrays:
        true = pd.to_numeric(rows["price"], errors="coerce").to_numpy(dtype=float)
        with np.errstate(invalid="ignore", divide="ignore"):
            out["price_ape"] = np.where(true > 0, np.abs(arrays[f"{split}_price_pred"] - true) / true, np.nan)
    return out


def outcome_summary(o: pd.DataFrame) -> dict:
    out = {"n": int(len(o))}
    for t in ("brand", "season"):
        if f"{t}_correct" in o:
            out[f"{t}_acc"] = float(100 * o[f"{t}_correct"].mean()) if len(o) else None
    if "price_ape" in o:
        ape = o["price_ape"].dropna()
        out["price_mdape"] = float(100 * ape.median()) if len(ape) else None
        out["price_within25"] = float(100 * (ape <= 0.25).mean()) if len(ape) else None
    return out


def pose_analysis(df: pd.DataFrame, families: dict[str, dict[str, dict]], load_scores, family_labels: dict,
                  dataset: str = "fashiongen", n_boot: int = 2000) -> dict:
    """Brand / season accuracy and price MdAPE per pose bucket and per view of the test photos for every exported run,
    and per model family the mean and population std over seeds (analysis.mean_std), the group-bootstrap interval
    of the seed-averaged accuracy, and outfit shot minus front crop with a paired interval.
    families: {family: {run: results}} (analysis.discover); load_scores(dataset, run, splits) -> (meta, arrays) or
    None (analysis.load_scores)."""
    from thriftfindr.analysis import mean_std

    test = df[df.split == "test"]
    keys = breakdown_keys(test, df, top_pose=5)
    key_of = {name: pd.Series(v, index=test.image_id.to_numpy()) for name, v in keys.items() if name != "group"}
    group_of = pd.Series(test.group_id.to_numpy(), index=test.image_id.to_numpy())
    out = {"dataset": dataset, "definitions": {"pose": "suffix of the image id; 5+ pools poses 5 and 6",
                                               "view": VIEW_NAMES},
           "n_images": {name: {v: int((s == v).sum()) for v in (POSES if name == "pose" else VIEWS)}
                        for name, s in key_of.items()},
           "runs": {}, "families": {}, "missing_scores": []}
    for family, runs in families.items():
        outcomes = {}
        for run_name in runs:
            loaded = load_scores(dataset, run_name, ("test",))
            if loaded is None:
                out["missing_scores"].append(run_name)
                continue
            meta, arrays = loaded
            outcomes[run_name] = image_outcomes(arrays, meta, df)
        if not outcomes:
            continue
        ids = next(iter(outcomes.values())).index
        if any(not o.index.equals(ids) for o in outcomes.values()):
            raise ValueError(f"the exported test images of the {family} runs differ")
        per_run = {}
        for run_name, o in outcomes.items():
            res = {"all": outcome_summary(o)}
            for name, s in key_of.items():
                k = s.reindex(o.index).to_numpy()
                res[name] = {v: outcome_summary(o[k == v]) for v in (POSES if name == "pose" else VIEWS) if (k == v).any()}
            per_run[run_name] = res
            out["runs"][run_name] = {"family": family, **res}
        mean = sum(outcomes.values()) / len(outcomes)  # seed-averaged per-image outcomes
        groups = group_of.reindex(ids).to_numpy()
        fam = {"label": family_labels.get(family, family), "runs": list(outcomes), "n_seeds": len(outcomes)}

        def agg(path):
            vals = [per_run[r] for r in per_run]
            for p in path:
                vals = [v.get(p) if v else None for v in vals]
            metrics = [m for m in ("brand_acc", "season_acc", "price_mdape", "price_within25") if vals[0] and m in vals[0]]
            res = {m: mean_std([v[m] for v in vals]) for m in metrics if all(v and v.get(m) is not None for v in vals)}
            if vals[0]:
                res["n"] = vals[0]["n"]
            return res

        def cis(mask):
            return {f"{t}_acc_ci95": [100 * v for v in evaluation.group_bootstrap_ci(mean[f"{t}_correct"].to_numpy()[mask],
                                                                                    groups[mask], n_boot)]
                    for t in ("brand", "season") if f"{t}_correct" in mean and mask.any()}

        fam["all"] = {**agg(("all",)), **cis(np.ones(len(ids), dtype=bool))}
        for name, s in key_of.items():
            k = s.reindex(ids).to_numpy()
            fam[name] = {v: {**agg((name, v)), **cis(k == v)} for v in (POSES if name == "pose" else VIEWS)
                         if (k == v).any()}
        view = key_of["view"].reindex(ids).to_numpy()
        fam["outfit_minus_front"] = {}
        for t in ("brand", "season"):
            if f"{t}_correct" in mean:
                v = mean[f"{t}_correct"].to_numpy()
                a, b = view == "outfit", view == "front"
                if a.any() and b.any():
                    fam["outfit_minus_front"][f"{t}_acc"] = {
                        "diff": float(100 * (v[a].mean() - v[b].mean())),
                        "ci95": [100 * x for x in subset_difference_ci(v, groups, a, b, n_boot)]}
        out["families"][family] = fam
    return out


POSE_COLUMNS = {"1": "1 front", "2": "2 side", "3": "3 back", "4": "4", "5+": "5--6"}
VIEW_COLUMNS = {"front": "Front", "side": "Side", "back": "Back", "outfit": "Outfit", "extra": "Extra"}
TABLE_CAPTIONS = {
    "pose": "Test results by pose (image-id suffix): 1--3 are front, side and back crops; 4 is the full-body outfit "
            "shot of products with four photos, in which other garments can cover the catalogued one; on products "
            "with five or six photos the outfit shot is the last and poses 4--5 are extra crops or close-ups. Count "
            "of test photos under each pose",
    "view": "Test results by view. Front, side and back are a product's first three photos (image-id suffixes "
            "1--3), crops of the garment on a fashion model; outfit is the last photo of a product with four or "
            "more, a full-body outfit shot in which other garments can cover the catalogued one; extra are the "
            "crops or close-ups between them on products with five or six photos. Count of test photos under each "
            "view"}


def signed(x: float, digits: int = 1) -> str:
    """A difference with a typographic sign ($+$1.2 / $-$1.2), plain 0.0 if it rounds to zero, as the report's
    macros print it (scripts/make_report_numbers.py)."""
    v = round(x, digits)
    return f"{0:.{digits}f}" if v == 0 else f"${'+' if v > 0 else '-'}${abs(v):.{digits}f}"


def pose_table(result: dict, by: str = "pose") -> str:
    """LaTeX table: per metric one row per model family (mean over seeds), one column per pose (image-id suffix,
    POSES) or view (VIEWS) and All. By view, the caption also gives the outfit shot minus front crop gaps of
    pose_analysis (a view breakdown too, so they match the table's columns) for the fine-tuned + category family,
    else the first family that has them."""
    if by not in TABLE_CAPTIONS:
        raise ValueError(f"by must be one of {', '.join(TABLE_CAPTIONS)}, not {by!r}")
    cols = POSES if by == "pose" else VIEWS
    n = result["n_images"][by]
    names = POSE_COLUMNS if by == "pose" else VIEW_COLUMNS
    total = sum(n.values())
    head = " & ".join(names[c] for c in cols) + " & All"
    counts = " & ".join(f"{{\\scriptsize {n[c]:,}}}" for c in cols) + f" & {{\\scriptsize {total:,}}}"
    lines = []
    metrics = (("brand_acc", "Brand accuracy (\\%)"), ("season_acc", "Season accuracy (\\%)"),
               ("price_mdape", "Price MdAPE (\\%, lower is better)"))
    max_std = 0.0
    for k, (m, title) in enumerate(metrics):
        lines.append(f"\\multicolumn{{{len(cols) + 2}}}{{@{{}}l}}{{\\emph{{{title}}}}} \\\\")
        for fam in result["families"].values():
            cells = []
            for c in (*cols, "all"):
                v = (fam["all"] if c == "all" else fam.get(by, {}).get(c, {})).get(m)
                cells.append("---" if v is None else f"{v['mean']:.1f}")
                if v is not None and v["n"] > 1:
                    max_std = max(max_std, v["std"])
            lines.append(f"\\quad {fam['label'].replace(' CLIP', '')} & " + " & ".join(cells) + " \\\\")
        if k < len(metrics) - 1:
            lines[-1] += "\\midrule"
    seeds = {f["label"]: f["n_seeds"] for f in result["families"].values()}
    if len(set(seeds.values())) == 1:
        n_seeds = next(iter(seeds.values()))
        seed_text = "one training seed per model" if n_seeds == 1 else f"mean over {n_seeds} training seeds"
    else:
        seed_text = "mean over the training seeds (" + "; ".join(f"{k}: {v}" for k, v in seeds.items()) + ")"
    if max(seeds.values()) > 1:  # never a std over a single run
        seed_text += f", largest std over seeds {max_std:.1f} points"
    fams = result["families"]
    ff = next((fams[k] for k in ("finetuned_category", *fams) if k in fams
               and "brand_acc" in fams[k].get("outfit_minus_front", {})), None)
    diff = ""
    if by == "view" and ff is not None:
        parts = []
        for t in ("brand", "season"):
            d = ff["outfit_minus_front"].get(f"{t}_acc")
            if d is not None:
                what = "95\\% interval " if not parts else ""
                parts.append(f"{signed(d['diff'])} {t}-accuracy points ({what}{signed(d['ci95'][0])} to "
                             f"{signed(d['ci95'][1])})")
        diff = (f" For {ff['label']}, outfit shots minus front crops, from the unrounded accuracies: "
                + " and ".join(parts) + "; the intervals resample whole product groups.")
    return ("\\begin{table}[t]\\centering\\footnotesize\n"
            f"\\caption{{{TABLE_CAPTIONS[by]}; {seed_text}.{diff}}}\\label{{tab:pose}}\n"
            f"\\setlength{{\\tabcolsep}}{{3pt}}\\begin{{tabular}}{{@{{}}l{'c' * (len(cols) + 1)}@{{}}}}\\toprule\n"
            f"{by.capitalize()} & {head} \\\\\n & {counts} \\\\\\midrule\n" + "\n".join(lines)
            + "\n\\bottomrule\\end{tabular}\\end{table}\n")
