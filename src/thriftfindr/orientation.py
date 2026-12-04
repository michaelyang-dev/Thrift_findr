"""Turn a garment photo upright before the model sees it.

Phone photos of a garment laid flat are often stored sideways or upside down without an EXIF rotation (three of
our nine garment photos were), and the model, trained on upright catalog photos, then answers confidently and wrong.
The Orienter is a 4-way linear classifier (0, 90, 180, 270 degrees) on frozen CLIP ViT-B/16 image features, trained
by scripts/train_orientation.py on catalog photos rotated by each angle, both as they are (a garment worn by a
fashion model) and as garment-only cut-outs (the garment alone on white, closest to a flat-lay). The rotation that
makes a photo upright is applied only when the classifier is confident (MIN_CONFIDENCE), so an unusual photo is left
as it is rather than turned wrongly.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from thriftfindr import paths

ANGLES = (0, 90, 180, 270)  # class i: the photo shows the garment turned ANGLES[i] degrees counter-clockwise
MIN_CONFIDENCE = 0.9
BACKBONE = "clip_vitb16"
# Laid-flat upper garments (tops, shirts, sweaters, jackets & coats, suits & blazers) are wider at the top, where
# the sleeves are, than at the hem: the garment mask's mean width over its top TOP_SHARE of rows minus that over its
# bottom TOP_SHARE, divided by its widest row, is largest when the garment is upright. Trusted when the best turn
# beats the next by SHAPE_MARGIN (checked on our four laid-flat tops at every turn); else the classifier decides.
UPPER = {"TOPS", "SHIRTS", "SWEATERS", "JACKETS & COATS", "SUITS & BLAZERS"}
TOP_SHARE = 0.3
SHAPE_MARGIN = 0.03


def shape_scores(mask: np.ndarray) -> dict[int, float]:
    """Top-heaviness of a garment mask turned by each angle (counter-clockwise, as rotate())."""
    out = {}
    for a in ANGLES:
        m = np.rot90(mask, a // 90)
        rows = np.flatnonzero(m.any(1))
        if len(rows) < 4:
            return {}
        w = m[rows.min():rows.max() + 1].sum(1).astype(float)
        q = max(1, int(len(w) * TOP_SHARE))
        out[a] = float((w[:q].mean() - w[-q:].mean()) / w.max())
    return out


def weights_path() -> Path:
    return paths.CHECKPOINTS_DIR / "orientation" / f"orientation_{BACKBONE}.npz"


def rotate(img: Image.Image, angle: int) -> Image.Image:
    """The photo turned `angle` degrees counter-clockwise (angle in ANGLES)."""
    return img if angle % 360 == 0 else img.rotate(angle, expand=True)


class FeatureExtractor:
    """Frozen CLIP image features (L2-normalised) with the evaluation transform."""

    def __init__(self, device: torch.device | str | None = None):
        from thriftfindr.data.transforms import eval_transform
        from thriftfindr.models.backbones import BACKBONES, default_device, load_encoder

        self.device = torch.device(device) if device else default_device()
        self.encoder = load_encoder(BACKBONE).to(self.device).eval()
        self.transform = eval_transform(BACKBONES[BACKBONE])

    @torch.inference_mode()
    def __call__(self, images: list[Image.Image], batch: int = 64) -> np.ndarray:
        out = []
        for i in range(0, len(images), batch):
            x = torch.stack([self.transform(im.convert("RGB")) for im in images[i:i + batch]]).to(self.device)
            f = self.encoder(x).float()
            out.append(torch.nn.functional.normalize(f, dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 0), np.float32)


class Orienter:
    """predict(img) -> (angle the photo is turned, probability); upright(img) -> (upright photo, info)."""

    def __init__(self, path: Path | None = None, extractor: FeatureExtractor | None = None,
                 device: torch.device | str | None = None):
        with np.load(path or weights_path()) as d:
            self.coef, self.intercept = d["coef"], d["intercept"]
        self.extractor = extractor or FeatureExtractor(device)

    def probs(self, images: list[Image.Image]) -> np.ndarray:
        z = self.extractor(images) @ self.coef.T + self.intercept
        z = np.exp(z - z.max(1, keepdims=True))
        return z / z.sum(1, keepdims=True)

    def upright(self, img: Image.Image, min_confidence: float = MIN_CONFIDENCE, mask: np.ndarray | None = None,
                category: str | None = None) -> tuple[Image.Image, dict]:
        """The photo turned upright, and {"turned": degrees counter-clockwise the photo was found turned, "applied":
        bool, "how": "shape" | "classifier" | None, "probs": {angle: p}}. With the garment mask of a laid-flat
        upper garment (category in UPPER), a decisive shape score (SHAPE_MARGIN) decides; otherwise the classifier,
        only when it is confident (min_confidence); otherwise the photo is left as it is."""
        p = self.probs([img])[0]
        info = {"turned": 0, "applied": False, "how": None, "probs": {a: float(v) for a, v in zip(ANGLES, p)}}
        if mask is not None and category in UPPER and (sc := shape_scores(mask)):
            ranked = sorted(sc.values(), reverse=True)
            if ranked[0] - ranked[1] >= SHAPE_MARGIN:
                # turning the photo by angle b makes it upright; it was turned by -b
                b = max(sc, key=sc.get)
                info.update(turned=(-b) % 360, how="shape", shape=sc)
        if info["how"] is None:
            k = int(p.argmax())
            if p[k] >= min_confidence:
                info.update(turned=ANGLES[k], how="classifier")
        info["applied"] = info["turned"] != 0
        return (rotate(img, -info["turned"] % 360) if info["applied"] else img), info


def available() -> bool:
    return weights_path().exists()
