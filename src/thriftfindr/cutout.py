"""Garment cut-out for real photos: the garment alone on a white square, framed like a catalog photo.

A thrift-store photo shows the garment laid flat or on a hanger, on a floor, bed or door; the catalog photos the
model learned from show it worn, on white. The model's accuracy on catalog photos with everything but the garment
removed (occlusion's garment_only condition) is far better for a model trained with such photos (--shoot-aug), so
real photos are brought to the same form: the SegFormer clothes parser (occlusion.load_parser) labels the garment,
its holes are filled (a printed face or logo inside a T-shirt is labelled face or hair) and only the large connected
pieces are kept; the garment is laid on white (the catalog's background, measured: median 255) and centred in a
square with its longer side FILL of the side (front-view tops in the catalog: 41% of the width and 57% of the height,
centred). If no garment is found (less than MIN_AREA of the photo) the photo is returned unchanged.
"""

from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage

from thriftfindr import occlusion

GARMENT_LABELS = tuple(occlusion.LABELS.index(n) for n in ("Upper-clothes", "Skirt", "Pants", "Dress", "Belt", "Scarf"))
FILL = 0.6
MIN_AREA = 0.03
KEEP_PIECE = 0.1  # connected pieces at least this share of the largest are kept (both legs of a pair of trousers)
PARSE_SIDE = 768  # the parser's input is 512 px anyway; parsing at this size keeps the mask smooth when upsampled
BACKGROUND = (255, 255, 255)


class Cutter:
    def __init__(self, device=None):
        from thriftfindr.models.backbones import default_device

        self.device = device or default_device()
        self.model, self.processor = occlusion.load_parser(self.device)

    def mask(self, img: Image.Image) -> np.ndarray:
        """Boolean garment mask at the photo's size."""
        small = img.copy()
        small.thumbnail((PARSE_SIDE, PARSE_SIDE))
        labels = occlusion.parse_images(self.model, self.processor, [small.convert("RGB")], self.device)[0]
        m = ndimage.binary_fill_holes(np.isin(labels, GARMENT_LABELS))
        lab, n = ndimage.label(m)
        if n > 1:
            sizes = ndimage.sum(m, lab, range(1, n + 1))
            m = np.isin(lab, 1 + np.flatnonzero(sizes >= KEEP_PIECE * sizes.max()))
        m = ndimage.binary_closing(m, iterations=2)
        return np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize(img.size, Image.NEAREST)) > 127

    def __call__(self, img: Image.Image, fill: float = FILL) -> tuple[Image.Image, dict]:
        """(cut-out photo, info): the garment on white, centred in a square; the photo unchanged (info["applied"]
        False) when no garment is found."""
        img = img.convert("RGB")
        m = self.mask(img)
        area = float(m.mean())
        if area < MIN_AREA:
            return img, {"applied": False, "garment_area": area}
        arr = np.asarray(img).copy()
        arr[~m] = BACKGROUND
        ys, xs = np.nonzero(m)
        box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        crop = Image.fromarray(arr).crop(box)
        side = int(round(max(crop.size) / fill))
        canvas = Image.new("RGB", (side, side), BACKGROUND)
        at = ((side - crop.width) // 2, (side - crop.height) // 2)
        canvas.paste(crop, at)
        mask = np.zeros((side, side), bool)
        mask[at[1]:at[1] + crop.height, at[0]:at[0] + crop.width] = m[box[1]:box[3], box[0]:box[2]]
        return canvas, {"applied": True, "garment_area": area, "box": box, "mask": mask}
