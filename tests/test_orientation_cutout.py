"""Real-photo preprocessing: garment cut-out framing and orientation (shape cue + classifier), without model downloads."""

import numpy as np
import pytest
from PIL import Image

from thriftfindr import cutout, orientation


def t_shirt_mask(h=120, w=120) -> np.ndarray:
    """A laid-flat T-shirt: wide sleeves at the top, a narrower body below."""
    m = np.zeros((h, w), bool)
    m[10:40, 10:110] = True  # shoulders and sleeves
    m[40:110, 35:85] = True  # body
    return m


@pytest.mark.parametrize("angle", orientation.ANGLES)
def test_shape_scores_find_the_turn_of_a_laid_flat_top(angle):
    turned = np.rot90(t_shirt_mask(), angle // 90)  # the photo turned `angle` degrees counter-clockwise
    sc = orientation.shape_scores(turned)
    b = max(sc, key=sc.get)
    assert (-b) % 360 == angle


class FakeOrienter(orientation.Orienter):
    def __init__(self, probs):
        self._p = np.asarray(probs, float)

    def probs(self, images):
        return self._p[None]


def test_upright_prefers_a_decisive_shape_and_otherwise_needs_a_confident_classifier():
    img = Image.new("RGB", (120, 120), "white")
    turned = np.rot90(t_shirt_mask(), 1)  # turned 90 degrees
    o = FakeOrienter([0.7, 0.1, 0.1, 0.1])  # classifier wrongly says upright
    _, info = o.upright(img, mask=turned, category="TOPS")
    assert info["how"] == "shape" and info["turned"] == 90 and info["applied"]
    # not an upper garment: the shape cue is not used; an unsure classifier leaves the photo alone
    _, info = o.upright(img, mask=turned, category="PANTS")
    assert info["how"] is None and not info["applied"]
    o = FakeOrienter([0.02, 0.02, 0.95, 0.01])
    out, info = o.upright(img, mask=None, category="PANTS")
    assert info["how"] == "classifier" and info["turned"] == 180 and out.size == img.size


class FakeCutter(cutout.Cutter):
    def __init__(self, mask):
        self._mask = mask

    def mask(self, img):
        return self._mask


def test_cutout_centres_the_garment_on_white_at_the_catalog_framing():
    img = Image.new("RGB", (200, 100), (120, 80, 40))  # a wooden floor
    m = np.zeros((100, 200), bool)
    m[20:80, 30:90] = True  # a 60 x 60 garment, off centre
    out, info = FakeCutter(m)(img)
    assert info["applied"] and out.size[0] == out.size[1] == round(60 / cutout.FILL)
    a = np.asarray(out)
    assert (a[0, 0] == 255).all() and (a[out.size[1] // 2, out.size[0] // 2] == (120, 80, 40)).all()
    assert info["mask"].sum() == m.sum()


def test_cutout_leaves_a_photo_without_a_garment_alone():
    img = Image.new("RGB", (100, 100), "gray")
    out, info = FakeCutter(np.zeros((100, 100), bool))(img)
    assert not info["applied"] and out.size == (100, 100)
