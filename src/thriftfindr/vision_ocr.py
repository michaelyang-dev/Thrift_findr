"""Apple Vision text recognition (macOS only), an optional OCR backend for label photos.

VNRecognizeTextRequest at the accurate level reads small print on real care tags far better than EasyOCR
(on our own label photos it reads 'AD2025', '2022 01' and the Japanese company names that EasyOCR garbles), and it
handles rotated text itself. available() is False off macOS or without pyobjc-framework-Vision, and
label_reader then uses EasyOCR as before. Results use EasyOCR's readtext() format, (box, text, confidence) with the
box as four (x, y) corners in pixels of the image passed in, so label_reader's line grouping works unchanged.
"""

from __future__ import annotations

import io
import sys
from functools import cache

import numpy as np
from PIL import Image

LANGUAGES = ("en-US", "ja-JP", "fr-FR", "it-IT")  # labels print English, Japanese, French and Italian


@cache
def available() -> bool:
    if sys.platform != "darwin":
        return False
    try:
        import Quartz  # noqa: F401
        import Vision  # noqa: F401
    except ImportError:
        return False
    return True


def _cgimage(img: Image.Image):
    import Quartz

    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    data = buf.getvalue()
    provider = Quartz.CGDataProviderCreateWithData(None, data, len(data), None)
    return Quartz.CGImageCreateWithPNGDataProvider(provider, None, False, Quartz.kCGRenderingIntentDefault)


def readtext(image, languages=LANGUAGES) -> list[tuple[list[tuple[float, float]], str, float]]:
    """Text lines of an image (PIL or HxWx3 array) as [(box, text, confidence)], box = four (x, y) corners in pixels
    (top-left, top-right, bottom-right, bottom-left of the upright text), most confident candidate per line."""
    import Vision

    img = image if isinstance(image, Image.Image) else Image.fromarray(np.asarray(image))
    w, h = img.size
    handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(_cgimage(img), None)
    req = Vision.VNRecognizeTextRequest.alloc().init()
    req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
    req.setUsesLanguageCorrection_(False)  # style codes and dates are not words
    req.setRecognitionLanguages_(list(languages))
    ok, err = handler.performRequests_error_([req], None)
    if not ok:
        raise RuntimeError(f"Vision text recognition failed: {err}")
    out = []
    for obs in req.results() or []:
        cand = obs.topCandidates_(1)
        if not cand:
            continue
        c = cand[0]
        # Vision's coordinates are normalised with the origin at the bottom left.
        pts = [obs.topLeft(), obs.topRight(), obs.bottomRight(), obs.bottomLeft()]
        box = [(float(p.x) * w, (1.0 - float(p.y)) * h) for p in pts]
        out.append((box, str(c.string()), float(c.confidence())))
    return out
