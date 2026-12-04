"""Apple Vision OCR backend: Japanese name stand-ins, garbled-line filter, backend choice, and (macOS only) a real read."""

import numpy as np
import pytest
from PIL import Image, ImageDraw

from thriftfindr import datecodes, label_reader as lr, vision_ocr


def test_japanese_names_become_latin_lines():
    lines = ["株式会社コム デ ギャルソン", "東京都港区南青山5-11-5", "株式会社マルジェラジャパン"]
    assert lr._japanese_lines(lines) == ["COMME des GARCONS CO.,LTD.", "MARGIELA JAPAN"]


def test_cdg_company_name_alone_is_weak_without_a_line_letter():
    # Junya Watanabe's care tags print the CDG company name too: alone it must not decide the brand.
    r = lr.read_text(["AD2016", "COMME des GARCONS CO.,LTD."])
    assert r["brand"] is None


def test_garbled_latin_lines_are_recognised():
    assert lr.GARBLED.search("BлSHa477,9")
    assert lr.GARBLED.search("xy")
    assert not lr.GARBLED.search("01PR/2022/4314/1 - 2022 01")


def test_backend_choice(monkeypatch):
    monkeypatch.setenv("THRIFTFINDR_OCR", "easyocr")
    assert lr.ocr_backend() == "easyocr"
    monkeypatch.setenv("THRIFTFINDR_OCR", "auto")
    assert lr.ocr_backend() == ("vision" if vision_ocr.available() else "easyocr")


def test_cdg_line_years_bound_an_undated_staple_code():
    e = datecodes.parse(["FZ-T002", "COMME des GARCONS SHIRT"], brand="Comme des Garcons")
    assert e.year_range == (2021, datecodes.LATEST) and e.line == "SHIRT"


@pytest.mark.skipif(not vision_ocr.available(), reason="Apple Vision is macOS only")
def test_vision_reads_rendered_text_upright_and_sideways(monkeypatch):
    monkeypatch.setenv("THRIFTFINDR_OCR", "vision")
    img = Image.new("RGB", (900, 300), "white")
    d = ImageDraw.Draw(img)
    try:
        from PIL import ImageFont
        font = ImageFont.load_default(size=64)
    except TypeError:  # older Pillow
        font = None
    d.text((40, 60), "RAF SIMONS", fill="black", font=font)
    d.text((40, 160), "AD2016", fill="black", font=font)
    for im in (img, img.rotate(90, expand=True)):
        r = lr.read_label(im)
        assert r["brand"] == "Raf Simons"
        assert any("AD2016" in t for t in r["text"])
    assert isinstance(np.asarray(img), np.ndarray)
