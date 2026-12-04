"""Label reader: brand aliases and containment, OCR plumbing with a fake EasyOCR, and the OCR / image fusion.

EasyOCR is never loaded here: readers are test doubles, and get_reader is checked against a fake module.
"""

import importlib.util
import json
import sys
import types

import numpy as np
import pytest
from PIL import Image

from thriftfindr import label_reader as lr
from thriftfindr.paths import REPO_ROOT


@pytest.mark.parametrize("lines,brand", [
    (["COMME des GARÇONS"], "Comme des Garcons"), (["COMME des GARCONS"], "Comme des Garcons"),
    (["C0MME DES GARC0NS"], "Comme des Garcons"), (["COMMEdes GARCONS"], "Comme des Garcons"),
    (["COMME des GARCONS", "HOMME PLUS"], "Comme des Garcons"), (["HOMME PLUS"], "Comme des Garcons"),
    (["CDG"], "Comme des Garcons"), (["Comme des Garcons Comme des Garcons"], "Comme des Garcons"),
    (["tricot", "COMME des GARCONS"], "Comme des Garcons"),
    (["JUNYA WATANABE", "COMME des GARCONS"], "Junya Watanabe"),
    (["COMME des GARCONS", "JUNYA WATANABE MAN"], "Junya Watanabe"),
    (["JUNYA WATANABE COMME des GARCONS"], "Junya Watanabe"), (["eYe", "JUNYA WATANABE MAN"], "Junya Watanabe"),
    (["MAISON MARTIN MARGIELA"], "Maison Margiela"), (["Maison Margiela", "PARIS"], "Maison Margiela"),
    (["MM6"], "Maison Margiela"), (["MM 6", "MAISON MARGIELA"], "Maison Margiela"),
    (["UNDERCOVER"], "Undercover"), (["UNDERCOVERISM"], "Undercover"), (["JOHN UNDERCOVER"], "Undercover"),
    (["UNDERC0VER"], "Undercover"), (["Yohji Yamamoto", "POUR HOMME"], "Yohji Yamamoto"),
    (["ISSEY MIYAKE"], "Issey Miyake"), (["PLEATS PLEASE", "ISSEY MIYAKE"], "Issey Miyake"),
    (["HOMME PLISSÉ ISSEY MIYAKE"], "Issey Miyake"), (["HELMUT LANG", "NEW YORK"], "Helmut Lang"),
    (["RAF SIMONS"], "Raf Simons"), (["PRADA", "MILANO"], "Prada"),
])
def test_brand_aliases(lines, brand):
    r = lr.read_text(lines)
    assert r["brand"] == brand and r["brand_score"] >= lr.MATCH_THRESHOLD


@pytest.mark.parametrize("lines", [
    [], ["100% COTTON", "MADE IN JAPAN"], ["PARADE"],  # PARADE is one letter from PRADA: exact match only
    ["Y's"], ["PLAY"], ["SHIRT"],  # weak marks support a read but never decide it alone
    ["MIU MIU"], ["PRADA S.p.A.", "MIU MIU"],  # a Miu Miu label made by Prada is not Prada
    ["Y-3", "Yohji Yamamoto", "adidas"],  # nor is Y-3 the Yohji Yamamoto class
    ["0 1 2 3 4 5 6 7 8 9", "10 11 12 13 14 15 16", "17 18 19 20 21 22 23"],  # the Margiela grid names no house
])
def test_abstains(lines):
    assert lr.read_text(lines)["brand"] is None


# Real labels outside the nine houses (and name fragments) one or two letters or one word from a house alias:
# Marella (Max Mara group), Mariella Burani, Simons (Canadian department store), Kansai Yamamoto, Comme Ca du
# Mode / Comme Ca Ism (Five Foxes), Maison Kitsune, Maison Scotch, Under Armour.
NOT_A_HOUSE = [
    ["MARELLA", "MADE IN ITALY"], ["MARIELLA BURANI"], ["MARIELLA"], ["MARIELA"], ["MARCELA"], ["MARGIE"],
    ["SIMONS"], ["SIMONS", "MADE IN CANADA"], ["LA MAISON SIMONS"], ["RAFAEL SIMON"], ["KANSAI YAMAMOTO"],
    ["YAMAMOTO"], ["WATANABE"], ["MIYAKE"], ["HELMUT"], ["COMME CA DU MODE"], ["COMME CA ISM"],
    ["MAISON KITSUNE"], ["MAISON SCOTCH"], ["MAISON MARIE"], ["UNDER ARMOUR"], ["UNDERCOAT"], ["PRADO"],
    ["SPARE BUTTON", "MM 6"], ["C D G"],  # one-word codes must be one token, not joined from several
]


@pytest.mark.parametrize("lines", NOT_A_HOUSE)
def test_other_labels_are_not_houses(lines):
    r = lr.read_text(lines)
    assert r["brand"] is None and r["brand_score"] < lr.MATCH_THRESHOLD, r["evidence"]
    assert lr.fuse({"Prada": 0.55, "Raf Simons": 0.25, "Maison Margiela": 0.2}, r)[:2] == ("Prada", "image")


@pytest.mark.parametrize("lines,brand", [
    (["RAF SIMOMS"], "Raf Simons"), (["HELMUT LAMG"], "Helmut Lang"), (["UNDERCOVFR"], "Undercover"),  # 1 letter
    (["MARGIELA"], "Maison Margiela"), (["MAISON MARGIEIA"], "Maison Margiela"),
    (["C O M M E  d e s  G A R C O N S"], "Comme des Garcons"), (["M A I S O N  M A R G I E L A"], "Maison Margiela"),
    (["U N D E R C O V E R"], "Undercover"), (["Y O H J I  Y A M A M O T O"], "Yohji Yamamoto"),  # letter-spaced
    (["P R A D A", "M I L A N O"], "Prada"), (["H E L M U T  L A N G"], "Helmut Lang"),
])
def test_misread_and_letter_spaced_names(lines, brand):
    assert lr.read_text(lines)["brand"] == brand


def test_phrase_matching_rules():
    dc = lr.datecodes
    assert dc.edits_in("MARGIELA", "MARIELA") == 1 and dc.edits_in("MARGIELA", "MARIELLABURANI") == 2
    assert dc.edits_in("RAFSIMONS", "SIMONS") == 3 and dc.edits_in("UNDERCOVER", "JOHNUNDERCOVER") == 0
    assert dc.phrase_score("RAF SIMONS", "SIMONS") <= 6 / 9  # covers two thirds of the name
    assert dc.phrase_score("UNDERCOVER", "UNDERCOVR") >= lr.MATCH_THRESHOLD  # one letter dropped
    assert dc.phrase_score("UNDERCOVER", "UNDRCOVR") == dc.NEAR_MISS  # two: a short name is then weak evidence
    assert dc.phrase_score("MM6", "MM6") == 1.0 and dc.phrase_score("MM6", "MM6", tokens=2) == 0.0
    assert dc.phrase_score("HOMME PLUS", "HOMMEPLUS", tokens=2, exact=True) == 1.0
    assert dc.mentions(["JUNYA", "WATANABE"], "WATANABE") and not dc.mentions(["WATANABE"], "JUNYA WATANABE")
    assert dc.phrase_runs(["C O M M E des"]) == {"COMME": [(0, 1)], "COMMEDES": [(0, 2)], "DES": [(0, 1)]}


def test_weak_alias_still_scores():
    r = lr.read_text(["Y's"])
    assert r["brand_candidates"]["Yohji Yamamoto"] == lr.WEAK and r["brand_score"] == lr.WEAK
    assert lr.read_text(["Y's"], threshold=0.5)["brand"] == "Yohji Yamamoto"


def test_homme_plus_and_homme_plisse_do_not_cross():
    issey = lr.read_text(["HOMME PLISSE"])["brand_candidates"]
    assert issey["Issey Miyake"] == 1.0 and issey["Comme des Garcons"] < lr.MATCH_THRESHOLD
    cdg = lr.read_text(["HOMME PLUS"])["brand_candidates"]
    assert cdg["Comme des Garcons"] == 1.0 and cdg["Issey Miyake"] < lr.MATCH_THRESHOLD


def test_junya_explains_the_cdg_name():
    r = lr.read_text(["JUNYA WATANABE", "COMME des GARCONS"])
    assert r["brand_candidates"]["Comme des Garcons"] == 0.0 and "explained" in r["evidence"]
    partial = lr.read_text(["JUNYA WATANAB", "COMME des GARCONS"])  # a slightly misread Junya still wins
    assert partial["brand"] == "Junya Watanabe"


def test_junya_line_letter_on_a_cdg_care_tag():
    tag = ["COMME des GARCONS CO.,LTD.", "JE-T012", "AD2009", "MADE IN JAPAN"]  # company name + Junya line J
    r = lr.read_text(tag)
    assert r["brand"] == "Junya Watanabe" and r["era"] == "SS2010" and "line letter" in r["evidence"]
    assert lr.read_text(["COMME des GARCONS CO.,LTD.", "GD-T036", "AD2009"])["brand"] == "Comme des Garcons"


@pytest.mark.parametrize("lines,brand", [
    (["COMME des GARCONS CO.,LTD.", "MADE IN JAPAN", "AD2009"], None),  # no line letter: CDG or Junya
    (["COMMEdes GARCONS CO_LTD.", "WQ-C -0365", "AD2015"], None),  # the code's line letter misread
    (["COMME des GARCONS CO.,LTD.", "GD-T036", "AD2009"], "Comme des Garcons"),  # G = the main line
    (["COMME des GARCONS CO.,LTD.", "WQ-O365", "AD2015"], "Junya Watanabe"),  # W = Junya Watanabe MAN
    (["COMME des GARCONS", "COMME des GARCONS CO.,LTD."], "Comme des Garcons"),  # the wordmark itself
    (["COMME des GARCONS  8 e", "WQ-C -0365", "AD2015"], None),  # a CDG-house care tag, line letter lost
    (["COMME des GARCONS", "PS-06267L", "AD1988"], "Comme des Garcons"),  # pre-2001 code, line P
])
def test_company_name_alone_does_not_decide_cdg_vs_junya(lines, brand):
    r = lr.read_text(lines)
    assert r["brand"] == brand
    if brand is None:
        assert r["brand_candidates"]["Comme des Garcons"] == lr.WEAK and "care tag" in r["evidence"]


def test_custom_brand_list_matches_names():
    assert lr.read_text(["ZARA", "MADE IN SPAIN"], brands=["ZARA", "LINDEX", "ONLY"])["brand"] == "ZARA"


def test_read_text_output():
    r = lr.read_text(["Yohji Yamamoto", "HW-H09-100", "MADE IN JAPAN"])
    assert set(r) == {"text", "brand", "subline", "brand_score", "brand_candidates", "date", "era", "evidence"}
    assert r["subline"] is None
    assert list(r["brand_candidates"]) == sorted(r["brand_candidates"], key=lambda b: -r["brand_candidates"][b])
    assert set(r["brand_candidates"]) == set(lr.FASHIONGEN_BRANDS)
    assert r["date"]["candidates"] == ["SS2018", "FW2026"] and r["era"] is None
    json.dumps(r)
    dated = lr.read_text(["UNDERCOVER", "UCX4204-1"])
    assert dated["era"] == "FW2019" and dated["date"]["era_class"] == "2015-2020"
    assert lr.read_text(["PRADA", "MADE IN ITALY"])["date"] is None


def test_date_parser_follows_the_brand():
    # Text names Undercover: a CDG-looking code is not read as this garment's date.
    assert lr.read_text(["UNDERCOVER", "GD-T036 AD2009"])["date"] is None
    # No brand read: every house's parser runs.
    assert lr.read_text(["GD-T036 AD2009"])["date"]["season"] == "FW2009"


class FakeReadtext:
    """Has only readtext(), like a minimal EasyOCR stand-in."""

    def __init__(self, texts):
        self.texts, self.calls = texts, []

    def readtext(self, arr, rotation_info=None):
        self.calls.append((arr.shape, rotation_info))
        return [([[0, 0], [1, 0], [1, 1], [0, 1]], t, 0.9) for t in self.texts]


class FakeTwoPass:
    """Has detect() and recognize() like easyocr.Reader; the rotated pass misreads the first box."""

    def __init__(self, upright, rotated):
        self.upright, self.rotated, self.calls = upright, rotated, []

    def detect(self, arr):
        self.calls.append(("detect", arr.shape))
        return [[[0, 10, 0, 10]] * len(self.upright)], [[]]

    def recognize(self, arr, horizontal, free, rotation_info=None, batch_size=1):
        self.calls.append(("recognize", rotation_info))
        texts = self.rotated if rotation_info else self.upright
        return [(None, t, 0.9) for t in texts]


def test_two_passes_share_one_detection_and_merge():
    reader = FakeTwoPass(upright=["GL-0230", "AD2003", "COMME des GARCONS"], rotated=["3", "AD2003", "COMME des GARCONS"])
    passes = lr.ocr_passes(Image.new("RGB", (80, 40)), reader)
    assert passes == {"rotated": ["3", "AD2003", "COMME des GARCONS"], "upright": ["GL-0230", "AD2003", "COMME des GARCONS"],
                      "turn": 0}
    assert [c[0] for c in reader.calls] == ["detect", "recognize", "recognize"]  # upright photo: no extra reading
    assert reader.calls[1][1] is None and reader.calls[2][1] == lr.ROTATIONS == [90, 180, 270]
    assert lr.merge_passes(passes) == ["GL-0230", "AD2003", "COMME des GARCONS", "3"]
    r = lr.read_label(Image.new("RGB", (80, 40)), reader=reader)
    assert r["brand"] == "Comme des Garcons" and r["era"] == "FW2003"  # the upright pass kept the code


def test_merge_keeps_the_upright_lines_in_order():
    # The rotated pass put a junk line inside the season label; the upright reading has it in order.
    passes = {"rotated": ["COLLECTION", "PRINTEMPS ETE", "8", "1989"], "upright": ["COLLECTION", "PRINTEMPS ETE", "1989"]}
    assert lr.datecodes.parse(lr.merge_passes(passes), brand="Maison Margiela").season == "SS1989"
    # A code read differently by the two passes: the better fit decides, whichever pass comes first.
    for rotated, upright in (("PM-N025", "PN-N025"), ("PN-N025", "PM-N025")):
        lines = lr.merge_passes({"rotated": ["COMME des GARCONS CO.,LTD.", rotated, "AD2014"],
                                 "upright": ["COMME des GARCONS CO.,LTD.", upright, "AD2014"]})
        date = lr.read_text(lines)["date"]
        assert date["season"] == "FW2014" and date["confidence"] == lr.datecodes.CONFIDENCE["high"]
    assert lr.merge_passes({"rotated": ["A"], "upright": []}) == ["A"] and lr.merge_passes({}) == []


def _box(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def test_group_lines_joins_words_on_one_row():
    results = [(_box(80, 11, 200, 31), "WATANABE", 0.9), (_box(10, 10, 70, 30), "JUNYA", 0.9),
               (_box(10, 50, 120, 68), "COMME des", 0.9), (_box(130, 51, 220, 69), "GARCONS", 0.9),
               ([[10, 120], [60, 90], [70, 105], [20, 135]], "MADE", 0.9),  # tilted: a line of its own
               ([[70, 115], [120, 85], [130, 100], [80, 130]], "IN", 0.9)]
    assert lr.group_lines(results) == ["JUNYA WATANABE", "COMME des GARCONS", "IN", "MADE"]
    assert lr.group_lines([(None, "A", 0.9), (None, "B", 0.9)]) == ["A", "B"]  # no boxes: order kept
    assert lr.group_lines([]) == []
    # A label photographed about 12 degrees off: EasyOCR returns tilted polygons (and an upright box for 'des').
    tilted = [([[171, 113], [282, 138], [273, 170], [162, 146]], "COMME", 0.9),
              ([[274, 142], [318, 142], [318, 172], [274, 172]], "des", 0.9),
              ([[324, 145], [467, 175], [458, 211], [315, 182]], "GARCONS", 0.9),
              ([[146, 145], [241, 161], [234, 195], [139, 180]], "JUNYA", 0.9),
              ([[244, 163], [405, 199], [397, 231], [236, 195]], "WATANABE", 0.9),
              ([[402, 195], [474, 211], [465, 243], [394, 228]], "MAN", 0.9)]
    assert lr.group_lines(tilted) == ["COMME des GARCONS", "JUNYA WATANABE MAN"]
    assert lr.read_text(lr.group_lines(results))["brand"] == "Junya Watanabe"
    split = lr.read_text(["JUNYA", "WATANABE MAN", "COMME des GARCONS"])  # one box per word: no join,
    assert split["brand"] is None and "possibly a Junya Watanabe label" in split["evidence"]  # and not CDG
    assert split["brand_candidates"]["Comme des Garcons"] == lr.WEAK


def test_no_text_boxes():
    class Empty(FakeTwoPass):
        def detect(self, arr):
            return [[]], [[]]

    assert lr.ocr_passes(Image.new("RGB", (20, 20)), Empty([], [])) == {"rotated": [], "upright": [], "turn": 0}


class FakeOriented:
    """A Junya label photo whose orientation the fake can tell: a white pixel marks the label's bottom-left
    corner. Taller than wide = sideways (tall word boxes, read upright only as junk); wide with the mark at the
    bottom left = upright; otherwise upside down, which the rotated pass reads box by box (words reversed)."""

    LINES = ["JUNYA WATANABE", "COMME des GARCONS"]

    def __init__(self):
        self.calls = []

    @staticmethod
    def state(arr):
        if arr.shape[0] > arr.shape[1]:
            return "sideways"
        return "upright" if arr[-1, 0, 0] > 128 else "upside down"

    def detect(self, arr):
        self.calls.append(("detect", self.state(arr)))
        box = [0, 10, 0, 60] if self.state(arr) == "sideways" else [0, 60, 0, 10]
        return [[box, box]], [[]]

    def recognize(self, arr, horizontal, free, rotation_info=None, batch_size=1):
        state = self.state(arr)
        self.calls.append(("recognize", state, rotation_info))
        if state == "upright":
            texts = [(t, 0.9) for t in self.LINES]
        elif rotation_info:  # each box turned on its own: words right, but one box per word
            texts = [("GARCONS", 0.8), ("JUNYA", 0.8)]
        else:
            texts = [("~", 0.1), ("3", 0.2)]
        return [(None, t, c) for t, c in texts]


def test_sideways_photo_is_turned_before_reading():
    assert lr.tall_share([[0, 10, 0, 60], [0, 60, 0, 10]]) == 0.5 and lr.tall_share([]) == 0.0
    assert lr.tall_share([[[0, 0], [10, 0], [10, 60], [0, 60]]]) == 1.0  # corner points
    photo = Image.new("RGB", (40, 120))  # the label turned 90 degrees clockwise: its bottom-left is top-left
    photo.putpixel((0, 0), (255, 255, 255))
    reader = FakeOriented()
    passes = lr.ocr_passes(photo, reader)
    assert passes == {"rotated": FakeOriented.LINES, "upright": FakeOriented.LINES, "turn": 90}
    assert [c[:2] for c in reader.calls] == [("detect", "sideways"), ("recognize", "sideways"), ("detect", "upright"),
                                             ("recognize", "upright"), ("detect", "upside down"),
                                             ("recognize", "upside down"), ("recognize", "upright")]
    assert lr.read_label(photo, reader=FakeOriented())["brand"] == "Junya Watanabe"
    assert lr.read_text(["GARCONS", "JUNYA"])["brand"] is None  # what the photo as taken gives


def test_upside_down_photo_is_turned_before_reading():
    photo = Image.new("RGB", (120, 40))  # the label's bottom-left corner is now at the top right
    photo.putpixel((119, 0), (255, 255, 255))
    reader = FakeOriented()
    passes = lr.ocr_passes(photo, reader)
    assert passes["turn"] == 180 and passes["upright"] == FakeOriented.LINES
    assert lr.read_label(photo, reader=FakeOriented())["brand"] == "Junya Watanabe"


def test_read_label_inputs(tmp_path):
    path = tmp_path / "label.png"
    Image.new("RGB", (60, 30), "white").save(path)
    big = Image.new("RGB", (3000, 1000), "white")
    reader = FakeReadtext(["JUNYA WATANABE"])
    r = lr.read_label([path, str(path), big, np.zeros((30, 50, 3), np.uint8)], reader=reader)
    assert r["brand"] == "Junya Watanabe" and r["text"] == ["JUNYA WATANABE"] * 4
    assert [c[0] for c in reader.calls] == [(30, 60, 3), (30, 60, 3), (lr.MAX_SIDE // 3, lr.MAX_SIDE, 3), (30, 50, 3)]
    assert all(c[1] == [90, 180, 270] for c in reader.calls)
    assert big.size == (3000, 1000)  # the caller's image is not resized in place
    single = lr.read_label(Image.new("L", (40, 20)), reader=FakeReadtext(["UNDERCOVER"]))
    assert single["brand"] == "Undercover"


class FakePerPhoto:
    """readtext() that returns each photo's own text, told apart by the photo's width."""

    def __init__(self, texts_by_width):
        self.texts_by_width = texts_by_width

    def readtext(self, arr, rotation_info=None):
        return [(None, t, 0.9) for t in self.texts_by_width[arr.shape[1]]]


@pytest.mark.parametrize("care,brand", [
    (["COMME des GARCONS CO.,LTD.", "AD2009", "MADE IN JAPAN"], "Comme des Garcons"),
    (["COMME des GARCONS", "D-TK9210", "MADE IN JAPAN"], "Comme des Garcons"),
    (["COMME des GARCONS CO.,LTD.", "JE-T012", "AD2009"], "Junya Watanabe"),  # the line letter still decides
])
def test_care_tag_photo_does_not_weaken_the_main_label(care, brand):
    main = ["COMME des GARCONS"]
    reader = FakePerPhoto({50: main, 60: care})
    photos = [Image.new("RGB", (50, 20)), Image.new("RGB", (60, 20))]
    assert lr.read_label(photos, reader=reader)["brand"] == brand  # the wordmark on its own photo decides
    if brand == "Comme des Garcons":
        assert lr.read_text(main + care)["brand"] is None  # one photo of both: CDG or Junya, so it abstains
    assert lr.read_label(photos[1:], reader=reader)["brand"] == (None if brand == "Comme des Garcons" else brand)


def test_partial_house_name_without_a_care_tag_is_left_alone():
    r = lr.read_text(["COMME des GA"])  # a cut-off wordmark: 10 of 15 letters, no care tag anywhere
    assert r["brand"] is None and r["brand_candidates"]["Comme des Garcons"] == pytest.approx(10 / 15, abs=1e-4)
    assert "care tag" not in r["evidence"]


def test_photo_inputs_edge_cases(tmp_path):
    rgba = Image.new("RGBA", (20, 10), (0, 0, 0, 0))  # transparent background, one opaque black pixel
    rgba.putpixel((3, 3), (0, 0, 0, 255))
    out = np.asarray(lr._to_pil(rgba))
    assert out[0, 0].tolist() == [255, 255, 255] and out[3, 3].tolist() == [0, 0, 0]
    path = tmp_path / "rgba.png"
    rgba.save(path)
    assert np.asarray(lr._to_pil(path))[0, 0].tolist() == [255, 255, 255]
    assert np.asarray(lr._to_pil(np.full((4, 5, 3), 0.5, np.float32)))[0, 0].tolist() == [128] * 3
    assert np.asarray(lr._to_pil(np.full((4, 5, 3), 200.0)))[0, 0].tolist() == [200] * 3
    exif = Image.Exif()
    exif[0x0112] = 6  # EXIF orientation: shown turned 90 degrees clockwise
    turned = tmp_path / "phone.jpg"
    Image.new("RGB", (40, 30), "white").save(turned, exif=exif)
    assert lr._to_pil(turned).size == (30, 40)
    reader = FakeTwoPass(["X"], ["X"])
    for tiny in (Image.new("RGB", (0, 0)), Image.new("RGB", (1, 1)), Image.new("RGB", (2000, 5))):
        assert lr.ocr_passes(tiny, reader) == {"rotated": [], "upright": [], "turn": 0}
    assert reader.calls == []  # never handed to the detector
    assert lr.read_label([Image.new("RGB", (0, 0))], reader=reader)["brand"] is None


def test_read_label_creates_no_reader_without_images(monkeypatch):
    monkeypatch.setattr(lr, "get_reader", lambda gpu=False: pytest.fail("reader created"))
    assert lr.read_label([])["text"] == [] and lr.read_label(None)["brand"] is None


def test_default_reader_is_created_lazily_and_cached(monkeypatch):
    made = []

    class Reader:
        def __init__(self, langs, gpu, verbose):
            made.append((langs, gpu, verbose))

        def readtext(self, arr, rotation_info=None):
            return [(None, "RAF SIMONS", 0.9)]

    monkeypatch.setitem(sys.modules, "easyocr", types.SimpleNamespace(Reader=Reader))
    lr._easyocr_reader.cache_clear()
    try:
        assert lr.read_label(Image.new("RGB", (40, 20)))["brand"] == "Raf Simons"
        assert lr.get_reader() is lr.get_reader(False) and made == [(["en"], False, False)]
        lr.get_reader(True)
        assert made[-1] == (["en"], True, False)
    finally:
        lr._easyocr_reader.cache_clear()


PROBS = {"Comme des Garcons": 0.62, "Junya Watanabe": 0.30, "Prada": 0.08}


def test_fuse_ocr_overrides_when_confident():
    brand, source, note = lr.fuse(PROBS, lr.read_text(["JUNYA WATANABE", "COMME des GARCONS"]))
    assert (brand, source) == ("Junya Watanabe", "ocr") and "overriding" in note
    brand, source, note = lr.fuse(PROBS, lr.read_text(["COMME des GARCONS"]))
    assert (brand, source) == ("Comme des Garcons", "ocr") and "agrees" in note


@pytest.mark.parametrize("ocr", [None, {}, lr.read_text([]), lr.read_text(["Y's"]),
                                 {"brand_candidates": {"Prada": 0.9, "Junya Watanabe": 0.9}}])
def test_fuse_falls_back_to_the_image_model(ocr):
    assert lr.fuse(PROBS, ocr)[:2] == ("Comme des Garcons", "image")


def test_fuse_threshold_and_classes():
    weak = {"brand_candidates": {"Prada": 0.7, "Junya Watanabe": 0.2}}
    assert lr.fuse(PROBS, weak)[1] == "image"
    assert lr.fuse(PROBS, weak, threshold=0.6)[:2] == ("Prada", "ocr")
    outside = {"brand_candidates": {"ZARA": 1.0}}
    brand, source, note = lr.fuse(PROBS, outside)
    assert (brand, source) == ("Comme des Garcons", "image") and "not one of" in note
    assert lr.fuse({}, lr.read_text(["PRADA"]))[:2] == ("Prada", "ocr")
    assert lr.fuse({}, None)[:2] == (None, "image")


def test_decide_ties_abstain():
    assert lr.decide({"A": 0.9, "B": 0.9}) is None
    assert lr.decide({"A": 0.9, "B": 0.5}) == "A" and lr.decide({"A": 0.7}) is None and lr.decide({}) is None


def _synthetic_module():
    spec = importlib.util.spec_from_file_location("synthetic_labels", REPO_ROOT / "scripts" / "synthetic_labels.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_synthetic_label_text_decodes_to_its_truth():
    """The benchmark's ground truth and the parsers agree on the printed text (perfect OCR); the only
    misses are the labels that name no house (Margiela grid and season label, the "Y's" mark), and the
    season label is not dated either: without the house its French text is generic."""
    synthetic = _synthetic_module()
    specs = synthetic.make_specs(0)
    assert synthetic.make_specs(0) == specs and len(synthetic.jobs(specs)) == 228 + 48  # + every label turned once
    unnamed, undated = [], []
    for s in specs:
        r = lr.read_text(s["lines"])
        if r["brand"] is None:
            unnamed.append(s["lines"][0])
        else:
            assert r["brand"] == s["brand"], s
        date = r["date"] or {}
        if s["unique"] and not date:
            undated.append(s["lines"][0])
        elif s["unique"]:
            assert date["season"] == s["season"], s
        elif s["season"]:
            assert s["season"] in date["candidates"] and date["season"] is None, s
        else:
            assert date.get("season") is None, s
    assert unnamed == ["0 1 2 3 4 5 6 7 8 9", "Y's", "COLLECTION"] and undated == ["COLLECTION"]


def _perfect_records(synthetic, seed, per_cell):
    """Benchmark records as if OCR read every label's printed text (the reader turning turned photos back)."""
    specs = synthetic.make_specs(seed)
    todo = synthetic.jobs(specs, per_cell)
    recs = [synthetic.record(specs[i], c, s, {"rotated": [], "upright": specs[i]["lines"], "turn": (360 - t) % 360}, t)
            for i, c, s, t in todo]
    return specs, todo, recs


def test_benchmark_sets_jobs_and_table(tmp_path, monkeypatch):
    synthetic = _synthetic_module()
    dev, held = synthetic.SETS["development"], synthetic.SETS["heldout"]
    assert dev["seed"] == 0 and held["seed"] not in (0, 1, 2) and dev["out"] != held["out"]  # 1, 2 were looked at
    results = {}
    for name, cfg in synthetic.SETS.items():
        specs, todo, recs = _perfect_records(synthetic, cfg["seed"], cfg["per_cell"])
        turned = [t for *_, t in todo if t]
        assert len(turned) == len(specs) and set(turned) == set(synthetic.TURNS)  # every label turned once
        assert len(todo) == 2 * len(specs) + 18 * sum(cfg["per_cell"].values())
        summary = synthetic.summarize(recs, specs)
        assert summary["orientation"]["turned"] == {"n": len(specs), "turned_back": 1.0}
        assert summary["turned"]["brand"]["n"] == len(specs) and summary["clean"]["brand"]["n"] == len(specs)
        results[name] = {"config": {"seed": cfg["seed"]}, "n_images": len(recs), **summary}
    monkeypatch.setattr(synthetic, "TABLE", tmp_path / "ocr_synthetic.tex")
    synthetic.write_table(results)
    tex = synthetic.TABLE.read_text()
    assert "\\begin{table*}" in tex and "Development (seed 0, 276 images)" in tex and "Held-out (seed 3, 150 images)" in tex
    assert "were developed" in tex and "read once with the final rules" in tex and "$n$ dated" in tex
    assert tex.count("Turned $") == 3 and tex.count("\\\\") == len(synthetic.TABLE_ROWS) + 3
    synthetic.write_table({"development": results["development"], "heldout": None})  # held-out not run yet
    assert "\\begin{table}" in synthetic.TABLE.read_text() and "Held-out" not in synthetic.TABLE.read_text()


@pytest.mark.parametrize("argv", [["--seed", "2", "--set", "heldout"], ["--per-cell", "1", "2"], ["--tag", "x"],
                                  ["--seed", "1", "--out", "outputs/results/synthetic_labels/ocr_benchmark.json"]])
def test_benchmark_cli_never_overwrites_the_report_sets(argv, monkeypatch):
    synthetic = _synthetic_module()
    monkeypatch.setattr(sys, "argv", ["synthetic_labels.py", *argv])
    monkeypatch.chdir(REPO_ROOT)
    with pytest.raises(SystemExit):
        synthetic.main()


def test_benchmark_ocr_checkpoint_resumes(tmp_path, monkeypatch):
    synthetic = _synthetic_module()
    specs = synthetic.make_specs(0)
    todo = synthetic.jobs(specs)[:5]
    monkeypatch.setattr(synthetic, "CHECKPOINT_EVERY", 2)
    monkeypatch.setattr(synthetic, "image_for", lambda spec, c, s, seed, t=0: Image.new("RGB", (60 + spec["id"], 20)))

    class Dies(FakeReadtext):
        def readtext(self, arr, rotation_info=None):
            if len(self.calls) == 3:
                raise KeyboardInterrupt  # the run is killed while reading the 4th photo
            return super().readtext(arr, rotation_info)

    partial = tmp_path / "run.partial.json"
    monkeypatch.setattr(synthetic.label_reader, "get_reader", lambda gpu=False: Dies(["PRADA"]))
    with pytest.raises(KeyboardInterrupt):
        synthetic.ocr_all(todo, specs, 0, {}, partial)
    assert len(json.loads(partial.read_text())["reads"]) == 2  # checkpointed after the 2nd photo
    fresh = FakeReadtext(["PRADA"])
    monkeypatch.setattr(synthetic.label_reader, "get_reader", lambda gpu=False: fresh)
    passes, ocr = synthetic.ocr_all(todo, specs, 0, {}, partial)
    assert len(fresh.calls) == 3 and ocr["resumed_reads"] == 2 and ocr["fresh_reads"] == 5  # only the rest read
    assert all(p["rotated"] == ["PRADA"] for p in passes)
    reused, ocr = synthetic.ocr_all(todo, specs, 0, {j: p for j, p in zip(todo, passes)}, tmp_path / "other.json")
    assert ocr["reused_reads"] == 5 and ocr["fresh_reads"] == 0 and reused == passes


@pytest.mark.parametrize("lines", [
    ["DRESS SHIRT", "100% COTTON", "ART. 512345", "MADE IN PORTUGAL"], ["T SHIRT", "S12345", "MADE IN ITALY"],
    ["COLLECTION", "AUTOMNE HIVER 1995"], ["MADE IN USA", "RN 104950", "100% COTTON"], ["PRADA", "DRESS SHIRT", "S12345"],
    ["UNDERCOVER", "B83 W64 H91", "MADE IN JAPAN"], ["UNDERCOVER", "M65 FIELD JACKET"], ["MARELLA", "2014 02"],
])
def test_generic_tags_give_no_date(lines):
    r = lr.read_text(lines)
    assert r["date"] is None and r["era"] is None and "date:" not in r["evidence"], r["evidence"]


def test_date_brand_hint_names_the_house_whose_code_was_read():
    # With no brand read every house's parser runs; the date still names the house whose system decoded it,
    # which the demo compares with the final brand (inference.date_fits_brand).
    assert lr.read_text(["GD-T036", "AD2009"])["date"]["brand_hint"] == "Comme des Garcons"
    assert lr.read_text(["JE-T012", "AD2009"])["date"]["brand_hint"] == "Junya Watanabe"
    assert lr.read_text(["UCX4204-1"])["date"]["brand_hint"] == "Undercover"
    assert lr.read_text(["Maison Margiela", "2016 01"])["date"]["brand_hint"] == "Maison Margiela"
    shirt = lr.read_text(["COMME des GARCONS SHIRT", "S25102", "MADE IN FRANCE"])
    assert shirt["date"]["season"] == "SS2017" and shirt["date"]["brand_hint"] == "Comme des Garcons"


def test_garment_type_from_label_text():
    gt = lr.garment_type_from_text
    assert gt(["PRODUCT: T-SHIRT"])["category"] == "TOPS"
    found = gt(["ПРОДУхТ @УТБОЛ*А"])  # EasyOCR's Russian reading of a Margiela care tag's "ПРОДУКТ: ФУТБОЛКА"
    assert found["category"] == "TOPS" and found["matched"] == "футболка" and found["score"] >= lr.TYPE_MATCH
    assert gt(["Maison Margiela", "Veste"])["category"] == "JACKETS & COATS"
    assert gt(["SHIRT"])["category"] == "SHIRTS"
    # Sub-line names are not garment types: COMME des GARCONS SHIRT also makes T-shirts.
    assert gt(["COMME des GARCONS SHIRT"]) is None and gt(["COMME dcs GARCONS = ShirT", "M"]) is None
    for text in (["100% COTTON", "MADE IN ITALY"], ["STOP"], ["Topshop"], ["COATED"], ["FZ-T002"],
                 ["THE FABRIC MAY SHRINK, EXPAND OR TWIST"]):
        assert gt(text) is None, text
    assert gt(["T-SHIRT"], categories=["PANTS"]) is None  # only the model's categories


@pytest.mark.parametrize("lines, subline", [
    (["PLAY COMME des GARCONS", "AZ-T108"], "Play"),
    (["COMME des GARÇONS SHIRT", "FZ-T002"], "Shirt"),
    (["COMME des GARCONS", "FZ-T002"], "Shirt"),  # SHIRT's post-2021 line letter F
    (["COMME des GARCONS HOMME PLUS", "PJ-T001 AD2019"], "Homme Plus"),
    (["MM6 MAISON MARGIELA"], "MM6"),
    (["COMME des GARCONS", "DRESS SHIRT"], None),  # a care word, not the line's label
    (["COMME des GARCONS", "SZ-T028", "AD2025"], None),  # S codes are not SHIRT's alone; AD is not line A
    (["Yohji Yamamoto", "HW-H09-100"], None),
])
def test_subline_is_read_only_from_the_line_name_or_an_unambiguous_line_letter(lines, subline):
    assert lr.read_text(lines)["subline"] == subline


def test_subline_comme_des_garcons_comme_des_garcons():
    assert lr.read_text(["COMME des GARCONS COMME des GARCONS"])["subline"] == "Comme des Garcons Comme des Garcons"
    assert lr.read_text(["ISSEY MIYAKE", "MADE IN JAPAN"])["subline"] is None
