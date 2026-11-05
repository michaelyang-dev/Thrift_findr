"""Date-code parsers against the label and listing examples quoted in configs/brand_eras.yaml.

Expected seasons are the museum or listing seasons the yaml gives with each code; where the yaml gives a
code without a season, the expectation is derived from the yaml's own tables and marked so. Examples the
yaml itself flags as inconsistent are tested as such (with a note) rather than forced to fit.
"""

import json

import pytest

from thriftfindr import datecodes as dc

# Code + AD year: one season (AW goods carry the same AD year, SS goods the previous one).
CDG_WITH_AD = [
    ("GD-T036 AD2009", "FW2009"), ("PE-B041 AD2009", "SS2010"), ("HG-B030 AD2010", "SS2011"),  # listing: 11SS
    ("PN-N025 AD2014", "FW2014"), ("HN-N011 AD2014", "FW2014"),  # listings: 14AW
    ("GO-P001 AD2014", "SS2015"),  # no season in the yaml: from the cycle-2 table
    ("DO-J072 AD2014", "SS2015"), ("TQ-T011 AD2015", "SS2016"),  # listings: 15SS, 16SS
    ("HS-P050 AD2016", "SS2017"), ("HG-T029 AD2010", "SS2011"),  # Truss photo, no season: from the table
    ("WK-P029 AD2003", "FW2003"),  # Truss photo: K = AW2003 (first series, pairs)
    ("PQ-J053 AD2005", "SS2006"),  # Truss photo: Q = SS2006
    ("PC-T018 AD2008", "SS2009"), ("PF-J085 AD2010", "FW2010"), ("PG-B034 AD2010", "SS2011"),
    ("PA-B018 AD2017", "SS2018"), ("PA-P004 AD2017", "SS2018"), ("PB-P028 AD2018", "FW2018"),
    ("GD-T045 AD2019", "FW2019"), ("DD-C005 AD2019", "FW2019"), ("RE-C002 AD2019", "SS2020"),
    ("RG-O008 AD2020", "SS2021"), ("PG-J053 AD2020", "SS2021"), ("GI-P001 AD2021", "SS2022"),
    ("TJ-N032 AD2022", "FW2022"), ("RL-P004 AD2023", "FW2023"), ("GO-B019 AD2024", "SS2025"),
    ("HN-P011 AD2024", "FW2024"), ("PO-T008 AD2024", "SS2025"), ("PP-J043 AD2025", "FW2025"),
    ("DC-N101 AD2018", "SS2019"), ("DI-B023 AD2021", "SS2022"),
]

# Code without AD year: the listing season must be one of the candidates (one per letter cycle).
CDG_LETTER_ONLY = [
    ("GE-O007", "SS2002"),  # NGV SS2002 'Ethnic Couture' dress
    ("GL-T043", "FW2013"), ("GR-N006", "FW2016"), ("PS-T058", "SS2017"), ("GQ-T037", "SS2006"),
    ("PC-P057", "FW2001"), ("PM-J034", "SS2004"), ("PM-P057", "SS2004"), ("PN-J004", "FW2004"),
    ("PO-J014", "SS2005"), ("PR-J062", "FW2006"), ("PS-B043", "SS2007"), ("PS-T209", "SS2007"),
    ("PA-P026", "SS2008"), ("PB-N020", "FW2008"), ("PC-N024", "SS2009"), ("PC-T056", "SS2009"),
    ("PD-T005", "FW2009"), ("PE-P041", "SS2010"), ("PL-J012", "FW2013"), ("PM-J029", "SS2014"),
    ("PO-P085", "SS2015"), ("GF-J028", "FW2020"), ("GK-O010", "SS2023"), ("PD-P042", "FW2019"),
    ("PE-N016", "SS2020"), ("PE-B502", "SS2020"), ("PE-J026", "SS2020"), ("PF-J046", "FW2020"),
    ("PF-N021", "FW2020"), ("PH-J001", "FW2021"), ("PH-T022", "FW2021"), ("PI-T032", "SS2022"),
    ("PI-P030", "SS2022"), ("PI-B026", "SS2022"), ("PJ-J038", "FW2022"), ("PJ-N007", "FW2022"),
    ("PK-T014", "SS2023"), ("PK-T013", "SS2023"), ("PL-B025", "FW2023"), ("PM-N001", "SS2024"),
    ("PM-J055", "SS2024"), ("PM-B022", "SS2024"), ("PN-J030", "FW2024"), ("PN-J050", "FW2024"),
    ("PN-P038", "FW2024"), ("PO-T002", "SS2025"), ("PO-T033", "SS2025"), ("PP-P043", "FW2025"),
]

# Pre-2001 hyphenated codes with AD year: digit 0 = AW (AD N -> AW N), 1 = SS (AD N -> SS N+1).
PRE2001_WITH_AD = [
    ("GS-04063S AD2000", "FW2000"),  # listing: 2000AW
    ("PV-110010 AD1991", "SS1992"), ("GJ-110710 AD1991", "SS1992"),  # bazzstore: = SS1992
    ("PT-050200 AD1992", "FW1992"), ("PB-100280 AD1995", "SS1996"), ("PJ-04086S AD1998", "FW1998"),
    ("HT-080270 AD1992", "FW1992"),  # listing: 92AW
    ("tj-04034m AD1993", "FW1993"), ("TS-100040 AD1997", "SS1998"),
    ("EJ-10006M AD 1997", "SS1998"), ("EO-10054M AD 1997", "SS1998"),  # NGV SS1998, AD 1997 on the reverse
    ("XJ-01079L AD1999", "FW1999"),  # listing: AW1999 'Souvenir Kitsch'
    ("GP-05032M AD1988", "FW1988"), ("PC-040200 AD1996", "FW1996"), ("PJ-04057L AD1996", "FW1996"),
    ("PJ-10033 AD1997", "SS1998"), ("PT-100480 AD1997", "SS1998"), ("PJ-040910 AD1998", "FW1998"),
    ("PT-100470 AD1998", "SS1999"), ("FW-01033S AD1994", "FW1994"),  # SHIRT, '0 = AW1994'
]

UNDERCOVER = [  # formats 6 and 7 with the seasons the yaml's listings and retailers give
    ("UCP9202-1", "FW2015"), ("UCQ9216", "SS2016"), ("UCR1508-6", "FW2016"), ("UCT4892-1", "FW2017"),
    ("UCV4503-3", "FW2018"), ("UCV4802-4", "FW2018"), ("UCV4203-1", "FW2018"), ("UCX4204-1", "FW2019"),
    ("UCX4893-4", "FW2019"), ("UCX3801", "FW2019"), ("UCZ4204-1", "FW2020"), ("UCZ4201-2", "FW2020"),
    ("USZ4502-1", "FW2020"), ("UC1A4103-1", "SS2021"), ("UC1A4509-2", "SS2021"), ("UC2A4910-3", "FW2021"),
    ("UC1B4813", "SS2022"), ("UC2B4802", "FW2022"), ("UC2C4802", "FW2023"), ("UC2D4216-2", "FW2024"),
    ("UC2E4904-1", "FW2025"), ("UC1F1806", "SS2026"), ("US1A4401-2", "SS2021"), ("UC1F8F03", "SS2026"),
]

YOHJI = [  # [line][season letter]-[item][2 digits]-[3 digits]: the dated season must be a candidate
    ("FB-D09-614-1", "SS1995"), ("FB-J15-806-3", "SS2000"), ("HW-H09-100", "SS2018"), ("HN-P32-222", "SS2020"),
    ("HG-P59-100", "SS2022"), ("HE-J12-100", "FW2022"), ("HE-T04-170", "FW2022"), ("HJ-P19-100", "FW2023"),
    ("HP-B94-541-1", "SS2025"), ("HP-K41-194", "FW2011"),
]

# Text that must not produce a date (care-label boilerplate, other houses' tags, US/Canada numbers).
GENERIC = ["COMME des GARCONS CO.,LTD.", "MADE IN JAPAN", "100% COTTON", "POLYESTER 100%", "WOOL 80% NYLON 20%",
           "DRY CLEAN ONLY", "SIZE M", "FABRIQUE AU JAPON", "DO NOT BLEACH", "MADE IN ITALY", "PRADA MILANO",
           "RN 12345", "RN12345", "CA 01234", "HELMUT LANG NEW YORK", "ISSEY MIYAKE INC.", "MAIN: 100% WOOL",
           "LINING: 100% CUPRO", "SIZE 2", "IT 46", "S29AM0093", "STAFF INTERNATIONAL S.P.A.", "ART. 123456",
           "STYLE NO. 12345", "SILK 100%", "TOP 100", "UNDERCOVER", "JUNYA WATANABE", "Yohji Yamamoto", "MM6"]


@pytest.mark.parametrize("text,season", CDG_WITH_AD)
def test_cdg_code_with_ad_year(text, season):
    r = dc.parse(text)
    assert r.season == season and r.year == int(season[2:]) and r.candidates == [season]
    assert r.confidence == dc.CONFIDENCE["high"]


@pytest.mark.parametrize("text,season", CDG_LETTER_ONLY)
def test_cdg_letter_without_ad_lists_every_cycle(text, season):
    r = dc.parse(text)
    assert season in r.candidates and r.season is None and r.year is None and len(r.candidates) == 3  # one per cycle


def test_first_series_pairs_can_name_the_other_half_year():
    # In AW2001-AW2003 letters come in pairs (C/D = AW2001), so C is also SS2009 and SS2019 in the later cycles.
    assert dc.parse("PC-P057").candidates == ["FW2001", "SS2009", "SS2019"]
    assert dc.parse("PC-P057 AD2001").season == "FW2001" and dc.parse("PC-N024 AD2008").season == "SS2009"


@pytest.mark.parametrize("text,season", PRE2001_WITH_AD)
def test_pre2001_code_with_ad_year(text, season):
    r = dc.parse(text)
    assert r.season == season
    assert r.era_class == ("1988-2000" if int(season[2:]) <= 2000 else "2001-2007")


@pytest.mark.parametrize("text,half,dated", [("GO-04021M", "FW", "FW1993"), ("ES-10017M", "SS", "SS1995"),
                                             ("ET100160", "SS", "SS1983"), ("XJ-07068M", "FW", "FW1999")])
def test_pre2001_code_without_ad_gives_the_half_year_only(text, half, dated):
    r = dc.parse(["COMME des GARCONS", text])  # NGV: GO-04021M AW1993-94, ES-10017M (1995) SS, ET100160 SS1983;
    assert r.season is None and dated in r.candidates and {c[:2] for c in r.candidates} == {half}  # XJ: 1999AW
    assert r.confidence == dc.CONFIDENCE["medium"]
    assert dc.parse(text, brand="Comme des Garcons").candidates == r.candidates
    assert dc.parse(text) is None  # without an AD year or the house, two letters + six digits are not a code


def test_documented_inconsistencies_are_not_forced():
    # NGV's Noir AO-31010S (SS1990) has season digit 3, which fits no rule (yaml: "does not" fit).
    assert dc.parse("AO-31010S") is None
    # The yaml cites PJ-10067M with AD2001 as old-format; the AD N + 1 = SS N+1 rule makes it SS2002, i.e. a
    # 2001-production SS piece, while the yaml's narrative says the old format "runs through SS2001".
    assert dc.parse("PJ-10067M AD2001").season == "SS2002"
    # DI-J033 (Homme Deux, AD2021) was sold as 2021SS; the yaml notes the seller is wrong (I = SS2022).
    assert dc.parse("DI-J033 AD2021").season == "SS2022"


def test_cdg_letter_table():
    assert dc.cdg_letter_seasons("A") == [("SS", 2001), ("SS", 2008), ("SS", 2018)]
    assert dc.cdg_letter_seasons("D") == [("FW", 2001), ("FW", 2009), ("FW", 2019)]
    assert dc.cdg_letter_seasons("L") == [("FW", 2003), ("FW", 2013), ("FW", 2023)]
    assert dc.cdg_letter_seasons("M") == [("SS", 2004), ("SS", 2014), ("SS", 2024)]
    assert dc.cdg_letter_seasons("T") == [("FW", 2007), ("FW", 2017), ("FW", 2027)]  # 2027 predicted
    assert dc.cdg_letter_seasons("U") == dc.cdg_letter_seasons("Z") == []


def test_cdg_ad_year_rules():
    assert dc.parse("AD2009").candidates == ["FW2009", "SS2010"]  # AD alone: AW of that year or SS of the next
    assert dc.parse("AD2009").era_class == "2008-2017" and dc.parse("AD2017").era_class is None  # straddles
    # Only "SS made in the same year" fits: rare (note.com), and exactly what the next letter (F = FW2010)
    # misread as E looks like, so both seasons stay candidates.
    rare = dc.parse("GE-O007 AD2010")
    assert rare.season is None and rare.candidates == ["SS2010", "FW2010"] and rare.confidence < dc.CONFIDENCE["high"]
    clash = dc.parse("GD-T036 AD2012")  # D is never made in 2012
    assert clash.season is None and clash.confidence < dc.CONFIDENCE["high"] and "does not fit" in clash.note


@pytest.mark.parametrize("misread,ad,true", [("PM-N025", "AD2014", "FW2014"), ("TI-N032", "AD2022", "FW2022"),
                                             ("PE-J085", "AD2010", "FW2010"), ("PM-P695", "AD2004", "FW2004")])
def test_one_letter_misread_is_not_a_confident_wrong_season(misread, ad, true):
    # An FW letter read as the SS letter before it fits the AD year only as rare same-year SS production.
    r = dc.parse([misread, ad])
    assert r.season is None and true in r.candidates and r.confidence < 0.6


def test_disagreeing_codes():
    # One code read twice, once misread: the consistent readings share FW2014, rated by the better fit.
    both = dc.parse(["PM-N025", "PN-N025", "AD2014"])
    assert both.season == "FW2014" and both.confidence == dc.CONFIDENCE["high"]
    # A fitting code and one whose letter the AD year does not fit: the fitting one, at half confidence.
    r = dc.parse(["GL-T036", "GD-T036", "AD2009"])
    assert r.season == "FW2009" and r.confidence == dc.CONFIDENCE["high"] * dc.HALVED and "best fit" in r.note
    # Two equally good fits that disagree: both seasons, no single one.
    tie = dc.parse(["GD-T036", "GE-T036", "AD2009"])
    assert tie.season is None and tie.candidates == ["FW2009", "SS2010"] and "every equally good fit" in tie.note
    # The best-fitting code names the house: a Junya line letter misread on one pass.
    assert dc.parse(["JD-T036", "GL-T036", "AD2009"]).brand_hint == "Junya Watanabe"


def test_recall_fixes():
    assert dc.parse(["HI-S5OO", "AD2011"]).season == "SS2012"  # two O-for-0 in the digits: one glyph, free
    assert dc.parse(["HI-S5OO", "AD2011"]).season == dc.parse(["HI-S500", "AD2011"]).season
    assert dc.parse(["HI-S5ZZ", "AD2011"]) is None or dc.parse(["HI-S5ZZ", "AD2011"]).season is None  # 2 fixes
    assert dc.parse("COM. 58238/992").season == "FW1999"  # COMM. read with one M
    assert dc.parse(["MARTIN MARGIELA", "COM.   58238/992"]).season == "FW1999"  # and wide OCR spacing
    assert dc.parse("WWW.SHOP.COM") is None


def test_cdg_fixed_letters_and_lines():
    play = dc.parse("AZ-T066 AD2022")  # PLAY: fixed Z, only the AD year dates it
    assert play.season is None and play.candidates == ["FW2022", "SS2023"] and play.line.startswith("PLAY")
    assert dc.parse("VZ-T041 AD2025").candidates == ["FW2025", "SS2026"]
    assert dc.parse("OX-T005 AD2023").candidates == ["FW2023", "SS2024"]
    staple = dc.parse("PZ-K205")
    assert staple.candidates == [] and staple.line == "Homme Plus" and "staple" in staple.note
    assert dc.parse("UK-T012").season == "FW2003"  # MAN PINK (2003-AW2005) only fits K = AW2003
    assert dc.parse("FG-T012").season == "SS2021"  # SHIRT's F line exists from 2021


@pytest.mark.parametrize("text,brand", [("JE-T012 AD2009", "Junya Watanabe"), ("WK-P029 AD2003", "Junya Watanabe"),
                                        ("GD-T036 AD2009", "Comme des Garcons"), ("PN-N025 AD2014", "Comme des Garcons")])
def test_cdg_line_letter_names_the_house(text, brand):
    assert dc.parse(text).brand_hint == brand


@pytest.mark.parametrize("text", ["GD T036 AD 2009", "GDT036 AD2009", "GD-TO36 AD2009", "GD-T036 AD2O09",
                                  "6D-T036 AD2009", "GD–T036 AD2009", "gd-t036 ad2009", "GD-T036AD2009",
                                  "GD_T036 A.D.2009", "GD - T036  AD 2OO9"])
def test_ocr_noise_variants(text):
    assert dc.parse(text).season == "FW2009"


def test_noise_in_garment_and_digit_slots_and_split_lines():
    assert dc.parse("HG-8030 AD2010").season == "SS2011"  # B read as 8
    assert dc.parse("HG-B03O AD2010").season == "SS2011"  # 0 read as O
    assert dc.parse("GE-0007 AD2001").season == "SS2002"  # O (dress) read as 0; E with AD2001 = SS2002
    assert dc.parse(["GD-T036", "AD2009"]).season == "FW2009"  # code and AD year in separate boxes


def test_look_alikes_in_letter_slots():
    assert dc.parse("GS-04400S AD1989").season == dc.parse("GS-044005 AD1989").season == "FW1989"  # size S as 5
    assert dc.parse(["COMME des GARCONS SHIRT", "519989"]).season == "SS2011"  # SHIRT's S as 5
    assert dc.parse(["MARTIN MARGIELA", "COMM. 22760,0091"]).season == "SS2009"  # slash read as a comma


def test_shirt_codes_need_the_house_and_the_word_shirt():
    r = dc.parse(["COMME des GARCONS SHIRT", "S25102"])  # note.com: S25102 = SS2017
    assert r.season == "SS2017" and r.confidence == dc.CONFIDENCE["medium"]
    assert dc.parse(["COMME des GARCONS", "SHIRT", "S10068"]).season == "SS2002"  # bazzstore
    assert dc.parse(["S25102"]) is None and dc.parse(["SHIRT", "S10068"]) is None  # the bare word is not enough
    assert dc.parse(["COMME des GARCONS", "S25102"]) is None  # nor the house name without SHIRT


def test_d_tk9210_window():
    assert dc.parse("D-TK9210").year_range == (1984, 1998)
    r = dc.parse(["GO-04021M", "D-TK9210"])
    assert r.season is None and all(1984 <= int(c[2:]) <= 1998 for c in r.candidates)


@pytest.mark.parametrize("text,season", UNDERCOVER)
def test_undercover_formats_6_and_7(text, season):
    r = dc.parse(text)
    assert r.season == season and r.brand_hint == "Undercover" and r.confidence == dc.CONFIDENCE["high"]


@pytest.mark.parametrize("text,season", [("UCX42O4-1", "FW2019"), ("UCIA4103-1", "SS2021"), ("UC 2B 4802", "FW2022"),
                                         ("ucz4204-1", "FW2020"), ("UCZA4910-3", "FW2021"), ("UC2 84802", "FW2022")])
def test_undercover_noise(text, season):
    assert dc.parse(text).season == season


def test_undercover_eras_and_lines():
    assert dc.parse("UCP9202-1").era_class == "2015-2020" and dc.parse("UC1A4103-1").era_class == "2021-"
    assert dc.parse("USZ4502-1").line == "the Shepherd UNDERCOVER"


def test_undercover_older_formats_need_context():
    # Formats 1-5 come from one guide and look generic, so they are read only on an Undercover label.
    # The yaml gives no concrete codes for them: these follow its descriptions.
    assert dc.parse(["UNDERCOVER", "AB6W1234"]).season == "FW1996"  # 3rd = year digit, 4th = S/W
    assert dc.parse(["UNDERCOVER", "C12"]).season == "SS1999"  # irregular 1999-2004 letters: C = 99SS
    assert dc.parse(["UNDERCOVER", "B123"]).season == "FW2004"
    assert dc.parse(["UNDERCOVER", "6A1234"]).season == "FW2006"  # year digit + S/A
    assert dc.parse(["UNDERCOVER", "O4101"]).season == "SS2015"  # leading letter, O = SS2015
    assert dc.parse(["JOHN UNDERCOVER", "JUL4101"]).season == "FW2013"  # John: season letter third
    assert dc.parse(["J4101"], brand="Undercover").season == "FW2012"
    for text in (["AB6W1234"], ["C12"], ["6A1234"], ["J4101"]):
        assert dc.parse(text) is None


def test_margiela_season_labels():
    margiela = "Maison Margiela"
    assert dc.parse(["COLLECTION", "PRINTEMPS ETE", "1989"], brand=margiela).season == "SS1989"  # Truss photo
    assert dc.parse(["COLLECTION", "AUTOMNE HIVER", "1991-1992"], brand=margiela).season == "FW1991"  # Truss photo
    r = dc.parse("COLLECTION / AUTUMNE HIVER / 1990-91", brand=margiela)  # NGV's spelling
    assert r.season == "FW1990" and r.era_class == "1988-1996" and r.brand_hint == margiela
    assert dc.parse(["MAISON MARTIN MARGIELA", "COLLECTION", "AUTOMNE HIVER", "1991-1992"]).season == "FW1991"
    # The season label names no house, and its French is on other labels too: without Margiela context no date.
    assert dc.parse(["COLLECTION", "PRINTEMPS ETE", "1989"]) is None
    assert dc.parse(["MARIELA", "COLLECTION AUTOMNE HIVER 1991"]) is None  # one letter from MARGIELA is not it


@pytest.mark.parametrize("text,season", [("COMM. 01592/0042", "FW2004"),  # Truss: AW2004
                                         ("COMM. 12345/991", "SS1999"), ("COMM. 12345/992", "FW1999"),
                                         ("COMM. 12345/011", "SS2001"), ("COMM. 12345/0012", "FW2001"),
                                         ("COMM. 12345/0092", "FW2009"), ("COMM. 12345/00101", "SS2010"),
                                         ("C0MM. O1592/OO42", "FW2004")])
def test_margiela_comm_numbers(text, season):
    assert dc.parse(text).season == season


def test_margiela_year_half_code_needs_context():
    assert dc.parse("02CA/2014/14319 - 2014 02", brand="Maison Margiela").season == "FW2014"  # Truss 2014 label
    assert dc.parse(["Maison Margiela", "PARIS", "2016 01"]).season == "SS2016"
    assert dc.parse(["2014 02"]) is None


def test_margiela_label_cues():
    grid = dc.parse(["0 1 2 3 4 5 6 7 8 9", "10 11 12 13 14 15 16", "17 18 19 20 21 22 23"])
    assert grid.year_range == (1997, dc.LATEST) and grid.season is None and grid.brand_hint == "Maison Margiela"
    assert dc.parse(["0123456789", "10111213141516", "17181920212223"]).year_range[0] == 1997  # run together
    martin = dc.parse(["MAISON MARTIN MARGIELA", "PARIS"])
    assert martin.year_range == (1988, 2015) and martin.era_class is None
    renamed = dc.parse(["Maison Margiela", "PARIS"])  # the MARTIN cue must not fire on MAISON
    assert renamed.year_range == (2015, dc.LATEST) and renamed.era_class == "2015-"
    assert renamed.confidence == dc.CONFIDENCE["low"]
    assert dc.parse("D-HG1118").year_range == (1996, 1998)
    assert dc.parse(["MARGIELA", "KOKONOE CO.,LTD."]).year_range == (2000, 2001)
    # An exact code wins over a conflicting cue, which is reported as ignored.
    both = dc.parse(["Maison Margiela", "COMM. 01592/0042"])
    assert both.season == "FW2004" and "ignored" in both.note


@pytest.mark.parametrize("text,season", YOHJI)
def test_yohji_letters_list_the_dated_season(text, season):
    r = dc.parse(text)
    assert season in r.candidates and r.brand_hint == "Yohji Yamamoto" and r.era_class is None


def test_yohji_table():
    letters = dc.yohji_letters()
    seasons = [s for v in letters.values() for s in v]
    assert len(seasons) == 72 and len(set(seasons)) == 70  # SS1992-AW2026; AW22 and AW25 carry two letters
    assert letters["H"] == [("SS", 2019)] and dc.parse("HH-T01-100").season == "SS2019"  # H is used once
    assert "A" not in letters
    assert dc.parse("HE-J12-100").candidates == ["FW1995", "SS2002", "FW2008", "FW2022"]
    assert dc.parse("HP-K41-194").line == "Pour Homme"


def test_parse_dispatch():
    assert dc.parse(["PRADA", "MADE IN ITALY"], brand="Prada") is None  # no printed date system
    assert dc.parse("UCX4204-1", brand="Comme des Garcons") is None  # only that house's parser runs
    assert dc.parse("GD-T036 AD2009", brand="Junya Watanabe").season == "FW2009"  # Junya uses the CDG system
    best = dc.parse(["GD-T036 AD2009", "HW-H09-100"])  # the most specific evidence wins
    assert best.brand_hint == "Comme des Garcons" and best.season == "FW2009"
    assert dc.parse([]) is None and dc.parse("") is None


@pytest.mark.parametrize("text", GENERIC)
def test_no_date_from_generic_label_text(text):
    r = dc.parse([text])
    assert r is None or (r.season is None and not r.candidates)


def test_no_date_from_a_whole_generic_tag():
    assert dc.parse(GENERIC[:-4]) is None


# Strings that read like a house's code where it is not (review of the reader): SHIRT codes without the house,
# Margiela's season label without it, US RN numbers, order numbers, standards, all-digit numbers, a size row.
LOOKALIKES = ["DRESS SHIRT", "T SHIRT S12345", "SHIRT S12345", "ART. 512345", "COLLECTION AUTOMNE HIVER 1995",
              "PRINTEMPS ETE 1990", "RN 104950", "RN 123455", "RN-12345", "RN 0123", "RN# 52469", "NO 104520",
              "No. 104520", "STYLE NO 104520", "PO-12345", "PO 12345", "EN-14682", "IT 104050", "10123450",
              "31012340", "SIZE 0 2 4 6 8 10 12 14 16 18 20 22", "B83 W64 H91", "M65 FIELD JACKET", "2014 02"]


@pytest.mark.parametrize("text", LOOKALIKES)
def test_no_date_from_lookalikes(text):
    r = dc.parse([text])
    assert r is None or (r.season is None and not r.candidates and r.year_range is None), r


@pytest.mark.parametrize("lines", [
    ["DRESS SHIRT", "100% COTTON", "ART. 512345", "MADE IN PORTUGAL"], ["T SHIRT", "S12345", "MADE IN ITALY"],
    ["COLLECTION", "AUTOMNE HIVER 1995", "MADE IN FRANCE"], ["MADE IN USA", "RN 104950", "100% COTTON"],
    ["MADE IN ITALY", "RN 117040", "SIZE 2", "100% WOOL"], ["SHIRT", "STYLE W12345"],
])
def test_no_date_from_whole_lookalike_tags(lines):
    assert dc.parse(lines) is None


def test_context_only_formats_need_a_code_position():
    # Undercover formats 1-5 count only alone on their line or after a code word, never a bust size.
    assert dc.parse(["UNDERCOVER", "B83 W64 H91", "MADE IN JAPAN"]) is None
    assert dc.parse(["UNDERCOVER", "B83", "W64", "H91"]) is None
    assert dc.parse(["UNDERCOVER", "M65 FIELD JACKET", "MADE IN JAPAN"]) is None
    assert dc.parse(["UNDERCOVER", "STYLE No. C12"]).season == "SS1999"
    # The 0-23 grid needs consecutive numbers: a size row is not it.
    assert dc.is_grid(["0 1 2 3 4 5 6 7 8 9", "10 11 12 13 14 15 16", "17 18 19 20 21 22 23"])
    assert not dc.is_grid(["SIZE 0 2 4 6 8 10 12 14 16 18 20 22"])
    # Real codes with RN / NO / PO-like prefixes keep their letters: PO-T008 is Homme Plus, season O.
    assert dc.parse("PO-T008 AD2024").season == "SS2025" and dc.parse("RN-O008 AD2014").season == "FW2014"
    # On a CDG-house tag an abbreviation-shaped code is a code: the garment letter O read as 0.
    assert dc.parse(["PO-0879", "AD2004"]).season == "SS2005" and dc.parse(["RN-0008", "AD2014"]).season == "FW2014"
    assert dc.parse(["COMME des GARCONS CO.,LTD.", "PO-0879"]).candidates == ["SS2005", "SS2015", "SS2025"]
    assert dc.parse(["RN 0123"]) is None and dc.parse(["NO 0123", "MADE IN USA"]) is None  # without the house


def test_era_classes_from_the_yaml():
    classes = dc.proposed_classes()
    assert [c[0] for c in classes["Comme des Garcons"]] == ["pre-1988", "1988-2000", "2001-2007", "2008-2017", "2018-"]
    assert dc.era_class("Comme des Garcons", (2027, 2027)) == "2018-"  # the last class is open-ended
    assert dc.era_class("Junya Watanabe", (2010, 2010)) == "2008-2017"  # Junya follows the CDG system
    assert dc.era_class("Maison Margiela", (2009, 2014)) == "2009-2014"
    assert dc.era_class("Undercover", (2014, 2015)) is None
    assert dc.era_class("Prada", (2015, 2015)) is None


def test_result_is_json_serialisable():
    d = dc.parse("GD-T036 AD2009").to_dict()
    assert json.loads(json.dumps(d))["season"] == "FW2009"
    assert set(d) >= {"brand_hint", "year", "year_range", "season", "era_class", "evidence", "confidence"}
    assert d["evidence"] == ["GD-T036", "AD2009"]
