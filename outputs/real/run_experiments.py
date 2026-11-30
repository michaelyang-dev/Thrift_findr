"""Real-photo experiments for the final presentation (reproducible; outputs are git-ignored).

Run from the repo root:  PYTHONPATH=src .venv/bin/python outputs/real/run_experiments.py
Uses the unchanged ThriftFindr pipeline (default checkpoint selection, as app/app.py and scripts/eval_real.py).
Conditions per garment: photos only; + brand (neck) label; + brand label + care tag. Each is run on the photos
as shot and on upright copies (the as-shot files store no EXIF rotation, so the pipeline sees them rotated).
Writes outputs/real/experiments.json (every prediction in full, plus settings) and prints a summary.
Original filenames: data/real/photo_map.csv.
"""
import json
import warnings
from pathlib import Path

from PIL import Image

from thriftfindr.inference import ThriftFindr, open_image

IMG = Path("data/real/images")
OUT = Path("outputs/real/experiments.json")
GARMENTS = {
    "cdg-001": {
        "category": "TOPS", "label": ["cdg-001_label.jpg"], "care": ["cdg-001_care.jpg"],
        "photos": {"as_shot": ["cdg-001_front.jpg"]},  # already upright
    },
    "cdgshirt-002": {
        "category": "TOPS", "label": ["cdgshirt-002_label.jpg"], "care": ["cdgshirt-002_care.jpg"],
        "photos": {"as_shot": ["cdgshirt-002_front.jpg"], "upright": ["cdgshirt-002_front_upright.jpg"]},
    },
    "junya-003": {
        "category": "TOPS", "label": ["junya-003_label.jpg"], "care": [],  # no care-tag photo
        "photos": {"as_shot": ["junya-003_front.jpg", "junya-003_back.jpg"],
                   "upright": ["junya-003_front_upright.jpg", "junya-003_back_upright.jpg"]},
    },
}
LABEL_ONLY = {"margiela-004": ["margiela-004_care.jpg"]}  # care tag with no garment photo: label reader only


def main() -> None:
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        tf = ThriftFindr()
    out = {"settings": tf.settings(), "init_warnings": [str(x.message) for x in w], "garments": {},
           "label_only": {}}
    for gid, g in GARMENTS.items():
        conds = {"photos_only": [], "plus_brand_label": g["label"]}
        if g["care"]:
            conds["plus_brand_label_and_care_tag"] = g["label"] + g["care"]
        out["garments"][gid] = {}
        for orient, photos in g["photos"].items():
            for cond, labels in conds.items():
                r = tf.predict([IMG / p for p in photos], g["category"], [IMG / l for l in labels], top_k=9,
                               n_comparables=5)
                r["inputs"] = {"garment_photos": photos, "label_photos": labels, "category": g["category"]}
                out["garments"][gid][f"{orient}/{cond}"] = r
                f = r["final"]
                print(f"{gid:13s} {orient:8s} {cond:30s} brand {f['brand']} ({f['brand_source']}, image top "
                      f"{r['brand'][0]['name']} {100 * r['brand'][0]['prob']:.1f}%) | season {f['season']} "
                      f"({f['season_source']}) | year {f['year']} ({f['year_source']}) | ${f['price']:.0f} "
                      f"[{r['price']['low']:.0f}-{r['price']['high']:.0f}]")
    from thriftfindr import label_reader
    for lid, files in LABEL_ONLY.items():
        res = label_reader.read_label([open_image(IMG / f) for f in files], brands=list(tf.classes["brand"]),
                                      gpu=False)
        out["label_only"][lid] = {"label_photos": files, "ocr": res}
        print(lid, "label reader only:", res.get("brand"), res.get("date"))
    OUT.write_text(json.dumps(out, indent=1, default=str))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
