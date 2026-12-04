"""Our own garments, used the way a reseller would: no typing, just photos.

Test 1, two photos (front + neck label), one prediction: the app predicts the garment type from the photo, the
brand (read on the label when it can), the season, and the retail price, with comparables narrowed to the
label's brand.
Test 2, one photo (the care label) for every prediction: the label reader gives the brand and any date, a
Russian + English reading of the tag gives the garment type, and the price is the median retail price of that
brand's items of that type in the catalog (its 25th-75th percentile as the range; the "true brand + category
median" of the report, 27.9% MdAPE on the test split). ThriftFindr.predict([], "auto", [care_tag]).

Writes outputs/real/use_case.json and prints a summary per training run.

    THRIFTFINDR_DEVICE=cpu .venv/bin/python scripts/real_use_case.py
"""
from __future__ import annotations

import json
import warnings

from thriftfindr import paths
from thriftfindr.inference import AUTO_CATEGORY, ThriftFindr

IMG = paths.REPO_ROOT / "data" / "real" / "images"
OUT = paths.OUTPUTS_DIR / "real" / "use_case.json"
RUNS = ["clip_vitb16_strong_category", "clip_vitb16_strong_seed1_category", "clip_vitb16_strong_seed2_category"]
FRONT_AND_LABEL = {  # garment: (front photo, neck-label photo, truth)
    "cdg-001": ("cdg-001_front.jpg", "cdg-001_label.jpg", {"brand": "Comme des Garcons", "category": "TOPS"}),
    "cdgshirt-002": ("cdgshirt-002_front_upright.jpg", "cdgshirt-002_label.jpg",
                     {"brand": "Comme des Garcons", "category": "TOPS"}),
    "junya-003": ("junya-003_front_upright.jpg", "junya-003_label.jpg",
                  {"brand": "Junya Watanabe", "category": "TOPS"}),
}
CARE_ONLY = {"margiela-004": ("margiela-004_care.jpg", {"brand": "Maison Margiela", "category": "TOPS"})}


def slim(res: dict) -> dict:
    f, p = res["final"], res["price"]
    return {"category": res["category"], "brand_image_top3": res["brand"], "season_top3": res["season"],
            "final": f, "price": p, "comparables": res["comparables"], "warnings": res["warnings"],
            "ocr_text": (res.get("ocr") or {}).get("text"), "ocr_evidence": (res.get("ocr") or {}).get("evidence")}


def main() -> None:
    out = {"front_and_label": {}, "care_only": {}}
    for run in RUNS:
        ckpt = paths.CHECKPOINTS_DIR / "fashiongen" / f"{run}.pt"
        if not ckpt.exists():
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tf = ThriftFindr(str(ckpt), device="cpu")
        for gid, (front, label, truth) in FRONT_AND_LABEL.items():
            res = tf.predict([IMG / front], AUTO_CATEGORY, [IMG / label], top_k=3, n_comparables=5)
            out["front_and_label"].setdefault(gid, {"truth": truth, "photos": [front, label]})[run] = slim(res)
            c, f, p = res["category"], res["final"], res["price"]
            print(f"{run:36s} {gid:13s} type {c['name']} {100 * c['top'][0]['prob']:.0f}% | photo brand "
                  f"{res['brand'][0]['name']} {100 * res['brand'][0]['prob']:.0f}% -> final {f['brand']} ({f['brand_source']}) | "
                  f"season {f['season']} | price photo-only ${p['image_only']['estimate']:,.0f} -> "
                  f"${p['estimate']:,.0f} (${p['low']:,.0f}-${p['high']:,.0f}), comparables "
                  f"{p['comparables_brand'] or 'any brand'}")
        if run == RUNS[0]:  # no image model in the label-only path: the same for every run
            for gid, (care, truth) in CARE_ONLY.items():
                res = tf.predict([], AUTO_CATEGORY, [IMG / care], top_k=3, n_comparables=5)
                out["care_only"][gid] = {"truth": truth, "photo": care, "category": res["category"],
                                         "final": res["final"], "price": res["price"],
                                         "comparables": res["comparables"], "warnings": res["warnings"],
                                         "ocr_evidence": (res.get("ocr") or {}).get("evidence")}
                f, p = res["final"], res["price"]
                print(f"care label {gid}: type {res['category']['name']} ({res['category'].get('evidence')}), brand "
                      f"{f['brand']}, era {f['era']}, price ${p['estimate']:,.0f} (${p['low']:,.0f}-${p['high']:,.0f}, "
                      f"{p['n_products']} catalog products)")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1, default=str))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
