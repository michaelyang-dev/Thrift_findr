"""Compare pipeline variants on our own photos (data/real): which preprocessing helps the image model.

python scripts/eval_real_variants.py [--checkpoint PATH] [--out outputs/real/variants_<run>.json]

For every garment of data/real/labels.csv (with its truth) and every variant
  raw         the photos as stored (no EXIF turn, so some are sideways or upside down)
  upright     the hand-turned copies (*_upright.jpg) where they exist: an upper bound for automatic turning
  cutout      raw photos, garment cut out onto white (cutout.py)
  cutout+orient   raw photos, cut out, then turned by the orientation classifier
  upright+cutout  hand-turned and cut out
the image model's brand / season / year with the probability it gives the TRUE brand (a continuous signal: with three
garments, accuracy alone hardly moves), and the final answer with the label photos (brand, date, price).
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from thriftfindr import paths
from thriftfindr.inference import ThriftFindr

REAL = paths.DATA_ROOT / "real"
# Original retail prices found for our garments (USD), with their source; garments not listed have none verified.
MSRP = {"cdg-001": (80.0, "Highsnobiety: CDG 'Ete 1986' tees retail for about $80 (JP release: 8,000 yen)")}
VARIANTS = {"raw": (False, False, False), "upright": (True, False, False), "cutout": (False, True, False),
            "cutout+orient": (False, True, True), "upright+cutout": (True, True, False)}


def items() -> dict:
    df = pd.read_csv(REAL / "labels.csv", dtype=str).fillna("")
    out = {}
    for iid, g in df.groupby("item_id", sort=False):
        first = g.iloc[0]
        garments = [f.replace("_upright", "") for f in g[g.photo_type == "garment"].file]
        out[iid] = {"category": first.category, "brand": first.brand, "year": first.year,
                    "garments": garments, "labels": list(g[g.photo_type != "garment"].file)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    tf = ThriftFindr(args.checkpoint, cutout=False, orient=False)  # serving.json applies when no --checkpoint
    img = REAL / "images"
    res = {"run": tf.run, "settings": tf.settings(), "items": {}}
    for iid, it in items().items():
        res["items"][iid] = {"truth": {**{k: it[k] for k in ("brand", "year", "category")},
                                       "msrp": MSRP.get(iid, (None, None))[0], "msrp_source": MSRP.get(iid, (None, None))[1]}}
        for name, (up, cut, orient) in VARIANTS.items():
            files = []
            for f in it["garments"]:
                u = f.replace(".jpg", "_upright.jpg")
                files.append(u if up and (img / u).exists() else f)
            tf.cutout, tf.orient = cut, orient
            r = tf.predict([img / f for f in files], it["category"], [img / f for f in it["labels"]], top_k=9,
                           n_comparables=0)
            bp = {b["name"]: b["prob"] for b in r["brand"]}
            f = r["final"]
            res["items"][iid][name] = {
                "files": files, "image_brand": r["brand"][0]["name"], "image_brand_p": r["brand"][0]["prob"],
                "p_true_brand": bp.get(it["brand"]), "rank_true_brand": 1 + [b["name"] for b in r["brand"]].index(
                    it["brand"]) if it["brand"] in bp else None,
                "image_season": r["season"][0]["name"], "image_season_p": r["season"][0]["prob"],
                "final_brand": f["brand"], "final_brand_source": f["brand_source"], "final_season": f.get("season"),
                "final_year": f.get("year"), "year_range": f.get("year_range"), "date_note": f.get("date_note"),
                "price": r["price"]["estimate"], "price_low": r["price"]["low"], "price_high": r["price"]["high"],
                "price_brand": r["price"].get("comparables_brand"), "price_subline": r["price"].get("subline"), "preprocess": r["quality"].get("preprocess")}
            v = res["items"][iid][name]
            if iid in MSRP:
                v["price_abs_pct_error"] = 100 * abs(v["price"] - MSRP[iid][0]) / MSRP[iid][0]
                v["msrp_in_range"] = v["price_low"] <= MSRP[iid][0] <= v["price_high"]
            print(f"{iid:13s} {name:15s} image {v['image_brand']:18s} {100 * v['image_brand_p']:5.1f}% | true brand "
                  f"{100 * (v['p_true_brand'] or 0):5.1f}% (rank {v['rank_true_brand']}) | final {v['final_brand']} "
                  f"{v['final_season']} {v['final_year']} {v['year_range']} | ${v['price']:.0f}")
    out = args.out or (paths.OUTPUTS_DIR / "real" / f"variants_{tf.run}.json")
    out.write_text(json.dumps(res, indent=1, default=str))
    print("wrote", out)


if __name__ == "__main__":
    main()
