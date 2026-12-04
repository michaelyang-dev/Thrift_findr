"""Train the photo-orientation classifier (thriftfindr.orientation) and test it, also on our own photos.

python scripts/train_orientation.py [--train-split val --test-split test --n-train 1500 --n-test 600]

Photos of one split (with the clothes parser's label maps, scripts/parse_garments.py) are rotated by 0/90/180/270
degrees, each as it is and as a garment-only cut-out, and a logistic regression on frozen CLIP features learns the
angle. Orientation has nothing to do with brand or season, so any split can train it; the default trains on val and
tests on test photos it never saw. The real-photo check uses data/real/images/*_upright.jpg and the photos they were
turned from (data/real/photo_map.csv), when present. Writes outputs/checkpoints/orientation/ and
outputs/results/fashiongen/orientation.json.
"""

import argparse
import json
import random

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression

from thriftfindr import occlusion, orientation, paths
from thriftfindr.data import manifest


def photos(split: str, n: int, seed: int) -> list[Image.Image]:
    df = manifest.load("fashiongen")
    store = occlusion.ParsingStore(occlusion.parsing_path("fashiongen", split))
    ids = [i for i in df[df.split == split].image_id if i in store]
    rows = df.set_index("image_id").loc[random.Random(seed).sample(ids, min(n, len(ids)))]
    root = paths.dataset_dir("fashiongen")
    out = []
    for image_id, r in rows.iterrows():
        img = Image.open(root / r.path).convert("RGB")
        out.append(img)
        out.append(occlusion.apply_condition(img, store[image_id], "garment_only", r.category)[0])
    return out


def rotated(images):
    xs, ys = [], []
    for im in images:
        for k, a in enumerate(orientation.ANGLES):
            xs.append(orientation.rotate(im, a))
            ys.append(k)
    return xs, np.array(ys)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-split", default="val")
    ap.add_argument("--test-split", default="test")
    ap.add_argument("--n-train", type=int, default=1500)
    ap.add_argument("--n-test", type=int, default=600)
    ap.add_argument("--C", type=float, default=10.0)
    args = ap.parse_args()

    fx = orientation.FeatureExtractor()
    xtr, ytr = rotated(photos(args.train_split, args.n_train, 0))
    xte, yte = rotated(photos(args.test_split, args.n_test, 1))
    ftr, fte = fx(xtr), fx(xte)
    clf = LogisticRegression(C=args.C, max_iter=3000).fit(ftr, ytr)
    out = orientation.weights_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, coef=clf.coef_.astype(np.float32), intercept=clf.intercept_.astype(np.float32))

    p = clf.predict_proba(fte)
    pred, conf = p.argmax(1), p.max(1)
    applied = conf >= orientation.MIN_CONFIDENCE
    res = {"train": {"split": args.train_split, "n_photos": len(xtr) // 8, "n_images": len(xtr)},
           "test": {"split": args.test_split, "n_photos": len(xte) // 8, "n_images": len(xte),
                    "accuracy": float((pred == yte).mean()),
                    "accuracy_per_angle": {a: float((pred[yte == k] == k).mean()) for k, a in enumerate(orientation.ANGLES)},
                    "share_confident": float(applied.mean()),
                    "accuracy_when_confident": float((pred[applied] == yte[applied]).mean()),
                    # what the app does: turn only when confident; wrong = an upright photo turned, or a turned one
                    # left turned or turned the wrong way
                    "end_result_upright": float(np.mean(np.where(applied, pred == yte, yte == 0)))}}
    pm = paths.DATA_ROOT / "real" / "photo_map.csv"
    real = []
    if pm.exists():
        orienter = orientation.Orienter(out, fx)
        img_dir = paths.DATA_ROOT / "real" / "images"
        for f in sorted(img_dir.glob("*_upright.jpg")):
            stem = f.name.replace("_upright", "")
            for name, truth in ((f.name, 0), (stem, None)):
                im = Image.open(img_dir / name).convert("RGB")
                fixed, info = orienter.upright(im)
                real.append({"file": name, "turned_pred": info["turned"], "applied": info["applied"],
                             "p": round(max(info["probs"].values()), 3), "known_upright": truth == 0})
        for f in ("cdg-001_front.jpg",):  # upright as shot
            im = Image.open(img_dir / f).convert("RGB")
            _, info = orienter.upright(im)
            real.append({"file": f, "turned_pred": info["turned"], "applied": info["applied"],
                         "p": round(max(info["probs"].values()), 3), "known_upright": True})
    res["real_photos"] = real
    dest = paths.RESULTS_DIR / "fashiongen" / "orientation.json"
    dest.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
