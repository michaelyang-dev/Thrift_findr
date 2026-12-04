"""Export a checkpoint's class probabilities and price predictions on val and test under photo conditions, with and
without a horizontal mirror, for offline comparison of inference options (scripts/compare_inference.py).

python scripts/export_conditions.py CHECKPOINT [...] [--conditions clean garment_only] [--splits val test]

Conditions are occlusion's (garment_only = everything but the garment painted out: the closest catalog stand-in for
a photo of a garment laid flat or on a hanger). Probabilities are the raw softmax (T = 1); the price is log USD.
-> outputs/scores/fashiongen/conditions/<run>.npz with {split}_image_id and {split}_{condition}_{plain|mirror}_{task}
(task: brand, season = probabilities; price = log price) and, with --features, {split}_{condition}_{plain|mirror}_feat
(the encoder feature, float16) for nearest-neighbour votes (scripts/knn_vote.py).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset

from thriftfindr import occlusion, paths
from thriftfindr.data import manifest
from thriftfindr.data.transforms import eval_transform
from thriftfindr.finetune import load_checkpoint
from thriftfindr.models.backbones import BACKBONES, default_device

OUT = paths.OUTPUTS_DIR / "scores" / "fashiongen" / "conditions"


class Photos(Dataset):
    def __init__(self, rows, condition, split, tf, cats):
        self.rows, self.condition, self.tf, self.cats = rows.reset_index(drop=True), condition, tf, cats
        self.store = None if condition == "clean" else occlusion.ParsingStore(occlusion.parsing_path("fashiongen", split))
        self.root = paths.dataset_dir("fashiongen")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows.iloc[i]
        im = Image.open(self.root / r.path).convert("RGB")
        if self.store is not None:
            im = occlusion.apply_condition(im, self.store[r.image_id], self.condition, r.category)[0]
        c = self.cats.index(r.category) if self.cats else -1
        return self.tf(im), self.tf(ImageOps.mirror(im)), c


def export(ckpt_path: Path, conditions, splits, batch: int, workers: int, limit: int | None = None,
           out_dir: Path = OUT, feats: bool = False) -> Path:
    dev = default_device()
    model, ckpt = load_checkpoint(ckpt_path, dev)
    cfg, classes, st = ckpt["config"], ckpt["classes"], ckpt["regress"]["price"]
    tf = eval_transform(BACKBONES[cfg["backbone"]])
    cats = list(ckpt.get("inputs", {}).get("category", []))
    df = manifest.load("fashiongen")
    out = {"meta": json.dumps({"checkpoint": str(ckpt_path), "classes": classes})}
    for split in splits:
        rows = occlusion.subset(df, split, limit)
        out[f"{split}_image_id"] = rows.image_id.to_numpy(dtype=str)
        for cond in conditions:
            acc = {(v, t): [] for v in ("plain", "mirror") for t in (*classes, "price", *(("feat",) if feats else ()))}
            dl = DataLoader(Photos(rows, cond, split, tf, cats), batch_size=batch, num_workers=workers)
            for x, xm, c in dl:
                with torch.inference_mode():
                    for v, xx in (("plain", x), ("mirror", xm)):
                        inp = {k: c.to(dev) for k in model.inputs} if cats else {}
                        o, f, _ = model(xx.to(dev), inp, return_features=True)
                        if feats:
                            acc[v, "feat"].append(f.half().cpu().numpy())
                        for t in classes:
                            acc[v, t].append(o[t].float().softmax(-1).cpu().numpy())
                        acc[v, "price"].append((st["mean"] + st["std"] * o["price"].float()).cpu().numpy())
            for (v, t), a in acc.items():
                out[f"{split}_{cond}_{v}_{t}"] = np.concatenate(a)
            print(f"{ckpt_path.stem} {split} {cond}: brand acc "
                  f"{(out[f'{split}_{cond}_plain_brand'].argmax(1) == rows.brand.map({b: i for i, b in enumerate(classes['brand'])}).to_numpy()).mean():.3f}",
                  flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"{ckpt_path.stem}.npz"
    np.savez_compressed(dest, **out)
    return dest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoints", nargs="+", type=Path)
    ap.add_argument("--conditions", nargs="+", default=["clean", "garment_only"])
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, help="a fixed random subset per split (smoke test; needs --out-dir)")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--features", action="store_true", help="also save the encoder features")
    args = ap.parse_args()
    for c in args.checkpoints:
        if args.limit and args.out_dir == OUT:
            raise SystemExit("--limit needs --out-dir (keep smoke tests out of the real exports)")
        print(export(c, args.conditions, args.splits, args.batch, args.workers, args.limit, args.out_dir, args.features))


if __name__ == "__main__":
    main()
