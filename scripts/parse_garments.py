"""Human / clothes parsing of a split's photos with the public SegFormer-B2 clothes parser (for the occlusion study).

python scripts/parse_garments.py --split test                  # all 2,708 test photos (GPU: minutes; CPU: hours)
python scripts/parse_garments.py --split test --limit 6 --device cpu --out <scratch>/test_parsing.npz   # smoke test

Writes outputs/masks/<dataset>/<split>_parsing.npz: one uint8 label map per photo at its native size (256 x 256 for
Fashion-Gen; logits upsampled bilinearly, then argmax), keyed by image id, plus a "__meta__" entry with the model id,
revision, label names and a content digest (thriftfindr.occlusion). The file is written only once every requested
photo is parsed, so it can serve as a done marker; progress is kept in <name>.partial.npz every --save-every photos
(and when the run fails or is interrupted), and a new run resumes from there (maps already in the output file are
reused too). --limit N parses a fixed
random subset of N photos (the one scripts/eval_occlusion.py --limit N evaluates) and needs --out, so a smoke test can
never create the full file. The model is pinned to occlusion.PARSER_REVISION and loads offline once cached.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from thriftfindr import occlusion, paths
from thriftfindr.data import manifest


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="fashiongen")
    parser.add_argument("--split", default="test", choices=manifest.SPLITS)
    parser.add_argument("--limit", type=int, help="parse a fixed random subset of this many photos (needs --out)")
    parser.add_argument("--batch-size", type=int, default=8,
                        help="photos per forward pass (the decode head holds ~200 MB of activations per photo)")
    parser.add_argument("--device", help="cpu, mps or cuda (default: THRIFTFINDR_DEVICE, else MPS / CUDA / CPU)")
    parser.add_argument("--out", type=Path, help="default outputs/masks/<dataset>/<split>_parsing.npz")
    parser.add_argument("--save-every", type=int, default=256, help="photos between progress saves")
    parser.add_argument("--overwrite", action="store_true",
                        help="discard existing maps made with another parser or for another dataset")
    return parser.parse_args(argv)


def load_done(out: Path, expected: dict, overwrite: bool) -> tuple[dict[str, np.ndarray], set[str]]:
    """Label maps already in the output and progress files if they were made by the same parser, and the ids of
    those in the output file."""
    done: dict[str, np.ndarray] = {}
    in_out: set[str] = set()
    for path in (out, occlusion.partial_path(out)):
        if not path.exists():
            continue
        meta, maps = occlusion.load_parsing(path)
        if not occlusion.compatible(meta, expected):
            if overwrite:
                print(f"discarding {path}: made with {meta.get('model_id')}@{meta.get('revision')} for "
                      f"{meta.get('dataset')}")
                continue
            raise SystemExit(f"{path} holds label maps of another parser or dataset ({meta.get('model_id')}@"
                             f"{meta.get('revision')}, {meta.get('dataset')}); pass --overwrite to replace them")
        done.update(maps)
        if path == out:
            in_out = set(maps)
    return done, in_out


def main(argv=None) -> None:
    args = parse_args(argv)
    default_out = occlusion.parsing_path(args.dataset, args.split)
    out = args.out or default_out
    if args.limit is not None and Path(out).resolve() == default_out.resolve():
        raise SystemExit("--limit parses a subset: pass --out too, so the full label-map file (the queue's done "
                         "marker) is never written from a subset")
    df = manifest.load(args.dataset)
    rows = occlusion.subset(df, args.split, args.limit)
    root = paths.dataset_dir(args.dataset)
    expected = occlusion.parser_meta(args.dataset)
    done, in_out = load_done(out, expected, args.overwrite)
    todo = rows[~rows.image_id.isin(done)].reset_index(drop=True)
    print(f"{len(rows)} {args.split} photos: {len(rows) - len(todo)} already parsed, {len(todo)} to go", flush=True)
    if set(rows.image_id) <= in_out:
        print(f"nothing to do: {out} holds them all")
        return

    import torch
    import transformers

    from thriftfindr.models.backbones import default_device

    device = torch.device(args.device) if args.device else default_device()
    meta = {**expected, "processor": "SegformerImageProcessor (512 x 512 input)",
            "resolution": "native photo size; logits upsampled bilinearly, then argmax",
            "device": str(device), "transformers": transformers.__version__, "torch": torch.__version__,
            "split": args.split, "limit": args.limit}
    if len(todo):
        model, processor = occlusion.load_parser(device)
        start, since = time.time(), 0
        try:
            for k in range(0, len(todo), args.batch_size):
                batch = todo.iloc[k:k + args.batch_size]
                images = [Image.open(root / p).convert("RGB") for p in batch.path]
                for image_id, labels in zip(batch.image_id, occlusion.parse_images(model, processor, images, device)):
                    done[image_id] = labels
                since += len(batch)
                n = k + len(batch)
                print(f"parsed {n}/{len(todo)} ({(time.time() - start) / n:.2f} s/photo)", flush=True)
                if since >= args.save_every and n < len(todo):
                    occlusion.save_parsing(occlusion.partial_path(out), done, {**meta, "complete": False})
                    since = 0
        except BaseException:  # interrupted or failed: keep what is finished (a hard kill keeps the last save)
            if since:
                occlusion.save_parsing(occlusion.partial_path(out), done, {**meta, "complete": False})
                print(f"stopped: {len(done)} label maps kept in {occlusion.partial_path(out)}", flush=True)
            raise
    occlusion.save_parsing(out, done, {**meta, "complete": True})
    occlusion.partial_path(out).unlink(missing_ok=True)
    shares = np.mean([np.bincount(done[i].ravel(), minlength=len(occlusion.LABELS)) / done[i].size
                      for i in rows.image_id], axis=0)
    print(f"wrote {out} ({len(done)} label maps). Mean share of the pixels per label over the {len(rows)} photos:")
    print("  " + ", ".join(f"{name} {100 * s:.1f}%" for name, s in zip(occlusion.LABELS, shares) if s >= 0.0005))


if __name__ == "__main__":
    sys.exit(main())
