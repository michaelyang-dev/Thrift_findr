"""Export full class probabilities, price predictions and embeddings of checkpoints (see thriftfindr/scores.py).

python scripts/export_predictions.py outputs/checkpoints/fashiongen/clip_vitb16_strong_category.pt [...]
-> outputs/scores/<dataset>/<checkpoint name>.npz (train, val and test by default)
"""

import argparse

from thriftfindr import scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoints", nargs="+")
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    for ckpt in args.checkpoints:
        print(scores.export(ckpt, args.splits, args.batch_size, args.num_workers, overwrite=args.overwrite))


if __name__ == "__main__":
    main()
