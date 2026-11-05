"""Grad-CAM of the frozen and the fine-tuned model on the same test photos, side by side.

python scripts/explain_compare.py [--frozen CKPT] [--finetuned CKPT] [--examples JSON]
The photos are the examples chosen by scripts/explain.py for the frozen model (one right and one wrong
prediction per brand for six brands); each map explains that model's own predicted brand. Writes
reports/final/figures/explain_compare_images.{pdf,png} (shows dataset images, so it is git-ignored).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T

from thriftfindr import explain, paths, viz
from thriftfindr.data import manifest
from thriftfindr.data.transforms import eval_transform
from thriftfindr.finetune import load_checkpoint
from thriftfindr.models.backbones import BACKBONES, default_device

CKPTS = paths.CHECKPOINTS_DIR / "fashiongen"
SHORT = {"Comme des Garcons": "CDG", "Maison Margiela": "Margiela", "Yohji Yamamoto": "Yohji",
         "Junya Watanabe": "Junya", "Issey Miyake": "Issey", "Helmut Lang": "H. Lang", "Raf Simons": "Raf"}


def maps_for(ckpt: Path, rows, device) -> list[dict]:
    model, info = load_checkpoint(ckpt, device)
    spec = BACKBONES[info["config"]["backbone"]]
    tf, vocab, brands = eval_transform(spec), info.get("inputs", {}).get("category"), info["classes"]["brand"]
    out = []
    for _, r in rows.iterrows():
        x = tf(Image.open(paths.dataset_dir("fashiongen") / r.path).convert("RGB"))[None].to(device)
        inputs = {"category": torch.tensor([vocab.index(r.category)], device=device)} if vocab else None
        cam, probs = explain.grad_cam(model, x, inputs, task="brand")
        p = probs[0].numpy()
        out.append({"cam": explain.upsample(cam, x.shape[-1])[0], "pred": brands[int(p.argmax())],
                    "conf": float(p.max())})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frozen", type=Path, default=CKPTS / "heads_clip_vitb16.pt")
    parser.add_argument("--finetuned", type=Path, default=CKPTS / "clip_vitb16_strong_category.pt")
    parser.add_argument("--examples", type=Path, default=paths.RESULTS_DIR / "fashiongen" / "explain_heads_clip_vitb16.json")
    parser.add_argument("--out", type=Path, default=paths.REPO_ROOT / "reports" / "final" / "figures")
    args = parser.parse_args()

    ids = [e["image_id"] for e in json.loads(args.examples.read_text())["examples"]]
    df = manifest.load("fashiongen").set_index("image_id").loc[ids].reset_index()
    device = default_device()
    frozen, tuned = maps_for(args.frozen, df, device), maps_for(args.finetuned, df, device)
    show = T.Compose([T.Resize(224, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224)])

    viz.apply_style()
    import matplotlib.pyplot as plt

    n, blocks = len(df), 2
    per = -(-n // blocks)
    fig, axes = plt.subplots(per, 3 * blocks, figsize=(7.0, 1.22 * per + 0.35), squeeze=False,
                             gridspec_kw={"wspace": 0.04, "hspace": 0.42})
    for ax in axes.ravel():
        ax.axis("off")
    for i, r in df.iterrows():
        row, c0 = i % per, 3 * (i // per)
        img = np.asarray(show(Image.open(paths.dataset_dir("fashiongen") / r.path).convert("RGB")))
        axes[row][c0].imshow(img)
        axes[row][c0].text(0, -0.04, f"true: {SHORT.get(r.brand, r.brand)}", transform=axes[row][c0].transAxes,
                           ha="left", va="top", fontsize=5.8, color=viz.INK)
        for k, m in ((1, frozen[i]), (2, tuned[i])):
            ax = axes[row][c0 + k]
            explain.overlay(ax, img, m["cam"])
            ok = m["pred"] == r.brand
            ax.text(0, -0.04, f"{SHORT.get(m['pred'], m['pred'])} ({100 * m['conf']:.0f}%)", transform=ax.transAxes,
                    ha="left", va="top", fontsize=5.8, color=viz.INK if ok else viz.SERIES[1])
    for b in range(blocks):
        for k, title in enumerate(("photo", "frozen CLIP", "fine-tuned")):
            axes[0][3 * b + k].set_title(title, fontsize=6.5, color=viz.INK2, pad=3)
    args.out.mkdir(parents=True, exist_ok=True)
    viz.save(fig, "explain_compare_images", args.out)
    agree = sum(f["pred"] == t["pred"] for f, t in zip(frozen, tuned))
    print(f"wrote {args.out / 'explain_compare_images.pdf'}; frozen right {sum(f['pred'] == b for f, b in zip(frozen, df.brand))}"
          f"/{n}, fine-tuned right {sum(t['pred'] == b for t, b in zip(tuned, df.brand))}/{n}, same prediction {agree}/{n}")


if __name__ == "__main__":
    main()
