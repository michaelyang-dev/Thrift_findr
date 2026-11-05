"""Visual explanations of the CLIP ViT-B/16 inside MultiTaskModel: which parts of a photo drive a prediction.

grad_cam: Grad-CAM (Selvaraju et al. 2017) on ViT tokens. The target is one output of the full model (by default the
logit of the predicted brand), i.e. after the category FiLM conditioning and the head. Only the [CLS] token of the last
block reaches the heads (pooler_output = post_layernorm([CLS])), so the gradient of any output with respect to the last
block's patch tokens is exactly zero and a map taken there is empty. The latest tokens that keep a spatial layout and
still receive gradient are the inputs of the last block, which reach [CLS] through its self-attention. By default we
hook the last block's first LayerNorm, i.e. the second-to-last block's output as the last attention reads it: the same
tokens, normalised per token. In the raw residual stream a few background patches hold tokens with several times the
median norm, which large ViTs use to store global information (Darcet et al. 2024); maps of the raw stream often peak
on them, i.e. point at storage rather than at image evidence, maps of the normalised tokens do not (pytorch-grad-cam's
ViT recipe hooks the same LayerNorm). The choice was first made in an exploratory look at 8 test images and then
confirmed on validation images (layer_check); no reported number was tuned on it. Channel weights w_c = mean gradient
over the patch tokens; map = ReLU(sum_c w_c * token_c) on the 14 x 14 patch grid.

attention_rollout: Abnar & Zuidema (2020). Every block's head-averaged attention, mixed 50/50 with the identity for the
residual stream, multiplied through the blocks; the [CLS] row says how much each patch flows into the image feature.
It is class-agnostic and ignores the category input: it shows where the encoder looks, not why it picked a brand.

Devices: the model may run on MPS, CUDA or the CPU. Every map, probability and token mask returned here is a float32
(or bool) CPU tensor, whatever the model's device: the maps are tiny, and everything downstream (rank correlations,
masks, the figure) runs on the host. Random draws (the input-noise control, the re-initialised weights) come from the
CPU generator, so they are the same on every device.

Sanity checks (sanity_checks, read by interpret). Map similarity is the Spearman rank correlation over patches.
- Cascading randomization (Adebayo et al. 2018): re-initialise the task head, then also the final LayerNorm and the
  last blocks, top down. Maps that explain the model must change, i.e. be less similar to the trained model's maps
  than under the input-noise control.
- Class sensitivity: the maps of an image's top-1 and top-2 classes should differ (again: more than under the noise
  control).
- Input-noise control: the same images with imperceptible Gaussian noise should keep their maps. It is the reference
  for the two checks above (a low similarity only means something if the maps are stable otherwise) and measures how
  far a single map can be trusted.
- Between images: on Fashion-Gen every photo shows a centred model on a white backdrop, so maps that follow the
  subject are similar across images whether or not they explain anything; the foreground masks themselves (a map
  that traces the subject exactly) are reported as the reference, and the raw value is no pass/fail criterion.
  image_specificity is the relative check: how much more similar a map is to the same image's map under input noise
  than to the other images' maps (about 0 for a map that ignores the image). (Subtracting the mean map instead does
  not work: the pairwise correlations of mean-centred maps average about -1 / (n - 1) whatever the maps are.)

Foreground (foreground_mask): every pixel that is not the white studio backdrop, i.e. the person *and* the garment
(skin, hair, face and shoes included). The backdrop is the near-white region (every channel within 5 grey levels of
255) connected to the image border, so white garments and highlights inside the silhouette count as foreground.
foreground_energy is the share of a map's mass on it, i.e. mass off the white backdrop; it cannot tell the garment
from the person wearing it (that needs a human-parsing model).
"""

from __future__ import annotations

import contextlib
import itertools
import math
import warnings

import numpy as np
import torch
from scipy import ndimage
from scipy.stats import rankdata
from torch import nn
from torch.nn import functional as F


def clip_vision(model: nn.Module) -> nn.Module:
    """The Hugging Face CLIPVisionModel inside a MultiTaskModel (transformers 5 has no .vision_model level)."""
    vision = model.encoder.model
    return getattr(vision, "vision_model", vision)


def blocks(model: nn.Module) -> nn.ModuleList:
    return clip_vision(model).encoder.layers


def default_layer(model: nn.Module) -> nn.Module:
    """The last block's first LayerNorm: the second-to-last block's output as the last attention reads it."""
    return blocks(model)[-1].layer_norm1


def _host(t: torch.Tensor) -> torch.Tensor:
    """Detached float32 copy on the CPU: maps leave the model's device here."""
    return t.detach().float().cpu()


def _numpy(a) -> np.ndarray:
    """float64 NumPy array of a tensor on any device, or of anything array-like."""
    if isinstance(a, torch.Tensor):
        return _host(a).numpy().astype(float)
    return np.asarray(a, dtype=float)


@contextlib.contextmanager
def _no_param_grads(model: nn.Module):
    flags = [(p, p.requires_grad) for p in model.parameters()]
    for p, _ in flags:
        p.requires_grad_(False)
    try:
        yield
    finally:
        for p, flag in flags:
            p.requires_grad_(flag)


def grad_cam(model: nn.Module, x: torch.Tensor, inputs: dict | None = None, task: str = "brand", target=None,
             layer: nn.Module | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Grad-CAM maps (B, h, w) on the patch grid, plus the task output (softmax probabilities, or the value of a
    regression task), both on the CPU. target: class index per image, on any device (default: the predicted class;
    ignored for regression). layer (default: default_layer) must output tokens (B, 1 + h * w, C), [CLS] first. Needs
    gradients, so don't call it under torch.inference_mode()."""
    layer = default_layer(model) if layer is None else layer
    store = {}

    def hook(module, args, output):
        # Swap the output for a leaf: gradients are taken with respect to it, and nothing before it is recorded.
        tokens = output[0] if isinstance(output, tuple) else output
        store["tokens"] = tokens.detach().requires_grad_(True)
        return (store["tokens"], *output[1:]) if isinstance(output, tuple) else store["tokens"]

    handle = layer.register_forward_hook(hook)
    try:
        with torch.enable_grad(), _no_param_grads(model):
            out = model(x, inputs)[task]
            if out.ndim == 2:
                target = out.argmax(1) if target is None else torch.as_tensor(target, device=out.device).reshape(-1)
                score = out.gather(1, target[:, None]).sum()  # images are independent: one backward for the batch
            else:
                score = out.sum()
            (grads,) = torch.autograd.grad(score, store["tokens"])
    finally:
        handle.remove()
    tokens, grads = store["tokens"].detach()[:, 1:], grads[:, 1:]
    cams = torch.relu((tokens * grads.mean(dim=1, keepdim=True)).sum(-1))
    side = math.isqrt(cams.shape[1])
    out = out.detach()
    return _host(cams.reshape(len(cams), side, side)), _host(out.softmax(-1) if out.ndim == 2 else out)


def attention_rollout(attentions, residual: float = 0.5) -> torch.Tensor:
    """Rollout maps (B, h, w), on the CPU, from each block's attention weights, (B, heads, T, T) or head-averaged
    (B, T, T), first block first, token 0 = [CLS]."""
    rollout = None
    for a in attentions:
        a = a.float().mean(1) if a.ndim == 4 else a.float()
        a = residual * torch.eye(a.shape[-1], device=a.device) + (1 - residual) * a
        a = a / a.sum(-1, keepdim=True)
        rollout = a if rollout is None else a @ rollout
    cls = rollout[:, 0, 1:]
    side = math.isqrt(cls.shape[1])
    return _host(cls.reshape(len(cls), side, side))


@contextlib.contextmanager
def eager_attention(model: nn.Module):
    """Eager attention in the CLIP encoder while inside (the default SDPA kernel returns no attention weights)."""
    vision = clip_vision(model)
    before = vision.config._attn_implementation
    vision.set_attn_implementation("eager")
    try:
        yield
    finally:
        vision.set_attn_implementation(before)


@torch.no_grad()
def clip_rollout(model: nn.Module, x: torch.Tensor, residual: float = 0.5) -> torch.Tensor:
    """Attention-rollout maps (B, 14, 14), on the CPU, of the CLIP encoder; keeps only head-averaged attention per
    block (on the model's device until the rollout is done)."""
    store = []
    handles = [b.self_attn.register_forward_hook(lambda m, args, out: store.append(out[1].float().mean(1)))
               for b in blocks(model)]
    try:
        with eager_attention(model):
            clip_vision(model)(pixel_values=x)
    finally:
        for h in handles:
            h.remove()
    return attention_rollout(store, residual)


def upsample(maps: torch.Tensor, size: int = 224, normalize: bool = True) -> np.ndarray:
    """Bilinear upsampling to size x size (on the CPU); with normalize, each map min-max scaled to [0, 1] (a constant
    map becomes zeros)."""
    up = F.interpolate(_host(torch.as_tensor(maps))[:, None], size=(size, size), mode="bilinear",
                       align_corners=False)[:, 0]
    if normalize:
        flat = up.flatten(1)
        lo, hi = flat.amin(1)[:, None, None], flat.amax(1)[:, None, None]
        up = (up - lo) / (hi - lo).clamp(min=1e-12)
    return up.numpy()


def foreground_mask(image: np.ndarray, tolerance: int = 5) -> np.ndarray:
    """True where a pixel is not the white studio backdrop of a Fashion-Gen photo, i.e. on the person or the garment
    (skin, hair, face and shoes included). The backdrop is the near-white region (every channel within `tolerance`
    grey levels of 255) connected to the image border (4-connectivity), so near-white garments, and white highlights
    enclosed by the silhouette, are foreground. (The backdrop is pure white: 89% of the border pixels of validation
    photos are exactly 255, 93% within 5 grey levels; the rest is the subject touching the frame.)"""
    near_white = (255 - np.asarray(image, dtype=int)).max(-1) <= tolerance
    labels, _ = ndimage.label(near_white)
    edge = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    return ~np.isin(labels, edge[edge > 0])


def pooled_masks(images, grid) -> torch.Tensor:
    """(B, h, w) share of foreground pixels per cell of the map grid (h, w): the 'map' that traces each image's
    subject exactly, the reference for the between-image checks."""
    masks = torch.as_tensor(np.stack([foreground_mask(im) for im in images]), dtype=torch.float32)
    return F.adaptive_avg_pool2d(masks[:, None], tuple(int(g) for g in grid))[:, 0]


def energy_share(heat: np.ndarray, mask: np.ndarray) -> float:
    """Share of a non-negative map's mass inside the mask (the energy pointing game of Wang et al. 2020)."""
    total = float(heat.sum())
    return float((heat * mask).sum()) / total if total > 0 else float("nan")


# ---- Sanity checks -----------------------------------------------------------------------------------------------


def rank_similarity(a, b) -> float:
    """Spearman rank correlation of two maps (tensors on any device, or arrays) over patches; NaN if either is
    constant (e.g. all zero)."""
    return float(paired_similarity([a], [b])[0])


def _rank_rows(maps) -> np.ndarray:
    """Each map's patch ranks (average ranks for ties, as in scipy's spearmanr), centred and scaled to unit norm;
    NaN rows for constant maps."""
    if isinstance(maps, torch.Tensor):
        flat = _numpy(maps).reshape(len(maps), -1)
    else:
        flat = np.stack([_numpy(m).ravel() for m in maps])
    r = rankdata(flat, axis=1)
    r -= r.mean(1, keepdims=True)
    norm = np.linalg.norm(r, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(norm > 0, r / np.where(norm > 0, norm, 1), np.nan)


def similarity_matrix(maps, others=None) -> np.ndarray:
    """(n, m) Spearman correlations of every map with every map of `others` (default: `maps` itself)."""
    a = _rank_rows(maps)
    return a @ (a if others is None else _rank_rows(others)).T


def paired_similarity(maps, others) -> np.ndarray:
    """Spearman correlation of each map with the corresponding map of `others`."""
    return (_rank_rows(maps) * _rank_rows(others)).sum(1)


def pairwise_similarity(maps) -> list[float]:
    """rank_similarity of every pair of different images' maps."""
    s = similarity_matrix(maps)
    return [float(s[i, j]) for i, j in itertools.combinations(range(len(s)), 2)]


def _mean_off_diagonal(s: np.ndarray) -> np.ndarray:
    s = np.array(s, dtype=float)
    np.fill_diagonal(s, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN rows stay NaN
        return np.nanmean(s, axis=1)


def image_specificity(maps, retest) -> list[float]:
    """Per image: similarity of its map to its map in `retest` (the same image under imperceptible input noise)
    minus its mean similarity to the other images' maps. About 0 for a map that ignores the image (e.g. a fixed
    centre prior); > 0 if the map follows the image. Pass retest = maps for maps that cannot change under noise
    (the foreground masks): their own similarity is then 1."""
    return (paired_similarity(maps, retest) - _mean_off_diagonal(similarity_matrix(maps))).tolist()


def follows_own_foreground(maps, masks) -> list[float]:
    """Per image: similarity of its map to its own foreground mask minus the mean similarity to the other images'
    masks (> 0: the map follows this image's silhouette rather than the typical one)."""
    s = similarity_matrix(maps, masks)
    return (np.diag(s) - _mean_off_diagonal(s)).tolist()


def describe(values) -> dict:
    v = np.asarray(values, dtype=float)
    ok = v[np.isfinite(v)]
    return {"mean": float(ok.mean()) if len(ok) else None, "sd": float(ok.std()) if len(ok) else None,
            "min": float(ok.min()) if len(ok) else None, "max": float(ok.max()) if len(ok) else None,
            "n": int(len(ok)), "n_undefined": int(len(v) - len(ok))}


def _reset_on_cpu(module: nn.Module) -> None:
    """module.reset_parameters() with the new values drawn on the CPU and copied into the module's own parameters,
    wherever they live: nothing is moved, and the draws are those of the module on the CPU. Only the module's direct
    parameters are re-initialised (as reset_parameters does for Linear, LayerNorm, Conv2d, Embedding); one that
    reset_parameters leaves alone keeps its value. (The same path on every device, the CPU included, so the CPU tests
    exercise what runs on MPS / CUDA.)"""
    own = {k: p for k, p in module._parameters.items() if p is not None}
    try:
        for k, p in own.items():  # NaN stand-ins on the CPU: reset_parameters initialises them in place
            module._parameters[k] = nn.Parameter(torch.full(p.shape, float("nan"), dtype=p.dtype),
                                                 requires_grad=p.requires_grad)
        module.reset_parameters()
        fresh = {k: module._parameters[k].detach() for k in own}
    finally:
        module._parameters.update(own)
    with torch.no_grad():
        for k, p in own.items():
            if not torch.isnan(fresh[k]).any():
                p.copy_(fresh[k])


@contextlib.contextmanager
def randomized(modules, seed: int = 0):
    """Re-initialise every parameter of `modules` while inside (each submodule's reset_parameters, i.e. PyTorch's
    default initialisation); the trained weights are restored on exit. The new weights are drawn on the CPU from a
    generator seeded with `seed` and copied to the model's device (_reset_on_cpu), so they are the same on every
    device, and no global random state changes."""
    saved = [{k: v.detach().clone() for k, v in m.state_dict().items()} for m in modules]
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        for m in modules:
            for sub in m.modules():
                if hasattr(sub, "reset_parameters"):
                    _reset_on_cpu(sub)
    try:
        yield
    finally:
        for m, state in zip(modules, saved):
            m.load_state_dict(state)


def candidate_layers(model: nn.Module) -> dict[str, nn.Module]:
    """Layers Grad-CAM could hook, compared by layer_check; the first is the default."""
    layers = blocks(model)
    return {"last block, LayerNorm 1 (default)": layers[-1].layer_norm1,
            "second-to-last block output": layers[-2],
            "last block output": layers[-1]}


@torch.no_grad()
def high_norm_tokens(model: nn.Module, x: torch.Tensor, factor: float = 3.0) -> torch.Tensor:
    """(B, h * w) CPU mask of the patch tokens whose norm in the second-to-last block's output exceeds `factor` x the
    image's median: the high-norm tokens large ViTs keep in background patches to store global information
    (Darcet et al. 2024)."""
    store = {}

    def keep(module, args, output):
        store["tokens"] = (output[0] if isinstance(output, tuple) else output).detach()

    handle = blocks(model)[-2].register_forward_hook(keep)
    try:
        clip_vision(model)(pixel_values=x)
    finally:
        handle.remove()
    norms = _host(store["tokens"][:, 1:].float().norm(dim=-1))
    return norms > factor * norms.median(dim=1, keepdim=True).values


def layer_check(model: nn.Module, x: torch.Tensor, inputs: dict | None, images: np.ndarray, task: str = "brand",
                batch_size: int = 32) -> dict:
    """Grad-CAM at each candidate layer (and rollout) on a set of images (use validation images): how many maps are
    all zero, how similar the maps of different images are (next to the foreground masks' own similarity, the value
    of maps that trace the subject exactly), the share of map mass off the white backdrop (foreground energy; a
    uniform map scores the foreground's share of the image) and on high-norm tokens, and how often the map peaks on
    a high-norm token, i.e. points at a storage token rather than at image evidence."""
    chunks = [slice(s, s + batch_size) for s in range(0, len(x), batch_size)]
    part = [{c: v[s] for c, v in (inputs or {}).items()} or None for s in chunks]
    masks = [foreground_mask(im) for im in images]
    high = torch.cat([high_norm_tokens(model, x[s]) for s in chunks])
    maps = {name: torch.cat([grad_cam(model, x[s], p, task, layer=layer)[0] for s, p in zip(chunks, part)])
            for name, layer in candidate_layers(model).items()}
    maps["attention rollout"] = torch.cat([clip_rollout(model, x[s]) for s in chunks])
    grid = next(iter(maps.values())).shape[-2:]
    out = {"n_images": int(len(x)), "foreground_area": describe([m.mean() for m in masks]),
           "foreground_mask_between_images": describe(pairwise_similarity(pooled_masks(images, grid))),
           "high_norm_token_share": describe(high.float().mean(1).tolist())}
    for name, m in maps.items():
        flat = m.flatten(1)
        ok = flat.sum(1) > 0
        fg = [energy_share(h, k) for h, k in zip(upsample(m, images.shape[1], normalize=False), masks)]
        peak = high[torch.arange(len(flat)), flat.argmax(1)]
        out[name] = {"all_zero_maps": int((~ok).sum()),
                     "between_images": describe(pairwise_similarity(m)),
                     "foreground_energy": describe(fg),
                     "worse_than_uniform": describe([f < k.mean() for f, k in zip(fg, masks) if np.isfinite(f)]),
                     "mass_on_high_norm_tokens": describe(((flat * high).sum(1) / flat.sum(1))[ok].tolist()),
                     "peak_on_high_norm_token": describe(peak[ok].float().tolist())}
    return out


def cascade(model: nn.Module, task: str = "brand", n_blocks: int = 3) -> list[tuple[str, list[nn.Module]]]:
    """Cascading randomization stages, top down (Adebayo et al. 2018): the task head; then also the final LayerNorm
    and the last block; then each block below it."""
    stages = [("head", [model.heads[task]])]
    mods = [model.heads[task], clip_vision(model).post_layernorm]
    layers = blocks(model)
    for k in range(1, min(n_blocks, len(layers)) + 1):
        mods = [*mods, layers[-k]]
        stages.append((f"head + last {k} block{'s' if k > 1 else ''}", mods))
    return stages


def sanity_checks(model: nn.Module, x: torch.Tensor, inputs: dict | None = None, task: str = "brand",
                  layer: nn.Module | None = None, n_blocks: int = 3, seed: int = 0, noise_std: float = 0.02,
                  images: np.ndarray | None = None) -> dict:
    """Spearman similarities on a batch (see the module docstring; interpret() turns them into pass / fail): between
    images (Grad-CAM, rollout and, given the images as the model sees them, the foreground masks), image specificity,
    between the maps of the top-1 and top-2 classes of each image, under imperceptible Gaussian input noise
    (noise_std in normalized units; 0.02 is about 1.4 grey levels for CLIP), and between each image's map before and
    after each cascading randomization stage (target: the class predicted by the trained model); near 1 = the maps
    ignore what is being tested."""
    cams, probs = grad_cam(model, x, inputs, task, layer=layer)
    top = probs.argsort(1, descending=True)
    second, _ = grad_cam(model, x, inputs, task, target=top[:, 1], layer=layer)
    rolls = clip_rollout(model, x)
    noise = noise_std * torch.randn(x.shape, generator=torch.Generator().manual_seed(seed))
    x_noisy = x + noise.to(device=x.device, dtype=x.dtype)
    n_cams, _ = grad_cam(model, x_noisy, inputs, task, target=top[:, 0], layer=layer)
    n_rolls = clip_rollout(model, x_noisy)
    out = {"n_images": int(len(x)),
           "between_images": {"grad_cam": describe(pairwise_similarity(cams)),
                              "rollout": describe(pairwise_similarity(rolls))},
           "image_specificity": {"grad_cam": describe(image_specificity(cams, n_cams)),
                                 "rollout": describe(image_specificity(rolls, n_rolls))},
           "top1_vs_top2_class": {"grad_cam": describe(paired_similarity(cams, second))},
           "input_noise": {"noise_std": noise_std,
                           "grad_cam": describe(paired_similarity(cams, n_cams)),
                           "rollout": describe(paired_similarity(rolls, n_rolls))},
           "randomization": []}
    if images is not None:
        fg = pooled_masks(images, cams.shape[-2:])
        out["between_images"]["foreground_mask"] = describe(pairwise_similarity(fg))
        out["image_specificity"]["foreground_mask"] = describe(image_specificity(fg, fg))
        out["follows_own_foreground"] = {"grad_cam": describe(follows_own_foreground(cams, fg)),
                                         "rollout": describe(follows_own_foreground(rolls, fg))}
    for name, mods in cascade(model, task, n_blocks):
        with randomized(mods, seed):
            r_cams, _ = grad_cam(model, x, inputs, task, target=top[:, 0], layer=layer)
            r_rolls = clip_rollout(model, x)
        out["randomization"].append({
            "randomized": name,
            "grad_cam": describe(paired_similarity(cams, r_cams)),
            "rollout": describe(paired_similarity(rolls, r_rolls))})
    return out


# ---- Interpretation ----------------------------------------------------------------------------------------------

METHODS = {"grad_cam": "Grad-CAM", "rollout": "rollout"}
CRITERIA = {
    "randomization": "the mean similarity to the trained model's maps after every cascading randomization stage is "
                     "below the mean similarity under imperceptible input noise",
    "class_sensitivity": "the mean similarity of the top-1 and top-2 class maps is below the mean similarity under "
                         "imperceptible input noise (rollout has one map per image: class-agnostic by construction)",
    "image_specificity": "the mean image specificity is above 0 (a map is more similar to the same image's map under "
                         "input noise than to the other images' maps)",
}


def _mean(d) -> float | None:
    return None if not isinstance(d, dict) else d.get("mean")


def _f(v) -> str:
    return "n/a" if v is None else f"{v:.2f}"


def _compared(value: float, ref: float, margin: float = 0.1) -> str:
    """How a between-image similarity compares with the foreground masks' (ref), in words."""
    if abs(value - ref) <= margin:
        return "about as similar across images as"
    if value > ref:
        return "more similar across images than"
    return ("far less similar across images (they do not follow the shared subject layout) than" if value < ref / 2
            else "less similar across images than")


def interpret(sanity: dict, layer_check_val: dict | None = None, examples: list[dict] | None = None) -> dict:
    """Which sanity check each method passes, with the criterion and the numbers behind it, as statements a report
    can quote. Randomization, class sensitivity and the input-noise control are the checks that separate the
    methods; the raw between-image similarity is described against the foreground masks, not scored."""
    noise = {k: _mean(sanity["input_noise"].get(k)) for k in METHODS}
    checks: dict = {}

    stages = {k: [_mean(r.get(k)) for r in sanity.get("randomization", [])] for k in METHODS}
    verdict = {k: None if noise[k] is None or not stages[k] or None in stages[k] else bool(max(stages[k]) < noise[k])
               for k in METHODS}
    words = []
    for k, name in METHODS.items():
        if verdict[k] is None:
            continue
        lo, hi = min(stages[k]), max(stages[k])
        words.append(f"{name} maps {'change' if verdict[k] else 'barely change'} when the head and then the last "
                     f"blocks are re-initialised (mean rho {_f(lo)} to {_f(hi)} across the stages, against "
                     f"{_f(noise[k])} under imperceptible input noise): "
                     + ("they depend on the trained weights" if verdict[k] else
                        "they reflect the input and the lower blocks, not the weights that decide the prediction"))
    checks["randomization"] = {**verdict, "criterion": CRITERIA["randomization"], "statement": "; ".join(words)}

    top2 = _mean(sanity.get("top1_vs_top2_class", {}).get("grad_cam"))
    gc = None if top2 is None or noise["grad_cam"] is None else bool(top2 < noise["grad_cam"])
    checks["class_sensitivity"] = {
        "grad_cam": gc, "rollout": False, "criterion": CRITERIA["class_sensitivity"],
        "statement": f"Grad-CAM maps of the top-1 and top-2 brands "
                     f"{'cannot be compared' if gc is None else 'differ' if gc else 'do not differ'} (mean rho "
                     f"{_f(top2)}, against {_f(noise['grad_cam'])} for the same brand under input noise); rollout "
                     "gives one map per image whatever the class."}

    checks["input_noise_control"] = {
        "grad_cam": noise["grad_cam"], "rollout": noise["rollout"],
        "statement": f"Under imperceptible input noise (std {sanity['input_noise'].get('noise_std')} in normalized "
                     f"units) Grad-CAM maps keep a mean rho of {_f(noise['grad_cam'])} with the clean maps, rollout "
                     f"{_f(noise['rollout'])}: Grad-CAM is "
                     + ("only moderately stable, so single maps are indicative, not exact"
                        if noise["grad_cam"] is not None and noise["grad_cam"] < 0.8 else "stable")
                     + ". This is the reference for the randomization and class checks."}

    spec = {k: _mean(sanity.get("image_specificity", {}).get(k)) for k in (*METHODS, "foreground_mask")}
    sv = {k: None if spec[k] is None else bool(spec[k] > 0) for k in METHODS}
    checks["image_specificity"] = {
        **sv, "foreground_mask": spec["foreground_mask"], "criterion": CRITERIA["image_specificity"],
        "statement": f"Image specificity: Grad-CAM {_f(spec['grad_cam'])}, rollout {_f(spec['rollout'])}"
                     + (f", foreground masks {_f(spec['foreground_mask'])} (a map that traces the subject exactly)"
                        if spec["foreground_mask"] is not None else "")
                     + "; above 0 means the maps depend on the image."}

    between = {k: _mean(sanity.get("between_images", {}).get(k)) for k in (*METHODS, "foreground_mask")}
    text = (f"Mean rho between the maps of different images: Grad-CAM {_f(between['grad_cam'])}, rollout "
            f"{_f(between['rollout'])}")
    ref = between["foreground_mask"]
    if ref is not None:
        text += (f", foreground masks {_f(ref)} (maps that trace each image's subject exactly). Every photo shows a "
                 "centred model on a white backdrop, so maps that follow the subject are this similar across images "
                 "whether or not they explain the prediction: this describes the maps, it is no pass/fail check. "
                 + "; ".join(f"{name} maps are {_compared(between[k], ref)} the silhouettes"
                             for k, name in METHODS.items() if between[k] is not None))
    checks["between_images"] = {**between, "pass_fail": None, "statement": text + "."}

    def passes(k: str) -> str:
        got = [name for c, name in (("randomization", "randomization"), ("class_sensitivity", "class-sensitivity"))
               if checks[c].get(k)]
        if len(got) == 2:
            return "passes both the randomization and the class-sensitivity check"
        return f"passes only the {got[0]} check" if got else \
            "passes neither the randomization nor the class-sensitivity check"

    specific = [METHODS[k] for k in METHODS if sv[k]]
    out = {"checks": checks, "summary": (
        f"Grad-CAM {passes('grad_cam')}; rollout {passes('rollout')}. "
        + (f"{' and '.join(specific)} maps are image-specific. " if specific else "")
        + "The raw between-image similarity is no criterion on these centred catalog photos. Grad-CAM maps keep a "
        f"mean rho of {_f(noise['grad_cam'])} under imperceptible input noise (rollout {_f(noise['rollout'])}).")}

    default = (layer_check_val or {}).get("last block, LayerNorm 1 (default)")
    if default:
        area = _mean(layer_check_val["foreground_area"])
        out["foreground_energy"] = {
            "statement": f"On {layer_check_val['n_images']} validation images {_f(_mean(default['foreground_energy']))} "
                         "of the default-layer Grad-CAM mass lies on the foreground, i.e. off the white backdrop (the "
                         f"foreground covers {_f(area)} of the image); {_f(_mean(default['worse_than_uniform']))} of "
                         "the maps put less mass there than a uniform map would. The foreground includes the model's "
                         "skin, hair, face and shoes, so this measures mass off the backdrop, not on the garment; "
                         "which body part a map points at (garment versus face, hair or shoes) is a qualitative "
                         "reading of the figure, not measured (that needs a human-parsing model).",
            "definition": "share of the map's mass on pixels that are not the white backdrop (person and garment)"}
    if examples:
        energy = [e.get("grad_cam_foreground_energy") for e in examples]
        energy = [v for v in energy if v is not None and np.isfinite(v)]
        if energy:
            out["examples"] = {
                "n": len(energy), "grad_cam_mostly_on_backdrop": int(sum(v < 0.5 for v in energy)),
                "statement": f"{sum(v < 0.5 for v in energy)} of the {len(energy)} explained images have most of "
                             "their Grad-CAM mass on the white backdrop."}
    return out


# ---- Example selection and figure --------------------------------------------------------------------------------


def select_examples(true: np.ndarray, pred: np.ndarray, n: int = 12, seed: int = 0) -> list[tuple[int, int, bool]]:
    """(row, class, correct) for one correct and one wrong prediction of each of the ceil(n / 2) classes most
    frequent in `true` (ties by class index), drawn with a fixed seed: representative, not cherry-picked.
    A class without a wrong (or correct) prediction contributes only the other kind."""
    true, pred = np.asarray(true), np.asarray(pred)
    classes, counts = np.unique(true, return_counts=True)
    order = classes[np.lexsort((classes, -counts))][:math.ceil(n / 2)]
    rng = np.random.default_rng(seed)
    picks = []
    for c in order:
        for correct in (True, False):
            rows = np.flatnonzero((true == c) & ((pred == c) == correct))
            if len(rows):
                picks.append((int(rng.choice(rows)), int(c), correct))
    return picks[:n]


def overlay(ax, image: np.ndarray, heat: np.ndarray, cmap: str = "inferno") -> None:
    """The photo in mid-grey tones with the map on top, its opacity following the map, so unimportant regions show
    the photo and the colours stay visible on white backgrounds and black garments alike."""
    import matplotlib

    ax.imshow(0.25 + 0.5 * np.asarray(image, dtype=float).mean(-1) / 255, cmap="gray", vmin=0, vmax=1)
    rgba = matplotlib.colormaps[cmap](np.clip(heat, 0, 1))
    rgba[..., 3] = 0.9 * np.clip(heat, 0, 1)
    ax.imshow(rgba)


def figure(examples: list[dict], row_label: str = "true",
           column_titles: tuple[str, str] = ("correct prediction", "wrong prediction")):
    """Grid with one row per class and two halves (slots): for each example the photo, the Grad-CAM overlay and
    (when given) the rollout overlay. Each example: image (H, W, 3 uint8), cam and optionally rollout ((H, W) in
    [0, 1]), cls (row name), correct (this model's prediction was right; colours the caption), caption (shown under
    the photo), and optionally slot (0 = left half, 1 = right half; default: 0 if correct, else 1)."""
    from thriftfindr import viz  # sets the Agg backend before pyplot loads

    import matplotlib.pyplot as plt

    rows = list(dict.fromkeys(e["cls"] for e in examples))
    cells = [(e["cls"], e.get("slot", 0 if e["correct"] else 1)) for e in examples]
    if len(set(cells)) != len(cells):
        raise ValueError("two examples share a row and slot of the figure")
    panels = ["photo", "Grad-CAM"] + (["rollout"] if all("rollout" in e for e in examples) else [])
    ncol = 2 * len(panels)
    cell = 6.9 / (ncol + 1.0)
    fig, axes = plt.subplots(len(rows), ncol, figsize=(cell * (ncol + 1.0), cell * 1.28 * len(rows) + 0.3),
                             squeeze=False, gridspec_kw={"wspace": 0.05, "hspace": 0.36})
    for ax in axes.ravel():
        ax.axis("off")
    for e, (cls, slot) in zip(examples, cells):
        r, c0 = rows.index(cls), slot * len(panels)
        for k, panel in enumerate(panels):
            ax = axes[r][c0 + k]
            if panel == "photo":
                ax.imshow(e["image"])
                ax.text(0.0, -0.03, e["caption"], transform=ax.transAxes, ha="left", va="top", fontsize=5.8,
                        color=viz.INK if e["correct"] else viz.SERIES[1])
            else:
                overlay(ax, e["image"], e["cam" if panel == "Grad-CAM" else "rollout"])
    for r, name in enumerate(rows):
        axes[r][0].text(-0.08, 0.5, f"{row_label}:\n{name}", transform=axes[r][0].transAxes, ha="right",
                        va="center", fontsize=6.5)
    for side, start in zip(column_titles, (0, len(panels))):
        left, right = axes[0][start].get_position(), axes[0][start + len(panels) - 1].get_position()
        fig.text((left.x0 + right.x1) / 2, right.y1 + 0.32 / fig.get_figheight(), side, ha="center", va="bottom",
                 fontsize=7.5, color=viz.INK)
        for k, panel in enumerate(panels):
            axes[0][start + k].set_title(panel, fontsize=6.5, color=viz.INK2, pad=3)
    return fig
