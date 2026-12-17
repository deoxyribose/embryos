"""Fit layered overlapping-cell renders to the EmbryoScope images.

Usage:  ~/.pyenv/versions/myenv/bin/python render_fit/fit.py [--init gt|cpsam] [RUN141 RUN157 ...]

--init gt     start from the GT cell + fragment polygons (loss region = GT union dilated 15 px)
--init cpsam  start from Cellpose-SAM (native res) label maps in results/preds/cpsam_none/embryos; no GT
              information is used in the fit (no fragments, loss region = Cellpose union dilated 30 px,
              no pull toward the init since Cellpose masks are modal / truncated at overlaps)
Writes results/render_fit[_cpsam]/<run>.png, <run>_params.npz, metrics.json and mosaic.png.
Metrics compare the fitted cells to the GT cells by Hungarian IoU matching (F1@0.5, mean IoU).
"""
import argparse
import glob
import json
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
from matplotlib.path import Path
from PIL import Image
from scipy.ndimage import binary_dilation
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from render import init_params, render, layers, regulariser, SHAPE_KEYS  # noqa: E402
from shape import contour  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "render_fit")
MARGIN = 40
DILATE = 15
CPSAM_DIR = os.path.join(ROOT, "results", "preds", "cpsam_none", "embryos")
CPSAM_MIN_AREA = 3000      # drop Cellpose specks (px)

N_WARM, N_SWAP, N_JOINT = 300, 60, 1600
LR_APP, LR_SHAPE = 0.04, 0.05


# ------------------------------------------------------------------ data

def load_embryos():
    for f in sorted(glob.glob(os.path.join(ROOT, "testImages", "*.json"))):
        d = json.load(open(f))
        img = np.asarray(Image.open(f[:-5] + ".JPG").convert("L"), np.float32) / 255.0
        shapes = [(s["label"], np.asarray(s["points"], float)[:, ::-1]) for s in d["shapes"]]  # -> (row, col)
        # cells first, fragments after
        shapes = [s for s in shapes if s[0] == "cell"] + [s for s in shapes if s[0] != "cell"]
        gt = [s[1] for s in shapes if s[0] == "cell"]
        yield dict(name=os.path.basename(f)[-11:-5], img=img,
                   labels=[s[0] for s in shapes], polys=[s[1] for s in shapes],
                   gt_polys=gt, gt_masks=[poly_mask(p, img.shape) for p in gt])


def cpsam_init(s):
    """Replace the GT init by Cellpose-SAM detections (largest outer contour of each label)."""
    import tifffile
    from skimage.measure import find_contours
    lab = tifffile.imread(os.path.join(CPSAM_DIR, s["name"] + ".tif"))
    polys = []
    for i in np.unique(lab)[1:]:
        m = lab == i
        if m.sum() < CPSAM_MIN_AREA:
            continue
        cs = find_contours(np.pad(m, 1).astype(float), 0.5)
        polys.append(max(cs, key=len)[::4] - 1)          # (row, col), subsampled
    return dict(s, labels=["cell"] * len(polys), polys=polys, cp_label=lab)


def poly_mask(poly_rc, shape):
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    return Path(poly_rc).contains_points(np.stack([yy.ravel(), xx.ravel()], 1)).reshape(shape)


CANVAS = int(os.environ.get("CANVAS", 480))   # every crop is padded to CANVAS x CANVAS ...
S_MAX = 10       # ... and to S_MAX shapes, so the jitted step compiles once for all images


def prepare(s, dilate=DILATE):
    allp = np.concatenate(s["polys"])
    H, W = s["img"].shape
    r0, c0 = np.maximum(np.floor(allp.min(0)).astype(int) - MARGIN, 0)
    r1, c1 = np.minimum(np.ceil(allp.max(0)).astype(int) + MARGIN, [H, W])
    assert r1 - r0 <= CANVAS and c1 - c0 <= CANVAS, (r1 - r0, c1 - c0)
    crop = (r0, c0, r1 - r0, c1 - c0)
    img = s["img"][r0:r1, c0:c1]
    img = np.pad(img, ((0, CANVAS - img.shape[0]), (0, CANVAS - img.shape[1])), mode="edge")
    polys = [p - [r0, c0] for p in s["polys"]]
    masks = np.stack([poly_mask(p, img.shape) for p in polys])
    region = binary_dilation(masks.any(0), iterations=dilate)
    region[crop[2]:, :] = False
    region[:, crop[3]:] = False
    return dict(s, img=img, polys=polys, masks=masks, region=region, crop=crop, pts=PTS)


_yy, _xx = np.mgrid[0:CANVAS, 0:CANVAS].astype(np.float32)
PTS = jnp.asarray(np.stack([_yy, _xx], -1))


# ------------------------------------------------------------------ optimisation

_adam = optax.scale_by_adam()


def _loss(params, perm, img, w, init, w_pull):
    d = jnp.sum(w * (render(params, perm, PTS) - img) ** 2)
    return d + regulariser(params, init, w_pull=w_pull), d


@jax.jit
def step(params, state, perm, img, w, init, lr_shape, w_pull):
    """One Adam step. Shape params use lr_shape (0 = frozen), everything else LR_APP."""
    (_, d), g = jax.value_and_grad(_loss, has_aux=True)(params, perm, img, w, init, w_pull)
    upd, state = _adam.update(g, state, params)
    upd = {k: -(lr_shape if k in SHAPE_KEYS else LR_APP) * u for k, u in upd.items()}
    return optax.apply_updates(params, upd), state, d


def run_steps(ctx, params, perm, n, lr_shape=0.0, state=None):
    state = _adam.init(params) if state is None else state
    for _ in range(n):
        params, state, d = step(params, state, perm, ctx["img"], ctx["w"], ctx["init"], lr_shape, ctx["w_pull"])
    return params, state, float(d)


def overlapping_pairs(masks):
    S = len(masks)
    return [(i, j) for i in range(S) for j in range(i + 1, S) if (masks[i] & masks[j]).sum() > 20]


def order_search(ctx, params, st, perm, pairs, lr_shape, log, sweeps=2):
    """Greedy pairwise swaps of overlapping shapes in the depth order; a swap is kept if, after N_SWAP
    refit steps, its loss beats N_SWAP steps of continuing with the current order."""
    for sweep in range(sweeps):
        improved = False
        for i, j in pairs:
            params, st, l_cur = run_steps(ctx, params, perm, N_SWAP, lr_shape, st)
            pos = np.argsort(np.asarray(perm))
            cand = np.asarray(perm).copy()
            cand[pos[i]], cand[pos[j]] = j, i
            cand = jnp.asarray(cand)
            p_c, st_c, l_c = run_steps(ctx, params, cand, N_SWAP, lr_shape, st)
            if l_c < l_cur - 1e-6:
                log(f"  order search (shapes {'free' if lr_shape else 'frozen'}) sweep {sweep}: "
                    f"swap ({i},{j}) {l_cur:.5f} -> {l_c:.5f}")
                params, st, perm, improved = p_c, st_c, cand, True
        if not improved:
            break
    return params, st, perm


def fit_one(s, log=print, w_pull=1e-5):
    t0 = time.time()
    n = len(s["polys"])
    init = init_params(s["polys"], s["img"], s["region"], s_max=S_MAX)
    w = jnp.asarray(s["region"], jnp.float32)
    ctx = dict(img=jnp.asarray(s["img"]), w=w / w.sum(), init=init, w_pull=w_pull)
    # dummies at the bottom (invisible anyway); initial guess: fragments low, first-listed cell on top
    perm = jnp.asarray(list(range(S_MAX - 1, n - 1, -1)) + list(range(n - 1, -1, -1)))

    params, st, l = run_steps(ctx, init, perm, N_WARM)
    log(f"  warm-up: data loss {l:.5f}  ({time.time() - t0:.0f}s)")

    # ---- depth-order search with GT shapes frozen -> baseline
    pairs = overlapping_pairs(s["masks"])
    params, st, perm = order_search(ctx, params, st, perm, pairs, 0.0, log)
    params, st, l_base = run_steps(ctx, params, perm, N_WARM, state=st)
    baseline = params
    log(f"  baseline (init shapes, appearance + order fitted): data loss {l_base:.5f}  ({time.time() - t0:.0f}s)")

    # ---- joint fit of shapes + appearance, with a second order search half-way (shapes now closer)
    params, st, _ = run_steps(ctx, params, perm, N_JOINT // 2, lr_shape=LR_SHAPE)
    params, st, perm = order_search(ctx, params, st, perm, pairs, LR_SHAPE, log)
    params, _, l_fin = run_steps(ctx, params, perm, N_JOINT // 2, lr_shape=LR_SHAPE, state=st)
    log(f"  joint fit: data loss {l_fin:.5f}  ({time.time() - t0:.0f}s)")
    return dict(init=init, baseline=baseline, final=params, perm=np.asarray(perm),
                l_base=l_base, l_fin=l_fin, seconds=time.time() - t0, n=n)


# ------------------------------------------------------------------ reporting

def masked_psnr(a, b, region):
    return float(10 * np.log10(1.0 / np.mean((a[region] - b[region]) ** 2)))


def match(gt_masks, pred_masks, thr=0.5):
    """Hungarian matching of GT to predicted cells on IoU (pred masks may overlap)."""
    n_gt, n_pred = len(gt_masks), len(pred_masks)
    iou = np.zeros((n_gt, n_pred))
    for i, g in enumerate(gt_masks):
        for j, p in enumerate(pred_masks):
            inter = (g & p).sum()
            iou[i, j] = inter / max((g | p).sum(), 1)
    tp, pair_iou = 0, {}
    if n_gt and n_pred:
        r, c = linear_sum_assignment(-iou)
        tp = int((iou[r, c] >= thr).sum())
        pair_iou = {int(j): float(iou[i, j]) for i, j in zip(r, c)}
    best = iou.max(1) if n_pred else np.zeros(n_gt)
    return dict(n_gt=n_gt, n_pred=n_pred, tp=tp, f1=2 * tp / max(n_gt + n_pred, 1),
                mean_iou=float(best.mean()) if n_gt else 0.0), pair_iou


def fitted_cell_masks(s, params, n):
    """Full-image masks of the fitted cells (fragments excluded)."""
    r0, c0 = s["crop"][:2]
    shp = s["gt_masks"][0].shape
    return [poly_mask(contour(params["loc"][i], params["raw"][i], 400) + [r0, c0], shp)
            for i in range(n) if s["labels"][i] == "cell"]


def report(s, r):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = r["n"]
    h, wd = s["crop"][2:]
    perm = jnp.asarray(r["perm"])
    real_perm = [int(i) for i in r["perm"] if i < n]           # bottom -> top, real shapes only
    rb = np.asarray(render(r["baseline"], perm, PTS))[:h, :wd]
    rf = np.asarray(render(r["final"], perm, PTS))[:h, :wd]
    A, sdf = layers(r["final"], PTS)
    A, fm = np.asarray(A)[:n, :h, :wd], np.asarray(sdf)[:n, :h, :wd] > 0
    img, region = s["img"][:h, :wd], s["region"][:h, :wd]
    cell_idx = [i for i in range(n) if s["labels"][i] == "cell"]
    m_init, _ = match(s["gt_masks"], fitted_cell_masks(s, r["init"], n))
    m_fin, pair = match(s["gt_masks"], fitted_cell_masks(s, r["final"], n))
    iou_of = {cell_idx[j]: v for j, v in pair.items()}           # matched GT IoU per fitted shape
    m = dict(name=s["name"], psnr_baseline=masked_psnr(rb, img, region), psnr_final=masked_psnr(rf, img, region),
             match_init=m_init, match_final=m_fin, labels=s["labels"], order_bottom_to_top=real_perm,
             seconds=r["seconds"])
    if "cp_label" in s:
        lab = s["cp_label"]
        m["match_cellpose_raw"], _ = match(s["gt_masks"], [lab == i for i in np.unique(lab)[1:]])

    S = n
    depth = {i: k for k, i in enumerate(real_perm)}
    cmap = plt.get_cmap("plasma")
    ncols = 4
    nlay = int(np.ceil(S / ncols))
    fig, ax = plt.subplots(2 + nlay, ncols, figsize=(4 * ncols, 4 * (2 + nlay)))
    for a in ax.ravel():
        a.axis("off")
    kw = dict(cmap="gray", vmin=0, vmax=1)
    rb, rf = np.where(region, rb, 0.5), np.where(region, rf, 0.5)      # outside the loss region: grey
    ax[0, 0].imshow(img, **kw); ax[0, 0].set_title(f"{s['name']}  image")
    ax[0, 1].imshow(rb, **kw); ax[0, 1].set_title(f"baseline render (init shapes)  PSNR {m['psnr_baseline']:.1f}")
    ax[0, 2].imshow(rf, **kw); ax[0, 2].set_title(f"final render  PSNR {m['psnr_final']:.1f}")
    ax[0, 3].imshow(img, **kw)
    ax[0, 3].set_title(f"GT (green --), init (white :), fit (colour=depth)\nF1@.5 init {m_init['f1']:.2f} -> "
                       f"fit {m_fin['f1']:.2f}; mIoU {m_init['mean_iou']:.2f} -> {m_fin['mean_iou']:.2f}", fontsize=9)
    r0, c0 = s["crop"][:2]
    for g in s["gt_polys"]:
        g = g - [r0, c0]
        ax[0, 3].plot(np.r_[g[:, 1], g[0, 1]], np.r_[g[:, 0], g[0, 0]], "--", c="lime", lw=0.8)
    for i in range(S):
        g = s["polys"][i]
        ax[0, 3].plot(np.r_[g[:, 1], g[0, 1]], np.r_[g[:, 0], g[0, 0]], ":", c="white", lw=0.8)
        c = contour(r["final"]["loc"][i], r["final"]["raw"][i])
        ax[0, 3].plot(c[:, 1], c[:, 0], c=cmap(depth[i] / max(S - 1, 1)), lw=1.2)
    rkw = dict(cmap="RdBu_r", vmin=-0.3, vmax=0.3)
    ax[1, 0].imshow(np.where(region, rb - img, 0), **rkw); ax[1, 0].set_title("baseline residual")
    ax[1, 1].imshow(np.where(region, rf - img, 0), **rkw); ax[1, 1].set_title("final residual")
    ax[1, 2].imshow(region, cmap="gray"); ax[1, 2].set_title("loss region")
    # colour-coded composite of layer alphas
    rgb = np.zeros(img.shape + (3,))
    for k, i in enumerate(real_perm):
        col = np.array(cmap(k / max(S - 1, 1))[:3])
        rgb = A[i][..., None] * col + (1 - A[i][..., None]) * rgb
    ax[1, 3].imshow(rgb); ax[1, 3].set_title("layer alphas (bottom→top: dark→yellow)")
    for k, i in enumerate(real_perm[::-1]):
        a = ax[2 + k // ncols, k % ncols]
        a.imshow(A[i], cmap="magma", vmin=0, vmax=1)
        a.set_title(f"layer {S - 1 - k} (top=S-1): {s['labels'][i]} {i}" +
                    (f"  GT IoU {iou_of[i]:.2f}" if i in iou_of else ""))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"{s['name']}.png"), dpi=80)
    plt.close(fig)
    np.savez(os.path.join(OUT, f"{s['name']}_params.npz"), perm=r["perm"], n_real=n, crop=np.asarray(s["crop"]),
             **{f"final_{k}": np.asarray(v) for k, v in r["final"].items()},
             **{f"baseline_{k}": np.asarray(v) for k, v in r["baseline"].items()})
    return m, (img, rb, rf)


def mosaic(triples, names):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(len(triples), 3, figsize=(12, 4 * len(triples)))
    ax = np.atleast_2d(ax)
    for k, ((img, rb, rf), n) in enumerate(zip(triples, names)):
        for a, im, t in zip(ax[k], (img, rb, rf), ("image", "baseline (init shapes)", "final")):
            a.imshow(im, cmap="gray", vmin=0, vmax=1); a.set_title(f"{n} {t}"); a.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "mosaic.png"), dpi=70)
    plt.close(fig)


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--init", choices=["gt", "cpsam"], default="gt")
    args = ap.parse_args()
    if args.init == "cpsam":
        OUT = OUT + "_cpsam"
    os.makedirs(OUT, exist_ok=True)
    metrics, triples, names = [], [], []
    for s in load_embryos():
        if args.names and s["name"] not in args.names:
            continue
        if args.init == "cpsam":
            s = cpsam_init(s)
            if not s["polys"]:
                print(f"{s['name']}: no Cellpose-SAM cells >= {CPSAM_MIN_AREA} px, nothing to fit", flush=True)
                lab = s["cp_label"]
                m_raw, _ = match(s["gt_masks"], [lab == i for i in np.unique(lab)[1:]])
                metrics.append(dict(name=s["name"], skipped=True, match_cellpose_raw=m_raw))
                continue
            s = prepare(s, dilate=30)
        else:
            s = prepare(s)
        print(f"{s['name']}: {len(s['polys'])} shapes, crop {s['crop'][2:]}", flush=True)
        r = fit_one(s, log=lambda *a: print(*a, flush=True), w_pull=0.0 if args.init == "cpsam" else 1e-5)
        m, t = report(s, r)
        print(f"  PSNR baseline {m['psnr_baseline']:.2f}  final {m['psnr_final']:.2f}  "
              f"F1@.5 init {m['match_init']['f1']:.2f} -> fit {m['match_final']['f1']:.2f}  "
              f"mIoU init {m['match_init']['mean_iou']:.3f} -> fit {m['match_final']['mean_iou']:.3f}", flush=True)
        metrics.append(m); triples.append(t); names.append(s["name"])
    json.dump(metrics, open(os.path.join(OUT, "metrics.json"), "w"), indent=1)
    mosaic(triples, names)


if __name__ == "__main__":
    main()
