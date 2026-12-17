"""Time-lapse tracking with the layered spline renderer + discrete division search (no GT used in fitting).

Frame 0 (RUN141): Cellpose-SAM init -> full render fit.
Frame t -> t+1: start from frame t's fitted cells, appearance and depth order, then greedily:
    hypotheses = {no division} U {cell i splits along axis phi (N_ANGLES), daughter a or b on top}
    all hypotheses screened in one vmapped batch at half resolution with the per-frame refit schedule
    (N_SCREEN_APP appearance-only + N_SCREEN_JOINT joint steps); score = data loss
    accept the best division if it beats the current loss by > ACCEPT (relative); repeat (several divisions
    can happen across a long gap); then a full refinement (joint fit with depth-order search).
A daughter pair is made by cutting the parent mask with a line through its centroid; each half -> star spline;
both daughters inherit the parent's appearance and depth position.
Usage: CANVAS=512 ~/.pyenv/versions/myenv/bin/python render_fit/track.py [RUN141 RUN142 ...]
"""
import json
import os
import sys
import time

os.environ.setdefault("CANVAS", "512")
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.ndimage import binary_dilation  # noqa: E402
from skimage.measure import find_contours  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fit  # noqa: E402
from fit import CANVAS, PTS, S_MAX, LR_SHAPE, N_JOINT, match, poly_mask, run_steps, order_search  # noqa: E402
import optax  # noqa: E402
from render import render, regulariser, PER_SHAPE, SHAPE_KEYS  # noqa: E402
from shape import amodal_polys, contour, inv_softplus, polygon_to_params  # noqa: E402

OUT = os.path.join(fit.ROOT, "results", "track")
N_ANGLES = 6
N_SCREEN_APP, N_SCREEN_JOINT = 40, 120   # same as a per-frame refit
ACCEPT = 0.03
DILATE = 30
SEQ = ["RUN141", "RUN142", "RUN156", "RUN157", "RUN221", "RUN222"]


def log(*a):
    print(*a, flush=True)


def masks_of(params, n):
    return np.stack([poly_mask(np.asarray(contour(params["loc"][i], params["raw"][i], 400)), (CANVAS, CANVAS))
                     for i in range(n)])


def make_ctx(img, params, n):
    region = binary_dilation(masks_of(params, n).any(0), iterations=DILATE)
    w = jnp.asarray(region, jnp.float32)
    return dict(img=jnp.asarray(img), w=w / w.sum(), init=params, w_pull=0.0, region=region)


def split(params, perm, n, i, phi, a_on_top, m):
    """Replace cell i (mask m) by two daughters: its halves on either side of a line through its centroid with
    normal angle phi (so the daughters add up to the parent). Daughter b -> slot n; both inherit the parent's
    appearance and depth position, a or b on top."""
    ys, xs = np.nonzero(m)
    c = np.array([ys.mean(), xs.mean()])
    side = (ys - c[0]) * np.cos(phi) + (xs - c[1]) * np.sin(phi) > 0
    halves = []
    for sd in (side, ~side):
        h = np.zeros_like(m)
        h[ys[sd], xs[sd]] = True
        poly = max(find_contours(np.pad(h, 1).astype(float), 0.5), key=len)[::3] - 1
        halves.append(polygon_to_params(poly))
    p = {k: np.array(v) for k, v in params.items()}
    for k in PER_SHAPE:
        p[k][n] = p[k][i]
    (p["loc"][i], p["raw"][i]), (p["loc"][n], p["raw"][n]) = halves
    order = [s for s in np.asarray(perm).tolist() if s != n]
    pos = order.index(i)
    order[pos:pos + 1] = [n, i] if a_on_top else [i, n]   # later = on top
    return p, np.asarray(order)


# ------------------------------------------------------------------ slot buckets
# Params are padded with invisible dummy slots so the jitted step compiles once per slot count. Dummies cost as
# much as real cells (full-canvas SDF), so the slot count follows the cell count in buckets (one compile each).
BUCKETS = (4, 6, 8, 10)
DUMMY = dict(loc=np.array([-1000.0, -1000.0]), raw=np.asarray(inv_softplus(np.full(16, 5.0))), a0=-30.0,
             mem_b=-30.0, halo_b=-30.0, mem_w=float(inv_softplus(2.0)))


def bucket(n):
    """Smallest bucket with room for n cells plus one free slot (for a daughter)."""
    return next(b for b in BUCKETS if b >= n + 1) if n + 1 <= BUCKETS[-1] else BUCKETS[-1]


def resize_slots(params, perm, S):
    """Grow (append dummies at the bottom of the depth order) or shrink (drop trailing dummy slots) to S slots."""
    S0 = params["loc"].shape[0]
    p = {k: np.asarray(v) for k, v in params.items()}
    order = [int(i) for i in np.asarray(perm)]
    if S > S0:
        for k in PER_SHAPE:
            pad = np.zeros((S - S0,) + p[k].shape[1:], p[k].dtype)
            if k in DUMMY:
                pad[...] = DUMMY[k]
            p[k] = np.concatenate([p[k], pad])
        order = list(range(S0, S)) + order
    elif S < S0:
        for k in PER_SHAPE:
            p[k] = p[k][:S]
        order = [i for i in order if i < S]
    return {k: jnp.asarray(v) for k, v in p.items()}, jnp.asarray(order)


# ------------------------------------------------------------------ batched half-resolution screening
# All hypotheses of one search share the slot count, so they run as one vmapped batch. Screening only has to rank
# them, so it runs at half resolution: the image is 2x2-averaged and the renderer is evaluated at the centres of
# the 2x2 blocks, in full-resolution coordinates (shape params are unchanged). The PSF is in output pixels, so the
# screened PSF is not carried back; the winner is refitted at full resolution.
SCREEN_DS = 2
_pts_half = PTS[SCREEN_DS // 2::SCREEN_DS, SCREEN_DS // 2::SCREEN_DS] - 0.5 * (SCREEN_DS // 2 > 0)


def _pool(x):
    h, w = x.shape[0] // SCREEN_DS, x.shape[1] // SCREEN_DS
    return x[:h * SCREEN_DS, :w * SCREEN_DS].reshape(h, SCREEN_DS, w, SCREEN_DS).mean((1, 3))


def _loss_half(params, perm, img, w, init):
    d = jnp.sum(w * (render(params, perm, _pts_half) - img) ** 2)
    return d + regulariser(params, init, w_pull=0.0), d


def _step_half(params, state, perm, img, w, init, lr_shape):
    (_, d), g = jax.value_and_grad(_loss_half, has_aux=True)(params, perm, img, w, init)
    upd, state = fit._adam.update(g, state, params)
    upd = {k: -(lr_shape if k in SHAPE_KEYS else fit.LR_APP) * u for k, u in upd.items()}
    return optax.apply_updates(params, upd), state, d


_vstep = jax.jit(jax.vmap(_step_half, in_axes=(0, 0, 0, None, None, 0, None)))
_vinit = jax.jit(jax.vmap(fit._adam.init))
BATCH = 32 if CANVAS // SCREEN_DS <= 128 else 16


def screen_batch(ctx, hyps):
    """hyps: list of (params, perm) with equal slot counts. Same schedule as the per-frame refit, at half
    resolution, in fixed-size batches (padded by repeating hypothesis 0, so nothing recompiles)."""
    img = jnp.asarray(_pool(np.asarray(ctx["img"])))
    w = _pool(np.asarray(ctx["w"]))
    w = jnp.asarray(w / w.sum())
    padded = hyps + [hyps[0]] * (-len(hyps) % BATCH)
    out_p, out_l = [], []
    for b in range(0, len(padded), BATCH):
        chunk = padded[b:b + BATCH]
        P = {k: jnp.asarray(np.stack([np.asarray(h[0][k]) for h in chunk])) for k in chunk[0][0]}
        perms = jnp.asarray(np.stack([np.asarray(h[1]) for h in chunk]))
        P0, st = P, _vinit(P)
        for t in range(N_SCREEN_APP + N_SCREEN_JOINT):
            P, st, d = _vstep(P, st, perms, img, w, P0, LR_SHAPE if t >= N_SCREEN_APP else 0.0)
        out_l += np.asarray(d).tolist()
        out_p += [{k: np.asarray(v[j]) for k, v in P.items()} for j in range(len(chunk))]
    return out_p[:len(hyps)], out_l[:len(hyps)]


def refine(ctx, params, perm, n):
    p, st, _ = run_steps(ctx, params, perm, N_JOINT // 2, lr_shape=LR_SHAPE)
    pairs = fit.overlapping_pairs(masks_of(p, n))
    p, st, perm = order_search(ctx, p, st, perm, pairs, LR_SHAPE, log)
    p, _, d = run_steps(ctx, p, perm, N_JOINT // 2, lr_shape=LR_SHAPE, state=st)
    return p, perm, d


def division_search(img, params, perm, n):
    """Greedy: screen {no division} + every single split (cell x axis x which daughter on top) in one batch.
    Accept the best split if it beats no division by > ACCEPT (relative) and repeat from it (several divisions
    across a long gap). Returns full-resolution-ready params (the winner's screened shapes and per-cell
    appearance, the input's global PSF/background), its perm, the cell count and the hypothesis table."""
    ctx = make_ctx(img, params, n)
    table = []
    cur, cur_perm, accepted = params, perm, False
    while n < S_MAX:
        t0 = time.time()
        cur, cur_perm = resize_slots(cur, cur_perm, bucket(n))
        p0 = {k: np.asarray(v) for k, v in cur.items()}
        perm0 = np.asarray(cur_perm)
        masks = masks_of(cur, n)
        keys = [None] + [(i, phi, top) for i in range(n) for phi in np.arange(N_ANGLES) * np.pi / N_ANGLES
                         for top in (True, False)]
        hyps = [(p0, perm0)] + [split(p0, perm0, n, i, phi, top, masks[i]) for i, phi, top in keys[1:]]
        ps, ls = screen_batch(ctx, hyps)
        l0 = ls[0]
        for key, l in zip(keys, ls):
            table.append(dict(kind="none", n=n, loss=l) if key is None else
                         dict(kind="split", n=n, cell=key[0], phi_deg=round(float(np.degrees(key[1]))), top=key[2], loss=l))
        j = int(np.argmin(ls[1:])) + 1
        i, phi, top = keys[j]
        log(f"  {len(hyps)} hypotheses ({bucket(n)} slots) in {time.time() - t0:.0f}s. no division: {l0:.6f}; "
            f"best split: cell {i} axis {np.degrees(phi):.0f} deg, {'a' if top else 'b'} on top: {ls[j]:.6f} "
            f"({100 * (1 - ls[j] / l0):.1f}% lower)")
        if ls[j] > l0 * (1 - ACCEPT):
            break
        win = dict(ps[j])
        for k in ("psf", "bg"):
            win[k] = p0[k]
        cur, cur_perm, n, accepted = {k: jnp.asarray(v) for k, v in win.items()}, jnp.asarray(hyps[j][1]), n + 1, True
    cur, cur_perm = resize_slots(cur, cur_perm, bucket(n))
    return cur, cur_perm, n, table


def figure(name, img, params, perm, n, s, crop, m, table, path):
    r0, c0 = crop
    fig, ax = plt.subplots(1, 4, figsize=(22, 5.5))
    ren = np.asarray(render(params, perm, PTS))
    for a, im, t in ((ax[0], img, name), (ax[1], ren, "render"), (ax[2], img, "")):
        a.imshow(im, cmap="gray", vmin=0, vmax=1)
        a.set_title(t)
        a.axis("off")
    depth = {int(k): d for d, k in enumerate(np.asarray(perm).tolist())}
    for g in s["gt_polys"]:
        ax[2].plot(g[:, 1] - c0, g[:, 0] - r0, "--", color="lime", lw=1)
    for i in range(n):
        cpts = np.asarray(contour(params["loc"][i], params["raw"][i], 300))
        ax[2].plot(cpts[:, 1], cpts[:, 0], color=plt.get_cmap("plasma")(depth[i] / S_MAX), lw=1.6)
    ax[2].set_title(f"fit (colour = depth) vs GT (green --): F1 {m['f1']:.2f}, mIoU {m['mean_iou']:.3f}")
    if table:
        sp = [t for t in table if t["kind"] == "split"]
        ax[3].scatter(range(len(sp)), [t["loss"] for t in sp], c=[t["cell"] for t in sp], cmap="tab10", s=14)
        for t in table:
            if t["kind"] == "none":
                ax[3].axhline(t["loss"], color="k", ls=":", lw=1)
        ax[3].set_title("screened division hypotheses (colour = cell); dotted = no division")
        ax[3].set_xlabel("hypothesis")
        ax[3].set_ylabel("data loss")
    else:
        ax[3].axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=70)
    plt.close()


def main():
    names = sys.argv[1:] or SEQ
    os.makedirs(OUT, exist_ok=True)
    frames = {s["name"]: s for s in fit.load_embryos()}
    first = fit.cpsam_init(frames[names[0]])
    first["polys"] = amodal_polys(first["cp_label"], fit.CPSAM_MIN_AREA)
    allp = np.concatenate(first["polys"])
    ctr = (allp.min(0) + allp.max(0)) / 2
    H, W = first["img"].shape
    r0 = int(np.clip(ctr[0] - CANVAS / 2, 0, H - CANVAS))
    c0 = int(np.clip(ctr[1] - CANVAS / 2, 0, W - CANVAS))
    crop = (r0, c0)
    metrics = []
    params = perm = None
    for k, name in enumerate(names):
        t0 = time.time()
        s = frames[name]
        img = s["img"][r0:r0 + CANVAS, c0:c0 + CANVAS]
        table = []
        if k == 0:
            polys = [p - [r0, c0] for p in first["polys"]]
            n = len(polys)
            masks = np.stack([poly_mask(p, img.shape) for p in polys])
            region = binary_dilation(masks.any(0), iterations=DILATE)
            fit.S_MAX = bucket(n)
            r = fit.fit_one(dict(polys=polys, img=img, region=region, masks=masks), log=log, w_pull=0.0)
            fit.S_MAX = S_MAX
            params, perm = r["final"], jnp.asarray(r["perm"])
            log(f"{name}: Cellpose-SAM init, {n} cells")
        else:
            log(f"{name}: from {names[k - 1]} ({n} cells)")
            params, perm, n, table = division_search(img, params, perm, n)
            ctx = make_ctx(img, params, n)
            params, perm, d = refine(ctx, params, perm, n)
        full = [np.pad(mm, ((r0, H - r0 - CANVAS), (c0, W - c0 - CANVAS))) for mm in masks_of(params, n)]
        m, _ = match(s["gt_masks"], full)
        log(f"{name}: {n} cells (GT {len(s['gt_masks'])}), F1 {m['f1']:.2f}, mIoU {m['mean_iou']:.3f}  "
            f"({time.time() - t0:.0f}s)")
        metrics.append(dict(name=name, n=n, seconds=round(time.time() - t0), **m, hypotheses=table))
        np.savez(os.path.join(OUT, f"{name}_params.npz"), perm=np.asarray(perm), n=n, crop=crop,
                 **{kk: np.asarray(v) for kk, v in params.items()})
        figure(name, img, params, perm, n, s, crop, m, table, os.path.join(OUT, f"{name}.png"))
        json.dump(metrics, open(os.path.join(OUT, "metrics.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
