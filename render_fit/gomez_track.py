"""Track one Gomez et al. (Zenodo 7912264) EmbryoScope time-lapse frame by frame with the layered spline renderer
and discrete division search; compare the tracked cell count with the annotated phases (t2 .. t8).

Native 500x500 frames, CANVAS=256 crop around the embryo. Init: Cellpose-SAM label map of the start frame
(data/gomez/<embryo>_RUN<start>_cpsam.tif, made in .venv-cp4). Every frame: short warm-started refit (no
division). Full division search (track.division_search) when the refit loss exceeds TRIGGER x the lowest loss since
the last change of cell count, or SEARCH_EVERY frames after the last search.
Usage: CANVAS=256 ~/.pyenv/versions/myenv/bin/python render_fit/gomez_track.py LS1045-4 95 271
"""
import glob
import json
import os
import re
import sys
import time

os.environ.setdefault("CANVAS", "256")
import jax.numpy as jnp  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import tifffile  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.ndimage import binary_dilation  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fit  # noqa: E402
import track  # noqa: E402
from fit import CANVAS, LR_SHAPE, run_steps  # noqa: E402
from shape import amodal_polys, contour  # noqa: E402

GOMEZ = os.path.join(fit.ROOT, "data", "gomez")
OUT = os.path.join(fit.ROOT, "results", "gomez_track")
track.DILATE = 15
N_APP, N_JOINT_F = 40, 120
TRIGGER = 1.10
SEARCH_EVERY = 10
PHASES = ["t2", "t3", "t4", "t5", "t6", "t7", "t8", "t9+"]


def log(*a):
    print(*a, flush=True)


def frames(embryo):
    fs = glob.glob(os.path.join(GOMEZ, "embryo_dataset", embryo, "**", "*.jpeg"), recursive=True)
    return {int(re.search(r"RUN(\d+)", f).group(1)): f for f in fs}


def phases(embryo):
    out = {}
    for line in open(os.path.join(GOMEZ, "embryo_dataset_annotations", f"{embryo}_phases.csv")):
        k, a, b = line.strip().split(",")
        out[k] = (int(a), int(b))
    return out


def true_count(ph, idx):
    for k in PHASES:
        if k in ph and ph[k][0] <= idx <= ph[k][1]:
            return 9 if k == "t9+" else int(k[1:])
    return None


def main():
    embryo, start, end = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    out = os.path.join(OUT, embryo)
    os.makedirs(out, exist_ok=True)
    fr, ph = frames(embryo), phases(embryo)
    load = lambda i: np.asarray(Image.open(fr[i]).convert("L"), np.float32) / 255.0  # noqa: E731

    lab = tifffile.imread(os.path.join(GOMEZ, f"{embryo}_RUN{start}_cpsam.tif"))
    polys = amodal_polys(lab, 1500)
    allp = np.concatenate(polys)
    H, W = lab.shape
    ctr = (allp.min(0) + allp.max(0)) / 2
    r0 = int(np.clip(ctr[0] - CANVAS / 2, 0, H - CANVAS))
    c0 = int(np.clip(ctr[1] - CANVAS / 2, 0, W - CANVAS))
    crop = lambda im: im[r0:r0 + CANVAS, c0:c0 + CANVAS]  # noqa: E731

    t0 = time.time()
    img = crop(load(start))
    polys = [p - [r0, c0] for p in polys]
    n = len(polys)
    masks = np.stack([fit.poly_mask(p, img.shape) for p in polys])
    region = binary_dilation(masks.any(0), iterations=track.DILATE)
    fit.S_MAX = track.bucket(n)          # slot count follows the cell count (see track.BUCKETS)
    r = fit.fit_one(dict(polys=polys, img=img, region=region, masks=masks), log=log, w_pull=0.0)
    fit.S_MAX = track.S_MAX
    params, perm = r["final"], jnp.asarray(r["perm"])
    log(f"RUN{start}: init {n} cells ({time.time() - t0:.0f}s)")

    hist = []
    best_since_change, last_search = np.inf, start
    for idx in sorted(i for i in fr if start <= i <= end):
        t1 = time.time()
        img = crop(load(idx))
        ctx = track.make_ctx(img, params, n)
        p, st, _ = run_steps(ctx, params, perm, N_APP)
        p, _, l = run_steps(ctx, p, perm, N_JOINT_F, lr_shape=LR_SHAPE, state=st)
        params = p
        searched, table = False, []
        if idx > start and (l > TRIGGER * best_since_change or idx - last_search >= SEARCH_EVERY):
            searched, last_search = True, idx
            n_old = n
            params, perm, n, table = track.division_search(img, params, perm, n)
            if n != n_old:
                ctx = track.make_ctx(img, params, n)
                params, st, l = run_steps(ctx, params, perm, 400, lr_shape=LR_SHAPE)
                best_since_change = np.inf
        best_since_change = min(best_since_change, l)
        tc = true_count(ph, idx)
        hist.append(dict(run=idx, n=n, true=tc, loss=l, searched=searched, hypotheses=table,
                         loc=np.asarray(params["loc"][:n]).tolist(), raw=np.asarray(params["raw"][:n]).tolist(),
                         perm=np.asarray(perm).tolist()))
        log(f"RUN{idx}: {n} cells (annotated {tc}), loss {l:.6f}{'  [searched]' if searched else ''} "
            f"({time.time() - t1:.0f}s)")
        json.dump(dict(embryo=embryo, crop=[r0, c0], phases=ph, frames=hist), open(os.path.join(out, "track.json"), "w"))
    summary(embryo, out, hist, ph, frames=fr, crop=crop)


def summary(embryo, out, hist, ph, frames, crop):
    runs = np.array([h["run"] for h in hist])
    ns = np.array([h["n"] for h in hist])
    tc = np.array([h["true"] if h["true"] is not None else -1 for h in hist])
    ok = tc > 0
    acc = float((ns[ok] == tc[ok]).mean())
    log(f"cell-count accuracy over {ok.sum()} annotated frames: {acc:.3f}")
    fig = plt.figure(figsize=(20, 9))
    ax = fig.add_subplot(2, 1, 1)
    ax.step(runs, np.where(ok, tc, np.nan), where="mid", color="k", lw=2, label="annotated (phases)")
    ax.step(runs, ns, where="mid", color="tab:red", lw=1.5, label="tracked")
    s = [h["run"] for h in hist if h["searched"]]
    ax.plot(s, [hist[[h["run"] for h in hist].index(r_)]["n"] for r_ in s], "x", color="tab:blue", label="division search")
    ax.set_xlabel("frame (RUN)")
    ax.set_ylabel("# cells")
    ax.set_title(f"{embryo}: cell count, accuracy {acc:.2f}")
    ax.legend()
    # contours at the middle frame of each phase
    picks = [(k, (ph[k][0] + ph[k][1]) // 2) for k in PHASES if k in ph and ph[k][0] <= runs.max() and ph[k][1] >= runs.min()]
    for j, (k, rr) in enumerate(picks[:8]):
        h = min(hist, key=lambda h: abs(h["run"] - rr))
        a = fig.add_subplot(2, 8, 9 + j)
        a.imshow(crop(np.asarray(Image.open(frames[h["run"]]).convert("L"))), cmap="gray")
        for i in range(h["n"]):
            c = np.asarray(contour(jnp.asarray(h["loc"][i]), jnp.asarray(h["raw"][i]), 200))
            depth = h["perm"].index(i)
            a.plot(c[:, 1], c[:, 0], color=plt.get_cmap("plasma")(depth / 10), lw=1.2)
        a.set_title(f"{k}: RUN{h['run']}, {h['n']} cells")
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(out, "summary.png"), dpi=70)


if __name__ == "__main__":
    main()
