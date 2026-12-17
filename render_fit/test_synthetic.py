"""Synthetic recovery test: render a known 3-cell overlapping scene, perturb shapes + appearance, refit.
Checks shape IoU against the true shapes and whether the depth-order search recovers the true order."""
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fit  # noqa: E402
from render import init_params, render, layers  # noqa: E402

fit.N_WARM, fit.N_SWAP, fit.N_JOINT = 200, 80, 800


def ellipse(c, a, b, phi, n=40):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    p = np.stack([a * np.cos(t), b * np.sin(t)], 1)
    R = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
    return p @ R.T + c


def main():
    rng = np.random.default_rng(1)
    H = W = fit.CANVAS
    polys = [ellipse([95, 80], 60, 45, 0.3), ellipse([110, 140], 55, 50, -0.2), ellipse([150, 100], 40, 55, 1.0)]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    pts = jnp.asarray(np.stack([yy, xx], -1))
    masks = np.stack([fit.poly_mask(p, (H, W)) for p in polys])
    region = fit.binary_dilation(masks.any(0), iterations=fit.DILATE)
    dummy = np.full((H, W), 0.5, np.float32)
    true = init_params(polys, dummy, region, s_max=fit.S_MAX)
    S = 3
    true.update(c0=true["c0"].at[:S].set(jnp.array([0.2, -0.2, 0.49])),
                a0=true["a0"].at[:S].set(jnp.array([0.4, 0.8, 0.0])),
                gc=true["gc"].at[:S].set(jnp.asarray(0.05 * rng.standard_normal((S, 8, 8)))),
                rad_c=true["rad_c"].at[:S, 3].set(0.1),
                mem_c=true["mem_c"].at[:S].set(jnp.array([-0.85, -1.39, -0.41])),
                mem_b=true["mem_b"].at[:S].set(1.5), bg=jnp.full((16, 16), 0.7))
    dummies = list(range(fit.S_MAX - 1, S - 1, -1))
    true_perm = jnp.array(dummies + [2, 0, 1])   # cell 1 on top, cell 2 at the bottom
    img = np.asarray(render(true, true_perm, pts)) + 0.02 * rng.standard_normal((H, W)).astype(np.float32)

    # perturbed "GT" polygons: shifted / scaled
    pert = [(p - p.mean(0)) * rng.uniform(0.9, 1.1) + p.mean(0) + rng.normal(0, 4, 2) for p in polys]
    s = dict(name="synthetic", img=img, polys=pert, masks=np.stack([fit.poly_mask(p, (H, W)) for p in pert]),
             region=region, pts=pts, labels=["cell"] * S, crop=(0, 0, H, W))
    r = fit.fit_one(s)
    _, sdf = layers(r["final"], pts)
    fm = np.asarray(sdf)[:S] > 0
    iou = [(fm[i] & masks[i]).sum() / (fm[i] | masks[i]).sum() for i in range(S)]
    iou0 = [(s["masks"][i] & masks[i]).sum() / (s["masks"][i] | masks[i]).sum() for i in range(S)]
    print("IoU perturbed init vs true:", np.round(iou0, 3))
    print("IoU fitted vs true:        ", np.round(iou, 3))
    # only relative order of overlapping pairs is identifiable
    pos_t = np.argsort(np.asarray(true_perm)); pos_f = np.argsort(r["perm"])
    ok = all((pos_t[i] < pos_t[j]) == (pos_f[i] < pos_f[j]) for i, j in fit.overlapping_pairs(masks))
    print("true order", [i for i in np.asarray(true_perm) if i < S], "fitted order", [i for i in r["perm"] if i < S], "pairwise order recovered:", ok)


if __name__ == "__main__":
    main()
