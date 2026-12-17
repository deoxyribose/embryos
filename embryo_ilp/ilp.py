"""CP-SAT: merge atomic parts into (possibly overlapping) convex cells.

Variables (per slot k = candidate cluster with support >= S_SLOT, seeded at its core part c_k):
    u_k   slot used           z_pk  part p belongs to cell k (p in slot's domain: parts near the cluster)
Constraints:
    z_pk <= u_k,  z_{c_k,k} = u_k
    convexity:  for parts p, q in the domain, every part r crossed by the segment between their interior
                points satisfies z_pk + z_qk - 1 <= z_rk; if the segment leaves the domain or crosses
                background, z_pk + z_qk <= 1   (convex => connected)
    area:       A_LO u_k <= sum_p a_p z_pk <= A_HI
Objective (half-res pixels), maximise
    sum_p a_p (fg_p - F0) cov_p               cov_p <= sum_k z_pk  (coverage of evidenced foreground)
  - ETA  sum_p a_p ex_p                       ex_p >= sum_k z_pk - 1  (each extra overlap layer)
  - LAM  sum_k u_k                            per cell
  - BETA sum_k sum_{p~q} border_pq (1 - cut_pq) |z_pk - z_qk|   (cell edge where no run draws an outline)
Usage: .venv-cp4/bin/python -I embryo_ilp/ilp.py [names]
"""
import json
import os
import sys
import time
from dataclasses import asdict, dataclass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from ortools.sat.python import cp_model  # noqa: E402
from scipy import ndimage  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402
from skimage import measure  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import parts as pt  # noqa: E402
from datasets import load_embryos  # noqa: E402

OUT = os.path.join(ROOT, "results", "embryo_ilp")


@dataclass
class W:
    s_slot: int = 3        # min #runs supporting a cluster for it to seed a slot
    reach: float = 0.6     # domain: parts within reach * cluster radius of the cluster
    f0: float = 0.25       # foreground evidence threshold
    eta: float = 0.3       # cost per px per extra overlap layer
    lam: float = 300.0     # cost per cell (px)
    beta: float = 1.0      # cost per px of unsupported cell edge
    gamma: float = 0.5     # cost per px of a part rarely in the same instance as the slot's core part
    a_lo: float = 3000.0   # half-res px (12k full-res)
    a_hi: float = 17500.0  # (70k full-res)
    time_limit: float = 60.0


def segment_parts(im, p, q):
    a, b = im.rep_pt[p], im.rep_pt[q]
    n = int(np.ceil(np.linalg.norm(b - a))) + 1
    t = np.linspace(0, 1, n)[:, None]
    yx = np.round(a + t * (b - a)).astype(int)
    return set(im.parts[yx[:, 0], yx[:, 1]].tolist())


def build_and_solve(im, w):
    P = im.parts.ravel()
    slots = []
    for k, rep in enumerate(im.reps):
        if im.support[k] < w.s_slot:
            continue
        inside = np.bincount(P[rep], minlength=im.n_parts + 1)[1:]
        frac = inside / im.area[1:]
        if not (frac > 0.5).any():
            continue
        core = int(np.argmax(inside * (frac > 0.5))) + 1
        r = np.sqrt(rep.sum() / np.pi)
        dist = ndimage.distance_transform_edt(~rep.reshape(im.shape))
        pts = im.rep_pt[1:].astype(int)
        dom = [p for p in range(1, im.n_parts + 1) if dist[pts[p - 1, 0], pts[p - 1, 1]] <= w.reach * r]
        slots.append(dict(cl=k, core=core, dom=dom))
    m = cp_model.CpModel()
    S = 10  # px -> integer coefficient scale
    u = [m.NewBoolVar(f"u{k}") for k in range(len(slots))]
    z = [{p: m.NewBoolVar(f"z{p}_{k}") for p in s["dom"]} for k, s in enumerate(slots)]
    obj = []
    n_conv = 0
    for k, s in enumerate(slots):
        zk = z[k]
        for p in s["dom"]:
            m.AddImplication(zk[p], u[k])
        m.Add(zk[s["core"]] == u[k])
        dom = set(s["dom"])
        for i, p in enumerate(s["dom"]):
            for q in s["dom"][i + 1:]:
                cross = segment_parts(im, p, q) - {p, q}
                if 0 in cross or not cross <= dom:
                    m.AddBoolOr([zk[p].Not(), zk[q].Not()])
                else:
                    for r_ in cross:
                        m.AddBoolOr([zk[p].Not(), zk[q].Not(), zk[r_]])
                n_conv += 1
        area = sum(int(im.area[p]) * zk[p] for p in s["dom"])
        m.Add(area >= int(w.a_lo) * u[k])
        m.Add(area <= int(w.a_hi))
        obj.append(-int(S * w.lam) * u[k])
        for p in s["dom"]:
            c = int(round(S * w.gamma * im.area[p] * (1 - im.co[p, s["core"]])))
            if c and p != s["core"]:
                obj.append(-c * zk[p])
        for p in s["dom"]:
            for q in np.nonzero(im.border[p] > 0)[0]:
                c = int(round(S * w.beta * im.border[p, q] * (1 - im.cut[p, q])))
                if c == 0:
                    continue
                if q in dom:
                    if q < p:
                        continue
                    e = m.NewBoolVar("")
                    m.Add(e >= zk[p] - zk[q])
                    m.Add(e >= zk[q] - zk[p])
                    obj.append(-c * e)
                else:
                    obj.append(-c * zk[p])
    for p in range(1, im.n_parts + 1):
        zs = [z[k][p] for k in range(len(slots)) if p in z[k]]
        if not zs:
            continue
        cov = m.NewBoolVar(f"cov{p}")
        m.Add(cov <= sum(zs))
        obj.append(int(round(S * im.area[p] * (im.fg[p] - w.f0))) * cov)
        if len(zs) > 1:
            ex = m.NewIntVar(0, len(zs), f"ex{p}")
            m.Add(ex >= sum(zs) - 1)
            obj.append(-int(round(S * w.eta * im.area[p])) * ex)
    m.Maximize(sum(obj))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = w.time_limit
    solver.parameters.num_workers = 8
    t0 = time.time()
    st = solver.Solve(m)
    cells = []
    for k, s in enumerate(slots):
        if solver.Value(u[k]):
            cells.append(frozenset(p for p in s["dom"] if solver.Value(z[k][p])))
    info = dict(status=solver.StatusName(st), seconds=round(time.time() - t0, 1), n_slots=len(slots),
                n_vars=sum(len(d) for d in z), n_convexity_pairs=n_conv, objective=solver.ObjectiveValue() / S)
    return cells, info


def full_res(im, s):
    return np.kron(im.mask(s), np.ones((pt.DS, pt.DS), bool))


def match(gt, pred, thr=0.5):
    iou = np.zeros((len(gt), len(pred)))
    for i, g in enumerate(gt):
        for j, p in enumerate(pred):
            iou[i, j] = (g & p).sum() / max((g | p).sum(), 1)
    tp = 0
    if len(gt) and len(pred):
        r, c = linear_sum_assignment(-iou)
        tp = int((iou[r, c] >= thr).sum())
    best = iou.max(1) if len(pred) else np.zeros(len(gt))
    return dict(n_gt=len(gt), n_pred=len(pred), tp=tp, f1=2 * tp / max(len(gt) + len(pred), 1),
                mean_best_iou=float(best.mean()), best_iou=np.round(best, 3).tolist())


def oracle(im, gt):
    """Ceiling: per GT cell, IoU of the union of parts lying > 50% inside it."""
    out = []
    for g in gt:
        gh = g[::pt.DS, ::pt.DS]
        frac = np.bincount(im.parts[gh], minlength=im.n_parts + 1) / np.maximum(im.area, 1)
        m = full_res(im, set(np.nonzero(frac[1:] > 0.5)[0] + 1))
        out.append(round(float((m & g).sum() / (m | g).sum()), 3))
    return out


def outline(ax, m, color, lw=1.3, ls="-"):
    for c in measure.find_contours(m.astype(float), 0.5):
        ax.plot(c[:, 1], c[:, 0], color=color, lw=lw, ls=ls)


def main():
    names = [a for a in sys.argv[1:] if "=" not in a]
    w = W(**{k: float(v) for k, v in (a.split("=") for a in sys.argv[1:] if "=" in a)})
    rows, results = [], {}
    for s in load_embryos():
        if names and s["name"] not in names:
            continue
        t0 = time.time()
        im = pt.load_image(s["name"])
        t_parts = time.time() - t0
        cells, info = build_and_solve(im, w)
        pred = [full_res(im, c) for c in cells]
        r = match(s["gt_masks"], pred)
        r.update(info, n_parts=im.n_parts, parts_seconds=round(t_parts, 1), oracle=oracle(im, s["gt_masks"]))
        results[s["name"]] = r
        print(f"{s['name']}: parts {im.n_parts}, slots {info['n_slots']}, {info['status']} {info['seconds']}s | "
              f"cells {len(cells)} F1 {r['f1']:.2f} best IoU {r['best_iou']} (ceiling {r['oracle']})", flush=True)
        rows.append((s, im, cells, pred, r))
    json.dump(dict(weights=asdict(w), results=results), open(os.path.join(OUT, "ilp_results.json"), "w"), indent=1)

    fig, axes = plt.subplots(len(rows), 4, figsize=(16, 4 * len(rows)))
    axes = np.atleast_2d(axes)
    rng = np.random.default_rng(1)
    for i, (s, im, cells, pred, r) in enumerate(rows):
        ys, xs = np.nonzero(np.any(s["gt_masks"], 0))
        y0, y1, x0, x1 = max(ys.min() - 40, 0), ys.max() + 40, max(xs.min() - 40, 0), xs.max() + 40
        for ax in axes[i]:
            ax.imshow(s["img"], cmap="gray")
            ax.set_xlim(x0, x1), ax.set_ylim(y1, y0), ax.set_xticks([]), ax.set_yticks([])
        lut = rng.random((im.n_parts + 1, 3))
        lut[0] = 0
        pr = np.kron(im.parts, np.ones((pt.DS, pt.DS), int))
        axes[i, 1].imshow(np.dstack([lut[pr], (pr > 0) * 0.45]))
        axes[i, 1].set_title(f"{im.n_parts} parts (fg evidence ≥ .25 shown)", fontsize=9)
        for j, m_ in enumerate(pred):
            outline(axes[i, 2], m_, plt.get_cmap("tab10")(j % 10))
        axes[i, 2].set_title(f"ILP: {len(pred)} cells, F1 {r['f1']:.2f}\nbest IoU {r['best_iou']}", fontsize=9)
        for j, g in enumerate(s["gt_masks"]):
            outline(axes[i, 3], g, plt.get_cmap("tab10")(j % 10))
        axes[i, 3].set_title(f"GT ({len(s['gt_masks'])})  parts ceiling {r['oracle']}", fontsize=9)
        axes[i, 0].set_ylabel(s["name"])
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "ilp_mosaic.png"), dpi=70)
    print("wrote", os.path.join(OUT, "ilp_mosaic.png"))


if __name__ == "__main__":
    main()
