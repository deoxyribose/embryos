"""TTA Cellpose-SAM runs -> deduplicated candidate clusters -> atomic parts with evidence. No hypotheses:
the ILP (ilp.py) decides how parts combine into cells.

Works at half resolution (DS=2). Per image:
  1. instances: every label of every TTA run with area in [A_MIN, A_MAX].
  2. clusters: greedy grouping at IoU >= IOU_DUP; representative = pixel-wise majority; support = #runs.
  3. parts: pixels grouped by the exact set of (support >= MIN_SUPPORT) clusters covering them; connected
     components; parts < PART_MIN px merged into the neighbour with the longest shared border.
  4. evidence, from each run's label map restricted to parts (majority label per part):
       fg[p]     fraction of runs that put part p inside some instance
       cut[p,q]  fraction of runs that put adjacent parts p, q in different labels (an outline between them)
       border[p,q] shared border length (px)
"""
import os

import numpy as np
from scipy import ndimage, sparse
from skimage import measure

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TTA = os.path.join(ROOT, "results", "embryo_ilp", "tta")

DS = 2
A_MIN, A_MAX = 4000 // DS ** 2, 90000 // DS ** 2
IOU_DUP = 0.85
MIN_SUPPORT = 2
PART_MIN = 120


def instances(lab):
    """Sparse (n_inst, H*W) indicator matrix of all instances (area-filtered) and each instance's run."""
    rows, cols, run_of = [], [], []
    for r, l in enumerate(lab):
        flat = l.ravel()
        area = np.bincount(flat)
        for j in np.nonzero((area >= A_MIN) & (area <= A_MAX))[0]:
            if j == 0:
                continue
            pix = np.nonzero(flat == j)[0]
            rows.append(np.full(len(pix), len(run_of)))
            cols.append(pix)
            run_of.append(r)
    M = sparse.csr_matrix((np.ones(sum(map(len, cols)), np.float32), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(len(run_of), lab[0].size))
    return M, np.array(run_of)


def cluster(M, run_of):
    area = np.asarray(M.sum(1)).ravel()
    inter = (M @ M.T).toarray()
    near = inter / (area[:, None] + area[None] - inter) >= IOU_DUP
    free = np.ones(len(area), bool)
    reps, members = [], []
    while free.any():
        deg = (near[:, free].sum(1)) * free
        i = int(np.argmax(deg))
        mem = np.nonzero(near[i] & free)[0]
        free[mem] = False
        reps.append(np.asarray(M[mem].sum(0)).ravel() >= len(mem) / 2)
        members.append(mem)
    support = np.array([len(set(run_of[m])) for m in members])
    order = np.argsort(-support)
    return np.array(reps)[order], [members[i] for i in order], support[order]


def make_parts(reps, shape, rng=np.random.default_rng(0)):
    """Label image of parts (0 = background). Signature = random 64-bit hash of the covering cluster set."""
    keys = rng.integers(1, 2 ** 62, size=len(reps), dtype=np.uint64)
    h = np.zeros(reps.shape[1], np.uint64)
    for k, r in zip(keys, reps):
        h[r] += k
    _, inv = np.unique(h, return_inverse=True)
    sig = inv.reshape(shape) + 1
    sig[h.reshape(shape) == 0] = 0
    parts = measure.label(sig, background=0, connectivity=1)
    while True:
        areas = np.bincount(parts.ravel())
        small = [p for p in np.argsort(areas) if p > 0 and 0 < areas[p] < PART_MIN]
        if not small:
            break
        m = parts == small[0]
        nb = parts[ndimage.binary_dilation(m) & ~m]
        nb = nb[nb > 0]
        parts[m] = np.bincount(nb).argmax() if len(nb) else 0
    _, parts = np.unique(parts, return_inverse=True)
    return parts.reshape(shape)


def borders(parts):
    """Shared 4-connected border length between labels (incl. 0 = background)."""
    n = int(parts.max()) + 1
    b = np.zeros((n, n))
    for x, y in ((parts[1:], parts[:-1]), (parts[:, 1:], parts[:, :-1])):
        d = x != y
        np.add.at(b, (x[d], y[d]), 1)
    return b + b.T


class Image:
    def __init__(self, labels):
        lab = labels[:, ::DS, ::DS]
        self.n_runs, self.shape = len(lab), lab.shape[1:]
        M, run_of = instances(lab)
        self.reps, self.members, self.support = cluster(M, run_of)
        self.parts = make_parts(self.reps[self.support >= MIN_SUPPORT], self.shape)
        n = self.n_parts = int(self.parts.max())
        P = self.parts.ravel()
        self.area = np.bincount(P, minlength=n + 1).astype(float)
        self.border = borders(self.parts)
        # majority run label per part (instances outside the area range count as background)
        filt = np.zeros(lab.shape, np.int32)
        for i in range(M.shape[0]):
            filt[run_of[i]].ravel()[M.indices[M.indptr[i]:M.indptr[i + 1]]] = 1 + i  # global instance id
        maj = np.zeros((self.n_runs, n + 1), np.int64)
        for r in range(self.n_runs):
            f = filt[r].ravel().astype(np.int64)
            key = P.astype(np.int64) * (M.shape[0] + 2) + f
            u, c = np.unique(key, return_counts=True)
            pp, ll = u // (M.shape[0] + 2), u % (M.shape[0] + 2)
            best = np.zeros(n + 1, np.int64)
            bestc = np.zeros(n + 1, np.int64)
            for p_, l_, c_ in zip(pp, ll, c):
                if c_ > bestc[p_]:
                    bestc[p_], best[p_] = c_, l_
            maj[r] = best
        maj[:, 0] = 0
        self.maj = maj
        self.fg = (maj > 0).mean(0)
        # co[p, q]: fraction of runs putting p and q in the same instance
        same = (maj[:, :, None] == maj[:, None, :]) & (maj[:, :, None] > 0)
        self.co = same.mean(0)
        self.cut = np.zeros((n + 1, n + 1))
        ii, jj = np.nonzero(self.border > 0)
        self.cut[ii, jj] = (maj[:, ii] != maj[:, jj]).mean(0)
        # interior representative point per part (max of distance transform)
        self.rep_pt = np.zeros((n + 1, 2))
        for p, sl in enumerate(ndimage.find_objects(self.parts), start=1):
            m = self.parts[sl] == p
            dt = ndimage.distance_transform_edt(np.pad(m, 1))[1:-1, 1:-1]
            y, x = np.unravel_index(np.argmax(dt), m.shape)
            self.rep_pt[p] = (sl[0].start + y, sl[1].start + x)

    def mask(self, s):
        return np.isin(self.parts, list(s))


def load_image(name):
    return Image(np.load(os.path.join(TTA, name + ".npz"))["labels"])
