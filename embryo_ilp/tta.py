"""Elicit many partial segmentations of the embryo images from Cellpose-SAM under test-time augmentation.

Grid: photometric transform x Cellpose diameter (rescale) x dihedral flip x cellprob threshold.
Usage: .venv-cp4/bin/python -I embryo_ilp/tta.py [--names RUN141 ...]
Writes results/embryo_ilp/tta/<name>.npz with labels (n_runs, H, W) uint8 and run descriptors.
"""
import argparse
import itertools
import os
import sys
import time

import numpy as np
from scipy import ndimage
from skimage import exposure

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from datasets import load_embryos  # noqa: E402

OUT = os.path.join(ROOT, "results", "embryo_ilp", "tta")
DIAMS = (30, 45, 60, 90, 120)     # Cellpose rescales by 30/diam; cells are ~170-250 px at native res
FLIPS = (0, 5)                    # identity, rot90+transpose
CELLPROBS = (0.0, -2.0)


def _g(x, s):
    return ndimage.gaussian_filter(x, s)


def photometric(img):
    """img in [0,1]. Returns {name: transformed image}. Cellpose percentile-normalises each input itself."""
    lo = _g(img, 20)
    hp = img - lo
    dog = _g(img, 1) - _g(img, 6)
    med = np.median(img)
    return {
        "raw": img,
        "gamma0.5": img ** 0.5,
        "gamma2": img ** 2,
        "clahe": exposure.equalize_adapthist(img, clip_limit=0.02),
        "invert": 1 - img,
        "highpass": hp,
        "lcn": hp / np.sqrt(_g(hp ** 2, 20) + 1e-4),
        "dog": dog,
        "neg_dog": -dog,
        "smooth": _g(img, 3),
        "median7": ndimage.median_filter(img, 7),
        "sigmoid": 1 / (1 + np.exp(-12 * (img - med))),
    }


def dihedral(a, k):
    a = np.rot90(a, k % 4)
    return a.T if k >= 4 else a


def inv_dihedral(a, k):
    if k >= 4:
        a = a.T
    return np.rot90(a, -(k % 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="*")
    args = ap.parse_args()
    from cellpose import models
    os.makedirs(OUT, exist_ok=True)
    model = models.CellposeModel(gpu=True, pretrained_model="cpsam")
    for s in load_embryos():
        if args.names and s["name"] not in args.names:
            continue
        out = os.path.join(OUT, s["name"] + ".npz")
        if os.path.exists(out):
            continue
        t0 = time.time()
        img = s["img"] / 255.0
        labels, runs = [], []
        for (pname, pim), diam, cp in itertools.product(photometric(img).items(), DIAMS, CELLPROBS):
            ims = [np.ascontiguousarray(dihedral(pim, k)).astype(np.float32) for k in FLIPS]
            preds = model.eval(ims, diameter=diam, cellprob_threshold=cp, batch_size=8)[0]
            for k, p in zip(FLIPS, preds):
                labels.append(np.ascontiguousarray(inv_dihedral(p, k)).astype(np.uint8))
                runs.append((pname, diam, k, cp))
        np.savez_compressed(out, labels=np.stack(labels), runs=np.array(runs, dtype=object).astype(str))
        print(f"{s['name']}: {len(labels)} runs, {np.mean([l.max() for l in labels]):.1f} cells/run, "
              f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
