"""Run one Cellpose-family model on all datasets and cache label maps to results/preds/<tag>/<dataset>/<name>.tif.

Cellpose 3 (in .venv):          .venv/bin/python -I scripts/predict.py cp3
Cellpose-SAM (in .venv-cp4):    .venv-cp4/bin/python -I scripts/predict.py cpsam --diam oracle
MicroAtlas (in .venv-cp4):      .venv-cp4/bin/python -I scripts/predict.py microatlas --diam none

--diam oracle passes the GT median cell diameter (Cellpose rescales so cells are ~30 px);
--diam none runs at native resolution (only meaningful for the Cellpose 4 models).
"""
import argparse
import os
import sys
import time

import numpy as np
import tifffile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from datasets import DATASETS, PREDS, ROOT, gt_instance_masks, median_diameter  # noqa: E402

from cellpose import models  # noqa: E402

WEIGHTS = {"cpsam": "cpsam", "microatlas": os.path.join(ROOT, "models", "microatlas", "microatlas")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=["cp3", "cpsam", "microatlas"])
    ap.add_argument("--diam", choices=["oracle", "none"], default="oracle")
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    args = ap.parse_args()
    tag = args.model if args.model == "cp3" else f"{args.model}_{args.diam}"

    for key in args.datasets:
        _, loader, cp3_type = DATASETS[key]
        if args.model == "cp3":
            model = models.CellposeModel(gpu=True, model_type=cp3_type)
        else:
            model = models.CellposeModel(gpu=True, pretrained_model=WEIGHTS[args.model])
        out = os.path.join(PREDS, tag, key)
        os.makedirs(out, exist_ok=True)
        t0 = time.time()
        for s in loader():
            diam = median_diameter(gt_instance_masks(s)) if args.diam == "oracle" else None
            kw = dict(channels=[0, 0]) if args.model == "cp3" else {}
            pred = model.eval(s["img"], diameter=diam, **kw)[0]
            tifffile.imwrite(os.path.join(out, s["name"] + ".tif"), pred.astype(np.uint32), compression="zlib")
            print(f"[{tag}/{key}] {s['name']}: {int(pred.max())} cells", flush=True)
        print(f"[{tag}/{key}] done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
