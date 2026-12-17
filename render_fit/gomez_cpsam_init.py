"""Cellpose-SAM init for one Gomez et al. embryo frame (run in the Cellpose env, see README).

Usage: python -I render_fit/gomez_cpsam_init.py LS1045-4 95
Writes data/gomez/<embryo>_RUN<frame>_cpsam.tif (native 500x500 resolution, diameter=None), which
render_fit/gomez_track.py reads as its frame-0 initialisation. Pick a frame inside the t2 phase.
"""
import glob
import os
import sys

import numpy as np
import tifffile
from PIL import Image
from cellpose import models

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GOMEZ = os.path.join(ROOT, "data", "gomez")


def main():
    embryo, run = sys.argv[1], int(sys.argv[2])
    f = glob.glob(os.path.join(GOMEZ, "embryo_dataset", embryo, "**", f"*_RUN{run}.jpeg"), recursive=True)[0]
    img = np.asarray(Image.open(f).convert("L"), np.float32) / 255
    lab = models.CellposeModel(gpu=True, pretrained_model="cpsam").eval(img, diameter=None)[0]
    out = os.path.join(GOMEZ, f"{embryo}_RUN{run}_cpsam.tif")
    tifffile.imwrite(out, lab.astype(np.uint16))
    print(f"{embryo} RUN{run}: {int(lab.max())} cells -> {out}")


if __name__ == "__main__":
    main()
