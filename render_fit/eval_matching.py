"""Recompute GT-matching metrics (F1@0.5, mean best IoU) from saved fits, for both init modes, and write
results/render_fit_compare.md.  Runs on CPU.

    ~/.pyenv/versions/myenv/bin/python render_fit/eval_matching.py
"""
import json
import os
import sys

import jax

jax.config.update("jax_platform_name", "cpu")
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fit import ROOT, load_embryos, cpsam_init, match, poly_mask, CPSAM_MIN_AREA  # noqa: E402
from shape import contour, polygon_to_params  # noqa: E402


def masks_from(params_loc, params_raw, idx, offset, shape):
    return [poly_mask(contour(params_loc[i], params_raw[i], 400) + offset, shape) for i in idx]


def main():
    rows = []
    for s in load_embryos():
        shp = s["img"].shape
        n_gt_cells = sum(l == "cell" for l in s["labels"])
        row = dict(name=s["name"], n_gt=len(s["gt_masks"]))
        # Cellpose-SAM raw
        c = cpsam_init(s)
        lab = c["cp_label"]
        row["cpsam_raw"], _ = match(s["gt_masks"], [lab == i for i in np.unique(lab)[1:]])
        # GT-polygon star fit (the GT-init starting point)
        star = [polygon_to_params(p) for p in s["gt_polys"]]
        row["gt_init"], _ = match(s["gt_masks"], [poly_mask(contour(l, r, 400), shp) for l, r in star])
        for tag, d, idx in (("gt_fit", "render_fit", range(n_gt_cells)),
                            ("cpsam_fit", "render_fit_cpsam", None)):
            f = os.path.join(ROOT, "results", d, f"{s['name']}_params.npz")
            if not os.path.exists(f):
                continue
            z = np.load(f)
            ii = range(int(z["n_real"])) if idx is None else idx
            off = z["crop"][:2]
            row[tag], _ = match(s["gt_masks"], masks_from(z["final_loc"], z["final_raw"], ii, off, shp))
            if tag == "cpsam_fit":     # star fit to the Cellpose masks (cpsam starting point)
                row["cpsam_init"], _ = match(s["gt_masks"], masks_from(z["baseline_loc"], z["baseline_raw"],
                                                                       ii, off, shp))
        rows.append(row)

    cols = [("gt_init", "GT polygons → star spline"), ("gt_fit", "fit from GT init"),
            ("cpsam_raw", "Cellpose-SAM (raw masks)"), ("cpsam_init", "Cellpose-SAM → star spline"),
            ("cpsam_fit", "fit from Cellpose-SAM init")]
    lines = ["| image | #GT | " + " | ".join(c[1] for c in cols) + " |", "|---|---|" + "---|" * len(cols)]
    tot = {k: [0, 0, 0, []] for k, _ in cols}
    for r in rows:
        cells = []
        for k, _ in cols:
            if k in r:
                m = r[k]
                cells.append(f"F1 {m['f1']:.2f} / IoU {m['mean_iou']:.2f}")
                tot[k][0] += m["tp"]; tot[k][1] += m["n_gt"]; tot[k][2] += m["n_pred"]; tot[k][3].append(m["mean_iou"])
            else:
                cells.append("—")
        lines.append(f"| {r['name']} | {r['n_gt']} | " + " | ".join(cells) + " |")
    agg = []
    for k, _ in cols:
        tp, ng, npd, ious = tot[k]
        agg.append(f"**F1 {2 * tp / max(ng + npd, 1):.2f} / IoU {np.mean(ious) if ious else 0:.2f}**")
    lines.append("| **all** | | " + " | ".join(agg) + " |")
    md = ("F1 = matched cells with IoU ≥ 0.5 (Hungarian), pooled over images in the last row; IoU = mean over GT "
          f"cells of the best IoU with any predicted cell. Cellpose-SAM detections < {CPSAM_MIN_AREA} px dropped.\n\n"
          + "\n".join(lines) + "\n")
    out = os.path.join(ROOT, "results", "render_fit_compare.md")
    open(out, "w").write(md)
    json.dump(rows, open(out[:-3] + ".json", "w"), indent=1)
    print(md)


if __name__ == "__main__":
    main()
