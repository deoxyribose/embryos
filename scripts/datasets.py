"""Shared dataset loaders, GT helpers and matching metric (no Cellpose import, so usable from both venvs)."""
import glob
import json
import os

import cv2
import numpy as np
import tifffile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
PREDS = os.path.join(RESULTS, "preds")


# ---------------------------------------------------------------- loaders
# Each loader yields (name, image2d float, list of GT polygons-or-None, list of GT masks, extra polys)

def poly_to_mask(poly, shape):
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(poly, float)).astype(np.int32).reshape(-1, 1, 2)], 1)
    return m.astype(bool)


def load_embryos():
    for f in sorted(glob.glob(os.path.join(ROOT, "testImages", "*.json"))):
        d = json.load(open(f))
        img = cv2.imread(f[:-5] + ".JPG", cv2.IMREAD_GRAYSCALE).astype(np.float32)
        cells = [s["points"] for s in d["shapes"] if s["label"] == "cell"]
        frags = [s["points"] for s in d["shapes"] if s["label"] != "cell"]
        yield dict(name=os.path.basename(f)[-11:-5], img=img, gt_polys=cells,
                   gt_masks=[poly_to_mask(p, img.shape) for p in cells], extra_polys=frags)


def load_bacteria():
    for f in sorted(glob.glob(os.path.join(ROOT, "cell-seg-overlap", "data", "train", "images", "*.tif"))):
        img = tifffile.imread(f).astype(np.float32)
        lab = tifffile.imread(f.replace("/images/", "/masks/"))
        ids = np.unique(lab)[1:]
        yield dict(name=os.path.basename(f)[:9], img=img, gt_label=lab,
                   gt_masks=None, gt_ids=ids, extra_polys=[])


def load_revvity():
    d = json.load(open(os.path.join(ROOT, "Revvity-25", "annotations", "valid.json")))
    by_img = {}
    for a in d["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    for im in d["images"]:
        img = cv2.imread(os.path.join(ROOT, "Revvity-25", "images", im["file_name"]), cv2.IMREAD_GRAYSCALE).astype(np.float32)
        polys = []
        for a in by_img.get(im["id"], []):
            seg = a["segmentation"]
            seg = json.loads(seg) if isinstance(seg, str) else seg
            polys.append([np.asarray(s, float).reshape(-1, 2) for s in seg])
        masks = []
        for parts in polys:
            m = np.zeros(img.shape, bool)
            for p in parts:
                m |= poly_to_mask(p, img.shape)
            masks.append(m)
        yield dict(name=im["file_name"][:-4], img=img, gt_polys=[p for parts in polys for p in parts],
                   gt_masks=masks, extra_polys=[])


DATASETS = {
    # key: (title, loader, Cellpose 3 model to use)
    "embryos": ("Embryos (EmbryoScope, testImages)", load_embryos, "cyto3"),
    "bacteria": ("Overlapping bacteria (cell-seg-overlap, train)", load_bacteria, "bact_phase_cp3"),
    "revvity": ("Revvity-25 (valid, amodal GT)", load_revvity, "cyto3"),
}


# ---------------------------------------------------------------- helpers

def gt_instance_masks(s):
    if s.get("gt_masks") is not None:
        return s["gt_masks"]
    return [s["gt_label"] == i for i in s["gt_ids"]]


def median_diameter(masks):
    areas = np.array([m.sum() for m in masks if m.any()], float)
    return float(np.median(2 * np.sqrt(areas / np.pi)))


def match(gt_masks, pred_lab, thr=0.5):
    """One-to-one matching (Hungarian on IoU) of GT cells to predicted cells; TP = matched pairs with IoU >= thr."""
    from scipy.optimize import linear_sum_assignment
    n_pred = int(pred_lab.max())
    n_gt = len(gt_masks)
    pred_area = np.bincount(pred_lab.ravel(), minlength=n_pred + 1)[1:]
    iou = np.zeros((n_gt, n_pred))
    for i, g in enumerate(gt_masks):
        inter = np.bincount(pred_lab[g], minlength=n_pred + 1)[1:]
        iou[i] = inter / np.maximum(g.sum() + pred_area - inter, 1)
    tp = 0
    if n_gt and n_pred:
        r, c = linear_sum_assignment(-iou)
        tp = int((iou[r, c] >= thr).sum())
    best = iou.max(1) if n_pred else np.zeros(n_gt)
    prec = tp / n_pred if n_pred else 0.0
    rec = tp / n_gt if n_gt else 0.0
    f1 = 2 * tp / (n_gt + n_pred) if (n_gt + n_pred) else 0.0
    return dict(n_gt=n_gt, n_pred=n_pred, tp=tp, precision=prec, recall=rec, f1=f1,
                mean_iou=float(best.mean()) if n_gt else 0.0)
