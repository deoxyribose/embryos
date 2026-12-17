"""How well do the TTA Cellpose-SAM partial segmentations cover the GT cells?

Per run: F1@0.5 and per-GT best IoU. Pool: per GT cell the best IoU over all candidates of all runs.
Greedy selection of augmentation configs (shared across images) maximising the summed per-GT best IoU
of the union of their candidates.
Usage: .venv-cp4/bin/python -I embryo_ilp/coverage.py
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from skimage import measure  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from datasets import load_embryos, match  # noqa: E402

TTA = os.path.join(ROOT, "results", "embryo_ilp", "tta")
OUT = os.path.join(ROOT, "results", "embryo_ilp")


def load(name):
    z = np.load(os.path.join(TTA, name + ".npz"))
    return z["labels"], [tuple(str(x) for x in r) for r in z["runs"]]


def gt_iou(labels, gt_masks):
    """iou[r][g, j] = IoU of GT cell g with label j+1 of run r."""
    out = []
    areas_g = [g.sum() for g in gt_masks]
    for lab in labels:
        n = int(lab.max())
        pa = np.bincount(lab.ravel(), minlength=n + 1)[1:]
        m = np.zeros((len(gt_masks), n))
        for i, g in enumerate(gt_masks):
            inter = np.bincount(lab[g], minlength=n + 1)[1:]
            m[i] = inter / np.maximum(areas_g[i] + pa - inter, 1)
        out.append(m)
    return out


def best_per_gt(ious, runs_sel, n_gt):
    b = np.zeros(n_gt)
    for r in runs_sel:
        if ious[r].size:
            b = np.maximum(b, ious[r].max(1))
    return b


def outlines(ax, lab, cmap="tab10", lw=1.2):
    for j in range(1, int(lab.max()) + 1):
        for c in measure.find_contours((lab == j).astype(float), 0.5):
            ax.plot(c[:, 1], c[:, 0], color=plt.get_cmap(cmap)(j % 10), lw=lw)


def main():
    samples = [s for s in load_embryos() if os.path.exists(os.path.join(TTA, s["name"] + ".npz"))]
    data = {}
    for s in samples:
        labels, runs = load(s["name"])
        data[s["name"]] = (labels, runs, gt_iou(labels, s["gt_masks"]))
    runs = data[samples[0]["name"]][1]
    n_runs = len(runs)

    # per-run and per-transform scores
    per_run = np.zeros((n_runs, len(samples)))  # F1
    for k, s in enumerate(samples):
        labels, _, _ = data[s["name"]]
        per_run[:, k] = [match(s["gt_masks"], lab)["f1"] for lab in labels]
    lines = ["| config | " + " | ".join(s["name"] for s in samples) + " | mean F1 |", "|---" * (len(samples) + 2) + "|"]
    for r in np.argsort(-per_run.mean(1))[:10]:
        lines.append(f"| {runs[r]} | " + " | ".join(f"{v:.2f}" for v in per_run[r]) + f" | {per_run[r].mean():.2f} |")
    print("\n".join(lines))

    # greedy augmentation-set selection: maximise sum over all GT cells of best IoU in the union
    def score(sel):
        return sum(best_per_gt(data[s["name"]][2], sel, len(s["gt_masks"])).sum() for s in samples)

    sel, hist = [], []
    for _ in range(12):
        gains = [score(sel + [r]) if r not in sel else -1 for r in range(n_runs)]
        r = int(np.argmax(gains))
        sel.append(r)
        hist.append(gains[r])
        print(f"+ {runs[r]}  sum best IoU {gains[r]:.3f}")
    n_cells = sum(len(s["gt_masks"]) for s in samples)
    pool = {s["name"]: best_per_gt(data[s["name"]][2], range(n_runs), len(s["gt_masks"])) for s in samples}
    pool8 = {s["name"]: best_per_gt(data[s["name"]][2], sel[:8], len(s["gt_masks"])) for s in samples}
    print(f"\nall {n_runs} runs pooled: per-GT best IoU")
    for s in samples:
        print(f"  {s['name']}: all {np.round(pool[s['name']], 2)}  greedy-8 {np.round(pool8[s['name']], 2)}")
    allb = np.concatenate(list(pool.values()))
    print(f"pooled: mean {allb.mean():.3f}, >=0.5: {(allb >= .5).sum()}/{n_cells}, >=0.8: {(allb >= .8).sum()}/{n_cells}")
    json.dump(dict(greedy=[list(runs[r]) for r in sel], greedy_score=hist,
                   pool={k: v.tolist() for k, v in pool.items()}, pool8={k: v.tolist() for k, v in pool8.items()}),
              open(os.path.join(OUT, "coverage.json"), "w"), indent=1)

    # mosaic: rows = images; cols = GT, greedy runs 1..6, best candidate per GT from whole pool
    show = sel[:6]
    fig, axes = plt.subplots(len(samples), len(show) + 2, figsize=(2.6 * (len(show) + 2), 2.6 * len(samples)))
    for k, s in enumerate(samples):
        labels, _, ious = data[s["name"]]
        ys, xs = np.nonzero(np.any(s["gt_masks"], 0))
        y0, y1, x0, x1 = max(ys.min() - 30, 0), ys.max() + 30, max(xs.min() - 30, 0), xs.max() + 30
        for ax in axes[k]:
            ax.imshow(s["img"], cmap="gray")
            ax.set_xticks([]), ax.set_yticks([])
            ax.set_xlim(x0, x1), ax.set_ylim(y1, y0)
        for g in s["gt_masks"]:
            for c in measure.find_contours(g.astype(float), 0.5):
                axes[k, 0].plot(c[:, 1], c[:, 0], "lime", lw=1.2)
        axes[k, 0].set_ylabel(s["name"])
        for j, r in enumerate(show):
            outlines(axes[k, j + 1], labels[r])
            axes[k, j + 1].set_title(f"F1 {per_run[r, k]:.2f}", fontsize=8)
        # best candidate per GT cell over all runs
        for i in range(len(s["gt_masks"])):
            r = int(np.argmax([m[i].max() if m.size else 0 for m in ious]))
            jj = int(np.argmax(ious[r][i]))
            for c in measure.find_contours((labels[r] == jj + 1).astype(float), 0.5):
                axes[k, -1].plot(c[:, 1], c[:, 0], color=plt.get_cmap("tab10")(i), lw=1.2)
        axes[k, -1].set_title("best per GT: " + " ".join(f"{v:.2f}" for v in pool[s["name"]]), fontsize=7)
    axes[0, 0].set_title("GT")
    for j, r in enumerate(show):
        p, d, f, c = runs[r]
        axes[0, j + 1].set_title(f"#{j + 1} {p} d{d} f{f} cp{float(c):g}\nF1 {per_run[r, 0]:.2f}", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "tta_mosaic.png"), dpi=80)
    print("wrote", os.path.join(OUT, "tta_mosaic.png"))


if __name__ == "__main__":
    main()
