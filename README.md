# Overlapping blastomeres in EmbryoScope time-lapse: inverse rendering + discrete search

The goal is to segment the individual, **overlapping** cells (blastomeres) of early human embryos in brightfield
(Hoffman-contrast) EmbryoScope images, and to track them through divisions. The masks should be amodal: each
cell's full outline, including the part hidden under another cell. Off-the-shelf segmenters do poorly here.
Cellpose-SAM gets F1 0.0–0.8 per image on our 6 annotated frames, because it only ever draws a modal,
non-overlapping tiling.

Data: see [DATA.md](DATA.md). No data is stored in this repo.

## Approach

**Layered spline renderer** (`render_fit/`, JAX):
- **Shape.** Each cell is a star-shaped closed curve: a periodic Catmull-Rom radius spline with 16 knots around
  a centre. Its SDF comes from a Newton closest-point solve, with an implicit-function-theorem `custom_vjp`
  backward pass, so gradients flow to the knots and the centre.
- **Appearance.** Each cell is a semi-transparent layer with smooth reflectance and opacity fields in local polar
  coordinates. It also has a dark membrane band and a bright halo band just inside the membrane.
- **Compositing.** Layers are composited "over", back-to-front, in a learnable depth order, on top of a smooth
  background, followed by a Gaussian PSF.
- **Shape priors.** A Fourier high-frequency penalty (modes k ≥ 3, so not biased towards round cells), and a
  **convexity** prior on the polar curvature, 1 + 2(r'/r)² − r''/r ≥ 0.
- **Fitting.** Adam with per-group learning rates. A depth-order search tries pairwise swaps of overlapping
  cells.
- **Padding.** Parameters are padded to a fixed number of slots, so the step compiles once per slot count.

**Time-lapse tracking with a discrete division search** (`render_fit/track.py`, `render_fit/gomez_track.py`):
1. **Frame 0.** Start from Cellpose-SAM. The masks are made amodal by fitting an ellipse to the part of each
   outline that does not touch another cell, with a convex-hull fallback (`shape.amodal_polys`). Then run the
   full render fit.
2. **Every later frame.** A short warm-started refit (40 appearance + 120 joint steps).
3. **Division search.** Hypotheses: {no division} ∪ {cell *i* split through its centroid along one of 6 axes,
   with daughter a or b on top}. The daughters are the two halves of the parent, so their areas add up to the
   parent's. They inherit the parent's appearance and depth.
   - All hypotheses are screened in **one vmapped batch at half resolution** with the same 160-step schedule.
   - The best split is accepted if its loss is more than `ACCEPT` = 3% below "no division". The search then
     repeats greedily, which allows several divisions across a long gap.
   - The winner gets a full-resolution refit.
4. **When the search runs.** In `gomez_track.py`, when the refit loss rises more than 10% above its minimum
   since the last count change, or at least every 10 frames.

**Discarded or parked** (`embryo_ilp/`, Cellpose env):
- **Augmentation runs.** Cellpose-SAM with 240 augmentations per image: 12 photometric transforms × 5 scales
  × 2 flips × 2 cellprob thresholds.
- **Parts.** Candidates are deduplicated into clusters. Their overlay cuts the image into atomic parts, each
  with evidence of being foreground and of an outline running between neighbouring parts.
- **CP-SAT ILP.** Merges parts into convex, possibly overlapping cells: part-to-slot assignment, line-segment
  convexity constraints, a soft cost per extra overlap layer.
- **Why parked.** The best union of parts reaches IoU 0.86–0.94 vs GT for most cells, but the ILP objective
  picked badly (F1 0.5–0.7 on 7–8-cell frames, and 0 on RUN142).

## Layout

```
render_fit/shape.py         spline radius, implicit-gradient SDF, polygon->spline fit, amodal init
render_fit/render.py        layered renderer, regulariser (HF + convexity + appearance smoothness)
render_fit/fit.py           single-image fit (GT or Cellpose-SAM init), depth-order search, figures, metrics
render_fit/track.py         slot buckets, batched half-res split screening, division search; the 6 testImages frames
render_fit/gomez_track.py   frame-by-frame tracking of a Gomez embryo; cell count vs annotated phases
render_fit/gomez_cpsam_init.py  Cellpose-SAM init for a Gomez frame (Cellpose env)
render_fit/test_synthetic.py    synthetic 3-ellipse recovery test (shapes + depth order)
render_fit/eval_matching.py     comparison table of the earlier single-image runs
embryo_ilp/                 TTA candidates, coverage mosaic, parts, part-merging ILP (parked)
scripts/datasets.py, predict.py  loaders/metrics; cached Cellpose predictions -> results/preds/
```

## Environments

Two environments are needed, because JAX 0.4.38 needs numpy < 2 and cellpose 4 needs a recent torch:

- `requirements-jax.txt`: everything in `render_fit/` except `gomez_cpsam_init.py`.
- `requirements-cellpose.txt`: `scripts/predict.py`, `embryo_ilp/*`, `render_fit/gomez_cpsam_init.py`.

Below, `$JAX` and `$CP` stand for the Python interpreters of those two envs.

The JAX scripts take the canvas size from the `CANVAS` environment variable. When two JAX jobs share a GPU, set
`XLA_PYTHON_CLIENT_PREALLOCATE=false`. Run one job at a time; two jobs on one GPU slow each other down a lot.

## Running

```bash
# 0. data: see DATA.md (testImages/, data/gomez/)

# 1. tests
CANVAS=480 $JAX render_fit/test_synthetic.py           # expect IoU ~0.9-0.97 and the true depth order

# 2. single-image fits on the 6 annotated frames
$CP -I scripts/predict.py cpsam --diam none --datasets embryos   # -> results/preds/cpsam_none/embryos/*.tif
$JAX render_fit/fit.py --init gt                        # GT init (upper bound on what the renderer can do)

# 3. tracking on the 6 testImages frames (frame 0 from Cellpose-SAM; RUN141 -> RUN142 is one division)
CANVAS=512 $JAX render_fit/track.py RUN141 RUN142

# 4. tracking a Gomez embryo, t2 -> t8, scored by cell count against the annotated phases
$CP -I render_fit/gomez_cpsam_init.py LS1045-4 95
CANVAS=256 $JAX render_fit/gomez_track.py LS1045-4 95 271   # -> results/gomez_track/LS1045-4/{track.json,summary.png}
```

## Status (2026-12-17)

**Results so far:**

| | Result |
|---|---|
| Renderer, from GT shapes (single image) | Fitted cell IoU vs GT 0.90–0.97 on all 6 frames |
| Cellpose-SAM at native resolution | F1 per image 0.80, 0, 0.33, 0.75, 0.31, 0.53 |
| Pool of all 240 augmentation runs | 25/27 GT cells have a candidate at IoU ≥ 0.5, but only 16/27 at ≥ 0.8. The misses are the heavily occluded cells. |
| RUN141, Cellpose-SAM + amodal init + convexity prior | F1 1.00, mIoU 0.883 (0.781 before the convexity prior and the amodal init) |

**Division-search tests on Gomez LS1045-4:**
- Mid-t2 frames: every split rejected (best split 0.7% better than no division).
- RUN150 (t3): one split accepted (3.8%), giving 3 cells; a 4th cell rejected (2.5%).
- Smoke run RUN95–106: 12/12 frames have the correct count.
- The margin is thin, so `ACCEPT` = 3% needs checking.

**Speed** (at 256²; it was much slower before the batching and vectorisation):
- An ordinary frame refit takes about 1 s.
- A 25-hypothesis division search takes about 7 s, plus about 18 s to compile once per slot bucket.

**Not yet run:** the full `gomez_track.py LS1045-4 95 271` and `track.py RUN141 RUN142`.

## Next steps

- **Run the two tracking jobs** above. Check missed or spurious divisions against the annotated phases and tune
  `ACCEPT` / `TRIGGER`.
- **Make the search independent of the cell count.** Split only the cell(s) whose residual inside the outline
  rose most. Restricting each shape's render to its bounding-box window would add a further 3–4×.
- **More embryos.** Run more Gomez embryos (KD774-4, RI382-2, SK308-7 are complete in the first archive chunk)
  and report cell-count accuracy and division-time error.
- **Request data.** Ask the CleavageEmbryo authors for the full 1,548-frame set (and the intermediate time-lapse
  frames of WELL06), so the tracking can be scored on masks, not just counts.
