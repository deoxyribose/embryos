# Data

No data is stored in this repo. Everything below goes under the repo root (paths are what the code expects).

## 1. EmbryoScope sample frames with blastomere polygons → `testImages/`

6 frames (800×800 JPG + LabelMe JSON with `cell` / `fragment` polygons) of one embryo, `WELL06`, as
three near-consecutive pairs: RUN141/142 (2→3 cells), RUN156/157 (3→4), RUN221/222 (7→8).
They are the public sample of **CleavageEmbryo** (Zhang et al., *Bioinformatics* 2024/25), MIT licence:
https://github.com/12austincc/Cleavage-StageEmbryoSegmentation

```bash
git clone --depth 1 https://github.com/12austincc/Cleavage-StageEmbryoSegmentation /tmp/cleavage
cp -r /tmp/cleavage/testImages ./testImages
```

The full set (1,548 frames, same format) is not public: ask the authors.

## 2. Gomez et al. 2022 human embryo time-lapse → `data/gomez/`

704 EmbryoScope videos (500×500, Hoffman contrast, 7 focal planes), with per-embryo phase / division
timings (tPB2 … t2, t3, … t8, t9+, tM, tB …) but no masks. Zenodo record 7912264, CC BY-NC-SA 4.0:
https://zenodo.org/records/7912264 (paper: https://arxiv.org/abs/2203.00531).

Annotations (small):
```bash
mkdir -p data/gomez && cd data/gomez
Z=https://zenodo.org/api/records/7912264/files
curl -L -o a.tar.gz $Z/embryo_dataset_annotations.tar.gz/content   && tar xzf a.tar.gz   # <embryo>_phases.csv
curl -L -o t.tar.gz $Z/embryo_dataset_time_elapsed.tar.gz/content  && tar xzf t.tar.gz   # frame -> hours
curl -L -o grades.csv $Z/embryo_dataset_grades.csv/content
```
Each `_phases.csv` row is `phase,first_frame,last_frame`; frame index = the `RUN<n>` number in the file names.

Images: the central focal plane is `embryo_dataset.tar.gz` (12.2 GB; other planes are `embryo_dataset_F±15/30/45`).
If disk is short, stream it and keep only the first few embryos (stop the download once you have enough;
the embryo being written when you stop is incomplete, so check frame counts against the time_elapsed csv):
```bash
cd data/gomez
curl -sL $Z/embryo_dataset.tar.gz/content | tar xz &
# watch: ls embryo_dataset | wc -l   ... then: kill %1
```
Some embryos have their frames in a nested `F0/` subfolder; the code searches recursively.
Used so far: `LS1045-4` (complete, clean t2…t8: t2 89–138, t3 139–176, t4 177–183, t5 184–195,
t6 196–251, t7 252–257, t8 258–271). Also complete in the first chunk: KD774-4, RI382-2, SK308-7.

## 3. Cellpose-SAM (cpsam) weights

Downloaded automatically by cellpose 4 on first use (`pretrained_model="cpsam"`).

## Other candidates (not downloaded)

- NYU Mouse Embryo Tracking Database (Cicconet et al. 2014): 100 Hoffman-contrast mouse embryos, 1–8 cells,
  per-frame circle tracks + lineage. Site down; archived at
  https://web.archive.org/web/20241228014457/http://celltracking.bio.nyu.edu/ (113 MB counting zip retrievable;
  3.6 GB main zip not confirmed).
- Amodal blastomere masks on EmbryoScope (Leahy et al. 2020, https://arxiv.org/abs/2006.00067; Jang et al.):
  internal, request from authors.
