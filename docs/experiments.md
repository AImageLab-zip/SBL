# Further experiments

Paths as in the README (`data/features`, `data/manifests`, trained models in `runs/par`).

## Table A1 and number of anchors

`scripts/run_par.sh` already trains the models of Table A1 (variants of SBL and AllLabels, competitors without the AI
reader or with SBL's final estimation, CROWDLAB, HierEM). The number of anchors needs its own runs:

```bash
bash scripts/run_par_anchors.sh data/features data/manifests
python -m sbl.evaluate configs/par/table_a1.yaml --slides data/manifests/slides.csv
python -m sbl.evaluate configs/par/anchors.yaml --slides data/manifests/slides.csv
```

## Semi-synthetic benchmark

Simulated readers with a known convention on the case scores of SBL-Full (seed 7); no images, CPU only.

```bash
python -m sbl.benchmark shift --run runs/par/sbl_full_s7 --slides data/manifests/slides.csv \
    --centres r1 r2 vir --draws 40 --out results/benchmark
python -m sbl.benchmark misspec --run runs/par/sbl_full_s7 --slides data/manifests/slides.csv \
    --centres r1 r2 vir --draws 20 --out results/benchmark_misspec
```

## A new reader

Grade every PAR slide with [PathOS](https://doi.org/10.5281/zenodo.24261386) on its Hamamatsu scan (NDPI level 1,
5-seed "nogate" ensemble) and save `slide_id,grade` (PathOS's own prediction file, with `pred`, also works). Then

```bash
python -m sbl.new_reader --runs runs/par/sbl_full_s7 runs/par/sbl_full_s8 runs/par/sbl_full_s9 \
    --slides data/manifests/slides.csv --grades pathos_par.csv --out results/new_reader
```

## Reader tendency

PBGG (Tolkach et al., 2023): slides on Zenodo (records 8102833 and 8102929); the grade sheets are shared by the authors
on request (academic use) and are not distributed here.

```bash
bash datasets/pbgg/download.sh data/pbgg
python datasets/pbgg/convert.py data/pbgg/PBGG-1 data/pbgg/tif --prefix P1_
python datasets/pbgg/convert.py data/pbgg/PBGG-2 data/pbgg/tif --prefix P2_
python datasets/par/extract_features.py --slides-dir data/pbgg/tif --pattern 'P*.tif' --patch-size 583 \
    --white-threshold 220 --weights uni2-h/pytorch_model.bin --output-dir data/features/pbgg
python datasets/pbgg/parse_grades.py --set1 <PBGG-1 sheet>.xlsx --set2 <PBGG-2 sheet>.xlsx --out data/pbgg/grades.csv
python -m sbl.reader_tendency --runs runs/par/sbl_full_s7 runs/par/sbl_full_s8 runs/par/sbl_full_s9 \
    --slides data/manifests/slides.csv --humans r1 r2 r3 --ai vir ai \
    --external-features data/features/pbgg --external-grades data/pbgg/grades.csv --out results/reader_tendency
```

In the paper PBGG is scored with the models trained on the private cohort, which are not distributed.

## Training details

Adam (learning rate 5e-4, weight decay 1e-4; offsets 1e-2), dropout 0.5, batches of 32 biopsies of at most 512
patches. Phase 1 uses the step budget of a 30-epoch run on the anchors (105 epochs for 34 anchors) with early
stopping on validation; everything else runs 30 epochs, or 30 FedAvg rounds of one local epoch, and keeps the last
model. Competitors are trained under the same conditions. Intervals: 1,000 paired patient-bootstrap resamples;
equivalence = interval of the difference within ±0.05 QWK or ±0.10 MAE. `SMOKE=1 bash scripts/run_par.sh ...` runs
one fold with one epoch to check the pipeline.

## Using your own data

1. One `npz` per biopsy with an array `features` (patches × dim).
2. Manifests with `bag_id`, `patient_id` and one `label_<reader>` column per reader (0 = benign, 1-5 = ISUP grade group,
   -1 = not graded), in the layout written by `datasets/par/build_study.py`, plus a `slides.csv` for the evaluation.
3. Anchors: an equal share of each centre's training biopsies, uniform over the grades (`anchor_panels` in
   `datasets/par/build_study.py`), graded by every centre.
