# SBL: Shared-Biopsy Linking

Code for **Shared-Biopsy Linking: federated prostate biopsy grading on a common scale by modelling centre grading
conventions** (Casari et al., submitted to *Computer Methods and Programs in Biomedicine*).

Pathology centres apply the same ISUP rules but place the prostate grade boundaries differently, so a biopsy can be
GG2 at one centre and GG3 at another. When each centre grades only its own biopsies, as in federated learning, a
centre's convention is confounded with its case mix: a centre that grades higher and a centre whose biopsies are more
severe produce the same training data. Having every centre grade every biopsy removes the ambiguity, but it is costly
and moves the images. **SBL** links the centres through a small panel of **anchors**, biopsies graded by every centre.
It models each centre as a reader with one offset per grade boundary on a common ordinal scale, fits the offsets on
the anchors and keeps them fixed while each centre's own grades train the network. Only model updates and the anchors
leave the centres.

<p align="center"><img src="docs/sbl_schematic.png" width="100%" alt="Shared-Biopsy Linking"></p>

*(a) Each centre contributes a few anchors, which every centre grades (dots); its other biopsies keep only its own
grade and stay at the centre. (b) Phase 1 fits the network, the common cut-points θ and the centre offsets δ_c on the
anchors; in phase 2 the offsets are fixed and only model updates leave the centres; the final estimation re-fits θ,
δ_c and the score scale on the same anchors, with the network frozen. (c) Cut-points of the common scale and of each
centre on the case score s(x) (0-5: benign, GG1-GG5); one biopsy (dashed) is GG3 for A and GG2 on the common scale and
for B and C.*

## Method

- **Case score.** 512 × 512-pixel patches at 0.2626 µm/px (the same tissue area on every scanner), background
  removed → frozen
  [UNI2-h](https://huggingface.co/MahmoodLab/UNI2-h) embeddings → gated-attention MIL → one scalar score `s(x)` per
  biopsy.
- **Readers on a common scale.** A cumulative-link head gives `P(y >= k | x) = sigmoid(s(x) - θ_k - δ_{c,k})`,
  k = 1..5 (benign, GG1-GG5). `δ = 0` is the common-scale head; `δ_c` is the head of centre `c`, one offset per grade
  boundary, with `Σ_c δ_{c,k} = 0`. The predicted grade is the median of the predictive distribution.
- **Phase 1 (anchors).** The network, θ and δ are fitted on the anchors' grades from every centre. An external AI
  reader, if available, gets its own offsets ω, fitted on the anchors with the network fixed. δ and ω then stay fixed.
- **Phase 2.**
  - **SBL-Fed:** FedAvg on each centre's own grades (anchors included), read through the centre's fixed offsets.
  - **SBL-Full:** SBL-Fed plus the AI reader's grade of every biopsy, read through ω.
  - **SBL-Loc:** each centre fine-tunes alone (own grades, AI reader, anchors' median grade on the common-scale head);
    an optional output ensemble needs one exchange of the final models.
- **Final estimation (SBL-Fed / -Full).** With the network frozen, θ, δ and a score scale α are re-fitted on the
  anchors by maximum likelihood, without any penalty (Eq. 4 of the paper). This needs one more exchange of the anchors'
  scores.
- **Anchors.** Each centre contributes an equal share of its own training biopsies, drawn uniformly over the grades
  its pathologist assigned (benign, GG1-GG5); panels are nested over the number of anchors.
- **A new reader** (e.g. another centre or an AI model) joins a finished federation by fitting only its offsets on
  the anchors, in an order-preserving form.

## Repository

| Path | What it does |
|---|---|
| `sbl/models.py` | Gated-attention MIL, cumulative-link head, multi-reader head (sum-zero, fixed and free offsets), FL centre model |
| `sbl/train_central.py` | Central multi-reader training: phase 1, AllLabels (± AI reader), consensus-trained model |
| `sbl/ai_offsets.py` | AI-reader offsets fitted on the anchors after phase 1 |
| `sbl/fl/client.py`, `sbl/fl/job.py` | NVIDIA FLARE client and FedAvg simulator job: FedAvg (± AI reader), FedRep-type private heads, SBL-Fed / -Full, SBL-Loc (single-centre job), GLC (± AI reader), anchors as extra data |
| `sbl/fl/export.py` | Test predictions of every head of an FL / local run, with and without SBL's final estimation; case scores |
| `sbl/heads.py` | Maximum-likelihood fits on frozen scores (AI offsets, final estimation) |
| `sbl/refit_central.py` | SBL's final estimation applied to central models (AllLabels, TraceReg) |
| `sbl/train_tracereg.py`, `sbl/train_hierem.py`, `sbl/crowdlab.py` | Competitors: TraceReg (± anchors, ± AI reader), HierEM, CROWDLAB |
| `sbl/metrics.py`, `sbl/evaluate.py` | QWK / MAE of common-scale and centre heads on carcinoma, paired patient bootstrap, equivalence marks |
| `sbl/benchmark.py` | Semi-synthetic benchmark: known conventions confounded with case mix (no images, CPU) |
| `sbl/new_reader.py` | A new reader (PathOS) joins a finished federation: offsets from anchors vs own archive vs oracle |
| `sbl/reader_tendency.py` | Reader tendency and boundary effects of every pathologist of a multi-reader cohort (PAR, PBGG) |
| `datasets/par/` | PAR cohort: download, UNI2-h feature extraction, tissue filter, three-centre study, folds, anchors, manifests |
| `datasets/pbgg/` | PBGG cohort: download, format conversion, grade-sheet parser |
| `configs/par/`, `scripts/` | Hyper-parameters, table definitions and the PAR experiments for one seed |

## Installation

```bash
git clone <this repository> && cd SBL
uv venv && uv pip install -e ".[features,crowdlab]"     # or: pip install -e ".[features,crowdlab]"
```

Python 3.12, PyTorch ≥ 2.4 and NVFlare 2.7.2. libvips with OpenSlide is needed only for feature extraction
(`features`); `crowdlab` installs cleanlab for the CROWDLAB competitor. One GPU is enough for everything (the models
train on frozen features); the analyses of `sbl.benchmark`, `sbl.new_reader` and `sbl.reader_tendency` run on CPU.
Run the commands from the repository root (the FL job refers to `sbl/fl/client.py`).

## Data

**PAR** (Muhammad Ali et al., *Sci Data* 2026; [BioImage Archive S-BIAD2323](https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD2323)):
184 patients, 337 slides, each scanned on three scanners and graded by pathologists and AI models. As in the paper, its
patients are split into three pseudo-centres, each with its own reader and its own scanner; a second AI model is the
external AI reader; the consensus (evaluation only) is the median of the three readers.

| Centre | Reader | Scanner |
|---|---|---|
| `r1` | pathologist 1 | Leica |
| `r2` | pathologist 2 | Hamamatsu |
| `vir` | Virchow2-based AI model | Grundium |

**PBGG** (Tolkach et al., *npj Precis Oncol* 2023): 100 biopsy cores graded by 10-11 pathologists, used only for the
reader-tendency analysis. The slides are on Zenodo (records 8102833 and 8102929, CC BY-NC-SA 4.0); the grade sheets
are shared by the authors on request for academic use and are not distributed here.

**PathOS** (Boufenar et al., code on [Zenodo](https://doi.org/10.5281/zenodo.24261386)), a public grading model trained
on PANDA, plays the new reader. Its grades of the PAR slides are produced with its own pipeline (see below).

The private multi-centre cohort of the paper is not distributed, nor are the models trained on it.

## Reproducing the PAR experiments

```bash
# 1. data (~1 TB of slides) and UNI2-h features (weights: huggingface.co/MahmoodLab/UNI2-h, gated)
bash datasets/par/download.sh $PAR
python datasets/par/extract_features.py --slides-dir $PAR/component_C_leica_svs --pattern '*.svs' \
    --patch-size 512 --white-threshold 220 --weights $UNI/pytorch_model.bin --output-dir $FEAT/leica
python datasets/par/extract_features.py --slides-dir $PAR/component_B_hamamatsu_ndpi --pattern '*.ndpi' \
    --patch-size 593 --white-threshold 200 --weights $UNI/pytorch_model.bin --output-dir $FEAT/hamamatsu
python datasets/par/extract_features.py --slides-dir $PAR/component_A_grundium_svs --pattern '*.svs' \
    --patch-size 537 --white-threshold 220 --weights $UNI/pytorch_model.bin --output-dir $FEAT/grundium
python datasets/par/tissue_filter.py --slides-dir $PAR/component_B_hamamatsu_ndpi --ext ndpi --patch-size 593 \
    --src $FEAT/hamamatsu --dst $FEAT/hamamatsu_tf
python datasets/par/tissue_filter.py --slides-dir $PAR/component_A_grundium_svs --ext svs --patch-size 537 \
    --src $FEAT/grundium --dst $FEAT/grundium_tf

# 2. pseudo-centres, 5 patient-grouped folds, anchor panels (N = 3 ... 68, grade-uniform, nested), manifests
python datasets/par/build_study.py --labels $PAR/annotations/slide_labels.tsv --ai-grades $PAR/ai_grades.csv \
    --features $FEAT --out $MAN --anchors 3 9 17 34 68

# 3. every row of Table 1 and Table A1 (seeds 7, 8, 9; one GPU), then the number of anchors (Appendix A4)
for s in 7 8 9; do FEATURES=$FEAT/par3c MANIFESTS=$MAN RUNS=runs/par bash scripts/run_par.sh $s; done
for s in 7 8 9; do FEATURES=$FEAT/par3c MANIFESTS=$MAN RUNS=runs/par bash scripts/run_par_anchors.sh $s; done

# 4. tables: values, marks against AllLabels, paired differences (also against SBL-Full)
for t in table1 table_a1 anchors; do
  python -m sbl.evaluate --table configs/par/$t.yaml --slides $MAN/slides.csv --runs runs/par --out results/par_$t
done

# 5. semi-synthetic benchmark (Appendix A4), on the case scores of SBL-Full, seed 7 (CPU)
python -m sbl.benchmark shift   --run runs/par/sbl_full_s7 --slides $MAN/slides.csv --centres r1 r2 vir --draws 40 --out results/benchmark_par
python -m sbl.benchmark misspec --run runs/par/sbl_full_s7 --slides $MAN/slides.csv --centres r1 r2 vir --draws 20 --out results/benchmark_misspec_par
```

Patch sizes cover the same tissue area on every scanner: 512 px at 0.2626 µm/px. `SMOKE=1` before `scripts/run_par.sh`
runs fold 1 with one epoch and two FedAvg rounds, to check the whole flow (evaluate with `--seeds 7 --allow-partial`).

**Training protocol.** Adam, learning rate 5e-4, weight decay 1e-4, offsets learning rate 1e-2 (no weight decay);
dropout 0.5; batches of 32 biopsies of at most 512 randomly sampled patches. Phase 1: the step budget of a 30-epoch run
on the anchors (105 epochs for 34 anchors) with validation early stopping. Everything else: 30 epochs, or 30 FedAvg
rounds of one local epoch, keeping the last model. Competitors are trained under the same conditions and receive the
same AI grades.

**Statistics.** Metrics on carcinoma biopsies: QWK and MAE of the common-scale head against the consensus, and of each
centre's head against its own grades on the biopsies it collected (averaged over centres). 95 % intervals from 1,000
paired patient-bootstrap resamples of the seed-mean metric. Two methods are equivalent in a metric if the interval of
their difference lies within ±0.05 QWK or ±0.10 MAE.

### A new reader: PathOS on PAR (Appendix A5)

Grade every PAR slide with PathOS on its Hamamatsu scan (NDPI level 1, about 0.45 µm/px; the released 5-seed
"nogate" TransMIL ensemble, grade = argmax of the mean probabilities) and save `slide_id,grade` (or PathOS's own
prediction file with `pred`). Then

```bash
python -m sbl.new_reader --runs runs/par/sbl_full_s7 runs/par/sbl_full_s8 runs/par/sbl_full_s9 \
    --slides $MAN/slides.csv --grades pathos_par.csv --out results/new_reader_par
```

### Reader tendency on PAR and PBGG (Section 3.3)

```bash
bash datasets/pbgg/download.sh $PBGG
python datasets/pbgg/convert.py $PBGG/PBGG-1 $PBGG/tif --prefix P1_
python datasets/pbgg/convert.py $PBGG/PBGG-2 $PBGG/tif --prefix P2_
python datasets/par/extract_features.py --slides-dir $PBGG/tif --pattern 'P*.tif' --patch-size 583 \
    --white-threshold 220 --weights $UNI/pytorch_model.bin --output-dir $FEAT/pbgg
python datasets/pbgg/parse_grades.py --set1 <PBGG-1 sheet>.xlsx --set2 <PBGG-2 sheet>.xlsx --out $PBGG/pbgg_grades.csv
python -m sbl.reader_tendency --runs runs/par/sbl_full_s7 runs/par/sbl_full_s8 runs/par/sbl_full_s9 \
    --slides $MAN/slides.csv --humans r1 r2 r3 --ai vir ai \
    --external-features $FEAT/pbgg --external-grades $PBGG/pbgg_grades.csv [--external-ai pathos_pbgg.csv] \
    --out results/reader_tendency
```

In the paper PBGG is scored with the SBL-Full models trained on the private cohort, which puts its pathologists on
the same scale as the three centres; with the PAR models the PBGG numbers differ from the paper's.

## Expected results

PAR columns of Table 1 of the paper (carcinoma slides, n = 174 for the consensus columns; mean of seeds 7, 8, 9).
Consensus: common-scale head against the consensus grade; Own: each centre's head against its own grades. Marks against
AllLabels: = equivalent, - significantly worse and not equivalent, ~ neither (`sbl.evaluate` prints the same marks).

| Method | Consensus QWK | Consensus MAE | Own QWK | Own MAE |
|---|---|---|---|---|
| AllLabels (reference: central, every grade + AI reader + final estimation) | 0.794 | 0.602 | 0.625 | 0.656 |
| FedAvg | 0.650 - | 0.906 - | 0.453 - | 1.065 - |
| FedAvg + AI reader | 0.711 - | 0.759 - | 0.508 - | 0.915 - |
| FedRep-type private heads + AI | 0.724 - | 0.713 - | 0.488 - | 0.838 - |
| TraceReg + AI (central) | 0.780 ~ | 0.600 ~ | 0.576 ~ | 0.717 ~ |
| TraceReg + anchors + AI (central) | 0.777 ~ | 0.611 ~ | 0.595 ~ | 0.708 ~ |
| GLC on anchors + AI | 0.732 - | 0.732 - | 0.564 - | 0.816 - |
| Anchors as extra data + AI | 0.742 - | 0.715 - | 0.549 - | 0.884 - |
| SBL-Loc (ensemble) | 0.732 - | 0.745 - | 0.556 - | 0.862 - |
| SBL-Fed | 0.772 ~ | 0.670 ~ | 0.556 ~ | 0.811 - |
| **SBL-Full** | **0.798 =** | **0.613 =** | **0.601 ~** | **0.718 ~** |

The evaluation code of this repository, run on the predictions behind the paper, gives these values, marks and
intervals exactly. The comparison with a full retraining using this repository will be added here.

## Using your own data

1. Save one `npz` per biopsy (bag), with an array `features` of shape (patches, dim).
2. Write manifests with `bag_id`, `patient_id` and one `label_<reader>` column per reader. Grades are 0 (benign) to 5
   (ISUP grade group 5); -1 means not graded. Follow the layout of `datasets/par/build_study.py`: `merged/<set>/fold_XX/`
   for central runs, `<centre>_client/<set>/fold_XX/` for the FL clients, and a `slides.csv` with `bag_id`,
   `patient_id`, `site`, one column per centre and `consensus` for the evaluation.
3. Choose the anchors among the training biopsies of each fold, an equal share per centre, uniform over the grades
   (`anchor_panels` in `datasets/par/build_study.py`), and have every centre grade them.

## Citation

```bibtex
@article{casari2027sbl,
  title   = {Shared-Biopsy Linking: federated prostate biopsy grading on a common scale by modelling centre grading
             conventions},
  author  = {Casari, Giovanni and Marella, Camilla and Ragazzi, Moira and Sacchi, Samanta and Colecchia, Maurizio and
             Tenace, Nazario and Ravanelli, Daniele and Cinalli, Sebastiano and Cavazza, Alberto and Iori, Mauro and
             Bolelli, Federico and Grana, Costantino},
  journal = {Computer Methods and Programs in Biomedicine},
  note    = {Submitted},
  year    = {2027}
}
```

## License

MIT (see `LICENSE`). PAR, PBGG, PathOS and the UNI2-h weights come with their own terms.
TraceReg loss adapted from [maml](https://github.com/ies-research/multi-annotator-machine-learning) (BSD-3); HierEM
adapted from [HierEM](https://github.com/yanwenCi/HierEM); CROWDLAB from [cleanlab](https://github.com/cleanlab/cleanlab).
