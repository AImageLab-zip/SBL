# SBL: Shared-Biopsy Linking

Code for **Shared-Biopsy Linking: federated prostate biopsy grading on a common scale by modelling centre grading
conventions** (Casari et al., submitted to *Computer Methods and Programs in Biomedicine*).

Centres apply the same ISUP rules but place the grade boundaries differently, so a biopsy can be GG2 at one centre and
GG3 at another. If each centre grades only its own biopsies, its convention cannot be told apart from its case mix.
SBL solves this with a few **anchors**, biopsies graded by every centre: they fix each centre's offsets on a common
scale, and the rest of the training uses only local grades. Only model updates and the anchors leave the centres.

<p align="center"><img src="docs/sbl_schematic.png" width="100%" alt="Shared-Biopsy Linking"></p>

## Method in short

- A gated-attention MIL network on frozen [UNI2-h](https://huggingface.co/MahmoodLab/UNI2-h) features gives one case
  score `s(x)` per biopsy.
- Each centre reads the score through its own offsets: `P(y >= k | x) = sigmoid(s(x) - θ_k - δ_{c,k})`, with
  `Σ_c δ_c = 0`; `δ = 0` is the common scale.
- **Phase 1:** network, θ and δ are fitted on the anchors. **Phase 2:** federated training on local grades with δ
  fixed (**SBL-Fed**; **SBL-Full** also uses an external AI reader). **Final estimation:** θ, δ and the score scale are
  re-fitted on the anchors with the network frozen.

## Installation

```bash
pip install -e ".[features,crowdlab]"
```

Python 3.12, PyTorch, NVFlare 2.7.2. One GPU is enough.

## Reproducing the main results (PAR)

The public [PAR dataset](https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD2323) is split into three
pseudo-centres, each with its own reader and scanner: `r1` (pathologist 1, Leica), `r2` (pathologist 2, Hamamatsu),
`vir` (Virchow2-based AI model, Grundium). A second AI model is the external AI reader; the consensus (median of the
three readers) is used only for evaluation.

```bash
# 1. slides (~1 TB) and UNI2-h features; patch sizes give the same tissue area on every scanner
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

# 2. pseudo-centres, folds, anchors and manifests
python datasets/par/build_study.py --labels $PAR/annotations/slide_labels.tsv --ai-grades $PAR/ai_grades.csv \
    --features $FEAT --out $MAN --anchors 3 9 17 34 68

# 3. train every method (seeds 7, 8, 9) and build Table 1
for s in 7 8 9; do FEATURES=$FEAT/par3c MANIFESTS=$MAN RUNS=runs/par bash scripts/run_par.sh $s; done
python -m sbl.evaluate --table configs/par/table1.yaml --slides $MAN/slides.csv --runs runs/par --out results/table1
```

`SMOKE=1 bash scripts/run_par.sh 7` checks the whole pipeline in about 20 minutes. Further experiments of the paper
(Table A1, number of anchors, semi-synthetic benchmark, new reader, reader tendency on PBGG) are in
[docs/experiments.md](docs/experiments.md).

## Expected results

PAR columns of Table 1 (carcinoma slides, mean of three seeds). Marks against AllLabels: `=` equivalent
(difference within ±0.05 QWK / ±0.10 MAE), `-` significantly worse, `~` neither.

| Method | Consensus QWK | Consensus MAE | Own QWK | Own MAE |
|---|---|---|---|---|
| AllLabels (central, every grade; reference) | 0.794 | 0.602 | 0.625 | 0.656 |
| FedAvg | 0.650 - | 0.906 - | 0.453 - | 1.065 - |
| FedAvg + AI reader | 0.711 - | 0.759 - | 0.508 - | 0.915 - |
| FedRep-type private heads | 0.724 - | 0.713 - | 0.488 - | 0.838 - |
| TraceReg (central) | 0.780 ~ | 0.600 ~ | 0.576 ~ | 0.717 ~ |
| TraceReg + anchors (central) | 0.777 ~ | 0.611 ~ | 0.595 ~ | 0.708 ~ |
| GLC on anchors | 0.732 - | 0.732 - | 0.564 - | 0.816 - |
| Anchors as extra data | 0.742 - | 0.715 - | 0.549 - | 0.884 - |
| SBL-Loc (ensemble) | 0.732 - | 0.745 - | 0.556 - | 0.862 - |
| SBL-Fed | 0.772 ~ | 0.670 ~ | 0.556 ~ | 0.811 - |
| **SBL-Full** | **0.798 =** | **0.613 =** | **0.601 ~** | **0.718 ~** |

Consensus: common-scale head against the consensus grade. Own: each centre's head against its own grades. Every row
except FedAvg and SBL-Fed uses the AI reader.

Retraining everything with this repository (three seeds, one GPU) gives the same values for the centrally trained
rows and values within the seed-to-seed spread for the federated ones (e.g. SBL-Full consensus QWK 0.806, SBL-Fed
0.756, FedAvg 0.637): SBL-Full remains on par with AllLabels and every federated competitor remains significantly
below it.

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

MIT. PAR, PBGG, PathOS and the UNI2-h weights have their own terms. The private multi-centre cohort of the paper and
the models trained on it are not distributed. The TraceReg loss is adapted from
[maml](https://github.com/ies-research/multi-annotator-machine-learning) (BSD-3).
