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
  re-fitted on the anchors with the network frozen, keeping each centre's cut-points in order.

## Installation

```bash
pip install -e ".[features,crowdlab]"
```

Python 3.12, PyTorch, NVFlare 2.7.2. One GPU is enough.

## Running the PAR experiments

The public [PAR dataset](https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD2323) is split into three
pseudo-centres, each with its own reader and scanner: `r1` (pathologist 1, Leica), `r2` (pathologist 2, Hamamatsu),
`vir` (Virchow2-based AI model, Grundium). A second AI model is the external AI reader; the consensus (median of the
three readers) is used only for evaluation.

**1. Data and features** (about 1 TB of slides; UNI2-h weights from Hugging Face, gated)

```bash
bash datasets/par/download.sh data/par
bash datasets/par/features.sh data/par uni2-h/pytorch_model.bin data/features
```

**2. Pseudo-centres, folds and anchors**

```bash
python datasets/par/build_study.py --labels data/par/annotations/slide_labels.tsv --ai-grades data/par/ai_grades.csv \
    --features data/features --out data/manifests --anchors 3 9 17 34 68
```

**3. Training and evaluation** (every method, three seeds)

```bash
bash scripts/run_par.sh data/features data/manifests
python -m sbl.evaluate configs/par/table1.yaml --slides data/manifests/slides.csv
```

The table is written to `results/table1.csv`. Further experiments (Table A1, number of anchors, semi-synthetic
benchmark, new reader, reader tendency on PBGG) are described in [docs/experiments.md](docs/experiments.md).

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
