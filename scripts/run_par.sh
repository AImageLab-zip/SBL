#!/bin/bash
# Every PAR row of Table 1 and Table A1 for one seed (paper: seeds 7, 8, 9; anchor panel d = seed - 7). One GPU is enough.
#   FEATURES=<features>/par3c MANIFESTS=<manifests> RUNS=runs/par bash scripts/run_par.sh 7
# Then, once the three seeds are done:
#   python -m sbl.evaluate --table configs/par/table1.yaml --slides $MANIFESTS/slides.csv --runs $RUNS --out results/par_table1
#   python -m sbl.evaluate --table configs/par/table_a1.yaml --slides $MANIFESTS/slides.csv --runs $RUNS --out results/par_table_a1
# SMOKE=1: fold 1 only, 1 epoch, 2 FedAvg rounds (checks the whole flow; evaluate with --seeds 7 --allow-partial).
# CROWDLAB needs `pip install cleanlab==2.7.1` (set NO_CROWDLAB=1 to skip it).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD${PYTHONPATH:+:$PYTHONPATH}   # the NVFlare client processes import the sbl package
SEED=${1:?seed}
D=$((SEED - 7)); N=${N:-34}; A=anchors${N}_d$D
: "${FEATURES:?}" "${MANIFESTS:?}" "${RUNS:=runs/par}"
export MANIFEST_ROOT=$MANIFESTS
M=$MANIFESTS/merged
C3="r1 r2 vir"
SC=""; SF=""; ST=""
if [ "${SMOKE:-0}" = 1 ]; then SC="--folds fold_01 --epochs 1"; SF="--folds fold_01 --set num_rounds=2"; ST="--folds fold_01 --epochs 1"; fi
CENTRAL="python -m sbl.train_central --config configs/par/central.yaml --features-root $FEATURES --seed $SEED"
FL="python -m sbl.fl.job --config configs/par/fl_base.yaml --features-root $FEATURES --seed $SEED --skip-existing $SF"
EXPORT="python -m sbl.fl.export --centres $C3 --features-root $FEATURES --test-set $M/crossed"
REFIT="python -m sbl.refit_central --centres $C3 --features-root $FEATURES --test-set $M/crossed --anchor-set $M/$A"
TRACE="python -m sbl.train_tracereg --config configs/par/central.yaml --features-root $FEATURES --centres $C3 --seed $SEED $ST"
P1=$RUNS/phase1_N${N}_s$SEED
AIO=$RUNS/ai_offsets_N${N}_s$SEED

# ---- AllLabels references (central, every centre's grade of every biopsy) and the consensus-trained model ----
$CENTRAL --folds-dir $M/crossed --sources $C3 --output-dir $RUNS/alllabels_s$SEED --skip-existing $SC
$REFIT --run $RUNS/alllabels_s$SEED --kind ordinal
$CENTRAL --folds-dir $M/crossed --sources $C3 ai --free-sources ai --output-dir $RUNS/alllabels_ai_s$SEED --skip-existing $SC
$REFIT --run $RUNS/alllabels_ai_s$SEED --kind ordinal      # the reference of Table 1: + AI reader + final estimation
$CENTRAL --folds-dir $M/crossed --sources median --consensus-sources median --output-dir $RUNS/consensus_trained_s$SEED --skip-existing $SC

# ---- FedAvg and FedRep-type private heads, with and without the AI reader (AI offsets fixed at 0) ----
$FL --output-dir $RUNS/fedavg_s$SEED && $EXPORT --run $RUNS/fedavg_s$SEED
$FL --output-dir $RUNS/fedavg_ai_s$SEED --set offsets=zero --set second_column=label_ai
$EXPORT --run $RUNS/fedavg_ai_s$SEED --anchor-set $M/$A
$FL --output-dir $RUNS/fedrep_s$SEED --set offsets=trainable && $EXPORT --run $RUNS/fedrep_s$SEED --offsets trainable
$FL --output-dir $RUNS/fedrep_ai_s$SEED --set offsets=trainable --set second_column=label_ai
$EXPORT --run $RUNS/fedrep_ai_s$SEED --offsets trainable --anchor-set $M/$A

# ---- SBL phase 1: network, theta and centre offsets on the anchors (step budget of a 30-epoch run) ----
EP=$((210 / ((N + 31) / 32))); PAT=$((EP / 3))
$CENTRAL --folds-dir $M/$A --sources $C3 --epochs $EP --patience $PAT --select-epoch --output-dir $P1 --skip-existing $SC
python -m sbl.ai_offsets --phase1-dir $P1 --anchor-set $M/$A --features-root $FEATURES --out $AIO

# ---- SBL phase 2 (+ final estimation for SBL-Fed / -Full) ----
ANCH="--set manifest_set=own_$A --set offsets=fixed --set phase1_dir=$P1"
$FL --output-dir $RUNS/sbl_fed_s$SEED $ANCH
$EXPORT --run $RUNS/sbl_fed_s$SEED --phase1-dir $P1 --anchor-set $M/$A
$FL --output-dir $RUNS/sbl_full_s$SEED $ANCH --set second_column=label_ai --set ai_offsets_dir=$AIO
$EXPORT --run $RUNS/sbl_full_s$SEED --phase1-dir $P1 --anchor-set $M/$A
for C in $C3; do  # SBL-Loc: each centre alone, no exchange after phase 1
  $FL --output-dir $RUNS/sbl_loc_${C}_s$SEED $ANCH --set "clients=[${C}_client]" --set second_column=label_second \
      --set ai_offsets_dir=$AIO --set consensus_flag=anchor
  $EXPORT --run $RUNS/sbl_loc_${C}_s$SEED --phase1-dir $P1
  $FL --output-dir $RUNS/sbl_loc_noai_${C}_s$SEED $ANCH --set "clients=[${C}_client]" --set second_column=label_median
  $EXPORT --run $RUNS/sbl_loc_noai_${C}_s$SEED --phase1-dir $P1
done

# ---- competitors with anchors: GLC and anchors as extra data (median grade), with and without the AI reader ----
GLC="--set manifest_set=own_${A}_glc"
$FL --output-dir $RUNS/glc_s$SEED $GLC --set glc=true
$EXPORT --run $RUNS/glc_s$SEED --glc $MANIFESTS --glc-set own_${A}_glc
$FL --output-dir $RUNS/glc_ai_s$SEED $GLC --set glc=true --set second_column=label_ai
$EXPORT --run $RUNS/glc_ai_s$SEED --glc $MANIFESTS --glc-set own_${A}_glc --anchor-set $M/$A
$FL --output-dir $RUNS/anchordata_s$SEED $GLC && $EXPORT --run $RUNS/anchordata_s$SEED
$FL --output-dir $RUNS/anchordata_ai_s$SEED $GLC --set offsets=zero --set second_column=label_ai
$EXPORT --run $RUNS/anchordata_ai_s$SEED --anchor-set $M/$A

# ---- TraceReg (central crowd layer), with and without anchors and the AI reader (its confusion learned) ----
$TRACE --folds-dir $M/nested --output-dir $RUNS/tracereg_s$SEED
$TRACE --folds-dir $M/nested --ai-column label_ai --output-dir $RUNS/tracereg_ai_s$SEED
$REFIT --run $RUNS/tracereg_ai_s$SEED --kind categorical
$TRACE --folds-dir $M/nested_$A --output-dir $RUNS/tracereg_anchors_s$SEED
$TRACE --folds-dir $M/nested_$A --ai-column label_ai --output-dir $RUNS/tracereg_anchors_ai_s$SEED
$REFIT --run $RUNS/tracereg_anchors_ai_s$SEED --kind categorical

# ---- crowd-learning competitors (Appendix A3): CROWDLAB with the AI reader (FedAvg on fused labels), HierEM ----
if [ "${NO_CROWDLAB:-0}" != 1 ]; then
  [ -d $MANIFESTS/r1_client/own_crowdlab ] || python -m sbl.crowdlab --manifests $MANIFESTS --centres $C3 --features-root $FEATURES
  $FL --output-dir $RUNS/crowdlab_ai_s$SEED --set manifest_set=own_crowdlab && $EXPORT --run $RUNS/crowdlab_ai_s$SEED
fi
python -m sbl.train_hierem --config configs/par/central.yaml --folds-dir $M/nested --features-root $FEATURES \
  --centres $C3 --seed $SEED --output-dir $RUNS/hierem_s$SEED $ST
