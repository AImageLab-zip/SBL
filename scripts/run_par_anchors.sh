#!/bin/bash
# Number of anchors on PAR (Appendix A4): SBL-Fed, SBL-Full and SBL-Loc with N = 3, 9, 17 and 68 anchors (N = 34 is in
# scripts/run_par.sh), seeds 7, 8 and 9. Panels are nested over N.
#   bash scripts/run_par_anchors.sh <features dir> <manifests dir>
# Options (environment): RUNS (default runs/par), SEEDS (default "7 8 9"), NS (default "3 9 17 68"), SMOKE=1.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD${PYTHONPATH:+:$PYTHONPATH}
FEATURES=${1:?features dir}/par3c; MANIFESTS=${2:?manifests dir}
RUNS=${RUNS:-runs/par}
export MANIFEST_ROOT=$MANIFESTS
M=$MANIFESTS/merged
C3="r1 r2 vir"
SC=""; SF=""
if [ "${SMOKE:-0}" = 1 ]; then SC="--folds fold_01 --epochs 1"; SF="--folds fold_01 --set num_rounds=2"; fi
EXPORT="python -m sbl.fl.export --centres $C3 --features-root $FEATURES --test-set $M/crossed"
for SEED in ${SEEDS:-7 8 9}; do
  CENTRAL="python -m sbl.train_central --config configs/par/central.yaml --features-root $FEATURES --seed $SEED"
  FL="python -m sbl.fl.job --config configs/par/fl_base.yaml --features-root $FEATURES --seed $SEED --skip-existing $SF"
  for N in ${NS:-3 9 17 68}; do
    A=anchors${N}_d$((SEED - 7)); P1=$RUNS/phase1_N${N}_s$SEED; AIO=$RUNS/ai_offsets_N${N}_s$SEED
    EP=$((210 / ((N + 31) / 32))); PAT=$((EP / 3))   # phase 1: step budget of a 30-epoch run on the anchors
    $CENTRAL --folds-dir $M/$A --sources $C3 --epochs $EP --patience $PAT --select-epoch --output-dir $P1 --skip-existing $SC
    python -m sbl.ai_offsets --phase1-dir $P1 --anchor-set $M/$A --features-root $FEATURES --out $AIO
    ANCH="--set manifest_set=own_$A --set offsets=fixed --set phase1_dir=$P1"
    $FL --output-dir $RUNS/sbl_fed_N${N}_s$SEED $ANCH
    $EXPORT --run $RUNS/sbl_fed_N${N}_s$SEED --phase1-dir $P1 --anchor-set $M/$A
    $FL --output-dir $RUNS/sbl_full_N${N}_s$SEED $ANCH --set second_column=label_ai --set ai_offsets_dir=$AIO
    $EXPORT --run $RUNS/sbl_full_N${N}_s$SEED --phase1-dir $P1 --anchor-set $M/$A
    for C in $C3; do
      $FL --output-dir $RUNS/sbl_loc_N${N}_${C}_s$SEED $ANCH --set "clients=[${C}_client]" --set second_column=label_second \
          --set ai_offsets_dir=$AIO --set consensus_flag=anchor
      $EXPORT --run $RUNS/sbl_loc_N${N}_${C}_s$SEED --phase1-dir $P1
    done
  done
done
