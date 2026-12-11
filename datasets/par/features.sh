#!/bin/bash
# UNI2-h features of the three PAR scanners (patch sizes give the same tissue area: 512 px at 0.2626 um/px).
#   bash datasets/par/features.sh <PAR download dir> <UNI2-h pytorch_model.bin> <features dir>
set -euo pipefail
PAR=${1:?PAR dir}; UNI=${2:?UNI2-h weights}; FEAT=${3:?features dir}
cd "$(dirname "$0")/../.."
X="python datasets/par/extract_features.py --weights $UNI"
$X --slides-dir $PAR/component_C_leica_svs --pattern '*.svs' --patch-size 512 --white-threshold 220 --output-dir $FEAT/leica
$X --slides-dir $PAR/component_B_hamamatsu_ndpi --pattern '*.ndpi' --patch-size 593 --white-threshold 200 --output-dir $FEAT/hamamatsu
$X --slides-dir $PAR/component_A_grundium_svs --pattern '*.svs' --patch-size 537 --white-threshold 220 --output-dir $FEAT/grundium
python datasets/par/tissue_filter.py --slides-dir $PAR/component_B_hamamatsu_ndpi --ext ndpi --patch-size 593 \
    --src $FEAT/hamamatsu --dst $FEAT/hamamatsu_tf
python datasets/par/tissue_filter.py --slides-dir $PAR/component_A_grundium_svs --ext svs --patch-size 537 \
    --src $FEAT/grundium --dst $FEAT/grundium_tf
