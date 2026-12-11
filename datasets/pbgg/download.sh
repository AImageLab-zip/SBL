#!/bin/bash
# Download the PBGG whole-slide images (Tolkach et al., npj Precis Oncol 2023) from Zenodo, with md5 check.
# PBGG-1 (UKK) = record 8102833, PBGG-2 (WNS) = record 8102929; 50 OME-TIFF each, 33.6 + 45.4 GB, CC BY-NC-SA 4.0.
# The pathologists' grades are NOT on Zenodo: the authors share them on request (academic use, no redistribution);
# parse them with datasets/pbgg/parse_grades.py.
#   bash datasets/pbgg/download.sh <destination> [parallel downloads]      files land in <destination>/PBGG-{1,2}/
# Idempotent: a file whose md5 matches the Zenodo checksum is skipped; others are downloaded to .part and renamed only
# after the md5 matches.
set -uo pipefail
DEST=${1:?destination}; NPAR=${2:-4}
declare -A REC=([1]=8102833 [2]=8102929)
fetch() {  # $1 = url  $2 = md5  $3 = output path
  local url=$1 md5=$2 out=$3 i
  [[ -s $out ]] && [[ $(md5sum "$out" | cut -c1-32) == "$md5" ]] && return 0
  for i in 1 2 3 4 5; do
    curl -sfL --retry 5 -C - -o "$out.part" "$url"
    if [[ $(md5sum "$out.part" 2>/dev/null | cut -c1-32) == "$md5" ]]; then mv "$out.part" "$out"; return 0; fi
    rm -f "$out.part"; sleep $((i * 20))
  done
  echo "FAILED $out"; return 1
}
export -f fetch
for p in 1 2; do
  rec=${REC[$p]}; dir=$DEST/PBGG-$p; mkdir -p "$dir"
  curl -sfL --retry 5 "https://zenodo.org/api/records/$rec" -o "$dir/zenodo_record.json" || { echo "cannot read record $rec"; exit 1; }
  python3 -I -c "
import json, sys
r = json.load(open(sys.argv[1]))
for f in r['files']:
    print(f['links']['self'], f['checksum'].split(':')[1], sys.argv[2] + '/' + f['key'].replace(' ', '_'), sep='\t')
" "$dir/zenodo_record.json" "$dir" > "$dir/files.tsv"
  echo "PBGG-$p (record $rec): $(wc -l < "$dir/files.tsv") files -> $dir"
  tr '\t' '\n' < "$dir/files.tsv" | xargs -d '\n' -n 3 -P "$NPAR" bash -c 'fetch "$0" "$1" "$2"'
done
