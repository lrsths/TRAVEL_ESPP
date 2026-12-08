#!/usr/bin/env bash
# Rebuild every dataset ESPP-NNAA is trained or evaluated on. All generators
# are seeded, so this reproduces the original files graph for graph.
#
#   train       train_100_er_ba_200           training set (also shipped in data/)
#   synthetic   transfer_{100,200}_er_ba_grid  synthetic targets, n = 100 / 200 (30 per type)
#               transfer_500_er_ba             n = 500 (30 per type)
#               transfer_1000_er_ba            n = 1000 (12 per type; ~3 min, ~200 MB)
#   library     lib_{tsplib,cvrplib}_{metric,uniform}     TSPLIB / CVRPLIB, n ~ 100..1000
#               biglib_{tsplib,cvrplib}_{metric,uniform}  n ~ 1000..4500
#               (public instances, downloaded into data/lib_cache; see README)
#   xml         xml_test_n{1000,2000,5000}_k100   XML100-generator point sets, k-NN k = 100,
#                                                 metric weights, 50 graphs per size
#               (needs the public XML100 generator; downloaded and checksum-verified here)
#   xml_pilot   xml_pilot_n{1000,2000,5000}_k{10,30,50,100}   the k-selection pilot (6 per size)
#   cg          cg_espp_n1000_k100            100 ESPPs on real CG duals, from data/cg_duals/
#
# Usage (from the package root):
#   bash scripts/make_data.sh                    # everything but xml_pilot
#   SETS="synthetic cg" bash scripts/make_data.sh
set -eu
cd "$(dirname "$0")/.."

PY=${PY:-python3}
SETS=${SETS:-train synthetic library xml cg}
WORKERS=${WORKERS:-8}
GEN=third_party/xml100/generator.py
GEN_URL=https://galgos.inf.puc-rio.br/cvrplib/uploads/files/xml100/generator.py
GEN_SHA=460c9913057328b6f24ae523998cb0731fbf61304c8ce01c09ec0fb7fcb3c827

need_generator() {
  if [ ! -f "$GEN" ]; then
    mkdir -p "$(dirname "$GEN")"
    curl -sSfL -o "$GEN" "$GEN_URL"
  fi
  echo "$GEN_SHA  $GEN" | sha256sum -c - || {
    echo "$GEN does not match the generator the datasets were built with" >&2; exit 1; }
}

for s in $SETS; do
  case "$s" in
    train)
      $PY create_transfer_dataset.py --node-count 100 --graph-types ER BA \
          --graphs-per-type 200 --skip-negative-cycle-check \
          --output-prefix train_100_er_ba_200
      ;;
    synthetic)
      $PY create_transfer_dataset.py --node-count 100 --graphs-per-type 30 \
          --skip-negative-cycle-check --output-prefix transfer_100_er_ba_grid
      $PY create_transfer_dataset.py --node-count 200 --graphs-per-type 30 \
          --skip-negative-cycle-check --output-prefix transfer_200_er_ba_grid
      $PY create_transfer_dataset.py --node-count 500 --graph-types ER BA \
          --graphs-per-type 30 --skip-negative-cycle-check --output-prefix transfer_500_er_ba
      $PY create_transfer_dataset.py --node-count 1000 --graph-types ER BA \
          --graphs-per-type 12 --skip-negative-cycle-check --output-prefix transfer_1000_er_ba
      ;;
    library)
      # gil262 was a 404 when the paper's TSPLIB sets were built; leave it out to
      # reproduce them (47 graphs, and the same uniform-weight RNG stream)
      for fam in tsplib cvrplib; do
        for wm in metric uniform; do
          $PY create_lib_dataset.py --family "$fam" --weight-mode "$wm" --skip gil262 \
              --output-prefix "lib_${fam}_${wm}"
          $PY create_lib_dataset.py --family "$fam" --weight-mode "$wm" --skip gil262 \
              --target-sizes 1500 3500 --per-size 15 \
              --output-prefix "biglib_${fam}_${wm}"
        done
      done
      ;;
    xml)
      need_generator
      $PY create_xml_dataset.py --split test --sizes 1000 2000 5000 --per-size 50 \
          --layout-mode random --knn 100 --workers "$WORKERS" \
          --check-against data/xml_raw/pilot
      ;;
    xml_pilot)
      need_generator
      $PY create_xml_dataset.py --split pilot --sizes 1000 2000 5000 --per-size 6 \
          --layout-mode balanced --knn 10 30 50 100 --workers "$WORKERS"
      ;;
    cg)
      $PY build_cg_espp.py
      ;;
    *) echo "unknown set: $s" >&2; exit 2 ;;
  esac
done
