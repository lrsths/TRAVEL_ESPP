#!/usr/bin/env bash
# Zero-shot deployment of trained ESPP-NNAA checkpoints, as in the paper:
# one forward pass per graph, then the sampled decoder at tau = 0.2 with the
# best of 200 rollouts (50 on the biglib sets, n > 1000). Needs the target
# datasets from scripts/make_data.sh.
#
#   synthetic  ER-trained models on ER graphs, n = 100 / 200 / 500 / 1000,
#              12 graphs per size (main synthetic table)
#   library    ER- and BA-trained models on every TSPLIB / CVRPLIB instance
#              (library and training-family tables)
#   xml        all six library-table models on the XML100 k-NN test sets,
#              n = 1000 / 2000 / 5000, 50 graphs each, 50 rollouts
#   cg         all six library-table models on the 100 CG-dual ESPPs, 50 rollouts
#
# Usage (from the package root):
#   bash scripts/deploy_paper.sh
#   SYN_CKPTS=runs/train TARGETS="synthetic" bash scripts/deploy_paper.sh
set -eu
cd "$(dirname "$0")/.."

PY=${PY:-python3}
DEVICE=${DEVICE:-cuda:0}
OUTDIR=${OUTDIR:-runs/deploy}
TARGETS=${TARGETS:-synthetic library xml cg}
# the paper used two independently trained sets of the same configuration:
SYN_CKPTS=${SYN_CKPTS:-checkpoints/synthetic_tables}
LIB_CKPTS=${LIB_CKPTS:-checkpoints/library_tables}
mkdir -p "$OUTDIR"

for t in $TARGETS; do
  case "$t" in
    synthetic)
      $PY run_transfer.py "$SYN_CKPTS"/ER_*_ER_model.pt \
          --targets data/transfer_100_er_ba_grid.pt data/transfer_200_er_ba_grid.pt \
                    data/transfer_500_er_ba.pt data/transfer_1000_er_ba.pt \
          --match-type --limit 12 --tau 0.2 --num-samples 200 \
          --device "$DEVICE" --out-csv "$OUTDIR/synthetic_ER.csv"
      ;;
    library)
      for gt in ER BA; do
        $PY run_transfer.py "$LIB_CKPTS"/${gt}_*_${gt}_model.pt \
            --targets data/lib_tsplib_metric.pt data/lib_tsplib_uniform.pt \
                      data/lib_cvrplib_metric.pt data/lib_cvrplib_uniform.pt \
            --limit 1000 --tau 0.2 --num-samples 200 \
            --device "$DEVICE" --out-csv "$OUTDIR/library_from_${gt}.csv"
        # the n > 1000 buckets were decoded with 50 rollouts, not 200
        $PY run_transfer.py "$LIB_CKPTS"/${gt}_*_${gt}_model.pt \
            --targets data/biglib_tsplib_metric.pt data/biglib_tsplib_uniform.pt \
                      data/biglib_cvrplib_metric.pt data/biglib_cvrplib_uniform.pt \
            --limit 1000 --tau 0.2 --num-samples 50 \
            --device "$DEVICE" --out-csv "$OUTDIR/biglib_from_${gt}.csv"
      done
      ;;
    xml)
      $PY run_transfer.py "$LIB_CKPTS"/*_model.pt \
          --targets data/xml_test_n1000_k100.pt data/xml_test_n2000_k100.pt \
                    data/xml_test_n5000_k100.pt \
          --limit 1000 --tau 0.2 --num-samples 50 --uniform-control \
          --device "$DEVICE" --out-csv "$OUTDIR/xml_k100.csv"
      ;;
    cg)
      $PY run_transfer.py "$LIB_CKPTS"/*_model.pt \
          --targets data/cg_espp_n1000_k100.pt \
          --limit 1000 --tau 0.2 --num-samples 50 --uniform-control \
          --device "$DEVICE" --out-csv "$OUTDIR/cg_espp.csv"
      ;;
    *) echo "unknown target group: $t" >&2; exit 2 ;;
  esac
done
