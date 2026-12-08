#!/usr/bin/env bash
# Train ESPP-NNAA with the configuration the paper reports (Table 4 of the
# appendix): loss = L_path only (`path_only`), K = 1 refinement step,
# discount gamma = Mann damping = 0.8, 3 inner soft-Bellman sweeps, beta = 30,
# 30 epochs of Adam at 1e-3, batch 16, gradient clip 1.0. One model per family
# (ER, BA) and seed (42, 43, 44), each on the 80/20 split of that family in
# data/train_100_er_ba_200.pt.
#
# Each run writes <OUTDIR>/<GT>_K1_s<seed>_<GT>_model.pt, the per-graph test
# results <GT>_K1_s<seed>.csv (decoded at tau = 0.2, 200 samples) and a log.
#
# Usage (from the package root):
#   bash scripts/train_paper.sh
#   PY=/path/to/python GPUS=cuda:0,cuda:0 SEEDS="42" bash scripts/train_paper.sh
set -u
cd "$(dirname "$0")/.."

PY=${PY:-python3}
EPOCHS=${EPOCHS:-30}
SEEDS=${SEEDS:-42 43 44}
OUTDIR=${OUTDIR:-runs/train}
GPUS=${GPUS:-cuda:0,cuda:1}   # ER on the first, BA on the second
GPU_A=${GPUS%%,*}; GPU_B=${GPUS##*,}
mkdir -p "$OUTDIR"

COMMON=(
  --input-pt data/train_100_er_ba_200.pt
  --metadata-csv data/train_100_er_ba_200.csv
  --epochs "$EPOCHS" --batch-size 16 --lr 1e-3 --clip-grad 1.0
  --num-layers 3 --hidden1 64 --hidden2 64 --edge-hidden 128 --dropout 0.25 --K-internal 2
  --num-fixedpoint-iters 1 --num-inner-iters 3 --fp-gamma 0.8 --fp-damping 0.8
  --beta 30 --bf-tau 0.2
  --lambda-flow 10 --flow-normalizer degree
  --ablation path_only
  --num-samples 200 --decode-tau 0.2 --train-ratio 0.8
  --save-model
)

launch() {   # launch <graph_type> <seed> <device>
  local gt="$1" seed="$2" dev="$3" tag="${1}_K1_s${2}"
  $PY -u run_subgradient_gnn.py "${COMMON[@]}" \
      --graph-types "$gt" --seed "$seed" --device "$dev" \
      --output-csv "$OUTDIR/${tag}.csv" > "$OUTDIR/${tag}.log" 2>&1 &
  echo "launched ${tag} on ${dev}"
}

fail=0
for seed in $SEEDS; do
  launch ER "$seed" "$GPU_A"
  launch BA "$seed" "$GPU_B"
  for job in $(jobs -p); do wait "$job" || fail=$((fail + 1)); done
done

echo "done (${fail} failures)"
grep -H avg_decoded_cost "$OUTDIR"/*.log | sed 's/.*\///'
exit $fail
