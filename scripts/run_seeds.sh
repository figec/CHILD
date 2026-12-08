#!/usr/bin/env bash
# Main experiment with several random seeds (used to report mean/variance).
# Run from the repository root:  bash scripts/run_seeds.sh
set -e

CONFIG=configs/child.yaml
GPU_ID=${GPU_ID:-0}
SEEDS=${SEEDS:-"0 1 5"}
DATASETS=${DATASETS:-"skin40 ISIC2019 NCT_CRC BreaKHis"}
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

for SEED in $SEEDS; do
    for IN_DATASET in $DATASETS; do
        echo "=== CHILD on ${IN_DATASET} (seed=${SEED}) ==="
        python -m child.eval --config "$CONFIG" \
            --in_dataset "$IN_DATASET" \
            --gpu "$GPU_ID" \
            --seed "$SEED" \
            --timestamp "$TIMESTAMP" \
            --info "CHILD multiple seeds"
    done
done
