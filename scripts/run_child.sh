#!/usr/bin/env bash
# Main experiment: CHILD on top of the OODD detector (Table 1, "OODD++Ours").
# Run from the repository root:  bash scripts/run_child.sh
set -e

CONFIG=configs/child.yaml
GPU_ID=${GPU_ID:-0}
SEED=${SEED:-5}
DATASETS=${DATASETS:-"skin40 ISIC2019 NCT_CRC BreaKHis"}
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

for IN_DATASET in $DATASETS; do
    echo "=== CHILD on ${IN_DATASET} ==="
    python -m child.eval --config "$CONFIG" \
        --in_dataset "$IN_DATASET" \
        --gpu "$GPU_ID" \
        --seed "$SEED" \
        --timestamp "$TIMESTAMP" \
        --info "CHILD main results"
done
