#!/usr/bin/env bash
# Baselines of Table 1: base detectors WITHOUT human feedback.
# Note: "OODD" reads pre-computed features/scores from ./cache (see README);
#       "DCAC" is not implemented in this repository.
# Run from the repository root:  bash scripts/run_baselines.sh
set -e

CONFIG=configs/baseline.yaml
GPU_ID=${GPU_ID:-0}
SEED=${SEED:-5}
DATASETS=${DATASETS:-"skin40 ISIC2019 NCT_CRC BreaKHis"}
SCORES=${SCORES:-"msp energy react logitGap CADRef ash-s online_RTL OODD"}
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

for SCORE in $SCORES; do
    for IN_DATASET in $DATASETS; do
        echo "=== ${SCORE} on ${IN_DATASET} (no human feedback) ==="
        python -m child.eval --config "$CONFIG" \
            --score "$SCORE" \
            --in_dataset "$IN_DATASET" \
            --gpu "$GPU_ID" \
            --seed "$SEED" \
            --timestamp "$TIMESTAMP" \
            --info "baseline without human feedback"
    done
done
