#!/usr/bin/env bash
# Train the ID classifiers (ResNet-50, cross-entropy) used by all experiments.
#
# Two augmentation recipes are used, matching the released checkpoints:
#   dermoscopy - ISIC-4  (vertical flips, ColorJitter, RandAugment; batch 128, lr 5e-4)
#   general    - Skin-40, BreakHis, NCT-CRC (Cutout; batch 64, lr 1e-3)
#
# Weights are written to ./result/classification/<dataset>/<timestamp>/trained_weights
# (plus a /splitN sub-directory for the split benchmarks) and are picked up by
# child.eval via ./result/classification/<dataset>/best/trained_weights[/splitN].
#
# Run from the repository root:  bash scripts/train_classifier.sh
set -e

GPU_ID=${GPU_ID:-0}
EPOCHS=${EPOCHS:-120}

echo "=== ISIC2019 (dermoscopy recipe) ==="
python -m child.train --dataset ISIC2019 --recipe dermoscopy \
    --data-dir ./data \
    --local-weight-path checkpoints/resnet50-11ad3fa6.pth \
    --epochs "$EPOCHS" --gpu "$GPU_ID"

for DATASET in skin40 BreaKHis NCT_CRC; do
    echo "=== ${DATASET} (general recipe) ==="
    python -m child.train --dataset "$DATASET" --recipe general \
        --data-dir ./data \
        --local-weight-path checkpoints/resnet50-11ad3fa6.pth \
        --epochs "$EPOCHS" --gpu "$GPU_ID"
done
