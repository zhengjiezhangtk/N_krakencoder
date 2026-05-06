#!/usr/bin/env bash
set -euo pipefail

ROOT=/data/users/zhangzhengjie/krakencoder_migration/New_krakencoder
PYTHON=/home/zhangzhengjie/.conda/envs/krakencoder/bin/python

RUN_ID=$(date +%Y%m%d_%H%M%S)
OUT_DIR=${ROOT}/results/smoke_retrieval_checkpoint_${RUN_ID}

cd "$ROOT"

"$PYTHON" -m newkraken.train \
    --synthetic \
    --outputdir "$OUT_DIR" \
    --pca-dim 16 \
    --latent-dim 8 \
    --hidden-dims 16 \
    --epochs 2 \
    --batch-size 16 \
    --deterministic \
    --kl-weight 0 \
    --contrastive-weight 0.1 \
    --retrieval-checkpoint \
    --retrieval-eval-every 1

test -f "${OUT_DIR}/newkraken_best_retrieval.pt"
echo "retrieval checkpoint smoke passed: $OUT_DIR"
