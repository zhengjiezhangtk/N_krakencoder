#!/usr/bin/env bash
set -euo pipefail

ROOT=/data/users/zhangzhengjie/krakencoder_migration/New_krakencoder

EPOCHS=${EPOCHS:-120}
PATIENCE=${PATIENCE:-20}
MIN_DELTA=${MIN_DELTA:-0.0005}
RETRIEVAL_EVAL_EVERY=${RETRIEVAL_EVAL_EVERY:-5}
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

cd "$ROOT"

EPOCHS="$EPOCHS" \
PATIENCE="$PATIENCE" \
MIN_DELTA="$MIN_DELTA" \
RETRIEVAL_EVAL_EVERY="$RETRIEVAL_EVAL_EVERY" \
CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" \
"$ROOT/scripts/train_hcp19_outputaware_medium_retrieval_compare.sh"
