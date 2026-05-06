#!/usr/bin/env bash
set -euo pipefail

ROOT=/data/users/zhangzhengjie/krakencoder_migration/New_krakencoder
REMOTE=${REMOTE:-n10}
EPOCHS=${EPOCHS:-200}
PATIENCE=${PATIENCE:-0}
MIN_DELTA=${MIN_DELTA:-0.0001}
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

ssh "$REMOTE" "cd '$ROOT' && EPOCHS='$EPOCHS' PATIENCE='$PATIENCE' MIN_DELTA='$MIN_DELTA' CUDA_VISIBLE_DEVICES='$CUDA_VISIBLE_DEVICES' '$ROOT/scripts/train_hcp19_outputaware_medium_full200_compare.sh'"
