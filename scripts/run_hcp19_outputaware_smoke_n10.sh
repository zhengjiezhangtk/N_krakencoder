#!/usr/bin/env bash
set -euo pipefail

ROOT=/data/users/zhangzhengjie/krakencoder_migration/New_krakencoder
REMOTE=${REMOTE:-n10}
EPOCHS=${EPOCHS:-10}
PATIENCE=${PATIENCE:-3}
MIN_DELTA=${MIN_DELTA:-0.0001}

ssh "$REMOTE" "cd '$ROOT' && EPOCHS='$EPOCHS' PATIENCE='$PATIENCE' MIN_DELTA='$MIN_DELTA' '$ROOT/scripts/train_hcp19_outputaware_smoke.sh'"
