#!/usr/bin/env bash
set -euo pipefail

REPO=/data/users/zhangzhengjie/krakencoder_migration/New_krakencoder
PYTHON=${PYTHON:-/home/zhangzhengjie/.conda/envs/krakencoder/bin/python}
RESULTDIR=${RESULTDIR:-$REPO/results/hcp19_outputaware_medium_retrieval_compare_20260504_214142}

cd "$REPO"

"$PYTHON" scripts/analyze_newkraken_training.py \
  --resultdir "$RESULTDIR" \
  --checkpoint-name newkraken_best_retrieval.pt \
  --device cpu \
  "$@"
