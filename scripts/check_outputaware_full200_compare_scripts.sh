#!/usr/bin/env bash
set -euo pipefail

ROOT=/data/users/zhangzhengjie/krakencoder_migration/New_krakencoder
PYTHON=/home/zhangzhengjie/.conda/envs/krakencoder/bin/python

cd "$ROOT"

"$PYTHON" -m py_compile newkraken/train.py newkraken/evaluate.py
bash -n scripts/train_hcp19_outputaware_medium_full200_compare.sh
bash -n scripts/run_hcp19_outputaware_medium_full200_compare_n10.sh
bash -n scripts/check_outputaware_full200_compare_scripts.sh
bash -n scripts/inspect_hcp19_outputaware_compare_result.sh

echo "full200 compare scripts passed syntax checks"
