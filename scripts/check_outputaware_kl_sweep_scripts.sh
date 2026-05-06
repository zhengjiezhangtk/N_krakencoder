#!/usr/bin/env bash
set -euo pipefail

ROOT=/data/users/zhangzhengjie/krakencoder_migration/New_krakencoder
PYTHON=/home/zhangzhengjie/.conda/envs/krakencoder/bin/python

cd "$ROOT"

"$PYTHON" -m py_compile newkraken/train.py newkraken/evaluate.py
bash -n scripts/train_hcp19_outputaware_kl_sweep.sh
bash -n scripts/run_hcp19_outputaware_kl_sweep_n10.sh
bash -n scripts/wait_and_run_hcp19_outputaware_kl_sweep_n10.sh
bash -n scripts/check_outputaware_kl_sweep_scripts.sh
bash -n scripts/inspect_hcp19_outputaware_kl_sweep_result.sh

echo "KL sweep scripts passed syntax checks"
