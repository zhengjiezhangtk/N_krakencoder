#!/usr/bin/env bash
set -euo pipefail

ROOT=/data/users/zhangzhengjie/krakencoder_migration/New_krakencoder

cd "$ROOT"

git add \
    newkraken/train.py \
    newkraken/evaluate.py \
    scripts/summarize_fusion_csv.sh \
    scripts/train_hcp19_outputaware_smoke.sh \
    scripts/run_hcp19_outputaware_smoke_n10.sh \
    scripts/train_hcp19_outputaware_medium.sh \
    scripts/run_hcp19_outputaware_medium_n10.sh \
    scripts/check_outputaware_medium_scripts.sh \
    scripts/inspect_hcp19_outputaware_result.sh \
    scripts/train_hcp19_outputaware_medium_full200_compare.sh \
    scripts/run_hcp19_outputaware_medium_full200_compare_n10.sh \
    scripts/check_outputaware_full200_compare_scripts.sh \
    scripts/inspect_hcp19_outputaware_compare_result.sh \
    scripts/commit_outputaware_baseline.sh

git commit -m "Add output-aware checkpointing and comparison scripts"
