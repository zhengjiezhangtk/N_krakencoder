#!/usr/bin/env bash
set -euo pipefail

ROOT=/data/users/zhangzhengjie/krakencoder_migration/New_krakencoder

cd "$ROOT"

git add \
    newkraken/train.py \
    scripts/train_hcp19_outputaware_medium_retrieval_compare.sh \
    scripts/run_hcp19_outputaware_medium_retrieval_compare_n10.sh \
    scripts/check_outputaware_retrieval_compare_scripts.sh \
    scripts/inspect_hcp19_outputaware_retrieval_compare_result.sh \
    scripts/smoke_retrieval_checkpoint.sh \
    scripts/commit_retrieval_checkpoint.sh

git commit -m "Add retrieval-aware checkpoint selection"
