#!/usr/bin/env bash
set -euo pipefail

ROOT=/data/users/zhangzhengjie/krakencoder_migration/New_krakencoder
REMOTE=${REMOTE:-n10}
MIN_FREE_MIB=${MIN_FREE_MIB:-30000}
SLEEP_SECONDS=${SLEEP_SECONDS:-300}
MAX_WAIT_SECONDS=${MAX_WAIT_SECONDS:-0}
STABLE_CHECKS=${STABLE_CHECKS:-3}
STABLE_SLEEP_SECONDS=${STABLE_SLEEP_SECONDS:-30}

KL_WEIGHTS=${KL_WEIGHTS:-"1e-6 1e-5 1e-4"}
BASELINE_RESULT=${BASELINE_RESULT:-${ROOT}/results/hcp19_outputaware_medium_retrieval_compare_20260504_214142}
EPOCHS=${EPOCHS:-200}
PATIENCE=${PATIENCE:-0}
MIN_DELTA=${MIN_DELTA:-0.0001}
RETRIEVAL_EVAL_EVERY=${RETRIEVAL_EVAL_EVERY:-5}

START_SECONDS=$(date +%s)
while true; do
    GPU_ID=$(ssh "$REMOTE" "nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits" | \
        awk -F, -v min_free="$MIN_FREE_MIB" '{gsub(/ /, "", $1); gsub(/ /, "", $2); if ($2 >= min_free) {print $1; exit}}')
    if [ -n "$GPU_ID" ]; then
        echo "Candidate GPU $GPU_ID on $REMOTE has at least ${MIN_FREE_MIB} MiB free; checking stability"
        stable=1
        for _ in $(seq 1 "$STABLE_CHECKS"); do
            sleep "$STABLE_SLEEP_SECONDS"
            FREE_MIB=$(ssh "$REMOTE" "nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits" | \
                awk -F, -v gpu_id="$GPU_ID" '{gsub(/ /, "", $1); gsub(/ /, "", $2); if ($1 == gpu_id) {print $2; exit}}')
            if [ -z "$FREE_MIB" ] || [ "$FREE_MIB" -lt "$MIN_FREE_MIB" ]; then
                echo "GPU $GPU_ID is no longer stable: free=${FREE_MIB:-NA} MiB"
                stable=0
                break
            fi
            echo "GPU $GPU_ID stability check passed: free=${FREE_MIB} MiB"
        done
        if [ "$stable" -ne 1 ]; then
            GPU_ID=""
        else
            echo "Selected stable GPU $GPU_ID on $REMOTE with at least ${MIN_FREE_MIB} MiB free"
        fi
    fi
    if [ -n "$GPU_ID" ]; then
        REMOTE="$REMOTE" \
        KL_WEIGHTS="$KL_WEIGHTS" \
        BASELINE_RESULT="$BASELINE_RESULT" \
        EPOCHS="$EPOCHS" \
        PATIENCE="$PATIENCE" \
        MIN_DELTA="$MIN_DELTA" \
        RETRIEVAL_EVAL_EVERY="$RETRIEVAL_EVAL_EVERY" \
        CUDA_VISIBLE_DEVICES="$GPU_ID" \
        "$ROOT/scripts/run_hcp19_outputaware_kl_sweep_n10.sh"
        exit 0
    fi
    NOW_SECONDS=$(date +%s)
    ELAPSED_SECONDS=$((NOW_SECONDS - START_SECONDS))
    if [ "$MAX_WAIT_SECONDS" -gt 0 ] && [ "$ELAPSED_SECONDS" -ge "$MAX_WAIT_SECONDS" ]; then
        echo "$(date '+%Y-%m-%d %H:%M:%S') waited ${ELAPSED_SECONDS}s; no GPU on $REMOTE has ${MIN_FREE_MIB} MiB free"
        exit 1
    fi
    echo "$(date '+%Y-%m-%d %H:%M:%S') no GPU on $REMOTE has ${MIN_FREE_MIB} MiB free; sleeping ${SLEEP_SECONDS}s"
    sleep "$SLEEP_SECONDS"
done
