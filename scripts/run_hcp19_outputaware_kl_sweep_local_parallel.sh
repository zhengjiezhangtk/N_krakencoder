#!/usr/bin/env bash
set -euo pipefail

# Local parallel KL sweep. Each KL value runs on one GPU and writes to one
# shared sweep directory for direct comparison.

ROOT=/data/users/zhangzhengjie/krakencoder_migration/New_krakencoder
DATA_DIR=/data/users/zhangzhengjie/krakencoder_migration/data/common_filtered
SUBJECT_FILE=${DATA_DIR}/results_encoded/subject_splits_20260106.mat
PYTHON=/home/zhangzhengjie/.conda/envs/krakencoder/bin/python
BASELINE_RESULT=${BASELINE_RESULT:-${ROOT}/results/hcp19_outputaware_medium_retrieval_compare_20260504_214142}

KL_WEIGHTS=${KL_WEIGHTS:-"1e-6 1e-5 1e-4"}
GPU_IDS=${GPU_IDS:-"0 1 2"}
EPOCHS=${EPOCHS:-200}
PATIENCE=${PATIENCE:-0}
MIN_DELTA=${MIN_DELTA:-0.0001}
RETRIEVAL_EVAL_EVERY=${RETRIEVAL_EVAL_EVERY:-5}

RUN_ID=$(date +%Y%m%d_%H%M%S)
SWEEP_DIR=${ROOT}/results/hcp19_outputaware_kl_sweep_${RUN_ID}
LOG_DIR=${ROOT}/log

read -r -a KL_WEIGHT_LIST <<< "$KL_WEIGHTS"
read -r -a GPU_ID_LIST <<< "$GPU_IDS"

if [ "${#GPU_ID_LIST[@]}" -lt "${#KL_WEIGHT_LIST[@]}" ]; then
    echo "Need at least one GPU id per KL weight" >&2
    echo "KL_WEIGHTS=$KL_WEIGHTS" >&2
    echo "GPU_IDS=$GPU_IDS" >&2
    exit 2
fi

INPUTDATA=(
    FCcorr_fs86_hpf=${DATA_DIR}/all_subjects_FS86_FC4.mat
    FCcorr_fs86_hpfgsr=${DATA_DIR}/all_subjects_FS86_FCGSR.mat
    FCpcorr_fs86_hpf=${DATA_DIR}/all_subjects_FS86_FCpcorr.mat
    FCcorr_shen268_hpf=${DATA_DIR}/all_subjects_Shen268_FC4.mat
    FCcorr_shen268_hpfgsr=${DATA_DIR}/all_subjects_Shen268_FCGSR.mat
    FCpcorr_shen268_hpf=${DATA_DIR}/all_subjects_Shen268_FCpcorr.mat
    FCcorr_coco439_hpf=${DATA_DIR}/all_subjects_CoCo439_FC4.mat
    FCcorr_coco439_hpfgsr=${DATA_DIR}/all_subjects_CoCo439_FCGSR.mat
    FCpcorr_coco439_hpf=${DATA_DIR}/all_subjects_CoCo439_FCpcorr.mat
    SCsdstream_fs86_volnorm=${DATA_DIR}/connectome_det_FS86_normalized.mat
    SCifod2act_fs86_volnorm=${DATA_DIR}/connectome_prob_FS86_normalized.mat
    SCsdstream_shen268_volnorm=${DATA_DIR}/connectome_det_Shen268_normalized.mat
    SCifod2act_shen268_volnorm=${DATA_DIR}/connectome_prob_Shen268_normalized.mat
    SCsdstream_coco439_volnorm=${DATA_DIR}/connectome_det_Coco439_normalized.mat
    SCifod2act_coco439_volnorm=${DATA_DIR}/connectome_prob_Coco439_normalized.mat
    R2SN_fs86=${DATA_DIR}/all_subjects_FS86_R2SN.mat
    R2SN_shen268=${DATA_DIR}/all_subjects_Shen268_R2SN.mat
    R2SN_coco439=${DATA_DIR}/all_subjects_CoCo439_R2SN.mat
    R2SN_bna274=${DATA_DIR}/all_subjects_BNA274_R2SN.mat
)

kl_tag() {
    local tag=$1
    tag=${tag//+/}
    tag=${tag//-/m}
    tag=${tag//./p}
    printf "%s" "$tag"
}

run_one() {
    local kl_weight=$1
    local gpu_id=$2
    local tag=$3
    local out_dir=${SWEEP_DIR}/kl_${tag}

    export CUDA_VISIBLE_DEVICES=$gpu_id
    export PYTHONUNBUFFERED=1

    echo "KL_WEIGHT=$kl_weight"
    echo "OUT_DIR=$out_dir"
    echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
    "$PYTHON" - <<'PY'
import torch
print("torch", torch.__version__)
print("cuda_available", torch.cuda.is_available())
print("cuda_count", torch.cuda.device_count())
if torch.cuda.is_available():
    print("cuda_device", torch.cuda.get_device_name(0))
PY

    "$PYTHON" -m newkraken.train \
        --inputdata "${INPUTDATA[@]}" \
        --subjectfile "$SUBJECT_FILE" \
        --outputdir "$out_dir" \
        --pca-dim 256 \
        --latent-dim 128 \
        --hidden-dims 256 \
        --epochs "$EPOCHS" \
        --patience "$PATIENCE" \
        --min-delta "$MIN_DELTA" \
        --batch-size 64 \
        --dropout 0.1 \
        --deterministic \
        --kl-weight "$kl_weight" \
        --contrastive-weight 0.5 \
        --temperature 0.1 \
        --retrieval-checkpoint \
        --retrieval-eval-every "$RETRIEVAL_EVAL_EVERY" \
        --retrieval-fusioninclude fusionOrig15=FC,SC fusionR2SN=R2SN \
        --retrieval-output-map fusionOrig15=FC,SC fusionR2SN=R2SN \
        2>&1 | tee "${LOG_DIR}/train_hcp19_outputaware_kl_${tag}_${RUN_ID}.log"

    "$PYTHON" -m newkraken.evaluate \
        --checkpoint "${out_dir}/newkraken_best_retrieval.pt" \
        --inputdata "${INPUTDATA[@]}" \
        --subjectfile "$SUBJECT_FILE" \
        --split test \
        --fusioninclude fusionAll=all fusionOrig15=FC,SC fusionR2SN=R2SN \
        --outputname all \
        --fusionnorm \
        --csv "${out_dir}/fusion_bestretrieval_grouped_test.csv" \
        2>&1 | tee "${LOG_DIR}/eval_hcp19_kl_${tag}_grouped_${RUN_ID}.log"

    "${ROOT}/scripts/summarize_fusion_csv.sh" \
        "${out_dir}/fusion_bestretrieval_grouped_test.csv" \
        | tee "${out_dir}/summary_bestretrieval_grouped.txt"

    "$PYTHON" -m newkraken.evaluate \
        --checkpoint "${out_dir}/newkraken_best_retrieval.pt" \
        --inputdata "${INPUTDATA[@]}" \
        --subjectfile "$SUBJECT_FILE" \
        --split test \
        --fusioninclude fusionOrig15=FC,SC fusionR2SN=R2SN \
        --outputname all \
        --fusionnorm \
        --output-aware \
        --csv "${out_dir}/fusion_bestretrieval_outputaware_test.csv" \
        2>&1 | tee "${LOG_DIR}/eval_hcp19_kl_${tag}_outputaware_${RUN_ID}.log"

    "${ROOT}/scripts/summarize_fusion_csv.sh" \
        "${out_dir}/fusion_bestretrieval_outputaware_test.csv" \
        | tee "${out_dir}/summary_bestretrieval_outputaware.txt"
}

mkdir -p "$SWEEP_DIR" "$LOG_DIR"
cd "$ROOT"

echo "Parallel KL sweep directory: $SWEEP_DIR"
echo "Baseline result: $BASELINE_RESULT"
echo "KL weights: $KL_WEIGHTS"
echo "GPU ids: $GPU_IDS"
echo "EPOCHS=$EPOCHS"
echo "PATIENCE=$PATIENCE"
echo "MIN_DELTA=$MIN_DELTA"
echo "RETRIEVAL_EVAL_EVERY=$RETRIEVAL_EVAL_EVERY"
echo "Host: $(hostname)"

pids=()
labels=()
for i in "${!KL_WEIGHT_LIST[@]}"; do
    kl_weight=${KL_WEIGHT_LIST[$i]}
    gpu_id=${GPU_ID_LIST[$i]}
    tag=$(kl_tag "$kl_weight")
    job_log=${LOG_DIR}/run_hcp19_outputaware_kl_${tag}_${RUN_ID}.log
    labels+=("kl_${tag}")
    echo "Launching kl_${tag} on GPU ${gpu_id}; job log: ${job_log}"
    run_one "$kl_weight" "$gpu_id" "$tag" > "$job_log" 2>&1 &
    pids+=("$!")
done

status=0
for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then
        echo "${labels[$i]} finished"
    else
        echo "${labels[$i]} failed" >&2
        status=1
    fi
done

"${ROOT}/scripts/inspect_hcp19_outputaware_kl_sweep_result.sh" \
    "$SWEEP_DIR" "$BASELINE_RESULT" \
    | tee "${SWEEP_DIR}/summary.txt"

echo "Finished parallel KL sweep: $SWEEP_DIR"
exit "$status"
