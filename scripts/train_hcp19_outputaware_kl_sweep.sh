#!/usr/bin/env bash
set -euo pipefail

# Sweep small KL weights while keeping the current retrieval-aware baseline fixed.

ROOT=/data/users/zhangzhengjie/krakencoder_migration/New_krakencoder
DATA_DIR=/data/users/zhangzhengjie/krakencoder_migration/data/common_filtered
SUBJECT_FILE=${DATA_DIR}/results_encoded/subject_splits_20260106.mat
PYTHON=/home/zhangzhengjie/.conda/envs/krakencoder/bin/python

KL_WEIGHTS=${KL_WEIGHTS:-"1e-6 1e-5 1e-4"}
BASELINE_RESULT=${BASELINE_RESULT:-${ROOT}/results/hcp19_outputaware_medium_retrieval_compare_20260504_214142}
EPOCHS=${EPOCHS:-200}
PATIENCE=${PATIENCE:-0}
MIN_DELTA=${MIN_DELTA:-0.0001}
RETRIEVAL_EVAL_EVERY=${RETRIEVAL_EVAL_EVERY:-5}
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

RUN_ID=$(date +%Y%m%d_%H%M%S)
SWEEP_DIR=${ROOT}/results/hcp19_outputaware_kl_sweep_${RUN_ID}
LOG_DIR=${ROOT}/log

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

export CUDA_VISIBLE_DEVICES
export PYTHONUNBUFFERED=1

mkdir -p "$SWEEP_DIR" "$LOG_DIR"
cd "$ROOT"

echo "Sweep directory: $SWEEP_DIR"
echo "Baseline result: $BASELINE_RESULT"
echo "KL weights: $KL_WEIGHTS"
echo "Host: $(hostname)"
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
"$PYTHON" - <<'PY'
import torch
print("torch", torch.__version__)
print("cuda_available", torch.cuda.is_available())
print("cuda_count", torch.cuda.device_count())
if torch.cuda.is_available():
    print("cuda_device", torch.cuda.get_device_name(0))
PY

for KL_WEIGHT in $KL_WEIGHTS; do
    KL_TAG=$(printf "%s" "$KL_WEIGHT" | sed 's/+//g; s/-/m/g; s/\\./p/g')
    OUT_DIR=${SWEEP_DIR}/kl_${KL_TAG}
    echo ""
    echo "===== KL_WEIGHT=$KL_WEIGHT OUT_DIR=$OUT_DIR ====="

    "$PYTHON" -m newkraken.train \
        --inputdata "${INPUTDATA[@]}" \
        --subjectfile "$SUBJECT_FILE" \
        --outputdir "$OUT_DIR" \
        --pca-dim 256 \
        --latent-dim 128 \
        --hidden-dims 256 \
        --epochs "$EPOCHS" \
        --patience "$PATIENCE" \
        --min-delta "$MIN_DELTA" \
        --batch-size 64 \
        --dropout 0.1 \
        --deterministic \
        --kl-weight "$KL_WEIGHT" \
        --contrastive-weight 0.5 \
        --temperature 0.1 \
        --retrieval-checkpoint \
        --retrieval-eval-every "$RETRIEVAL_EVAL_EVERY" \
        --retrieval-fusioninclude fusionOrig15=FC,SC fusionR2SN=R2SN \
        --retrieval-output-map fusionOrig15=FC,SC fusionR2SN=R2SN \
        2>&1 | tee "${LOG_DIR}/train_hcp19_outputaware_kl_${KL_TAG}_${RUN_ID}.log"

    "$PYTHON" -m newkraken.evaluate \
        --checkpoint "${OUT_DIR}/newkraken_best_retrieval.pt" \
        --inputdata "${INPUTDATA[@]}" \
        --subjectfile "$SUBJECT_FILE" \
        --split test \
        --fusioninclude fusionAll=all fusionOrig15=FC,SC fusionR2SN=R2SN \
        --outputname all \
        --fusionnorm \
        --csv "${OUT_DIR}/fusion_bestretrieval_grouped_test.csv" 2>&1 | tee "${LOG_DIR}/eval_hcp19_kl_${KL_TAG}_grouped_${RUN_ID}.log"

    "${ROOT}/scripts/summarize_fusion_csv.sh" "${OUT_DIR}/fusion_bestretrieval_grouped_test.csv" | tee "${OUT_DIR}/summary_bestretrieval_grouped.txt"

    "$PYTHON" -m newkraken.evaluate \
        --checkpoint "${OUT_DIR}/newkraken_best_retrieval.pt" \
        --inputdata "${INPUTDATA[@]}" \
        --subjectfile "$SUBJECT_FILE" \
        --split test \
        --fusioninclude fusionOrig15=FC,SC fusionR2SN=R2SN \
        --outputname all \
        --fusionnorm \
        --output-aware \
        --csv "${OUT_DIR}/fusion_bestretrieval_outputaware_test.csv" 2>&1 | tee "${LOG_DIR}/eval_hcp19_kl_${KL_TAG}_outputaware_${RUN_ID}.log"

    "${ROOT}/scripts/summarize_fusion_csv.sh" "${OUT_DIR}/fusion_bestretrieval_outputaware_test.csv" | tee "${OUT_DIR}/summary_bestretrieval_outputaware.txt"
done

"${ROOT}/scripts/inspect_hcp19_outputaware_kl_sweep_result.sh" "$SWEEP_DIR" "$BASELINE_RESULT" | tee "${SWEEP_DIR}/summary.txt"

echo "Finished KL sweep: $SWEEP_DIR"
