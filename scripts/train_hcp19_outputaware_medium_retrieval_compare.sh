#!/usr/bin/env bash
set -euo pipefail

# Medium 19-flavor run with retrieval-aware checkpointing.
# Compares last, best validation-loss, and best validation-retrieval checkpoints.

ROOT=/gpfs/userdata/zjzhang/krakencoder/New_krakencoder
DATA_DIR=/gpfs/userdata/zjzhang/krakencoder/krakencoder/example_data/split_fields/true_data/common_filtered
SUBJECT_FILE=${DATA_DIR}/results_encoded/subject_splits_20260106.mat
PYTHON=/share/home/zjzhang/.conda/envs/krakencoder/bin/python

EPOCHS=${EPOCHS:-200}
PATIENCE=${PATIENCE:-0}
MIN_DELTA=${MIN_DELTA:-0.0001}
RETRIEVAL_EVAL_EVERY=${RETRIEVAL_EVAL_EVERY:-5}
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

RUN_ID=$(date +%Y%m%d_%H%M%S)
OUT_DIR=${ROOT}/results/hcp19_outputaware_medium_retrieval_compare_${RUN_ID}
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

mkdir -p "$LOG_DIR"
cd "$ROOT"

echo "Output directory: $OUT_DIR"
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
    --kl-weight 0 \
    --contrastive-weight 0.5 \
    --temperature 0.1 \
    --retrieval-checkpoint \
    --retrieval-eval-every "$RETRIEVAL_EVAL_EVERY" \
    --retrieval-fusioninclude fusionOrig15=FC,SC fusionR2SN=R2SN \
    --retrieval-output-map fusionOrig15=FC,SC fusionR2SN=R2SN \
    2>&1 | tee "${LOG_DIR}/train_hcp19_outputaware_medium_retrieval_compare_${RUN_ID}.log"

for CHECKPOINT_NAME in last bestval bestretrieval; do
    if [ "$CHECKPOINT_NAME" = last ]; then
        CHECKPOINT_FILE=${OUT_DIR}/newkraken_checkpoint.pt
    elif [ "$CHECKPOINT_NAME" = bestval ]; then
        CHECKPOINT_FILE=${OUT_DIR}/newkraken_best.pt
    else
        CHECKPOINT_FILE=${OUT_DIR}/newkraken_best_retrieval.pt
    fi

    "$PYTHON" -m newkraken.evaluate \
        --checkpoint "$CHECKPOINT_FILE" \
        --inputdata "${INPUTDATA[@]}" \
        --subjectfile "$SUBJECT_FILE" \
        --split test \
        --fusioninclude fusionAll=all fusionOrig15=FC,SC fusionR2SN=R2SN \
        --outputname all \
        --fusionnorm \
        --csv "${OUT_DIR}/fusion_${CHECKPOINT_NAME}_grouped_test.csv" 2>&1 | tee "${LOG_DIR}/eval_hcp19_${CHECKPOINT_NAME}_grouped_retrieval_compare_${RUN_ID}.log"

    "${ROOT}/scripts/summarize_fusion_csv.sh" "${OUT_DIR}/fusion_${CHECKPOINT_NAME}_grouped_test.csv" | tee "${OUT_DIR}/summary_${CHECKPOINT_NAME}_grouped.txt"

    "$PYTHON" -m newkraken.evaluate \
        --checkpoint "$CHECKPOINT_FILE" \
        --inputdata "${INPUTDATA[@]}" \
        --subjectfile "$SUBJECT_FILE" \
        --split test \
        --fusioninclude fusionOrig15=FC,SC fusionR2SN=R2SN \
        --outputname all \
        --fusionnorm \
        --output-aware \
        --csv "${OUT_DIR}/fusion_${CHECKPOINT_NAME}_outputaware_test.csv" 2>&1 | tee "${LOG_DIR}/eval_hcp19_${CHECKPOINT_NAME}_outputaware_retrieval_compare_${RUN_ID}.log"

    "${ROOT}/scripts/summarize_fusion_csv.sh" "${OUT_DIR}/fusion_${CHECKPOINT_NAME}_outputaware_test.csv" | tee "${OUT_DIR}/summary_${CHECKPOINT_NAME}_outputaware.txt"
done

"${ROOT}/scripts/inspect_hcp19_outputaware_retrieval_compare_result.sh" "$OUT_DIR" | tee "${OUT_DIR}/summary.txt"

echo "Finished retrieval-aware checkpoint comparison run: $OUT_DIR"
