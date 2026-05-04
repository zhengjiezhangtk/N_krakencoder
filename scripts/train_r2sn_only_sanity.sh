#!/usr/bin/env bash
set -euo pipefail

# Sanity check 1:
# Train only the 4 R2SN flavors with a deterministic latent.
# This should be the easiest case for the new model to learn.

ROOT=/gpfs/userdata/zjzhang/krakencoder/New_krakencoder
DATA_DIR=/gpfs/userdata/zjzhang/krakencoder/krakencoder/example_data/split_fields/true_data/common_filtered
SUBJECT_FILE=${DATA_DIR}/results_encoded/subject_splits_20260106.mat
PYTHON=/share/home/zjzhang/.conda/envs/krakencoder/bin/python

RUN_ID=$(date +%Y%m%d_%H%M%S)
OUT_DIR=${ROOT}/results/r2sn_only_sanity_${RUN_ID}
LOG_DIR=${ROOT}/log

mkdir -p "$LOG_DIR"
cd "$ROOT"

echo "Output directory: $OUT_DIR"
echo "Host: $(hostname)"
"$PYTHON" - <<'PY'
import torch
print("torch", torch.__version__)
print("cuda_available", torch.cuda.is_available())
print("cuda_count", torch.cuda.device_count())
PY

"$PYTHON" -m newkraken.train \
    --inputdata \
        R2SN_fs86=${DATA_DIR}/all_subjects_FS86_R2SN.mat \
        R2SN_shen268=${DATA_DIR}/all_subjects_Shen268_R2SN.mat \
        R2SN_coco439=${DATA_DIR}/all_subjects_CoCo439_R2SN.mat \
        R2SN_bna274=${DATA_DIR}/all_subjects_BNA274_R2SN.mat \
    --subjectfile "$SUBJECT_FILE" \
    --outputdir "$OUT_DIR" \
    --pca-dim 256 \
    --latent-dim 128 \
    --hidden-dims 256 \
    --epochs 100 \
    --batch-size 64 \
    --dropout 0.1 \
    --deterministic \
    --kl-weight 0 \
    --contrastive-weight 0.5 \
    --temperature 0.1 2>&1 | tee "${LOG_DIR}/train_r2sn_only_sanity_${RUN_ID}.log"

"$PYTHON" -m newkraken.evaluate \
    --checkpoint "${OUT_DIR}/newkraken_checkpoint.pt" \
    --inputdata \
        R2SN_fs86=${DATA_DIR}/all_subjects_FS86_R2SN.mat \
        R2SN_shen268=${DATA_DIR}/all_subjects_Shen268_R2SN.mat \
        R2SN_coco439=${DATA_DIR}/all_subjects_CoCo439_R2SN.mat \
        R2SN_bna274=${DATA_DIR}/all_subjects_BNA274_R2SN.mat \
    --subjectfile "$SUBJECT_FILE" \
    --split test \
    --fusioninclude fusionR2SN=R2SN \
    --outputname all \
    --fusionnorm \
    --csv "${OUT_DIR}/fusion_r2sn_test.csv" 2>&1 | tee "${LOG_DIR}/eval_r2sn_only_sanity_${RUN_ID}.log"

"${ROOT}/scripts/summarize_fusion_csv.sh" "${OUT_DIR}/fusion_r2sn_test.csv" | tee "${OUT_DIR}/summary.txt"

echo "Finished R2SN-only sanity run: $OUT_DIR"
