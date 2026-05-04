#!/usr/bin/env bash
set -euo pipefail

# Medium 19-flavor run after R2SN-only and original15-only sanity checks pass.
# Uses deterministic latent training and evaluates grouped fusion:
# fusionAll=all, fusionOrig15=FC+SC, fusionR2SN=R2SN.

ROOT=/gpfs/userdata/zjzhang/krakencoder/New_krakencoder
DATA_DIR=/gpfs/userdata/zjzhang/krakencoder/krakencoder/example_data/split_fields/true_data/common_filtered
SUBJECT_FILE=${DATA_DIR}/results_encoded/subject_splits_20260106.mat
PYTHON=/share/home/zjzhang/.conda/envs/krakencoder/bin/python

RUN_ID=$(date +%Y%m%d_%H%M%S)
OUT_DIR=${ROOT}/results/hcp19_grouped_medium_${RUN_ID}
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
        FCcorr_fs86_hpf=${DATA_DIR}/all_subjects_FS86_FC4.mat \
        FCcorr_fs86_hpfgsr=${DATA_DIR}/all_subjects_FS86_FCGSR.mat \
        FCpcorr_fs86_hpf=${DATA_DIR}/all_subjects_FS86_FCpcorr.mat \
        FCcorr_shen268_hpf=${DATA_DIR}/all_subjects_Shen268_FC4.mat \
        FCcorr_shen268_hpfgsr=${DATA_DIR}/all_subjects_Shen268_FCGSR.mat \
        FCpcorr_shen268_hpf=${DATA_DIR}/all_subjects_Shen268_FCpcorr.mat \
        FCcorr_coco439_hpf=${DATA_DIR}/all_subjects_CoCo439_FC4.mat \
        FCcorr_coco439_hpfgsr=${DATA_DIR}/all_subjects_CoCo439_FCGSR.mat \
        FCpcorr_coco439_hpf=${DATA_DIR}/all_subjects_CoCo439_FCpcorr.mat \
        SCsdstream_fs86_volnorm=${DATA_DIR}/connectome_det_FS86_normalized.mat \
        SCifod2act_fs86_volnorm=${DATA_DIR}/connectome_prob_FS86_normalized.mat \
        SCsdstream_shen268_volnorm=${DATA_DIR}/connectome_det_Shen268_normalized.mat \
        SCifod2act_shen268_volnorm=${DATA_DIR}/connectome_prob_Shen268_normalized.mat \
        SCsdstream_coco439_volnorm=${DATA_DIR}/connectome_det_Coco439_normalized.mat \
        SCifod2act_coco439_volnorm=${DATA_DIR}/connectome_prob_Coco439_normalized.mat \
        R2SN_fs86=${DATA_DIR}/all_subjects_FS86_R2SN.mat \
        R2SN_shen268=${DATA_DIR}/all_subjects_Shen268_R2SN.mat \
        R2SN_coco439=${DATA_DIR}/all_subjects_CoCo439_R2SN.mat \
        R2SN_bna274=${DATA_DIR}/all_subjects_BNA274_R2SN.mat \
    --subjectfile "$SUBJECT_FILE" \
    --outputdir "$OUT_DIR" \
    --pca-dim 256 \
    --latent-dim 128 \
    --hidden-dims 256 \
    --epochs 200 \
    --batch-size 64 \
    --dropout 0.1 \
    --deterministic \
    --kl-weight 0 \
    --contrastive-weight 0.5 \
    --temperature 0.1 2>&1 | tee "${LOG_DIR}/train_hcp19_grouped_medium_${RUN_ID}.log"

"$PYTHON" -m newkraken.evaluate \
    --checkpoint "${OUT_DIR}/newkraken_checkpoint.pt" \
    --inputdata \
        FCcorr_fs86_hpf=${DATA_DIR}/all_subjects_FS86_FC4.mat \
        FCcorr_fs86_hpfgsr=${DATA_DIR}/all_subjects_FS86_FCGSR.mat \
        FCpcorr_fs86_hpf=${DATA_DIR}/all_subjects_FS86_FCpcorr.mat \
        FCcorr_shen268_hpf=${DATA_DIR}/all_subjects_Shen268_FC4.mat \
        FCcorr_shen268_hpfgsr=${DATA_DIR}/all_subjects_Shen268_FCGSR.mat \
        FCpcorr_shen268_hpf=${DATA_DIR}/all_subjects_Shen268_FCpcorr.mat \
        FCcorr_coco439_hpf=${DATA_DIR}/all_subjects_CoCo439_FC4.mat \
        FCcorr_coco439_hpfgsr=${DATA_DIR}/all_subjects_CoCo439_FCGSR.mat \
        FCpcorr_coco439_hpf=${DATA_DIR}/all_subjects_CoCo439_FCpcorr.mat \
        SCsdstream_fs86_volnorm=${DATA_DIR}/connectome_det_FS86_normalized.mat \
        SCifod2act_fs86_volnorm=${DATA_DIR}/connectome_prob_FS86_normalized.mat \
        SCsdstream_shen268_volnorm=${DATA_DIR}/connectome_det_Shen268_normalized.mat \
        SCifod2act_shen268_volnorm=${DATA_DIR}/connectome_prob_Shen268_normalized.mat \
        SCsdstream_coco439_volnorm=${DATA_DIR}/connectome_det_Coco439_normalized.mat \
        SCifod2act_coco439_volnorm=${DATA_DIR}/connectome_prob_Coco439_normalized.mat \
        R2SN_fs86=${DATA_DIR}/all_subjects_FS86_R2SN.mat \
        R2SN_shen268=${DATA_DIR}/all_subjects_Shen268_R2SN.mat \
        R2SN_coco439=${DATA_DIR}/all_subjects_CoCo439_R2SN.mat \
        R2SN_bna274=${DATA_DIR}/all_subjects_BNA274_R2SN.mat \
    --subjectfile "$SUBJECT_FILE" \
    --split test \
    --fusioninclude fusionAll=all fusionOrig15=FC,SC fusionR2SN=R2SN \
    --outputname all \
    --fusionnorm \
    --csv "${OUT_DIR}/fusion_grouped_test.csv" 2>&1 | tee "${LOG_DIR}/eval_hcp19_grouped_medium_${RUN_ID}.log"

"${ROOT}/scripts/summarize_fusion_csv.sh" "${OUT_DIR}/fusion_grouped_test.csv" | tee "${OUT_DIR}/summary.txt"

echo "Finished 19-flavor grouped medium run: $OUT_DIR"
