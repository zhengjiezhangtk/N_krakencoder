#!/usr/bin/env bash
set -euo pipefail

# Local parallel fourth sweep focused on compact latent tradeoffs around G3.
# Eight fixed configs run on eight GPUs and write into one shared result dir.

ROOT=/data/users/zhangzhengjie/krakencoder_migration/New_krakencoder
DATA_DIR=/data/users/zhangzhengjie/krakencoder_migration/data/common_filtered
SUBJECT_FILE=${DATA_DIR}/results_encoded/subject_splits_20260106.mat
PYTHON=/home/zhangzhengjie/.conda/envs/krakencoder/bin/python
BASELINE_RESULT=${BASELINE_RESULT:-${ROOT}/results/hcp19_outputaware_third_sweep_20260506_033112/G3_kl1em5_cw1p0_drop0p1_lat384}

GPU_IDS=${GPU_IDS:-"0 1 2 3 4 5 6 7"}
EPOCHS=${EPOCHS:-200}
PATIENCE=${PATIENCE:-0}
MIN_DELTA=${MIN_DELTA:-0.0001}
RETRIEVAL_EVAL_EVERY=${RETRIEVAL_EVAL_EVERY:-5}
DRY_RUN=${DRY_RUN:-0}

RUN_ID=${RUN_ID:-$(date +%Y%m%d_%H%M%S)}
SWEEP_DIR=${SWEEP_DIR:-${ROOT}/results/hcp19_outputaware_fourth_sweep_${RUN_ID}}
LOG_DIR=${ROOT}/log

read -r -a GPU_ID_LIST <<< "$GPU_IDS"

# label|tag|kl_weight|contrastive_weight|dropout|latent_dim
EXPERIMENTS=(
    "A4|kl1em5_cw1p0_drop0p1_lat256|1e-5|1.0|0.1|256"
    "B4|kl1em5_cw1p0_drop0p1_lat320|1e-5|1.0|0.1|320"
    "C4|kl1em5_cw1p0_drop0p1_lat384|1e-5|1.0|0.1|384"
    "D4|kl1em5_cw1p0_drop0p1_lat448|1e-5|1.0|0.1|448"
    "E4|kl1em5_cw1p0_drop0p1_lat512|1e-5|1.0|0.1|512"
    "F4|kl1em5_cw1p0_drop0p05_lat384|1e-5|1.0|0.05|384"
    "G4|kl1em5_cw1p0_drop0p15_lat384|1e-5|1.0|0.15|384"
    "H4|kl1em5_cw0p75_drop0p1_lat384|1e-5|0.75|0.1|384"
)

if [ "${#GPU_ID_LIST[@]}" -lt "${#EXPERIMENTS[@]}" ]; then
    echo "Need at least one GPU id per experiment" >&2
    echo "Experiments: ${#EXPERIMENTS[@]}" >&2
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

print_one_summary() {
    local label=$1
    local result_dir=$2
    local train_summary=${result_dir}/train_summary.json
    local outputaware=${result_dir}/summary_bestretrieval_outputaware.txt
    local grouped=${result_dir}/summary_bestretrieval_grouped.txt

    if [ ! -f "$train_summary" ] || [ ! -f "$outputaware" ] || [ ! -f "$grouped" ]; then
        echo -e "${label}\tMISSING\tMISSING\tMISSING\tMISSING\tMISSING\tMISSING\t${result_dir}"
        return
    fi

    local best_epoch
    best_epoch=$("$PYTHON" - "$train_summary" <<'PY'
import json
import sys
data = json.load(open(sys.argv[1]))
print(data.get("best_retrieval_epoch"))
PY
)

    local val_top1
    val_top1=$("$PYTHON" - "$train_summary" <<'PY'
import json
import sys
data = json.load(open(sys.argv[1]))
value = data.get("best_retrieval_top1acc")
print("NA" if value is None else f"{value:.6f}")
PY
)

    local oa
    oa=$(awk '$1 == "outputAware" && $2 == "all" {print $4 "\t" $5 "\t" $7}' "$outputaware")
    local fa
    fa=$(awk '$1 == "fusionAll" && $2 == "all" {print $4}' "$grouped")
    echo -e "${label}\t${best_epoch}\t${val_top1}\t${oa}\t${fa}\t${result_dir}"
}

write_summary() {
    echo "Sweep directory: $SWEEP_DIR"
    if [ -n "$BASELINE_RESULT" ]; then
        echo "Baseline result: $BASELINE_RESULT"
    fi
    echo ""
    echo -e "label\tbest_retrieval_epoch\tval_retrieval_top1\ttest_outputAware_all_top1\ttest_outputAware_all_top2\ttest_outputAware_avgcorr_resid\ttest_fusionAll_all_top1\tresult_dir"

    if [ -n "$BASELINE_RESULT" ] && [ -d "$BASELINE_RESULT" ]; then
        print_one_summary "third_sweep_G3_best" "$BASELINE_RESULT"
    fi

    local item label tag kl_weight contrastive_weight dropout latent_dim result_dir
    for item in "${EXPERIMENTS[@]}"; do
        IFS="|" read -r label tag kl_weight contrastive_weight dropout latent_dim <<< "$item"
        result_dir=${SWEEP_DIR}/${label}_${tag}
        print_one_summary "${label}_${tag}" "$result_dir"
    done

    echo ""
    echo "Result files"
    find "$SWEEP_DIR" -maxdepth 2 -type f | sort
}

run_one() {
    local label=$1
    local tag=$2
    local kl_weight=$3
    local contrastive_weight=$4
    local dropout=$5
    local latent_dim=$6
    local gpu_id=$7
    local out_dir=${SWEEP_DIR}/${label}_${tag}

    export CUDA_VISIBLE_DEVICES=$gpu_id
    export PYTHONUNBUFFERED=1

    echo "LABEL=$label"
    echo "TAG=$tag"
    echo "OUT_DIR=$out_dir"
    echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
    echo "KL_WEIGHT=$kl_weight"
    echo "CONTRASTIVE_WEIGHT=$contrastive_weight"
    echo "DROPOUT=$dropout"
    echo "LATENT_DIM=$latent_dim"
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
        --latent-dim "$latent_dim" \
        --hidden-dims 256 \
        --epochs "$EPOCHS" \
        --patience "$PATIENCE" \
        --min-delta "$MIN_DELTA" \
        --batch-size 64 \
        --dropout "$dropout" \
        --deterministic \
        --kl-weight "$kl_weight" \
        --contrastive-weight "$contrastive_weight" \
        --temperature 0.1 \
        --retrieval-checkpoint \
        --retrieval-eval-every "$RETRIEVAL_EVAL_EVERY" \
        --retrieval-fusioninclude fusionOrig15=FC,SC fusionR2SN=R2SN \
        --retrieval-output-map fusionOrig15=FC,SC fusionR2SN=R2SN \
        2>&1 | tee "${LOG_DIR}/train_hcp19_outputaware_fourth_sweep_${label}_${tag}_${RUN_ID}.log"

    "$PYTHON" -m newkraken.evaluate \
        --checkpoint "${out_dir}/newkraken_best_retrieval.pt" \
        --inputdata "${INPUTDATA[@]}" \
        --subjectfile "$SUBJECT_FILE" \
        --split test \
        --fusioninclude fusionAll=all fusionOrig15=FC,SC fusionR2SN=R2SN \
        --outputname all \
        --fusionnorm \
        --csv "${out_dir}/fusion_bestretrieval_grouped_test.csv" \
        2>&1 | tee "${LOG_DIR}/eval_hcp19_fourth_sweep_${label}_${tag}_grouped_${RUN_ID}.log"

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
        2>&1 | tee "${LOG_DIR}/eval_hcp19_fourth_sweep_${label}_${tag}_outputaware_${RUN_ID}.log"

    "${ROOT}/scripts/summarize_fusion_csv.sh" \
        "${out_dir}/fusion_bestretrieval_outputaware_test.csv" \
        | tee "${out_dir}/summary_bestretrieval_outputaware.txt"
}

cd "$ROOT"

echo "Fourth sweep directory: $SWEEP_DIR"
echo "Baseline result: $BASELINE_RESULT"
echo "GPU ids: $GPU_IDS"
echo "EPOCHS=$EPOCHS"
echo "PATIENCE=$PATIENCE"
echo "MIN_DELTA=$MIN_DELTA"
echo "RETRIEVAL_EVAL_EVERY=$RETRIEVAL_EVAL_EVERY"
echo "DRY_RUN=$DRY_RUN"
echo "Host: $(hostname)"
echo ""
echo -e "label\ttag\tgpu\tkl_weight\tcontrastive_weight\tdropout\tlatent_dim\tout_dir"

for i in "${!EXPERIMENTS[@]}"; do
    IFS="|" read -r label tag kl_weight contrastive_weight dropout latent_dim <<< "${EXPERIMENTS[$i]}"
    echo -e "${label}\t${tag}\t${GPU_ID_LIST[$i]}\t${kl_weight}\t${contrastive_weight}\t${dropout}\t${latent_dim}\t${SWEEP_DIR}/${label}_${tag}"
done

if [ "$DRY_RUN" = "1" ]; then
    echo ""
    echo "DRY_RUN=1: not creating result directories, not launching training, not running evaluation."
    exit 0
fi

mkdir -p "$SWEEP_DIR" "$LOG_DIR"

pids=()
labels=()
for i in "${!EXPERIMENTS[@]}"; do
    IFS="|" read -r label tag kl_weight contrastive_weight dropout latent_dim <<< "${EXPERIMENTS[$i]}"
    gpu_id=${GPU_ID_LIST[$i]}
    job_log=${LOG_DIR}/run_hcp19_outputaware_fourth_sweep_${label}_${tag}_${RUN_ID}.log
    labels+=("${label}_${tag}")
    echo "Launching ${label}_${tag} on GPU ${gpu_id}; job log: ${job_log}"
    run_one "$label" "$tag" "$kl_weight" "$contrastive_weight" "$dropout" "$latent_dim" "$gpu_id" > "$job_log" 2>&1 &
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

write_summary | tee "${SWEEP_DIR}/summary.txt"

echo "Finished fourth local parallel sweep: $SWEEP_DIR"
exit "$status"
