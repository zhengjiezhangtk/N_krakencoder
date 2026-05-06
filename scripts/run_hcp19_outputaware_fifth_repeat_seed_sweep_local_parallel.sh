#!/usr/bin/env bash
set -euo pipefail

# Local parallel repeat-seed sweep for the two fourth-round candidate families.
# Six fixed configs run on six GPUs and write into one shared result dir.

ROOT=/data/users/zhangzhengjie/krakencoder_migration/New_krakencoder
DATA_DIR=/data/users/zhangzhengjie/krakencoder_migration/data/common_filtered
SUBJECT_FILE=${DATA_DIR}/results_encoded/subject_splits_20260106.mat
PYTHON=/home/zhangzhengjie/.conda/envs/krakencoder/bin/python
BASELINE_E4=${BASELINE_E4:-${ROOT}/results/hcp19_outputaware_fourth_sweep_20260506_044749/E4_kl1em5_cw1p0_drop0p1_lat512}
BASELINE_F4=${BASELINE_F4:-${ROOT}/results/hcp19_outputaware_fourth_sweep_20260506_044749/F4_kl1em5_cw1p0_drop0p05_lat384}

GPU_IDS=${GPU_IDS:-"0 1 2 3 4 5"}
EPOCHS=${EPOCHS:-500}
PATIENCE=${PATIENCE:-0}
MIN_DELTA=${MIN_DELTA:-0.0001}
RETRIEVAL_EVAL_EVERY=${RETRIEVAL_EVAL_EVERY:-5}
DRY_RUN=${DRY_RUN:-0}

RUN_ID=${RUN_ID:-$(date +%Y%m%d_%H%M%S)}
SWEEP_DIR=${SWEEP_DIR:-${ROOT}/results/hcp19_outputaware_fifth_repeat_seed_sweep_${RUN_ID}}
LOG_DIR=${ROOT}/log

read -r -a GPU_ID_LIST <<< "$GPU_IDS"

# label|family|tag|seed|kl_weight|contrastive_weight|dropout|latent_dim
EXPERIMENTS=(
    "A5|lat512_drop0p1|kl1em5_cw1p0_drop0p1_lat512_seed101|101|1e-5|1.0|0.1|512"
    "B5|lat512_drop0p1|kl1em5_cw1p0_drop0p1_lat512_seed202|202|1e-5|1.0|0.1|512"
    "C5|lat512_drop0p1|kl1em5_cw1p0_drop0p1_lat512_seed303|303|1e-5|1.0|0.1|512"
    "D5|lat384_drop0p05|kl1em5_cw1p0_drop0p05_lat384_seed101|101|1e-5|1.0|0.05|384"
    "E5|lat384_drop0p05|kl1em5_cw1p0_drop0p05_lat384_seed202|202|1e-5|1.0|0.05|384"
    "F5|lat384_drop0p05|kl1em5_cw1p0_drop0p05_lat384_seed303|303|1e-5|1.0|0.05|384"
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
    local family=$2
    local seed=$3
    local result_dir=$4
    local train_summary=${result_dir}/train_summary.json
    local outputaware=${result_dir}/summary_bestretrieval_outputaware.txt
    local grouped=${result_dir}/summary_bestretrieval_grouped.txt

    if [ ! -f "$train_summary" ] || [ ! -f "$outputaware" ] || [ ! -f "$grouped" ]; then
        echo -e "${label}\t${family}\t${seed}\tMISSING\tMISSING\tMISSING\tMISSING\tMISSING\tMISSING\t${result_dir}"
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
    echo -e "${label}\t${family}\t${seed}\t${best_epoch}\t${val_top1}\t${oa}\t${fa}\t${result_dir}"
}

write_summary() {
    echo "Sweep directory: $SWEEP_DIR"
    echo "Baseline E4 result: $BASELINE_E4"
    echo "Baseline F4 result: $BASELINE_F4"
    echo ""
    echo -e "label\tfamily\tseed\tbest_retrieval_epoch\tval_retrieval_top1\ttest_outputAware_all_top1\ttest_outputAware_all_top2\ttest_outputAware_avgcorr_resid\ttest_fusionAll_all_top1\tresult_dir"

    if [ -d "$BASELINE_E4" ]; then
        print_one_summary "fourth_E4_best" "baseline_lat512_drop0p1" "NA" "$BASELINE_E4"
    fi
    if [ -d "$BASELINE_F4" ]; then
        print_one_summary "fourth_F4_best" "baseline_lat384_drop0p05" "NA" "$BASELINE_F4"
    fi

    local item label family tag seed kl_weight contrastive_weight dropout latent_dim result_dir
    for item in "${EXPERIMENTS[@]}"; do
        IFS="|" read -r label family tag seed kl_weight contrastive_weight dropout latent_dim <<< "$item"
        result_dir=${SWEEP_DIR}/${label}_${tag}
        print_one_summary "${label}_${tag}" "$family" "$seed" "$result_dir"
    done

    echo ""
    echo "Result files"
    find "$SWEEP_DIR" -maxdepth 2 -type f | sort
}

write_mean_std_summary() {
    local summary_file=${SWEEP_DIR}/summary.txt
    "$PYTHON" - "$summary_file" <<'PY'
import csv
import math
import statistics
import sys

summary_file = sys.argv[1]
with open(summary_file) as f:
    lines = [line.rstrip("\n") for line in f]

try:
    header_idx = next(i for i, line in enumerate(lines) if line.startswith("label\tfamily\tseed\t"))
except StopIteration:
    raise SystemExit("summary header not found")

table_lines = []
for line in lines[header_idx:]:
    if not line:
        break
    table_lines.append(line)

rows = list(csv.DictReader(table_lines, delimiter="\t"))
rows = [row for row in rows if not row["family"].startswith("baseline_") and row["best_retrieval_epoch"] != "MISSING"]
metrics = [
    "val_retrieval_top1",
    "test_outputAware_all_top1",
    "test_outputAware_all_top2",
    "test_outputAware_avgcorr_resid",
    "test_fusionAll_all_top1",
]

families = sorted(set(row["family"] for row in rows))
print("family\tn\t" + "\t".join(f"{m}_mean\t{m}_std\t{m}_min\t{m}_max" for m in metrics))
for family in families:
    fam_rows = [row for row in rows if row["family"] == family]
    out = [family, str(len(fam_rows))]
    for metric in metrics:
        values = [float(row[metric]) for row in fam_rows]
        std = statistics.stdev(values) if len(values) > 1 else 0.0
        out.extend([
            f"{statistics.mean(values):.6f}",
            f"{std:.6f}",
            f"{min(values):.6f}",
            f"{max(values):.6f}",
        ])
    print("\t".join(out))
PY
}

run_seeded_train() {
    local seed=$1
    shift
    PYTHONHASHSEED=$seed "$PYTHON" - "$seed" "$@" <<'PY'
import os
import random
import sys

import numpy as np
import torch

seed = int(sys.argv[1])
os.environ["PYTHONHASHSEED"] = str(seed)
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

sys.argv = ["newkraken.train"] + sys.argv[2:]
from newkraken.train import main
main()
PY
}

run_one() {
    local label=$1
    local family=$2
    local tag=$3
    local seed=$4
    local kl_weight=$5
    local contrastive_weight=$6
    local dropout=$7
    local latent_dim=$8
    local gpu_id=$9
    local out_dir=${SWEEP_DIR}/${label}_${tag}

    export CUDA_VISIBLE_DEVICES=$gpu_id
    export PYTHONUNBUFFERED=1

    echo "LABEL=$label"
    echo "FAMILY=$family"
    echo "TAG=$tag"
    echo "SEED=$seed"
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

    run_seeded_train "$seed" \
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
        2>&1 | tee "${LOG_DIR}/train_hcp19_outputaware_fifth_repeat_seed_${label}_${tag}_${RUN_ID}.log"

    "$PYTHON" -m newkraken.evaluate \
        --checkpoint "${out_dir}/newkraken_best_retrieval.pt" \
        --inputdata "${INPUTDATA[@]}" \
        --subjectfile "$SUBJECT_FILE" \
        --split test \
        --fusioninclude fusionAll=all fusionOrig15=FC,SC fusionR2SN=R2SN \
        --outputname all \
        --fusionnorm \
        --csv "${out_dir}/fusion_bestretrieval_grouped_test.csv" \
        2>&1 | tee "${LOG_DIR}/eval_hcp19_fifth_repeat_seed_${label}_${tag}_grouped_${RUN_ID}.log"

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
        2>&1 | tee "${LOG_DIR}/eval_hcp19_fifth_repeat_seed_${label}_${tag}_outputaware_${RUN_ID}.log"

    "${ROOT}/scripts/summarize_fusion_csv.sh" \
        "${out_dir}/fusion_bestretrieval_outputaware_test.csv" \
        | tee "${out_dir}/summary_bestretrieval_outputaware.txt"
}

cd "$ROOT"

echo "Fifth repeat-seed sweep directory: $SWEEP_DIR"
echo "Baseline E4 result: $BASELINE_E4"
echo "Baseline F4 result: $BASELINE_F4"
echo "GPU ids: $GPU_IDS"
echo "EPOCHS=$EPOCHS"
echo "PATIENCE=$PATIENCE"
echo "MIN_DELTA=$MIN_DELTA"
echo "RETRIEVAL_EVAL_EVERY=$RETRIEVAL_EVAL_EVERY"
echo "DRY_RUN=$DRY_RUN"
echo "Host: $(hostname)"
echo ""
echo -e "label\tfamily\ttag\tgpu\tseed\tkl_weight\tcontrastive_weight\tdropout\tlatent_dim\tout_dir"

for i in "${!EXPERIMENTS[@]}"; do
    IFS="|" read -r label family tag seed kl_weight contrastive_weight dropout latent_dim <<< "${EXPERIMENTS[$i]}"
    echo -e "${label}\t${family}\t${tag}\t${GPU_ID_LIST[$i]}\t${seed}\t${kl_weight}\t${contrastive_weight}\t${dropout}\t${latent_dim}\t${SWEEP_DIR}/${label}_${tag}"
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
    IFS="|" read -r label family tag seed kl_weight contrastive_weight dropout latent_dim <<< "${EXPERIMENTS[$i]}"
    gpu_id=${GPU_ID_LIST[$i]}
    job_log=${LOG_DIR}/run_hcp19_outputaware_fifth_repeat_seed_${label}_${tag}_${RUN_ID}.log
    labels+=("${label}_${tag}")
    echo "Launching ${label}_${tag} on GPU ${gpu_id}; job log: ${job_log}"
    run_one "$label" "$family" "$tag" "$seed" "$kl_weight" "$contrastive_weight" "$dropout" "$latent_dim" "$gpu_id" > "$job_log" 2>&1 &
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
write_mean_std_summary | tee "${SWEEP_DIR}/mean_std_summary.txt"

echo "Finished fifth repeat-seed local parallel sweep: $SWEEP_DIR"
exit "$status"
