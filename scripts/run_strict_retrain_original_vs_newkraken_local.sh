#!/usr/bin/env bash
set -euo pipefail

# Strict matched retraining:
# - original krakencoder 15-flavor base, fixed subject split
# - original krakencoder R2SN4 target-encoding add-on, fixed subject split
# - merge + fusion-variant test evaluation
# - NewKrakencoder matched lat512/drop0.1/kl1e-5/cw1.0 training + test evaluation

ROOT=/data/users/zhangzhengjie/krakencoder_migration
NEW_ROOT=${ROOT}/New_krakencoder
ORIG_CODE=${ROOT}/krakencoder
DATA_DIR=${ROOT}/data/common_filtered
SUBJECT_FILE=${DATA_DIR}/results_encoded/subject_splits_20260106.mat
PYTHON=/home/zhangzhengjie/.conda/envs/krakencoder/bin/python

RUN_ID=${RUN_ID:-$(date +%Y%m%d_%H%M%S)}
RESULT_DIR=${RESULT_DIR:-${NEW_ROOT}/results/strict_retrain_original_vs_newkraken_${RUN_ID}}
LOG_DIR=${NEW_ROOT}/log

ORIG_GPU=${ORIG_GPU:-0}
NEW_GPU=${NEW_GPU:-1}
ORIG_SEED=${ORIG_SEED:-101}
NEW_SEED=${NEW_SEED:-101}
ORIG15_EPOCHS=${ORIG15_EPOCHS:-2000}
R2SN_EPOCHS=${R2SN_EPOCHS:-500}
NEW_EPOCHS=${NEW_EPOCHS:-500}
RETRIEVAL_EVAL_EVERY=${RETRIEVAL_EVAL_EVERY:-5}
MAX_THREADS=${MAX_THREADS:-8}
DRY_RUN=${DRY_RUN:-0}

ORIG_DIR=${RESULT_DIR}/original_krakencoder_r2sn4
NEW_DIR=${RESULT_DIR}/newkraken_lat512_drop0p1_seed${NEW_SEED}

ORIG_BASE_DIR=${ORIG_DIR}/base15
ORIG_ENCODE_DIR=${ORIG_DIR}/encoded
ORIG_R2SN_DIR=${ORIG_DIR}/r2sn4
ORIG_MERGE_DIR=${ORIG_DIR}/merged
ORIG_EVAL_DIR=${ORIG_DIR}/eval

LOSS_TYPE="correye+enceye.w10+neidist+encdist.w10+mse.w1000+latentsimloss.w10000"

ORIG_BASE_INPUTDATA=(
    "[FCcorr_fs86_hpf]@FC=${DATA_DIR}/all_subjects_FS86_FC4.mat"
    "[FCcorr_fs86_hpfgsr]@FC=${DATA_DIR}/all_subjects_FS86_FCGSR.mat"
    "[FCpcorr_fs86_hpf]@FC=${DATA_DIR}/all_subjects_FS86_FCpcorr.mat"
    "[FCcorr_shen268_hpf]@FC=${DATA_DIR}/all_subjects_Shen268_FC4.mat"
    "[FCcorr_shen268_hpfgsr]@FC=${DATA_DIR}/all_subjects_Shen268_FCGSR.mat"
    "[FCpcorr_shen268_hpf]@FC=${DATA_DIR}/all_subjects_Shen268_FCpcorr.mat"
    "[FCcorr_coco439_hpf]@FC=${DATA_DIR}/all_subjects_CoCo439_FC4.mat"
    "[FCcorr_coco439_hpfgsr]@FC=${DATA_DIR}/all_subjects_CoCo439_FCGSR.mat"
    "[FCpcorr_coco439_hpf]@FC=${DATA_DIR}/all_subjects_CoCo439_FCpcorr.mat"
    "[SCsdstream_fs86_volnorm]@SC=${DATA_DIR}/connectome_det_FS86_normalized.mat"
    "[SCifod2act_fs86_volnorm]@SC=${DATA_DIR}/connectome_prob_FS86_normalized.mat"
    "[SCsdstream_shen268_volnorm]@SC=${DATA_DIR}/connectome_det_Shen268_normalized.mat"
    "[SCifod2act_shen268_volnorm]@SC=${DATA_DIR}/connectome_prob_Shen268_normalized.mat"
    "[SCsdstream_coco439_volnorm]@SC=${DATA_DIR}/connectome_det_Coco439_normalized.mat"
    "[SCifod2act_coco439_volnorm]@SC=${DATA_DIR}/connectome_prob_Coco439_normalized.mat"
)

ORIG_EVAL_INPUTDATA=(
    "FCcorr_fs86_hpf=${DATA_DIR}/all_subjects_FS86_FC4.mat"
    "FCcorr_fs86_hpfgsr=${DATA_DIR}/all_subjects_FS86_FCGSR.mat"
    "FCpcorr_fs86_hpf=${DATA_DIR}/all_subjects_FS86_FCpcorr.mat"
    "FCcorr_shen268_hpf=${DATA_DIR}/all_subjects_Shen268_FC4.mat"
    "FCcorr_shen268_hpfgsr=${DATA_DIR}/all_subjects_Shen268_FCGSR.mat"
    "FCpcorr_shen268_hpf=${DATA_DIR}/all_subjects_Shen268_FCpcorr.mat"
    "FCcorr_coco439_hpf=${DATA_DIR}/all_subjects_CoCo439_FC4.mat"
    "FCcorr_coco439_hpfgsr=${DATA_DIR}/all_subjects_CoCo439_FCGSR.mat"
    "FCpcorr_coco439_hpf=${DATA_DIR}/all_subjects_CoCo439_FCpcorr.mat"
    "SCsdstream_fs86_volnorm=${DATA_DIR}/connectome_det_FS86_normalized.mat"
    "SCifod2act_fs86_volnorm=${DATA_DIR}/connectome_prob_FS86_normalized.mat"
    "SCsdstream_shen268_volnorm=${DATA_DIR}/connectome_det_Shen268_normalized.mat"
    "SCifod2act_shen268_volnorm=${DATA_DIR}/connectome_prob_Shen268_normalized.mat"
    "SCsdstream_coco439_volnorm=${DATA_DIR}/connectome_det_Coco439_normalized.mat"
    "SCifod2act_coco439_volnorm=${DATA_DIR}/connectome_prob_Coco439_normalized.mat"
    "R2SN_fs86=${DATA_DIR}/all_subjects_FS86_R2SN.mat"
    "R2SN_shen268=${DATA_DIR}/all_subjects_Shen268_R2SN.mat"
    "R2SN_coco439=${DATA_DIR}/all_subjects_CoCo439_R2SN.mat"
    "R2SN_bna274=${DATA_DIR}/all_subjects_BNA274_R2SN.mat"
)

ORIG_R2SN_INPUTDATA=(
    "R2SN_fs86@R2SN=${DATA_DIR}/all_subjects_FS86_R2SN.mat"
    "R2SN_shen268@R2SN=${DATA_DIR}/all_subjects_Shen268_R2SN.mat"
    "R2SN_coco439@R2SN=${DATA_DIR}/all_subjects_CoCo439_R2SN.mat"
    "R2SN_bna274@R2SN=${DATA_DIR}/all_subjects_BNA274_R2SN.mat"
)

NEW_INPUTDATA=(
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

require_file() {
    if [ ! -f "$1" ]; then
        echo "Missing required file: $1" >&2
        exit 1
    fi
}

json_value() {
    local json_file=$1
    local key=$2
    "$PYTHON" - "$json_file" "$key" <<'PY'
import json
import sys
path, key = sys.argv[1], sys.argv[2]
data = json.load(open(path))
value = data.get(key, "")
if isinstance(value, list):
    for item in value:
        print(item)
elif value:
    print(value)
PY
}

run_seeded_newkraken_train() {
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

write_original_outputaware_summary() {
    local heatmap_csv=$1
    local out_tsv=$2
    "$PYTHON" - "$heatmap_csv" "$out_tsv" <<'PY'
import csv
import sys

heatmap_csv, out_tsv = sys.argv[1], sys.argv[2]
metric_names = {
    "OrigScale corr top1acc": "top1acc",
    "OrigScale corr top2acc": "top2acc",
    "OrigScale avgrank %ile": "avgrank_pct",
    "OrigScale avgcorr (resid)": "avgcorr_resid",
}

def parse(path):
    lines = open(path).read().splitlines()
    out = {}
    i = 0
    while i < len(lines):
        title = lines[i].strip()
        if title not in metric_names:
            i += 1
            continue
        metric = metric_names[title]
        header = next(csv.reader([lines[i + 1]]))
        targets = [h.replace("target:", "") for h in header[1:]]
        rows = {}
        i += 2
        while i < len(lines) and lines[i].strip() not in metric_names:
            if lines[i].strip():
                row = next(csv.reader([lines[i]]))
                source = row[0].replace("source:", "")
                rows[source] = {targets[j]: float(row[j + 1]) for j in range(min(len(targets), len(row) - 1))}
            i += 1
        out[metric] = rows
    return out

def group(target):
    if "R2SN" in target:
        return "R2SN"
    if "FCpcorr" in target:
        return "FCpcorr"
    if "FCcorr" in target:
        return "FCcorr"
    if "SC" in target:
        return "SC"
    return "other"

parsed = parse(heatmap_csv)
targets = [t for t in next(iter(next(iter(parsed.values())).values())).keys() if t != "average"]
rows = []
for metric, source_rows in parsed.items():
    vals = []
    by_group = {}
    for target in targets:
        source = "fusionR2SN" if "R2SN" in target else "fusionOrig15"
        value = source_rows[source][target]
        vals.append(value)
        by_group.setdefault(group(target), []).append(value)
    rows.append(("outputAware", "all", len(vals), metric, sum(vals) / len(vals)))
    for name, group_vals in sorted(by_group.items()):
        rows.append(("outputAware", name, len(group_vals), metric, sum(group_vals) / len(group_vals)))

with open(out_tsv, "w", newline="") as f:
    writer = csv.writer(f, delimiter="\t")
    writer.writerow(["source", "group", "n", "metric", "value"])
    writer.writerows(rows)
PY
}

write_final_comparison() {
    "$PYTHON" - "$RESULT_DIR" <<'PY'
import csv
import sys
from pathlib import Path

result_dir = Path(sys.argv[1])
orig_tsv = result_dir / "original_krakencoder_r2sn4" / "eval" / "merged19_fusion_variants_norm_outputaware_summary.tsv"
new_out = result_dir / "newkraken_lat512_drop0p1_seed101" / "summary_bestretrieval_outputaware.txt"
new_grouped = result_dir / "newkraken_lat512_drop0p1_seed101" / "summary_bestretrieval_grouped.txt"

def orig(metric, group="all"):
    with open(orig_tsv) as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            if row["metric"] == metric and row["group"] == group:
                return float(row["value"])
    return None

def summary_value(path, source, group, column):
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 7 and parts[0] == source and parts[1] == group:
                cols = {"top1acc": 3, "top2acc": 4, "avgrank_pct": 5, "avgcorr_resid": 6}
                return float(parts[cols[column]])
    return None

rows = [
    {
        "model": "original_krakencoder_plus_r2sn4_strict_retrain",
        "mode": "outputAware",
        "top1acc": orig("top1acc"),
        "top2acc": orig("top2acc"),
        "avgcorr_resid": orig("avgcorr_resid"),
        "fusionAll_top1acc": "",
    },
    {
        "model": "newkraken_lat512_drop0p1_seed101_strict_retrain",
        "mode": "outputAware",
        "top1acc": summary_value(new_out, "outputAware", "all", "top1acc"),
        "top2acc": summary_value(new_out, "outputAware", "all", "top2acc"),
        "avgcorr_resid": summary_value(new_out, "outputAware", "all", "avgcorr_resid"),
        "fusionAll_top1acc": summary_value(new_grouped, "fusionAll", "all", "top1acc"),
    },
]

out_csv = result_dir / "strict_retrain_comparison.csv"
with open(out_csv, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

lines = ["# Strict Retrain Comparison", ""]
lines.append("| model | mode | top1acc | top2acc | avgcorr_resid | fusionAll_top1acc |")
lines.append("| --- | --- | --- | --- | --- | --- |")
for row in rows:
    fusion = row["fusionAll_top1acc"] if row["fusionAll_top1acc"] != "" else "NA"
    lines.append(
        f"| {row['model']} | {row['mode']} | {row['top1acc']:.6f} | "
        f"{row['top2acc']:.6f} | {row['avgcorr_resid']:.6f} | {fusion if fusion == 'NA' else f'{fusion:.6f}'} |"
    )
lines.append("")
lines.append("Both models used the same data directory, subject_splits_20260106.mat, and test split.")
(result_dir / "strict_retrain_comparison.md").write_text("\\n".join(lines) + "\\n")
print("\\n".join(lines))
PY
}

run_original_pipeline() {
    mkdir -p "$ORIG_BASE_DIR" "$ORIG_ENCODE_DIR" "$ORIG_R2SN_DIR" "$ORIG_MERGE_DIR" "$ORIG_EVAL_DIR"
    cd "$DATA_DIR"

    echo "[$(date)] Original branch host=$(hostname) gpu=$ORIG_GPU"
    CUDA_VISIBLE_DEVICES=$ORIG_GPU "$PYTHON" - <<'PY'
import torch
print("torch", torch.__version__)
print("cuda_available", torch.cuda.is_available())
print("cuda_count", torch.cuda.device_count())
if torch.cuda.is_available():
    print("cuda_device", torch.cuda.get_device_name(0))
PY

    local base_json=${ORIG_BASE_DIR}/base15_filelist.json
    CUDA_VISIBLE_DEVICES=$ORIG_GPU "$PYTHON" -u "${ORIG_CODE}/run_training.py" \
        --inputdata "${ORIG_BASE_INPUTDATA[@]}" \
        --datagroups SCFC \
        --subjectfile "$SUBJECT_FILE" \
        --latentsize 128 \
        --latentunit \
        --transformation pca256 \
        --dropout 0.5 \
        --losstype "$LOSS_TYPE" \
        --outputprefix "${ORIG_BASE_DIR}/mykraken_strict15" \
        --epochs "$ORIG15_EPOCHS" \
        --checkpointepochsevery "$ORIG15_EPOCHS" \
        --displayepochs 25 \
        --randseed "$ORIG_SEED" \
        --maxthreads "$MAX_THREADS" \
        --outputfilelistjson "$base_json"

    local base_ckpt
    base_ckpt=$(json_value "$base_json" checkpoint_final | tail -1)
    mapfile -t base_xforms < <(json_value "$base_json" ioxfm)
    require_file "$base_ckpt"
    if [ "${#base_xforms[@]}" -eq 0 ]; then
        echo "No base ioxfm files found in $base_json" >&2
        exit 1
    fi

    local encoded_mat=${ORIG_ENCODE_DIR}/strict15_out.encoded.mat
    CUDA_VISIBLE_DEVICES=$ORIG_GPU "$PYTHON" -u "${ORIG_CODE}/run_model.py" \
        --inputdata "${ORIG_BASE_INPUTDATA[@]}" \
        --adaptmode meanfit+meanshift \
        --checkpoint "$base_ckpt" \
        --inputxform "${base_xforms[@]}" \
        --fusion \
        --outputname encoded \
        --output "${ORIG_ENCODE_DIR}/strict15_out.{output}.mat"
    require_file "$encoded_mat"

    local r2sn_json=${ORIG_R2SN_DIR}/r2sn4_filelist.json
    CUDA_VISIBLE_DEVICES=$ORIG_GPU "$PYTHON" -u "${ORIG_CODE}/run_training.py" \
        --inputdata "${ORIG_R2SN_INPUTDATA[@]}" \
        --encodedinputfile "$encoded_mat" \
        --targetencoding \
        --targetencodingname fusion \
        --onlyselfpathtargetencoding \
        --subjectfile "$SUBJECT_FILE" \
        --latentsize 128 \
        --latentunit \
        --transformation pca256 \
        --dropout 0.5 \
        --losstype "$LOSS_TYPE" \
        --outputprefix "${ORIG_R2SN_DIR}/kraken_r2sn4.strict.fus" \
        --epochs "$R2SN_EPOCHS" \
        --checkpointepochsevery "$R2SN_EPOCHS" \
        --displayepochs 100 \
        --randseed "$ORIG_SEED" \
        --maxthreads "$MAX_THREADS" \
        --outputfilelistjson "$r2sn_json"

    local r2sn_ckpt
    r2sn_ckpt=$(json_value "$r2sn_json" checkpoint_final | tail -1)
    mapfile -t r2sn_xforms < <(json_value "$r2sn_json" ioxfm)
    require_file "$r2sn_ckpt"
    if [ "${#r2sn_xforms[@]}" -eq 0 ]; then
        echo "No R2SN ioxfm files found in $r2sn_json" >&2
        exit 1
    fi

    local merged_ckpt=${ORIG_MERGE_DIR}/kraken_strict15_plus_r2sn4_ep${R2SN_EPOCHS}.pt
    CUDA_VISIBLE_DEVICES=$ORIG_GPU "$PYTHON" -u "${ORIG_CODE}/merge_checkpoints.py" \
        --checkpointlist "$base_ckpt" "$r2sn_ckpt" \
        --output "$merged_ckpt"
    require_file "$merged_ckpt"
    echo "$merged_ckpt" > "${ORIG_MERGE_DIR}/latest_merged_checkpoint.txt"

    CUDA_VISIBLE_DEVICES=$ORIG_GPU "$PYTHON" -u "${ORIG_CODE}/run_model.py" \
        --checkpoint "$merged_ckpt" \
        --inputxform "${base_xforms[@]}" "${r2sn_xforms[@]}" \
        --subjectfile "$SUBJECT_FILE" \
        --subjectsplitname test \
        --inputdata "${ORIG_EVAL_INPUTDATA[@]}" \
        --adaptmode meanfit+meanshift \
        --fusion \
        --fusionnorm \
        --fusioninclude fusionAll=all fusionOrig15=FC,SC fusionR2SN=R2SN \
        --onlyfusioninputs \
        --outputname all \
        --newtrainrecord "${ORIG_EVAL_DIR}/merged19_fusion_variants_norm_test_record.mat" \
        --heatmap "${ORIG_EVAL_DIR}/merged19_fusion_variants_norm_test_heatmap.png" \
        --heatmapcsv "${ORIG_EVAL_DIR}/merged19_fusion_variants_norm_test_heatmap.csv" \
        --heatmapmetrics top1acc topNacc avgrank avgcorr_resid

    write_original_outputaware_summary \
        "${ORIG_EVAL_DIR}/merged19_fusion_variants_norm_test_heatmap.csv" \
        "${ORIG_EVAL_DIR}/merged19_fusion_variants_norm_outputaware_summary.tsv"
}

run_newkraken_pipeline() {
    mkdir -p "$NEW_DIR"
    cd "$NEW_ROOT"

    echo "[$(date)] NewKrak branch host=$(hostname) gpu=$NEW_GPU"
    CUDA_VISIBLE_DEVICES=$NEW_GPU "$PYTHON" - <<'PY'
import torch
print("torch", torch.__version__)
print("cuda_available", torch.cuda.is_available())
print("cuda_count", torch.cuda.device_count())
if torch.cuda.is_available():
    print("cuda_device", torch.cuda.get_device_name(0))
PY

    CUDA_VISIBLE_DEVICES=$NEW_GPU run_seeded_newkraken_train "$NEW_SEED" \
        --inputdata "${NEW_INPUTDATA[@]}" \
        --subjectfile "$SUBJECT_FILE" \
        --outputdir "$NEW_DIR" \
        --pca-dim 256 \
        --latent-dim 512 \
        --hidden-dims 256 \
        --epochs "$NEW_EPOCHS" \
        --patience 0 \
        --min-delta 0.0001 \
        --batch-size 64 \
        --dropout 0.1 \
        --deterministic \
        --kl-weight 1e-5 \
        --contrastive-weight 1.0 \
        --temperature 0.1 \
        --retrieval-checkpoint \
        --retrieval-eval-every "$RETRIEVAL_EVAL_EVERY" \
        --retrieval-fusioninclude fusionOrig15=FC,SC fusionR2SN=R2SN \
        --retrieval-output-map fusionOrig15=FC,SC fusionR2SN=R2SN

    CUDA_VISIBLE_DEVICES=$NEW_GPU "$PYTHON" -m newkraken.evaluate \
        --checkpoint "${NEW_DIR}/newkraken_best_retrieval.pt" \
        --inputdata "${NEW_INPUTDATA[@]}" \
        --subjectfile "$SUBJECT_FILE" \
        --split test \
        --fusioninclude fusionAll=all fusionOrig15=FC,SC fusionR2SN=R2SN \
        --outputname all \
        --fusionnorm \
        --csv "${NEW_DIR}/fusion_bestretrieval_grouped_test.csv"
    "${NEW_ROOT}/scripts/summarize_fusion_csv.sh" \
        "${NEW_DIR}/fusion_bestretrieval_grouped_test.csv" \
        > "${NEW_DIR}/summary_bestretrieval_grouped.txt"

    CUDA_VISIBLE_DEVICES=$NEW_GPU "$PYTHON" -m newkraken.evaluate \
        --checkpoint "${NEW_DIR}/newkraken_best_retrieval.pt" \
        --inputdata "${NEW_INPUTDATA[@]}" \
        --subjectfile "$SUBJECT_FILE" \
        --split test \
        --fusioninclude fusionOrig15=FC,SC fusionR2SN=R2SN \
        --outputname all \
        --fusionnorm \
        --output-aware \
        --csv "${NEW_DIR}/fusion_bestretrieval_outputaware_test.csv"
    "${NEW_ROOT}/scripts/summarize_fusion_csv.sh" \
        "${NEW_DIR}/fusion_bestretrieval_outputaware_test.csv" \
        > "${NEW_DIR}/summary_bestretrieval_outputaware.txt"
}

main() {
    echo "Strict retrain directory: $RESULT_DIR"
    echo "DATA_DIR=$DATA_DIR"
    echo "SUBJECT_FILE=$SUBJECT_FILE"
    echo "ORIG_GPU=$ORIG_GPU NEW_GPU=$NEW_GPU"
    echo "ORIG15_EPOCHS=$ORIG15_EPOCHS R2SN_EPOCHS=$R2SN_EPOCHS NEW_EPOCHS=$NEW_EPOCHS"
    echo "ORIG_SEED=$ORIG_SEED NEW_SEED=$NEW_SEED"
    echo "DRY_RUN=$DRY_RUN"

    require_file "$SUBJECT_FILE"
    require_file "${ORIG_CODE}/run_training.py"
    require_file "${ORIG_CODE}/run_model.py"
    require_file "${ORIG_CODE}/merge_checkpoints.py"

    if [ "$DRY_RUN" = "1" ]; then
        echo "DRY_RUN=1: not creating result dirs and not launching retraining."
        exit 0
    fi

    mkdir -p "$RESULT_DIR" "$LOG_DIR" "$ORIG_DIR" "$NEW_DIR"

    local original_log=${LOG_DIR}/strict_retrain_original_${RUN_ID}.log
    local new_log=${LOG_DIR}/strict_retrain_newkraken_${RUN_ID}.log

    echo "Launching original pipeline log: $original_log"
    run_original_pipeline > "$original_log" 2>&1 &
    local original_pid=$!

    echo "Launching NewKrak pipeline log: $new_log"
    run_newkraken_pipeline > "$new_log" 2>&1 &
    local new_pid=$!

    local status=0
    if wait "$original_pid"; then
        echo "Original pipeline finished"
    else
        echo "Original pipeline failed" >&2
        status=1
    fi

    if wait "$new_pid"; then
        echo "NewKrak pipeline finished"
    else
        echo "NewKrak pipeline failed" >&2
        status=1
    fi

    if [ "$status" = "0" ]; then
        write_final_comparison | tee "${RESULT_DIR}/strict_retrain_comparison_stdout.txt"
        echo "Finished strict retrain comparison: $RESULT_DIR"
    else
        echo "Strict retrain ended with failures. See logs in $LOG_DIR" >&2
    fi
    exit "$status"
}

main "$@"
