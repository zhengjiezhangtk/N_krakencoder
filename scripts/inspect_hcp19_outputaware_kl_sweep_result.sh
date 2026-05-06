#!/usr/bin/env bash
set -euo pipefail

SWEEP_DIR=${1:?Usage: inspect_hcp19_outputaware_kl_sweep_result.sh sweep_dir [baseline_result_dir]}
BASELINE_RESULT=${2:-}
PYTHON=/home/zhangzhengjie/.conda/envs/krakencoder/bin/python

print_one() {
    label=$1
    result_dir=$2
    train_summary=${result_dir}/train_summary.json
    outputaware=${result_dir}/summary_bestretrieval_outputaware.txt
    grouped=${result_dir}/summary_bestretrieval_grouped.txt

    if [ ! -f "$train_summary" ] || [ ! -f "$outputaware" ] || [ ! -f "$grouped" ]; then
        echo -e "${label}\tMISSING\tMISSING\tMISSING\tMISSING\tMISSING\tMISSING\t${result_dir}"
        return
    fi

    best_epoch=$("$PYTHON" - "$train_summary" <<'PY'
import json
import sys
data = json.load(open(sys.argv[1]))
print(data.get("best_retrieval_epoch"))
PY
)
    val_top1=$("$PYTHON" - "$train_summary" <<'PY'
import json
import sys
data = json.load(open(sys.argv[1]))
value = data.get("best_retrieval_top1acc")
print("NA" if value is None else f"{value:.6f}")
PY
)
    oa=$(awk '$1 == "outputAware" && $2 == "all" {print $4 "\t" $5 "\t" $7}' "$outputaware")
    fa=$(awk '$1 == "fusionAll" && $2 == "all" {print $4}' "$grouped")
    echo -e "${label}\t${best_epoch}\t${val_top1}\t${oa}\t${fa}\t${result_dir}"
}

echo "Sweep directory: $SWEEP_DIR"
if [ -n "$BASELINE_RESULT" ]; then
    echo "Baseline result: $BASELINE_RESULT"
fi
echo ""

echo -e "label\tbest_retrieval_epoch\tval_retrieval_top1\ttest_outputAware_all_top1\ttest_outputAware_all_top2\ttest_outputAware_avgcorr_resid\ttest_fusionAll_all_top1\tresult_dir"
if [ -n "$BASELINE_RESULT" ] && [ -d "$BASELINE_RESULT" ]; then
    print_one "kl_0_baseline" "$BASELINE_RESULT"
fi

for result_dir in "$SWEEP_DIR"/kl_*; do
    [ -d "$result_dir" ] || continue
    label=$(basename "$result_dir")
    print_one "$label" "$result_dir"
done

echo ""
echo "Result files"
find "$SWEEP_DIR" -maxdepth 2 -type f | sort
