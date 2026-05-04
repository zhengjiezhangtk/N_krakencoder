#!/usr/bin/env bash
set -euo pipefail

RESULT_DIR=${1:?Usage: inspect_hcp19_outputaware_retrieval_compare_result.sh path/to/result_dir}

print_means() {
    label=$1
    file=$2
    echo "$label"
    awk 'show && NF == 0 {exit} $1 == "source" && $2 == "group" {show = 1} show {print}' "$file"
    echo ""
}

echo "Result directory: $RESULT_DIR"
echo ""
echo "Train summary"
cat "${RESULT_DIR}/train_summary.json"
echo ""
echo ""

for CHECKPOINT_NAME in last bestval bestretrieval; do
    print_means "${CHECKPOINT_NAME} checkpoint grouped means" "${RESULT_DIR}/summary_${CHECKPOINT_NAME}_grouped.txt"
    print_means "${CHECKPOINT_NAME} checkpoint output-aware means" "${RESULT_DIR}/summary_${CHECKPOINT_NAME}_outputaware.txt"
done

echo "All19 quick comparison"
for CHECKPOINT_NAME in last bestval bestretrieval; do
    awk -v name="$CHECKPOINT_NAME" '$1 == "outputAware" && $2 == "all" {print name "_outputAware_all_top1=" $4, "top2=" $5, "avgcorr_resid=" $7}' "${RESULT_DIR}/summary_${CHECKPOINT_NAME}_outputaware.txt"
    awk -v name="$CHECKPOINT_NAME" '$1 == "fusionAll" && $2 == "all" {print name "_fusionAll_all_top1=" $4, "top2=" $5, "avgcorr_resid=" $7}' "${RESULT_DIR}/summary_${CHECKPOINT_NAME}_grouped.txt"
done
echo ""

echo "Result files"
ls -lh "$RESULT_DIR"
