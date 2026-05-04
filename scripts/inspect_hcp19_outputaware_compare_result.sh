#!/usr/bin/env bash
set -euo pipefail

RESULT_DIR=${1:?Usage: inspect_hcp19_outputaware_compare_result.sh path/to/result_dir}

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

print_means "Last checkpoint grouped means" "${RESULT_DIR}/summary_last_grouped.txt"
print_means "Last checkpoint output-aware means" "${RESULT_DIR}/summary_last_outputaware.txt"
print_means "Best-val checkpoint grouped means" "${RESULT_DIR}/summary_bestval_grouped.txt"
print_means "Best-val checkpoint output-aware means" "${RESULT_DIR}/summary_bestval_outputaware.txt"

echo "All19 quick comparison"
awk '$1 == "outputAware" && $2 == "all" {print "last_outputAware_all_top1=" $4, "top2=" $5, "avgcorr_resid=" $7}' "${RESULT_DIR}/summary_last_outputaware.txt"
awk '$1 == "outputAware" && $2 == "all" {print "bestval_outputAware_all_top1=" $4, "top2=" $5, "avgcorr_resid=" $7}' "${RESULT_DIR}/summary_bestval_outputaware.txt"
awk '$1 == "fusionAll" && $2 == "all" {print "last_fusionAll_all_top1=" $4, "top2=" $5, "avgcorr_resid=" $7}' "${RESULT_DIR}/summary_last_grouped.txt"
awk '$1 == "fusionAll" && $2 == "all" {print "bestval_fusionAll_all_top1=" $4, "top2=" $5, "avgcorr_resid=" $7}' "${RESULT_DIR}/summary_bestval_grouped.txt"
echo ""

echo "Result files"
ls -lh "$RESULT_DIR"
