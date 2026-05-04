#!/usr/bin/env bash
set -euo pipefail

RESULT_DIR=${1:?Usage: inspect_hcp19_outputaware_result.sh path/to/result_dir}

echo "Result directory: $RESULT_DIR"
echo ""
echo "Train summary"
cat "${RESULT_DIR}/train_summary.json"
echo ""
echo ""
echo "Grouped diagnostic means"
awk 'show && NF == 0 {exit} $1 == "source" && $2 == "group" {show = 1} show {print}' "${RESULT_DIR}/summary_grouped.txt"
echo ""
echo "Output-aware means"
awk 'show && NF == 0 {exit} $1 == "source" && $2 == "group" {show = 1} show {print}' "${RESULT_DIR}/summary_outputaware.txt"
echo ""
echo "Result files"
ls -lh "$RESULT_DIR"
