#!/usr/bin/env bash
set -euo pipefail

CSV_FILE=${1:?Usage: summarize_fusion_csv.sh path/to/fusion.csv}
PYTHON=/share/home/zjzhang/.conda/envs/krakencoder/bin/python

"$PYTHON" - "$CSV_FILE" <<'PY'
import csv
import sys
from collections import defaultdict

csv_file = sys.argv[1]
rows = list(csv.DictReader(open(csv_file)))

def group(target):
    if target.startswith("R2SN"):
        return "R2SN"
    if target.startswith("FCcorr"):
        return "FCcorr"
    if target.startswith("FCpcorr"):
        return "FCpcorr"
    if target.startswith("SC"):
        return "SC"
    return "other"

bucket = defaultdict(list)
for row in rows:
    bucket[(row["source"], "all")].append(row)
    bucket[(row["source"], group(row["target"]))].append(row)

print(f"CSV: {csv_file}")
print("source\tgroup\tn\ttop1acc\ttop2acc\tavgrank_pct\tavgcorr_resid")
for key in sorted(bucket):
    vals = bucket[key]
    def mean(field):
        return sum(float(v[field]) for v in vals) / len(vals)
    print(
        f"{key[0]}\t{key[1]}\t{len(vals)}\t"
        f"{mean('top1acc'):.6f}\t{mean('top2acc'):.6f}\t"
        f"{mean('avgrank_pct'):.6f}\t{mean('avgcorr_resid'):.6f}"
    )

print("")
print("path\ttop1acc\ttop2acc\tavgrank_pct\tavgcorr_resid")
for row in rows:
    source = row["source"]
    fusion_source = row.get("fusion_source", "")
    if fusion_source and fusion_source != source:
        source = f"{source}[{fusion_source}]"
    print(
        f"{source}->{row['target']}\t"
        f"{float(row['top1acc']):.6f}\t{float(row['top2acc']):.6f}\t"
        f"{float(row['avgrank_pct']):.6f}\t{float(row['avgcorr_resid']):.6f}"
    )
PY
