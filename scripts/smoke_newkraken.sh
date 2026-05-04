#!/usr/bin/env bash
set -euo pipefail

ROOT=/gpfs/userdata/zjzhang/krakencoder/New_krakencoder
PYTHON=/share/home/zjzhang/.conda/envs/krakencoder/bin/python

cd "$ROOT"

"$PYTHON" -m newkraken.train \
    --synthetic \
    --outputdir results/smoke \
    --epochs 2 \
    --batch-size 16 \
    --pca-dim 32 \
    --latent-dim 16 \
    --device cpu

"$PYTHON" -m newkraken.evaluate \
    --synthetic \
    --checkpoint results/smoke/newkraken_checkpoint.pt \
    --fusioninclude fusionAll=all fusionR2SN=R2SN \
    --outputname all \
    --fusionnorm \
    --csv results/smoke/eval.csv \
    --device cpu
