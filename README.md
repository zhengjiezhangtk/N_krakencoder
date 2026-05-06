# New Krakencoder Prototype

This directory contains a lightweight prototype that combines two ideas:

- Original `krakencoder`: one encoder and one decoder per connectivity flavor, so any source flavor can predict any target flavor.
- `brainviewer`: MoE-style multimodal fusion, missing-modality robustness, VAE-style latent regularization, and subject-level supervised contrastive alignment.

The goal is not to replace the old project yet. This prototype is a smaller sandbox for testing better fusion behavior, especially for cases like `R2SN`, where a single equal-weight `fusion=all` can dilute subject-specific information.

## Smoke Test

```bash
cd /data/users/zhangzhengjie/krakencoder_migration/New_krakencoder
/home/zhangzhengjie/.conda/envs/krakencoder/bin/python -m newkraken.train \
  --synthetic \
  --outputdir results/smoke \
  --epochs 2 \
  --batch-size 16 \
  --pca-dim 32 \
  --latent-dim 16

/home/zhangzhengjie/.conda/envs/krakencoder/bin/python -m newkraken.evaluate \
  --synthetic \
  --checkpoint results/smoke/newkraken_checkpoint.pt \
  --fusioninclude fusionAll=all fusionR2SN=R2SN \
  --outputname all \
  --fusionnorm \
  --csv results/smoke/eval.csv
```

## Real Data Shape

Use the same `NAME=FILE` style as the old krakencoder scripts:

```bash
python -m newkraken.train \
  --inputdata \
    FCcorr_fs86_hpf=/path/all_subjects_FS86_FC4.mat \
    SCsdstream_fs86_volnorm=/path/connectome_det_FS86_normalized.mat \
    R2SN_fs86=/path/all_subjects_FS86_R2SN.mat \
  --subjectfile /path/subject_splits_20260106.mat \
  --outputdir results/hcp19 \
  --pca-dim 256 \
  --latent-dim 128
```

For R2SN-aware evaluation, compare grouped fusion:

```bash
python -m newkraken.evaluate \
  --checkpoint results/hcp19/newkraken_checkpoint.pt \
  --inputdata ... \
  --subjectfile /path/subject_splits_20260106.mat \
  --split test \
  --fusioninclude fusionAll=all fusionOrig15=FC,SC fusionR2SN=R2SN \
  --fusionnorm \
  --csv results/hcp19/fusion_variants_test.csv
```
