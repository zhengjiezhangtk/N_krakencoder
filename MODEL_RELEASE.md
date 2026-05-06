# NewKrakencoder Model Release Notes

This repository contains the NewKrakencoder prototype code, training scripts,
diagnostic scripts, and experiment summaries.

## Recommended Model Family

Main model family:

- `lat512_drop0p1`
- `kl_weight=1e-5`
- `contrastive_weight=1.0`
- `dropout=0.1`
- `latent_dim=512`
- repeat seeds: `101`, `202`, `303`

Repeat-seed mean summary from the local final candidate report:

- `test_outputAware_all_top1_mean`: 0.822789
- `test_outputAware_all_top1_std`: 0.004451
- `test_outputAware_avgcorr_resid_mean`: 0.388031
- `test_fusionAll_all_top1_mean`: 0.744462

Best single checkpoint by test output-aware top1:

- `lat384_drop0p05_seed303`
- `test_outputAware_all_top1`: 0.831473

Compact alternative:

- `lat384_drop0p05`
- lower latent dimension than the main family
- stronger compactness, but larger repeat-seed variance

## Local Checkpoint Paths

The checkpoint files are intentionally not committed to regular Git because
each file is about 1.34 GB and GitHub rejects regular Git blobs larger than
100 MiB.

Main family:

```text
results/final_model_candidates/lat512_drop0p1_seed101_A5/newkraken_best_retrieval.pt
results/final_model_candidates/lat512_drop0p1_seed202_B5/newkraken_best_retrieval.pt
results/final_model_candidates/lat512_drop0p1_seed303_C5/newkraken_best_retrieval.pt
```

Compact best single:

```text
results/final_model_candidates/lat384_drop0p05_seed303_F5/newkraken_best_retrieval.pt
```

## Recommended GitHub Artifact Strategy

Preferred:

1. Keep code, scripts, and reports in Git.
2. Upload `*.pt` checkpoint files as GitHub Release assets.
3. Reference the release asset URLs from this file after upload.

Alternative:

1. Install Git LFS.
2. Track only selected `*.pt` checkpoint files with LFS.
3. Avoid adding all historical checkpoints, because the local `results/`
   directory contains many multi-GB files.

## Final Reports

Primary local report directory:

```text
results/final_candidate_report_20260506_091307/
```

Key report files:

```text
final_candidate_report.md
final_candidate_report.csv
mean_std_summary.csv
loss_balance_report.csv
latent_compactness_summary.csv
explained_variance_spectrum.csv
split_outputaware_eval.csv
latent_norm_distribution.csv
```

Strict original-vs-NewKrak retraining is currently running under:

```text
results/strict_retrain_original_vs_newkraken_20260506_120322/
```

That run should be reported separately after it finishes.
