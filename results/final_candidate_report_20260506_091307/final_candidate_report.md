# Final Candidate Report

Report directory: `/data/users/zhangzhengjie/krakencoder_migration/New_krakencoder/results/final_candidate_report_20260506_091307`

## Main Comparison
| config | latent_dim | dropout | seed | best_retrieval_epoch | val_retrieval_top1 | train_top1 | val_top1 | test_top1 | train_test_top1_gap | val_test_top1_gap | test_outputAware_all_top2 | test_outputAware_avgcorr_resid | test_fusionAll_all_top1 | effective_rank | inactive_dims | val_recon_ratio | val_kl_ratio | val_contrastive_ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 128 | 0.1 | NA | 200 | 0.82011992 | 0.98470789 | 0.82011992 | 0.771132 | 0.21357589 | 0.04898792 | 0.837055 | 0.371019 | 0.693514 | 33.840583 | 0 | NA | NA | NA |
| second_sweep_F_lat256 | 256 | 0.1 | NA | 195 | 0.84810127 | 0.99064657 | 0.84810127 | 0.800106 | 0.19054057 | 0.047995266 | 0.864965 | 0.379651 | 0.729665 | 32.775091 | 0 | NA | NA | NA |
| third_sweep_G3_lat384 | 384 | 0.1 | NA | 195 | 0.86142572 | 0.99198278 | 0.86142572 | 0.818979 | 0.17300378 | 0.042446716 | 0.869484 | 0.384607 | 0.734716 | 32.057796 | 0 | 0.90991769 | 4.3806296e-06 | 0.090077929 |
| fourth_sweep_E4_lat512 | 512 | 0.1 | NA | 160 | 0.86075949 | 0.98901344 | 0.86075949 | 0.82403 | 0.16498344 | 0.036729494 | 0.878522 | 0.378779 | 0.740298 | 30.093722 | 0 | 0.90802763 | 6.2650334e-06 | 0.091966102 |
| fourth_sweep_F4_lat384_drop0p05 | 384 | 0.05 | NA | 195 | 0.86075949 | 0.99458095 | 0.86075949 | 0.821106 | 0.17347495 | 0.039653494 | 0.873472 | 0.389151 | 0.745614 | 36.548964 | 0 | 0.91021417 | 3.771289e-06 | 0.089782059 |
| A5_lat512_drop0p1_seed101 | 512 | 0.1 | 101 | 180 | 0.86409061 | 0.99242818 | 0.86409061 | 0.825359 | 0.16706918 | 0.038731606 | 0.880914 | 0.384457 | 0.740564 | 31.428042 | 0 | 0.909168 | 5.946814e-06 | 0.090826046 |
| B5_lat512_drop0p1_seed202 | 512 | 0.1 | 202 | 190 | 0.86209194 | 0.99176008 | 0.86209194 | 0.825359 | 0.16640108 | 0.036732939 | 0.871611 | 0.386578 | 0.740829 | 31.542984 | 0 | 0.90966545 | 5.8212847e-06 | 0.090328727 |
| C5_lat512_drop0p1_seed303 | 512 | 0.1 | 303 | 220 | 0.85676216 | 0.99428402 | 0.85676216 | 0.81765 | 0.17663402 | 0.039112159 | 0.867092 | 0.393059 | 0.751994 | 33.197684 | 0 | 0.91105377 | 5.4228111e-06 | 0.08894079 |
| D5_lat384_drop0p05_seed101 | 384 | 0.05 | 101 | 190 | 0.86942039 | 0.99346745 | 0.86942039 | 0.814992 | 0.17847545 | 0.054428386 | 0.866029 | 0.387789 | 0.742956 | 36.232165 | 0 | 0.91036211 | 3.8199584e-06 | 0.089634049 |
| E5_lat384_drop0p05_seed202 | 384 | 0.05 | 202 | 145 | 0.85742838 | 0.98864227 | 0.85742838 | 0.810207 | 0.17843527 | 0.047221381 | 0.873206 | 0.377006 | 0.731792 | 33.738467 | 0 | 0.90795995 | 4.1919594e-06 | 0.09203586 |
| F5_lat384_drop0p05_seed303 | 384 | 0.05 | 303 | 205 | 0.85742838 | 0.99435825 | 0.85742838 | 0.831473 | 0.16288525 | 0.025955381 | 0.87613 | 0.39013 | 0.747741 | 36.711767 | 0 | 0.91089881 | 3.7161879e-06 | 0.089097516 |

## Repeat Mean Std
| family | n | test_outputAware_all_top1_mean | test_outputAware_all_top1_std | test_outputAware_avgcorr_resid_mean | test_outputAware_avgcorr_resid_std | test_fusionAll_all_top1_mean | test_fusionAll_all_top1_std | effective_rank_mean | effective_rank_std | val_test_top1_gap_mean | val_test_top1_gap_std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lat512_drop0p1 | 3 | 0.82278933 | 0.0044507932 | 0.38803133 | 0.0044813764 | 0.74446233 | 0.0065239603 | 32.056237 | 0.99019161 | 0.038192235 | 0.0012780309 |
| lat384_drop0p05 | 3 | 0.81889067 | 0.011156182 | 0.384975 | 0.0069999136 | 0.74082967 | 0.0081843522 | 35.5608 | 1.596301 | 0.042535049 | 0.014803691 |

## Recommendation
- Best single checkpoint by test output-aware top1: `F5_lat384_drop0p05_seed303` with top1=0.831473.
- `lat512_drop0p1` has the stronger repeat mean top1 and lower std than `lat384_drop0p05`, so it is the best main-model family.
- `lat384_drop0p05` should be retained as the compact alternative because it has lower dimensionality and one very strong seed, but its repeat variance is larger.
- Do not increase latent dimension further based on these results alone; the 512 family is already only modestly above 384 and compactness remains a goal.
- Do not run a sixth sweep yet; first freeze the final protocol and compare against the original krakencoder under the same split/evaluation protocol.
- More epochs are not clearly needed: fifth-round best retrieval epochs are 145-220 even though training ran to 500, so retrieval-aware selection already picked much earlier checkpoints.

## Artifacts
- `final_candidate_report.csv`
- `mean_std_summary.csv`
- `loss_balance_report.csv`
- `latent_compactness_summary.csv`
- `explained_variance_spectrum.csv`
- `split_outputaware_eval.csv`
- `plots/` and `latent_compactness/`
