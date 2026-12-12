# Seeds of the reported experiments

All seeds are fixed in the scripts; this list collects them.

## Phantom
| Use | Seeds | Scripts |
|---|---|---|
| Phantom images of a cell | image seeds `seed0 + 24 b ... seed0 + 24 b + 23` for block b; `seed0 = 2000`, 24 images per cell | `sizebias/phantom/cells.py` and every phantom experiment |
| Blocks, Tables 1, 2, 4, S1 and S2 | blocks 0-19 | `table1_*`, `table2_*`, `table4_curve_recovery.py`, `tableS1_interval_coverage.py`, `tableS2_*`, `text_gross_errors.py`, `text_smoothing_bias.py`, `text_bin_count.py` (bins), `text_combination_covariance.py` (part 1) |
| Blocks, Tables 3, 5, 6, S3, S4 and the ranking | blocks 0-9 | `table3_*`, `table5_robustness.py`, `table6_consistency_checks.py`, `tableS3_*`, `tableS4_*`, `text_phantom_ranking.py`, `table5_shared_error.py`, `text_ranking_scales.py`, `text_bin_count.py` (shrinkage weight), `text_combination_covariance.py` (part 2) |
| Readers A, B and the redrawn segmenter | `default_rng(s)` per image seed s, drawn in the order A, B, S | `cells.py` |
| Shared per-vessel offsets (robustness) | `default_rng(s + 1_000_000)` | `table5_robustness.py`, `table5_shared_error.py` |
| Ranking segmenters S1-S5 | `default_rng([s, 100 + j])` | `text_phantom_ranking.py` |
| Thresholds of the computed segmenters | development images, seeds 101 and 102 | `tableS4_computed_segmenters.py` |
| Calibration images | seeds 101-108, reader draws `default_rng(7)` | `sizebias/phantom/calibrate.py`, `calibrate_scales.py` |
| NGSE benchmark | image seeds 400-495; NGSE subsample `default_rng(b)` | `text_ngse_benchmark.py` |
| Block bootstrap of gains | 10,000 draws, `default_rng(0)` | all phantom tables |
| Combination (Green-Strawderman) covariance | 300 image resamples, `default_rng(0)` | `estimators.gs_mem2_30`, `table1_shrinkage_weight.py`, `text_combination_covariance.py`, `text_bin_count.py` |
| Code checks on simulated data | normal sample `default_rng(0)` (robust SD), random matrix `default_rng(1)` (Ledoit-Wolf) | `text_gross_errors.py`, `text_combination_covariance.py` |
| NGSE comparators | 2,000 complete cases, `default_rng(0)` | `estimators.ngse_corr`, `ngse_diag` |
| Interval coverage | `default_rng([20261207, arm, curvature index, block, b])` (model), `default_rng([20261208, regime index, curvature index, block, b])` (binning) | `tableS1_interval_coverage.py` |

## Retinal datasets
| Use | Seeds | Scripts |
|---|---|---|
| Image bootstrap, draw b | `default_rng([20261124, b])`; draw -1 is the point estimate | `table7_retina.py`, `tableS5_retina_model_free.py` |
| Bootstrap of the segmenter comparison | `default_rng(20261112)` | `sizebias/retina/real_data.py` |
| Ranking resamples | 30 resamples, `default_rng([20261112, b])` | `table7_retina_ranking.py` |
| Ranking intervals | 1,000 image resamples, `default_rng([20261112, b])` | `tableS5_retina_ranking_intervals.py` |
| Observer statistics (calibration targets) | 2,000 image resamples, seed 20261111 | `data_prep/chase_targets.py` |

## LIDC-IDRI and QIBA CT-1C
| Use | Seeds | Scripts |
|---|---|---|
| Patient split for 2-fold cross-fitting | 20261117 | `data_prep/lidc_export.py` |
| Reader slots of each nodule cluster | generator seeded (20261118, scan number, cluster index) | `sizebias/lidc/lidc_read.py` |
| Patient bootstrap, draw b | `default_rng([20261118, b])`, 2,000 draws | `table8_lidc.py`, `table9_lidc_bands.py`, `tableS6_lidc_extended.py` |
| Patient parts inside each half (size bands) | permutation `default_rng([20261118, 13, h])`, h = 0, 1 for the two halves | `table9_lidc_bands.py` |
| Synthetic nodules of the band check | `table8_lidc.synth(n=3600, seed=3)` | `table9_lidc_bands.py check` |
| CT-1C resamples | 2,000 resamples, `default_rng(20261204)` | `tableS8_ct1c.py` |
