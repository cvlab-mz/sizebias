# Size-dependent bias of a segmenter from multiple readers, without ground truth

Code for the article "Measurement-error estimation of size-dependent bias in medical image segmentation from multiple readers without ground truth" (submitted to Medical Image Analysis).

The code estimates how a segmenter's size error (vessel width, nodule diameter) varies with the size of the structure, from the readings of two or more readers and the segmenter. No ground truth is needed. Curves are relative to the readers' convention. Four estimators are provided:

- **common practice**: the segmenter-minus-reader difference binned on the reader's own size;
- **instrumental estimator**: the same difference binned on a second reader, each bin placed at the anchor reader's mean size;
- **measurement-error model**: all readings fitted jointly, with size-dependent bias, noise and detection curves for every reader and the segmenter (Student-t errors; ν = 4 robust, ν = 30 near-Gaussian);
- **combination**: the instrumental estimator shrunk toward the model (Green and Strawderman, 1991).

## Repository layout

| Folder | Content |
|---|---|
| `sizebias/estimators/` | The estimators (`estimators.py`), the measurement-error model (`mem_model.py`), the linear no-gold-standard comparators (`ngse_corr.py`) and the Student-t location (`tloc.py`) |
| `sizebias/phantom/` | Vessel phantom with known widths, simulated readers and segmenters, calibration, the phantom cells, truth curves and scoring |
| `sizebias/width/` | Width reading from segmentation masks along the vessel normals |
| `sizebias/retina/`, `sizebias/lidc/`, `sizebias/ct1c/` | Readers of the retinal datasets, of LIDC-IDRI nodule crops and of QIBA CT-1C |
| `configs/` | Folder settings (`paths.py`), the calibrated phantom parameters (`phantom/`) and the seeds of the reported experiments (`seeds.md`) |
| `data_prep/` | Preparation of the public datasets: LIDC-IDRI export and cross-fitting split, per-nodule adequacy, CT-1C reading tables, the CHASE_DB1 observer statistics |
| `experiments/` | The scripts of each table of the article, named after it; `text_*.py` for analyses reported in the text only |
| `segmenter/` | The nnU-Net trainer of the LIDC-IDRI segmenter |
| `example/` | A minimal example on simulated readings |
| `tests/` | Unit tests of the width reader and the estimators |

No images, annotations, trained networks or result files are included.

## Installation

Python 3.14 (tested with 3.14.6).

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt                 # NumPy, SciPy, Pillow, scikit-image
pip install -r requirements-lidc-ct1c.txt       # only for LIDC-IDRI and QIBA CT-1C
```

The segmenters of the article are nnU-Net (version 2) models; trained weights are not part of this repository, and any segmenter can be analysed from its masks. The LIDC-IDRI segmenter used the trainer in `segmenter/nnUNetTrainer_250epochs_NoEmptyDice.py` (the stock 250-epoch trainer, with the Dice term skipped on batches whose target is empty): copy it into `nnunetv2/training/nnUNetTrainer/`, write the dataset and its two-fold patient split with `data_prep/lidc_export.py split` and `convert`, and train each fold with `nnUNetv2_train 103 3d_fullres <fold> -tr nnUNetTrainer_250epochs_NoEmptyDice`. The retinal segmenters were trained on FIVES in nnU-Net's 2D configuration with the stock trainer and with the centreline-boundary Dice loss of Shi et al. (2024), using only the cbDice files of its authors' code (https://github.com/PengchengShi1220/cbDice, commit a970c1d) in nnU-Net 2.8.1.

## Data

All datasets are public and are obtained from their owners. The scripts read them from `data/` (or from the folder set by `SIZEBIAS_DATA`); a missing dataset stops a script with a message that names the dataset, its source and the expected folder.

| Dataset | Source | Expected layout under `data/` |
|---|---|---|
| STARE | https://cecas.clemson.edu/~ahoover/stare/ | `stare/images/im*.ppm`, `stare/labels-ah/<stem>.ah.ppm`, `stare/labels-vk/<stem>.vk.ppm` |
| CHASE_DB1 | https://researchdata.kingston.ac.uk/96/ | `chasedb1/Image_*.jpg`, `chasedb1/<stem>_1stHO.png`, `chasedb1/<stem>_2ndHO.png` |
| DRIVE (test set, both observers) | https://drive.grand-challenge.org/ | `drive/test/images/*_test.tif`, `drive/test/1st_manual/`, `drive/test/2nd_manual/` |
| FOVEA (preoperative cases) | https://doi.org/10.6084/m9.figshare.28329338 | `fovea/FOVEA*_p_img.png`, `_p_ve_1.png`, `_p_ve_2.png` |
| Segmenter masks (retina) | your own segmenter | `masks/<set>/<run>/<stem>_mask.png` (0/1); the Frangi masks are written by `python sizebias/retina/frangi.py` |
| LIDC-IDRI | https://www.cancerimagingarchive.net/collection/lidc-idri/ | DICOM folder configured in `~/.pylidcrc`; nodule crops written by `data_prep/lidc_export.py` to `lidc/crops/` |
| QIBA CT-1C | https://www.cancerimagingarchive.net/collection/qiba-ct-1c/ | `ct1c/dicom/<Modality>_<SeriesUID>/` and the two TCIA spreadsheets (.xls) |

Phantom cells, cached readings and fitted curves go to `cache/` (`SIZEBIAS_CACHE`), and result summaries to `results/` (`SIZEBIAS_RESULTS`).

## Quick start

```bash
python tests/test_width.py                     # width reader, about 2 s
python tests/test_estimators.py                # estimators, about 1 s
python example/minimal.py                      # three arrays in, curves out, about 15 s
```

`example/minimal.py` takes, per structure, the anchor reader's size, the second reader's size and the segmenter's size (NaN where missed) and returns the bias curve on the anchor's scale (instrumental estimator, model, combination) and on the reader-average scale, the noise and detection curves of the model, and 95% intervals by image resampling.

The smallest phantom run (one regime, one curvature, two blocks of 24 images):

```bash
SIZEBIAS_CURVS=0.5 python sizebias/phantom/cells.py 2000 2 1.05 0.50
python experiments/table1_phantom_accuracy.py --quick --jobs 1
```

## Reproducing the article

The phantom cells are made first (seeds 2000, 20 blocks, five noise regimes):

```bash
python sizebias/phantom/cells.py 2000 20                  # regime 1.7/0.1 (calibrated split)
for r in "1.05 0.50" "0.93 0.66" "1.52 0.76" "1.20 1.20"; do python sizebias/phantom/cells.py 2000 20 $r; done
```

Every experiment script takes `--quick` (smallest setting, stated in its `--help`), and the scripts that run in parallel take `--jobs N`. Quick runs write `results/<name>_quick.json` and never overwrite full results. Quick runs were tested on an Apple M3 laptop (8 cores, 16 GB). The quick commands assume the quick phantom cells of the Quick start; the Table 2, S1 and S2 quick runs also need the curvature -1.0 cells:

```bash
SIZEBIAS_CURVS=-1.0 python sizebias/phantom/cells.py 2000 2 1.05 0.50
python sizebias/phantom/score_cells.py "s2000_mA1.05_mB0.50_c-1.0_b*" mem2_30 gs_mem2_30 --jobs 1
```

| Table | Script(s) | Command (full run) |
|---|---|---|
| 1 Phantom, reader A's scale | `table1_phantom_accuracy.py`, `table1_common_practice.py`, `table1_gain_spread.py`, `table1_shrinkage_weight.py` | `python experiments/table1_phantom_accuracy.py`; `python experiments/table1_common_practice.py`; then `python experiments/table1_gain_spread.py`; `python experiments/table1_shrinkage_weight.py` |
| 2 Phantom, reader-average scale | `table2_reader_average.py`, `table2_model_fits.py`, `table2_robust_truth.py` | `python experiments/table2_model_fits.py fit`; `python experiments/table2_robust_truth.py truths`, `meanbin-cache`, `summary`; `python experiments/table2_reader_average.py cells`, `fit`, `summary` |
| 3 Linear comparators and ablation | `table3_linear_comparators.py`, `table3_ablation.py` | `python experiments/table3_linear_comparators.py`; `python experiments/table3_ablation.py` |
| 4 Recovery of the readers' curves | `table4_curve_recovery.py` | `python experiments/table4_curve_recovery.py` |
| 5 Robustness | `table5_robustness.py`, `table5_shared_error.py` | `python experiments/table5_robustness.py check`, `cells`, `fit`, `anchor`, `summary`; then, after the Table 2 fits and `text_gross_errors.py`: `python experiments/table5_shared_error.py check`, `cells`, `fit`, `summary` |
| 6 Real-data checks under violations | `table6_consistency_checks.py` | `python experiments/table6_consistency_checks.py cells`, `anchor`, `summary` |
| 7 Retinal datasets | `table7_retina.py`, `table7_retina_failed_draws.py`, `table7_retina_checks.py`, `table7_retina_ranking.py`, `table7_retina_support.py` | `python experiments/table7_retina.py run --boot 1000`, then `summary`, then `python experiments/table7_retina_failed_draws.py`; the other three as listed |
| 8 LIDC-IDRI bias | `table8_lidc.py`, `table8_lidc_overlap.py` | `python experiments/table8_lidc.py run --sample <primary\|sens\|ge3\|eq3\|eq4> --boot 2000 --slim`; `python experiments/table8_lidc_overlap.py` |
| 9 LIDC-IDRI size bands | `table9_lidc_bands.py` | after Table 8: `python experiments/table9_lidc_bands.py run`, then `summary`; `check` after `tableS6_lidc_extended.py run` |
| S1 Coverage of the bootstrap intervals | `tableS1_interval_coverage.py` | `binning`, `model`, `summary` |
| S2 Alternative scoring | `tableS2_common_support.py`, `tableS2_mean_based.py` | after Table 2: `python experiments/tableS2_common_support.py`; `python experiments/tableS2_mean_based.py` |
| S3 Biased anchor, two sampling rules; shared reader error | `tableS3_oracle_sampling.py`, `table5_shared_error.py` | `python experiments/tableS3_oracle_sampling.py check`, `cells`, `fit`, `summary`; lower panel: `table5_shared_error.py` as for Table 5 |
| S4 Further segmenters | `tableS4_computed_segmenters.py`, `tableS4_further_segmenters.py`, `tableS4_bias_shapes.py` | `cells`, `fit`, `summary` of each |
| S5 Retinal model-free contrasts and ranking intervals | `tableS5_retina_model_free.py`, `tableS5_retina_ranking_intervals.py` | after Table 7: `python experiments/tableS5_retina_model_free.py`; `python experiments/tableS5_retina_ranking_intervals.py` |
| S6 LIDC-IDRI further results | `table8_lidc.py`, `tableS6_lidc_tuning.py`, `tableS6_lidc_extended.py` | samples `primary` and `sens` of Table 8; `python experiments/tableS6_lidc_tuning.py`; `python experiments/tableS6_lidc_extended.py run` |
| S7 LIDC-IDRI by number of readers | `table8_lidc.py` | samples `eq3`, `eq4`, `ge3` of Table 8 |
| S8 QIBA CT-1C, known truth | `data_prep/ct1c_readings.py`, `tableS8_ct1c.py` | `python data_prep/ct1c_readings.py index`, `reads`, `masks`, `collect`; `python experiments/tableS8_ct1c.py run` |
| Text: phantom | `text_phantom_ranking.py`, `text_ranking_scales.py`, `text_ngse_benchmark.py`, `text_gross_errors.py`, `text_combination_covariance.py`, `text_smoothing_bias.py`, `text_bin_count.py` | `python experiments/text_phantom_ranking.py check`, `cells`, `fit`, `summary`, then `python experiments/text_ranking_scales.py`; the others as listed by `--help` (after Tables 1, 2 and 5) |
| Text: retinal datasets | `text_retina_near_gaussian.py`, `text_retina_dice.py`, `sizebias/retina/real_data.py` | after Table 7: `python experiments/text_retina_near_gaussian.py`; `python experiments/text_retina_dice.py`; loss comparison: `python sizebias/retina/real_data.py --boot 0`, again with `--sets drive` and with `--sets fovea` |
| Text: LIDC-IDRI | `text_lidc_detection.py`, `tableS6_lidc_extended.py`, `data_prep/lidc_adequacy.py` | after Tables 8 and 9: `python experiments/text_lidc_detection.py --adequacy <fold 0 json> <fold 1 json>`; iterations, covariance and one-slot contrast from `tableS6_lidc_extended.py run` |

The phantom parameters in `configs/phantom/` were calibrated on CHASE_DB1 with `data_prep/chase_targets.py`, `sizebias/phantom/calibrate.py` and `sizebias/phantom/calibrate_scales.py`; rerunning these is optional.

## Citation

The article is under review at Medical Image Analysis. The citation will be added here on publication.

## Licence

MIT; see `LICENSE`.

## Contact

Mohd-Zulhilmi Ismadi, mohd.zulhilmi@monash.edu
