# Module map

Generated from `src/` by `tools/module_map.py`. 59 modules. Do not edit by hand;
re-run the generator and commit the result.

**Layer** is the longest chain of project-internal imports beneath a module, so layer 0
imports nothing from this repository and each layer only depends on lower ones.

**CORE** marks a module whose importable surface - everything except `main()` and the
`__main__` block - names none of this study's specimens, cohorts or dates, and which would
therefore survive being forked for a different dataset. **study-specific** lists the markers
found, so the claim can be checked. A module can hold a study-specific runner over a
shape-agnostic library; the label describes the library.

The rule is a string match, so it errs in both directions: it flags a module that only
names cell types in its prose, and it misses one bound to this study by a pinned filename.
Read the markers, not the verdict.

**library** has no `__main__`. **self-check** is runnable but persists nothing.
**entry point** is runnable and writes to the outputs directory.

## Layer 0

### `dataset.py`  (study-specific: 2020-06-, hMSC, hmsc, entry point)
reads the configuration, the manifest and the channel images, and serves (brightfield, target) pairs.

- imports: -
- imported by: actin_crossdate, actin_endpoint_crossdate, actin_ladder, actin_ladder_base, actin_ladder_crossdate, actin_ladder_refit, actin_recover, actin_retention, atdc5_zeroshot, band_residual, band_support, block0_retrain_check, derived_tables, diagnostic_validation, dilated_arm, gactin_control, gridding_check, ladder_common, ladder_train_common, mask_check, masks, mc3t3_zeroshot, measures, methods_counts, metric_family_read, mixed_lineage, nuclei_audit, nuclei_crossdate, nuclei_endpoint_crossdate, nuclei_ladder, nuclei_ladder_base, nuclei_ladder_crossdate, nuclei_ladder_refit, nuclei_recover, offset_check, one_per_spheroid_compare, one_per_spheroid_fit, one_per_spheroid_recount, prediction_montage, prose_numbers, ridge_baseline, scoring_check, source_prior_baseline, source_prior_median, train_final_models, train_geometry_actin, train_geometry_nuclei, trained_models_table, transfer_fold_source, transfer_geometry_floor, transfer_metric_calibration

### `envcheck.py`  (CORE, self-check)
fails at import, before any other work, if numpy's linear algebra is unusable.

- imports: -
- imported by: block0_retrain_check, scoring_check

### `metrics.py`  (CORE, library)
the scoring surface: thresholding, Pearson, SSIM, MAE and NRMSE.

- imports: -
- imported by: actin_recover, actin_retention, band_residual, ladder_eval, measures, nuclei_audit, nuclei_crossdate, nuclei_recover, resampling, scoring_check, source_prior_baseline, source_prior_median

### `model.py`  (CORE, self-check)
a compact U-Net for single-channel image-to-image regression.

- imports: -
- imported by: actin_recover, dilated_stack, gridding_check, ladder_eval, ladder_train_common, measures, mixed_lineage, nuclei_recover, one_per_spheroid_fit, prediction_montage, scoring_check

### `seed_table.py`  (study-specific: ATDC5, atdc5, hMSC, hmsc, MC3T3, mc3t3, self-check)
the seed-replication read-out: each claim, as independent single-direction components, scored at every seed as true or not, with its magnitude beside the verdict.

- imports: -
- imported by: -

## Layer 1

### `derived_tables.py`  (study-specific: ATDC5, atdc5, hMSC, MC3T3, mc3t3, entry point)
the error in radial placement on MC3T3-E1 and ATDC5 read off the scale of the controlled alterations, and the shell and core of the receptive-field series.

- imports: dataset
- imported by: -

### `dilated_stack.py`  (CORE, self-check)
the compact network of the receptive-field series: a dilated convolutional stack without downsampling, whose receptive field is set by its maximum dilation.

- imports: model
- imported by: dilated_arm, gridding_check, prose_numbers

### `masks.py`  (study-specific: hMSC, hmsc, entry point)
the spheroid mask M and the evaluation region V, from the brightfield image alone.

- imports: dataset
- imported by: actin_crossdate, actin_ladder, actin_recover, actin_retention, mask_check, measures, nuclei_audit, nuclei_crossdate

### `methods_counts.py`  (study-specific: ATDC5, atdc5, hMSC, hmsc, MC3T3, mc3t3, entry point)
the counts the Methods give for the analysed sections and their spheroids, from the export records and the manifest's spheroid_group column, each asserted against the stated value; and the one section per hMSC spheroid that the one-section-per-spheroid fit trains on: of two sections of one z-stack, the one nearer the stack midpoint; of a spheroid scanned twice, the first scan.

- imports: dataset
- imported by: -

### `metric_family_read.py`  (CORE, entry point)
the change in the residual correlation and each conventional score from Step 3 to Step 4 and from Step 4 to Step 5, for F-actin and nuclei.

- imports: dataset
- imported by: -

### `one_per_spheroid_compare.py`  (study-specific: ATDC5, atdc5, MC3T3, mc3t3, entry point)
the one-section-per-spheroid models beside the all-30 models on the MC3T3-E1 and ATDC5 sections, per target, cell type and seed 0 to 9; placement error is exp(median log predicted/true shell-to-core).

- imports: dataset
- imported by: -

### `one_per_spheroid_recount.py`  (study-specific: ATDC5, hMSC, MC3T3, entry point)
the headline measures counted three ways: by section, as the paper counts them; by spheroid, with the sections of one spheroid averaged; and over every choice of one section per spheroid.

- imports: dataset
- imported by: -

### `resampling.py`  (CORE, library)
how much native detail survives a round trip through a working resolution.

- imports: metrics
- imported by: actin_retention, nuclei_crossdate

### `trained_models_table.py`  (study-specific: ATDC5, atdc5, hMSC, hmsc, MC3T3, mc3t3, entry point)
every trained model in cfg.runs: target, seed, the sections it trained on and those it was scored on as unseen, its two hashes, and whether a spheroid (the manifest's spheroid_group) sits on both sides.

- imports: dataset
- imported by: -

## Layer 2

### `actin_crossdate.py`  (study-specific: 2020-06-, 2020-07-, hMSC, hmsc, entry point)
actin cross-validation with one imaging day held out, at size 512: for each fold the full-brightfield model of actin_recover.py and the outline-only model of measures.py.

- imports: dataset, masks
- imported by: -

### `actin_retention.py`  (study-specific: 2020-06-, hMSC, hmsc, entry point)
how much of the native fine structure of actin and brightfield survives resampling to 256 or 512 pixels and back, inside the spheroid mask M; no model.

- imports: dataset, masks, metrics, resampling
- imported by: -

### `measures.py`  (study-specific: 2020-06-, hmsc, entry point)
the radial coordinate, the residual correlation and the shell-to-core ratio.

- imports: dataset, masks, metrics, model
- imported by: actin_endpoint_crossdate, actin_ladder, actin_ladder_base, actin_ladder_crossdate, actin_ladder_refit, actin_recover, atdc5_zeroshot, band_residual, band_support, block0_retrain_check, diagnostic_validation, dilated_arm, gactin_control, gridding_check, ladder_common, ladder_eval, ladder_train_common, mask_check, mc3t3_zeroshot, mixed_lineage, nuclei_audit, nuclei_crossdate, nuclei_endpoint_crossdate, nuclei_ladder, nuclei_ladder_base, nuclei_ladder_crossdate, nuclei_ladder_refit, nuclei_recover, offset_check, one_per_spheroid_fit, prediction_montage, prose_numbers, ridge_baseline, scoring_check, source_prior_baseline, source_prior_median, transfer_fold_source, transfer_geometry_floor, transfer_metric_calibration

## Layer 3

### `actin_recover.py`  (study-specific: 2020-06-, hmsc, entry point)
one fold of the actin cross-validation with one imaging day held out: the U-Net trained on brightfield, and two baselines, scored on the held-out sections.

- imports: dataset, masks, measures, metrics, model
- imported by: -

### `ladder_common.py`  (CORE, library)
the inputs of the five steps of the spatial input ablation, with their checks and figures.

- imports: dataset, measures
- imported by: actin_endpoint_crossdate, actin_ladder, actin_ladder_base, actin_ladder_crossdate, actin_ladder_refit, atdc5_zeroshot, band_residual, band_support, block0_retrain_check, diagnostic_validation, dilated_arm, gactin_control, gridding_check, ladder_eval, ladder_train_common, mask_check, mc3t3_zeroshot, mixed_lineage, nuclei_endpoint_crossdate, nuclei_ladder, nuclei_ladder_base, nuclei_ladder_crossdate, nuclei_ladder_refit, nuclei_recover, offset_check, one_per_spheroid_fit, prediction_montage, ridge_baseline, scoring_check, source_prior_baseline, source_prior_median, train_final_models, train_geometry_actin, train_geometry_nuclei, transfer_fold_source, transfer_geometry_floor, transfer_metric_calibration

### `nuclei_audit.py`  (study-specific: 2020-06-, hMSC, hmsc, entry point)
checks the nuclei channel of the hMSC sections and derives the nuclei smoothing scale sigma from the training sections of one fold.

- imports: dataset, masks, measures, metrics
- imported by: nuclei_crossdate, nuclei_ladder, nuclei_recover

## Layer 4

### `actin_ladder.py`  (study-specific: 2020-06-, hmsc, entry point)
the five inputs of the spatial input ablation for the held-out actin sections of one fold, built, checked and drawn; trains nothing.

- imports: dataset, ladder_common, masks, measures
- imported by: -

### `band_support.py`  (study-specific: ATDC5, atdc5, hMSC, hmsc, MC3T3, mc3t3, entry point)
radial profiles of the ground truth, and its shell-to-core ratio over a grid of band edges, for every section of hMSC, MC3T3-E1 and ATDC5.

- imports: dataset, ladder_common, measures
- imported by: -

### `gactin_control.py`  (study-specific: hMSC, entry point)
the radial distribution of F-actin against that of G-actin in the hMSC sections stained for both, from the ground truth alone; no model.

- imports: dataset, ladder_common, measures
- imported by: -

### `ladder_eval.py`  (CORE, library)
scoring of one trained model on one section, and the read-out helpers that the input-series scripts share.

- imports: ladder_common, measures, metrics, model
- imported by: actin_endpoint_crossdate, actin_ladder_base, actin_ladder_crossdate, actin_ladder_refit, atdc5_zeroshot, band_residual, block0_retrain_check, diagnostic_validation, dilated_arm, mc3t3_zeroshot, mixed_lineage, nuclei_endpoint_crossdate, nuclei_ladder_base, nuclei_ladder_crossdate, nuclei_ladder_refit, one_per_spheroid_fit, prediction_montage, ridge_baseline, scoring_check, source_prior_baseline, source_prior_median, transfer_fold_source, transfer_geometry_floor, transfer_metric_calibration

### `ladder_train_common.py`  (CORE, library)
the single training loop, shared by every model.

- imports: dataset, ladder_common, measures, model
- imported by: actin_endpoint_crossdate, actin_ladder_base, actin_ladder_crossdate, actin_ladder_refit, block0_retrain_check, dilated_arm, mixed_lineage, nuclei_endpoint_crossdate, nuclei_ladder_base, nuclei_ladder_crossdate, nuclei_ladder_refit, one_per_spheroid_fit, train_final_models, train_geometry_actin, train_geometry_nuclei

### `mask_check.py`  (study-specific: atdc5, hmsc, mc3t3, entry point)
measures and panels of the spheroid mask M for every scored section of each cell type.

- imports: dataset, ladder_common, masks, measures
- imported by: -

### `nuclei_recover.py`  (study-specific: 2020-06-, hMSC, hmsc, entry point)
trains the full-brightfield and the outline-only nuclei models on one fold and scores them, with two untrained references, on its held-out hMSC sections.

- imports: dataset, ladder_common, measures, metrics, model, nuclei_audit
- imported by: nuclei_crossdate

### `offset_check.py`  (study-specific: hMSC, entry point)
whether per-image min-max scaling of the ground truth changes its shell-to-core ratio, for every hMSC section and both targets.

- imports: dataset, ladder_common, measures
- imported by: -

## Layer 5

### `actin_endpoint_crossdate.py`  (study-specific: 2020-06-, 2020-07-, hmsc, entry point)
actin cross-validation with one imaging day held out for the full-brightfield model (Step 5) and the outline-only model (Step 1), on the training loop of train_rung.

- imports: dataset, ladder_common, ladder_eval, ladder_train_common, measures
- imported by: -

### `actin_ladder_base.py`  (study-specific: 2020-06-, 2020-07-, hmsc, entry point)
actin cross-validation with one imaging day held out for Steps 1 and 2 of the spatial input ablation (geometry_only and geometry_context), scored inside the spheroid mask M (q["M"]).

- imports: dataset, ladder_common, ladder_eval, ladder_train_common, measures
- imported by: -

### `actin_ladder_crossdate.py`  (study-specific: 2020-06-, 2020-07-, hmsc, entry point)
actin cross-validation with one imaging day held out for Steps 3 and 4 of the spatial input ablation (radial_context and outershell_context), trained by train_rung and not saved.

- imports: dataset, ladder_common, ladder_eval, ladder_train_common, measures
- imported by: -

### `actin_ladder_refit.py`  (study-specific: 2020-06-, 2020-07-, hmsc, entry point)
actin cross-validation with one imaging day held out for Steps 3, 4 and 5 of the spatial input ablation, adding the shell and core means and the error in radial placement of each step.

- imports: dataset, ladder_common, ladder_eval, ladder_train_common, measures
- imported by: -

### `atdc5_zeroshot.py`  (study-specific: ATDC5, atdc5, hMSC, hmsc, MC3T3, entry point)
the two full-brightfield models trained on all hMSC sections, applied to ATDC5 without retraining and scored section by section in the evaluation region V.

- imports: dataset, ladder_common, ladder_eval, measures
- imported by: -

### `band_residual.py`  (study-specific: 2020-06-, 2020-07-, ATDC5, hMSC, hmsc, MC3T3, entry point)
residual correlation of the Step 5 and Step 1 predictions over the whole mask, the outer shell and the core, for F-actin and nuclei.

- imports: dataset, ladder_common, ladder_eval, measures, metrics
- imported by: -

### `block0_retrain_check.py`  (study-specific: 2020-06-, hmsc, self-check)
retrains one model and checks that the training path reproduces a reference result.

- imports: dataset, envcheck, ladder_common, ladder_eval, ladder_train_common, measures
- imported by: -

### `diagnostic_validation.py`  (study-specific: hMSC, entry point)
scores of controlled alterations of the ground truth, for every hMSC section and both targets, taken through the scoring path of a model's prediction.

- imports: dataset, ladder_common, ladder_eval, measures
- imported by: -

### `dilated_arm.py`  (study-specific: 2020-06-, 2020-07-, ATDC5, atdc5, hMSC, hmsc, MC3T3, mc3t3, entry point)
trains and scores the compact networks of the receptive-field series, one per maximum dilation, with one imaging day held out per fold and on MC3T3-E1 and ATDC5, by train_rung as the U-Net is.

- imports: dataset, dilated_stack, ladder_common, ladder_eval, ladder_train_common, measures
- imported by: -

### `mc3t3_zeroshot.py`  (study-specific: hMSC, hmsc, MC3T3, mc3t3, entry point)
the two full-brightfield models trained on all hMSC sections, applied to MC3T3-E1 without retraining and scored section by section in the evaluation region V.

- imports: dataset, ladder_common, ladder_eval, measures
- imported by: -

### `nuclei_crossdate.py`  (study-specific: 2020-06-, 2020-07-, hmsc, entry point)
cross-validation with one imaging day held out of the full-brightfield and the outline-only nuclei models, each fold with its own sigma.

- imports: dataset, masks, measures, metrics, nuclei_audit, nuclei_recover, resampling
- imported by: nuclei_ladder

### `nuclei_endpoint_crossdate.py`  (study-specific: 2020-06-, 2020-07-, hmsc, entry point)
Step 1 (outline-only) against Step 5 (full brightfield) for nuclei, in cross-validation with one imaging day held out.

- imports: dataset, ladder_common, ladder_eval, ladder_train_common, measures
- imported by: -

### `nuclei_ladder_base.py`  (study-specific: 2020-06-, 2020-07-, hmsc, entry point)
Steps 1 and 2 of the nuclei input series (geometry_only, geometry_context) in cross-validation with one imaging day held out.

- imports: dataset, ladder_common, ladder_eval, ladder_train_common, measures
- imported by: -

### `nuclei_ladder_crossdate.py`  (study-specific: 2020-06-, 2020-07-, hmsc, entry point)
Steps 3, 4 and 5 of the nuclei input series (radial_context, outershell_context, full) in cross-validation with one imaging day held out.

- imports: dataset, ladder_common, ladder_eval, ladder_train_common, measures
- imported by: -

### `nuclei_ladder_refit.py`  (study-specific: 2020-06-, 2020-07-, hmsc, entry point)
Steps 3, 4 and 5 of the nuclei input series in cross-validation with one imaging day held out, with the models saved and every score of the scoring path.

- imports: dataset, ladder_common, ladder_eval, ladder_train_common, measures
- imported by: -

### `one_per_spheroid_fit.py`  (study-specific: ATDC5, atdc5, hMSC, hmsc, MC3T3, mc3t3, entry point)
the full-brightfield model trained on one section per hMSC spheroid and scored on the MC3T3-E1 and ATDC5 sections.

- imports: dataset, ladder_common, ladder_eval, ladder_train_common, measures, model
- imported by: -

### `prediction_montage.py`  (study-specific: 2020-06-, 2020-07-, ATDC5, atdc5, hMSC, hmsc, MC3T3, mc3t3, entry point)
montages of brightfield, ground truth and predictions for every scored section.

- imports: dataset, ladder_common, ladder_eval, measures, model
- imported by: -

### `ridge_baseline.py`  (study-specific: 2020-06-, 2020-07-, ATDC5, atdc5, hMSC, hmsc, MC3T3, mc3t3, entry point)
the linear model (ridge regression) on per-pixel filter features of each step's input, fitted on hMSC sections and scored as the U-Net is.

- imports: dataset, ladder_common, ladder_eval, measures
- imported by: gridding_check, prose_numbers

### `scoring_check.py`  (study-specific: 2020-06-, ATDC5, atdc5, hMSC, hmsc, MC3T3, mc3t3, entry point)
recomputes reference values through the current scoring code and requires them to agree.

- imports: dataset, envcheck, ladder_common, ladder_eval, measures, metrics, model
- imported by: -

### `source_prior_baseline.py`  (study-specific: 2020-06-, 2020-07-, ATDC5, atdc5, hMSC, hmsc, MC3T3, mc3t3, entry point)
the training average: the mean radial profile of the hMSC training sections, painted onto each section's own outline and scored against the model and against ground truth.

- imports: dataset, ladder_common, ladder_eval, measures, metrics
- imported by: mixed_lineage, source_prior_median

### `train_final_models.py`  (study-specific: ATDC5, hMSC, hmsc, MC3T3, self-check)
trains and saves the full-brightfield actin and nuclei models on all hMSC sections.

- imports: dataset, ladder_common, ladder_train_common
- imported by: -

### `train_geometry_actin.py`  (study-specific: hMSC, hmsc, self-check)
trains and saves the outline-only actin model on all hMSC sections, the counterpart of the full-brightfield model of train_final_models.py.

- imports: dataset, ladder_common, ladder_train_common
- imported by: -

### `train_geometry_nuclei.py`  (study-specific: hMSC, hmsc, self-check)
trains and saves the outline-only nuclei model on all hMSC sections, the counterpart of the full-brightfield model of train_final_models.py.

- imports: dataset, ladder_common, ladder_train_common
- imported by: -

### `transfer_fold_source.py`  (study-specific: 2020-06-, 2020-07-, ATDC5, atdc5, hMSC, hmsc, MC3T3, mc3t3, entry point)
the full-brightfield and outline-only models of each cross-validation fold applied to MC3T3-E1 and ATDC5 without retraining, beside the pair trained on all hMSC sections.

- imports: dataset, ladder_common, ladder_eval, measures
- imported by: -

### `transfer_geometry_floor.py`  (study-specific: ATDC5, atdc5, hMSC, hmsc, MC3T3, mc3t3, entry point)
the full-brightfield and outline-only models trained on all hMSC sections, applied to MC3T3-E1 and ATDC5 without retraining and scored side by side.

- imports: dataset, ladder_common, ladder_eval, measures
- imported by: -

### `transfer_metric_calibration.py`  (study-specific: ATDC5, atdc5, hmsc, MC3T3, mc3t3, entry point)
conventional scores, shell and core means and the error in radial placement of the full-brightfield and outline-only models applied to MC3T3-E1 and ATDC5 without retraining.

- imports: dataset, ladder_common, ladder_eval, measures
- imported by: -

## Layer 6

### `gridding_check.py`  (study-specific: 2020-06-, hMSC, hmsc, entry point)
images and radial power spectra that show whether the compact networks produce gridding.

- imports: dataset, dilated_stack, ladder_common, measures, model, ridge_baseline
- imported by: -

### `mixed_lineage.py`  (study-specific: atdc5, hMSC, hmsc, mc3t3, entry point)
trains and scores the mixed training sets MX0 to MX4 (`ARMS` keys `A0` to `A4`), the hMSC training sections with or without a second cell type, for both targets at one initialisation per run.

- imports: dataset, ladder_common, ladder_eval, ladder_train_common, measures, model, source_prior_baseline
- imported by: -

### `nuclei_ladder.py`  (study-specific: 2020-06-, hmsc, entry point)
checks the nuclei input series on the development fold and sets the nuclei smoothing scale sigma from its training sections.

- imports: dataset, ladder_common, measures, nuclei_audit, nuclei_crossdate
- imported by: -

### `prose_numbers.py`  (study-specific: 2020-06-, hMSC, hmsc, entry point)
numbers and definitions the paper quotes, in one file: placement agreement on hMSC, out of fold, for the full-brightfield and outline-only models; the covariance of mask occupancy with true and predicted shell-to-core; and definitions read from the modules, not transcribed (evaluation bands, feature bank of the linear model, dilation schedules and receptive fields, admissibility, pairing of training average and model, origin of the nuclei smoothing scale).

- imports: dataset, dilated_stack, measures, ridge_baseline
- imported by: -

### `source_prior_median.py`  (study-specific: 2020-06-, 2020-07-, ATDC5, atdc5, hMSC, hmsc, MC3T3, mc3t3, entry point)
whether a prediction lies nearer the median or the mean radial profile of the hMSC training sections.

- imports: dataset, ladder_common, ladder_eval, measures, metrics, source_prior_baseline
- imported by: -

## Forking

The library modules (no `__main__`) are the shared surface. Copying them means also
copying everything they import, which is the closure below. This is the concrete answer
to what a follow-up study takes; the CORE label above is the looser reading.

- libraries (5): ladder_common, ladder_eval, ladder_train_common, metrics, resampling

- closure to copy (9): dataset, ladder_common, ladder_eval, ladder_train_common, masks, measures, metrics, model, resampling

- entry points left behind (50): actin_crossdate, actin_endpoint_crossdate, actin_ladder, actin_ladder_base, actin_ladder_crossdate, actin_ladder_refit, actin_recover, actin_retention, atdc5_zeroshot, band_residual, band_support, block0_retrain_check, derived_tables, diagnostic_validation, dilated_arm, dilated_stack, envcheck, gactin_control, gridding_check, mask_check, mc3t3_zeroshot, methods_counts, metric_family_read, mixed_lineage, nuclei_audit, nuclei_crossdate, nuclei_endpoint_crossdate, nuclei_ladder, nuclei_ladder_base, nuclei_ladder_crossdate, nuclei_ladder_refit, nuclei_recover, offset_check, one_per_spheroid_compare, one_per_spheroid_fit, one_per_spheroid_recount, prediction_montage, prose_numbers, ridge_baseline, scoring_check, seed_table, source_prior_baseline, source_prior_median, train_final_models, train_geometry_actin, train_geometry_nuclei, trained_models_table, transfer_fold_source, transfer_geometry_floor, transfer_metric_calibration

## Summary

- shape-agnostic core (9): dilated_stack, envcheck, ladder_common, ladder_eval, ladder_train_common, metric_family_read, metrics, model, resampling

- study-specific (50): actin_crossdate, actin_endpoint_crossdate, actin_ladder, actin_ladder_base, actin_ladder_crossdate, actin_ladder_refit, actin_recover, actin_retention, atdc5_zeroshot, band_residual, band_support, block0_retrain_check, dataset, derived_tables, diagnostic_validation, dilated_arm, gactin_control, gridding_check, mask_check, masks, mc3t3_zeroshot, measures, methods_counts, mixed_lineage, nuclei_audit, nuclei_crossdate, nuclei_endpoint_crossdate, nuclei_ladder, nuclei_ladder_base, nuclei_ladder_crossdate, nuclei_ladder_refit, nuclei_recover, offset_check, one_per_spheroid_compare, one_per_spheroid_fit, one_per_spheroid_recount, prediction_montage, prose_numbers, ridge_baseline, scoring_check, seed_table, source_prior_baseline, source_prior_median, train_final_models, train_geometry_actin, train_geometry_nuclei, trained_models_table, transfer_fold_source, transfer_geometry_floor, transfer_metric_calibration

## Observations

Detected by the generator, not curated. Each is a question to answer, not a defect.

### Libraries importing modules that write results

A shared helper depending on a runner means forking the helper drags the runner with it.

- `ladder_common` imports `dataset`, which is an entry point
- `ladder_common` imports `measures`, which is an entry point
- `ladder_eval` imports `measures`, which is an entry point
- `ladder_train_common` imports `dataset`, which is an entry point
- `ladder_train_common` imports `measures`, which is an entry point

### Modules that both write results and are imported as libraries

- `dataset` writes results and is imported by 51 module(s)
- `masks` writes results and is imported by 8 module(s)
- `measures` writes results and is imported by 39 module(s)
- `nuclei_audit` writes results and is imported by 3 module(s)
- `nuclei_crossdate` writes results and is imported by 1 module(s)
- `nuclei_recover` writes results and is imported by 1 module(s)
- `ridge_baseline` writes results and is imported by 2 module(s)
- `source_prior_baseline` writes results and is imported by 2 module(s)

### Private names crossing module boundaries

- none

### Libraries with a single consumer

- none
