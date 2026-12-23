# What a virtual stain reads from the specimen and what it fills in from training

Code for the paper of this title (Durongbhan, Kurata, Adachi, and Kim).

Virtual staining predicts the stained counterpart of an unstained image. A prediction can look convincing
and score well even when parts of it are filled in from training and not read from the specimen. This
study asks what such a model reads when it appears to work. Models were trained on human mesenchymal stem
cell (hMSC) spheroids to predict F-actin and nuclei from brightfield images, and were tested on held-out
imaging days and on two mouse cell types, MC3T3-E1 and ATDC5.

The predictions are examined with a spatial input ablation. Each step restores one component of the
brightfield image and holds the rest constant, so the contribution of each can be measured. Two measures are
applied at each step: agreement after each image's own radial profile is removed, and the ratio of mean
intensity in the outer shell to that in the core. The paper reports the result.

This repository holds the code and the checks that verify it. The images, the scored tables, and the
trained models are deposited at Zenodo.

## What is here

    src/        59 modules: the data layer, the measures, the model, the retrain check and the scoring
                check, and one script per analysis
    paper/      15 scripts: the one command, the scripts that write the paper's tables, and the two
                checks of its text
    tools/      5 maintenance scripts, none needed to reproduce a result
    docs/       module_map.md, generated from src/ by tools/module_map.py
    outputs/    nine committed files that the two checks compare against, 48 KB
    manifest/   the table of optical sections, 52 rows

The images and the trained models are not in this repository. Both are deposited at Zenodo (see Data and
trained models); point `config.yaml` at them after unpacking.

## Setup

    conda env create -f environment.yml
    conda activate label-free-spheroid-recovery
    cp config.example.yaml config.yaml     # then set processed_dir and runs_dir
    python src/envcheck.py                 # confirms the numeric stack is usable

## Verifying it

Both checks must pass after any change. Neither is optional. A clean checkout can run them without the
full results archive.

    python src/scoring_check.py --full
    python src/block0_retrain_check.py

`scoring_check` recomputes 105 stored values and requires them to match exactly at the precision they
were stored. It first checks that its reference tables are complete. A comparison over a truncated table
would pass while verifying almost nothing. It needs both the images and the trained models.

`block0_retrain_check` retrains one model and compares three values against references recorded when that
result was published: the weight-initialisation hash, a hash of the generator state at the first step, and
a held-out score. The hashes must match exactly. They depend on the seed and on the order in which the
training path draws random numbers, so a difference means the training path changed. The score is compared
within a tolerance, because a CUDA forward pass is not bit-reproducible.

## The nine committed outputs

`outputs/` holds the minimum the two checks need and nothing else. Eight are what `scoring_check` recomputes
and compares against:

    nuclei_ladder_stageA_2020-06-23.json     the fixed nuclei smoothing scale
    band_residual_per_spheroid.csv
    band_support_per_spheroid.csv
    gactin_control_per_spheroid.csv
    transfer_metcal_{mc3t3,atdc5}_{actin,nuclei}_per_spheroid.csv

The ninth guards training rather than scoring:

    nuclei_audit_2020-06-23.json             the signed nuclei audit

`nuclei_recover.py` refuses to train unless that file is present, marked approved, and carrying a config
hash that matches the current source. The hash is taken over the bytes of `masks.py`, `measures.py` and
`dataset.py` together with the data selection. It therefore binds the approval to one pipeline and one
cohort: a fork that changes either gets a mismatch and must re-audit rather than inherit a judgement made
about different inputs.

These are committed files that the two checks compare against, so they carry the same provenance weight as
the code. Changing one changes what the checks certify. The remaining results are in the data record alongside
the images.

## Regenerating the paper's numbers

One command recomputes the paper's results from the images, the trained models, and four record tables:
every scored table, the numbers the text quotes, and 18 of the 21 tables. It trains nothing.

    python paper/regenerate.py --reference /path/to/scored_tables

Set `outputs_dir` in `config.yaml` to a new, empty folder first. The command writes only into that folder
and does not start if the folder holds other files, so everything in it at the end was written by the run.
`--reference` names the scored tables of the data record. The four record tables are copied from there,
and at the end every table the run wrote is compared with the deposited table of the same name.

The run has 98 steps in a fixed order, each a script of this repository in its own process:

     8   from the images alone: the masks, the nuclei smoothing scale, three controls, the controlled
         alterations, and the linear model
    71   the trained models, each loaded and scored, at every initialisation the paper reports
     7   the numbers the text quotes, computed from those tables
    10   Supplementary Tables 1 to 9 and 12 to 20, written to `tables/`
     2   `text_checks.py` and `numbers_check.py`, which recompute 285 and 47 statements of the paper from
         the tables and compare each with the value in the text

It takes about 1 h 25 min on one GPU (GeForce RTX 5080 Laptop GPU). A step that fails stops the run and is
named, and its output is kept under `regenerate_logs/`. `--from N` resumes at step N, and `--list` prints
the steps without running them. A trained model that is missing stops the run too. The command never
trains one.

The exit status is 0 when every step ran and non-zero when one failed. The comparison does not change the
status. It is printed in the closing lines and written to `regenerate_report.csv`, which holds one line
for each file the run wrote, with its SHA-256 and its verdict.

The four record tables are the tables the command reads and does not rewrite. `export_records.csv` is the
microscope's record of each acquisition. In 39 of its 48 file names, the name of the stain on a fourth
channel is replaced by the word "marker" (see Data and trained models). `nuclei_crossdate_fold_summary.csv`
comes from an earlier nuclei run whose models are not released. `actin_ladder_crossdate_per_spheroid.csv`
and `nuclei_ladder_crossdate_per_spheroid.csv` come from the first run of the input series, which kept no
models. The saved models of that series were trained again from the same seed and are checked against
those two tables, to the last stored digit, each time their scripts run.

Two regenerated files always differ from the deposited ones, in one field. `nuclei_audit_2020-06-23.json`
and `nuclei_ladder_stageA_2020-06-23.json` are written with `approved: false`, because the approval is a
person's signature and not a computation. On other hardware a score can also differ in its last stored
digit, since a CUDA forward pass is not bit-reproducible, and the comparison then lists that table.

Not regenerated: the figures, and Table 1 and Supplementary Tables 10 and 11, which are compiled from the
acquisition catalogue and from the literature and are not computed from the scored tables.

### Running one script

Every script writes into `outputs_dir` and names the files it wrote, for example
`python src/band_residual.py`. A script that loads or saves a model takes `--seed`. Model folders always
carry the seed. Output file names carry it only for seeds other than zero, so a second seed does not
overwrite the first.

The scripts of the cross-validation, the receptive-field series, the mixed training sets, and the
one-section-per-spheroid fit load their saved models where these exist, and `--force` trains them again.
`train_final_models.py` and the two `train_geometry_*.py` scripts always train, and they replace the saved
model of that seed.

## Reusing it

`docs/module_map.md` is generated from the source and regenerated by `python tools/module_map.py`;
`--check` fails if it has drifted. Modules sit in seven layers, where layer 0 imports nothing from this
repository and each layer depends only on lower ones.

Five modules are libraries with no entry point. Copying them means also copying what they import, which
is a closure of nine:

    dataset  masks  measures  metrics  model
    ladder_common  ladder_eval  ladder_train_common  resampling

That closure contains no runner. It is the reusable core; the other 50 modules are this study's analyses and
its numbers.

## Names in the code and in the paper

The code says `rung` where the paper says step, and `A0` to `A4` where the paper says `MX0` to `MX4`. Both
are stable rather than tidied, because they appear in released column headers (`r1` to `r5`) and in
released file names (`mixed_A0_actin_per_spheroid.csv` and its siblings). Renaming them would mean either
regenerating those artefacts and rewriting their provenance, or leaving code that says step while writing
`_r5` columns.

`measures.py` writes runs prefixed `silhouette_`. The prefix names the model it fits, the outline-only
model, not the module. `actin_crossdate` locates existing runs by globbing that prefix, so
it is needed and is not a leftover from a rename.

Other names differ in the same way, for the same reason:

    In the code, file names and column headers     In the paper
    specimen, spheroid_id, _per_spheroid            an optical section; such a table has one row per section
    ladder, rung, r1 to r5                          the spatial input ablation, Step 1 to Step 5
    silhouette, geometry                            the outline-only model
    crossdate                                       cross-validation with one imaging day held out
    transfer, zeroshot                              hMSC-trained models applied to MC3T3-E1 and ATDC5
    mixed, A0 to A4                                 the mixed training sets MX0 to MX4
    dilated                                         the compact networks of the receptive-field series
    ridge                                           the linear model
    resid                                           residual correlation
    cortex, cc                                      the outer shell, and the shell-to-core ratio
    logcal                                          error in radial placement
    source_prior                                    the training average
    voi                                             the evaluation region V

## Environment

`environment.yml` carries one constraint that matters more than the version pins: numpy, scipy and torch
must come from the same wheel family. Mixing them installs two linear-algebra backends into one process,
and the failure is not an exception but an interpreter crash. `envcheck` is imported by both checks, so
neither can run in an environment where its own arithmetic is broken. Read the comment at the top of
`environment.yml` before changing it, and do not regenerate it with `conda env export`.

`.gitattributes` pins the checkout to LF. The provenance hash digests source bytes, so a CRLF checkout
gives a different hash and `nuclei_recover.py` reports a change that did not happen.

## Data and trained models

Two records at Zenodo hold what this repository does not:

    https://doi.org/10.5281/zenodo.25549612    images.zip, scored_tables.zip and the manifest, under CC-BY-4.0
    https://doi.org/10.5281/zenodo.25549496    this repository at v1.0.0 and the 476 trained models, in seven
                                               archives named trained_models_*.zip, under MIT

Unpack `images.zip` and point `processed_dir` at its folder. Unpack the seven model archives into one
folder and point `runs_dir` at it. `scored_tables.zip` holds the scored tables, the tables of the paper and
the four record tables, and its folder is the one `--reference` names.

The images are of 48 optical sections of spheroids of three cell types, with three channels each:
brightfield, F-actin and nuclei. Nine of them carry a fourth channel with G-actin, used as an optical
control. In the other 39, the fourth channel held an immunostained marker from a separate experiment,
which is not used here and is not deposited. The images were acquired by the Cell Mechanics Group,
https://biomech-lab.com/.

Four sections named in `config.yaml` are excluded from the analysis. Each was excluded by inspecting the
brightfield image, before any score was computed, and the reason is recorded beside it.

## Citation

The preferred citation is the paper. See `CITATION.cff` for the citation of this code.

## Use of large language models

Claude Opus 4.8, 5.0, and 5.5 (Anthropic, USA) were used to support code development, debugging, and
refactoring, as the paper's Methods state.

## Licence

Code and trained models: MIT, see `LICENSE`.
Images: CC-BY-4.0, in the data record at https://doi.org/10.5281/zenodo.25549612. Acquired by the Cell
Mechanics Group, https://biomech-lab.com/.
Manifest and scored tables: CC-BY-4.0, in the same record.
