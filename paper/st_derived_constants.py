#!/usr/bin/env python3
r"""
st_derived_constants.py - Supplementary Table 13, the image-processing constants derived from the
data, each read from the artefact that produced it and named with the module that derives it: the
frame minima and normalisation shifts per stain (offset_check_summary.json), the nuclei smoothing
scale's rule and value and the component count (nuclei_audit_2020-06-23.json and
nuclei_ladder_stageA_2020-06-23.json, which must agree), the bands, the radial-profile landmarks and
the band-edge grid (band_support_summary.json). Nothing is typed as a number.

The frame minimum is reported per stain, in grey levels of the bit depth read from the ground-truth
images where the configured image folder exists, and the Methods' otherwise. Each landmark's median is
the summary's, beside the number of sections reaching it; the fixed bands must be a setting of the grid.

Run:  python paper/st_derived_constants.py
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import OUT  # noqa: E402
import tablekit as T  # noqa: E402
from tablekit import CELL_TYPE, HERE, write  # noqa: E402
from dataset import cohort_records, load_config  # noqa: E402  (src/ is on the path through tablekit)

NAME = "ST_derived_constants"
OFFSET = "offset_check_summary.json"
AUDIT = "nuclei_audit_2020-06-23.json"
STAGE_A = "nuclei_ladder_stageA_2020-06-23.json"
BANDS = "band_support_summary.json"
ENDPOINT = "nuclei_endpoint_crossdate_summary.json"
METHODS_BIT_DEPTH = 8        # the Methods: the ground-truth channels are exported as 8-bit images
ROLE = {"actin": "F-actin", "nuclei": "nuclei"}
COLUMNS = ["Constant", "Value", "Module", "Artefact", "Key"]
PRINTED = COLUMNS[:3]                   # the artefact and key are read and checked, not printed
LANDMARKS = (("peak", "peak"), ("half_max", "half-maximum"), ("plateau", "plateau"))
CODE_SPELLING = re.compile(r"_|\b(sigma|rho|cortex|half-max|max|frozen|TRAINING|cells)\b|(?<!F-)\bactin\b")


def load(name):
    p = OUT / name
    if not p.exists():
        raise SystemExit(f"missing artefact: {p}")
    return json.loads(p.read_text())


def row(constant, value, module, artefact, key):
    return dict(zip(COLUMNS, [constant, value, module, artefact, key]))


def bit_depth():
    """The ground-truth images' bit depth, read from the images where the configured image folder exists."""
    cfg = load_config()
    if not cfg.canon.is_dir():
        print(f"  note: the image folder is not available ({cfg.canon}); the frame minimum's unit is the "
              f"Methods' {METHODS_BIT_DEPTH}-bit, unchecked against the images on this build")
        return METHODS_BIT_DEPTH
    import tifffile
    types = set()
    for key in CELL_TYPE:
        for role in ROLE:
            for r in cohort_records(cfg, key, role):
                with tifffile.TiffFile(cfg.canon / r["id"] / f"{r['id']}_{role}.tif") as t:
                    types.add(str(t.series[0].dtype))
    if len(types) != 1 or not np.issubdtype(np.dtype(next(iter(types))), np.integer):
        raise AssertionError(f"the F-actin and nuclei images are {sorted(types)}, not one integer type; the "
                             "frame minimum's unit must be re-derived")
    bits = np.iinfo(next(iter(types))).bits
    if bits != METHODS_BIT_DEPTH:
        raise AssertionError(f"the ground-truth images are {bits}-bit, the Methods say "
                             f"{METHODS_BIT_DEPTH}-bit")
    return bits


def sigma_rule(audit, sa):
    """The sigma rule in reader terms, its count and fold read from the audit that applied it."""
    dev = load(ENDPOINT)["development"]
    if not audit["holdout"] == sa["holdout"] == dev:
        raise SystemExit(f"the sigma audit's fold {audit['holdout']}, the stage-A fold {sa['holdout']} and "
                         f"the development fold {dev} disagree")
    if audit["val_ids"] != sa["val_ids"] or audit["density_sigma"] != sa["density_sigma"]:
        raise SystemExit("the sigma audit and the stage-A record differ in held-out sections or sigma")
    diag, n = audit["sigma_diagnostics"], len(audit["train_ids"])
    radii = [r for r in diag["per_image_median_radius"] if r is not None]
    if diag["na_ids"] or len(radii) != n or len(diag["component_counts"]) != n:
        raise SystemExit(f"sigma is not a median over all {n} training sections: {diag['na_ids']}")
    if float(np.median(diag["component_counts"])) != sa["sigma_collapse_guard"]["median_count"]:
        raise SystemExit("the stage-A component count is not the median of the audit's per-image counts")
    day = T.imaging_day(audit["holdout"], "hmsc")
    return (f"median, over the {n} optical sections used for training when imaging day {day} was "
            "held out, of each image's median component radius")


def landmark_cell(lm, sections, cell):
    """One cohort's landmarks: each summary median beside the n reaching it, or "not reached" if none."""
    if len(sections) != lm["n"]:
        raise AssertionError(f"{cell}: {len(sections)} sections in the per-section table, the summary {lm['n']}")
    parts = []
    for col, name in LANDMARKS:
        v = sections[col].dropna()
        if lm[f"{col}_median"] is None:
            if len(v):
                raise AssertionError(f"{cell}: {len(v)} sections reach the {name}, the summary none")
            parts.append(f"{name} not reached")
            continue
        if abs(float(np.median(v)) - lm[f"{col}_median"]) > 1e-12:
            raise AssertionError(f"{cell}: the {name} median per section is not the summary's")
        parts.append(f"{name} {T.fixed(lm[f'{col}_median'], 3)} (n = {len(v)})")
    return "medians: " + ", ".join(parts)


def check_reader(df):
    for cell in list(df.columns) + list(df["Constant"]) + list(df["Value"]):
        roman = re.sub(r"\*[^*]+\*", "", cell)
        if CODE_SPELLING.search(cell) or re.search("[ρσα]", roman):
            raise AssertionError(f"a code name or roman variable survives in {cell!r}")
    if any(c[:1].islower() for c in list(df.columns) + list(df["Constant"])):
        raise AssertionError("Constant cells and headers must start with a capital")
    missing = sorted({m for m in df["Module"] if not (HERE.parent / "src" / m).exists()})
    if missing:
        raise AssertionError(f"Module names a file not in src/: {missing}")


def build():
    off, audit, sa, bs = load(OFFSET), load(AUDIT), load(STAGE_A), load(BANDS)
    bits = bit_depth()
    rows = []

    if set(off["roles"]) != set(ROLE):
        raise AssertionError(f"{OFFSET} roles {sorted(off['roles'])}, not {sorted(ROLE)}")
    for role, r in off["roles"].items():
        fm = r["frame_minimum"]
        rows.append(row(f"Frame minimum, {ROLE[role]}, {bits}-bit grey levels",
                        f"{fm['min']:g} to {fm['max']:g} (median {fm['median']:g})",
                        "offset_check.py", OFFSET, f"roles.{role}.frame_minimum"))
        rc = r["relative_change_pct"]
        rows.append(row(f"Normalisation shift, {ROLE[role]}, per cent",
                        f"median {rc['median']:.2f}, maximum {rc['max']:.2f}",
                        "offset_check.py", OFFSET, f"roles.{role}.relative_change_pct"))

    rows.append(row("Nuclei smoothing scale *σ*, rule", sigma_rule(audit, sa), "nuclei_audit.py", AUDIT,
                    "train_ids"))
    rows.append(row("Nuclei smoothing scale *σ*, pixels", f"{sa['density_sigma']:.4f}",
                    "nuclei_ladder.py", STAGE_A, "density_sigma"))
    rows.append(row("Nuclear component count, median per training image",
                    f"{sa['sigma_collapse_guard']['median_count']:g}",
                    "nuclei_ladder.py", STAGE_A, "sigma_collapse_guard.median_count"))

    fb = bs["frozen_bands"]
    rows.append(row("Outer-shell and core bands, *ρ*",
                    f"outer shell {fb['cortex'][0]:g} to {fb['cortex'][1]:g}, "
                    f"core {fb['core'][0]:g} to {fb['core'][1]:g}",
                    "band_support.py", BANDS, "frozen_bands"))
    per = pd.read_csv(OUT / "band_support_per_spheroid.csv")
    for cell, lm in bs["landmarks"].items():
        ck, _, role = cell.partition("_")
        if ck not in CELL_TYPE or role not in ROLE:
            raise AssertionError(f"landmark key {cell!r} is not one cohort and one role")
        rows.append(row(f"Radial-profile landmarks, {CELL_TYPE[ck]}, {ROLE[role]}, *ρ*",
                        landmark_cell(lm, per[(per.cohort == ck) & (per.role == role)], cell),
                        "band_support.py", BANDS, f"landmarks.{cell}"))

    keys = sorted({k for cell in bs["grid"].values() for k in cell})
    cortex = sorted({float(k.split("_")[0]) for k in keys})
    core = sorted({float(k.split("_")[1]) for k in keys})
    rows.append(row("Band-edge grid, *ρ*",
                    f"outer-shell edge {cortex[0]:g} to {cortex[-1]:g}, "
                    f"core edge {core[0]:g} to {core[-1]:g}, {len(keys)} settings",
                    "band_support.py", BANDS, "grid"))

    chosen = f"{fb['cortex'][1]:.2f}_{fb['core'][0]:.2f}"
    if chosen not in keys:
        raise SystemExit(f"the frozen bands {chosen} are not a cell of the searched grid {keys}")
    df = pd.DataFrame(rows, columns=COLUMNS)
    check_reader(df)
    return df[PRINTED], chosen


def main():
    d, chosen = build()
    write(NAME, d)
    print(f"  frozen bands {chosen} confirmed present in the searched grid")


if __name__ == "__main__":
    main()
