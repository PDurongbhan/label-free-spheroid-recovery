#!/usr/bin/env python3
r"""
st_same_spheroid.py - Supplementary Tables 19, 4 and 20, of the Supplementary Methods section on
optical sections from the same spheroid. Nothing is typed that the records hold.

Table 19: each spheroid group of the manifest with two sections; how they were acquired, from
export_records.csv, checked against the manifest's spheroid_group_basis; their separation (the plane
numbers' difference times z_step_um) or interval (the time stamps', in the basis's unit and equal to its
number); and the section one_per_spheroid_choice.csv keeps. Table 4: the U-Net trained on one section
per hMSC spheroid beside the one trained on all 30, from one_per_spheroid_compare.csv: medians over the
ten initialisations, lowest to highest in brackets. Table 20: the rows of one_per_spheroid_recount.csv
of a cell type with a spheroid of two sections, in the file's order, under reader names, counts whole.

Run:  python paper/st_same_spheroid.py
"""

import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tablekit as T  # noqa: E402
from data import OUT  # noqa: E402

ORDER = list(T.CELL_TYPE.values())
TARGET = {"actin": "F-actin", "nuclei": "Nuclei"}
TEST = ("MC3T3-E1", "ATDC5")
STAMP = "%m/%d/%Y %I:%M:%S.%f %p"
SCAN = {"XY": "single-plane scans", "XYZ": "z-stacks"}
UNIT_S = {"s": 1, "min": 60}
SEPARATION_DP, ERROR_DP, RESID_DP, RECOUNT_DP = 2, 2, 3, 4

ST17_COLUMNS = ["Cell type", "Imaging day", "Sections", "Acquisition",
                "Separation along the optical axis, μm", "Interval between acquisitions",
                "Section kept for the model trained on one section per spheroid"]
ST18_COLUMNS = ["Target", "Test cell type", "n", "hMSC training sections", "Error in radial placement",
                "Median residual correlation",
                "Sections with the predicted shell-to-core ratio above the ground truth"]
ST19_COLUMNS = ["Cell type", "Quantity", "Initialisation", "By section", "By spheroid",
                "Lowest across the choices", "Highest across the choices", "Choices"]
RECOUNT_VALUES = ["by_section", "by_spheroid_averaged", "choice_min", "choice_max"]

GAIN = "predictions with a gain in residual correlation over the outline-only model"
SP_TRUTH = "Spearman correlation of the predicted shell-to-core ratio with the ground truth"
SP_OUTLINE = "Spearman correlation of the predicted shell-to-core ratio with the outline-only model"
IN_RANGE = "predictions within the range of the ground truth"
FULL_ABOVE = "predictions in which the full-brightfield model exceeds the outline-only model"
TRACK = "Spearman correlation of the predicted with the ground-truth shell-to-core ratio"
STEP_GAIN = "median gain in residual correlation"
CHANGE = "median change in residual correlation"
QUANTITY = {
    "n": "Sections, or spheroids",
    "err_actin": "F-actin: error in radial placement",
    "err_nuclei": "Nuclei: error in radial placement",
    "truth_actin": "F-actin: median ground-truth shell-to-core ratio",
    "truth_nuclei": "Nuclei: median ground-truth shell-to-core ratio",
    "pred_actin": "F-actin: median predicted shell-to-core ratio",
    "rres_actin": "F-actin: median residual correlation",
    "rres_nuclei": "Nuclei: median residual correlation",
    "above_actin": "F-actin: predictions with the shell-to-core ratio above the ground truth",
    "gain_pos_actin": f"F-actin: {GAIN}",
    "gain_pos_nuclei": f"Nuclei: {GAIN}",
    "sp_truth": f"F-actin: {SP_TRUTH}",
    "sp_truth_n": f"Nuclei: {SP_TRUTH}",
    "sp_outline": f"F-actin: {SP_OUTLINE}",
    "sp_outline_n": f"Nuclei: {SP_OUTLINE}",
    "inrange_actin": f"F-actin: {IN_RANGE}",
    "inrange_nuclei": f"Nuclei: {IN_RANGE}",
    **{f"err_{t}_{k}_over_seeds": f"{TARGET[t]}: error in radial placement, {w} of the ten initialisations"
       for t in TARGET for k, w in (("min", "lowest"), ("max", "highest"), ("median", "median"))},
    "rres_full_actin": "F-actin: median residual correlation, full-brightfield model",
    "rres_full_nuclei": "Nuclei: median residual correlation, full-brightfield model",
    "rres_outline_actin": "F-actin: median residual correlation, outline-only model",
    "rres_outline_nuclei": "Nuclei: median residual correlation, outline-only model",
    "full_above_actin": f"F-actin: {FULL_ABOVE}",
    "full_above_nuclei": f"Nuclei: {FULL_ABOVE}",
    "shell_gain": f"F-actin: {STEP_GAIN} within the outer shell, Step 1 to Step 5",
    "core_gain": f"F-actin: {STEP_GAIN} within the core, Step 1 to Step 5",
    "kept_actin": "F-actin: relative core residual SD, per cent",
    "kept_nuclei": "Nuclei: relative core residual SD, per cent",
    **{f"step{a}{b}_{t}": f"{TARGET[t]}: {CHANGE}, Steps {a} to {b}" for t in TARGET for a, b in ((3, 4), (4, 5))},
    "track_full_actin": f"F-actin: {TRACK}, full-brightfield model",
    "track_full_nuclei": f"Nuclei: {TRACK}, full-brightfield model",
    "track_outline_actin": f"F-actin: {TRACK}, outline-only model",
    "track_outline_nuclei": f"Nuclei: {TRACK}, outline-only model",
    "pearson_actin": "F-actin: median Pearson correlation",
    "ssim_actin": "F-actin: median SSIM",
    "nrmse_actin": "F-actin: median NRMSE",
}


def manifest():
    import dataset
    return dataset.manifest(dataset.load_config().manifest)


def pairs():
    """The manifest's spheroid groups of over one section, each two sections of one cell type and day."""
    m = manifest()
    g = m[m.spheroid_group.notna()]
    out = []
    for group, rows in g.groupby("spheroid_group"):
        if len(rows) == 1:
            continue
        if len(rows) != 2 or rows.cell_type.nunique() != 1 or rows.experiment_date.nunique() != 1:
            raise AssertionError(f"{group}: not two sections of one cell type and one imaging day")
        if rows.spheroid_group_basis.nunique() != 1:
            raise AssertionError(f"{group}: its two sections give two bases")
        out.append((group, rows))
    return out


def acquisition(group, rec, basis):
    """(acquisition, separation, interval) of a pair, from its export records, checked against the basis."""
    a, b = rec
    if a.oir_name == b.oir_name and a.timestamp == b.timestamp:
        if not (a.scan_mode == b.scan_mode == "XYZ" and a.z_step_um == b.z_step_um):
            raise AssertionError(f"{group}: one acquisition, but not one z-stack")
        if "same .oir file, timestamp, and z-stack" not in basis:
            raise AssertionError(f"{group}: one z-stack in the records, the basis says {basis!r}")
        planes = abs(int(a.exported_index.lstrip("Z")) - int(b.exported_index.lstrip("Z")))
        return "one z-stack", T.fixed(planes * float(a.z_step_um), SEPARATION_DP), ""
    if a.scan_mode != b.scan_mode or f"({SCAN[a.scan_mode]})" not in basis:
        raise AssertionError(f"{group}: scan modes {a.scan_mode}, {b.scan_mode}; basis {basis!r}")
    stated = re.search(r"(\d+) (s|min) apart", basis)
    if not stated:
        raise AssertionError(f"{group}: the basis {basis!r} states no interval")
    gap = abs(datetime.strptime(b.timestamp, STAMP) - datetime.strptime(a.timestamp, STAMP))
    interval = T.fixed(gap.total_seconds() / UNIT_S[stated[2]], 0)
    if interval != stated[1]:
        raise AssertionError(f"{group}: {interval} {stated[2]} by the time stamps, {stated[1]} in the basis")
    return f"imaged twice, {SCAN[a.scan_mode]}", "", f"{interval} {stated[2]}"


def st17():
    rec = pd.read_csv(OUT / "export_records.csv", dtype=str, keep_default_na=False).set_index("id")
    choice = pd.read_csv(OUT / "one_per_spheroid_choice.csv").set_index("id")
    rows = []
    for group, g in pairs():
        ids = sorted(g.spheroid_id)
        if not set(ids) <= set(rec.index):
            raise AssertionError(f"{group}: {ids} are not all among the analysed sections")
        how, sep, gap = acquisition(group, [rec.loc[i] for i in ids], g.spheroid_group_basis.iloc[0])
        kept = ""
        if set(ids) & set(choice.index):
            c = choice.loc[ids]
            if (c.spheroid_group != group).any() or int(c.kept.sum()) != 1:
                raise AssertionError(f"{group}: the choice file does not keep one of {ids}")
            kept = c.index[c.kept][0]
        date = str(g.experiment_date.iloc[0])[:10]
        rows.append({"Cell type": g.cell_type.iloc[0], "_date": date, "Imaging day": T.imaging_day(date),
                     "Sections": ", ".join(ids), "Acquisition": how,
                     "Separation along the optical axis, μm": sep, "Interval between acquisitions": gap,
                     "Section kept for the model trained on one section per spheroid": kept})
    d = pd.DataFrame(rows, columns=["_date", *ST17_COLUMNS])
    d["_order"] = d["Cell type"].map(ORDER.index)
    return d.sort_values(["_order", "_date", "Sections"]).drop(columns=["_order", "_date"])


def spread(v, dp):
    """The median over the initialisations with the lowest and the highest in brackets."""
    return f"{T.fixed(np.median(v), dp)} ({T.fixed(v.min(), dp)} to {T.fixed(v.max(), dp)})"


def st18():
    cmp = pd.read_csv(OUT / "one_per_spheroid_compare.csv")
    choice = pd.read_csv(OUT / "one_per_spheroid_choice.csv")
    trained = {"all30": len(choice), "one": int(choice.kept.sum())}
    rows = []
    for t in TARGET:
        for ct in TEST:
            g = cmp[(cmp.target == t) & (cmp.cell_type == ct)]
            if sorted(g.seed) != list(range(10)) or g.n.nunique() != 1:
                raise AssertionError(f"{t} {ct}: not the ten initialisations of one cohort")
            for arm, n_train in trained.items():
                above = g[f"above_truth_{arm}"].astype(int)
                lo, hi = int(above.min()), int(above.max())
                rows.append({"Target": TARGET[t], "Test cell type": ct, "n": str(int(g.n.iloc[0])),
                             "hMSC training sections": str(n_train),
                             "Error in radial placement": spread(g[f"placement_error_{arm}"], ERROR_DP),
                             "Median residual correlation": spread(g[f"resid_median_{arm}"], RESID_DP),
                             ST18_COLUMNS[-1]: f"{lo} to {hi}" if lo != hi else str(lo)})
    return pd.DataFrame(rows, columns=ST18_COLUMNS)


def whole(v, what):
    if not float(v).is_integer():
        raise AssertionError(f"{what}: {v!r} is not a whole number")
    return str(int(v))


def recount_cell(v, what):
    cell = T.fixed(v, RECOUNT_DP)
    if float(v) != 0 and float(cell) == 0:
        raise AssertionError(f"{what}: {v!r} prints as zero at {RECOUNT_DP} decimals")
    return cell


def st19():
    rc = pd.read_csv(OUT / "one_per_spheroid_recount.csv", dtype={"seed": str})
    paired = {g.cell_type.iloc[0] for _, g in pairs()}
    gone = rc[~rc.cell_type.isin(paired)]
    if not ((gone.measure == "n") & (gone.n_choices == 1)).all() \
            or (gone.by_section != gone.by_spheroid_averaged).any():
        raise AssertionError(f"rows left out are not an unchanged n of one choice:\n{gone}")
    missing = set(rc.measure) - set(QUANTITY)
    if missing or set(QUANTITY) - set(rc.measure):
        raise AssertionError(f"measures without a reader name {sorted(missing)}, or names unused")
    rows = []
    for _, r in rc[rc.cell_type.isin(paired)].iterrows():
        what = f"{r.cell_type} {r.measure}"
        count = r.measure == "n" or r.estimator.endswith("(count)")
        cells = [whole(r[c], what) if count else recount_cell(r[c], what) for c in RECOUNT_VALUES]
        if r.seed not in ("0", "0-9"):
            raise AssertionError(f"{what}: initialisation {r.seed!r}")
        rows.append(dict(zip(ST19_COLUMNS, [r.cell_type, QUANTITY[r.measure], r.seed.replace("-", " to "),
                                            *cells, whole(r.n_choices, what)])))
    return pd.DataFrame(rows, columns=ST19_COLUMNS)


def check_reader_cells(name, d):
    """No code name in a header or a cell: no underscore, no estimator text."""
    for c in [*d.columns, *d.astype(str).to_numpy().ravel()]:
        if "_" in c or "(count)" in c:
            raise AssertionError(f"{name}: {c!r} is not a reader's word")


def main():
    for name, build in (("ST_sections_per_spheroid", st17), ("ST_one_section_per_spheroid", st18),
                        ("ST_count_by_spheroid", st19)):
        d = build()
        check_reader_cells(name, d)
        T.write(name, d)


if __name__ == "__main__":
    main()
