#!/usr/bin/env python3
r"""
st_definitions_from_code.py - Supplementary Tables 15, 16 and 6, read from the code and the outputs.

Table 15, the linear model's thirteen local features, from prose_numbers.json, each scale read from its
feature string and checked against sigmas_px in order. Table 16, the compact networks' dilation
schedules: the receptive field back-solved from the schedule (1 + 2 + 2 x its sum) and asserted equal
to the recorded 19, 37, 79 and 259 px, and the parameters counted on each network. Table 6, the
misplacement on transfer against the controlled redistribution, from severity_mapping.csv: its log
correlation and its brackets, on the curve that includes the unaltered image, recomputed and asserted.

Run:  python paper/st_definitions_from_code.py
"""

import ast
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tablekit as T  # noqa: E402
from data import OUT, csv  # noqa: E402

sys.path.insert(0, str(T.HERE.parent / "src"))
import dilated_arm as DA  # noqa: E402
import dilated_stack as DS  # noqa: E402

RENAME_RIDGE = {"feature": "Feature", "definition": "Definition",
                "smoothing scales, px": "Smoothing scales, px", "alpha": "Regularisation weight"}
RIDGE_TERMS = {"the rung input itself": "The input itself", "Gaussian mean": "Gaussian mean",
               "local standard deviation": "Local standard deviation",
               "gradient magnitude": "Gradient magnitude"}
RIDGE_AT = re.compile(r"^(?P<name>.+) at sigma (?P<sigma>\d+(\.\d+)?) px$")

RENAME_DILATION = {"max dilation": "Maximum dilation", "schedule": "Schedule",
                   "receptive field, px": "Receptive field, px", "blocks": "Dilated blocks",
                   "channels": "Channels per block", "parameters": "Parameters"}

RENAME_SEVERITY = {"target": "Target", "cohort": "Cohort", "n": "n",
                   "median_logcal": "Error in radial placement, median log-ratio",
                   "observed_cc_ratio": "Error in radial placement, ratio",
                   "corr_log_truth_vs_log_ratio": "Pearson r, log ground-truth SCR with log ratio",
                   "within_constructed_range": "Within the range of the alteration",
                   "constructed_range": "Range of achieved multipliers", "bracketing_severity": "Bracketing α",
                   "local": "Residual correlation", "pearson": "Pearson correlation",
                   "ssim": "SSIM", "mae": "MAE", "nrmse": "NRMSE"}
TARGET_NAME = {"actin": "F-actin", "nuclei": "Nuclei"}
NUMERIC_SEVERITY = ("median_logcal", "observed_cc_ratio", "corr_log_truth_vs_log_ratio", "local", "pearson",
                    "ssim", "mae", "nrmse")
YES_NO = {True: "Yes", False: "No"}


def ridge():
    r = json.load(open(OUT / "prose_numbers.json", encoding="utf-8"))["definitions"]["ridge"]
    feats = r["features"]
    if len(feats) != r["n_features"] or len(feats) != 13:
        raise AssertionError(f"ridge bank has {len(feats)} features")
    names, sigmas, defs = [], [], []
    for f in feats:
        m = RIDGE_AT.match(f)
        if m is None and f in RIDGE_TERMS:
            name, s, text = f, None, RIDGE_TERMS[f]
        elif m is not None and m["name"] in RIDGE_TERMS:
            name, s = m["name"], float(m["sigma"])
            text = f"{RIDGE_TERMS[name]}, σ = {s:g} px"
        else:
            raise AssertionError(f"ridge feature {f!r} has no reader name")
        names.append(name)
        sigmas.append(s)
        defs.append(text)
    terms = [k for k in RIDGE_TERMS if k != "the rung input itself"]
    if (names != ["the rung input itself"] + terms * len(r["sigmas_px"])
            or sigmas[1:] != [float(s) for s in r["sigmas_px"] for _ in terms]):
        raise AssertionError("the ridge bank is not the input then three features per scale, in order")
    df = pd.DataFrame({"feature": range(1, len(feats) + 1), "definition": defs,
                       "smoothing scales, px": ", ".join(f"{s:g}" for s in r["sigmas_px"]),
                       "alpha": r["alpha"]})
    return df.rename(columns=RENAME_RIDGE, errors="raise")


def dilation():
    pn = json.load(open(OUT / "prose_numbers.json", encoding="utf-8"))["definitions"]["dilated"]
    rows = []
    for s in pn["series"]:
        md = s["max_dilation"]
        sch = DS.schedule(md, DS.BLOCKS)
        rf = DA._rf(md)
        if rf != 1 + 2 + 2 * sum(sch) or rf != s["receptive_field_px"] or list(sch) != s["schedule"]:
            raise AssertionError(f"max dilation {md}: schedule or receptive field disagrees")
        k = sum(p.numel() for p in DS.DilatedStack(max_dilation=md).parameters())
        rows.append({"max dilation": md, "schedule": ", ".join(map(str, sch)),
                     "receptive field, px": rf, "blocks": DS.BLOCKS, "channels": DS.CHANNELS,
                     "parameters": f"{k:,}"})
    if len({r["parameters"] for r in rows}) != 1:
        raise AssertionError("parameter count varies with reach")
    df = pd.DataFrame(rows)
    if [list(map(int, c.split(", "))) for c in df["schedule"]] != [s["schedule"] for s in pn["series"]]:
        raise AssertionError("a schedule cell does not read back as its schedule")
    return df.rename(columns=RENAME_DILATION, errors="raise")


def as_range(cell):
    """'[a, b]', a Python list the source writes, as 'a to b', each number kept as written."""
    lo, hi = ast.literal_eval(str(cell))
    a, b = str(cell).strip("[]").split(", ")
    if float(a) != lo or float(b) != hi or not lo < hi:
        raise AssertionError(f"{cell!r} is not a range of two increasing numbers")
    return f"{a} to {b}"


def check_severity(s):
    """The correlation on logarithms and the brackets, recomputed from the per-section tables."""
    for _, r in s.iterrows():
        o = csv(f"transfer_metcal_{r.cohort}_{r.target}_per_spheroid")
        t, f = o.cc_truth.to_numpy(float), o.cc_full.to_numpy(float)
        ok = np.isfinite(t) & np.isfinite(f) & (t > 0) & (f > 0)
        rho = float(np.corrcoef(np.log(t[ok]), np.log(f[ok] / t[ok]))[0, 1])
        if round(rho, 3) != r.corr_log_truth_vs_log_ratio or int(ok.sum()) != r.n:
            raise AssertionError(f"{r.target} {r.cohort}: log correlation {rho:+.4f} over "
                                 f"{int(ok.sum())}, the table {r.corr_log_truth_vs_log_ratio} over {r.n}")
    d = csv("diagnostic_validation_per_spheroid")
    for target, g in s.groupby("target"):
        dd = d[(d.target == target) & d.family.isin(["radial_redistribution", "identity"])]
        zero = set(d[(d.target == target) & (d.family == "identity")].severity.astype(float))
        if len(zero) != 1:
            raise AssertionError(f"{target}: the unperturbed truth is not one setting")
        zero = zero.pop()
        curve = sorted((float(gg.cc_ratio.median()), float(sv)) for sv, gg in dd.groupby("severity"))
        for _, r in g.iterrows():
            lo = max(c for c in curve if c[0] <= r.observed_cc_ratio)[1]
            hi = min(c for c in curve if c[0] >= r.observed_cc_ratio)[1]
            got = tuple(float(v) for v in ast.literal_eval(str(r.bracketing_severity)))
            if got != (lo, hi) or lo < zero < hi:
                raise AssertionError(f"{target} {r.cohort}: the table brackets {got}, the curve with "
                                     f"the unperturbed point ({zero:g}) gives {(lo, hi)}")


def severity_mapping():
    s = csv("severity_mapping")
    held = pd.read_csv(OUT / "severity_mapping.csv", dtype=str, keep_default_na=False)
    if len(s) != 4:
        raise AssertionError("severity mapping is not four rows")
    if list(s.columns) != list(RENAME_SEVERITY):
        raise AssertionError(f"severity_mapping.csv columns {list(s.columns)} are not the ones renamed")
    check_severity(s)
    out = s.copy()
    out["target"] = s["target"].map(TARGET_NAME)
    out["cohort"] = s["cohort"].map(T.CELL_TYPE)
    out["within_constructed_range"] = s["within_constructed_range"].map(YES_NO)
    for c in ("constructed_range", "bracketing_severity"):
        out[c] = s[c].map(as_range)
    for c in NUMERIC_SEVERITY:
        out[c] = T.pad(list(held[c]))
    if out.isna().any().any():
        raise AssertionError("a severity-mapping cell has no reader name")
    return out.rename(columns=RENAME_SEVERITY, errors="raise")


if __name__ == "__main__":
    T.write("ST_ridge_feature_bank", ridge())
    T.write("ST_dilation_schedules", dilation())
    T.write("ST_severity_mapping", severity_mapping())
