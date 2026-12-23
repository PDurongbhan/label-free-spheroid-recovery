#!/usr/bin/env python3
r"""
metric_family_read.py - the change in the residual correlation and each conventional score from Step 3 to
Step 4 and from Step 4 to Step 5, for F-actin and nuclei. Reads saved tables only.
Reads actin_ladder_refit_per_spheroid.csv and nuclei_ladder_refit_per_spheroid.csv from the outputs folder by
these names (SRC), and stops if one is missing. Each change is taken per section and oriented so that
positive means the later step is better (MAE and NRMSE reversed), then summarised over all sections and
over the sections of the validation folds alone.
Mask asymmetry: the voi_* scores were taken in the spheroid mask M for F-actin and in the evaluation region V for
nuclei, so changes compare across scores within a target, not between the targets.
A pair of columns missing from a table is printed as a gap and left out; the output is still written.
Writes metric_family_transitions.csv.
Run:  python src/metric_family_read.py
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import csv

import numpy as np
import pandas as pd

from dataset import load_config

SRC = {
    "actin":  "actin_ladder_refit_per_spheroid.csv",
    "nuclei": "nuclei_ladder_refit_per_spheroid.csv",
}

# "mask" names where the refit scripts took the voi_* scores; it labels the output and agrees with them.
SPEC = {
    "actin": {
        "primary": ("resid", "resid"),
        "families": [("pearson", "voi_p"), ("ssim", "voi_ssim"),
                     ("mae", "voi_mae"), ("nrmse", "voi_nrmse")],
        "transitions": [("r3", "r4"), ("r4", "r5")],
        "mask": "raw M",
    },
    "nuclei": {
        "primary": ("dres", "dres"),
        "families": [("pearson", "voi_p"), ("ssim", "voi_ssim"),
                     ("mae", "voi_mae"), ("nrmse", "voi_nrmse")],
        "transitions": [("r3", "r4"), ("r4", "r5")],
        "mask": "dilated voi",
    },
}
LOWER_IS_BETTER = {"mae", "nrmse"}


def _improvement(hi, lo, metric_key):
    """Signed gain of the later step over the earlier, positive when better (LOWER_IS_BETTER reversed)."""
    return (lo - hi) if metric_key in LOWER_IS_BETTER else (hi - lo)


def _summarise(v, target, transition, scope, metric_key, mask):
    v = np.asarray(v, dtype=float)
    return {"target": target, "transition": transition, "scope": scope, "metric": metric_key,
            "mask": mask, "n": len(v), "n_pos": int((v > 0).sum()),
            "median": round(float(np.median(v)), 5),
            "min": round(float(v.min()), 5), "max": round(float(v.max()), 5),
            "lower_is_better": metric_key in LOWER_IS_BETTER}


def _path(outputs, target, override=None):
    p = outputs / (override or SRC[target])
    if not p.exists():
        raise SystemExit(f"REQUIRED ARTEFACT MISSING: {p}\n"
                         f"  expected the committed '{target}' ladder refit. If it was renamed or re-run,\n"
                         f"  update SRC['{target}'] rather than globbing, so provenance stays explicit.")
    return p


def read_target(path, target, spec):
    """(summary rows, missing column pairs) for one refit table, whose columns carry a step suffix."""
    d = pd.read_csv(path)
    scopes = {"all": d, "validation": d[d["status"] == "validation"]}
    rows, missing = [], []
    wanted = [spec["primary"]] + spec["families"]
    for lo, hi in spec["transitions"]:
        for key, stem in wanted:
            c_lo, c_hi = f"{stem}_{lo}", f"{stem}_{hi}"
            if c_lo not in d.columns or c_hi not in d.columns:
                missing.append(f"{target} {lo}->{hi} {key} (columns {c_lo}/{c_hi} absent)")
                continue
            for scope, sub in scopes.items():
                v = _improvement(sub[c_hi].values, sub[c_lo].values, key)
                rows.append(_summarise(v, target, f"{lo}->{hi}", scope, key, spec["mask"]))
    return rows, missing


def collect(outputs, src_override=None):
    """(rows, missing) over both targets; `src_override` maps a target to another file name."""
    src_override = src_override or {}
    rows, missing = [], []
    for target, spec in SPEC.items():
        r, m = read_target(_path(outputs, target, src_override.get(target)), target, spec)
        rows += r; missing += m
    return rows, missing


def main():
    cfg = load_config()
    rows, missing = collect(cfg.outputs)

    cols = ["target", "transition", "scope", "metric", "mask", "n", "n_pos", "median", "min", "max",
            "lower_is_better"]
    out = cfg.outputs / "metric_family_transitions.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in cols})

    print("METRIC-FAMILY READ - all deltas are IMPROVEMENT deltas (MAE/nRMSE flipped; positive = higher rung better)")
    print("sources: ladder REFIT CSVs, which reproduce their originals exactly and add the missing columns")
    print("mask asymmetry: actin voi_* on RAW M, nuclei voi_* on DILATED voi. Do NOT cross-compare targets.\n")
    hdr = f"  {'target':7} {'trans':8} {'scope':11} {'metric':8} {'n':>3} {'n_pos':>7} {'median':>9} {'range':>21}"
    last = None
    for r in rows:
        tag = (r["target"], r["transition"])
        if tag != last:
            print(("" if last is None else "\n") + hdr); last = tag
        print(f"  {r['target']:7} {r['transition']:8} {r['scope']:11} {r['metric']:8} "
              f"{r['n']:>3} {r['n_pos']:>3}/{r['n']:<3} {r['median']:>+9.4f} "
              f"[{r['min']:+.3f}, {r['max']:+.3f}]")

    if missing:
        print("\n  GAPS:")
        for m in missing:
            print(f"    - {m}")
    else:
        print("\n  no gaps: every family present for both targets and both transitions")
    print(f"\n  wrote {out.name}")


if __name__ == "__main__":
    main()
