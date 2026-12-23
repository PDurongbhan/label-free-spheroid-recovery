#!/usr/bin/env python3
r"""
derived_tables.py - the error in radial placement on MC3T3-E1 and ATDC5 read off the scale of the
controlled alterations, and the shell and core of the receptive-field series. Reads saved tables only.
Reads diagnostic_validation_per_spheroid.csv, transfer_metcal_{cohort}_{target}_per_spheroid.csv and
dilated_transfer_{cohort}_{target}_per_spheroid.csv by these names, and stops if one is missing. Ratios are
summarised as the median log ratio of the paired per-section values and its exponential. The observed
shell-to-core ratio is read off the radial-redistribution sweep of the controlled alterations, which are built
on hMSC sections, with the unaltered image as a point of the sweep. Before writing, the run stops unless the
unaltered image scores no error in every section, the sweep is strictly monotonic, and the correlations and
the rows the unaltered point moves equal EXPECTED_LOG_CORR, EXPECTED_RAW_CORR and EXPECTED_IDENTITY.
Writes severity_mapping.csv, dilated_decomposition.csv and derived_tables_summary.json.
Run:  python src/derived_tables.py   (from the repository root; config.yaml gives outputs/)
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import csv
import json

import numpy as np
import pandas as pd

from dataset import load_config

DIAG = "diagnostic_validation_per_spheroid.csv"
OBS = "transfer_metcal_{cohort}_{target}_per_spheroid.csv"
DIL = "dilated_transfer_{cohort}_{target}_per_spheroid.csv"
COHORTS = ("mc3t3", "atdc5")
TARGETS = ("actin", "nuclei")
METRICS = ["local", "pearson", "ssim", "mae", "nrmse"]
FAMILY = "radial_redistribution"
IDENTITY = "identity"                    # the ground truth itself, scored as the prediction
NO_ERROR = {"local": 1.0, "pearson": 1.0, "ssim": 1.0, "mae": 0.0, "nrmse": 0.0, "cc_ratio": 1.0}

# Asserted against the tables on every run and used in no computation; correlations on logarithms
# and on raw values, to 3 dp.
EXPECTED_LOG_CORR = {("actin", "mc3t3"): -0.309, ("actin", "atdc5"): -0.918,
                   ("nuclei", "mc3t3"): 0.060, ("nuclei", "atdc5"): -0.215}
EXPECTED_RAW_CORR = {("actin", "mc3t3"): -0.341, ("actin", "atdc5"): -0.934,
                   ("nuclei", "mc3t3"): -0.146, ("nuclei", "atdc5"): -0.298}
# The rows that the unaltered image, as a point of the sweep, moves: the bracket, and the read-offs
# with a tolerance of half a unit in the last place given.
EXPECTED_IDENTITY = {("nuclei", "atdc5"): {"bracketing_severity": [0.0, 0.5],
                                         "pearson": (0.9989, 5e-5), "ssim": (0.99796, 5e-6),
                                         "local": (0.9994, 5e-5)}}


def _read(cfg, name):
    p = cfg.outputs / name
    if not p.exists():
        raise SystemExit(f"REQUIRED ARTEFACT MISSING: {p}\n"
                         "  derived_tables reads committed CSVs only; restore it rather than re-running.")
    return pd.read_csv(p)


def med_log_ratio(num, den):
    """(median log ratio, its exponential, pairs used); the exponential is the median ratio for an odd count."""
    num = np.asarray(num, float); den = np.asarray(den, float)
    ok = np.isfinite(num) & np.isfinite(den) & (num > 0) & (den > 0)
    if ok.sum() == 0:
        return float("nan"), float("nan"), 0
    lr = np.log(num[ok] / den[ok])
    m = float(np.median(lr))
    return m, float(np.exp(m)), int(ok.sum())


def identity_point(diag, target):
    """Severity of the ground truth scored as its own prediction; stops unless it is one setting apart
    from the redistribution sweep and scores NO_ERROR in every section."""
    ident = diag[(diag.target == target) & (diag.family == IDENTITY)]
    sev = set(ident.severity.astype(float))
    redis = set(diag[(diag.target == target) & (diag.family == FAMILY)].severity.astype(float))
    n_redis = diag[(diag.target == target) & (diag.family == FAMILY)].groupby("severity").size()
    if len(sev) != 1 or sev & redis:
        raise AssertionError(f"{target}: the identity family sits at {sorted(sev)}, not one "
                             f"unperturbed setting apart from the redistribution grid {sorted(redis)}")
    if len(ident) != int(n_redis.iloc[0]) or n_redis.nunique() != 1:
        raise AssertionError(f"{target}: identity has {len(ident)} specimens, redistribution "
                             f"{sorted(n_redis.unique())} per severity")
    for m, v in NO_ERROR.items():
        if not np.all(ident[m].to_numpy(float) == v):
            raise AssertionError(f"{target}: the unperturbed truth does not score {m} = {v} in "
                                 f"every specimen")
    return sev.pop()


def constructed_curve(diag, target, unperturbed=True):
    """Median cc_ratio and median scores at each severity of the hMSC redistribution sweep, sorted by
    cc_ratio; with `unperturbed` the ground truth scored as its own prediction is one more point."""
    fams = (FAMILY, IDENTITY) if unperturbed else (FAMILY,)
    if unperturbed:
        identity_point(diag, target)
    d = diag[(diag.target == target) & (diag.family.isin(fams))]
    rows = []
    for sev, g in d.groupby("severity"):
        row = {"severity": float(sev), "cc_ratio": float(g.cc_ratio.median()), "n": len(g)}
        row.update({m: float(g[m].median()) for m in METRICS})
        rows.append(row)
    rows = sorted(rows, key=lambda r: r["cc_ratio"])
    if not all(a["cc_ratio"] < b["cc_ratio"] for a, b in zip(rows, rows[1:])):
        raise AssertionError(f"{target}: the constructed curve is not strictly monotonic in cc_ratio")
    return rows


def log_corr(truth, full):
    """Pearson of log true shell-to-core with log ratio per section, and on raw values; finite positive pairs."""
    t = np.asarray(truth, float); f = np.asarray(full, float)
    ok = np.isfinite(t) & np.isfinite(f) & (t > 0) & (f > 0)
    if ok.sum() <= 2:
        return float("nan"), float("nan")
    lg = float(np.corrcoef(np.log(t[ok]), np.log(f[ok] / t[ok]))[0, 1])
    raw = float(np.corrcoef(t[ok], f[ok] / t[ok])[0, 1])
    return lg, raw


def interpolate(curve, x):
    """Each score read off the sweep at the observed ratio `x`. Outside the sweep np.interp returns the
    end values; within_constructed_range flags it."""
    xs = [r["cc_ratio"] for r in curve]
    out = {"observed_cc_ratio": round(x, 4),
           "within_constructed_range": bool(xs[0] <= x <= xs[-1]),
           "constructed_range": [round(xs[0], 3), round(xs[-1], 3)]}
    lo = max([r for r in curve if r["cc_ratio"] <= x], key=lambda r: r["cc_ratio"], default=None)
    hi = min([r for r in curve if r["cc_ratio"] >= x], key=lambda r: r["cc_ratio"], default=None)
    out["bracketing_severity"] = [None if lo is None else lo["severity"],
                                  None if hi is None else hi["severity"]]
    for m in METRICS:
        out[m] = round(float(np.interp(x, xs, [r[m] for r in curve])), 4)
    return out


def _write(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader()
        for r in rows:
            w.writerow(r)


def main():
    cfg = load_config()
    diag = _read(cfg, DIAG)
    summary = {"stage": "derived_tables", "compute": "none, reads committed CSVs",
               "convention": "median log-ratio primary; exponential quoted (== median of per-specimen "
                             "ratios). Paired data, so pairing is preserved.",
               "caveat_table1": "constructed failures were built on hMSC substrate; the observed effect "
                                "is on MC3T3/ATDC5. The mapping is a counterfactual at matched "
                                "redistribution magnitude, not a claim the two failures are one object.",
               "severity_mapping": {}, "dilated_decomposition": {}}

    print("TABLE 1 - OBSERVED MISCALIBRATION PLACED ON THE CONSTRUCTED SEVERITY SCALE")
    print("  constructed failures are hMSC substrate; see the caveat in the docstring\n")
    srows, moved = [], set()
    for target in TARGETS:
        curve = constructed_curve(diag, target)
        before = constructed_curve(diag, target, unperturbed=False)
        print(f"  {target}: constructed redistribution sweep (hMSC, n={curve[0]['n']} per severity,"
              f" the unperturbed truth at severity {identity_point(diag, target):g})")
        print(f"    {'sev':>6} {'cc_ratio':>9} " + " ".join(f"{m:>8}" for m in METRICS))
        for r in curve:
            print(f"    {r['severity']:>6.2f} {r['cc_ratio']:>9.3f} " +
                  " ".join(f"{r[m]:>8.3f}" for m in METRICS))
        for cohort in COHORTS:
            o = _read(cfg, OBS.format(cohort=cohort, target=target))
            lr, ratio, n = med_log_ratio(o.cc_full, o.cc_truth)
            hit = interpolate(curve, ratio)
            rho, rho_raw = log_corr(o.cc_truth, o.cc_full)
            for got, want, form in ((rho, EXPECTED_LOG_CORR, "logarithms"), (rho_raw, EXPECTED_RAW_CORR, "raw")):
                if round(got, 3) != want[(target, cohort)]:
                    raise AssertionError(f"{target} {cohort}: correlation on {form} {got:+.4f}, "
                                         f"expected {want[(target, cohort)]:+.3f}")
            old = interpolate(before, ratio)
            if hit != old:
                moved.add((target, cohort))
                rev = EXPECTED_IDENTITY.get((target, cohort))
                if rev is None or hit["bracketing_severity"] != rev["bracketing_severity"]:
                    raise AssertionError(f"{target} {cohort}: bracket {hit['bracketing_severity']} "
                                         f"(was {old['bracketing_severity']}), not the one expected")
                if hit["constructed_range"] != old["constructed_range"]:
                    raise AssertionError(f"{target} {cohort}: the constructed range moved")
                for m in ("pearson", "ssim", "local"):
                    v = float(np.interp(ratio, [r["cc_ratio"] for r in curve], [r[m] for r in curve]))
                    if abs(v - rev[m][0]) > rev[m][1]:
                        raise AssertionError(f"{target} {cohort}: {m} {v:.6f}, expected "
                                             f"{rev[m][0]}")
                print(f"    {cohort} {target}: with the unperturbed point the bracket is "
                      f"{hit['bracketing_severity']}, not {old['bracketing_severity']}")
            row = {"target": target, "cohort": cohort, "n": n,
                   "median_logcal": round(lr, 4), "observed_cc_ratio": round(ratio, 4),
                   "corr_log_truth_vs_log_ratio": round(rho, 3),
                   **{k: v for k, v in hit.items() if k != "observed_cc_ratio"}}
            srows.append(row)
            summary["severity_mapping"][f"{cohort}_{target}"] = row
            flag = "" if hit["within_constructed_range"] else "  <-- EXTRAPOLATED, treat with care"
            print(f"    OBSERVED {cohort.upper():6} n={n:2}  logcal {lr:+.3f}  ratio {ratio:.3f}"
                  f"  (severity {hit['bracketing_severity'][0]} to {hit['bracketing_severity'][1]}){flag}")
            print(f"      at that magnitude the metrics read: " +
                  "  ".join(f"{m} {hit[m]:.3f}" for m in METRICS))
            print(f"      corr(log truth, log pred/truth) = {rho:+.2f}  (raw values {rho_raw:+.2f})")
        print()
    if moved != set(EXPECTED_IDENTITY):
        raise AssertionError(f"the unperturbed point moved {sorted(moved)}, expected "
                             f"{sorted(EXPECTED_IDENTITY)}")
    _write(cfg.outputs / "severity_mapping.csv", srows)

    print("\nTABLE 2 - DILATED SHELL/CORE DECOMPOSITION: is the rise rim amplification or core suppression?")
    print("  all summaries are median log-ratio, exponential in brackets\n")
    drows = []
    for cohort in COHORTS:
        for target in TARGETS:
            d = _read(cfg, DIL.format(cohort=cohort, target=target))
            print(f"  {cohort.upper():6} {target}")
            print(f"    {'RF(px)':>7} {'shell':>16} {'core':>16} {'cc':>16} {'corr':>7}")
            for D, g in d.groupby("max_dilation"):
                rf = int(g.receptive_field_px.iloc[0])
                sh_l, sh_r, _ = med_log_ratio(g.shell_full, g.shell_truth)
                co_l, co_r, _ = med_log_ratio(g.core_full, g.core_truth)
                cc_l, cc_r, n = med_log_ratio(g.cc_full, g.cc_truth)
                rho = (float(np.corrcoef(g.cc_truth, g.cc_full / g.cc_truth)[0, 1])
                       if len(g) > 2 else float("nan"))
                row = {"cohort": cohort, "target": target, "max_dilation": int(D),
                       "receptive_field_px": rf, "n": n,
                       "shell_logratio": round(sh_l, 4), "shell_ratio": round(sh_r, 3),
                       "core_logratio": round(co_l, 4), "core_ratio": round(co_r, 3),
                       "cc_logratio": round(cc_l, 4), "cc_ratio": round(cc_r, 3),
                       "corr_truth_vs_ratio": round(rho, 3)}
                drows.append(row)
                summary["dilated_decomposition"][f"{cohort}_{target}_d{int(D)}"] = row
                print(f"    {rf:>7} {sh_l:>+8.3f} [{sh_r:>4.2f}] {co_l:>+8.3f} [{co_r:>4.2f}] "
                      f"{cc_l:>+8.3f} [{cc_r:>4.2f}] {rho:>+7.2f}")
            print()
    _write(cfg.outputs / "dilated_decomposition.csv", drows)

    (cfg.outputs / "derived_tables_summary.json").write_text(json.dumps(summary, indent=2))
    print("  outputs: severity_mapping.csv / dilated_decomposition.csv / derived_tables_summary.json")
    print("  READ table 2 as: does the cc rise come from shell going UP or core going DOWN?")


if __name__ == "__main__":
    main()
