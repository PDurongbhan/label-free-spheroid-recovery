#!/usr/bin/env python3
r"""
band_support.py - radial profiles of the ground truth, and its shell-to-core ratio over a grid of band
edges, for every section of hMSC, MC3T3-E1 and ATDC5. Reads images only; no model.
Each profile is the mean of the ground truth in NBINS equal bins of the normalised boundary distance, inside
the mask. Per section: peak (bin centre of the maximum), half_max (first bin after the peak below the
midpoint of peak and minimum), plateau (first bin from which the profile stays within PLATEAU_TOL of the
peak-to-minimum range of its minimum), and the shell-to-core ratio for each pair of CORTEX_GRID and
CORE_GRID. Grid summaries are the exponential of the median log ratio.
Writes band_support_per_spheroid.csv, band_support_summary.json, band_support_profiles_per_spheroid.csv
(one row per section and bin) and band_support_profiles.png, which is skipped with a printed line if
plotting fails.
Run:  python src/band_support.py
      python src/band_support.py --role actin
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import csv
import json

import numpy as np

from dataset import cohort_records, load_config
from measures import load_input, CORTEX, CORE, NBINS
import ladder_common as LC

COHORTS = ("hmsc", "mc3t3", "atdc5")
CORTEX_GRID = (0.10, 0.15, 0.20, 0.25, 0.30)
CORE_GRID = (0.40, 0.50, 0.60)
PLATEAU_TOL = 0.10


def profile(S, M, img, nbins=NBINS):
    edges = np.linspace(0.0, 1.0, nbins + 1)
    d, v = S[M], img[M]
    idx = np.clip(np.digitize(d, edges) - 1, 0, nbins - 1)
    p = np.array([v[idx == b].mean() if (idx == b).any() else np.nan for b in range(nbins)])
    return (edges[:-1] + edges[1:]) / 2, p


def landmarks(centres, p):
    """Peak, half-max crossing after it, and plateau onset. The plateau is measured from the profile
    minimum, not from the core band, so that it does not assume the band it supports."""
    empty = {"peak": "", "half_max": "", "plateau": "", "peak_value": "", "min_value": ""}
    if np.isfinite(p).sum() < 4:
        return empty
    pk_i = int(np.nanargmax(p))
    lo = float(np.nanmin(p))
    span = float(p[pk_i]) - lo
    half = lo + 0.5 * span
    after = [i for i in range(pk_i, len(p)) if np.isfinite(p[i]) and p[i] < half]
    plateau = np.nan
    for i in range(len(p)):
        tail = p[i:][np.isfinite(p[i:])]
        if tail.size and np.all(tail - lo <= PLATEAU_TOL * span):
            plateau = centres[i]
            break
    return {"peak": round(float(centres[pk_i]), 4),
            "half_max": round(float(centres[after[0]]), 4) if after else "",
            "plateau": round(float(plateau), 4) if np.isfinite(plateau) else "",
            "peak_value": round(float(p[pk_i]), 5), "min_value": round(lo, 5)}


def cc_at(S, M, img, cu, cl):
    d, v = S[M], img[M]
    sh, co = v[d <= cu], v[d >= cl]
    if not sh.size or not co.size or co.mean() <= 0:
        return float("nan")
    return float(sh.mean() / co.mean())


def geo(vals):
    v = np.array([x for x in vals if np.isfinite(x) and x > 0], float)
    return round(float(np.exp(np.median(np.log(v)))), 4) if v.size else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=["actin", "nuclei", "both"], default="both")
    args = ap.parse_args()

    cfg = load_config()
    roles = ("actin", "nuclei") if args.role == "both" else (args.role,)

    print("BAND SUPPORT - truth only, canonical images, pipeline mask and binning")
    print(f"  radial profile in {NBINS} bins, as Eq. 1; frozen bands {CORTEX} and {CORE}\n")

    rows, profs = [], {}
    for role in roles:
        for ck in COHORTS:
            recs = cohort_records(cfg, ck, role)
            for rec in recs:
                sid = rec["id"]
                q = LC.frozen_quantities(cfg, sid, LC.SIZE)
                t = load_input(cfg.canon / sid / f"{sid}_{role}.tif",
                               rec["target_channel"], LC.SIZE)[0].numpy().astype(np.float64)
                centres, p = profile(q["S"], q["M"], t)
                profs[(role, ck, sid)] = p
                row = {"role": role, "cohort": ck, "id": sid, **landmarks(centres, p)}
                for cu in CORTEX_GRID:
                    for cl in CORE_GRID:
                        row[f"cc_{cu:.2f}_{cl:.2f}"] = round(cc_at(q["S"], q["M"], t, cu, cl), 4)
                rows.append(row)
            print(f"  {role:6} {ck:6} {len(recs)} specimens")

    with open(cfg.outputs / "band_support_per_spheroid.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader()
        for r in rows:
            w.writerow(r)

    summary = {"stage": "band_support", "nbins": NBINS,
               "frozen_bands": {"cortex": list(CORTEX), "core": list(CORE)},
               "plateau_rule": f"within {PLATEAU_TOL:.0%} of the peak-to-minimum range of the minimum, "
                               "measured against the profile minimum rather than the core band",
               "landmarks": {}, "grid": {}}

    print(f"\n  {'role':7} {'cohort':7} {'n':>3} {'peak':>18} {'half-max':>18} {'plateau':>18}")
    for role in roles:
        for ck in COHORTS:
            s = [r for r in rows if r["role"] == role and r["cohort"] == ck]
            if not s:
                continue
            def col(k):
                v = [r[k] for r in s if r.get(k, "") != ""]
                return (round(float(np.median(v)), 4), round(float(np.max(v)), 4), len(v)) if v else None
            pk, hm, pl = col("peak"), col("half_max"), col("plateau")
            # n counts the cohort; a landmark is undefined where a profile never reaches it, so each
            # landmark's median is over its own, possibly smaller, count of sections
            summary["landmarks"][f"{ck}_{role}"] = {
                "n": len(s), "peak_median": pk[0], "peak_max": pk[1], "peak_n": pk[2],
                "half_max_median": hm[0] if hm else None, "half_max_max": hm[1] if hm else None,
                "half_max_n": hm[2] if hm else 0,
                "plateau_median": pl[0] if pl else None, "plateau_max": pl[1] if pl else None,
                "plateau_n": pl[2] if pl else 0}
            f = lambda t: f"{t[0]:.3f} (max {t[1]:.3f}, n={t[2]})" if t else "n/a"
            print(f"  {role:7} {ck:7} {len(s):3} {f(pk):>18} {f(hm):>18} {f(pl):>18}")

    print(f"\n  band-width grid, median shell-to-core. Frozen cell marked *")
    for role in roles:
        for ck in COHORTS:
            s = [r for r in rows if r["role"] == role and r["cohort"] == ck]
            if not s:
                continue
            print(f"    {role} {ck}:")
            print("      cortex\\core " + "".join(f"{cl:>10.2f}" for cl in CORE_GRID))
            for cu in CORTEX_GRID:
                line = f"      {cu:>11.2f}"
                for cl in CORE_GRID:
                    g = geo([r[f"cc_{cu:.2f}_{cl:.2f}"] for r in s])
                    star = "*" if (cu == CORTEX[1] and cl == CORE[0]) else " "
                    summary["grid"].setdefault(f"{ck}_{role}", {})[f"{cu:.2f}_{cl:.2f}"] = g
                    line += f"{g:>9.2f}{star}"
                print(line)
            vals = list(summary["grid"][f"{ck}_{role}"].values())
            print(f"      range {min(vals):.2f} to {max(vals):.2f}, "
                  f"frozen cell {summary['grid'][f'{ck}_{role}'][f'{CORTEX[1]:.2f}_{CORE[0]:.2f}']:.2f}")

    (cfg.outputs / "band_support_summary.json").write_text(json.dumps(summary, indent=2))

    edges = np.linspace(0.0, 1.0, NBINS + 1)
    bin_centres = (edges[:-1] + edges[1:]) / 2      # the same bins profile() uses
    pf = cfg.outputs / "band_support_profiles_per_spheroid.csv"
    with pf.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["role", "cohort", "id", "bin_centre", "value"])
        for (role_, ck_, sid_), p in profs.items():
            for c, v in zip(bin_centres, p):
                w.writerow([role_, ck_, sid_, f"{c:.6f}",
                            "" if np.isnan(v) else f"{v:.6f}"])
    print(f"  wrote {pf.name}: {len(profs)} profiles x {NBINS} bins")

    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        centres = (np.linspace(0, 1, NBINS + 1)[:-1] + np.linspace(0, 1, NBINS + 1)[1:]) / 2
        fig, ax = plt.subplots(len(roles), len(COHORTS),
                               figsize=(4.2 * len(COHORTS), 3.6 * len(roles)), squeeze=False)
        for i, role in enumerate(roles):
            for j, ck in enumerate(COHORTS):
                b = ax[i][j]
                b.axvspan(*CORTEX, color="0.88"); b.axvspan(*CORE, color="0.94")
                stack = [profs[k] for k in profs if k[0] == role and k[1] == ck]
                for p in stack:
                    b.plot(centres, p, lw=0.7, alpha=0.5)
                if stack:
                    b.plot(centres, np.nanmedian(np.vstack(stack), axis=0), color="k", lw=2)
                b.set_title(f"{ck} {role} (n={len(stack)})", fontsize=9)
                b.set_xlabel("normalised depth (0 = rim)")
                if j == 0:
                    b.set_ylabel("intensity")
        fig.suptitle("Truth radial profiles on canonical images. Shaded: frozen cortex and core bands. "
                     "Black = median.", fontsize=10)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(cfg.outputs / "band_support_profiles.png", dpi=140)
        plt.close(fig)
    except Exception as e:
        print(f"  (figure skipped: {type(e).__name__}: {e})")

    print("\n  outputs: band_support_per_spheroid.csv / _summary.json / _profiles.png")
    print("  the peak and plateau columns are what section 4.2 cites; the grid is the stability claim")


if __name__ == "__main__":
    main()
