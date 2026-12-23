#!/usr/bin/env python3
r"""
scoring_check.py - recomputes reference values through the current scoring code and requires them to agree.

Reads saved models and the tables in --reference (default: the configured outputs folder); trains nothing.
Stops first if a table of EXPECTED is absent, short of its rows or missing a group, since a comparison over
a truncated table passes. Then recomputes, for every section with --full or a sample without it: the
ground truth's shell-to-core ratio and radial-profile peak; the band-resolved residual correlation of one
fold's full-brightfield and outline-only models; and the shell-to-core ratio, conventional scores and
residual correlation of the all-hMSC full-brightfield models on MC3T3-E1 and ATDC5. Each value, rounded
to the decimals stored, must equal the stored one; there is no tolerance.
Prints "SCORING CHECK PASSED", or "SCORING CHECK FAILED" with the mismatches.
Run:  python src/scoring_check.py --reference /path/to/reference/outputs
      python src/scoring_check.py --full
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse

import numpy as np
import envcheck  # noqa: F401  crashes here, with a diagnosis, if the BLAS is mixed
import pandas as pd
import torch

from dataset import build_hmsc_loo_splits, cohort_records, load_config, seed_suffix
from measures import load_input, cortex_core_ratio, radial_reconstruction, CORTEX, CORE, NBINS
from metrics import pearson
from model import UNet
import ladder_common as LC
import ladder_eval as LE
from measures import density_map, read_frozen_sigma

SAMPLE = 4

# Per reference table: (rows, column, values that column holds in full); each must agree with its table.
EXPECTED = {
    "band_residual_per_spheroid{sfx}.csv": (96, "role", {"actin", "nuclei"}),
    "band_support_per_spheroid.csv": (96, "role", {"actin", "nuclei"}),
    "gactin_control_per_spheroid.csv": (9, None, None),
    "transfer_metcal_mc3t3_actin_per_spheroid{sfx}.csv": (11, None, None),
    "transfer_metcal_atdc5_actin_per_spheroid{sfx}.csv": (7, None, None),
    "transfer_metcal_mc3t3_nuclei_per_spheroid{sfx}.csv": (11, None, None),
    "transfer_metcal_atdc5_nuclei_per_spheroid{sfx}.csv": (7, None, None),
}
# Checkpoint names always carry the seed; reference file names carry it only for seeds other than 0,
# as seed_suffix returns it.
FOLD_CKPT = "hmsc_{role}_ladder_{date}_{rung}_seed{seed}"
ALL_CKPT = {"full": "hmsc_{role}_final_all_seed{seed}",
            "geometry_only": "hmsc_{role}_geom_all_seed{seed}"}


def check_references(ref, sfx):
    """Every reference table is present and complete. Returns a list of complaints, empty when sound."""
    bad = []
    for pattern, (n_rows, col, want) in EXPECTED.items():
        f = ref / pattern.format(sfx=sfx)
        if not f.exists():
            bad.append(f"{f.name}: absent")
            continue
        d = pd.read_csv(f)
        if len(d) != n_rows:
            bad.append(f"{f.name}: {len(d)} rows, expected {n_rows} "
                       "(a partial run may have overwritten it)")
        if col and col in d.columns:
            missing = want - set(d[col].astype(str))
            if missing:
                bad.append(f"{f.name}: {col} missing {sorted(missing)}")
    return bad


def decimals(x):
    s = str(x)
    return len(s.split(".")[1]) if "." in s else 0


def agree(stored, got):
    """Exact at the stored precision. Returns (ok, rounded_got)."""
    if not np.isfinite(stored) or not np.isfinite(got):
        return (not np.isfinite(stored)) and (not np.isfinite(got)), got
    r = round(float(got), decimals(stored))
    return r == float(stored), r


def load_net(cfg, name, dev, _c={}):
    if name not in _c:
        d = cfg.runs / name
        if not (d / "model.pt").exists():
            raise SystemExit(f"checkpoint missing: {d}")
        n = UNet(base=32)
        n.load_state_dict(torch.load(d / "model.pt", map_location=dev))
        _c[name] = n.to(dev).eval()
    return _c[name]


def truth_of(cfg, rec, role):
    sid = rec["id"]
    return load_input(cfg.canon / sid / f"{sid}_{role}.tif",
                      rec["target_channel"], LC.SIZE)[0].numpy().astype(np.float64)


def check_truth_placement(cfg, ref, n):
    """Shell-to-core ratio of the ground truth against the reference G-actin control table; uses no model."""
    tab = pd.read_csv(ref / "gactin_control_per_spheroid.csv")
    ids = set(tab.id[:n]) if n else set(tab.id)
    recs = {r["id"]: r for r in cohort_records(cfg, "hmsc", "actin")}
    bad = []
    for _, row in tab[tab.id.isin(ids)].iterrows():
        q = LC.frozen_quantities(cfg, row.id, LC.SIZE)
        got = cortex_core_ratio(q["S"], q["M"], truth_of(cfg, recs[row.id], "actin"))
        ok, r = agree(row.F_cc, got)
        if not ok:
            bad.append((row.id, "F_cc", row.F_cc, r))
    return len(tab[tab.id.isin(ids)]), bad


def check_radial_profile(cfg, ref, n):
    """Peak of the ground truth's radial profile against the reference band-support table; uses no model."""
    tab = pd.read_csv(ref / "band_support_per_spheroid.csv")
    tab = tab[tab.role == "actin"]
    ids = list(tab.id[:n]) if n else list(tab.id)
    recs = {r["id"]: r for r in cohort_records(cfg, "hmsc", "actin")}
    bad = []
    for _, row in tab[tab.id.isin(ids)].iterrows():
        if row.id not in recs:
            continue
        q = LC.frozen_quantities(cfg, row.id, LC.SIZE)
        t = truth_of(cfg, recs[row.id], "actin")
        d, v = q["S"][q["M"]], t[q["M"]]
        e = np.linspace(0, 1, NBINS + 1)
        idx = np.clip(np.digitize(d, e) - 1, 0, NBINS - 1)
        p = np.array([v[idx == b].mean() if (idx == b).any() else np.nan for b in range(NBINS)])
        got = ((e[:-1] + e[1:]) / 2)[int(np.nanargmax(p))]
        ok, r = agree(row.peak, got)
        if not ok:
            bad.append((row.id, "peak", row.peak, r))
    return len(tab[tab.id.isin(ids)]), bad


def check_band(cfg, ref, n, sigma, dev, seed, sfx):
    """Band-resolved residual correlation of one fold's Step 5 and Step 1 models against the reference values."""
    tab = pd.read_csv(ref / f"band_residual_per_spheroid{sfx}.csv")
    bad, seen = [], 0
    for role in ("actin", "nuclei"):
        for date in ("2020-06-23",):
            _, val = build_hmsc_loo_splits(cfg.manifest, holdout_date=date, target_role=role)
            nets = {t: load_net(cfg, FOLD_CKPT.format(role=role, date=date, rung=r, seed=seed), dev)
                    for t, r in (("r5", "full"), ("r1", "geometry_only"))}
            for rec in (val[:n] if n else val):
                row = tab[(tab.id == rec["id"]) & (tab.role == role)
                          & (tab.group == "hmsc_heldout")]
                if row.empty:
                    continue
                row = row.iloc[0]; seen += 1
                q = LC.frozen_quantities(cfg, rec["id"], LC.SIZE)
                t = truth_of(cfg, rec, role)
                for tag, rung in (("r5", "full"), ("r1", "geometry_only")):
                    with torch.no_grad():
                        x = torch.from_numpy(LC.build_rung(rung, q).astype("float32"))[None, None].to(dev)
                        p = nets[tag](x)[0, 0].float().cpu().numpy().astype(np.float64)
                    tt, pp = (t, p)
                    if role == "nuclei":
                        tt, pp = density_map(t, sigma), density_map(p, sigma)
                    rt = tt - radial_reconstruction(q["S"], q["M"], tt, NBINS)
                    rp = pp - radial_reconstruction(q["S"], q["M"], pp, NBINS)
                    fin = q["M"] & np.isfinite(rt) & np.isfinite(rp)
                    for band, (lo, hi) in (("all", (0.0, 1.0)), ("shell", CORTEX), ("core", CORE)):
                        sel = fin & (q["S"] >= lo) & (q["S"] <= hi)
                        got = pearson(rt[sel], rp[sel]) if sel.sum() >= 3 else float("nan")
                        col = f"r_{band}_{tag}"
                        ok, r = agree(row[col], got)
                        if not ok:
                            bad.append((rec["id"], f"{role} {col}", row[col], r))
    return seen, bad


def check_conventional(cfg, ref, n, sigma, dev, seed, sfx):
    """Shell-to-core, conventional scores and residual correlation on MC3T3-E1 and ATDC5 against the reference."""
    bad, seen = [], 0
    for role in ("actin", "nuclei"):
        nets = {t: load_net(cfg, ALL_CKPT[r].format(role=role, seed=seed), dev)
                for t, r in (("full", "full"), ("geom", "geometry_only"))}
        for ck in ("mc3t3", "atdc5"):
            tab = pd.read_csv(ref / f"transfer_metcal_{ck}_{role}_per_spheroid{sfx}.csv")
            recs = cohort_records(cfg, ck, role)
            for rec in (recs[:n] if n else recs):
                row = tab[tab.id == rec["id"]]
                if row.empty:
                    continue
                row = row.iloc[0]; seen += 1
                q = LC.frozen_quantities(cfg, rec["id"], LC.SIZE)
                t = truth_of(cfg, rec, role)
                s = LE.score_rung(nets["full"], LC.build_rung("full", q), q, q["voi"], t, role,
                                  sigma=sigma, dev=dev)
                for col, val in (("cc_full", s["shell_core"]), ("ssim_full", s["voi_ssim"]),
                                 ("mae_full", s["voi_mae"]), ("nrmse_full", s["voi_nrmse"]),
                                 ("resid_full", s["local"])):
                    if col not in row:
                        continue
                    ok, r = agree(row[col], val)
                    if not ok:
                        bad.append((rec["id"], f"{role} {ck} {col}", row[col], r))
    return seen, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--seed", type=int, default=0,
                    help="which seed's checkpoints and reference files to compare")
    ap.add_argument("--reference", default=None,
                    help="directory holding the committed values; defaults to the configured outputs")
    args = ap.parse_args()

    cfg = load_config()
    from pathlib import Path
    ref = Path(args.reference) if args.reference else cfg.outputs
    if not ref.exists():
        raise SystemExit(f"reference directory not found: {ref}")
    sfx = seed_suffix(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sigma, _ = read_frozen_sigma(cfg._replace(outputs=ref))
    n = None if args.full else SAMPLE

    print(f"SCORING CHECK - recompute against committed values | {dev} | reference {ref}\n  | seed {args.seed} | "
          f"{'every specimen' if args.full else f'{SAMPLE} per group'}")
    problems = check_references(ref, sfx)
    if problems:
        print("  REFERENCE TABLES INCOMPLETE - refusing to compare against them:")
        for p in problems:
            print(f"      {p}")
        raise SystemExit("a comparison against a truncated reference passes while silently "
                         "checking less than it should; restore the tables and re-run")
    print(f"  {len(EXPECTED)} reference tables present and complete")
    print("  exact at the stored precision; a tolerance would hide the shifts this is for\n")

    total_bad = 0
    for name, fn in (("truth placement      ", lambda: check_truth_placement(cfg, ref, n)),
                     ("radial profile       ", lambda: check_radial_profile(cfg, ref, n)),
                     ("band-resolved        ", lambda: check_band(cfg, ref, n, sigma, dev, args.seed, sfx)),
                     ("conventional scores  ", lambda: check_conventional(cfg, ref, n, sigma, dev, args.seed, sfx))):
        seen, bad = fn()
        total_bad += len(bad)
        print(f"  {name} {seen:3} specimen(s)  {'OK' if not bad else f'{len(bad)} MISMATCH'}")
        for sid, col, stored, got in bad[:8]:
            print(f"      {sid} {col}: committed {stored}, recomputed {got}")
        if len(bad) > 8:
            print(f"      ... {len(bad)-8} more")

    print("\n" + "=" * 62)
    if total_bad == 0:
        print("SCORING CHECK PASSED - every recomputed value matches the committed one.")
    else:
        print(f"SCORING CHECK FAILED - {total_bad} mismatch(es). A scoring path has changed.")


if __name__ == "__main__":
    main()
