#!/usr/bin/env python3
r"""
band_residual.py - residual correlation of the Step 5 and Step 1 predictions over the whole mask, the outer
shell and the core, for F-actin and nuclei. Scores saved models and trains nothing.
Residuals are each image less its radial reconstruction over the whole mask (nuclei on density maps); only
the support of the correlation is restricted to a band, so band values do not partition the whole-mask one.
Each correlation is written with the SD of both residuals in the band; it is left empty where either SD is
below 1e-8 or fewer than three pixels remain. --groups indomain scores each fold's held-out hMSC sections
with that fold's models, transfer scores MC3T3-E1 and ATDC5 with the models trained on all hMSC sections,
all does both. A partial run writes band_residual_{indomain,transfer}_per_spheroid.csv, but every run writes
band_residual_summary.json, so a partial run replaces a full run's summary. Seeds other than 0 add _seed<n>.
Run:  python src/band_residual.py
      python src/band_residual.py --role actin
      python src/band_residual.py --seed 1 --groups transfer
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import csv
import json

import numpy as np
import torch

from dataset import build_hmsc_loo_splits, cohort_records, load_config, seed_suffix
import ladder_eval as LE
from measures import load_input, radial_reconstruction, CORTEX, CORE, NBINS
from metrics import pearson
from measures import read_frozen_sigma, density_map
import ladder_common as LC

FOLDS = ["2020-06-20", "2020-06-23", "2020-06-25", "2020-06-27", "2020-06-30", "2020-07-02"]
FOLD_CKPT = "hmsc_{role}_ladder_{date}_{rung}_seed{seed}"
ALL_CKPT = {"full": "hmsc_{role}_final_all_seed{seed}", "geometry_only": "hmsc_{role}_geom_all_seed{seed}"}
RUNGS = (("r5", "full"), ("r1", "geometry_only"))
BANDS = {"shell": CORTEX, "core": CORE}




def band_residuals(q, truth, pred, role, sigma):
    """Residuals over the whole mask, then the correlation restricted to each band."""
    S, M = q["S"], q["M"]
    if role == "nuclei":
        truth, pred = density_map(truth, sigma), density_map(pred, sigma)
    rt = truth - radial_reconstruction(S, M, truth, NBINS)
    rp = pred - radial_reconstruction(S, M, pred, NBINS)
    finite = M & np.isfinite(rt) & np.isfinite(rp)

    out = {}
    for name, (lo, hi) in [("all", (0.0, 1.0))] + list(BANDS.items()):
        sel = finite & (S >= lo) & (S <= hi)
        n = int(sel.sum())
        st = float(rt[sel].std()) if n else float("nan")
        sp = float(rp[sel].std()) if n else float("nan")
        r = (pearson(rt[sel], rp[sel]) if (n >= 3 and st >= 1e-8 and sp >= 1e-8) else float("nan"))
        out[f"r_{name}"] = round(float(r), 5) if np.isfinite(r) else ""
        out[f"sd_truth_{name}"] = round(st, 6) if np.isfinite(st) else ""
        out[f"sd_pred_{name}"] = round(sp, 6) if np.isfinite(sp) else ""
        out[f"n_{name}"] = n
    return out


def score(cfg, rec, nets, role, group, sigma, dev):
    sid = rec["id"]
    q = LC.frozen_quantities(cfg, sid, LC.SIZE)
    truth = load_input(cfg.canon / sid / f"{sid}_{role}.tif",
                       rec["target_channel"], LC.SIZE)[0].numpy().astype(np.float64)
    row = {"group": group, "role": role, "id": sid}
    for tag, rung in RUNGS:
        b = band_residuals(q, truth, LE.predict(nets[tag], LC.build_rung(rung, q), dev), role, sigma)
        row.update({f"{k}_{tag}": v for k, v in b.items()})
    return row


def _agg(rows, key):
    v = np.array([r[key] for r in rows if r[key] != ""], float)
    v = v[np.isfinite(v)]
    if not v.size:
        return {"median": None, "n": 0, "n_pos": 0}
    return {"median": round(float(np.median(v)), 5), "n": int(v.size),
            "n_pos": int((v > 0).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=["actin", "nuclei", "both"], default="both")
    ap.add_argument("--seed", type=int, default=None, help="default: the configured seed")
    ap.add_argument("--groups", choices=["all", "transfer", "indomain"], default="all",
                    help="which rows to score; transfer reads no fold checkpoints")
    args = ap.parse_args()

    cfg = load_config()
    seed = cfg.seed if args.seed is None else args.seed
    sfx = seed_suffix(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sigma, _ = read_frozen_sigma(cfg)
    roles = ("actin", "nuclei") if args.role == "both" else (args.role,)
    want_indomain = args.groups in ("all", "indomain")
    want_transfer = args.groups in ("all", "transfer")
    stem = "band_residual" if args.groups == "all" else f"band_residual_{args.groups}"

    print("BAND-RESOLVED RESIDUAL CONCORDANCE - decomposition of Eq. 2, no training")
    print("  residuals formed over the FULL mask; only the correlation support is restricted")
    print("  correlations do not decompose additively; band values will not sum to the global one\n")

    rows = []
    for role in roles:
        for date in (FOLDS if want_indomain else []):
            _, val = build_hmsc_loo_splits(cfg.manifest, holdout_date=date, target_role=role)
            nets = {tag: LE.load_checkpoint(cfg, FOLD_CKPT.format(role=role, date=date, rung=rung, seed=seed), dev,
                                            "Run the ladder refit for this fold first.")
                    for tag, rung in RUNGS}
            for rec in val:
                rows.append(score(cfg, rec, nets, role, "hmsc_heldout", sigma, dev))
            print(f"  {role:6} in-domain {date}: {len(val)} specimens")

        if not want_transfer:
            continue
        nets = {tag: LE.load_checkpoint(cfg, ALL_CKPT[rung].format(role=role, seed=seed), dev,
                               "Run the training script for this arm first.") for tag, rung in RUNGS}
        for ck in ("mc3t3", "atdc5"):
            recs = cohort_records(cfg, ck, role)
            for rec in recs:
                rows.append(score(cfg, rec, nets, role, ck, sigma, dev))
            print(f"  {role:6} transfer {ck}: {len(recs)} specimens")

    with open(cfg.outputs / f"{stem}_per_spheroid{sfx}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader()
        for r in rows:
            w.writerow(r)

    summary = {"stage": stem, "groups_scored": args.groups,
               "decomposition": "residuals over the full mask per Eq. 2; correlation support restricted "
                                "to each band. Not an additive partition.",
               "bands": {"shell": list(CORTEX), "core": list(CORE)},
               "arms": {"r5": "full input", "r1": "geometry only, the floor"},
               "groups": {}}
    print(f"\n  {'group':13} {'role':7} {'arm':4} {'band':6} {'n':>3} {'r median':>9} {'n>0':>6} "
          f"{'sd_truth':>9} {'sd_pred':>9}")
    for role in roles:
        for group in ("hmsc_heldout", "mc3t3", "atdc5"):
            sub = [r for r in rows if r["group"] == group and r["role"] == role]
            if not sub:
                continue
            for tag, _ in RUNGS:
                for band in ("all", "shell", "core"):
                    ag = _agg(sub, f"r_{band}_{tag}")
                    st = _agg(sub, f"sd_truth_{band}_{tag}")["median"]
                    sp = _agg(sub, f"sd_pred_{band}_{tag}")["median"]
                    summary["groups"].setdefault(f"{group}_{role}", {})[f"{tag}_{band}"] = {
                        **ag, "sd_truth": st, "sd_pred": sp}
                    m = "  n/a" if ag["median"] is None else f"{ag['median']:+9.4f}"
                    print(f"  {group:13} {role:7} {tag:4} {band:6} {ag['n']:3} {m} "
                          f"{ag['n_pos']:>3}/{ag['n']:<2} "
                          f"{'' if st is None else f'{st:9.5f}'} "
                          f"{'' if sp is None else f'{sp:9.5f}'}")
            print()

    (cfg.outputs / f"band_residual_summary{sfx}.json").write_text(json.dumps(summary, indent=2))
    print(f"  outputs: band_residual_per_spheroid{sfx}.csv / band_residual_summary{sfx}.json")
    print("  read sd_pred beside every correlation: a zero with a flat prediction is a different")
    print("  finding from a zero with a structured one. r1 is the floor, not a result.")


if __name__ == "__main__":
    main()
