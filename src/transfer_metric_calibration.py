#!/usr/bin/env python3
r"""
transfer_metric_calibration.py - conventional scores, shell and core means and the error in radial
placement of the full-brightfield and outline-only models applied to MC3T3-E1 and ATDC5 without retraining.

Loads hmsc_{actin,nuclei}_{final,geom}_all_seed{seed} and stops if one is missing. Each section is scored at
Step 5 and Step 1 inside q["voi"]; shell and core means use the bands of cortex_core_ratio() on the spheroid
mask M, q["M"], and logcal_* is the log of the predicted over the true shell-to-core ratio. Every *_delta is
signed so that positive favours the full-brightfield model: for MAE and NRMSE it is outline-only minus full.

Writes transfer_metcal_{mc3t3,atdc5}_{actin,nuclei}_per_spheroid.csv and transfer_metcal_summary.json.
Run:  python src/transfer_metric_calibration.py
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json

import numpy as np
import torch

from dataset import load_config, qc_map, pool_records, seed_suffix
from measures import load_input, CORTEX, CORE
from measures import read_frozen_sigma
import ladder_common as LC
import ladder_eval as LE

NO_HOLDOUT = "1900-01-01"
FULL, GEOM = "full", "geometry_only"
CKPT = {
    ("actin", "full"):  "hmsc_actin_final_all_seed{seed}",
    ("nuclei", "full"): "hmsc_nuclei_final_all_seed{seed}",
    ("actin", "geom"):  "hmsc_actin_geom_all_seed{seed}",
    ("nuclei", "geom"): "hmsc_nuclei_geom_all_seed{seed}",
}
COHORTS = {
    "mc3t3": {"cell_type": "MC3T3-E1", "exclude": {"MC018", "MC029", "MC032", "MC033"}},
    "atdc5": {"cell_type": "ATDC5",    "exclude": set()},
}
LOWER_IS_BETTER = {"mae", "nrmse"}



def score_combo(cfg, cohort_key, target_role, dev, sigma, qc, seed):
    c = COHORTS[cohort_key]
    net_full = LE.load_checkpoint(cfg, CKPT[(target_role, "full")].format(seed=seed), dev,
                                "Run train_final_models.py and train_geometry_*.py first.")
    net_geom = LE.load_checkpoint(cfg, CKPT[(target_role, "geom")].format(seed=seed), dev,
                                "Run train_final_models.py and train_geometry_*.py first.")
    rows = []
    for rec in pool_records(cfg, c["cell_type"], c["exclude"], target_role):
        sid = rec["id"]; q = LC.frozen_quantities(cfg, sid, LC.SIZE)
        truth = load_input(cfg.canon / sid / f"{sid}_{target_role}.tif",
                           rec["target_channel"], LC.SIZE)[0].numpy().astype(np.float64)
        sf = LE.score_rung(net_full, LC.build_rung(FULL, q), q, q["voi"], truth, target_role,
                           sigma=sigma, dev=dev)
        sg = LE.score_rung(net_geom, LC.build_rung(GEOM, q), q, q["voi"], truth, target_role,
                           sigma=sigma, dev=dev)

        sh_t, co_t, cc_t = LE.shell_core_parts(q["S"], q["M"], truth)
        sh_f, co_f, cc_f = LE.shell_core_parts(q["S"], q["M"], sf["pred"])
        sh_g, co_g, cc_g = LE.shell_core_parts(q["S"], q["M"], sg["pred"])

        row = {"id": sid, "qc": qc.get(sid, "?"),
               "resid_full": round(sf["local"], 5), "resid_geom": round(sg["local"], 5),
               "resid_delta": round(LE.improvement(sf["local"], sg["local"], "resid", LOWER_IS_BETTER), 5),
               "ssim_full": round(sf["voi_ssim"], 5), "ssim_geom": round(sg["voi_ssim"], 5),
               "ssim_delta": round(LE.improvement(sf["voi_ssim"], sg["voi_ssim"], "ssim", LOWER_IS_BETTER), 5),
               "mae_full": round(sf["voi_mae"], 5), "mae_geom": round(sg["voi_mae"], 5),
               "mae_delta": round(LE.improvement(sf["voi_mae"], sg["voi_mae"], "mae", LOWER_IS_BETTER), 5),
               "nrmse_full": round(sf["voi_nrmse"], 5), "nrmse_geom": round(sg["voi_nrmse"], 5),
               "nrmse_delta": round(LE.improvement(sf["voi_nrmse"], sg["voi_nrmse"], "nrmse", LOWER_IS_BETTER), 5),
               "shell_truth": round(sh_t, 5), "core_truth": round(co_t, 5), "cc_truth": round(cc_t, 4),
               "shell_full": round(sh_f, 5), "core_full": round(co_f, 5), "cc_full": round(cc_f, 4),
               "shell_geom": round(sh_g, 5), "core_geom": round(co_g, 5), "cc_geom": round(cc_g, 4),
               "logcal_full": round(LE.logcal(cc_f, cc_t), 5),
               "logcal_geom": round(LE.logcal(cc_g, cc_t), 5),
               # score_rung's own ratio, always on q["M"]; must agree with cc_full and cc_geom
               "cc_full_scorerung": round(sf["shell_core"], 4),
               "cc_geom_scorerung": round(sg["shell_core"], 4)}
        rows.append(row)
    return rows


def _summ(rows, key):
    v = np.array([r[key] for r in rows], float)
    v = v[~np.isnan(v)]
    return {"median": round(float(np.median(v)), 5), "min": round(float(v.min()), 5),
            "max": round(float(v.max()), 5), "n_pos": int((v > 0).sum()), "n": len(v)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0,
                    help="which seed's source checkpoints to score")
    args = ap.parse_args()
    sfx = seed_suffix(args.seed)
    cfg = load_config()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sigma, _ = read_frozen_sigma(cfg)
    qc = qc_map(cfg)
    print(f"METRIC FAMILIES + calibration on the transfer cohorts | {dev} | "
          f"full=r5 vs geom=r1 | mask q['voi'] | shell/core on raw M | sigma {sigma}")
    print("all *_delta are IMPROVEMENT deltas for FULL over GEOMETRY (MAE/nRMSE flipped)\n")

    COLS = ["id", "qc",
            "resid_full", "resid_geom", "resid_delta",
            "ssim_full", "ssim_geom", "ssim_delta",
            "mae_full", "mae_geom", "mae_delta",
            "nrmse_full", "nrmse_geom", "nrmse_delta",
            "shell_truth", "core_truth", "cc_truth",
            "shell_full", "core_full", "cc_full",
            "shell_geom", "core_geom", "cc_geom",
            "logcal_full", "logcal_geom",
            "cc_full_scorerung", "cc_geom_scorerung"]
    summary = {"stage": "transfer_metric_calibration", "full_rung": FULL, "geom_rung": GEOM,
               "mask_metrics": "q['voi'] (dilated)", "mask_shellcore": "raw q['M']",
               "bands": {"CORTEX": list(CORTEX), "CORE": list(CORE)}, "sigma": sigma,
               "note": "cohorts separate, never pooled; no significance testing at these n",
               "combos": {}}

    for cohort_key in ("mc3t3", "atdc5"):
        for target_role in ("actin", "nuclei"):
            rows = score_combo(cfg, cohort_key, target_role, dev, sigma, qc, args.seed)
            LE.write_csv(cfg.outputs / f"transfer_metcal_{cohort_key}_{target_role}_per_spheroid{sfx}.csv",
                         COLS, rows)

            yes = [r for r in rows if r["qc"] == "yes"]
            key = f"{cohort_key}_{target_role}"
            summary["combos"][key] = {
                "full_cohort": {k: _summ(rows, k) for k in
                                ["resid_delta", "ssim_delta", "mae_delta", "nrmse_delta",
                                 "logcal_full", "logcal_geom"]},
                "yes_subset": {k: _summ(yes, k) for k in
                               ["resid_delta", "ssim_delta", "mae_delta", "nrmse_delta"]} if yes else None,
            }

            m = summary["combos"][key]["full_cohort"]
            print(f"  {cohort_key.upper():6} {target_role:6} n={len(rows):2}")
            for k in ("resid_delta", "ssim_delta", "mae_delta", "nrmse_delta"):
                s = m[k]
                print(f"      {k:12} {s['n_pos']:2}/{s['n']:<2} median {s['median']:+.4f}"
                      f"  [{s['min']:+.4f}, {s['max']:+.4f}]")
            lf, lg = m["logcal_full"], m["logcal_geom"]
            print(f"      logcal       full {lf['median']:+.3f}   geom {lg['median']:+.3f}"
                  f"   (0 = calibrated; + = rim over-imposed)")
            print(f"      shell/core   truth {np.median([r['shell_truth'] for r in rows]):.4f}"
                  f"/{np.median([r['core_truth'] for r in rows]):.4f}"
                  f"   full {np.median([r['shell_full'] for r in rows]):.4f}"
                  f"/{np.median([r['core_full'] for r in rows]):.4f}"
                  f"   geom {np.median([r['shell_geom'] for r in rows]):.4f}"
                  f"/{np.median([r['core_geom'] for r in rows]):.4f}")
            bad = [r["id"] for r in rows if abs(r["cc_full"] - r["cc_full_scorerung"]) > 1e-3]
            print(f"      shell/core reconciles with score_rung: {'YES' if not bad else 'NO -> ' + str(bad)}\n")

    (cfg.outputs / f"transfer_metcal_summary{sfx}.json").write_text(json.dumps(summary, indent=2))
    print(f"  outputs: transfer_metcal_{{mc3t3,atdc5}}_{{actin,nuclei}}_per_spheroid{sfx}.csv / transfer_metcal_summary{sfx}.json")
    print("  read by hand; cohorts separate, no gate.")


if __name__ == "__main__":
    main()
