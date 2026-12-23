#!/usr/bin/env python3
r"""
transfer_fold_source.py - the full-brightfield and outline-only models of each cross-validation fold applied
to MC3T3-E1 and ATDC5 without retraining, beside the pair trained on all hMSC sections. Trains nothing.

Loads hmsc_{role}_ladder_{date}_{full,geometry_only}_seed{seed} for each fold of FOLDS and
hmsc_{role}_{final,geom}_all_seed{seed}, and stops if one is missing. Each source scores every section at
Step 5 and Step 1 inside q["voi"], and its rows carry it in the source column. The rows of the all-hMSC
pair (source all30) are compared with the reference transfer_floor_{cohort}_{target}_per_spheroid.csv,
which must be present; the worst difference is printed and kept in the summary, and the run goes on.

Writes transfer_foldsrc_{mc3t3,atdc5}_{actin,nuclei}_per_spheroid.csv and transfer_foldsrc_summary.json.
Run:  python src/transfer_fold_source.py
"""

import argparse
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json

import numpy as np
import torch

from dataset import pool_records, load_config, qc_map, seed_suffix
from measures import load_input
from measures import read_frozen_sigma
import ladder_common as LC
import ladder_eval as LE

NO_HOLDOUT = "1900-01-01"
FULL, GEOM = "full", "geometry_only"
FOLDS = ["2020-06-20", "2020-06-23", "2020-06-25", "2020-06-27", "2020-06-30", "2020-07-02"]
ALL30 = "all30"
SOURCES = [ALL30] + FOLDS

CKPT_ALL = {("actin", FULL): "hmsc_actin_final_all_seed{seed}", ("actin", GEOM): "hmsc_actin_geom_all_seed{seed}",
            ("nuclei", FULL): "hmsc_nuclei_final_all_seed{seed}", ("nuclei", GEOM): "hmsc_nuclei_geom_all_seed{seed}"}
COHORTS = {
    "mc3t3": {"cell_type": "MC3T3-E1", "exclude": {"MC018", "MC029", "MC032", "MC033"}},
    "atdc5": {"cell_type": "ATDC5",    "exclude": set()},
}
# written by transfer_geometry_floor.py; the all-30 pair must reproduce its columns
GATE_SRC = "transfer_floor_{cohort}_{target}_per_spheroid.csv"
GATE_COLS = {"resid_full": "resid_full", "resid_geom": "resid_geom", "resid_delta": "resid_delta",
             "cc_truth": "cc_truth", "cc_full": "cc_full", "cc_geom": "cc_geom"}
LOWER_IS_BETTER = {"mae", "nrmse"}


def _ckpt_dir(cfg, role, arm, source, seed):
    if source == ALL30:
        return cfg.runs / CKPT_ALL[(role, arm)].format(seed=seed)
    return cfg.runs / f"hmsc_{role}_ladder_{source}_{arm}_seed{seed}"



def _load_gate(cfg, cohort, target):
    p = cfg.outputs / GATE_SRC.format(cohort=cohort, target=target)
    if not p.exists():
        raise SystemExit(f"REQUIRED ARTEFACT MISSING: {p}\n"
                         "  the all-30 arm is gated against the committed geometry-floor CSV. Restore it first.")
    import pandas as pd
    d = pd.read_csv(p)
    return {str(r["id"]): r for _, r in d.iterrows()}


def score(cfg, cohort_key, target_role, source, dev, sigma, qc, seed):
    c = COHORTS[cohort_key]
    net_full = LE.load_checkpoint(cfg, _ckpt_dir(cfg, target_role, FULL, source, seed).name, dev,
                               f"Per-fold models come from the ladder refits and base rungs; "
                               f"the all-30 pair from train_final_models.py and train_geometry_*.py.")
    net_geom = LE.load_checkpoint(cfg, _ckpt_dir(cfg, target_role, GEOM, source, seed).name, dev,
                               f"Per-fold models come from the ladder refits and base rungs; "
                               f"the all-30 pair from train_final_models.py and train_geometry_*.py.")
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
        rows.append({
            "source": source, "id": sid, "qc": qc.get(sid, "?"),
            "resid_full": round(sf["local"], 5), "resid_geom": round(sg["local"], 5),
            "resid_delta": round(sf["local"] - sg["local"], 5),
            "ssim_delta": round(LE.improvement(sf["voi_ssim"], sg["voi_ssim"], "ssim", LOWER_IS_BETTER), 5),
            "mae_delta": round(LE.improvement(sf["voi_mae"], sg["voi_mae"], "mae", LOWER_IS_BETTER), 5),
            "nrmse_delta": round(LE.improvement(sf["voi_nrmse"], sg["voi_nrmse"], "nrmse", LOWER_IS_BETTER), 5),
            "shell_truth": round(sh_t, 5), "core_truth": round(co_t, 5), "cc_truth": round(cc_t, 4),
            "shell_full": round(sh_f, 5), "core_full": round(co_f, 5), "cc_full": round(cc_f, 4),
            "shell_geom": round(sh_g, 5), "core_geom": round(co_g, 5), "cc_geom": round(cc_g, 4),
            "logcal_full": round(LE.logcal(cc_f, cc_t), 5), "logcal_geom": round(LE.logcal(cc_g, cc_t), 5)})
    return rows


def _check_all30(gate, rows):
    """Worst absolute difference of the all30 rows from the reference transfer_floor CSV, and where."""
    worst, where = 0.0, ""
    for r in rows:
        ref = gate.get(str(r["id"]))
        if ref is None:
            return float("inf"), f"{r['id']} absent from the committed geometry-floor CSV"
        for mine, theirs in GATE_COLS.items():
            if theirs not in ref:
                continue
            d = abs(float(r[mine]) - float(ref[theirs]))
            if d > worst:
                worst, where = d, f"{r['id']} {mine} {r[mine]} vs committed {ref[theirs]}"
    return worst, where


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None, help="default: the configured seed")
    args = ap.parse_args()

    cfg = load_config()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sigma, _ = read_frozen_sigma(cfg)
    qc = qc_map(cfg)
    seed = cfg.seed if args.seed is None else args.seed
    sfx = seed_suffix(seed)

    COLS = ["source", "id", "qc", "resid_full", "resid_geom", "resid_delta",
            "ssim_delta", "mae_delta", "nrmse_delta",
            "shell_truth", "core_truth", "cc_truth", "shell_full", "core_full", "cc_full",
            "shell_geom", "core_geom", "cc_geom", "logcal_full", "logcal_geom"]

    print(f"SOURCE-COMPOSITION ROBUSTNESS of the transfer result | {dev} | inference only")
    print(f"  full=r5 vs geom=r1, mask q['voi'], sigma {sigma:.4f}")
    print(f"  {len(SOURCES)} sources per target: all-30 (the primary, scored as a GATE) + {len(FOLDS)} per-fold models")
    print("  fold results are reported SEPARATELY and never pooled; the all-30 model stays primary\n")

    summary = {"stage": "transfer_fold_source", "sources": SOURCES, "mask": "q['voi'] (dilated)",
               "sigma": sigma, "load_bearing": "resid_delta = resid_full - resid_geom",
               "rules": "per-source separately; never pooled; all-30 stays primary; cohorts separate",
               "gate": {}, "combos": {}}

    for cohort_key in ("mc3t3", "atdc5"):
        for target_role in ("actin", "nuclei"):
            gate = _load_gate(cfg, cohort_key, target_role)
            all_rows, per_source = [], {}
            for source in SOURCES:
                rows = score(cfg, cohort_key, target_role, source, dev, sigma, qc, seed)
                all_rows += rows
                v = np.array([r["resid_delta"] for r in rows], float)
                per_source[source] = {"n": len(v), "n_pos": int((v > 0).sum()),
                                      "median": round(float(np.median(v)), 5),
                                      "min": round(float(v.min()), 5), "max": round(float(v.max()), 5)}
                if source == ALL30:
                    worst, where = _check_all30(gate, rows)
                    summary["gate"][f"{cohort_key}_{target_role}"] = {"worst_abs_diff": worst, "detail": where}

            key = f"{cohort_key}_{target_role}"
            summary["combos"][key] = per_source
            LE.write_csv(cfg.outputs / f"transfer_foldsrc_{key}_per_spheroid{sfx}.csv", COLS, all_rows)

            g = summary["gate"][key]["worst_abs_diff"]
            verdict = "GATE OK (all-30 reproduces the geometry floor)" if g == 0.0 else f"GATE DIFFERS worst {g:.2e}"
            print(f"  === {cohort_key.upper()} {target_role}  -  {verdict}")
            for source in SOURCES:
                s = per_source[source]
                tag = "all-30 (PRIMARY)" if source == ALL30 else f"fold {source}"
                print(f"      {tag:20} resid_delta {s['n_pos']:2}/{s['n']:<2} median {s['median']:+.4f}"
                      f"  [{s['min']:+.4f}, {s['max']:+.4f}]")
            folds_pos = [per_source[f]["n_pos"] for f in FOLDS]
            folds_med = [per_source[f]["median"] for f in FOLDS]
            print(f"      across the {len(FOLDS)} fold sources: positive counts {folds_pos}, "
                  f"medians {min(folds_med):+.3f} to {max(folds_med):+.3f}")
            if g != 0.0:
                print(f"      gate detail: {summary['gate'][key]['detail']}")
            print()

    (cfg.outputs / f"transfer_foldsrc_summary{sfx}.json").write_text(json.dumps(summary, indent=2))
    ok = all(v["worst_abs_diff"] == 0.0 for v in summary["gate"].values())
    print(f"  all-30 gate vs the committed geometry floor: {'ALL FOUR COMBINATIONS EXACT' if ok else 'see per-combination lines'}")
    print(f"  outputs: transfer_foldsrc_{{mc3t3,atdc5}}_{{actin,nuclei}}_per_spheroid{sfx}.csv / transfer_foldsrc_summary{sfx}.json")
    print("  read per-source; do NOT pool; the all-30 model remains the primary estimate")


if __name__ == "__main__":
    main()
