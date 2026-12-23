#!/usr/bin/env python3
r"""
transfer_geometry_floor.py - the full-brightfield and outline-only models trained on all hMSC sections,
applied to MC3T3-E1 and ATDC5 without retraining and scored side by side. Trains nothing.

Loads hmsc_{actin,nuclei}_{final,geom}_all_seed{seed} and stops if one is missing. Each section, less the
exclude sets of COHORTS, is scored at Step 5 and Step 1 inside q["voi"], with the paired differences.
Writes transfer_floor_{mc3t3,atdc5}_{actin,nuclei}_{per_spheroid.csv,montage.png} and
transfer_floor_summary.json, which adds the qc=yes subset.
Run:  python src/train_final_models.py          # the two full-brightfield models
      python src/train_geometry_actin.py         # the outline-only actin model
      python src/train_geometry_nuclei.py        # the outline-only nuclei model
      python src/transfer_geometry_floor.py      # then this script, which loads the four models
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json

import numpy as np
import torch

from dataset import load_config, qc_map, pool_records, seed_suffix
from measures import load_input, cortex_core_ratio
from measures import read_frozen_sigma
import ladder_common as LC
import ladder_eval as LE

SOURCE = "hMSC"
NO_HOLDOUT = "1900-01-01"
FULL, GEOM = "full", "geometry_only"
CKPT = {
    ("actin", "full"):  "hmsc_actin_final_all_seed{seed}",
    ("nuclei", "full"): "hmsc_nuclei_final_all_seed{seed}",
    ("actin", "geom"):  "hmsc_actin_geom_all_seed{seed}",
    ("nuclei", "geom"): "hmsc_nuclei_geom_all_seed{seed}",
}
# the exclusions are those of the other scripts that score MC3T3-E1 and ATDC5; keep them in step
COHORTS = {
    "mc3t3": {"cell_type": "MC3T3-E1", "exclude": {"MC018", "MC029", "MC032", "MC033"}},
    "atdc5": {"cell_type": "ATDC5",    "exclude": set()},
}




def _save_montage(items, out_path, target_role, cohort):
    """One row per section: brightfield, ground truth, outline-only and full-brightfield prediction, V in cyan."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

    def st(x):
        lo, hi = np.percentile(x, 1), np.percentile(x, 99)
        return np.clip((x - lo) / (hi - lo + 1e-6), 0, 1)

    cols = ["brightfield + VOI", f"true {target_role}", f"geometry {target_role}", f"full {target_role}"]
    n = len(items)
    fig, ax = plt.subplots(n, 4, figsize=(10, 2.4 * n), squeeze=False)
    for i, (sid, qc, bf, true, geom, full, voi, tag) in enumerate(items):
        panels = [(st(bf), "gray", None), (true, "magma", (0, 1)), (geom, "magma", (0, 1)), (full, "magma", (0, 1))]
        for j, (img, cm, vl) in enumerate(panels):
            if vl:
                ax[i][j].imshow(img, cmap=cm, vmin=vl[0], vmax=vl[1])
            else:
                ax[i][j].imshow(img, cmap=cm)
            ax[i][j].contour(voi, [0.5], colors="cyan", linewidths=1.0)
            ax[i][j].set_xticks([]); ax[i][j].set_yticks([])
            if i == 0:
                ax[i][j].set_title(cols[j], fontsize=9)
        ax[i][0].set_ylabel(f"{sid} ({qc})\n{tag}", fontsize=8)
    fig.suptitle(f"hMSC-trained, zero-shot on {cohort.upper()} {target_role}: geometry vs full; cyan = scored VOI", fontsize=10)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=115); plt.close(fig)


def score_combo(cfg, cohort_key, target_role, dev, sigma, seed):
    """Rows for one cell type and target, both models on the same sections, with paired differences."""
    c = COHORTS[cohort_key]
    qc = qc_map(cfg)
    net_full = LE.load_checkpoint(cfg, CKPT[(target_role, "full")].format(seed=seed), dev,
                                "Run train_final_models.py and train_geometry_*.py first.")
    net_geom = LE.load_checkpoint(cfg, CKPT[(target_role, "geom")].format(seed=seed), dev,
                                "Run train_final_models.py and train_geometry_*.py first.")
    recs = pool_records(cfg, c["cell_type"], c["exclude"], target_role)

    rows, panels = [], []
    for rec in recs:
        sid = rec["id"]; q = LC.frozen_quantities(cfg, sid, LC.SIZE)
        truth = load_input(cfg.canon / sid / f"{sid}_{target_role}.tif", rec["target_channel"], LC.SIZE)[0].numpy().astype(np.float64)
        in_full, in_geom = LC.build_rung(FULL, q), LC.build_rung(GEOM, q)
        s_full = LE.score_rung(net_full, in_full, q, q["voi"], truth, target_role, sigma=sigma, dev=dev)
        s_geom = LE.score_rung(net_geom, in_geom, q, q["voi"], truth, target_role, sigma=sigma, dev=dev)
        cc_truth = cortex_core_ratio(q["S"], q["M"], truth)
        row = {"id": sid, "qc": qc.get(sid, "?"),
               "resid_full": round(s_full["local"], 5), "resid_geom": round(s_geom["local"], 5),
               "resid_delta": round(s_full["local"] - s_geom["local"], 5),
               "voi_p_full": round(s_full["voi_p"], 5), "voi_p_geom": round(s_geom["voi_p"], 5),
               "voi_p_delta": round(s_full["voi_p"] - s_geom["voi_p"], 5),
               "fp_full": round(s_full["footprint"], 5), "fp_geom": round(s_geom["footprint"], 5),
               "fp_delta": round(s_full["footprint"] - s_geom["footprint"], 5),
               "nrmse_full": round(s_full["voi_nrmse"], 5), "nrmse_geom": round(s_geom["voi_nrmse"], 5),
               "cc_truth": round(cc_truth, 4), "cc_full": round(s_full["shell_core"], 4),
               "cc_geom": round(s_geom["shell_core"], 4)}
        rows.append(row)
        panels.append((sid, qc.get(sid, "?"), q["B"], truth,
                       LE.predict(net_geom, in_geom, dev), LE.predict(net_full, in_full, dev),
                       q["voi"], f"resid d={row['resid_delta']:+.2f}"))

    _save_montage(panels, cfg.outputs / f"transfer_floor_{cohort_key}_{target_role}_montage{seed_suffix(seed)}.png", target_role, cohort_key)
    return rows


def _summ(rows, delta_keys):
    """Median, range and positive count of each paired difference."""
    out = {"n": len(rows)}
    for k in delta_keys:
        v = np.array([r[k] for r in rows], float)
        out[k] = {"median": round(float(np.median(v)), 5), "min": round(float(v.min()), 5),
                  "max": round(float(v.max()), 5), "n_pos": int((v > 0).sum())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0,
                    help="which seed's source checkpoints to score")
    args = ap.parse_args()
    sfx = seed_suffix(args.seed)
    cfg = load_config()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sigma, _ = read_frozen_sigma(cfg)
    print(f"GEOMETRY FLOOR on transfer sets | {dev} | full=r5 vs geom=r1 | mask q['voi'] | sigma {sigma}")

    A_COLS = ["id","qc","resid_full","resid_geom","resid_delta","voi_p_full","voi_p_geom","voi_p_delta",
              "fp_full","fp_geom","fp_delta","nrmse_full","nrmse_geom","cc_truth","cc_full","cc_geom"]
    summary = {"stage": "transfer_geometry_floor", "full_rung": FULL, "geom_rung": GEOM,
               "mask": "q['voi'] (dilated)", "sigma": sigma,
               "load_bearing": "resid_delta = resid_full - resid_geom (radial-residual); shell/core is calibration only",
               "note": "cohorts reported separately, never pooled; no significance testing at these n",
               "combos": {}}

    for cohort_key in ("mc3t3", "atdc5"):
        for target_role in ("actin", "nuclei"):
            rows = score_combo(cfg, cohort_key, target_role, dev, sigma, args.seed)
            LE.write_csv(cfg.outputs / f"transfer_floor_{cohort_key}_{target_role}_per_spheroid{sfx}.csv", A_COLS, rows)
            yes = [r for r in rows if r["qc"] == "yes"]
            dk = ["resid_delta", "voi_p_delta", "fp_delta"]
            summary["combos"][f"{cohort_key}_{target_role}"] = {"full_cohort": _summ(rows, dk), "yes_subset": _summ(yes, dk)}
            m = summary["combos"][f"{cohort_key}_{target_role}"]["full_cohort"]
            rd = m["resid_delta"]
            print(f"  {cohort_key.upper():6} {target_role:6}: resid_delta median {rd['median']:+.3f} "
                  f"(range {rd['min']:+.3f}..{rd['max']:+.3f}, +{rd['n_pos']}/{m['n']}) | "
                  f"cc truth/full/geom "
                  f"{np.median([r['cc_truth'] for r in rows]):.2f}/"
                  f"{np.median([r['cc_full'] for r in rows]):.2f}/"
                  f"{np.median([r['cc_geom'] for r in rows]):.2f}")

    (cfg.outputs / f"transfer_floor_summary{sfx}.json").write_text(json.dumps(summary, indent=2))
    print(f"\n  outputs: transfer_floor_{{mc3t3,atdc5}}_{{actin,nuclei}}_per_spheroid{sfx}.csv / _summary{sfx}.json / _montage{sfx}.png")
    print("  load-bearing = resid_delta (full - geom); read by hand, no gate. Cohorts separate.")


if __name__ == "__main__":
    main()
