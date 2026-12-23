#!/usr/bin/env python3
r"""
source_prior_median.py - whether a prediction lies nearer the median or the mean radial profile of the
hMSC training sections. Scores saved models and trains nothing.

Both profiles come from the same per-section bin means and differ only in the statistic taken across
sections. Scored twice: the full-brightfield model of all hMSC sections on MC3T3-E1 and ATDC5, and each
cross-validation model on its held-out hMSC sections, with profiles from its own training sections. The mean
columns of the first are compared with the reference source_prior_*_per_spheroid.csv where it is present;
the worst difference is printed and kept in the summary.

Writes source_prior_stat_{hmsc,mc3t3,atdc5}_{actin,nuclei}_per_spheroid.csv and
source_prior_stat_summary.json.
Run:  python src/source_prior_median.py
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json

import numpy as np
import torch

from dataset import build_loo_splits, build_hmsc_loo_splits, load_config, qc_map, seed_suffix
import ladder_eval as LE
from measures import load_input, cortex_core_ratio
from metrics import metrics as global_metrics
from measures import read_frozen_sigma
from source_prior_baseline import apply_prior
import ladder_common as LC

NBINS = 64
NO_HOLDOUT = "1900-01-01"
FOLDS = ["2020-06-20", "2020-06-23", "2020-06-25", "2020-06-27", "2020-06-30", "2020-07-02"]
CKPT_ALL = {"actin": "hmsc_actin_final_all_seed{seed}", "nuclei": "hmsc_nuclei_final_all_seed{seed}"}
COHORTS = {
    "mc3t3": {"cell_type": "MC3T3-E1", "exclude": {"MC018", "MC029", "MC032", "MC033"}},
    "atdc5": {"cell_type": "ATDC5",    "exclude": set()},
}
GATE_SRC = "source_prior_{cohort}_{target}_per_spheroid.csv"     # written by source_prior_baseline.py



def _truth(cfg, rec, target_role):
    sid = rec["id"]
    return load_input(cfg.canon / sid / f"{sid}_{target_role}.tif",
                      rec["target_channel"], LC.SIZE)[0].numpy().astype(np.float64)


def build_priors(cfg, records, target_role, nbins=NBINS):
    """(mean profile, median profile) across sections of each section's per-bin mean. The mean profile
    must equal source_prior_baseline.build_prior's; _gate compares its columns with that script's output."""
    edges = np.linspace(0.0, 1.0, nbins + 1)
    bins = [[] for _ in range(nbins)]
    for rec in records:
        q = LC.frozen_quantities(cfg, rec["id"], LC.SIZE)
        t = _truth(cfg, rec, target_role)
        d, v = q["S"][q["M"]], t[q["M"]]
        idx = np.clip(np.digitize(d, edges) - 1, 0, nbins - 1)
        for b in range(nbins):
            sel = idx == b
            if sel.any():
                bins[b].append(float(v[sel].mean()))
    mean = np.array([float(np.mean(b)) if b else 0.0 for b in bins])
    med = np.array([float(np.median(b)) if b else 0.0 for b in bins])
    return mean, med


def score_specimen(cfg, rec, target_role, prof_mean, prof_med, net, dev, qc):
    sid = rec["id"]
    q = LC.frozen_quantities(cfg, sid, LC.SIZE)
    truth = _truth(cfg, rec, target_role)
    voi = q["voi"]
    pred = LE.predict(net, LC.build_rung("full", q), dev)
    pm, pd_ = apply_prior(prof_mean, q), apply_prior(prof_med, q)

    cc = lambda im: float(cortex_core_ratio(q["S"], q["M"], im))
    cc_t, cc_m, cc_pm, cc_pd = cc(truth), cc(pred), cc(pm), cc(pd_)
    mmean = global_metrics(pred, pm, voi)
    mmed = global_metrics(pred, pd_, voi)
    tmean = global_metrics(pm, truth, voi)
    tmed = global_metrics(pd_, truth, voi)
    r5 = lambda x: round(float(x), 5)
    return {"id": sid, "qc": qc.get(sid, "?"),
            "cc_truth": round(cc_t, 4), "cc_model": round(cc_m, 4),
            "cc_prior_mean": round(cc_pm, 4), "cc_prior_median": round(cc_pd, 4),
            "d_mean": round(abs(cc_m - cc_pm), 4), "d_median": round(abs(cc_m - cc_pd), 4),
            "nearer": "median" if abs(cc_m - cc_pd) < abs(cc_m - cc_pm) else "mean",
            "mp_pearson_mean": r5(mmean["pearson"]), "mp_pearson_median": r5(mmed["pearson"]),
            "mp_mae_mean": r5(mmean["mae"]), "mp_mae_median": r5(mmed["mae"]),
            "pt_pearson_mean": r5(tmean["pearson"]), "pt_pearson_median": r5(tmed["pearson"])}



def _gate(cfg, cohort, target, rows):
    """(worst_abs_diff, detail): cc_prior_mean, cc_truth and cc_model against the reference source_prior CSV."""
    p = cfg.outputs / GATE_SRC.format(cohort=cohort, target=target)
    if not p.exists():
        return float("nan"), "committed source-prior CSV absent - gate skipped"
    import pandas as pd
    ref = {str(r["id"]): r for _, r in pd.read_csv(p).iterrows()}
    worst, where = 0.0, ""
    for r in rows:
        g = ref.get(str(r["id"]))
        if g is None:
            return float("inf"), f"{r['id']} absent from the source-prior CSV"
        for mine, theirs in (("cc_prior_mean", "cc_prior"), ("cc_truth", "cc_truth"),
                             ("cc_model", "cc_model")):
            d = abs(float(r[mine]) - float(g[theirs]))
            if d > worst:
                worst, where = d, f"{r['id']} {mine} {r[mine]} vs source-prior {theirs} {g[theirs]}"
    return worst, where


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0,
                    help="which seed's checkpoints to score")
    args = ap.parse_args()
    sfx = seed_suffix(args.seed)
    cfg = load_config()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    _ = read_frozen_sigma(cfg)          # value unused: the call stops the run if the sigma audit is missing or failed
    qc = qc_map(cfg)
    summary = {"stage": "source_prior_median", "nbins": NBINS,
               "note": "L1 minimises to the conditional MEDIAN pixelwise; a per-bin median over specimens "
                       "is a summary of that, not the same object. Read as consistent-with.",
               "gate": {}, "arms": {}}

    print("A2 - SOURCE PRIOR, MEAN vs MEDIAN PROFILE. No training, no external data.")
    print("  both profiles from the SAME per-specimen per-bin means; only the statistic differs")
    print("  gate: the mean columns must reproduce the source-prior baseline exactly\n")

    for target_role in ("actin", "nuclei"):
        net_all = LE.load_checkpoint(cfg, CKPT_ALL[target_role].format(seed=args.seed), dev,
                               "Run the training script for this arm first.")
        src_all, _ = build_loo_splits(cfg.manifest, cell_type="hMSC",
                                      holdout_date=NO_HOLDOUT, target_role=target_role)
        pmean, pmed = build_priors(cfg, src_all, target_role)

        for ck, c in COHORTS.items():
            recs, _ = build_loo_splits(cfg.manifest, cell_type=c["cell_type"],
                                       holdout_date=NO_HOLDOUT, target_role=target_role)
            recs = [r for r in recs if r["id"] not in c["exclude"]]
            rows = [score_specimen(cfg, r, target_role, pmean, pmed, net_all, dev, qc) for r in recs]
            cols = ["id", "qc"] + [k for k in rows[0] if k not in ("id", "qc")]
            LE.write_csv(cfg.outputs / f"source_prior_stat_{ck}_{target_role}_per_spheroid{sfx}.csv", cols, rows)

            g, detail = _gate(cfg, ck, target_role, rows)
            key = f"{ck}_{target_role}"
            summary["gate"][key] = {"worst_abs_diff": g, "detail": detail}
            nearer_med = sum(1 for r in rows if r["nearer"] == "median")
            summary["arms"][key] = {
                "arm": "headline", "n": len(rows),
                "cc_truth": round(float(np.median([r["cc_truth"] for r in rows])), 4),
                "cc_model": round(float(np.median([r["cc_model"] for r in rows])), 4),
                "cc_prior_mean": round(float(np.median([r["cc_prior_mean"] for r in rows])), 4),
                "cc_prior_median": round(float(np.median([r["cc_prior_median"] for r in rows])), 4),
                "d_mean": round(float(np.median([r["d_mean"] for r in rows])), 4),
                "d_median": round(float(np.median([r["d_median"] for r in rows])), 4),
                "nearer_median": f"{nearer_med}/{len(rows)}",
                "mp_pearson_mean": round(float(np.median([r["mp_pearson_mean"] for r in rows])), 4),
                "mp_pearson_median": round(float(np.median([r["mp_pearson_median"] for r in rows])), 4)}
            m = summary["arms"][key]
            gv = "EXACT" if g == 0.0 else (f"DIFFERS {g:.2e}" if g == g else "skipped")
            print(f"  {ck.upper():6} {target_role:6} n={m['n']:2}  gate {gv}")
            print(f"      cc  truth {m['cc_truth']:6.2f} | model {m['cc_model']:6.2f} | "
                  f"prior mean {m['cc_prior_mean']:6.2f} | prior median {m['cc_prior_median']:6.2f}")
            print(f"      |model-prior|  mean {m['d_mean']:6.2f}  median {m['d_median']:6.2f}   "
                  f"nearer median on {m['nearer_median']}")
            print(f"      model-vs-prior r   mean {m['mp_pearson_mean']:+.3f}  "
                  f"median {m['mp_pearson_median']:+.3f}")
            if g != 0.0 and g == g:
                print(f"      GATE DETAIL: {detail}")
            print()

        ctrl = []
        for date in FOLDS:
            tr, va = build_hmsc_loo_splits(cfg.manifest, holdout_date=date, target_role=target_role)
            fm, fd = build_priors(cfg, tr, target_role)
            net = LE.load_checkpoint(cfg, f"hmsc_{target_role}_ladder_{date}_full_seed{args.seed}", dev,
                               "Run the training script for this arm first.")
            for rec in va:
                row = score_specimen(cfg, rec, target_role, fm, fd, net, dev, qc)
                row["fold"] = date
                ctrl.append(row)
        cols = ["id", "qc", "fold"] + [k for k in ctrl[0] if k not in ("id", "qc", "fold")]
        LE.write_csv(cfg.outputs / f"source_prior_stat_hmsc_{target_role}_per_spheroid{sfx}.csv", cols, ctrl)
        nm = sum(1 for r in ctrl if r["nearer"] == "median")
        summary["arms"][f"hmsc_{target_role}"] = {
            "arm": "control", "n": len(ctrl),
            "cc_truth": round(float(np.median([r["cc_truth"] for r in ctrl])), 4),
            "cc_model": round(float(np.median([r["cc_model"] for r in ctrl])), 4),
            "cc_prior_mean": round(float(np.median([r["cc_prior_mean"] for r in ctrl])), 4),
            "cc_prior_median": round(float(np.median([r["cc_prior_median"] for r in ctrl])), 4),
            "nearer_median": f"{nm}/{len(ctrl)}"}
        m = summary["arms"][f"hmsc_{target_role}"]
        print(f"  hMSC   {target_role:6} n={m['n']:2}  (control)")
        print(f"      cc  truth {m['cc_truth']:6.2f} | model {m['cc_model']:6.2f} | "
              f"prior mean {m['cc_prior_mean']:6.2f} | prior median {m['cc_prior_median']:6.2f}   "
              f"nearer median on {m['nearer_median']}\n")

    (cfg.outputs / f"source_prior_stat_summary{sfx}.json").write_text(json.dumps(summary, indent=2))
    print(f"  outputs: source_prior_stat_{{hmsc,mc3t3,atdc5}}_{{actin,nuclei}}_per_spheroid{sfx}.csv / _summary{sfx}.json")
    print("  READ: if the model sits nearer the MEDIAN profile, that is CONSISTENT WITH the L1 mechanism,")
    print("  not a demonstration of it. If mean and median behave alike, say 'central tendency' and stop")
    print("  specifying which.")


if __name__ == "__main__":
    main()
