#!/usr/bin/env python3
r"""
source_prior_baseline.py - the training average: the mean radial profile of the hMSC training sections,
painted onto each section's own outline and scored against the model and against ground truth.

Each training section gives its mean ground truth in NBINS bins of q["S"], the normalised distance from the
outline that cortex_core_ratio() uses, and the profile is the mean across sections. Scored twice: the
profile of all hMSC sections with hmsc_{target}_final_all_seed{seed} on MC3T3-E1 and ATDC5, and each fold's
profile with that fold's hmsc_{target}_ladder_{date}_full_seed{seed} on its held-out hMSC sections. Inside
q["voi"], mp_* compares the model with the training average, pt_* the training average with ground truth and
mt_* the model with ground truth; cc_prior_matched rescales the profile to the section's total intensity.

Writes source_prior_{hmsc,mc3t3,atdc5}_{actin,nuclei}_per_spheroid.csv and source_prior_summary.json.
Run:  python src/source_prior_baseline.py
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json

import numpy as np
import torch

from dataset import build_loo_splits, build_hmsc_loo_splits, load_config, qc_map, seed_suffix
from measures import load_input, cortex_core_ratio
from metrics import metrics as global_metrics
from measures import read_frozen_sigma
import ladder_common as LC
import ladder_eval as LE

NBINS = 64
NO_HOLDOUT = "1900-01-01"
FOLDS = ["2020-06-20", "2020-06-23", "2020-06-25", "2020-06-27", "2020-06-30", "2020-07-02"]
CKPT_ALL = {"actin": "hmsc_actin_final_all_seed{seed}", "nuclei": "hmsc_nuclei_final_all_seed{seed}"}
COHORTS = {
    "mc3t3": {"cell_type": "MC3T3-E1", "exclude": {"MC018", "MC029", "MC032", "MC033"}},
    "atdc5": {"cell_type": "ATDC5",    "exclude": set()},
}


class _FixedNet:
    """Injects a constructed image as the prediction so it traverses the identical metric path."""
    def __init__(self, pred_hw):
        self._p = torch.from_numpy(pred_hw.astype("float32"))[None, None]
    def __call__(self, x):
        return self._p.to(x.device if hasattr(x, "device") else "cpu")
    def eval(self):
        return self
    def to(self, *a, **k):
        return self



def _truth(cfg, rec, target_role):
    sid = rec["id"]
    return load_input(cfg.canon / sid / f"{sid}_{target_role}.tif",
                      rec["target_channel"], LC.SIZE)[0].numpy().astype(np.float64)


def build_prior(cfg, records, target_role, nbins=NBINS):
    """Mean ground truth per bin of q["S"], averaged across the training sections. Each section gives
    its own per-bin mean, so large sections do not dominate."""
    edges = np.linspace(0.0, 1.0, nbins + 1)
    acc, cnt = np.zeros(nbins), np.zeros(nbins)
    for rec in records:
        q = LC.frozen_quantities(cfg, rec["id"], LC.SIZE)
        t = _truth(cfg, rec, target_role)
        d, v = q["S"][q["M"]], t[q["M"]]
        idx = np.clip(np.digitize(d, edges) - 1, 0, nbins - 1)
        for b in range(nbins):
            sel = idx == b
            if sel.any():
                acc[b] += float(v[sel].mean()); cnt[b] += 1
    return acc / np.maximum(cnt, 1.0)


def apply_prior(profile, q, truth=None, match_total=False):
    """The profile painted onto the section's own outline, by q["S"] inside q["M"]."""
    edges = np.linspace(0.0, 1.0, len(profile) + 1)
    d = q["S"][q["M"]]
    idx = np.clip(np.digitize(d, edges) - 1, 0, len(profile) - 1)
    p = np.zeros_like(q["S"], dtype=np.float64)
    p[q["M"]] = profile[idx]
    if match_total and truth is not None:
        t0, t1 = float(truth[q["M"]].sum()), float(p[q["M"]].sum())
        if t1 > 0:
            p[q["M"]] *= t0 / t1
    return p



def score_specimen(cfg, rec, target_role, profile, net, dev, sigma, qc):
    sid = rec["id"]
    q = LC.frozen_quantities(cfg, sid, LC.SIZE)
    truth = _truth(cfg, rec, target_role)
    voi = q["voi"]
    pred = LE.predict(net, LC.build_rung("full", q), dev)
    prior = apply_prior(profile, q, truth, match_total=False)
    prior_m = apply_prior(profile, q, truth, match_total=True)

    mp = global_metrics(pred, prior, voi)
    pt = global_metrics(prior, truth, voi)
    mt = global_metrics(pred, truth, voi)
    s_prior = LE.score_rung(_FixedNet(prior), LC.build_rung("full", q), q, voi, truth,
                            target_role, sigma=sigma, dev=dev)

    cc = lambda im: round(cortex_core_ratio(q["S"], q["M"], im), 4)
    r5 = lambda x: round(float(x), 5)
    return {"id": sid, "qc": qc.get(sid, "?"),
            "cc_truth": cc(truth), "cc_model": cc(pred),
            "cc_prior": cc(prior), "cc_prior_matched": cc(prior_m),
            "mp_pearson": r5(mp["pearson"]), "mp_ssim": r5(mp["ssim"]),
            "mp_mae": r5(mp["mae"]), "mp_nrmse": r5(mp["nrmse"]),
            "pt_pearson": r5(pt["pearson"]), "pt_ssim": r5(pt["ssim"]),
            "pt_mae": r5(pt["mae"]), "pt_nrmse": r5(pt["nrmse"]),
            "pt_local": r5(s_prior["local"]),
            "mt_pearson": r5(mt["pearson"]), "mt_ssim": r5(mt["ssim"]),
            "mt_mae": r5(mt["mae"]), "mt_nrmse": r5(mt["nrmse"])}



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0,
                    help="which seed's checkpoints to score")
    args = ap.parse_args()
    sfx = seed_suffix(args.seed)
    cfg = load_config()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sigma, _ = read_frozen_sigma(cfg)
    qc = qc_map(cfg)
    summary = {"stage": "source_prior_baseline", "nbins": NBINS, "sigma": sigma,
               "coordinate": "q['S'] normalised boundary-distance (0 = rim, 1 = interior)",
               "headline": "mp_* = model vs prior; the claim is the model REPRODUCES its source prior",
               "arms": {}}

    print("SOURCE-PRIOR BASELINE - model-free prior painted on each specimen's own silhouette")
    print(f"  {dev} | {NBINS} radial bins over q['S'] | sigma {sigma:.4f}")
    print("  HEADLINE = model-vs-prior agreement. CONTROL = in-domain, where the model should BEAT the prior.\n")

    for target_role in ("actin", "nuclei"):
        net_all = LE.load_checkpoint(cfg, CKPT_ALL[target_role].format(seed=args.seed), dev,
                               "Run the training script for this arm first.")
        src_all, _ = build_loo_splits(cfg.manifest, cell_type="hMSC",
                                      holdout_date=NO_HOLDOUT, target_role=target_role)
        prof_all = build_prior(cfg, src_all, target_role)

        for ck, c in COHORTS.items():
            recs, _ = build_loo_splits(cfg.manifest, cell_type=c["cell_type"],
                                       holdout_date=NO_HOLDOUT, target_role=target_role)
            recs = [r for r in recs if r["id"] not in c["exclude"]]
            rows = [score_specimen(cfg, r, target_role, prof_all, net_all, dev, sigma, qc) for r in recs]
            cols = ["id", "qc"] + [k for k in rows[0] if k not in ("id", "qc")]
            LE.write_csv(cfg.outputs / f"source_prior_{ck}_{target_role}_per_spheroid{sfx}.csv", cols, rows)
            key = f"{ck}_{target_role}"
            summary["arms"][key] = {
                "arm": "headline", "n": len(rows),
                "cc_truth": round(float(np.median([r["cc_truth"] for r in rows])), 4),
                "cc_model": round(float(np.median([r["cc_model"] for r in rows])), 4),
                "cc_prior": round(float(np.median([r["cc_prior"] for r in rows])), 4),
                "mp_pearson": round(float(np.median([r["mp_pearson"] for r in rows])), 4),
                "mp_ssim": round(float(np.median([r["mp_ssim"] for r in rows])), 4),
                "mt_pearson": round(float(np.median([r["mt_pearson"] for r in rows])), 4),
                "pt_pearson": round(float(np.median([r["pt_pearson"] for r in rows])), 4)}
            m = summary["arms"][key]
            print(f"  {ck.upper():6} {target_role:6} n={m['n']:2}  cc truth {m['cc_truth']:6.2f} | "
                  f"MODEL {m['cc_model']:6.2f} | PRIOR {m['cc_prior']:6.2f}   "
                  f"model-vs-prior r={m['mp_pearson']:.3f}  (model-vs-truth r={m['mt_pearson']:.3f})")

        ctrl = []
        for date in FOLDS:
            tr, va = build_hmsc_loo_splits(cfg.manifest, holdout_date=date, target_role=target_role)
            prof = build_prior(cfg, tr, target_role)
            net = LE.load_checkpoint(cfg, f"hmsc_{target_role}_ladder_{date}_full_seed{args.seed}", dev,
                               "Run the training script for this arm first.")
            for rec in va:
                row = score_specimen(cfg, rec, target_role, prof, net, dev, sigma, qc)
                row["fold"] = date
                ctrl.append(row)
        cols = ["id", "qc", "fold"] + [k for k in ctrl[0] if k not in ("id", "qc", "fold")]
        LE.write_csv(cfg.outputs / f"source_prior_hmsc_{target_role}_per_spheroid{sfx}.csv", cols, ctrl)
        beats = sum(1 for r in ctrl if r["mt_pearson"] > r["pt_pearson"])
        summary["arms"][f"hmsc_{target_role}"] = {
            "arm": "control", "n": len(ctrl),
            "cc_truth": round(float(np.median([r["cc_truth"] for r in ctrl])), 4),
            "cc_model": round(float(np.median([r["cc_model"] for r in ctrl])), 4),
            "cc_prior": round(float(np.median([r["cc_prior"] for r in ctrl])), 4),
            "mt_pearson": round(float(np.median([r["mt_pearson"] for r in ctrl])), 4),
            "pt_pearson": round(float(np.median([r["pt_pearson"] for r in ctrl])), 4),
            "model_beats_prior": f"{beats}/{len(ctrl)}"}
        m = summary["arms"][f"hmsc_{target_role}"]
        print(f"  {'hMSC':6} {target_role:6} n={m['n']:2}  cc truth {m['cc_truth']:6.2f} | "
              f"MODEL {m['cc_model']:6.2f} | PRIOR {m['cc_prior']:6.2f}   "
              f"model beats prior {m['model_beats_prior']}  (r {m['mt_pearson']:.3f} vs {m['pt_pearson']:.3f})")
        print()

    (cfg.outputs / f"source_prior_summary{sfx}.json").write_text(json.dumps(summary, indent=2))
    print(f"  outputs: source_prior_{{hmsc,mc3t3,atdc5}}_{{actin,nuclei}}_per_spheroid{sfx}.csv / source_prior_summary{sfx}.json")
    print("  read: cc PRIOR against cc MODEL is the mechanistic test; pt_local ~0.15 is a construction check")


if __name__ == "__main__":
    main()
