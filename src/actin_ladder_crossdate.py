#!/usr/bin/env python3
r"""
actin_ladder_crossdate.py - actin cross-validation with one imaging day held out for Steps 3 and 4 of the
spatial input ablation (radial_context and outershell_context), trained by train_rung and not saved.

Held-out sections are scored by score_rung inside the spheroid mask M (q["M"]), so voi_p and the other voi_ columns
here are taken inside q["M"]. Writes actin_ladder_crossdate_{per_spheroid,fold_summary}.csv after each
fold, then actin_ladder_crossdate_summary.json with the fold summaries and the initialisation and
generator hashes.

Run:  python src/actin_ladder_crossdate.py                        # all six folds (~1h, 12 models)
      python src/actin_ladder_crossdate.py --only 2020-06-23      # one fold
      python src/actin_ladder_crossdate.py --only 2020-06-23 --epochs 2   # short trial run
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
from types import SimpleNamespace

import numpy as np
import torch

from dataset import build_hmsc_loo_splits, load_config, seed_suffix
from measures import load_input, cortex_core_ratio
import ladder_common as LC
import ladder_eval as LE
from ladder_train_common import train_rung

FOLDS = ["2020-06-20", "2020-06-23", "2020-06-25", "2020-06-27", "2020-06-30", "2020-07-02"]
DEV = "2020-06-23"
LO, HI = "radial_context", "outershell_context"
REF_INIT, REF_RNG = "b53c06d2a0e80f58", "06c62c76d6f6551d"

PER_COLS = ["fold", "status", "id", "train_n",
            "resid_r3", "resid_r4", "resid_delta",
            "voi_p_r3", "voi_p_r4", "fp_r3", "fp_r4", "fp_delta",
            "cc_truth", "cc_r3", "cc_r4",
            "voi_ssim_r3", "voi_mae_r3", "voi_nrmse_r3",
            "voi_ssim_r4", "voi_mae_r4", "voi_nrmse_r4"]
SUM_COLS = ["fold", "status", "n", "train_n",
            "mean_resid_delta", "median_resid_delta", "prop_pos_resid",
            "mean_fp_delta", "median_fp_delta", "prop_pos_fp",
            "cc_truth", "cc_r3", "cc_r4", "voi_p_r3", "voi_p_r4"]


def run_fold(cfg, date, hp, dev):
    train, val = build_hmsc_loo_splits(cfg.manifest, holdout_date=date, target_role="actin")
    qtr = {r["id"]: LC.frozen_quantities(cfg, r["id"], LC.SIZE) for r in train}
    nets, ih, rs = {}, None, None
    for rung in (LO, HI):
        net, init_hash, rng_start = train_rung(cfg, rung, train, qtr, hp, dev, target_role="actin")
        nets[rung] = net; ih, rs = init_hash, rng_start   # train_rung calls set_seed first, so the same for every step

    status = "development" if date == DEV else "validation"
    per = []
    for rec in val:
        sid = rec["id"]; q = LC.frozen_quantities(cfg, sid, LC.SIZE)
        truth = load_input(cfg.canon / sid / f"{sid}_actin.tif", rec["target_channel"], LC.SIZE)[0].numpy().astype(np.float64)
        s3 = LE.score_rung(nets[LO], LC.build_rung(LO, q), q, q["M"], truth, "actin", dev=dev)
        s4 = LE.score_rung(nets[HI], LC.build_rung(HI, q), q, q["M"], truth, "actin", dev=dev)
        per.append({"fold": date, "status": status, "id": sid, "train_n": len(train),
                    "resid_r3": round(s3["local"], 5), "resid_r4": round(s4["local"], 5),
                    "resid_delta": round(s4["local"] - s3["local"], 5),
                    "voi_p_r3": round(s3["voi_p"], 5), "voi_p_r4": round(s4["voi_p"], 5),
                    "fp_r3": round(s3["footprint"], 5), "fp_r4": round(s4["footprint"], 5),
                    "fp_delta": round(s4["footprint"] - s3["footprint"], 5),
                    "cc_truth": round(cortex_core_ratio(q["S"], q["M"], truth), 4),
                    "cc_r3": round(s3["shell_core"], 4), "cc_r4": round(s4["shell_core"], 4),
                    "voi_ssim_r3": round(s3["voi_ssim"], 4), "voi_mae_r3": round(s3["voi_mae"], 4),
                    "voi_nrmse_r3": round(s3["voi_nrmse"], 4),
                    "voi_ssim_r4": round(s4["voi_ssim"], 4), "voi_mae_r4": round(s4["voi_mae"], 4),
                    "voi_nrmse_r4": round(s4["voi_nrmse"], 4)})

    rd = np.array([p["resid_delta"] for p in per]); fd = np.array([p["fp_delta"] for p in per])
    summ = {"fold": date, "status": status, "n": len(val), "train_n": len(train),
            "mean_resid_delta": round(float(rd.mean()), 5), "median_resid_delta": round(float(np.median(rd)), 5),
            "prop_pos_resid": f"{int((rd > 0).sum())}/{len(rd)}",
            "mean_fp_delta": round(float(fd.mean()), 5), "median_fp_delta": round(float(np.median(fd)), 5),
            "prop_pos_fp": f"{int((fd > 0).sum())}/{len(fd)}",
            "cc_truth": round(float(np.mean([p["cc_truth"] for p in per])), 4),
            "cc_r3": round(float(np.mean([p["cc_r3"] for p in per])), 4),
            "cc_r4": round(float(np.mean([p["cc_r4"] for p in per])), 4),
            "voi_p_r3": round(float(np.mean([p["voi_p_r3"] for p in per])), 5),
            "voi_p_r4": round(float(np.mean([p["voi_p_r4"] for p in per])), 5)}
    return per, summ, (ih, rs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=str, default=None)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--seed", type=int, default=None, help="default: the configured seed")
    args = ap.parse_args()
    folds = [args.only] if args.only else FOLDS

    cfg = load_config()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    seed = cfg.seed if args.seed is None else args.seed
    sfx = seed_suffix(seed)
    hp = SimpleNamespace(epochs=args.epochs, batch=16, lr=1e-3, base=32, seed=seed)
    print(f"ACTIN CROSS-DATE - arms r3 ({LO}) vs r4 ({HI}) | {dev} | mask q['M'] | seed {hp.seed} | epochs {hp.epochs}")
    print(f"folds: {folds}  (development = {DEV})\n")

    all_per, all_sum, hashes = [], [], {}
    for i, date in enumerate(folds, 1):
        per, summ, (ih, rs) = run_fold(cfg, date, hp, dev)
        all_per += per; all_sum.append(summ); hashes[date] = {"init": ih, "rng": rs}
        LE.write_csv(cfg.outputs / f"actin_ladder_crossdate_per_spheroid{sfx}.csv", PER_COLS, all_per)
        LE.write_csv(cfg.outputs / f"actin_ladder_crossdate_fold_summary{sfx}.csv", SUM_COLS, all_sum)
        flag = "" if (ih == REF_INIT and rs == REF_RNG) else "  <-- HASH DIVERGES"
        print(f"  [{i}/{len(folds)}] {date} ({summ['status']:11}) n={summ['n']} train={summ['train_n']}:  "
              f"resid_delta mean {summ['mean_resid_delta']:+.3f} med {summ['median_resid_delta']:+.3f} pos {summ['prop_pos_resid']}  |  "
              f"fp_delta {summ['mean_fp_delta']:+.3f} pos {summ['prop_pos_fp']}  |  "
              f"cc truth {summ['cc_truth']:.2f} r3 {summ['cc_r3']:.2f} r4 {summ['cc_r4']:.2f}  |  "
              f"voi_p {summ['voi_p_r3']:.3f}->{summ['voi_p_r4']:.3f}{flag}")

    (cfg.outputs / f"actin_ladder_crossdate_summary{sfx}.json").write_text(json.dumps(
        {"stage": "actin_ladder_crossdate", "transition": "r3->r4 (radial_context -> outershell_context)",
         "folds": folds, "development": DEV, "epochs": hp.epochs, "mask": "q['M'] (raw)",
         "ref_init": REF_INIT, "ref_rng": REF_RNG, "loop_hashes": hashes,
         "fold_summary": all_sum}, indent=2))
    print(f"\n  outputs: actin_ladder_crossdate_per_spheroid{sfx}.csv / _fold_summary{sfx}.csv / _summary{sfx}.json")
    print("  (metrics only - no interpretation label; read the panel by hand, as with the original crossdate table)")


if __name__ == "__main__":
    main()
