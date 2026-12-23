#!/usr/bin/env python3
r"""
actin_endpoint_crossdate.py - actin cross-validation with one imaging day held out for the full-brightfield
model (Step 5) and the outline-only model (Step 1), on the training loop of train_rung.

Each fold loads the models that actin_ladder_base.py and actin_ladder_refit.py saved, and trains, without
saving, any that is absent (every one with --force). Held-out sections are scored with the evaluation
region V (q["voi"]) where the input-series scripts use the spheroid mask M (q["M"]). Writes
actin_endpoint_crossdate_{per_spheroid,fold_summary}.csv after each fold, then
actin_endpoint_crossdate_summary.json.

Run:  python src/actin_endpoint_crossdate.py            # six folds; the models the base and refit scripts saved are loaded
      python src/actin_endpoint_crossdate.py --force    # trains the 12 models (~1h) and saves none
      python src/actin_endpoint_crossdate.py --only 2020-06-23 --epochs 2 --force   # short trial run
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
from ladder_train_common import saved_rung, train_rung

FOLDS = ["2020-06-20", "2020-06-23", "2020-06-25", "2020-06-27", "2020-06-30", "2020-07-02"]
DEV = "2020-06-23"
BF, SIL = "full", "geometry_only"
REF_INIT, REF_RNG = "b53c06d2a0e80f58", "06c62c76d6f6551d"

PER_COLS = ["fold", "status", "id", "train_n",
            "resid_bf", "resid_sil", "resid_delta",
            "voi_p_bf", "voi_p_sil", "otsu_bf", "otsu_sil", "otsu_delta",
            "cc_truth", "cc_bf", "cc_sil",
            "bf_voi_ssim", "bf_voi_mae", "bf_voi_nrmse",
            "sil_voi_ssim", "sil_voi_mae", "sil_voi_nrmse"]
SUM_COLS = ["fold", "status", "n", "train_n",
            "mean_resid_delta", "median_resid_delta", "prop_pos_resid",
            "mean_otsu_delta", "median_otsu_delta", "prop_pos_otsu",
            "cc_truth", "cc_bf", "cc_sil", "voi_p_bf", "voi_p_sil"]



def run_fold(cfg, date, hp, dev, force=False):
    train, val = build_hmsc_loo_splits(cfg.manifest, holdout_date=date, target_role="actin")
    qtr = {}
    nets, ih, rs = {}, None, None
    for rung in (SIL, BF):
        name = f"hmsc_actin_ladder_{date}_{rung}_seed{hp.seed}"      # must match actin_ladder_base.py and actin_ladder_refit.py
        got = None if force else saved_rung(cfg, name, train, hp, dev)
        if got is not None:
            nets[rung], ih, rs = got
            print(f"      loaded {name}")
            continue
        qtr = qtr or {r["id"]: LC.frozen_quantities(cfg, r["id"], LC.SIZE) for r in train}
        net, init_hash, rng_start = train_rung(cfg, rung, train, qtr, hp, dev, target_role="actin")
        nets[rung] = net; ih, rs = init_hash, rng_start   # train_rung calls set_seed first, so the same for every step

    status = "development" if date == DEV else "validation"
    per = []
    for rec in val:
        sid = rec["id"]; q = LC.frozen_quantities(cfg, sid, LC.SIZE)
        truth = load_input(cfg.canon / sid / f"{sid}_actin.tif", rec["target_channel"], LC.SIZE)[0].numpy().astype(np.float64)
        b = LE.score_rung(nets[BF], LC.build_rung(BF, q), q, q["voi"], truth, "actin", dev=dev)
        s = LE.score_rung(nets[SIL], LC.build_rung(SIL, q), q, q["voi"], truth, "actin", dev=dev)
        per.append({"fold": date, "status": status, "id": sid, "train_n": len(train),
                    "resid_bf": round(b["local"], 5), "resid_sil": round(s["local"], 5),
                    "resid_delta": round(b["local"] - s["local"], 5),
                    "voi_p_bf": round(b["voi_p"], 5), "voi_p_sil": round(s["voi_p"], 5),
                    "otsu_bf": round(b["footprint"], 5), "otsu_sil": round(s["footprint"], 5),
                    "otsu_delta": round(b["footprint"] - s["footprint"], 5),
                    "cc_truth": round(cortex_core_ratio(q["S"], q["M"], truth), 4),
                    "cc_bf": round(b["shell_core"], 4), "cc_sil": round(s["shell_core"], 4),
                    "bf_voi_ssim": round(b["voi_ssim"], 4), "bf_voi_mae": round(b["voi_mae"], 4),
                    "bf_voi_nrmse": round(b["voi_nrmse"], 4),
                    "sil_voi_ssim": round(s["voi_ssim"], 4), "sil_voi_mae": round(s["voi_mae"], 4),
                    "sil_voi_nrmse": round(s["voi_nrmse"], 4)})

    rd = np.array([p["resid_delta"] for p in per]); od = np.array([p["otsu_delta"] for p in per])
    summ = {"fold": date, "status": status, "n": len(val), "train_n": len(train),
            "mean_resid_delta": round(float(rd.mean()), 5), "median_resid_delta": round(float(np.median(rd)), 5),
            "prop_pos_resid": f"{int((rd > 0).sum())}/{len(rd)}",
            "mean_otsu_delta": round(float(od.mean()), 5), "median_otsu_delta": round(float(np.median(od)), 5),
            "prop_pos_otsu": f"{int((od > 0).sum())}/{len(od)}",
            "cc_truth": round(float(np.mean([p["cc_truth"] for p in per])), 4),
            "cc_bf": round(float(np.mean([p["cc_bf"] for p in per])), 4),
            "cc_sil": round(float(np.mean([p["cc_sil"] for p in per])), 4),
            "voi_p_bf": round(float(np.mean([p["voi_p_bf"] for p in per])), 5),
            "voi_p_sil": round(float(np.mean([p["voi_p_sil"] for p in per])), 5)}
    return per, summ, (ih, rs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=str, default=None)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--seed", type=int, default=None, help="default: the configured seed")
    ap.add_argument("--force", action="store_true", help="train even where a saved model exists")
    args = ap.parse_args()
    folds = [args.only] if args.only else FOLDS

    cfg = load_config()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    seed = cfg.seed if args.seed is None else args.seed
    sfx = seed_suffix(seed)
    hp = SimpleNamespace(epochs=args.epochs, batch=16, lr=1e-3, base=32, seed=seed)
    print(f"ENDPOINT RE-BASELINE (actin) - arms bf ({BF}) vs sil ({SIL}) | {dev} | mask q['voi'] (dilated) | seed {hp.seed} | epochs {hp.epochs}")
    print(f"folds: {folds}  (development = {DEV}) | supersedes historical crossdate_*{sfx}.csv on the unified loop\n")

    all_per, all_sum, hashes = [], [], {}
    for i, date in enumerate(folds, 1):
        per, summ, (ih, rs) = run_fold(cfg, date, hp, dev, force=args.force)
        all_per += per; all_sum.append(summ); hashes[date] = {"init": ih, "rng": rs}
        LE.write_csv(cfg.outputs / f"actin_endpoint_crossdate_per_spheroid{sfx}.csv", PER_COLS, all_per)
        LE.write_csv(cfg.outputs / f"actin_endpoint_crossdate_fold_summary{sfx}.csv", SUM_COLS, all_sum)
        flag = "" if (ih == REF_INIT and rs == REF_RNG) else "  <-- HASH DIVERGES"
        print(f"  [{i}/{len(folds)}] {date} ({summ['status']:11}) n={summ['n']} train={summ['train_n']}:  "
              f"resid_delta mean {summ['mean_resid_delta']:+.3f} med {summ['median_resid_delta']:+.3f} pos {summ['prop_pos_resid']}  |  "
              f"otsu_delta {summ['mean_otsu_delta']:+.3f} pos {summ['prop_pos_otsu']}  |  "
              f"cc truth {summ['cc_truth']:.2f} bf {summ['cc_bf']:.2f} sil {summ['cc_sil']:.2f}  |  "
              f"voi_p bf {summ['voi_p_bf']:.3f} sil {summ['voi_p_sil']:.3f}{flag}")

    (cfg.outputs / f"actin_endpoint_crossdate_summary{sfx}.json").write_text(json.dumps(
        {"stage": "actin_endpoint_crossdate", "arms": "bf=full (r5) vs sil=geometry (r1)",
         "folds": folds, "development": DEV, "epochs": hp.epochs, "mask": "q['voi'] (dilated, endpoint convention)",
         "supersedes": "crossdate_*.csv (historical loop)", "ref_init": REF_INIT, "ref_rng": REF_RNG,
         "loop_hashes": hashes, "fold_summary": all_sum}, indent=2))
    print(f"\n  outputs: actin_endpoint_crossdate_per_spheroid{sfx}.csv / _fold_summary{sfx}.csv / _summary{sfx}.json")
    print("  (metrics only - no pass/fail read; bf-vs-silhouette read by hand off the panel, as in Blocks 1/2)")


if __name__ == "__main__":
    main()
