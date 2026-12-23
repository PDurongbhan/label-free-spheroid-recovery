#!/usr/bin/env python3
r"""
nuclei_endpoint_crossdate.py - Step 1 (outline-only) against Step 5 (full brightfield) for nuclei, in
cross-validation with one imaging day held out.

Each fold loads hmsc_nuclei_ladder_<date>_{geometry_only,full}_seed<n> as nuclei_ladder_base.py and
nuclei_ladder_refit.py saved them, or trains it with train_rung, saving nothing, where it is missing or
with --force. sigma is the one measures.read_frozen_sigma reads, which stops if its audit is absent or
did not pass. Scored inside the evaluation region V (q["voi"]). Writes after each fold
nuclei_endpoint_crossdate_{per_spheroid,fold_summary}.csv and nuclei_endpoint_crossdate_summary.json,
with _seed<n> for an initialisation other than seed 0.
Run:  python src/nuclei_endpoint_crossdate.py            # six folds; the models the base and refit scripts saved are loaded
      python src/nuclei_endpoint_crossdate.py --force    # trains the 12 models (~1h) and saves none
      python src/nuclei_endpoint_crossdate.py --only 2020-06-23 --epochs 2 --force   # short trial run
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
from measures import read_frozen_sigma
import ladder_common as LC
import ladder_eval as LE
from ladder_train_common import saved_rung, train_rung

FOLDS = ["2020-06-20", "2020-06-23", "2020-06-25", "2020-06-27", "2020-06-30", "2020-07-02"]
DEV = "2020-06-23"
BF, SIL = "full", "geometry_only"
REF_INIT, REF_RNG = "b53c06d2a0e80f58", "06c62c76d6f6551d"

PER_COLS = ["fold", "status", "id", "train_n",
            "dS_bf", "dS_sil", "dS_delta", "dH_bf", "dH_sil",
            "dres_bf", "dres_sil", "dres_delta", "rawres_bf", "rawres_sil",
            "fp_bf", "fp_sil", "fp_delta",
            "cc_truth", "cc_bf", "cc_sil",
            "bf_voi_mae", "bf_voi_nrmse", "sil_voi_mae", "sil_voi_nrmse"]
SUM_COLS = ["fold", "status", "n", "train_n", "sigma",
            "mean_dS_delta", "median_dS_delta", "prop_pos_dS",
            "mean_dres_delta", "median_dres_delta", "prop_pos_dres",
            "median_fp_delta", "cc_truth", "cc_bf", "cc_sil", "dS_bf", "dS_sil"]



def run_fold(cfg, date, hp, dev, sigma, force=False):
    train, val = build_hmsc_loo_splits(cfg.manifest, holdout_date=date, target_role="nuclei")
    qtr = {}
    nets, ih, rs = {}, None, None
    for rung in (SIL, BF):
        name = f"hmsc_nuclei_ladder_{date}_{rung}_seed{hp.seed}"      # the name nuclei_ladder_base.py and nuclei_ladder_refit.py save under
        got = None if force else saved_rung(cfg, name, train, hp, dev)
        if got is not None:
            nets[rung], ih, rs = got
            print(f"      loaded {name}")
            continue
        qtr = qtr or {r["id"]: LC.frozen_quantities(cfg, r["id"], LC.SIZE) for r in train}
        net, init_hash, rng_start = train_rung(cfg, rung, train, qtr, hp, dev, target_role="nuclei")
        nets[rung] = net; ih, rs = init_hash, rng_start   # the same for every step: train_rung reseeds before each

    status = "development" if date == DEV else "validation"
    per = []
    for rec in val:
        sid = rec["id"]; q = LC.frozen_quantities(cfg, sid, LC.SIZE)
        truth = load_input(cfg.canon / sid / f"{sid}_nuclei.tif", rec["target_channel"], LC.SIZE)[0].numpy().astype(np.float64)
        b = LE.score_rung(nets[BF], LC.build_rung(BF, q), q, q["voi"], truth, "nuclei", sigma=sigma, dev=dev)
        s = LE.score_rung(nets[SIL], LC.build_rung(SIL, q), q, q["voi"], truth, "nuclei", sigma=sigma, dev=dev)
        per.append({"fold": date, "status": status, "id": sid, "train_n": len(train),
                    "dS_bf": round(b["global_agreement"], 5), "dS_sil": round(s["global_agreement"], 5),
                    "dS_delta": round(b["global_agreement"] - s["global_agreement"], 5),
                    "dH_bf": round(b["density_half"], 5), "dH_sil": round(s["density_half"], 5),
                    "dres_bf": round(b["local"], 5), "dres_sil": round(s["local"], 5),
                    "dres_delta": round(b["local"] - s["local"], 5),
                    "rawres_bf": round(b["raw_residual"], 5), "rawres_sil": round(s["raw_residual"], 5),
                    "fp_bf": round(b["footprint"], 5), "fp_sil": round(s["footprint"], 5),
                    "fp_delta": round(b["footprint"] - s["footprint"], 5),
                    "cc_truth": round(cortex_core_ratio(q["S"], q["M"], truth), 4),
                    "cc_bf": round(b["shell_core"], 4), "cc_sil": round(s["shell_core"], 4),
                    "bf_voi_mae": round(b["voi_mae"], 4), "bf_voi_nrmse": round(b["voi_nrmse"], 4),
                    "sil_voi_mae": round(s["voi_mae"], 4), "sil_voi_nrmse": round(s["voi_nrmse"], 4)})

    dSd = np.array([p["dS_delta"] for p in per]); drd = np.array([p["dres_delta"] for p in per])
    fpd = np.array([p["fp_delta"] for p in per])
    summ = {"fold": date, "status": status, "n": len(val), "train_n": len(train), "sigma": round(sigma, 4),
            "mean_dS_delta": round(float(dSd.mean()), 5), "median_dS_delta": round(float(np.median(dSd)), 5),
            "prop_pos_dS": f"{int((dSd > 0).sum())}/{len(dSd)}",
            "mean_dres_delta": round(float(drd.mean()), 5), "median_dres_delta": round(float(np.median(drd)), 5),
            "prop_pos_dres": f"{int((drd > 0).sum())}/{len(drd)}",
            "median_fp_delta": round(float(np.median(fpd)), 5),
            "cc_truth": round(float(np.mean([p["cc_truth"] for p in per])), 4),
            "cc_bf": round(float(np.mean([p["cc_bf"] for p in per])), 4),
            "cc_sil": round(float(np.mean([p["cc_sil"] for p in per])), 4),
            "dS_bf": round(float(np.mean([p["dS_bf"] for p in per])), 5),
            "dS_sil": round(float(np.mean([p["dS_sil"] for p in per])), 5)}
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
    sigma, _ = read_frozen_sigma(cfg)
    seed = cfg.seed if args.seed is None else args.seed
    sfx = seed_suffix(seed)
    hp = SimpleNamespace(epochs=args.epochs, batch=16, lr=1e-3, base=32, seed=seed)
    print(f"ENDPOINT RE-BASELINE (nuclei) - arms bf ({BF}) vs sil ({SIL}) | {dev} | mask q['voi'] | sigma {sigma:.4f} | seed {hp.seed} | epochs {hp.epochs}")
    print(f"folds: {folds}  (development = {DEV}) | supersedes historical nuclei_crossdate_*{sfx}.csv on the unified loop\n")

    all_per, all_sum, hashes = [], [], {}
    for i, date in enumerate(folds, 1):
        per, summ, (ih, rs) = run_fold(cfg, date, hp, dev, sigma, force=args.force)
        all_per += per; all_sum.append(summ); hashes[date] = {"init": ih, "rng": rs}
        LE.write_csv(cfg.outputs / f"nuclei_endpoint_crossdate_per_spheroid{sfx}.csv", PER_COLS, all_per)
        LE.write_csv(cfg.outputs / f"nuclei_endpoint_crossdate_fold_summary{sfx}.csv", SUM_COLS, all_sum)
        flag = "" if (ih == REF_INIT and rs == REF_RNG) else "  <-- HASH DIVERGES"
        print(f"  [{i}/{len(folds)}] {date} ({summ['status']:11}) n={summ['n']} train={summ['train_n']}:  "
              f"dS_delta mean {summ['mean_dS_delta']:+.3f} pos {summ['prop_pos_dS']}  |  "
              f"dres_delta mean {summ['mean_dres_delta']:+.3f} pos {summ['prop_pos_dres']}  |  "
              f"cc truth {summ['cc_truth']:.2f} bf {summ['cc_bf']:.2f} sil {summ['cc_sil']:.2f}  |  "
              f"dS bf {summ['dS_bf']:.3f} sil {summ['dS_sil']:.3f}{flag}")

    (cfg.outputs / f"nuclei_endpoint_crossdate_summary{sfx}.json").write_text(json.dumps(
        {"stage": "nuclei_endpoint_crossdate", "arms": "bf=full (r5) vs sil=geometry (r1)",
         "folds": folds, "development": DEV, "epochs": hp.epochs, "mask": "q['voi'] (dilated)", "sigma": sigma,
         "supersedes": "nuclei_crossdate_*.csv (historical loop)", "ref_init": REF_INIT, "ref_rng": REF_RNG,
         "loop_hashes": hashes, "fold_summary": all_sum}, indent=2))
    print(f"\n  outputs: nuclei_endpoint_crossdate_per_spheroid{sfx}.csv / _fold_summary{sfx}.csv / _summary{sfx}.json")
    print("  (metrics only - no pass/fail read; bf-vs-silhouette read by hand off the panel, as in Blocks 1/2)")


if __name__ == "__main__":
    main()
