#!/usr/bin/env python3
r"""
nuclei_ladder_crossdate.py - Steps 3, 4 and 5 of the nuclei input series (radial_context,
outershell_context, full) in cross-validation with one imaging day held out.

Each fold trains the three models with train_rung and saves none. sigma is the one
measures.read_frozen_sigma reads, which stops if its audit is absent or did not pass; scored inside the
evaluation region V (q["voi"]). Writes after each fold nuclei_ladder_crossdate_per_spheroid.csv (every
held-out section, three steps), nuclei_ladder_crossdate_fold_summary.csv (the Step 3 to 4 and Step 4 to
5 differences per fold) and nuclei_ladder_crossdate_summary.json, with _seed<n> for an initialisation
other than seed 0.
Run:  python src/nuclei_ladder_crossdate.py                        # all six folds (~1.5h, 18 models)
      python src/nuclei_ladder_crossdate.py --only 2020-06-23      # one fold
      python src/nuclei_ladder_crossdate.py --only 2020-06-23 --epochs 2   # short trial run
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
from ladder_train_common import train_rung

FOLDS = ["2020-06-20", "2020-06-23", "2020-06-25", "2020-06-27", "2020-06-30", "2020-07-02"]
DEV = "2020-06-23"
R3, R4, R5 = "radial_context", "outershell_context", "full"
REF_INIT, REF_RNG = "b53c06d2a0e80f58", "06c62c76d6f6551d"

_RUNG_METRICS = ["dres", "rawres", "dS", "dH", "fp", "voi_nrmse", "cc"]
PER_COLS = ["fold", "status", "id", "train_n", "cc_truth"] + \
           [f"{m}_{r}" for r in ("r3", "r4", "r5") for m in _RUNG_METRICS]
SUM_COLS = ["fold", "status", "n", "train_n", "sigma",
            "mean_dres_43", "median_dres_43", "prop_pos_dres_43", "median_fp_43",
            "mean_dres_54", "median_dres_54", "prop_pos_dres_54", "median_fp_54",
            "cc_truth", "cc_r3", "cc_r4", "cc_r5", "dS_r3", "dS_r4", "dS_r5"]


def _row_metrics(s):
    return {"dres": s["local"], "rawres": s["raw_residual"], "dS": s["global_agreement"],
            "dH": s["density_half"], "fp": s["footprint"], "voi_nrmse": s["voi_nrmse"], "cc": s["shell_core"]}


def run_fold(cfg, date, hp, dev, sigma):
    train, val = build_hmsc_loo_splits(cfg.manifest, holdout_date=date, target_role="nuclei")
    qtr = {r["id"]: LC.frozen_quantities(cfg, r["id"], LC.SIZE) for r in train}
    nets, ih, rs = {}, None, None
    for rung in (R3, R4, R5):
        net, init_hash, rng_start = train_rung(cfg, rung, train, qtr, hp, dev, target_role="nuclei")
        nets[rung] = net; ih, rs = init_hash, rng_start   # the same for every step: train_rung reseeds before each

    status = "development" if date == DEV else "validation"
    per = []
    for rec in val:
        sid = rec["id"]; q = LC.frozen_quantities(cfg, sid, LC.SIZE)
        truth = load_input(cfg.canon / sid / f"{sid}_nuclei.tif", rec["target_channel"], LC.SIZE)[0].numpy().astype(np.float64)
        m = {}
        for tag, rung in (("r3", R3), ("r4", R4), ("r5", R5)):
            s = LE.score_rung(nets[rung], LC.build_rung(rung, q), q, q["voi"], truth, "nuclei", sigma=sigma, dev=dev)
            m[tag] = _row_metrics(s)
        row = {"fold": date, "status": status, "id": sid, "train_n": len(train),
               "cc_truth": round(cortex_core_ratio(q["S"], q["M"], truth), 4)}
        for tag in ("r3", "r4", "r5"):
            for k in _RUNG_METRICS:
                row[f"{k}_{tag}"] = round(m[tag][k], 5 if k != "cc" else 4)
        per.append(row)

    def arr(tag, k): return np.array([p[f"{k}_{tag}"] for p in per])
    d43 = arr("r4", "dres") - arr("r3", "dres"); f43 = arr("r4", "fp") - arr("r3", "fp")
    d54 = arr("r5", "dres") - arr("r4", "dres"); f54 = arr("r5", "fp") - arr("r4", "fp")
    summ = {"fold": date, "status": status, "n": len(val), "train_n": len(train), "sigma": round(sigma, 4),
            "mean_dres_43": round(float(d43.mean()), 5), "median_dres_43": round(float(np.median(d43)), 5),
            "prop_pos_dres_43": f"{int((d43 > 0).sum())}/{len(d43)}", "median_fp_43": round(float(np.median(f43)), 5),
            "mean_dres_54": round(float(d54.mean()), 5), "median_dres_54": round(float(np.median(d54)), 5),
            "prop_pos_dres_54": f"{int((d54 > 0).sum())}/{len(d54)}", "median_fp_54": round(float(np.median(f54)), 5),
            "cc_truth": round(float(np.mean([p["cc_truth"] for p in per])), 4),
            "cc_r3": round(float(np.mean([p["cc_r3"] for p in per])), 4),
            "cc_r4": round(float(np.mean([p["cc_r4"] for p in per])), 4),
            "cc_r5": round(float(np.mean([p["cc_r5"] for p in per])), 4),
            "dS_r3": round(float(np.mean([p["dS_r3"] for p in per])), 5),
            "dS_r4": round(float(np.mean([p["dS_r4"] for p in per])), 5),
            "dS_r5": round(float(np.mean([p["dS_r5"] for p in per])), 5)}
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
    sigma, _ = read_frozen_sigma(cfg)
    seed = cfg.seed if args.seed is None else args.seed
    sfx = seed_suffix(seed)
    hp = SimpleNamespace(epochs=args.epochs, batch=16, lr=1e-3, base=32, seed=seed)
    print(f"NUCLEI CROSS-DATE - chain r3 ({R3}) -> r4 ({R4}) -> r5 ({R5}) | {dev} | mask q['voi'] | sigma {sigma:.4f} | seed {hp.seed} | epochs {hp.epochs}")
    print(f"folds: {folds}  (development = {DEV})\n")

    all_per, all_sum, hashes = [], [], {}
    for i, date in enumerate(folds, 1):
        per, summ, (ih, rs) = run_fold(cfg, date, hp, dev, sigma)
        all_per += per; all_sum.append(summ); hashes[date] = {"init": ih, "rng": rs}
        LE.write_csv(cfg.outputs / f"nuclei_ladder_crossdate_per_spheroid{sfx}.csv", PER_COLS, all_per)
        LE.write_csv(cfg.outputs / f"nuclei_ladder_crossdate_fold_summary{sfx}.csv", SUM_COLS, all_sum)
        flag = "" if (ih == REF_INIT and rs == REF_RNG) else "  <-- HASH DIVERGES"
        print(f"  [{i}/{len(folds)}] {date} ({summ['status']:11}) n={summ['n']} train={summ['train_n']}:  "
              f"r4-r3 dres {summ['mean_dres_43']:+.3f} pos {summ['prop_pos_dres_43']}  |  "
              f"r5-r4 dres {summ['mean_dres_54']:+.3f} pos {summ['prop_pos_dres_54']}  |  "
              f"cc truth {summ['cc_truth']:.2f} r3 {summ['cc_r3']:.2f} r4 {summ['cc_r4']:.2f} r5 {summ['cc_r5']:.2f}  |  "
              f"dS {summ['dS_r3']:.3f}/{summ['dS_r4']:.3f}/{summ['dS_r5']:.3f}{flag}")

    (cfg.outputs / f"nuclei_ladder_crossdate_summary{sfx}.json").write_text(json.dumps(
        {"stage": "nuclei_ladder_crossdate", "chain": "r3->r4->r5 (radial_context -> outershell_context -> full)",
         "folds": folds, "development": DEV, "epochs": hp.epochs, "mask": "q['voi'] (dilated)", "sigma": sigma,
         "ref_init": REF_INIT, "ref_rng": REF_RNG, "loop_hashes": hashes, "fold_summary": all_sum}, indent=2))
    print(f"\n  outputs: nuclei_ladder_crossdate_per_spheroid{sfx}.csv / _fold_summary{sfx}.csv / _summary{sfx}.json")
    print("  (metrics only - no interpretation label; read the chain by hand, as with the original nuclei crossdate table)")


if __name__ == "__main__":
    main()
