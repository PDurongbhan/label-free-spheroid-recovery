#!/usr/bin/env python3
r"""
actin_ladder_refit.py - actin cross-validation with one imaging day held out for Steps 3, 4 and 5 of the
spatial input ablation, adding the shell and core means and the error in radial placement of each step.

Each fold loads the model saved as hmsc_actin_ladder_<fold>_<input>_seed<n>, or trains and saves it
(--force trains again, --no-save keeps none); held-out sections are scored inside the spheroid mask M (q["M"]).
Steps 3 and 4 are compared with actin_ladder_crossdate_per_spheroid.csv, and Step 5 with the mask-independent
columns of actin_endpoint_crossdate_per_spheroid.csv, at the rounding of those tables; the script stops if
either is absent, and a difference is printed, after which the new columns cannot be relied on.
Writes actin_ladder_refit_per_spheroid.csv after each fold, then actin_ladder_refit_summary.json.
Run:  python src/actin_ladder_refit.py            # six folds; a saved model is loaded, any other is trained
      python src/actin_ladder_refit.py --force    # trains the 18 models again (~1.5-2 h) and replaces the saved ones
      python src/actin_ladder_refit.py --only 2020-06-23 --epochs 2 --force --no-save   # short trial run
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
import math
from types import SimpleNamespace

import numpy as np
import torch

from dataset import build_hmsc_loo_splits, load_config, seed_suffix
from measures import load_input, cortex_core_ratio, CORTEX, CORE
import ladder_common as LC
import ladder_eval as LE
from ladder_train_common import saved_rung, train_rung

FOLDS = ["2020-06-20", "2020-06-23", "2020-06-25", "2020-06-27", "2020-06-30", "2020-07-02"]
DEV = "2020-06-23"
LO, HI, FULL = "radial_context", "outershell_context", "full"
RUNG_TAGS = (("r3", LO), ("r4", HI), ("r5", FULL))
REF_INIT, REF_RNG = "b53c06d2a0e80f58", "06c62c76d6f6551d"

# COMMITTED_R5 was scored inside V, not M: only `resid` and `cc` (taken inside M whatever mask is passed)
# and `fp` (inside the Otsu mask of the ground truth) can agree with it, so Step 5 is checked on CHECK_R5 alone.
COMMITTED = "actin_ladder_crossdate_per_spheroid.csv"
COMMITTED_R5 = "actin_endpoint_crossdate_per_spheroid.csv"
CHECK_METRICS = ["resid", "voi_p", "fp", "cc", "voi_ssim", "voi_mae", "voi_nrmse"]
CHECK_R5 = {"resid": "resid_bf", "fp": "otsu_bf", "cc": "cc_bf"}
NEW_METRICS = ["shell", "core", "logcal"]
ALL_METRICS = CHECK_METRICS + NEW_METRICS
# the rounding of the two reference tables: any other rounding fails the exact comparison
ROUND = {"resid": 5, "voi_p": 5, "fp": 5, "cc": 4, "voi_ssim": 4, "voi_mae": 4, "voi_nrmse": 4,
         "shell": 5, "core": 5, "logcal": 5}

PER_COLS = ["fold", "status", "id", "train_n", "cc_truth", "shell_truth", "core_truth"] + \
           [f"{m}_{t}" for t, _ in RUNG_TAGS for m in ALL_METRICS]


def _check_fold(committed, committed_r5, per):
    """(worst_abs_diff, detail) of Steps 3, 4 and 5 against their two reference tables."""
    worst, where = 0.0, ""

    def note(d, msg):
        nonlocal worst, where
        if d > worst:
            worst, where = d, msg

    for row in per:
        key = (str(row["fold"]), str(row["id"]))
        ref = committed.get(key)
        if ref is None:
            return float("inf"), f"{row['id']} absent from committed ladder CSV"
        for tag in ("r3", "r4"):
            for m in CHECK_METRICS:
                col = f"{m}_{tag}"
                if col not in ref:
                    continue
                note(abs(float(row[col]) - float(ref[col])),
                     f"{row['id']} {col} refit {row[col]} vs ladder {ref[col]}")
        note(abs(float(row["cc_truth"]) - float(ref["cc_truth"])), f"{row['id']} cc_truth")

        ref5 = committed_r5.get(key)
        if ref5 is None:
            return float("inf"), f"{row['id']} absent from committed endpoint CSV"
        for m, col in CHECK_R5.items():
            note(abs(float(row[f"{m}_r5"]) - float(ref5[col])),
                 f"{row['id']} {m}_r5 refit {row[f'{m}_r5']} vs endpoint {col} {ref5[col]}")
    return worst, where


def run_fold(cfg, date, hp, dev, save_ckpt=True, force=False):
    train, val = build_hmsc_loo_splits(cfg.manifest, holdout_date=date, target_role="actin")
    qtr = {}

    nets, ih, rs, saved = {}, None, None, []
    for tag, rung in RUNG_TAGS:
        run_dir = cfg.runs / f"hmsc_actin_ladder_{date}_{rung}_seed{hp.seed}"
        got = None if force else saved_rung(cfg, run_dir.name, train, hp, dev)
        if got is not None:
            nets[rung], ih, rs = got
            print(f"      loaded {run_dir.name}")
            continue
        qtr = qtr or {r["id"]: LC.frozen_quantities(cfg, r["id"], LC.SIZE) for r in train}
        net, init_hash, rng_start = train_rung(cfg, rung, train, qtr, hp, dev, target_role="actin")
        nets[rung] = net; ih, rs = init_hash, rng_start          # train_rung calls set_seed first, so the same for every step
        if save_ckpt:
            run_dir.mkdir(parents=True, exist_ok=True)
            torch.save(net.state_dict(), run_dir / "model.pt")
            (run_dir / "run_metadata.json").write_text(json.dumps({
                "stage": "actin_ladder_refit", "target_role": "actin", "rung": rung, "rung_tag": tag,
                "holdout_date": date, "n_train": len(train), "train_ids": [r["id"] for r in train],
                "hyperparams": {"size": LC.SIZE, "epochs": hp.epochs, "batch": hp.batch,
                                "lr": hp.lr, "base": hp.base, "seed": hp.seed},
                "mask": "q['M'] (raw)",
                "init_hash": init_hash, "rng_start_hash": rng_start}, indent=2))
            saved.append(str(run_dir / "model.pt"))

    status = "development" if date == DEV else "validation"
    per = []
    for rec in val:
        sid = rec["id"]; q = LC.frozen_quantities(cfg, sid, LC.SIZE)
        truth = load_input(cfg.canon / sid / f"{sid}_actin.tif",
                           rec["target_channel"], LC.SIZE)[0].numpy().astype(np.float64)
        sh_t, co_t, cc_t = LE.shell_core_parts(q["S"], q["M"], truth)
        row = {"fold": date, "status": status, "id": sid, "train_n": len(train),
               "cc_truth": round(cortex_core_ratio(q["S"], q["M"], truth), 4),
               "shell_truth": round(sh_t, 5), "core_truth": round(co_t, 5)}
        for tag, rung in RUNG_TAGS:
            s = LE.score_rung(nets[rung], LC.build_rung(rung, q), q, q["M"], truth, "actin", dev=dev)
            sh, co, ratio = LE.shell_core_parts(q["S"], q["M"], s["pred"])
            if not math.isnan(ratio) and abs(ratio - s["shell_core"]) > 1e-6:
                raise SystemExit(f"shell/core split does NOT reconcile with score_rung for {sid} {rung}: "
                                 f"{ratio} vs {s['shell_core']}")
            vals = {"resid": s["local"], "voi_p": s["voi_p"], "fp": s["footprint"],
                    "cc": s["shell_core"], "voi_ssim": s["voi_ssim"], "voi_mae": s["voi_mae"],
                    "voi_nrmse": s["voi_nrmse"], "shell": sh, "core": co,
                    "logcal": LE.logcal(s["shell_core"], cc_t)}
            for m, v in vals.items():
                row[f"{m}_{tag}"] = round(v, ROUND[m])
        per.append(row)
    return per, (ih, rs), saved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=str, default=None)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--seed", type=int, default=None, help="default: the configured seed")
    ap.add_argument("--no-save", action="store_true", help="skip checkpoint saving (smoke only)")
    ap.add_argument("--force", action="store_true", help="train even where a saved model exists")
    args = ap.parse_args()
    folds = [args.only] if args.only else FOLDS

    cfg = load_config()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    seed = cfg.seed if args.seed is None else args.seed
    hp = SimpleNamespace(epochs=args.epochs, batch=16, lr=1e-3, base=32, seed=seed)
    committed = LE.load_committed(cfg, COMMITTED, "the refit is gated on reproducing the committed ladder numbers; without the\n  committed CSV there is nothing to check against. Restore it before running.")
    committed_r5 = LE.load_committed(cfg, COMMITTED_R5, "the refit is gated on reproducing the committed endpoint numbers; without the\n  committed CSV there is nothing to check against. Restore it before running.")
    smoke = args.epochs < 400
    sfx = seed_suffix(seed)

    print(f"ACTIN LADDER REFIT - r3 -> r4 -> r5 | {dev} | mask q['M'] (RAW) | seed {hp.seed} | epochs {hp.epochs}")
    print(f"folds: {folds} (development = {DEV}) | checkpoints: {'OFF' if args.no_save else 'SAVED to cfg.runs'}")
    if smoke:
        print("  SMOKE RUN (epochs < 400): reproducibility check will NOT match and is reported for plumbing only")
    print()

    all_per, hashes, ckpts, checks = [], {}, [], {}
    for i, date in enumerate(folds, 1):
        per, (ih, rs), saved = run_fold(cfg, date, hp, dev, save_ckpt=not args.no_save, force=args.force)
        all_per += per; hashes[date] = {"init": ih, "rng": rs}; ckpts += saved
        LE.write_csv(cfg.outputs / f"actin_ladder_refit_per_spheroid{sfx}.csv", PER_COLS, all_per)

        worst, where = _check_fold(committed, committed_r5, per)
        checks[date] = {"worst_abs_diff": worst, "detail": where}
        hflag = "" if (ih == REF_INIT and rs == REF_RNG) else "  <-- HASH DIVERGES"
        verdict = "REPRODUCES" if worst == 0.0 else (f"DIFFERS worst {worst:.2e}" if not smoke else f"(smoke, {worst:.2e})")
        print(f"  [{i}/{len(folds)}] {date} ({per[0]['status']:11}) n={len(per)} train={per[0]['train_n']}:  "
              f"{verdict}{hflag}")
        if worst != 0.0 and not smoke:
            print(f"        worst: {where}")
            print("        STOP AND INVESTIGATE - the committed ladder numbers are not being reproduced.")
            print("        The new columns are not trustworthy until this is understood.")

    ok = all(v["worst_abs_diff"] == 0.0 for v in checks.values())
    (cfg.outputs / f"actin_ladder_refit_summary{sfx}.json").write_text(json.dumps(
        {"stage": "actin_ladder_refit", "transition": "r3->r4->r5", "folds": folds, "development": DEV,
         "epochs": hp.epochs, "mask": "q['M'] (raw)",
         "shellcore_mask": "raw q['M']", "bands": {"CORTEX": list(CORTEX), "CORE": list(CORE)},
         "ref_init": REF_INIT, "ref_rng": REF_RNG, "loop_hashes": hashes,
         "checkpoints": ckpts, "reproducibility": checks,
         "reproduces_committed": bool(ok and not smoke),
         "new_columns": NEW_METRICS}, indent=2))

    print(f"\n  reproducibility vs the committed ladder (r3,r4) and endpoint (r5): {'ALL FOLDS EXACT' if ok and not smoke else 'see per-fold lines'}")
    print(f"  checkpoints saved: {len(ckpts)}")
    print(f"  outputs: actin_ladder_refit_per_spheroid{sfx}.csv / _summary{sfx}.json")
    print("  new columns: shell, core, logcal (per rung) - the in-domain counterpart of the transfer")
    print("  core-suppression finding, which a ratio alone cannot answer")


if __name__ == "__main__":
    main()
