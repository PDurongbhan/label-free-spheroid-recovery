#!/usr/bin/env python3
r"""
nuclei_ladder_refit.py - Steps 3, 4 and 5 of the nuclei input series in cross-validation with one
imaging day held out, with the models saved and every score of the scoring path.

Each fold loads hmsc_nuclei_ladder_<date>_<rung>_seed<n> from cfg.runs, or trains it with train_rung and
saves it there. Needs nuclei_ladder_crossdate_per_spheroid.csv: after each fold, every column shared with
it is compared, and a difference is printed and recorded in the summary. Adds voi_p, voi_ssim, voi_mae,
shell, core and `logcal` (the error in radial placement) per step, and stops if shell and core do not give
score_rung's shell-to-core ratio. Writes nuclei_ladder_refit_{per_spheroid.csv,summary.json}.
Run:  python src/nuclei_ladder_refit.py            # six folds; a saved model is loaded, any other is trained
      python src/nuclei_ladder_refit.py --force    # trains the 18 models again (~2-3 h) and replaces the saved ones
      python src/nuclei_ladder_refit.py --only 2020-06-23 --epochs 2 --force --no-save   # short trial run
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
from measures import read_frozen_sigma
import ladder_common as LC
import ladder_eval as LE
from ladder_train_common import saved_rung, train_rung

FOLDS = ["2020-06-20", "2020-06-23", "2020-06-25", "2020-06-27", "2020-06-30", "2020-07-02"]
DEV = "2020-06-23"
R3, R4, R5 = "radial_context", "outershell_context", "full"
RUNG_TAGS = (("r3", R3), ("r4", R4), ("r5", R5))
REF_INIT, REF_RNG = "b53c06d2a0e80f58", "06c62c76d6f6551d"

COMMITTED = "nuclei_ladder_crossdate_per_spheroid.csv"
CHECK_METRICS = ["dres", "rawres", "dS", "dH", "fp", "voi_nrmse", "cc"]   # columns of the reference CSV; _check_fold skips a missing one unreported
NEW_METRICS = ["voi_p", "voi_ssim", "voi_mae", "shell", "core", "logcal"]
ALL_METRICS = CHECK_METRICS + NEW_METRICS

PER_COLS = ["fold", "status", "id", "train_n", "cc_truth", "shell_truth", "core_truth"] + \
           [f"{m}_{t}" for t, _ in RUNG_TAGS for m in ALL_METRICS]


def _check_fold(committed, per):
    """Worst absolute difference from the reference CSV over the shared columns, and where; inf for a missing section."""
    worst, where = 0.0, ""
    for row in per:
        key = (str(row["fold"]), str(row["id"]))
        ref = committed.get(key)
        if ref is None:
            return float("inf"), f"{row['id']} absent from committed CSV"
        for tag, _ in RUNG_TAGS:
            for m in CHECK_METRICS:
                col = f"{m}_{tag}"
                if col not in ref:
                    continue
                d = abs(float(row[col]) - float(ref[col]))
                if d > worst:
                    worst, where = d, f"{row['id']} {col} refit {row[col]} vs committed {ref[col]}"
        d = abs(float(row["cc_truth"]) - float(ref["cc_truth"]))
        if d > worst:
            worst, where = d, f"{row['id']} cc_truth"
    return worst, where


def run_fold(cfg, date, hp, dev, sigma, save_ckpt=True, force=False):
    train, val = build_hmsc_loo_splits(cfg.manifest, holdout_date=date, target_role="nuclei")
    qtr = {}

    nets, ih, rs, saved = {}, None, None, []
    for tag, rung in RUNG_TAGS:
        run_dir = cfg.runs / f"hmsc_nuclei_ladder_{date}_{rung}_seed{hp.seed}"
        got = None if force else saved_rung(cfg, run_dir.name, train, hp, dev)
        if got is not None:
            nets[rung], ih, rs = got
            print(f"      loaded {run_dir.name}")
            continue
        qtr = qtr or {r["id"]: LC.frozen_quantities(cfg, r["id"], LC.SIZE) for r in train}
        net, init_hash, rng_start = train_rung(cfg, rung, train, qtr, hp, dev, target_role="nuclei")
        nets[rung] = net; ih, rs = init_hash, rng_start          # the same for every step: train_rung reseeds before each
        if save_ckpt:
            run_dir.mkdir(parents=True, exist_ok=True)
            torch.save(net.state_dict(), run_dir / "model.pt")
            (run_dir / "run_metadata.json").write_text(json.dumps({
                "stage": "nuclei_ladder_refit", "target_role": "nuclei", "rung": rung, "rung_tag": tag,
                "holdout_date": date, "n_train": len(train), "train_ids": [r["id"] for r in train],
                "hyperparams": {"size": LC.SIZE, "epochs": hp.epochs, "batch": hp.batch,
                                "lr": hp.lr, "base": hp.base, "seed": hp.seed},
                "mask": "q['voi'] (dilated)", "sigma": sigma,
                "init_hash": init_hash, "rng_start_hash": rng_start}, indent=2))
            saved.append(str(run_dir / "model.pt"))

    status = "development" if date == DEV else "validation"
    per = []
    for rec in val:
        sid = rec["id"]; q = LC.frozen_quantities(cfg, sid, LC.SIZE)
        truth = load_input(cfg.canon / sid / f"{sid}_nuclei.tif",
                           rec["target_channel"], LC.SIZE)[0].numpy().astype(np.float64)
        sh_t, co_t, cc_t = LE.shell_core_parts(q["S"], q["M"], truth)
        row = {"fold": date, "status": status, "id": sid, "train_n": len(train),
               "cc_truth": round(cortex_core_ratio(q["S"], q["M"], truth), 4),
               "shell_truth": round(sh_t, 5), "core_truth": round(co_t, 5)}
        for tag, rung in RUNG_TAGS:
            s = LE.score_rung(nets[rung], LC.build_rung(rung, q), q, q["voi"], truth,
                              "nuclei", sigma=sigma, dev=dev)
            sh, co, ratio = LE.shell_core_parts(q["S"], q["M"], s["pred"])
            if not math.isnan(ratio) and abs(ratio - s["shell_core"]) > 1e-6:
                raise SystemExit(f"shell/core split does NOT reconcile with score_rung for {sid} {rung}: "
                                 f"{ratio} vs {s['shell_core']}")
            vals = {"dres": s["local"], "rawres": s["raw_residual"], "dS": s["global_agreement"],
                    "dH": s["density_half"], "fp": s["footprint"], "voi_nrmse": s["voi_nrmse"],
                    "cc": s["shell_core"], "voi_p": s["voi_p"], "voi_ssim": s["voi_ssim"],
                    "voi_mae": s["voi_mae"], "shell": sh, "core": co,
                    "logcal": LE.logcal(s["shell_core"], cc_t)}
            for m, v in vals.items():
                row[f"{m}_{tag}"] = round(v, 5 if m != "cc" else 4)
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
    sigma, _ = read_frozen_sigma(cfg)
    seed = cfg.seed if args.seed is None else args.seed
    hp = SimpleNamespace(epochs=args.epochs, batch=16, lr=1e-3, base=32, seed=seed)
    committed = LE.load_committed(cfg, COMMITTED, "the refit is gated on reproducing the committed ladder numbers; without the\n  committed CSV there is nothing to check against. Restore it before running.")
    smoke = args.epochs < 400
    sfx = seed_suffix(seed)

    print(f"NUCLEI LADDER REFIT - r3 -> r4 -> r5 | {dev} | mask q['voi'] | sigma {sigma:.4f} | seed {hp.seed} | epochs {hp.epochs}")
    print(f"folds: {folds} (development = {DEV}) | checkpoints: {'OFF' if args.no_save else 'SAVED to cfg.runs'}")
    if smoke:
        print("  SMOKE RUN (epochs < 400): reproducibility check will NOT match and is reported for plumbing only")
    print()

    all_per, hashes, ckpts, checks = [], {}, [], {}
    for i, date in enumerate(folds, 1):
        per, (ih, rs), saved = run_fold(cfg, date, hp, dev, sigma, save_ckpt=not args.no_save, force=args.force)
        all_per += per; hashes[date] = {"init": ih, "rng": rs}; ckpts += saved
        LE.write_csv(cfg.outputs / f"nuclei_ladder_refit_per_spheroid{sfx}.csv", PER_COLS, all_per)

        worst, where = _check_fold(committed, per)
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
    (cfg.outputs / f"nuclei_ladder_refit_summary{sfx}.json").write_text(json.dumps(
        {"stage": "nuclei_ladder_refit", "chain": "r3->r4->r5", "folds": folds, "development": DEV,
         "epochs": hp.epochs, "mask": "q['voi'] (dilated)", "sigma": sigma,
         "shellcore_mask": "raw q['M']", "bands": {"CORTEX": list(CORTEX), "CORE": list(CORE)},
         "ref_init": REF_INIT, "ref_rng": REF_RNG, "loop_hashes": hashes,
         "checkpoints": ckpts, "reproducibility": checks,
         "reproduces_committed": bool(ok and not smoke),
         "new_columns": NEW_METRICS}, indent=2))

    print(f"\n  reproducibility vs the committed ladder: {'ALL FOLDS EXACT' if ok and not smoke else 'see per-fold lines'}")
    print(f"  checkpoints saved: {len(ckpts)}")
    print(f"  outputs: nuclei_ladder_refit_per_spheroid{sfx}.csv / _summary{sfx}.json")
    print("  new columns: voi_p, voi_ssim, voi_mae, shell, core, logcal (per rung)")


if __name__ == "__main__":
    main()
