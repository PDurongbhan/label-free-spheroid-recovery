#!/usr/bin/env python3
r"""
nuclei_ladder_base.py - Steps 1 and 2 of the nuclei input series (geometry_only, geometry_context) in
cross-validation with one imaging day held out.

Each fold loads hmsc_nuclei_ladder_<date>_<rung>_seed<n> from cfg.runs, or trains it with train_rung and
saves model.pt and run_metadata.json there (not with --no-save). sigma is read by
measures.read_frozen_sigma; scored inside the evaluation region V (q["voi"]). Needs
nuclei_endpoint_crossdate_per_spheroid.csv: after each fold, Step 1 is compared with its outline-only
columns and reported as the same, within rounding or different; Step 2 has no reference. Stops if the
shell and core means do not give score_rung's shell-to-core ratio. Writes
nuclei_ladder_base_{per_spheroid.csv,summary.json}, with _seed<n> for an initialisation other than seed 0.
Run:  python src/nuclei_ladder_base.py            # six folds; a saved model is loaded, and --force trains the 12 again
      python src/nuclei_ladder_base.py --only 2020-06-23 --epochs 2 --force --no-save   # short trial run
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
from measures import load_input, cortex_core_ratio
from measures import read_frozen_sigma
import ladder_common as LC
import ladder_eval as LE
from ladder_train_common import saved_rung, train_rung

FOLDS = ["2020-06-20", "2020-06-23", "2020-06-25", "2020-06-27", "2020-06-30", "2020-07-02"]
DEV = "2020-06-23"
RUNG_TAGS = (("r1", "geometry_only"), ("r2", "geometry_context"))
REF_INIT, REF_RNG = "b53c06d2a0e80f58", "06c62c76d6f6551d"
ROLE = "nuclei"
COMMITTED_R1 = "nuclei_endpoint_crossdate_per_spheroid.csv"
CHECK_R1 = {"dres": "dres_sil", "rawres": "rawres_sil", "dS": "dS_sil", "dH": "dH_sil",
            "fp": "fp_sil", "cc": "cc_sil"}
METRICS = ["dres", "rawres", "dS", "dH", "fp", "voi_nrmse", "cc", "voi_p", "voi_ssim", "voi_mae",
           "shell", "core", "logcal"]
ROUND = {m: (4 if m == "cc" else 5) for m in METRICS}

PER_COLS = ["fold", "status", "id", "train_n", "cc_truth", "shell_truth", "core_truth"] + \
           [f"{m}_{t}" for t, _ in RUNG_TAGS for m in METRICS]


def run_fold(cfg, date, hp, dev, sigma, save_ckpt=True, force=False):
    train, val = build_hmsc_loo_splits(cfg.manifest, holdout_date=date, target_role=ROLE)
    qtr = {}

    nets, ih, rs, saved = {}, None, None, []
    for tag, rung in RUNG_TAGS:
        run_dir = cfg.runs / f"hmsc_{ROLE}_ladder_{date}_{rung}_seed{hp.seed}"
        got = None if force else saved_rung(cfg, run_dir.name, train, hp, dev)
        if got is not None:
            nets[rung], ih, rs = got
            print(f"      loaded {run_dir.name}")
            continue
        qtr = qtr or {r["id"]: LC.frozen_quantities(cfg, r["id"], LC.SIZE) for r in train}
        net, init_hash, rng_start = train_rung(cfg, rung, train, qtr, hp, dev, target_role=ROLE)
        nets[rung] = net; ih, rs = init_hash, rng_start
        if save_ckpt:
            run_dir.mkdir(parents=True, exist_ok=True)
            torch.save(net.state_dict(), run_dir / "model.pt")
            (run_dir / "run_metadata.json").write_text(json.dumps({
                "stage": "nuclei_ladder_base", "target_role": ROLE, "rung": rung, "rung_tag": tag,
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
        truth = load_input(cfg.canon / sid / f"{sid}_{ROLE}.tif",
                           rec["target_channel"], LC.SIZE)[0].numpy().astype(np.float64)
        sh_t, co_t, cc_t = LE.shell_core_parts(q["S"], q["M"], truth)
        row = {"fold": date, "status": status, "id": sid, "train_n": len(train),
               "cc_truth": round(cortex_core_ratio(q["S"], q["M"], truth), 4),
               "shell_truth": round(sh_t, 5), "core_truth": round(co_t, 5)}
        for tag, rung in RUNG_TAGS:
            s = LE.score_rung(nets[rung], LC.build_rung(rung, q), q, q["voi"], truth, ROLE,
                              sigma=sigma, dev=dev)
            sh, co, ratio = LE.shell_core_parts(q["S"], q["M"], s["pred"])
            if not math.isnan(ratio) and abs(ratio - s["shell_core"]) > 1e-6:
                raise SystemExit(f"shell/core split does not reconcile for {sid} {rung}")
            vals = {"dres": s["local"], "rawres": s["raw_residual"], "dS": s["global_agreement"],
                    "dH": s["density_half"], "fp": s["footprint"], "voi_nrmse": s["voi_nrmse"],
                    "cc": s["shell_core"], "voi_p": s["voi_p"], "voi_ssim": s["voi_ssim"],
                    "voi_mae": s["voi_mae"], "shell": sh, "core": co,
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
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--force", action="store_true", help="train even where a saved model exists")
    args = ap.parse_args()
    folds = [args.only] if args.only else FOLDS

    cfg = load_config()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sigma, _ = read_frozen_sigma(cfg)
    seed = cfg.seed if args.seed is None else args.seed
    hp = SimpleNamespace(epochs=args.epochs, batch=16, lr=1e-3, base=32, seed=seed)
    committed = LE.load_committed(cfg, COMMITTED_R1, "r1 is gated against the committed endpoint 'sil' arm. Restore it before running.")
    smoke = args.epochs < 400
    sfx = seed_suffix(seed)

    print(f"NUCLEI LADDER BASE - r1 (geometry_only) -> r2 (geometry_context) | {dev} | "
          f"mask q['voi'] | sigma {sigma:.4f} | seed {hp.seed} | epochs {hp.epochs}")
    print(f"folds: {folds} (development = {DEV}) | checkpoints: {'OFF' if args.no_save else 'SAVED'}")
    print("  r1 gated against the committed endpoint 'sil' arm; r2 is NEW cross-date (ungated by design)")
    if smoke:
        print("  SMOKE RUN: r1 gate will not match, reported for plumbing only")
    print()

    all_per, hashes, ckpts, checks = [], {}, [], {}
    for i, date in enumerate(folds, 1):
        per, (ih, rs), saved = run_fold(cfg, date, hp, dev, sigma, save_ckpt=not args.no_save, force=args.force)
        all_per += per; hashes[date] = {"init": ih, "rng": rs}; ckpts += saved
        LE.write_csv(cfg.outputs / f"nuclei_ladder_base_per_spheroid{sfx}.csv", PER_COLS, all_per)

        worst, where = LE.check_r1(committed, per, CHECK_R1)
        checks[date] = {"worst_abs_diff": worst, "detail": where}
        hflag = "" if (ih == REF_INIT and rs == REF_RNG) else "  <-- HASH DIVERGES"
        if smoke:
            verdict = f"(smoke, {worst:.2e})"
        elif worst == 0.0:
            verdict = "r1 REPRODUCES"
        elif worst <= 1e-4:
            verdict = f"r1 matches within rounding ({worst:.1e})"
        else:
            verdict = f"r1 DIFFERS worst {worst:.2e}"
        print(f"  [{i}/{len(folds)}] {date} ({per[0]['status']:11}) n={len(per)} "
              f"train={per[0]['train_n']}:  {verdict}{hflag}")
        if worst > 1e-4 and not smoke:
            print(f"        worst: {where}")
            print("        INVESTIGATE - r1 should reproduce the committed endpoint sil arm.")

    ok = all(v["worst_abs_diff"] <= 1e-4 for v in checks.values())
    (cfg.outputs / f"nuclei_ladder_base_summary{sfx}.json").write_text(json.dumps(
        {"stage": "nuclei_ladder_base", "rungs": "r1->r2", "folds": folds, "development": DEV,
         "epochs": hp.epochs, "mask": "q['voi'] (dilated)", "sigma": sigma,
         "gate": {"r1_vs": COMMITTED_R1, "metrics": CHECK_R1, "r2": "new cross-date, ungated"},
         "ref_init": REF_INIT, "ref_rng": REF_RNG, "loop_hashes": hashes,
         "checkpoints": ckpts, "r1_reproducibility": checks,
         "r1_reproduces_committed": bool(ok and not smoke)}, indent=2))

    print(f"\n  r1 vs committed endpoint sil arm: {'ALL FOLDS OK' if ok and not smoke else 'see per-fold lines'}")
    print(f"  checkpoints saved: {len(ckpts)}")
    print(f"  outputs: nuclei_ladder_base_per_spheroid{sfx}.csv / _summary{sfx}.json")
    print("  r2 is new cross-date - the context transition (r2 - r1) is now validatable beyond the dev fold")


if __name__ == "__main__":
    main()
