#!/usr/bin/env python3
r"""
one_per_spheroid_fit.py - the full-brightfield model trained on one section per hMSC spheroid and scored
on the MC3T3-E1 and ATDC5 sections.

The training set is the all-30 model's, in its order, less the sections named by --leave-out. The run
stops unless what remains holds exactly one section of every hMSC spheroid in the manifest's
spheroid_group column. Training loop, input and hyperparameters are train_final_models.py's, so each fit's
two hashes must equal the all-30 model's at the same initialisation; a difference stops the run. Scoring
is that of the full-brightfield model in transfer_metric_calibration.py.

Outputs:     one_per_spheroid_{mc3t3,atdc5}_{actin,nuclei}_per_spheroid{seed}.csv, one_per_spheroid_summary{seed}.json
Checkpoints: cfg.runs/one_per_spheroid_{target}_seed{n}/
Run:  python src/one_per_spheroid_fit.py --leave-out HM010 HM024 HM027 [--seed n] [--plan]
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
from types import SimpleNamespace

import numpy as np
import torch

from dataset import (NO_HOLDOUT, build_loo_splits, load_config, manifest, pool_records, qc_map,
                     seed_suffix)
from measures import load_input, read_frozen_sigma
from model import UNet
import ladder_common as LC
import ladder_eval as LE
import ladder_train_common as LTC
from ladder_train_common import train_rung

RUNG = "full"
RUN_NAME = "one_per_spheroid_{role}_seed{seed}"
ALL30 = "hmsc_{role}_final_all_seed{seed}"
COHORTS = {"mc3t3": {"cell_type": "MC3T3-E1", "exclude": {"MC018", "MC029", "MC032", "MC033"}},
           "atdc5": {"cell_type": "ATDC5", "exclude": set()}}
COLS = ["id", "qc", "resid_full", "ssim_full", "mae_full", "nrmse_full", "shell_truth", "core_truth",
        "cc_truth", "shell_full", "core_full", "cc_full", "logcal_full", "cc_full_scorerung"]


def training_records(cfg, role, leave_out):
    """(all-30 records, records trained on), the second checked to hold one section per hMSC spheroid."""
    full, val = build_loo_splits(cfg.manifest, cell_type="hMSC", holdout_date=NO_HOLDOUT, target_role=role)
    assert not val
    df = manifest(cfg.manifest)
    group = {str(i).strip(): str(g).strip() for i, g in zip(df["spheroid_id"], df["spheroid_group"])
             if isinstance(g, str) and g.strip()}
    ids = [r["id"] for r in full]
    if set(leave_out) - set(ids):
        raise SystemExit(f"--leave-out names sections not in the hMSC pool: {sorted(set(leave_out) - set(ids))}")
    if any(i not in group for i in ids):
        raise SystemExit(f"sections without a spheroid_group: {sorted(i for i in ids if i not in group)}")
    kept = [r for r in full if r["id"] not in leave_out]
    per = {}
    for r in kept:
        per.setdefault(group[r["id"]], []).append(r["id"])
    twice = {g: v for g, v in per.items() if len(v) > 1}
    none = sorted({group[i] for i in ids} - set(per))
    if twice or none:
        raise SystemExit(f"not one section per spheroid: more than one {twice}; none {none}")
    return full, kept


def check_hashes(meta, ref, role, seed):
    for k in ("init_hash", "rng_start_hash"):
        if meta[k] != ref[k]:
            raise SystemExit(f"{role} seed {seed}: {k} {meta[k]} differs from the all-30 model's {ref[k]}")


def get_model(cfg, role, records, hp, dev, save, force):
    d = cfg.runs / RUN_NAME.format(role=role, seed=hp.seed)
    ref = json.loads((cfg.runs / ALL30.format(role=role, seed=hp.seed) / "run_metadata.json").read_text())
    if LTC.done(d) and not force:
        meta = json.loads((d / "run_metadata.json").read_text())
        check_hashes(meta, ref, role, hp.seed)
        net = UNet(base=hp.base)
        net.load_state_dict(torch.load(d / "model.pt", map_location=dev))
        return net.to(dev).eval(), meta, ref, True
    qtr = {r["id"]: LC.frozen_quantities(cfg, r["id"], LC.SIZE) for r in records}
    net, ih, rs = train_rung(cfg, RUNG, records, qtr, hp, dev, target_role=role)
    meta = {"stage": "one_per_spheroid", "target_role": role, "rung": RUNG, "cell_type": "hMSC",
            "n_train": len(records), "train_ids": [r["id"] for r in records],
            "hyperparams": {"size": LC.SIZE, "epochs": hp.epochs, "batch": hp.batch,
                            "lr": hp.lr, "base": hp.base, "seed": hp.seed},
            "init_hash": ih, "rng_start_hash": rs,
            "all30_init_hash": ref["init_hash"], "all30_rng_start_hash": ref["rng_start_hash"]}
    if save:
        d.mkdir(parents=True, exist_ok=True)
        torch.save(net.state_dict(), d / "model.pt")
        (d / "run_metadata.json").write_text(json.dumps(meta, indent=2))
    check_hashes(meta, ref, role, hp.seed)
    return net, meta, ref, False


def score(cfg, net, role, ck, sigma, qc, dev):
    """Scores as transfer_metric_calibration.py scores the full-brightfield model, at its rounding."""
    c, rows = COHORTS[ck], []
    for rec in pool_records(cfg, c["cell_type"], c["exclude"], role):
        sid = rec["id"]
        q = LC.frozen_quantities(cfg, sid, LC.SIZE)
        truth = load_input(cfg.canon / sid / f"{sid}_{role}.tif",
                           rec["target_channel"], LC.SIZE)[0].numpy().astype(np.float64)
        s = LE.score_rung(net, LC.build_rung(RUNG, q), q, q["voi"], truth, role, sigma=sigma, dev=dev)
        sh_t, co_t, cc_t = LE.shell_core_parts(q["S"], q["M"], truth)
        sh_f, co_f, cc_f = LE.shell_core_parts(q["S"], q["M"], s["pred"])
        rows.append({"id": sid, "qc": qc.get(sid, "?"), "resid_full": round(s["local"], 5),
                     "ssim_full": round(s["voi_ssim"], 5), "mae_full": round(s["voi_mae"], 5),
                     "nrmse_full": round(s["voi_nrmse"], 5),
                     "shell_truth": round(sh_t, 5), "core_truth": round(co_t, 5), "cc_truth": round(cc_t, 4),
                     "shell_full": round(sh_f, 5), "core_full": round(co_f, 5), "cc_full": round(cc_f, 4),
                     "logcal_full": round(LE.logcal(cc_f, cc_t), 5),
                     "cc_full_scorerung": round(s["shell_core"], 4)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--leave-out", nargs="+", required=True, help="hMSC sections not trained on")
    ap.add_argument("--seed", type=int, default=None, help="default: the configured seed")
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    seed = cfg.seed if args.seed is None else args.seed
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    hp = SimpleNamespace(epochs=args.epochs, batch=16, lr=1e-3, base=32, seed=seed)
    leave_out = set(args.leave_out)

    if args.plan:
        print("PLAN - nothing is trained.\n")
        for role in ("actin", "nuclei"):
            full, kept = training_records(cfg, role, leave_out)
            d = LTC.done(cfg.runs / RUN_NAME.format(role=role, seed=seed))
            print(f"  {role:6} seed {seed}: {len(kept)} of {len(full)} hMSC sections, leaving out "
                  f"{sorted(leave_out)}: {'skip' if d and not args.force else 'TRAIN'}")
        return

    sigma, _ = read_frozen_sigma(cfg)
    qc = qc_map(cfg)
    sfx = seed_suffix(seed)
    summary = {"stage": "one_per_spheroid", "seed": seed, "epochs": args.epochs,
               "left_out": sorted(leave_out), "fits": {}}
    print(f"ONE SECTION PER SPHEROID | seed {seed} | {dev} | epochs {args.epochs}")
    for role in ("actin", "nuclei"):
        full, records = training_records(cfg, role, leave_out)
        net, meta, ref, skipped = get_model(cfg, role, records, hp, dev, not args.no_save, args.force)
        summary["fits"][role] = {"n_train": len(records), "train_ids": meta["train_ids"],
                                 "init_hash": meta["init_hash"], "rng_start_hash": meta["rng_start_hash"],
                                 "all30_init_hash": ref["init_hash"],
                                 "all30_rng_start_hash": ref["rng_start_hash"], "cohorts": {}}
        print(f"  {role:6} {len(records)} hMSC sections, {'loaded' if skipped else 'trained'}; "
              f"init {meta['init_hash']} rng {meta['rng_start_hash']} (all-30 {ref['init_hash']} "
              f"{ref['rng_start_hash']})")
        for ck in COHORTS:
            rows = score(cfg, net, role, ck, sigma, qc, dev)
            LE.write_csv(cfg.outputs / f"one_per_spheroid_{ck}_{role}_per_spheroid{sfx}.csv", COLS, rows)
            r = np.array([x["resid_full"] for x in rows], float)
            lr = np.array([x["logcal_full"] for x in rows], float)
            above = sum(1 for x in rows if x["cc_full"] > x["cc_truth"])
            summary["fits"][role]["cohorts"][ck] = {
                "n": len(rows), "resid_median": round(float(np.nanmedian(r)), 5),
                "placement_error": round(float(np.exp(np.nanmedian(lr))), 4), "n_above_truth": above}
            print(f"      {ck:6} n={len(rows):2}  residual concordance {np.nanmedian(r):+.3f}  "
                  f"placement {np.exp(np.nanmedian(lr)):.2f}  above truth {above}/{len(rows)}")
    (cfg.outputs / f"one_per_spheroid_summary{sfx}.json").write_text(json.dumps(summary, indent=2))
    print(f"\n  outputs: one_per_spheroid_{{mc3t3,atdc5}}_{{actin,nuclei}}_per_spheroid{sfx}.csv")


if __name__ == "__main__":
    main()
