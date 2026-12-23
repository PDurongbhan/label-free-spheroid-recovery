#!/usr/bin/env python3
r"""
dilated_arm.py - trains and scores the compact networks of the receptive-field series, one per maximum
dilation, with one imaging day held out per fold and on MC3T3-E1 and ATDC5, by train_rung as the U-Net is.
Steps 1 and 5 by default (--rungs). A maximum dilation passes its check if, in every fold, the median Step 5
residual correlation is positive and above Step 1's; its transfer rows are marked admissible by that check,
or null under --no-folds. A fit is done only once model.pt and run_metadata.json both exist. A run replaces
its own dilations' rows of dilated_{ladder,transfer}_*_per_spheroid.csv, but rewrites dilated_summary.json
from those dilations alone. Checkpoints: cfg.runs/dilated_d{D}_c{C}_{role}_{tag}_seed{seed}/.
Run:  python src/dilated_arm.py --plan
      python src/dilated_arm.py --only 2020-06-25 --role actin --dilations 1 --epochs 2 --no-save  # short trial run
      python src/dilated_arm.py --only 2020-06-25 --role actin                # first fold, all dilations
      python src/dilated_arm.py                                               # everything, resumable
      python src/dilated_arm.py --seed 1 --no-folds             # no folds: all-hMSC networks on MC3T3-E1 and ATDC5, seed 1
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
from types import SimpleNamespace

import numpy as np
import torch

from dataset import build_loo_splits, build_hmsc_loo_splits, load_config, qc_map, seed_suffix
from measures import load_input, cortex_core_ratio
from measures import read_frozen_sigma
import ladder_common as LC
import ladder_eval as LE
from ladder_train_common import train_rung
import ladder_train_common as LTC
from dilated_stack import (DilatedStack, build_dilated, param_count, schedule,
                           DILATIONS, CHANNELS, BLOCKS)

NO_HOLDOUT = "1900-01-01"
FOLDS = ["2020-06-20", "2020-06-23", "2020-06-25", "2020-06-27", "2020-06-30", "2020-07-02"]
DEV = "2020-06-23"
ALL_RUNGS = (("r1", "geometry_only"), ("r2", "geometry_context"), ("r3", "radial_context"),
             ("r4", "outershell_context"), ("r5", "full"))
RUNG_TAGS = (("r1", "geometry_only"), ("r5", "full"))
COHORTS = {
    "mc3t3": {"cell_type": "MC3T3-E1", "exclude": {"MC018", "MC029", "MC032", "MC033"}},
    "atdc5": {"cell_type": "ATDC5",    "exclude": set()},
}
FAMILY = ["resid", "voi_p", "voi_ssim", "voi_mae", "voi_nrmse"]
LOWER_IS_BETTER = {"voi_mae", "voi_nrmse"}
ROUND = {"resid": 5, "voi_p": 5, "fp": 5, "cc": 4, "voi_ssim": 4, "voi_mae": 4, "voi_nrmse": 4,
         "shell": 5, "core": 5, "logcal": 5}


def _rf(D):
    return 1 + 2 * 1 + 2 * sum(schedule(D, BLOCKS))


def _ck(cfg, D, role, tag, seed):
    return cfg.runs / f"dilated_d{D}_c{CHANNELS}_{role}_{tag}_seed{seed}"


def _load_ckpt(d, D, dev):
    net = DilatedStack(max_dilation=D)
    net.load_state_dict(torch.load(d / "model.pt", map_location=dev))
    return net.to(dev).eval()


def score_pred(net, q, truth, role, arm, rung, sigma, dev, cc_t):
    s = LE.score_rung(net, LC.build_rung(rung, q), q, LE.score_mask(q, role, arm), truth, role,
                      sigma=sigma, dev=dev)
    sh, co, _ = LE.shell_core_parts(q["S"], q["M"], s["pred"])
    v = {"resid": s["local"], "voi_p": s["voi_p"], "fp": s["footprint"], "cc": s["shell_core"],
         "voi_ssim": s["voi_ssim"], "voi_mae": s["voi_mae"], "voi_nrmse": s["voi_nrmse"],
         "shell": sh, "core": co, "logcal": LE.logcal(s["shell_core"], cc_t)}
    return {k: round(x, ROUND[k]) for k, x in v.items()}


def get_model(cfg, D, role, tag, rung, records, hp, dev, save, force):
    d = _ck(cfg, D, role, tag, hp.seed)
    if LTC.done(d) and not force:
        return _load_ckpt(d, D, dev), None, True
    qtr = {r["id"]: LC.frozen_quantities(cfg, r["id"], LC.SIZE) for r in records}
    net, ih, rs = train_rung(cfg, rung, records, qtr, hp, dev, target_role=role,
                             model_fn=build_dilated(D))
    if save:
        d.mkdir(parents=True, exist_ok=True)
        torch.save(net.state_dict(), d / "model.pt")
        (d / "run_metadata.json").write_text(json.dumps({
            "stage": "dilated_arm", "arch": "DilatedStack", "max_dilation": D,
            "dilations": schedule(D, BLOCKS), "receptive_field_px": _rf(D),
            "channels": CHANNELS, "blocks": BLOCKS, "params": param_count(net),
            "target_role": role, "rung": rung, "tag": tag, "n_train": len(records),
            "train_ids": [r["id"] for r in records],
            "hyperparams": {"size": LC.SIZE, "epochs": hp.epochs, "batch": hp.batch,
                            "lr": hp.lr, "seed": hp.seed},
            "init_hash": ih, "rng_start_hash": rs}, indent=2))
    return net, (ih, rs), False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=str, default=None)
    ap.add_argument("--role", choices=["actin", "nuclei", "both"], default="both")
    ap.add_argument("--dilations", type=str, default=None, help="e.g. 1 or 1,16")
    ap.add_argument("--rungs", type=str, default=None, help="default r1,r5; use r1,r2,r3,r4,r5 for the ladder")
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--seed", type=int, default=None, help="default: the configured seed")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--no-folds", action="store_true",
                    help="skip the fold ladder and its gate; the all-30 transfer half only")
    args = ap.parse_args()

    folds = [] if args.no_folds else ([args.only] if args.only else FOLDS)
    roles = ("actin", "nuclei") if args.role == "both" else (args.role,)
    dils = [int(x) for x in args.dilations.split(",")] if args.dilations else list(DILATIONS)
    global RUNG_TAGS
    if args.rungs:
        want = {t.strip() for t in args.rungs.split(",")}
        RUNG_TAGS = tuple(rt for rt in ALL_RUNGS if rt[0] in want)
        if not RUNG_TAGS:
            raise SystemExit(f"--rungs {args.rungs} matched nothing; valid tags are r1..r5")
    tags = [t for t, _ in RUNG_TAGS]
    endpoints = {"r1", "r5"} <= set(tags)
    if args.no_folds and not endpoints:
        raise SystemExit("--no-folds leaves only the transfer half, which needs both r1 and r5")

    cfg = load_config()
    seed = cfg.seed if args.seed is None else args.seed
    sfx = seed_suffix(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    if args.plan:
        print("PLAN - nothing is trained.\n")
        todo = 0
        for D in dils:
            for role in roles:
                for date in folds:
                    marks = []
                    for tag, _ in RUNG_TAGS:
                        dn = LTC.done(_ck(cfg, D, role, f"{date}_{tag}", seed))
                        marks.append(f"{tag}:{'skip' if dn and not args.force else 'TRAIN'}")
                        todo += 0 if (dn and not args.force) else 1
                    print(f"  d{D:<3} RF{_rf(D):>4}px {role:6} {date}  " + "  ".join(marks))
                if endpoints:
                    for tag in ("r1", "r5"):
                        dn = LTC.done(_ck(cfg, D, role, f"all30_{tag}", seed))
                        todo += 0 if (dn and not args.force) else 1
                        print(f"  d{D:<3} RF{_rf(D):>4}px {role:6} all30 {tag}: "
                              f"{'skip' if dn and not args.force else 'TRAIN'}")
        print(f"\n  {todo} fit(s) would run. Re-running later is always correct; completed fits skip.")
        return

    sigma, _ = read_frozen_sigma(cfg)
    qc = qc_map(cfg)
    hp = SimpleNamespace(epochs=args.epochs, batch=16, lr=1e-3, base=32, seed=seed)
    summary = {"stage": "dilated_arm", "question": "does the radial prior grow with receptive field?",
               "channels": CHANNELS, "blocks": BLOCKS, "params_per_model": None,
               "recipe": "OURS unchanged: L1, Adam lr 1e-3, 400 epochs, batch 16, seed 0, size 512",
               "series": {str(D): {"dilations": schedule(D, BLOCKS), "receptive_field_px": _rf(D)}
                          for D in dils},
               "gate": {}, "ladder": {}, "transfer": {}}

    print("DILATED RECEPTIVE-FIELD SERIES - everything fixed except how far the model can see")
    print(f"  channels {CHANNELS}, blocks {BLOCKS}, NO downsampling | our recipe unchanged | {dev}")
    print(f"  dilations {dils} -> receptive fields {[_rf(D) for D in dils]} px")
    print(f"  rungs {tags} | folds {len(folds)} | roles {list(roles)}")
    print("  reference: U-Net cc_full 6.95 (MC3T3) / 11.17 (ATDC5); ridge 1.72 / 1.87; truth 0.88 / 2.73\n")

    for D in dils:
        for role in roles:
            rows = []
            for date in folds:
                tr, va = build_hmsc_loo_splits(cfg.manifest, holdout_date=date, target_role=role)
                models = {}
                for tag, rung in RUNG_TAGS:
                    net, h, skipped = get_model(cfg, D, role, f"{date}_{tag}", rung, tr, hp, dev,
                                                not args.no_save, args.force)
                    models[tag] = net
                    summary["params_per_model"] = param_count(net)
                    print(f"  d{D:<3} {role:6} {date} {tag} {'skip' if skipped else 'trained'}")
                for rec in va:
                    q, truth, ts = LE.truth_stats(cfg, rec, role)
                    row = {"max_dilation": D, "receptive_field_px": _rf(D), "fold": date,
                           "status": "development" if date == DEV else "validation",
                           "id": rec["id"], "train_n": len(tr), **ts}
                    for tag, rung in RUNG_TAGS:
                        m = score_pred(models[tag], q, truth, role, "ladder", rung, sigma, dev,
                                       ts["cc_truth"])
                        row.update({f"{k}_{tag}": v for k, v in m.items()})
                    rows.append(row)

            key = f"d{D}_{role}"
            lv = {}
            if rows:
                lv = {t: round(float(np.median([r[f"resid_{t}"] for r in rows])), 5) for t in tags}
                summary["ladder"][key] = {"receptive_field_px": _rf(D), "levels": lv}
                path = cfg.outputs / f"dilated_ladder_{role}_per_spheroid{sfx}.csv"
                prev = []
                if path.exists():
                    import pandas as pd
                    prev = [r for r in pd.read_csv(path).to_dict("records")
                            if int(r["max_dilation"]) != D]
                out = prev + rows
                LE.write_csv(path, list(out[0]), out)

            if not endpoints:
                print(f"\n  === d{D} {role.upper()}: partial rungs {tags}, no gate or transfer ===")
                print("      levels: " + "  ".join(f"{t} {v:+.3f}" for t, v in lv.items()) + "\n")
                continue

            per_fold = {}
            for date in folds:
                sub = [r for r in rows if r["fold"] == date]
                r1 = float(np.median([r["resid_r1"] for r in sub]))
                r5 = float(np.median([r["resid_r5"] for r in sub]))
                per_fold[date] = {"r1": round(r1, 5), "r5": round(r5, 5),
                                  "positive": bool(r5 > 0), "beats_geometry": bool(r5 > r1)}
            npos = sum(v["positive"] for v in per_fold.values())
            nbeat = sum(v["beats_geometry"] for v in per_fold.values())
            passed = ((npos == len(folds)) and (nbeat == len(folds))) if folds else None
            summary["gate"][key] = ({"receptive_field_px": _rf(D), "per_fold": per_fold,
                                     "r5_positive": f"{npos}/{len(folds)}",
                                     "r5_beats_r1": f"{nbeat}/{len(folds)}", "passed": passed}
                                    if folds else
                                    {"receptive_field_px": _rf(D), "passed": None,
                                     "note": "not run: --no-folds, the fold ladder was not trained "
                                             "at this seed"})
            if not folds:
                print(f"\n  === d{D} (RF {_rf(D)} px) {role.upper()} GATE: NOT RUN (--no-folds) ===")
            else:
                print(f"\n  === d{D} (RF {_rf(D)} px) {role.upper()} GATE: "
                      f"{'PASS' if passed else 'FAIL'} ===")
                print(f"      r5 positive {npos}/{len(folds)}, r5 beats r1 {nbeat}/{len(folds)}")
                print(f"      levels: " + "  ".join(f"{t} {v:+.3f}" for t, v in lv.items()))
                if not passed:
                    print("      This dilation DROPS OUT of the series. It is not a licence to tune.")

            src, _ = build_loo_splits(cfg.manifest, cell_type="hMSC",
                                      holdout_date=NO_HOLDOUT, target_role=role)
            n_full, _, _ = get_model(cfg, D, role, "all30_r5", "full", src, hp, dev,
                                     not args.no_save, args.force)
            n_geom, _, _ = get_model(cfg, D, role, "all30_r1", "geometry_only", src, hp, dev,
                                     not args.no_save, args.force)
            summary["params_per_model"] = param_count(n_geom)
            for ck, c in COHORTS.items():
                recs, _ = build_loo_splits(cfg.manifest, cell_type=c["cell_type"],
                                           holdout_date=NO_HOLDOUT, target_role=role)
                recs = [r for r in recs if r["id"] not in c["exclude"]]
                rr = []
                for rec in recs:
                    q, truth, ts = LE.truth_stats(cfg, rec, role)
                    f = score_pred(n_full, q, truth, role, "transfer", "full", sigma, dev, ts["cc_truth"])
                    g = score_pred(n_geom, q, truth, role, "transfer", "geometry_only", sigma, dev,
                                   ts["cc_truth"])
                    row = {"max_dilation": D, "receptive_field_px": _rf(D), "id": rec["id"],
                           "qc": qc.get(rec["id"], "?"), **ts}
                    row.update({f"{k}_full": v for k, v in f.items()})
                    row.update({f"{k}_geom": v for k, v in g.items()})
                    for m in FAMILY:
                        row[f"{m}_delta"] = round(LE.improvement(f[m], g[m], m, LOWER_IS_BETTER), 5)
                    rr.append(row)
                tkey = f"{ck}_{role}_d{D}"
                p2 = cfg.outputs / f"dilated_transfer_{ck}_{role}_per_spheroid{sfx}.csv"
                prev2 = []
                if p2.exists():
                    import pandas as pd
                    prev2 = [r for r in pd.read_csv(p2).to_dict("records")
                             if int(r["max_dilation"]) != D]
                out2 = prev2 + rr
                LE.write_csv(p2, list(out2[0]), out2)
                summary["transfer"][tkey] = {
                    "receptive_field_px": _rf(D), "admissible": passed, "n": len(rr),
                    "cc_truth": round(float(np.median([r["cc_truth"] for r in rr])), 4),
                    "cc_full": round(float(np.median([r["cc_full"] for r in rr])), 4),
                    "cc_geom": round(float(np.median([r["cc_geom"] for r in rr])), 4),
                    "resid_delta": LE.agg(rr, "resid_delta")}
                t = summary["transfer"][tkey]
                print(f"      TRANSFER {ck.upper():6} n={t['n']:2}  cc truth/full/geom "
                      f"{t['cc_truth']:.2f}/{t['cc_full']:.2f}/{t['cc_geom']:.2f}"
                      f"{'   [GATE NOT RUN]' if passed is None else ('' if passed else '   [INADMISSIBLE]')}")
            print()

    (cfg.outputs / f"dilated_summary{sfx}.json").write_text(json.dumps(summary, indent=2))
    if summary["transfer"]:
        print("  === THE SERIES: cc_full against receptive field ===")
        for ck in ("mc3t3", "atdc5"):
            for role in roles:
                pts = [(v["receptive_field_px"], v["cc_full"], v["admissible"])
                       for k, v in summary["transfer"].items() if k.startswith(f"{ck}_{role}_")]
                if pts:
                    pts.sort()
                    print(f"    {ck} {role:6}  " + "  ".join(
                        f"RF{p}px {c:.2f}"
                        f"{'?' if adm is None else ('' if adm else '*')}" for p, c, adm in pts))
        print("    * = gate failed, not admissible. ? = gate not run at this seed, so admissibility")
        print("    is unknown rather than refused. Reference: U-Net 6.95/11.17, ridge 1.72/1.87.")
    print(f"\n  outputs: dilated_ladder_*, dilated_transfer_*, dilated_summary{sfx}.json")


if __name__ == "__main__":
    main()
