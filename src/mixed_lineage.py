#!/usr/bin/env python3
r"""
mixed_lineage.py - trains and scores the mixed training sets MX0 to MX4 (`ARMS` keys `A0` to `A4`), the hMSC
training sections with or without a second cell type, for both targets at one initialisation per run.

Each model is scored on the cell type it did not train on and on hMSC, beside the training average of its
own training set. The hMSC sections held out of MX3 and MX4 are whole spheroids drawn by imaging day with
SUBSAMPLE_SEED, not --seed; the run stops if a section has no spheroid_group. MX0 is compared with the saved
hmsc_{role}_final_all_seed{seed} model in the summary. Needs a `cohorts` block in config.yaml.
Writes mixed_{arm}_{role}_per_spheroid.csv, mixed_summary.json and cfg.runs/mixed_{arm}_{role}_seed{n}/.
Run:  python src/mixed_lineage.py --plan
      python src/mixed_lineage.py                       # MX0 to MX4, both targets, seed 0
      python src/mixed_lineage.py --seed 1
      python src/mixed_lineage.py --arms A0 --role actin --epochs 2 --no-save
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
from itertools import combinations
from types import SimpleNamespace

import numpy as np
import torch

from dataset import cohort_records, load_config, manifest, seed_suffix
from measures import load_input, cortex_core_ratio
from measures import read_frozen_sigma
from model import UNet
import ladder_common as LC
import ladder_eval as LE
from ladder_train_common import train_rung
import ladder_train_common as LTC
from source_prior_baseline import build_prior, apply_prior

SUBSAMPLE_SEED = 20260901        # independent of --seed, so the draw is the same at every initialisation
HELD_OUT = {"A3": 7, "A4": 11}
COMMITTED_A0 = "hmsc_{role}_final_all_seed{seed}"

ARMS = {
    "A0": {"hmsc": None, "add": None,     "test": ["mc3t3", "atdc5"]},
    "A1": {"hmsc": None, "add": "atdc5",  "test": ["mc3t3"]},
    "A2": {"hmsc": None, "add": "mc3t3",  "test": ["atdc5"]},
    "A3": {"hmsc": 23,   "add": "atdc5",  "test": ["mc3t3"]},
    "A4": {"hmsc": 19,   "add": "mc3t3",  "test": ["atdc5"]},
}


def allocate(counts, target):
    """Splits `target` across imaging days by largest remainder, at least one each, ties to the earlier day."""
    dates = sorted(counts)
    total = sum(counts.values())
    exact = {d: counts[d] * target / total for d in dates}
    base = {d: max(1, int(exact[d])) for d in dates}
    while sum(base.values()) > target:
        d = max((d for d in dates if base[d] > 1), key=lambda d: base[d] - exact[d])
        base[d] -= 1
    order = sorted(dates, key=lambda d: (-(exact[d] - int(exact[d])), d))
    i = 0
    while sum(base.values()) < target:
        d = order[i % len(dates)]
        if base[d] < counts[d]:
            base[d] += 1
        i += 1
    return base


def spheroid_groups(cfg):
    """Section id to the spheroid it came from, from the manifest's spheroid_group column."""
    df = manifest(cfg.manifest)
    return {str(i).strip(): str(g).strip() for i, g in zip(df["spheroid_id"], df["spheroid_group"])
            if isinstance(g, str) and g.strip()}


def subsample(records, target, groups):
    """Keeps `target` sections, whole spheroids per imaging day; returns (kept, held_out, quota, draw)."""
    missing = sorted(r["id"] for r in records if r["id"] not in groups)
    if missing:
        raise SystemExit(f"sections without a spheroid_group in the manifest: {missing}")
    by_date = {}
    for r in records:
        by_date.setdefault(r["date"], []).append(r)
    counts = {d: len(v) for d, v in by_date.items()}
    quota = allocate(counts, target)
    rng = np.random.default_rng(SUBSAMPLE_SEED)
    keep, draw = set(), {}
    for d in sorted(by_date):
        sph = {}
        for r in by_date[d]:
            sph.setdefault(groups[r["id"]], []).append(r["id"])
        names = sorted(sph)
        options = [c for k in range(len(names) + 1) for c in combinations(names, k)
                   if sum(len(sph[g]) for g in c) == quota[d]]
        if not options:
            raise SystemExit(f"{d}: no set of whole spheroids holds exactly {quota[d]} sections")
        chosen = options[int(rng.integers(len(options)))]
        keep.update(i for g in chosen for i in sph[g])
        draw[d] = {"quota": quota[d], "options": len(options),
                   "kept": sorted(i for g in chosen for i in sph[g]),
                   "removed": sorted(i for g in names if g not in chosen for i in sph[g]),
                   "kept_groups": list(chosen),
                   "removed_groups": [g for g in names if g not in chosen]}
    kept = [r for r in records if r["id"] in keep]
    held = [r for r in records if r["id"] not in keep]
    both = {groups[r["id"]] for r in kept} & {groups[r["id"]] for r in held}
    assert not both, f"spheroid groups on both sides of the draw: {sorted(both)}"
    assert all(draw[d]["kept"] for d in draw), "a date with no section kept"
    assert all(len(draw[d]["kept"]) == quota[d] for d in draw)
    return kept, held, quota, draw


def build_pool(cfg, arm, role):
    """Training records, the hMSC subset of them, held-out hMSC, and the composition record."""
    spec = ARMS[arm]
    hmsc = cohort_records(cfg, "hmsc", role)
    held = []
    quota = draw = None
    if spec["hmsc"] is not None:
        hmsc, held, quota, draw = subsample(hmsc, spec["hmsc"], spheroid_groups(cfg))
        assert (len(hmsc), len(held)) == (spec["hmsc"], HELD_OUT[arm]), (arm, len(hmsc), len(held))
    add = cohort_records(cfg, spec["add"], role) if spec["add"] else []
    comp = {"n_hmsc": len(hmsc), "n_added": len(add), "added_cohort": spec["add"],
            "n_train": len(hmsc) + len(add), "n_heldout_hmsc": len(held),
            "date_quota": quota, "draw_by_date": draw,
            "train_ids": [r["id"] for r in hmsc + add],
            "heldout_hmsc_ids": [r["id"] for r in held]}
    return hmsc + add, hmsc, held, comp


def _ck(cfg, arm, role, seed):
    return cfg.runs / f"mixed_{arm}_{role}_seed{seed}"


def get_model(cfg, arm, role, records, hp, dev, save, force):
    d = _ck(cfg, arm, role, hp.seed)
    if LTC.done(d) and not force:
        net = UNet(base=hp.base)
        net.load_state_dict(torch.load(d / "model.pt", map_location=dev))
        return net.to(dev).eval(), True
    qtr = {r["id"]: LC.frozen_quantities(cfg, r["id"], LC.SIZE) for r in records}
    net, ih, rs = train_rung(cfg, "full", records, qtr, hp, dev, target_role=role)
    if save:
        d.mkdir(parents=True, exist_ok=True)
        torch.save(net.state_dict(), d / "model.pt")
        (d / "run_metadata.json").write_text(json.dumps({
            "stage": "mixed_lineage", "arm": arm, "target_role": role, "seed": hp.seed,
            "n_train": len(records), "train_ids": [r["id"] for r in records],
            "hyperparams": {"size": LC.SIZE, "epochs": hp.epochs, "batch": hp.batch,
                            "lr": hp.lr, "base": hp.base, "seed": hp.seed},
            "init_hash": ih, "rng_start_hash": rs}, indent=2))
    return net, False


def score(cfg, net, profile, records, role, group, sigma, dev):
    rows = []
    for rec in records:
        sid = rec["id"]
        q = LC.frozen_quantities(cfg, sid, LC.SIZE)
        truth = load_input(cfg.canon / sid / f"{sid}_{role}.tif",
                           rec["target_channel"], LC.SIZE)[0].numpy().astype(np.float64)
        s = LE.score_rung(net, LC.build_rung("full", q), q, q["voi"], truth, role,
                          sigma=sigma, dev=dev)
        prior = apply_prior(profile, q)
        cc_t = float(cortex_core_ratio(q["S"], q["M"], truth))
        cc_p = float(cortex_core_ratio(q["S"], q["M"], prior))
        sh_t, co_t, _ = LE.shell_core_parts(q["S"], q["M"], truth)
        sh_m, co_m, _ = LE.shell_core_parts(q["S"], q["M"], s["pred"])
        rows.append({"group": group, "id": sid,
                     "cc_truth": round(cc_t, 4), "cc_model": round(s["shell_core"], 4),
                     "cc_prior": round(cc_p, 4),
                     "logr_model_truth": round(LE.logcal(s["shell_core"], cc_t), 5),
                     "logr_prior_truth": round(LE.logcal(cc_p, cc_t), 5),
                     "resid": round(s["local"], 5), "voi_p": round(s["voi_p"], 5),
                     "voi_ssim": round(s["voi_ssim"], 4), "voi_nrmse": round(s["voi_nrmse"], 4),
                     "shell_truth": round(sh_t, 5), "core_truth": round(co_t, 5),
                     "shell_model": round(sh_m, 5), "core_model": round(co_m, 5)})
    return rows


def _med(rows, key, group=None):
    v = [r[key] for r in rows if (group is None or r["group"] == group)]
    v = np.array([x for x in v if np.isfinite(x)], float)
    return round(float(np.median(v)), 5) if v.size else float("nan")


def gate_a0(cfg, rows, role, dev, sigma, seed):
    """Worst difference in shell-to-core ratio from the reference all-hMSC model, and where. MX0 trains
    on the same sections at the same initialisation, so the two should agree."""
    d = cfg.runs / COMMITTED_A0.format(role=role, seed=seed)
    if not (d / "model.pt").exists():
        return None, "committed all-30 model not present"
    net = UNet(base=32)
    net.load_state_dict(torch.load(d / "model.pt", map_location=dev))
    net.to(dev).eval()
    worst, where = 0.0, ""
    for ck in ("mc3t3", "atdc5"):
        for rec in cohort_records(cfg, ck, role):
            sid = rec["id"]
            ref = [r for r in rows if r["id"] == sid]
            if not ref:
                continue
            q = LC.frozen_quantities(cfg, sid, LC.SIZE)
            truth = load_input(cfg.canon / sid / f"{sid}_{role}.tif",
                               rec["target_channel"], LC.SIZE)[0].numpy().astype(np.float64)
            s = LE.score_rung(net, LC.build_rung("full", q), q, q["voi"], truth, role,
                              sigma=sigma, dev=dev)
            dd = abs(round(s["shell_core"], 4) - ref[0]["cc_model"])
            if dd > worst:
                worst, where = dd, f"{sid} {s['shell_core']:.4f} vs {ref[0]['cc_model']:.4f}"
    return worst, where


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="*", default=list(ARMS))
    ap.add_argument("--role", choices=["actin", "nuclei", "both"], default="both")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    seed = cfg.seed if args.seed is None else args.seed
    roles = ("actin", "nuclei") if args.role == "both" else (args.role,)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    if args.plan:
        print("PLAN - nothing is trained.\n")
        n = 0
        for arm in args.arms:
            for role in roles:
                d = LTC.done(_ck(cfg, arm, role, seed))
                n += 0 if (d and not args.force) else 1
                print(f"  {arm} {role:6} seed {seed}: {'skip' if d and not args.force else 'TRAIN'}")
        print(f"\n  {n} fit(s) would run.")
        return

    sigma, _ = read_frozen_sigma(cfg)
    hp = SimpleNamespace(epochs=args.epochs, batch=16, lr=1e-3, base=32, seed=seed)
    sfx = seed_suffix(seed)
    summary = {"stage": "mixed_lineage", "seed": seed, "epochs": args.epochs,
               "subsample_seed": SUBSAMPLE_SEED, "arms": {}}

    print(f"MIXED-LINEAGE ARMS | seed {seed} | {dev} | epochs {args.epochs}")
    print("  predicted prior is computed from training truths before the model is read\n")

    for role in roles:
        for arm in args.arms:
            records, hmsc_in, held, comp = build_pool(cfg, arm, role)
            profile = build_prior(cfg, records, role)
            net, skipped = get_model(cfg, arm, role, records, hp, dev,
                                     not args.no_save, args.force)

            rows = []
            for ck in ARMS[arm]["test"]:
                rows += score(cfg, net, profile, cohort_records(cfg, ck, role), role,
                              f"test_{ck}", sigma, dev)
            rows += score(cfg, net, profile, hmsc_in, role, "train_hmsc", sigma, dev)
            if held:
                rows += score(cfg, net, profile, held, role, "heldout_hmsc", sigma, dev)
            LE.write_csv(cfg.outputs / f"mixed_{arm}_{role}_per_spheroid{sfx}.csv",
                         list(rows[0]), rows)

            key = f"{arm}_{role}"
            summary["arms"][key] = {
                **comp,
                "groups": {g: {"n": sum(1 for r in rows if r["group"] == g),
                               "cc_truth": _med(rows, "cc_truth", g),
                               "cc_model": _med(rows, "cc_model", g),
                               "cc_prior": _med(rows, "cc_prior", g),
                               "logr_model_truth": _med(rows, "logr_model_truth", g),
                               "logr_prior_truth": _med(rows, "logr_prior_truth", g),
                               "resid": _med(rows, "resid", g)}
                           for g in sorted({r["group"] for r in rows})}}

            print(f"  {arm} {role:6} n_train={comp['n_train']:2} "
                  f"({comp['n_hmsc']} hMSC + {comp['n_added']} {comp['added_cohort'] or '-'}) "
                  f"{'skip' if skipped else 'trained'}")
            for g, m in summary["arms"][key]["groups"].items():
                print(f"      {g:14} n={m['n']:2}  truth {m['cc_truth']:6.2f}  "
                      f"model {m['cc_model']:6.2f}  prior {m['cc_prior']:6.2f}  "
                      f"resid {m['resid']:+.3f}")

            if arm == "A0":
                worst, where = gate_a0(cfg, rows, role, dev, sigma, seed)
                if worst is None:
                    summary["arms"][key]["gate_vs_committed_all30"] = f"not run: {where}"
                    print(f"      GATE vs committed all-30: NOT RUN - {where}")
                else:
                    summary["arms"][key]["gate_vs_committed_all30"] = worst
                    print(f"      GATE vs committed all-30: "
                          f"{'EXACT' if worst == 0 else f'DIFFERS {worst:.2e} ({where})'}")

    (cfg.outputs / f"mixed_summary{sfx}.json").write_text(json.dumps(summary, indent=2))
    print(f"\n  outputs: mixed_{{arm}}_{{role}}_per_spheroid{sfx}.csv / mixed_summary{sfx}.json")
    print("  read the SHIFT in cc_model between arms against the SHIFT in cc_prior, not the levels")


if __name__ == "__main__":
    main()
