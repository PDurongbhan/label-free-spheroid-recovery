#!/usr/bin/env python3
r"""
actin_crossdate.py - actin cross-validation with one imaging day held out, at size 512: for each fold the
full-brightfield model of actin_recover.py and the outline-only model of measures.py.

A fold without both runs under runs_dir is run by subprocess; a run counts only if its run_metadata.json
records size 512. actin_retention.py --all is run once if retention_full_core.csv is absent. Each fold is
read from the outline-only run's {run}_metrics.csv and {run}_diagnostics.csv, and four checks of the
full-brightfield model against the outline-only model are printed as PASS or FAIL over the folds other than
the development fold. Writes crossdate_per_spheroid.csv and crossdate_fold_summary.csv.

Run:
    python src/actin_crossdate.py         # run all folds (resumable), actin_retention.py --all, aggregate
    python src/actin_crossdate.py --aggregate   # re-aggregate existing runs only (no training)
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import csv
import json
import subprocess
import sys

import numpy as np

from dataset import load_config, image_hw, seed_suffix
import masks

FOLDS = ["2020-06-20", "2020-06-23", "2020-06-25", "2020-06-27", "2020-06-30", "2020-07-02"]
DEV = "2020-06-23"
SIZE = 512


def existing_run(cfg, prefix, date, seed, size=SIZE):
    """Latest run dir for prefix+date+seed whose metadata records this size, else None."""
    for d in sorted(cfg.runs.glob(f"{prefix}holdout{date}_seed{seed}_*"), reverse=True):
        meta = d / "run_metadata.json"
        if meta.exists():
            try:
                if json.loads(meta.read_text()).get("hyperparams", {}).get("size") == size:
                    return d
            except Exception:
                pass
    return None


def run_all_folds(cfg, seed):
    for date in FOLDS:
        tag = "DEVELOPMENT" if date == DEV else "validation"
        if existing_run(cfg, "hmsc_actin_", date, seed) is None:
            print(f"\n[{date} | {tag}] brightfield arm ...", flush=True)
            subprocess.run([sys.executable, "src/actin_recover.py", "--size", str(SIZE), "--holdout", date,
                        "--seed", str(seed)], check=True)
        else:
            print(f"[{date} | {tag}] brightfield arm present, skip", flush=True)
        if existing_run(cfg, "silhouette_", date, seed) is None:
            print(f"[{date} | {tag}] silhouette arm + scoring ...", flush=True)
            subprocess.run([sys.executable, "src/measures.py", "--size", str(SIZE), "--holdout", date,
                        "--seed", str(seed)], check=True)
        else:
            print(f"[{date} | {tag}] silhouette arm present, skip", flush=True)
    if not (cfg.outputs / "retention_full_core.csv").exists():
        print("\n[retention] full hMSC core ...", flush=True)
        subprocess.run([sys.executable, "src/actin_retention.py", "--all"], check=True)
    else:
        print("[retention] full-core retention present, skip", flush=True)


def read_fold(cfg, date, seed):
    sil = existing_run(cfg, "silhouette_", date, seed)
    if sil is None:
        raise SystemExit(f"no 512 silhouette run for {date}; run without --aggregate first")
    run = sil.name
    meta = json.loads((sil / "run_metadata.json").read_text())
    train_n = len(meta.get("train_ids", []))

    M = {}
    with open(cfg.outputs / f"{run}_metrics.csv") as f:
        for r in csv.DictReader(f):
            M.setdefault(r["id"], {})[(r["mask"], r["entity"])] = {k: float(r[k]) for k in ("pearson", "ssim", "mae", "nrmse")}
    D = {}
    with open(cfg.outputs / f"{run}_diagnostics.csv") as f:
        for r in csv.DictReader(f):
            D[r["id"]] = {k: float(r[k]) for k in ("cc_truth", "cc_bf", "cc_silhouette", "residcorr_bf", "residcorr_silhouette")}

    rows = []
    for sid in M:
        native = int(image_hw(cfg.canon / sid / f"{sid}_brightfield.tif")[0])
        m, d = M[sid], D[sid]
        row = {"fold": date, "status": "development" if date == DEV else "validation",
               "id": sid, "native": native, "train_n": train_n,
               "bf_voi_p": m[("voi", "bf_model")]["pearson"], "sil_voi_p": m[("voi", "silhouette")]["pearson"],
               "bf_otsu_p": m[("otsu", "bf_model")]["pearson"], "sil_otsu_p": m[("otsu", "silhouette")]["pearson"],
               "otsu_delta": m[("otsu", "bf_model")]["pearson"] - m[("otsu", "silhouette")]["pearson"],
               "resid_bf": d["residcorr_bf"], "resid_sil": d["residcorr_silhouette"],
               "resid_delta": d["residcorr_bf"] - d["residcorr_silhouette"],
               "cc_truth": d["cc_truth"], "cc_bf": d["cc_bf"], "cc_sil": d["cc_silhouette"]}
        for mask in ("voi", "otsu"):
            for ent in ("bf_model", "silhouette"):
                for k in ("ssim", "mae", "nrmse"):
                    row[f"{ent}_{mask}_{k}"] = m[(mask, ent)][k]
        rows.append(row)
    return rows, train_n


def aggregate(cfg, seed):
    all_rows, fold_summ = [], []
    for date in FOLDS:
        rows, train_n = read_fold(cfg, date, seed)
        all_rows.extend(rows)
        od = np.array([r["otsu_delta"] for r in rows]); rd = np.array([r["resid_delta"] for r in rows])
        natives = sorted(set(r["native"] for r in rows))
        comp = ",".join(f"{n}px:{sum(r['native'] == n for r in rows)}" for n in natives)
        fold_summ.append({
            "fold": date, "status": "development" if date == DEV else "validation",
            "n": len(rows), "train_n": train_n, "native_comp": comp,
            "mean_otsu_delta": float(od.mean()), "median_otsu_delta": float(np.median(od)),
            "mean_resid_delta": float(rd.mean()), "median_resid_delta": float(np.median(rd)),
            "prop_pos_resid": float((rd > 0).mean()), "prop_pos_otsu": float((od > 0).mean()),
            "cc_truth": float(np.mean([r["cc_truth"] for r in rows])),
            "cc_bf": float(np.mean([r["cc_bf"] for r in rows])),
            "cc_sil": float(np.mean([r["cc_sil"] for r in rows])),
            "voi_p_bf": float(np.mean([r["bf_voi_p"] for r in rows])),
        })
    return all_rows, fold_summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aggregate", action="store_true", help="skip training; aggregate existing runs only")
    ap.add_argument("--seed", type=int, default=0,
                    help="which seed's checkpoints to score")
    args = ap.parse_args()
    sfx = seed_suffix(args.seed)
    cfg = load_config()

    print(f"hMSC actin cross-date validation - FROZEN 512/L1/400ep, seed {args.seed}")
    print(f"VOI parameters (constant across all folds, from masks.py): dilate {masks.DILATE}, "
          f"blur {masks.BLUR}, erode {masks.ERODE}; edge pct {masks.EDGE_PCT}. Otsu-on-actin = sensitivity.")
    print(f"folds: {FOLDS}  (development = {DEV})")

    if not args.aggregate:
        run_all_folds(cfg, args.seed)

    all_rows, fold_summ = aggregate(cfg, args.seed)

    print("\n=== FOLD-LEVEL SUMMARY ===")
    print(f"{'fold':11} {'status':11} {'n':>2} {'trn':>3} {'native':<12} "
          f"{'d_resid(md)':>11} {'d_otsu(md)':>10} {'pos_resid':>9} {'cc:t/bf/sil':>14} {'voiP':>5}")
    for f in fold_summ:
        print(f"{f['fold']:11} {f['status']:11} {f['n']:>2} {f['train_n']:>3} {f['native_comp']:<12} "
              f"{f['median_resid_delta']:>+11.3f} {f['median_otsu_delta']:>+10.3f} {f['prop_pos_resid']:>8.0%} "
              f"{f['cc_truth']:.1f}/{f['cc_bf']:.1f}/{f['cc_sil']:.1f}   {f['voi_p_bf']:>5.2f}")

    val = [f for f in fold_summ if f["status"] == "validation"]
    val_rows = [r for r in all_rows if r["status"] == "validation"]
    resid_fold_medians = [f["median_resid_delta"] for f in val]
    median_of_folds = float(np.median(resid_fold_medians))
    folds_pos = sum(f["median_resid_delta"] > 0 for f in val)
    prop_sph_pos = float(np.mean([r["resid_delta"] > 0 for r in val_rows])) if val_rows else float("nan")
    otsu_fold_medians = [f["median_otsu_delta"] for f in val]
    otsu_overall_pos = float(np.median(otsu_fold_medians)) > 0
    n_otsu_neg = sum(f["median_otsu_delta"] < 0 for f in val)
    c1 = median_of_folds > 0
    c2 = folds_pos >= 4
    c3 = prop_sph_pos >= 2 / 3
    c4 = otsu_overall_pos and n_otsu_neg <= 1
    supported = c1 and c2 and c3 and c4

    def mark(b): return "PASS" if b else "FAIL"
    print("\n=== CROSS-DATE READ (5 untouched folds; load-bearing = radial-residual delta) ===")
    print(f"  [1] median fold-level radial-residual delta > 0 : {mark(c1)}  ({median_of_folds:+.3f})")
    print(f"  [2] >=4/5 folds positive radial-residual delta   : {mark(c2)}  ({folds_pos}/5)")
    print(f"  [3] >=2/3 held-out spheroids positive delta      : {mark(c3)}  ({prop_sph_pos:.0%})")
    print(f"  [4] Otsu delta positive overall, no systematic - : {mark(c4)}  "
          f"(median-of-folds {'+' if otsu_overall_pos else '-'}, {n_otsu_neg} negative fold(s))")
    print(f"  ==> 512/L1 cross-date {'SUPPORTED' if supported else 'NOT supported'}.")

    if folds_pos <= 3:
        print(f"\n  FAILURE RULE TRIGGERED: radial-residual delta negative on {5 - folds_pos} untouched folds.")
        print("  STOP. The protocol is frozen: do not change the metric, the resolution or the")
        print("  architecture in response. Diagnose instead whether the failure tracks date, native size,")
        print("  glare, occupancy or sample count; the associations below are printed for that purpose.")

    cc_t = np.mean([f["cc_truth"] for f in val]); cc_b = np.mean([f["cc_bf"] for f in val])
    print(f"\ncortex/core (characterised limitation, not a fail lever): truth {cc_t:.1f} vs bf {cc_b:.1f} "
          f"({'over-concentrated at rim / interior under-filled' if cc_b > cc_t else 'not over-concentrated'}).")

    print("\n=== DIAGNOSTIC ASSOCIATIONS (n=6 folds; associations only, not tuning variables) ===")
    fr = np.array([f["median_resid_delta"] for f in fold_summ])
    for name, vec in (("train_n", np.array([f["train_n"] for f in fold_summ], float)),
                      ("fold_n", np.array([f["n"] for f in fold_summ], float)),
                      ("max_native", np.array([max(int(x.split("px")[0]) for x in f["native_comp"].split(",")) for f in fold_summ], float))):
        if vec.std() > 1e-9 and fr.std() > 1e-9:
            r = float(np.corrcoef(vec, fr)[0, 1])
            print(f"  median radial-residual delta vs {name:11}: r = {r:+.2f}")
        else:
            print(f"  median radial-residual delta vs {name:11}: (no variance)")
    print("  (glare / occupancy associations: read against the mask-batch table if any fold is weak.)")

    long_cols = (["fold", "status", "id", "native", "train_n", "bf_voi_p", "sil_voi_p", "bf_otsu_p",
                  "sil_otsu_p", "otsu_delta", "resid_bf", "resid_sil", "resid_delta", "cc_truth", "cc_bf", "cc_sil"]
                 + [f"{e}_{m}_{k}" for e in ("bf_model", "silhouette") for m in ("voi", "otsu") for k in ("ssim", "mae", "nrmse")])
    with open(cfg.outputs / f"crossdate_per_spheroid{sfx}.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(long_cols)
        for r in all_rows:
            w.writerow([r[c] if not isinstance(r.get(c), float) else f"{r[c]:.4f}" for c in long_cols])
    summ_cols = ["fold", "status", "n", "train_n", "native_comp", "mean_otsu_delta", "median_otsu_delta",
                 "mean_resid_delta", "median_resid_delta", "prop_pos_resid", "prop_pos_otsu",
                 "cc_truth", "cc_bf", "cc_sil", "voi_p_bf"]
    with open(cfg.outputs / f"crossdate_fold_summary{sfx}.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(summ_cols)
        for r in fold_summ:
            w.writerow([r[c] if not isinstance(r.get(c), float) else f"{r[c]:.4f}" for c in summ_cols])
    print(f"\nlong table:   {cfg.outputs/f'crossdate_per_spheroid{sfx}.csv'}")
    print(f"fold summary: {cfg.outputs/f'crossdate_fold_summary{sfx}.csv'}")
    print(f"retention:    {cfg.outputs/'retention_full_core{sfx}.csv'}  (stratified by date and native size)")


if __name__ == "__main__":
    main()
