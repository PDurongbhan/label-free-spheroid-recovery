#!/usr/bin/env python3
r"""
nuclei_crossdate.py - cross-validation with one imaging day held out of the full-brightfield and the
outline-only nuclei models, each fold with its own sigma.

Each fold derives sigma from its training sections by the rule of nuclei_audit.py; a fold whose estimate
collapses is not scored, and no fallback sigma is used. Scores density and footprint Pearson, MAE and
NRMSE inside V, and the residual correlation. Each fold is cached as
nuclei_crossdate_fold_<date>_ep<epochs>.json and reused whenever that file exists, whatever else has
changed; --refresh trains every fold again. Writes nuclei_crossdate_{per_spheroid,fold_summary}.csv.
Run:
    python src/nuclei_crossdate.py               # run all folds (resumable) + aggregate
    python src/nuclei_crossdate.py --aggregate   # re-aggregate cached folds only
    python src/nuclei_crossdate.py --refresh      # ignore cache, re-run every fold
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

from dataset import (build_hmsc_loo_splits, load_config, load_channel_intensity,
                     BRIGHTFIELD_CHANNEL, SpheroidDataset, image_hw, set_seed)
from measures import masks_at, load_input, radial_residual_corr
from metrics import pearson, metrics
from nuclei_recover import NucleiSilhouetteDataset, train_model
from measures import density_map, density_pearson, footprint_pearson
from nuclei_audit import components_in_voi, load_nuc_voi
from resampling import roundtrip
from masks import raw_spheroid_mask_native
import masks

FOLDS = ["2020-06-20", "2020-06-23", "2020-06-25", "2020-06-27", "2020-06-30", "2020-07-02"]
DEV = "2020-06-23"
SIZE = 512
COLLAPSE_MAE_RATIO = 1.25
RT_CORR_THRESH = 0.90


def estimate_fold_sigma(cfg, tr):
    med_r, counts, largest = [], [], []
    for rec in tr:
        nuc, raw, voi = load_nuc_voi(cfg, rec["id"])
        comp = components_in_voi(nuc, voi)
        if comp is None or comp["count"] == 0:
            counts.append(0); largest.append(0.0); med_r.append(np.nan); continue
        med_r.append(float(np.median(comp["radii"]))); counts.append(comp["count"]); largest.append(comp["largest_frac"])
    valid = [r for r in med_r if not np.isnan(r)]
    sigma = float(np.median(valid)) if valid else None
    ca = np.array(counts, dtype=float)
    mc = float(np.median(ca)) if ca.size else 0.0
    f1 = float(np.mean(ca <= 1)) if ca.size else 1.0
    fm = float(np.mean(np.array(largest) > 0.5)) if largest else 0.0
    guard = {"median_count": mc, "frac_le1": f1, "frac_merged": fm, "g1": mc < 5, "g2": f1 > 0.25, "g3": fm > 0.25}
    return sigma, guard, (guard["g1"] or guard["g2"] or guard["g3"] or sigma is None)


def score_fold(cfg, date, args, dev):
    tr, va = build_hmsc_loo_splits(cfg.manifest, holdout_date=date, target_role="nuclei")
    sigma, guard, collapsed = estimate_fold_sigma(cfg, tr)
    tag = "DEV" if date == DEV else "validation"
    print(f"\n[{date} | {tag}] sigma {None if sigma is None else round(sigma,3)}px  "
          f"guard(count {guard['median_count']:.0f}, <=1 {guard['frac_le1']:.0%}, merged {guard['frac_merged']:.0%})")
    if collapsed:
        print(f"  COLLAPSE on this fold's sigma estimate - hard stop for this fold; there is no fallback sigma.")
        return {"fold": date, "sigma": sigma, "guard": guard, "collapsed": True, "train_n": len(tr), "rows": []}

    bf = train_model(SpheroidDataset(tr, cfg.canon, target_role="nuclei", size=SIZE, augment=True), args, dev, f"[{date}] bf->nuclei")
    sil = train_model(NucleiSilhouetteDataset(tr, cfg.canon, size=SIZE, augment=True), args, dev, f"[{date}] silhouette->nuclei")
    rows = []
    with torch.no_grad():
        for rec in va:
            sid = rec["id"]
            bfN = load_channel_intensity(cfg.canon / sid / f"{sid}_brightfield.tif", BRIGHTFIELD_CHANNEL)
            dt, raw, voi = masks_at(bfN, SIZE)
            truth = load_input(cfg.canon / sid / f"{sid}_nuclei.tif", rec["target_channel"], SIZE)[0].numpy().astype(np.float64)
            bf_in = load_input(cfg.canon / sid / f"{sid}_brightfield.tif", BRIGHTFIELD_CHANNEL, SIZE)
            bf_pred = bf(bf_in[None].to(dev))[0, 0].float().cpu().numpy().astype(np.float64)
            sil_pred = sil(torch.from_numpy(dt.astype("float32"))[None, None].to(dev))[0, 0].float().cpu().numpy().astype(np.float64)
            dtruth = density_map(truth, sigma)
            row = {"fold": date, "id": sid, "native": int(image_hw(cfg.canon / sid / f"{sid}_brightfield.tif")[0])}
            for en, pred in (("bf", bf_pred), ("sil", sil_pred)):
                row[f"{en}_dS"] = density_pearson(truth, pred, voi, sigma)
                row[f"{en}_dH"] = density_pearson(truth, pred, voi, sigma / 2.0)
                fp, _ = footprint_pearson(truth, pred, voi, sigma)
                row[f"{en}_fp"] = fp
                row[f"{en}_dres"] = radial_residual_corr(dt, raw, dtruth, density_map(pred, sigma))
                row[f"{en}_rawres"] = radial_residual_corr(dt, raw, truth, pred)
                m = metrics(pred, truth, voi); row[f"{en}_mae"] = m["mae"]; row[f"{en}_nrmse"] = m["nrmse"]
            rows.append(row)
    return {"fold": date, "sigma": sigma, "guard": guard, "collapsed": False, "train_n": len(tr), "rows": rows}


def run_or_load_fold(cfg, date, args, dev):
    cache = cfg.outputs / f"nuclei_crossdate_fold_{date}_ep{args.epochs}.json"
    if cache.exists() and not args.refresh:
        print(f"[{date}] cached (ep{args.epochs}), loading (use --refresh to re-run)")
        return json.loads(cache.read_text())
    result = score_fold(cfg, date, args, dev)
    cache.write_text(json.dumps(result, indent=2))
    return result


def _delta(rows, key):
    d = []
    for r in rows:
        b, s = r.get(f"bf_{key}"), r.get(f"sil_{key}")
        d.append(np.nan if (b is None or s is None) else b - s)
    return np.array(d, dtype=float)


def summarise(result):
    rows = result["rows"]
    dS, dH, fp, dres, rawres = (_delta(rows, k) for k in ("dS", "dH", "fp", "dres", "rawres"))
    natives = sorted(set(r["native"] for r in rows))
    return {
        "fold": result["fold"], "status": "development" if result["fold"] == DEV else "validation",
        "n": len(rows), "train_n": result["train_n"], "sigma": result["sigma"],
        "native_comp": ",".join(f"{n}px:{sum(r['native']==n for r in rows)}" for n in natives),
        "median_dS": float(np.nanmedian(dS)), "prop_pos_dS": float(np.nanmean(dS > 0)),
        "median_dH": float(np.nanmedian(dH)), "prop_pos_dH": float(np.nanmean(dH > 0)),
        "median_fp": float(np.nanmedian(fp)), "median_dres": float(np.nanmedian(dres)),
        "prop_pos_dres": float(np.nanmean(dres > 0)), "median_rawres": float(np.nanmedian(rawres)),
        "bf_nrmse": float(np.mean([r["bf_nrmse"] for r in rows])), "sil_nrmse": float(np.mean([r["sil_nrmse"] for r in rows])),
        "na": bool(np.isnan(dS).any() or np.isnan(dres).any()),
    }


def density_roundtrip_gate(cfg, result):
    """Per-section correlation of the nuclei density map with that of its round trip through the working
    frame, inside the native spheroid mask M; sigma is converted from working-frame to native pixels."""
    sigma = result["sigma"]; corrs = []
    for r in result["rows"]:
        sid = r["id"]
        nucN = load_channel_intensity(cfg.canon / sid / f"{sid}_nuclei.tif", "C001")
        maskN, _ = raw_spheroid_mask_native(load_channel_intensity(cfg.canon / sid / f"{sid}_brightfield.tif", BRIGHTFIELD_CHANNEL))
        N = nucN.shape[0]; s_nat = sigma * (N / SIZE)
        restored = roundtrip(nucN, SIZE)
        dn = gaussian_filter(nucN.astype(np.float64), s_nat, mode="reflect", truncate=4.0)[maskN]
        dr = gaussian_filter(restored.astype(np.float64), s_nat, mode="reflect", truncate=4.0)[maskN]
        corrs.append(pearson(dn, dr) if dn.std() > 1e-8 and dr.std() > 1e-8 else float("nan"))
    return corrs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    args.size = SIZE
    set_seed(args.seed)
    cfg = load_config()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("hMSC nuclei cross-date validation - FROZEN 512/L1/seed0/400ep, density representation")
    print(f"VOI (constant): dilate {masks.DILATE}, blur {masks.BLUR}, erode {masks.ERODE}. Per-fold sigma; "
          f"density-delta at sigma = sole lever; density radial-residual = contrast (sign/consistency only).")

    results = []
    for date in FOLDS:
        results.append(json.loads((cfg.outputs / f"nuclei_crossdate_fold_{date}_ep{args.epochs}.json").read_text())
                       if args.aggregate else run_or_load_fold(cfg, date, args, dev))

    any_collapsed = any(r["collapsed"] for r in results)
    summ = [summarise(r) for r in results if not r["collapsed"]]

    print("\n=== FOLD-LEVEL SUMMARY (density representation) ===")
    print(f"{'fold':11} {'status':11} {'n':>2} {'trn':>3} {'sigma':>5} {'native':<10} "
          f"{'dS(md)':>7} {'pos':>4} {'dH(md)':>7} {'fp(md)':>7} {'dres(md)':>8} {'rawres':>7}")
    for f in summ:
        print(f"{f['fold']:11} {f['status']:11} {f['n']:>2} {f['train_n']:>3} {f['sigma']:>5.2f} {f['native_comp']:<10} "
              f"{f['median_dS']:>+7.3f} {f['prop_pos_dS']:>4.0%} {f['median_dH']:>+7.3f} {f['median_fp']:>+7.3f} "
              f"{f['median_dres']:>+8.3f} {f['median_rawres']:>+7.3f}")

    val = [f for f in summ if f["status"] == "validation"]
    all_val_rows = [r for res in results if not res["collapsed"] and res["fold"] != DEV for r in res["rows"]]

    def mof(key): return float(np.median([f[key] for f in val])) if val else float("nan")
    def folds_pos(key): return sum(f[key] > 0 for f in val)
    def sph_pos(key):
        d = _delta(all_val_rows, key); v = d[~np.isnan(d)]
        return float((v > 0).mean()) if v.size else float("nan")

    lever_mof, lever_fp, lever_sp = mof("median_dS"), folds_pos("median_dS"), sph_pos("dS")
    lever_hardfail = lever_fp <= 3
    lever_pass = (lever_mof > 0) and (lever_fp >= 4) and (lever_sp >= 2 / 3)
    res_mof, res_fp, res_sp = mof("median_dres"), folds_pos("median_dres"), sph_pos("dres")
    residual_consistent = (res_mof > 0) and (res_fp >= 4) and (res_sp >= 2 / 3)
    g_sigma2 = (mof("median_dH") > 0) and (folds_pos("median_dH") >= 3)
    g_fp = mof("median_fp") > 0
    g_mae = all(f["bf_nrmse"] <= COLLAPSE_MAE_RATIO * f["sil_nrmse"] for f in val)
    guards_pass = g_sigma2 and g_fp and g_mae
    na_present = any(f["na"] for f in val)

    def mk(b): return "PASS" if b else "FAIL"
    print("\n=== CROSS-DATE READ (5 untouched folds) ===")
    print(f"  LEVER  density-delta @ sigma:  median-of-folds {lever_mof:+.3f}, {lever_fp}/5 folds +, "
          f"{lever_sp:.0%} spheroids +   [{mk(lever_pass)}]")
    print(f"  GUARD  density-delta @ sigma/2: median-of-folds {mof('median_dH'):+.3f}, {folds_pos('median_dH')}/5 +  [{mk(g_sigma2)}]")
    print(f"  GUARD  footprint delta:         median-of-folds {mof('median_fp'):+.3f}  [{mk(g_fp)}]")
    print(f"  GUARD  no MAE/nRMSE collapse:   {mk(g_mae)}")
    print(f"  CONTRAST density radial-residual delta: median-of-folds {res_mof:+.3f}, {res_fp}/5 folds +, "
          f"{res_sp:.0%} spheroids +   [{'consistent' if residual_consistent else 'INCONSISTENT'}]")
    print(f"           (raw-nuclei residual delta, strict floor: median-of-folds {mof('median_rawres'):+.3f})")
    print("           interpret by sign/consistency/hierarchy only - NO magnitude ratio vs actin.")

    if any_collapsed:
        bad = [r["fold"] for r in results if r["collapsed"]]
        verdict = f"STOP: sigma-estimator COLLAPSE on fold(s) {bad}. Do not proceed; there is no fallback."
    elif na_present:
        verdict = "STOP: NA present in a load-bearing metric on >=1 untouched fold. Numbers shown; not hidden."
    elif lever_hardfail:
        verdict = ("NOT SUPPORTED: density-delta negative on multiple untouched folds (failure rule). "
                   "STOP - the protocol is frozen: no SSIM, no 1024, no architecture change. Diagnose the fold table.")
    elif not lever_pass:
        verdict = "STOP: density lever marginal (criteria not fully met on the untouched folds)."
    elif not residual_consistent:
        verdict = ("STOP: density lever passes but the density radial-residual is INCONSISTENT across "
                   "folds. Do NOT proceed to the information ladder; the actin-vs-nuclei contrast is not yet trustworthy.")
    elif not guards_pass:
        verdict = "REVIEW: lever and residual pass, but a guard missed (narrow secondary miss) - not auto-fail."
    else:
        verdict = ("SUPPORTED: nuclei beyond-geometry recovery holds across dates AND the density radial-residual is "
                   "consistent. Two-target contrast validated; the information ladder may proceed on both targets.")
    print(f"\n  ==> {verdict}")

    r27 = next((r for r in results if r["fold"] == "2020-06-27" and not r["collapsed"]), None)
    print("\n=== 1024 GATE (density representation, 2020-06-27 native-1024 cohort) ===")
    if r27 is None:
        print("  2020-06-27 fold unavailable/collapsed; cannot evaluate the 1024 gate.")
    else:
        corrs = density_roundtrip_gate(cfg, r27)
        cc = np.array([c for c in corrs if not np.isnan(c)])
        med = float(np.median(cc)) if cc.size else float("nan")
        n_below = int((cc < RT_CORR_THRESH).sum())
        destructive = (med < RT_CORR_THRESH) or (n_below >= 3)
        f27 = next(f for f in summ if f["fold"] == "2020-06-27")
        delta_pos = f27["median_dS"] > 0
        owed = destructive and (not delta_pos)
        print(f"  native->512 roundtrip density correlation: median {med:.3f}, {n_below}/{len(corrs)} below {RT_CORR_THRESH}")
        print(f"  512 destructive on this cohort: {destructive}   |   06-27 density-delta already positive: {delta_pos} ({f27['median_dS']:+.3f})")
        print(f"  ==> 1024 {'OWED - do not auto-launch' if owed else 'NOT owed'} "
              f"(bound: destructive AND delta-not-already-positive).")

    long_cols = ["fold", "id", "native"] + [f"{en}_{k}" for en in ("bf", "sil") for k in
                 ("dS", "dH", "fp", "dres", "rawres", "mae", "nrmse")]
    with open(cfg.outputs / "nuclei_crossdate_per_spheroid.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(long_cols)
        for res in results:
            for r in res["rows"]:
                w.writerow(["NA" if r.get(c) is None else (f"{r[c]:.4f}" if isinstance(r.get(c), float) else r.get(c)) for c in long_cols])
    summ_cols = ["fold", "status", "n", "train_n", "sigma", "native_comp", "median_dS", "prop_pos_dS",
                 "median_dH", "prop_pos_dH", "median_fp", "median_dres", "prop_pos_dres", "median_rawres",
                 "bf_nrmse", "sil_nrmse", "na"]
    with open(cfg.outputs / "nuclei_crossdate_fold_summary.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(summ_cols)
        for r in summ:
            w.writerow([r[c] if not isinstance(r.get(c), float) else f"{r[c]:.4f}" for c in summ_cols])
    print(f"\nlong table:   {cfg.outputs/'nuclei_crossdate_per_spheroid.csv'}")
    print(f"fold summary: {cfg.outputs/'nuclei_crossdate_fold_summary.csv'}  (all six sigmas beside their deltas)")


if __name__ == "__main__":
    main()
