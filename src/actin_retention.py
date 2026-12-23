#!/usr/bin/env python3
r"""
actin_retention.py - how much of the native fine structure of actin and brightfield survives resampling to
256 or 512 pixels and back, inside the spheroid mask M; no model.

For each section, each channel goes from its native size down to S (area) and back up (bilinear), and the
high-pass detail of the result is compared with the native one: the energy retained and the correlation.
The native size of each section is reported with them. --all takes every section of hmsc_core_pool and
prints the means by imaging day and by native size; otherwise the held-out sections of one fold are used.
Writes retention_full_core.csv with --all, else retention_holdout<date>.csv.

Run:  python src/actin_retention.py            (held-out set of the default fold)
      python src/actin_retention.py --holdout 2020-06-27
      python src/actin_retention.py --all        (every hMSC section; actin_crossdate.py runs this)
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from resampling import roundtrip, highpass, retention
from metrics import pearson
from dataset import (build_hmsc_loo_splits, load_config, load_channel_intensity,
                     BRIGHTFIELD_CHANNEL, hmsc_core_pool, manifest)
from masks import raw_spheroid_mask_native

SIZES = (256, 512)



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", default="2020-06-23")
    ap.add_argument("--all", action="store_true",
                    help="run over the full hMSC core (stratified by date and native size) rather than one fold")
    args = ap.parse_args()
    cfg = load_config()

    if args.all:
        pool = hmsc_core_pool(manifest(cfg.manifest), exclude_crop_splits=True, exclude_qc_no=True)
        recs = [{"id": str(r["spheroid_id"]).strip(), "target_channel": str(r["actin_channel"]).strip(),
                 "date": str(r["date_str"])} for _, r in pool.iterrows()]
        print(f"resolution-retention over the full hMSC core ({len(recs)} spheroids)\n")
    else:
        _, recs = build_hmsc_loo_splits(cfg.manifest, holdout_date=args.holdout)
        print(f"resolution-retention on the held-out set (hold out {args.holdout}, {len(recs)} spheroids)\n")

    rows = []
    for rec in recs:
        sid = rec["id"]
        bfN = load_channel_intensity(cfg.canon / sid / f"{sid}_brightfield.tif", BRIGHTFIELD_CHANNEL)
        acN = load_channel_intensity(cfg.canon / sid / f"{sid}_actin.tif", rec["target_channel"])
        mask, _ = raw_spheroid_mask_native(bfN)
        row = {"id": sid, "date": rec.get("date", args.holdout), "native": int(bfN.shape[0])}
        for chan, img in (("actin", acN), ("brightfield", bfN)):
            for S in SIZES:
                en, corr = retention(img, S, mask)
                row[f"{chan}_{S}_en"] = en; row[f"{chan}_{S}_corr"] = corr
        rows.append(row)

    print(f"{'id':7} {'native':>6}  | actin   256(en/corr)   512(en/corr)  | brightfield 256(en/corr)  512(en/corr)")
    for r in rows:
        print(f"{r['id']:7} {r['native']:6d}  | "
              f"{r['actin_256_en']:.2f}/{r['actin_256_corr']:.2f}  {r['actin_512_en']:.2f}/{r['actin_512_corr']:.2f}"
              f"      | {r['brightfield_256_en']:.2f}/{r['brightfield_256_corr']:.2f}  "
              f"{r['brightfield_512_en']:.2f}/{r['brightfield_512_corr']:.2f}")

    def m(key):
        return float(np.mean([r[key] for r in rows]))
    print(f"\n{'MEAN':7} {'':6}  | "
          f"{m('actin_256_en'):.2f}/{m('actin_256_corr'):.2f}  {m('actin_512_en'):.2f}/{m('actin_512_corr'):.2f}"
          f"      | {m('brightfield_256_en'):.2f}/{m('brightfield_256_corr'):.2f}  "
          f"{m('brightfield_512_en'):.2f}/{m('brightfield_512_corr'):.2f}")

    if args.all:
        def sub_mean(sub, key):
            return float(np.mean([r[key] for r in sub]))
        print("\n--- stratified by DATE (256/512 high-pass energy retained) ---")
        for date in sorted(set(r["date"] for r in rows)):
            s = [r for r in rows if r["date"] == date]
            print(f"  {date}: n={len(s):2d} native {sorted(set(r['native'] for r in s))}  |  "
                  f"actin {sub_mean(s,'actin_256_en'):.2f}/{sub_mean(s,'actin_512_en'):.2f}  "
                  f"bright {sub_mean(s,'brightfield_256_en'):.2f}/{sub_mean(s,'brightfield_512_en'):.2f}")
        print("\n--- stratified by NATIVE SIZE ---")
        for nsz in sorted(set(r["native"] for r in rows)):
            s = [r for r in rows if r["native"] == nsz]
            print(f"  {nsz}px: n={len(s):2d}  |  "
                  f"actin {sub_mean(s,'actin_256_en'):.2f}/{sub_mean(s,'actin_512_en'):.2f}  "
                  f"bright {sub_mean(s,'brightfield_256_en'):.2f}/{sub_mean(s,'brightfield_512_en'):.2f}")
        big = [r for r in rows if r["native"] > 512]
        print(f"\n1024 GATE cohort (native > 512, n={len(big)}):")
        if big:
            print(f"  brightfield 512 energy {sub_mean(big,'brightfield_512_en'):.2f} "
                  f"(corr {sub_mean(big,'brightfield_512_corr'):.2f}); actin 512 energy {sub_mean(big,'actin_512_en'):.2f}.")
            print("  1024 is owed ONLY if 512 measurably destroys interior")
            print("  structure on these AND that fold's radial-residual delta is not already positive; bind both.")
        else:
            print("  none; no native-larger-than-512 spheroids in the hMSC core, so 1024 is moot dataset-wide.")

    n_gt512 = sum(r["native"] > 512 for r in rows)
    print("\n=== READING ===")
    print(f"native sizes: {sorted(set(r['native'] for r in rows))}; "
          f"{n_gt512}/{len(rows)} are larger than 512.")
    print(f"target (actin) detail retained: 256 keeps {m('actin_256_en'):.0%} of high-pass energy "
          f"(corr {m('actin_256_corr'):.2f}); 512 keeps {m('actin_512_en'):.0%} (corr {m('actin_512_corr'):.2f}).")
    if m("actin_512_en") - m("actin_256_en") > 0.10:
        print("  -> 256 discarded target structure that 512 preserves: resolution was a real bottleneck")
        print("     for the target, so 512 giving the model more to recover is justified.")
    else:
        print("  -> 256 and 512 preserve the target similarly: the 256 bottleneck on the TARGET is modest.")
    print(f"input (brightfield) detail at 512: keeps {m('brightfield_512_en'):.0%} of high-pass energy "
          f"(corr {m('brightfield_512_corr'):.2f}).")
    if n_gt512 == 0:
        print("  -> NO held-out image is larger than 512, so 512 is lossless here and 1024 would be pure")
        print("     upsampling with no new information. The 1024 precondition (enough native-larger images)")
        print("     is NOT met on this fold; 1024 is not justified regardless of the 512 model result.")
    elif m("brightfield_512_en") < 0.90:
        print("  -> 512 discards genuine brightfield structure on the native-larger images; combined with a")
        print("     demonstrably destructive 512 target result, the 1024 precondition may be met.")
    else:
        print("  -> 512 preserves brightfield structure well even on native-larger images; 1024 unlikely to help.")

    out = cfg.outputs / ("retention_full_core.csv" if args.all else f"retention_holdout{args.holdout}.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        cols = ["id", "date", "native"] + [f"{c}_{S}_{k}" for c in ("actin", "brightfield") for S in SIZES for k in ("en", "corr")]
        w.writerow(cols)
        for r in rows:
            w.writerow([r[c] if not isinstance(r[c], float) else f"{r[c]:.4f}" for c in cols])
    print(f"\nCSV: {out}")


if __name__ == "__main__":
    main()
