#!/usr/bin/env python3
r"""
gactin_control.py - the radial distribution of F-actin against that of G-actin in the hMSC sections stained
for both, from the ground truth alone; no model.

The sections are the manifest rows with marker_name G-actin that are usable, x60, condition none, not a
crop split and not failed in QC. F-actin is read from <id>_actin.tif and G-actin from <id>_marker.tif, both
inside the same spheroid mask M (q["M"]) and bands; the script stops if the first section lacks either
file. Per section: shell and core means and the shell-to-core ratio of each channel, and their quotient;
summaries are the median of per-section log-ratios, exponentiated, overall and by imaging day. Writes
gactin_control_per_spheroid.csv, gactin_control_summary.json and
gactin_control_{profiles,montage,collage}.png.
Run:  python src/gactin_control.py
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import csv
import json

import numpy as np
import pandas as pd

from dataset import load_config, manifest
from measures import load_input, cortex_core_ratio, CORTEX, CORE
import ladder_common as LC

NBINS = 20


def records(cfg):
    df = manifest(cfg.manifest)
    df.columns = [str(c).strip() for c in df.columns]
    m = ((df["marker_name"].astype(str).str.strip() == "G-actin")
         & (df["usable"].astype(str).str.strip() == "yes")
         & (df["magnification"].astype(str).str.strip() == "x60")
         & (df["condition"].astype(str).str.strip() == "none")
         & (df["is_crop_split"].astype(str).str.strip() != "yes")
         & (df["qc_pass"].astype(str).str.strip() != "no"))
    pool = df[m].copy()
    pool["date_str"] = pd.to_datetime(pool["experiment_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    return [{"id": str(r["spheroid_id"]).strip(),
             "f_channel": str(r["actin_channel"]).strip(),
             "g_channel": str(r["marker_channel"]).strip(),
             "date": str(r["date_str"]), "qc_pass": str(r["qc_pass"]).strip()}
            for _, r in pool.iterrows()]


def measure(cfg, rec):
    sid = rec["id"]
    q = LC.frozen_quantities(cfg, sid, LC.SIZE)
    F = load_input(cfg.canon / sid / f"{sid}_actin.tif",
                   rec["f_channel"], LC.SIZE)[0].numpy().astype(np.float64)
    G = load_input(cfg.canon / sid / f"{sid}_marker.tif",
                   rec["g_channel"], LC.SIZE)[0].numpy().astype(np.float64)
    S, M = q["S"], q["M"]
    out = {"id": sid, "date": rec["date"], "qc_pass": rec["qc_pass"]}
    prof = {}
    for tag, img in (("F", F), ("G", G)):
        dm, v = S[M], img[M]
        sh = v[dm <= CORTEX[1]].mean()
        co = v[dm >= CORE[0]].mean()
        out[f"{tag}_shell"] = round(float(sh), 5)
        out[f"{tag}_core"] = round(float(co), 5)
        out[f"{tag}_cc"] = round(float(cortex_core_ratio(S, M, img)), 4)
        edges = np.linspace(0, 1, NBINS + 1)
        idx = np.clip(np.digitize(dm, edges) - 1, 0, NBINS - 1)
        prof[tag] = np.array([v[idx == b].mean() if (idx == b).any() else np.nan
                              for b in range(NBINS)])
    out["cc_F_over_G"] = round(out["F_cc"] / out["G_cc"], 4) if out["G_cc"] > 0 else float("nan")
    return out, prof, (q, F, G)


def geo(v):
    v = np.array([x for x in v if np.isfinite(x) and x > 0], float)
    return round(float(np.exp(np.median(np.log(v)))), 4) if v.size else float("nan")


def main():
    cfg = load_config()
    recs = records(cfg)

    probe = cfg.canon / recs[0]["id"]
    missing = [f"{recs[0]['id']}_{r}.tif" for r in ("actin", "marker")
               if not (probe / f"{recs[0]['id']}_{r}.tif").exists()]
    if missing:
        raise SystemExit(f"expected file(s) not found in {probe}: {missing}\n"
                         f"  present: {sorted(f.name for f in probe.glob('*.tif'))}")

    print(f"G-ACTIN CONTROL - truth only, no model | n={len(recs)}")
    print("  F-actin on the actin channel (546, phalloidin), G-actin on the marker channel "
          "(488, DNase I)")
    print("  same specimen, same mask, same bands; only the labelled pool differs\n")

    rows, profs, images = [], {}, {}
    for rec in recs:
        row, prof, imgs = measure(cfg, rec)
        rows.append(row); profs[rec["id"]] = prof; images[rec["id"]] = imgs
    rows.sort(key=lambda r: (r["date"], r["id"]))

    print(f"  {'id':7} {'date':11} {'F_shell':>8} {'F_core':>7} {'F_cc':>6}   "
          f"{'G_shell':>8} {'G_core':>7} {'G_cc':>6}   {'F/G':>6}")
    for r in rows:
        print(f"  {r['id']:7} {r['date']:11} {r['F_shell']:8.4f} {r['F_core']:7.4f} {r['F_cc']:6.2f}   "
              f"{r['G_shell']:8.4f} {r['G_core']:7.4f} {r['G_cc']:6.2f}   {r['cc_F_over_G']:6.2f}")

    with open(cfg.outputs / "gactin_control_per_spheroid.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader()
        for r in rows:
            w.writerow(r)

    summary = {"stage": "gactin_control", "n": len(rows),
               "convention": "median of per-specimen log-ratios, exponentiated",
               "note": "suggestive, not decisive: F-actin and G-actin differ biologically, so "
                       "divergence does not exclude an imaging origin and convergence does not "
                       "establish one",
               "F_cc": geo([r["F_cc"] for r in rows]), "G_cc": geo([r["G_cc"] for r in rows]),
               "cc_F_over_G": geo([r["cc_F_over_G"] for r in rows]),
               "by_date": {}}
    for d in sorted({r["date"] for r in rows}):
        sub = [r for r in rows if r["date"] == d]
        summary["by_date"][d] = {"n": len(sub), "F_cc": geo([r["F_cc"] for r in sub]),
                                 "G_cc": geo([r["G_cc"] for r in sub])}
    (cfg.outputs / "gactin_control_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\n  F-actin cc {summary['F_cc']:.2f}   G-actin cc {summary['G_cc']:.2f}   "
          f"ratio {summary['cc_F_over_G']:.2f}")
    for d, v in summary["by_date"].items():
        print(f"    {d}  n={v['n']}  F {v['F_cc']:.2f}  G {v['G_cc']:.2f}")

    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        ctr = (np.linspace(0, 1, NBINS + 1)[:-1] + np.linspace(0, 1, NBINS + 1)[1:]) / 2
        fig, ax = plt.subplots(1, 2, figsize=(11, 4), squeeze=False)
        for j, tag in enumerate(("F", "G")):
            b = ax[0][j]
            b.axvspan(CORTEX[0], CORTEX[1], color="0.88")
            b.axvspan(CORE[0], CORE[1], color="0.94")
            for sid in profs:
                b.plot(ctr, profs[sid][tag], lw=0.8, alpha=0.6)
            stack = np.vstack([profs[s][tag] for s in profs])
            b.plot(ctr, np.nanmedian(stack, axis=0), color="k", lw=2)
            b.set_title({"F": "F-actin (phalloidin)", "G": "G-actin (DNase I)"}[tag], fontsize=10)
            b.set_xlabel("normalised depth (0 = rim)"); b.set_ylabel("intensity")
        fig.suptitle("Radial profiles, same specimens and same mask. Shaded: cortex and core bands. "
                     "Black = median.", fontsize=9)
        fig.tight_layout(); fig.savefig(cfg.outputs / "gactin_control_profiles.png", dpi=140)
        plt.close(fig)

        fig, ax = plt.subplots(len(rows), 3, figsize=(9.5, 3.1 * len(rows)), squeeze=False)
        for i, r in enumerate(rows):
            q, F, G = images[r["id"]]
            for j, (img, cm, t) in enumerate(((q["B"], "gray", "brightfield"),
                                              (F, "magma", "F-actin"), (G, "viridis", "G-actin"))):
                b = ax[i][j]
                b.imshow(LC.stretch(img), cmap=cm, vmin=0, vmax=1)
                b.contour(q["M"], [0.5], colors="cyan", linewidths=0.8)
                b.contour(q["voi"], [0.5], colors="yellow", linewidths=0.6, linestyles="--")
                b.set_xticks([]); b.set_yticks([])
                if i == 0:
                    b.set_title(t, fontsize=9)
            ax[i][0].set_ylabel(f"{r['id']}  {r['date'][5:]}\nF {r['F_cc']:.2f}  "
                                f"G {r['G_cc']:.2f}", fontsize=8)
        fig.suptitle("F-actin and G-actin on the same specimen and the same mask. "
                     "cyan = mask, dashed yellow = evaluation region", fontsize=10)
        fig.tight_layout(rect=[0, 0, 1, 0.985])
        fig.savefig(cfg.outputs / "gactin_control_montage.png", dpi=115)
        plt.close(fig)

        ncol = 5
        nrow = int(np.ceil(len(rows) / ncol))
        BANDS = (("F", "magma", "F-actin"), ("G", "viridis", "G-actin"))
        fig, ax = plt.subplots(2 * nrow, ncol, figsize=(2.0 * ncol, 2.3 * 2 * nrow), squeeze=False)
        for k, r in enumerate(rows):
            q, F, G = images[r["id"]]
            imgs = {"F": F, "G": G}
            rr, cc = divmod(k, ncol)
            for band, (tag, cm, lbl) in enumerate(BANDS):
                b = ax[2 * rr + band][cc]
                b.imshow(LC.stretch(imgs[tag]), cmap=cm, vmin=0, vmax=1)
                b.contour(q["M"], [0.5], colors="cyan", linewidths=0.6)
                b.set_xticks([]); b.set_yticks([])
                b.set_title(f"{r['id']} {lbl}  cc {r[tag + '_cc']:.2f}", fontsize=6.5)
        for k in range(len(rows), nrow * ncol):
            rr, cc = divmod(k, ncol)
            for band in range(2):
                ax[2 * rr + band][cc].axis("off")
        fig.suptitle("F-actin above G-actin for each specimen, same mask. cyan = mask", fontsize=10)
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        fig.savefig(cfg.outputs / "gactin_control_collage.png", dpi=125)
        plt.close(fig)
    except Exception as e:
        print(f"  (figures skipped: {type(e).__name__}: {e})")

    print("\n  outputs: gactin_control_per_spheroid.csv / _summary.json / _profiles.png /"
          " _montage.png / _collage.png")
    print("  read the montage alongside the numbers; the profiles say where, not what.")


if __name__ == "__main__":
    main()
