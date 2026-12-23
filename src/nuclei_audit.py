#!/usr/bin/env python3
r"""
nuclei_audit.py - checks the nuclei channel of the hMSC sections and derives the nuclei smoothing scale
sigma from the training sections of one fold. Trains nothing.

Flags for review any section whose catalogue nuclei channel is not C001 or whose nuclei image looks
implausible inside the evaluation region V. sigma is the median, over training images, of each image's
median equivalent radius of Otsu components inside V; a collapse guard marks the estimate as failed, and
no default sigma is put in its place. Writes nuclei_audit_{contactsheet,heldout,otsu_overlays,radius_hist}.png
and nuclei_audit_<holdout>.json, which holds sigma, "approved": false and a hash of the sections, the mask
settings and src/masks.py, measures.py and dataset.py. nuclei_recover.py trains only while that hash
still matches and after "approved" has been set to true by hand.
Run:  python src/nuclei_audit.py
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import label

from dataset import (load_config, load_channel_intensity, BRIGHTFIELD_CHANNEL,
                     hmsc_core_pool, manifest, build_hmsc_loo_splits)
from measures import masks_at, load_input
from metrics import otsu_threshold
import masks

HOLDOUT = "2020-06-23"
SIZE = 512
MIN_COMPONENT_PX = 9          # an area in pixels of the working frame, not a radius
NUCLEI_CHANNEL = "C001"
OVERLAY_SUBSET = 6
EIGHT = np.ones((3, 3), dtype=int)


def components_in_voi(nuc, voi):
    """Otsu components of the nuclei image inside the evaluation region V, as a dict, with the threshold
    taken from the values inside V only; None where V is too small or has no variance."""
    vin = nuc[voi]
    if vin.size < 10 or float(vin.std()) < 1e-8:
        return None
    thr = otsu_threshold(vin)
    pos = (nuc > thr) & voi
    lab, n = label(pos, structure=EIGHT)
    total_pos = float(pos.sum())
    if n == 0 or total_pos < 1:
        return {"labels": lab, "kept": [], "radii": [], "count": 0,
                "pos_frac": total_pos / float(voi.sum()), "largest_frac": 0.0, "thr": float(thr)}
    sizes = np.bincount(lab.ravel()); sizes[0] = 0
    kept = [i for i in range(1, n + 1) if sizes[i] >= MIN_COMPONENT_PX]
    radii = [float(np.sqrt(sizes[i] / np.pi)) for i in kept]
    largest_frac = float(max(sizes[i] for i in kept) / total_pos) if kept else 0.0
    return {"labels": lab, "kept": kept, "radii": radii, "count": len(kept),
            "pos_frac": total_pos / float(voi.sum()), "largest_frac": largest_frac, "thr": float(thr)}


def load_nuc_voi(cfg, sid):
    bfN = load_channel_intensity(cfg.canon / sid / f"{sid}_brightfield.tif", BRIGHTFIELD_CHANNEL)
    _, raw, voi = masks_at(bfN, SIZE)
    nuc = load_input(cfg.canon / sid / f"{sid}_nuclei.tif", NUCLEI_CHANNEL, SIZE)[0].numpy().astype(np.float64)
    return nuc, raw, voi


def plausibility_flags(comp, nuc, voi):
    """Reasons a nuclei image may not show nuclei, for review by eye; no section is dropped for them."""
    flags = []
    if comp is None:
        return ["EMPTY(zero-variance)"]
    if float(nuc[voi].std()) < 0.02:
        flags.append("LOW_CONTRAST")
    if comp["pos_frac"] < 0.005:
        flags.append("NO_SIGNAL")
    if comp["pos_frac"] > 0.60:
        flags.append("OVER_BRIGHT")
    if comp["count"] < 3:
        flags.append("FEW_COMPONENTS")
    if comp["largest_frac"] > 0.50:
        flags.append("MERGED_BLOB")
    return flags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", default=HOLDOUT)
    args = ap.parse_args()
    cfg = load_config()

    pool = hmsc_core_pool(manifest(cfg.manifest), exclude_crop_splits=True, exclude_qc_no=True)
    core = [{"id": str(r["spheroid_id"]).strip(), "date": str(r["date_str"]),
             "nuclei_channel": str(r["nuclei_channel"]).strip()} for _, r in pool.iterrows()]
    tr, va = build_hmsc_loo_splits(cfg.manifest, holdout_date=args.holdout, target_role="nuclei")
    val_ids = {r["id"] for r in va}
    print(f"nuclei AUDIT (no training) | core {len(core)} | fold hold out {args.holdout}: "
          f"train {len(tr)}, val {len(va)} | target channel {NUCLEI_CHANNEL} @ {SIZE}px")
    print(f"VOI (frozen, brightfield-derived): dilate {masks.DILATE}, blur {masks.BLUR}, erode {masks.ERODE}\n")

    non_c001 = [c["id"] for c in core if c["nuclei_channel"] != NUCLEI_CHANNEL]
    if non_c001:
        print(f"WARNING: catalogue nuclei_channel != {NUCLEI_CHANNEL} for {non_c001} - investigate before trusting.")

    core_rows, panels = [], []
    for c in core:
        sid = c["id"]
        try:
            nuc, raw, voi = load_nuc_voi(cfg, sid)
            comp = components_in_voi(nuc, voi)
            flags = plausibility_flags(comp, nuc, voi)
            core_rows.append({"id": sid, "date": c["date"], "held_out": sid in val_ids,
                              "count": (None if comp is None else comp["count"]),
                              "pos_frac": (None if comp is None else round(comp["pos_frac"], 4)),
                              "largest_frac": (None if comp is None else round(comp["largest_frac"], 3)),
                              "flags": flags})
            panels.append((sid, c["date"], nuc, voi, sid in val_ids, flags))
        except Exception as e:
            core_rows.append({"id": sid, "date": c["date"], "held_out": sid in val_ids, "error": str(e), "flags": ["LOAD_ERROR"]})
            print(f"  LOAD ERROR {sid}: {e}")

    flagged = [r for r in core_rows if r.get("flags")]
    print(f"identity audit: {len(core_rows)} core targets scanned; {len(flagged)} flagged for review.")
    for r in flagged:
        print(f"  REVIEW {r['id']} ({r['date']}{', HELD-OUT' if r['held_out'] else ''}): {','.join(r['flags'])}")
    if not flagged:
        print("  no targets flagged - C001 reads as a plausible nuclei channel across the core.")

    _contact_sheet(panels, cfg.outputs / "nuclei_audit_contactsheet.png")
    _heldout_detail(cfg, va, cfg.outputs / "nuclei_audit_heldout.png")

    per_img_median_r, counts, largest_fracs, na_ids, overlays, pooled_radii = [], [], [], [], [], []
    for rec in tr:
        sid = rec["id"]
        nuc, raw, voi = load_nuc_voi(cfg, sid)
        comp = components_in_voi(nuc, voi)
        if comp is None or comp["count"] == 0:
            na_ids.append(sid); counts.append(0); largest_fracs.append(0.0)
            per_img_median_r.append(np.nan)
            continue
        per_img_median_r.append(float(np.median(comp["radii"])))
        counts.append(comp["count"]); largest_fracs.append(comp["largest_frac"])
        pooled_radii.extend(comp["radii"])
        if len(overlays) < OVERLAY_SUBSET:
            overlays.append((sid, nuc, voi, comp["labels"], comp["kept"]))

    valid_r = [r for r in per_img_median_r if not np.isnan(r)]
    sigma = float(np.median(valid_r)) if valid_r else None
    counts_arr = np.array(counts, dtype=float)
    median_count = float(np.median(counts_arr)) if counts_arr.size else 0.0
    frac_le1 = float(np.mean(counts_arr <= 1)) if counts_arr.size else 1.0
    frac_merged = float(np.mean(np.array(largest_fracs) > 0.50)) if largest_fracs else 0.0

    g1 = median_count < 5
    g2 = frac_le1 > 0.25
    g3 = frac_merged > 0.25
    collapsed = g1 or g2 or g3

    print("\n--- density-scale audit (training targets only) ---")
    print(f"  sigma (median of per-image median radii): {sigma if sigma is None else round(sigma,3)} px  @ {SIZE}")
    print(f"  per-image median radii: {[round(r,2) if not np.isnan(r) else None for r in per_img_median_r]}")
    print(f"  component counts:       {counts}")
    if na_ids:
        print(f"  NA (no valid components): {na_ids}")
    print("  collapse guard (fail if ANY holds):")
    print(f"    [1] median component count < 5      : {g1}  (median {median_count:.1f})")
    print(f"    [2] >25% images have <=1 component   : {g2}  ({frac_le1:.0%})")
    print(f"    [3] >25% images largest comp >50%    : {g3}  ({frac_merged:.0%})")
    print(f"  => estimator {'COLLAPSED - stop; do not substitute a default' if collapsed else 'OK'}")

    _radius_hist(pooled_radii, valid_r, cfg.outputs / "nuclei_audit_radius_hist.png", sigma)
    _otsu_overlays(overlays, cfg.outputs / "nuclei_audit_otsu_overlays.png")

    chash = config_hash(cfg, tr, va)
    audit = {
        "stage": "nuclei_audit", "holdout": args.holdout, "size": SIZE,
        "nuclei_channel": NUCLEI_CHANNEL, "min_component_px": MIN_COMPONENT_PX,
        "voi_params": {"dilate": masks.DILATE, "blur": masks.BLUR, "erode": masks.ERODE, "edge_pct": masks.EDGE_PCT},
        "density_sigma": sigma,
        "sigma_diagnostics": {
            "per_image_median_radius": [None if np.isnan(r) else round(r, 4) for r in per_img_median_r],
            "component_counts": counts, "largest_fracs": [round(x, 4) for x in largest_fracs],
            "na_ids": na_ids, "median_component_count": median_count,
            "frac_images_le1_component": frac_le1, "frac_images_merged": frac_merged,
        },
        "collapse_guard": {"g1_median_count_lt5": g1, "g2_frac_le1_gt25pct": g2,
                           "g3_frac_merged_gt25pct": g3, "collapsed": collapsed},
        "identity_flags": {r["id"]: r["flags"] for r in core_rows if r.get("flags")},
        "train_ids": [r["id"] for r in tr], "val_ids": [r["id"] for r in va],
        "config_data_hash": chash,
        "approved": False,
    }
    out = cfg.outputs / f"nuclei_audit_{args.holdout}.json"
    out.write_text(json.dumps(audit, indent=2))

    print(f"\nartefacts:")
    print(f"  contact sheet (all {len(core)}):   {cfg.outputs/'nuclei_audit_contactsheet.png'}")
    print(f"  held-out detail (6):          {cfg.outputs/'nuclei_audit_heldout.png'}")
    print(f"  Otsu overlays (subset):       {cfg.outputs/'nuclei_audit_otsu_overlays.png'}")
    print(f"  radius distribution:          {cfg.outputs/'nuclei_audit_radius_hist.png'}")
    print(f"  audit JSON:                   {out}")
    print(f"\nCONFIG/DATA HASH: {chash}")
    print("AUDIT COMPLETE - no training run. Inspect the contact sheet and sigma diagnostics, then the")
    print("training stage may proceed bound to this hash." if not collapsed else
          "AUDIT FAILED (estimator collapsed) - do not proceed to training.")


def _norm(x):
    lo, hi = np.percentile(x, 1), np.percentile(x, 99)
    return np.clip((x - lo) / (hi - lo + 1e-6), 0, 1)


def _contact_sheet(panels, out_path):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    panels = sorted(panels, key=lambda p: (p[1], p[0]))
    n = len(panels); ncol = 6; nrow = int(np.ceil(n / ncol))
    fig, ax = plt.subplots(nrow, ncol, figsize=(1.9 * ncol, 2.05 * nrow), squeeze=False)
    for i, (sid, date, nuc, voi, held, flags) in enumerate(panels):
        a = ax[i // ncol][i % ncol]
        a.imshow(_norm(nuc), cmap="magma"); a.contour(voi, [0.5], colors="cyan", linewidths=0.5)
        title = f"{sid} {date[5:]}"
        if held:
            title += " *"
        a.set_title(title, fontsize=7, color=("crimson" if flags else "black"))
        if flags:
            a.text(0.5, -0.02, ",".join(flags), transform=a.transAxes, fontsize=5,
                   ha="center", va="top", color="crimson")
        a.set_xticks([]); a.set_yticks([])
    for j in range(n, nrow * ncol):
        ax[j // ncol][j % ncol].axis("off")
    fig.suptitle(f"hMSC core C001 nuclei targets (* = held-out; cyan = VOI; red = flagged for review)", fontsize=10)
    fig.tight_layout(); out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=115); plt.close(fig)


def _heldout_detail(cfg, va, out_path):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    cols = ["brightfield", "nuclei truth (C001)", "VOI", "raw mask"]
    n = len(va); fig, ax = plt.subplots(n, 4, figsize=(9, 2.2 * n), squeeze=False)
    for i, rec in enumerate(va):
        sid = rec["id"]
        bfN = load_channel_intensity(cfg.canon / sid / f"{sid}_brightfield.tif", BRIGHTFIELD_CHANNEL)
        _, raw, voi = masks_at(bfN, SIZE)
        bf = load_input(cfg.canon / sid / f"{sid}_brightfield.tif", BRIGHTFIELD_CHANNEL, SIZE)[0].numpy()
        nuc = load_input(cfg.canon / sid / f"{sid}_nuclei.tif", NUCLEI_CHANNEL, SIZE)[0].numpy()
        for j, (img, cm) in enumerate([(_norm(bf), "gray"), (_norm(nuc), "magma"),
                                       (voi.astype(float), "gray"), (raw.astype(float), "gray")]):
            ax[i][j].imshow(img, cmap=cm)
            if j < 2:
                ax[i][j].contour(voi, [0.5], colors="cyan", linewidths=0.8)
            ax[i][j].set_xticks([]); ax[i][j].set_yticks([])
            if i == 0:
                ax[i][j].set_title(cols[j], fontsize=9)
        ax[i][0].set_ylabel(sid, fontsize=8)
    fig.suptitle(f"Held-out fold detail ({va[0]['id'][:2]}... , hold out) - verify nuclei truth is nuclei", fontsize=10)
    fig.tight_layout(); fig.savefig(out_path, dpi=115); plt.close(fig)


def _otsu_overlays(overlays, out_path):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    n = len(overlays)
    if n == 0:
        return
    ncol = 3; nrow = int(np.ceil(n / ncol))
    fig, ax = plt.subplots(nrow, ncol, figsize=(3.4 * ncol, 3.2 * nrow), squeeze=False)
    for i, (sid, nuc, voi, lab, kept) in enumerate(overlays):
        a = ax[i // ncol][i % ncol]
        a.imshow(_norm(nuc), cmap="gray")
        keptmask = np.isin(lab, kept)
        a.contour(keptmask, [0.5], colors="lime", linewidths=0.6)
        a.contour(voi, [0.5], colors="cyan", linewidths=0.5)
        a.set_title(f"{sid}  ({len(kept)} components)", fontsize=8)
        a.set_xticks([]); a.set_yticks([])
    for j in range(n, nrow * ncol):
        ax[j // ncol][j % ncol].axis("off")
    fig.suptitle("Otsu components used for radius estimation (green = kept >=9px; cyan = VOI)", fontsize=10)
    fig.tight_layout(); fig.savefig(out_path, dpi=115); plt.close(fig)


def _radius_hist(pooled_radii, per_img_medians, out_path, sigma):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 1, figsize=(6, 3.5))
    if pooled_radii:
        ax.hist(pooled_radii, bins=30, color="tab:blue", alpha=0.5,
                label=f"pooled component radii (n={len(pooled_radii)})")
    for m in per_img_medians:
        ax.axvline(m, color="grey", lw=0.5, alpha=0.4)
    if sigma is not None:
        ax.axvline(sigma, color="crimson", lw=2, label=f"sigma = {sigma:.2f}px (median of per-image medians)")
    ax.set_xlabel("equivalent nuclear radius (px @ 512)"); ax.set_ylabel("count")
    ax.legend(fontsize=8); ax.set_title("Density-scale estimate (training targets)", fontsize=10)
    fig.tight_layout(); out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=115); plt.close(fig)


def config_hash(cfg, tr, va):
    """Digest of the fold's sections with their channels, the mask settings, the frame, the minimum component
    area, the nuclei channel and src/masks.py, measures.py and dataset.py; this file is not in it."""
    h = hashlib.sha256()
    for r in sorted(list(tr) + list(va), key=lambda x: x["id"]):
        h.update(f"{r['id']}:{r['target_channel']}".encode())
    h.update(f"VOI:{masks.DILATE},{masks.BLUR},{masks.ERODE},{masks.EDGE_PCT}".encode())
    h.update(f"SIZE:{SIZE};MINPX:{MIN_COMPONENT_PX};CH:{NUCLEI_CHANNEL}".encode())
    for f in ("src/masks.py", "src/measures.py", "src/dataset.py"):
        p = cfg.repo / f          # anchored at the repository, not the working directory, so the
        if p.exists():            # digest does not depend on where the process was launched from
            h.update(p.read_bytes())
    return h.hexdigest()[:16]


if __name__ == "__main__":
    main()
