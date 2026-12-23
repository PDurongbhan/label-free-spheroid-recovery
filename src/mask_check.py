#!/usr/bin/env python3
r"""
mask_check.py - measures and panels of the spheroid mask M for every scored section of each cell type.

For each section of the cohorts in --cohorts, measures the spheroid mask M that the scores use (not the
evaluation region V): connected components, fraction of area in the largest, fill ratio (below 1 when it
encloses a hole), fraction of the actin extent inside the mask and inside V, and occupancy of the frame.
dt_max is always near 1, since depth is normalised by its own maximum. No pass or fail is computed:
containment stays high for a mask that follows the signal as an open crescent, so mask_ok in the
manifest is set by inspecting the panels, which show the mask over brightfield, actin and nuclei.
Writes mask_check.csv and, unless --no-panels, mask_check_panels/<ID>.png and mask_check_collage_<cohort>.png.
Run:  python src/mask_check.py
      python src/mask_check.py --cohorts mc3t3 atdc5
      python src/mask_check.py --no-panels
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import csv

import numpy as np
from scipy.ndimage import binary_fill_holes, label

from dataset import cohort_records, load_config, load_channel_intensity, BRIGHTFIELD_CHANNEL
from masks import ACTIN_LOW
from measures import masks_at, load_input
import ladder_common as LC

COHORTS = ("hmsc", "mc3t3", "atdc5")


def _resized(path, channel, size):
    """Raw channel intensity, area-resized to `size` and not normalised."""
    import torch, torch.nn.functional as F
    x = load_channel_intensity(path, channel)
    t = torch.from_numpy(x)[None, None].float()
    return F.interpolate(t, size=(size, size), mode="area")[0, 0].numpy().astype(np.float64)


def check(cfg, rec, nuc_channel, cohort):
    sid = rec["id"]
    bfN = load_channel_intensity(cfg.canon / sid / f"{sid}_brightfield.tif", BRIGHTFIELD_CHANNEL)
    S, M, voi = masks_at(bfN, LC.SIZE)
    chans = {
        "brightfield": _resized(cfg.canon / sid / f"{sid}_brightfield.tif",
                                BRIGHTFIELD_CHANNEL, LC.SIZE),
        "actin": _resized(cfg.canon / sid / f"{sid}_actin.tif", rec["target_channel"], LC.SIZE),
        "nuclei": None,
    }
    try:
        chans["nuclei"] = _resized(cfg.canon / sid / f"{sid}_nuclei.tif", nuc_channel, LC.SIZE)
    except Exception:
        pass
    a = load_input(cfg.canon / sid / f"{sid}_actin.tif",
                   rec["target_channel"], LC.SIZE)[0].numpy().astype(np.float64)
    ext = a >= ACTIN_LOW
    tot = float(ext.sum())

    lab, n = label(M)
    sizes = np.bincount(lab.ravel())[1:] if n else np.array([0])
    filled = binary_fill_holes(M)
    fill = float(M.sum() / max(filled.sum(), 1))
    cvoi = float((ext & voi).sum() / tot) if tot else float("nan")
    return {
        "cohort": cohort, "id": sid, "date": rec.get("date", ""),
        "components": int(n),
        "largest_frac": round(float(sizes.max() / max(sizes.sum(), 1)), 4),
        "fill_ratio": round(fill, 4),
        "contain_M": round(float((ext & M).sum() / tot), 4) if tot else float("nan"),
        "contain_voi": round(cvoi, 4),
        "occupancy": round(float(M.mean()), 4),
        "dt_max": round(float(S[M].max()), 4),
    }, chans, M, voi


def panel(out, sid, row, chans, M, voi):
    """Mask over the raw brightfield, actin and nuclei images."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(11, 4.0))
    for b, (img, cm, t) in zip(ax, [(chans["brightfield"], "gray", "brightfield"),
                                    (chans["actin"], "magma", "actin"),
                                    (chans["nuclei"], "cividis", "nuclei")]):
        if img is None:
            b.axis("off"); b.set_title(t + " (absent)", fontsize=9); continue
        b.imshow(LC.stretch(img), cmap=cm, vmin=0, vmax=1)
        b.contour(M, [0.5], colors="cyan", linewidths=0.9)
        b.contour(voi, [0.5], colors="yellow", linewidths=0.6, linestyles="--")
        b.set_title(t, fontsize=9); b.set_xticks([]); b.set_yticks([])
    fig.suptitle(f"{sid}   components {row['components']}   "
                 f"fill_ratio {row['fill_ratio']}   contain_voi {row['contain_voi']}\n"
                 f"cyan = raw mask (used by the measures), dashed yellow = evaluation region",
                 fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(out / f"{sid}.png", dpi=110); plt.close(fig)


def collage(path, tiles, cohort, ncol=8):
    """Brightfield with the mask outlined, every section in one grid."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    nrow = int(np.ceil(len(tiles) / ncol))
    fig, ax = plt.subplots(nrow, ncol, figsize=(1.85 * ncol, 2.0 * nrow), squeeze=False)
    for k, a in enumerate(ax.ravel()):
        a.set_xticks([]); a.set_yticks([])
        if k >= len(tiles):
            a.axis("off"); continue
        sid, bf, M, row = tiles[k]
        a.imshow(LC.stretch(bf), cmap="gray", vmin=0, vmax=1)
        a.contour(M, [0.5], colors="cyan", linewidths=0.7)
        a.set_title(f"{sid}  fill {row['fill_ratio']:.2f}\ncontain {row['contain_voi']:.2f}",
                    fontsize=6.5)
    fig.suptitle(f"{cohort}: raw mask over brightfield, all specimens. "
                 f"n = connected components, cM = actin contained in the raw mask.", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(path, dpi=125); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohorts", nargs="*", default=list(COHORTS))
    ap.add_argument("--no-panels", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    out = cfg.outputs / "mask_check_panels"
    if not args.no_panels:
        out.mkdir(parents=True, exist_ok=True)

    rows = []
    for ck in args.cohorts:
        recs = cohort_records(cfg, ck, "actin")
        nuc = {r["id"]: r["target_channel"] for r in cohort_records(cfg, ck, "nuclei")}
        print(f"  {ck}: {len(recs)} specimens")
        tiles = []
        for rec in recs:
            row, chans, M, voi = check(cfg, rec, nuc.get(rec["id"]), ck)
            rows.append(row)
            tiles.append((rec["id"], chans["brightfield"], M, row))
            if not args.no_panels:
                panel(out, rec["id"], row, chans, M, voi)
        if not args.no_panels:
            collage(cfg.outputs / f"mask_check_collage_{ck}.png", tiles, ck)

    with open(cfg.outputs / "mask_check.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader()
        for r in rows:
            w.writerow(r)

    print(f"\n  {'cohort':7} {'id':7} {'comp':>5} {'fill':>7} {'contain_M':>10} "
          f"{'contain_voi':>12} {'occup':>7}")
    for r in sorted(rows, key=lambda r: (r["fill_ratio"], r["contain_voi"])):
        print(f"  {r['cohort']:7} {r['id']:7} {r['components']:5} {r['fill_ratio']:7.4f} "
              f"{r['contain_M']:10.4f} {r['contain_voi']:12.4f} {r['occupancy']:7.4f}")

    arr = lambda k: np.array([r[k] for r in rows if np.isfinite(r[k])], float)
    print(f"\n  components: {dict(zip(*np.unique([r['components'] for r in rows], return_counts=True)))}")
    for k in ("fill_ratio", "contain_M", "contain_voi"):
        v = arr(k)
        print(f"  {k:12} min {v.min():.4f}  median {np.median(v):.4f}  max {v.max():.4f}")
    print(f"\n  outputs: mask_check.csv" + ("" if args.no_panels else
          " / mask_check_panels/<ID>.png / mask_check_collage_<cohort>.png"))
    print("  no verdict is computed; assign mask_ok in the manifest from the panels.")


if __name__ == "__main__":
    main()
