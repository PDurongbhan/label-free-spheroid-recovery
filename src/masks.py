#!/usr/bin/env python3
r"""
masks.py - the spheroid mask M and the evaluation region V, from the brightfield image alone.

compute_voi() applies fixed steps, not tuned per image, at native resolution, and returns M and V at 256:
  Gaussian(1) -> Sobel magnitude -> threshold at the 90th percentile -> clear a 3 per cent frame margin
  -> close -> fill -> open -> keep the component nearest the frame centre, ignoring components below
  2 per cent of the frame area [M] -> dilate 12 -> Gaussian blur 8 -> threshold 0.5 [V]
Neither step sees the fluorescence. Run directly, the module applies the steps to the hMSC sections and
writes a table, a collage and one panel per section, with containment measured against a low-threshold
F-actin extent that includes the faint rim.

Run:  python src/masks.py
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")   # lets two OpenMP runtimes load; they never run at once

import csv
import random
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import (sobel, gaussian_filter, binary_fill_holes, binary_closing,
                           binary_opening, binary_dilation, binary_erosion, label, center_of_mass)

from dataset import load_config, load_channel_intensity, hmsc_core_pool, manifest, BRIGHTFIELD_CHANNEL

EDGE_PCT   = 90
CLOSE_REF  = 15      # closing iterations at a 532-pixel native frame, scaled with the frame
DILATE     = 12      # in pixels of the 256 frame
BLUR       = 8       # Gaussian sigma, in pixels of the 256 frame
ERODE      = 0
SIZE       = 256
ACTIN_LOW  = 0.06    # on the 256 image min-max normalised on its own, not on the 512 frame

GATE_CONTAIN = 0.98
OCC_CEILING  = 0.50


def _norm(x):
    x = np.asarray(x, dtype=np.float64)
    return (x - x.min()) / (x.max() - x.min() + 1e-9)

def to256_mask(m):
    return np.asarray(Image.fromarray((m.astype(np.uint8) * 255)).resize((SIZE, SIZE))) > 127

def _to256(x):
    return _norm(np.asarray(Image.fromarray((_norm(x) * 255).astype(np.uint8)).resize((SIZE, SIZE))).astype(float))

def _central(b, min_frac=0.02):
    """Fill, then keep the component nearest the frame centre. Returns (mask, n_components)."""
    b = binary_fill_holes(b)
    lab, n = label(b)
    if n == 0:
        return b, 0
    sizes = np.bincount(lab.ravel()); sizes[0] = 0
    n_comp = int((sizes >= min_frac * b.size).sum())
    ctr = np.array(b.shape) / 2.0
    best = None
    for L in range(1, n + 1):
        if sizes[L] < min_frac * b.size:
            continue
        d = np.linalg.norm(np.array(center_of_mass(lab == L)) - ctr)
        if best is None or d < best[0]:
            best = (d, L)
    return (binary_fill_holes(lab == best[1]) if best else np.zeros_like(b)), n_comp


def raw_spheroid_mask_native(bf_native):
    """(mask M at native resolution, number of components). The radial coordinate needs this native
    outline; V is built from the 256 form, raw_spheroid_mask."""
    g = gaussian_filter(bf_native, 1)
    edge = np.hypot(sobel(g, 0), sobel(g, 1))
    N = bf_native.shape[0]
    cl = max(3, int(round(CLOSE_REF * N / 532)))
    b = edge > np.percentile(edge, EDGE_PCT)
    mgn = int(0.03 * N)
    b[:mgn] = b[-mgn:] = b[:, :mgn] = b[:, -mgn:] = False
    b = binary_closing(b, iterations=cl)
    b = binary_fill_holes(b)
    b = binary_opening(b, iterations=max(2, cl // 3))
    return _central(binary_fill_holes(b))


def raw_spheroid_mask(bf_native):
    """(mask M at 256 pixels, number of components)."""
    sel, n_comp = raw_spheroid_mask_native(bf_native)
    return to256_mask(sel), n_comp

def voi_from_raw(raw256):
    """The evaluation region V from M at 256: dilated, blurred and thresholded."""
    m = gaussian_filter(binary_dilation(raw256, iterations=DILATE).astype(float), BLUR) > 0.5
    return binary_erosion(m, iterations=ERODE) if ERODE else m

def compute_voi(bf_native):
    """(M at 256, V at 256, number of components) from the native brightfield image."""
    raw, n = raw_spheroid_mask(bf_native)
    return raw, voi_from_raw(raw), n


def actin_extent(actin_plane_native):
    """A generous F-actin extent at 256 pixels, for the containment check only."""
    a = _to256(actin_plane_native)
    reg, _ = _central(binary_closing(a > ACTIN_LOW, iterations=3))
    return reg


def _bbox_near_edge(mask256, frac=0.05):
    ys, xs = np.nonzero(mask256)
    if len(ys) == 0:
        return False
    H, W = mask256.shape
    return bool(ys.min() < frac * H or ys.max() > (1 - frac) * H or
                xs.min() < frac * W or xs.max() > (1 - frac) * W)

def _flags(r):
    f = []
    if r["voi_occ"] > OCC_CEILING: f.append("occ>0.5")
    if not np.isnan(r["containment"]) and r["containment"] < GATE_CONTAIN: f.append("clip")
    if r["edge"]: f.append("edge")
    if r["ncomp"] > 1: f.append("multi")
    return f

def _process_one(cfg, rec):
    sid, ch = rec["id"], rec["target_channel"]
    bfN = load_channel_intensity(cfg.canon / sid / f"{sid}_brightfield.tif", BRIGHTFIELD_CHANNEL)
    raw, voi, ncomp = compute_voi(bfN)
    ext = actin_extent(load_channel_intensity(cfg.canon / sid / f"{sid}_actin.tif", ch))
    total = float(ext.sum())
    contain = float((voi & ext).sum()) / total if total > 0 else float("nan")
    return {
        "id": sid, "date": rec["date"], "native": bfN.shape[0],
        "raw_occ": float(raw.mean()), "voi_occ": float(voi.mean()),
        "ncomp": ncomp, "edge": _bbox_near_edge(raw),
        "bright": float((_to256(bfN) > 0.8).mean()),
        "containment": contain, "clipped_pct": (1 - contain) * 100 if total > 0 else float("nan"),
        "overcov": voi.sum() / total if total > 0 else float("nan"),
        "bf256": _to256(bfN), "voi": voi, "raw": raw, "ext": ext,
    }

def _save_panel(r, out_path):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    ov = ListedColormap([(0, 1, 1, 0), (0, 1, 1, 0.26)])
    fig, ax = plt.subplots(1, 3, figsize=(9, 3.2))
    ax[0].imshow(r["raw"], cmap="gray"); ax[0].set_title("raw filled mask", fontsize=9)
    ax[1].imshow(r["voi"], cmap="gray"); ax[1].set_title("smoothed VOI", fontsize=9)
    ax[2].imshow(r["bf256"], cmap="gray"); ax[2].imshow(r["voi"], cmap=ov)
    ax[2].contour(r["voi"], [0.5], colors="cyan", linewidths=1.6)
    ax[2].contour(r["ext"], [0.5], colors="gold", linewidths=1.0, linestyles="--")
    ax[2].set_title("overlay + actin (gold)", fontsize=9)
    for a in ax: a.axis("off")
    fig.suptitle(f"{r['id']}  raw_occ={r['raw_occ']:.2f} voi_occ={r['voi_occ']:.2f} "
                 f"contain={r['containment']:.3f} " + ("[" + ",".join(_flags(r)) + "]" if _flags(r) else ""),
                 fontsize=9)
    fig.tight_layout(); out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110); plt.close(fig)

def _save_collage(rows, out_path, cap=18):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    ov = ListedColormap([(0, 1, 1, 0), (0, 1, 1, 0.26)])
    idx = {r["id"]: r for r in rows}
    order = []
    def add(seq):
        for sid in seq:
            if sid not in order: order.append(sid)
    add([r["id"] for r in sorted(rows, key=lambda r: -r["raw_occ"])[:6]])
    add([r["id"] for r in rows if _flags(r)])
    add([r["id"] for r in sorted(rows, key=lambda r: -r["bright"])[:3]])
    rest = [r["id"] for r in rows if r["id"] not in order]
    random.Random(0).shuffle(rest)
    add(rest)
    order = order[:cap]
    ncol = 4; nrow = int(np.ceil(len(order) / ncol))
    fig, ax = plt.subplots(nrow, ncol, figsize=(3.1 * ncol, 3.1 * nrow))
    ax = np.atleast_2d(ax)
    for i, sid in enumerate(order):
        r = idx[sid]; a = ax[i // ncol][i % ncol]
        a.imshow(r["bf256"], cmap="gray"); a.imshow(r["voi"], cmap=ov)
        a.contour(r["voi"], [0.5], colors="cyan", linewidths=1.4)
        a.contour(r["ext"], [0.5], colors="gold", linewidths=0.9, linestyles="--")
        fl = ",".join(_flags(r))
        a.set_title(f"{sid}  occ={r['voi_occ']:.2f} c={r['containment']:.2f}" + (f"\n[{fl}]" if fl else ""),
                    fontsize=8, color=("crimson" if fl else "black"))
        a.axis("off")
    for j in range(len(order), nrow * ncol): ax[j // ncol][j % ncol].axis("off")
    fig.suptitle("hMSC core VOI batch  (cyan = VOI, gold dashed = generous actin extent; largest & flagged first)",
                 fontsize=10)
    fig.tight_layout(); fig.savefig(out_path, dpi=115); plt.close(fig)


def main():
    cfg = load_config()
    pool = hmsc_core_pool(manifest(cfg.manifest), exclude_crop_splits=False, exclude_qc_no=True)
    recs = [{"id": str(r["spheroid_id"]).strip(), "target_channel": str(r["actin_channel"]).strip(),
             "date": str(r["date_str"])} for _, r in pool.iterrows()]
    print(f"hMSC core spheroids: {len(recs)}  (crop-splits included, to stress partials)\n")

    rows, failed = [], []
    for rec in recs:
        try:
            rows.append(_process_one(cfg, rec))
        except Exception as e:
            failed.append((rec["id"], f"{e.__class__.__name__}: {e}"))
    if failed:
        print("FAILED to process:")
        for sid, msg in failed: print(f"   {sid}: {msg}")
        print()

    batch_dir = cfg.outputs / "mask_batch"
    for r in rows:
        _save_panel(r, batch_dir / f"{r['id']}.png")
    _save_collage(rows, cfg.outputs / "mask_batch_collage.png")

    with open(cfg.outputs / "mask_batch_table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["# identity", "", "", "# brightfield-only (survives to production)", "", "", "", "",
                    "# actin-validation (scaffolding, not in pipeline)", "", "", "# flags"])
        w.writerow(["spheroid_id", "date", "native_px",
                    "raw_mask_occ", "voi_occ", "n_components", "edge_touch", "bright_frac",
                    "containment", "clipped_pct", "overcoverage", "flags"])
        for r in sorted(rows, key=lambda r: -r["raw_occ"]):
            w.writerow([r["id"], r["date"], r["native"],
                        f"{r['raw_occ']:.3f}", f"{r['voi_occ']:.3f}", r["ncomp"], int(r["edge"]), f"{r['bright']:.3f}",
                        f"{r['containment']:.3f}", f"{r['clipped_pct']:.2f}", f"{r['overcov']:.2f}",
                        "|".join(_flags(r))])

    a = np.array
    contain = a([r["containment"] for r in rows]); voi_occ = a([r["voi_occ"] for r in rows])
    raw_occ = a([r["raw_occ"] for r in rows]); overc = a([r["overcov"] for r in rows])
    flagged = [r for r in rows if _flags(r)]
    print("=== FREEZE-GATE SUMMARY ===")
    print(f"processed {len(rows)} spheroids" + (f", {len(failed)} failed" if failed else ""))
    print(f"\ncontainment (generous actin extent): min {contain.min():.3f}  median {np.median(contain):.3f}  "
          f"| below {GATE_CONTAIN}: {(contain < GATE_CONTAIN).sum()}")
    print(f"VOI occupancy:  range {voi_occ.min():.2f}-{voi_occ.max():.2f}  | over {OCC_CEILING}: {(voi_occ > OCC_CEILING).sum()}")
    print(f"raw-mask occupancy (domain diagnostic): range {raw_occ.min():.2f}-{raw_occ.max():.2f}  median {np.median(raw_occ):.2f}")
    print(f"overcoverage (VOI/actin): median {np.median(overc):.2f}  range {overc.min():.2f}-{overc.max():.2f}")
    print(f"multi-component: {sum(r['ncomp'] > 1 for r in rows)}   edge-touch: {sum(r['edge'] for r in rows)}")
    if flagged:
        print(f"\nflagged ({len(flagged)}), review these in the collage:")
        for r in sorted(flagged, key=lambda r: -r["voi_occ"]):
            print(f"   {r['id']:7} occ={r['voi_occ']:.2f} contain={r['containment']:.3f}  flags={'|'.join(_flags(r))}")
    else:
        print("\nno spheroid flagged.")
    print(f"\ntable:   {cfg.outputs / 'mask_batch_table.csv'}")
    print(f"collage: {cfg.outputs / 'mask_batch_collage.png'}")
    print(f"panels:  {batch_dir}  ({len(rows)} per-spheroid figures)")


if __name__ == "__main__":
    main()
