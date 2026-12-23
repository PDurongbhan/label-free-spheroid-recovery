#!/usr/bin/env python3
r"""
measures.py - the radial coordinate, the residual correlation and the shell-to-core ratio.

Provides, and imported for these by most other modules:
    masks_at(image, size)          the radial coordinate, the spheroid mask M and the evaluation region V
    load_input(path, channel, size)  a channel loaded, resampled and min-max normalised to [0, 1]
    radial_profile, radial_reconstruction   the mean of an image over the radial coordinate, and R
    radial_residual_corr           the residual correlation, after each image's own R is removed
    cortex_core_ratio              the shell-to-core ratio, mean intensity of the outer shell over the core
    `CORTEX`, `CORE`, `NBINS`      the band edges and the number of radial bins
The conventional scores are computed within V, which includes faint signal at the rim; the two radial measures
within M, since the margin of V is background and has no radial coordinate. Mixing the two changes every result.
Run:  python src/measures.py [--bf-run <checkpoint directory>]   # trains the outline-only model of one fold
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from scipy.ndimage import distance_transform_edt, gaussian_filter

from dataset import (build_hmsc_loo_splits, load_config, load_channel_intensity,
                     BRIGHTFIELD_CHANNEL, minmax, augment_pair, set_seed)
from model import UNet
from masks import raw_spheroid_mask_native, to256_mask, voi_from_raw
from metrics import metrics, otsu_actin_mask, otsu_threshold, pearson

CORTEX = (0.0, 0.2)      # on the radial coordinate: 0 at the outline, 1 at the deepest point
CORE = (0.5, 1.0)
NBINS = 20


def resize_bool(m, size):
    if m.shape[0] == size:
        return m
    return np.asarray(Image.fromarray((m.astype(np.uint8) * 255)).resize((size, size))) > 127


def blurred_bf_baseline(bf, size):
    """The blurred and renormalised brightfield image, a trivial predictor of F-actin."""
    from scipy.ndimage import gaussian_filter
    b = gaussian_filter(bf.astype(np.float64), max(2.0, size / 42.0))
    lo, hi = b.min(), b.max()
    return (b - lo) / (hi - lo + 1e-9)


# The development fold, whose audit fixes the nuclei smoothing scale; read_frozen_sigma takes it only as a default.
DEV_FOLD = "2020-06-23"


def density_map(img, sigma):
    """The density field: the whole frame smoothed by a Gaussian (reflect, truncated at 4), not rescaled."""
    return gaussian_filter(img.astype(np.float64), sigma, mode="reflect", truncate=4.0)


def density_pearson(truth, pred, voi, sigma):
    dt, dp = density_map(truth, sigma)[voi], density_map(pred, sigma)[voi]
    if dt.size < 2 or dt.std() < 1e-8 or dp.std() < 1e-8:
        return None
    return pearson(dt, dp)


def footprint_pearson(truth, pred, voi, sigma):
    """(Pearson correlation of the unsmoothed ground truth and prediction within the footprint, footprint). The
    footprint is V's pixels above the Otsu threshold of the ground truth smoothed at sigma/2; the prediction is
    not smoothed."""
    sm = gaussian_filter(truth.astype(np.float64), sigma / 2.0, mode="reflect", truncate=4.0)
    tin = sm[voi]
    if tin.size < 2 or tin.std() < 1e-8:
        return None, None
    thr = otsu_threshold(tin)
    fp = (sm > thr) & voi
    if int(fp.sum()) < 3:
        return None, fp
    tv, pv = truth[fp], pred[fp]
    if tv.std() < 1e-8 or pv.std() < 1e-8:
        return None, fp
    return pearson(tv, pv), fp


def read_frozen_sigma(cfg, holdout=DEV_FOLD):
    """(nuclei smoothing scale, its config hash), from the check of the inputs of the development fold. It stops
    rather than fall back on a default, since a wrong scale changes every nuclei result without another symptom."""
    p = cfg.outputs / f"nuclei_ladder_stageA_{holdout}.json"
    if not p.exists():
        raise SystemExit(f"sigma audit not found: {p}")
    a = json.loads(p.read_text())
    if a.get("sigma_collapsed") or a.get("density_sigma") is None or not a.get("gate_ok"):
        raise SystemExit("sigma audit did not pass; nuclei results would be unreliable")
    return float(a["density_sigma"]), a.get("config_data_hash")


def masks_at(bf_native, size):
    """(radial coordinate, M, V) at `size`, from the native brightfield. The radial coordinate is the distance
    transform of the native mask, 0 at the outline and outside, 1 at the deepest point. V is built at 256 and
    then resized, so that it covers the same relative region at every size."""
    sel_nat, _ = raw_spheroid_mask_native(bf_native)
    dt_nat = distance_transform_edt(sel_nat).astype(np.float32)
    dt_nat = dt_nat / (dt_nat.max() + 1e-9)
    dt = F.interpolate(torch.from_numpy(dt_nat)[None, None], size=(size, size),
                       mode="bilinear", align_corners=False)[0, 0].numpy().astype(np.float64)
    raw = resize_bool(sel_nat, size)
    voi = resize_bool(voi_from_raw(to256_mask(sel_nat)), size)
    return dt, raw, voi


def load_input(path, channel, size):
    """Load a channel, area-resize to `size`, min-max to [0,1]; returns a 1x`size`x`size` tensor."""
    x = load_channel_intensity(path, channel)
    t = torch.from_numpy(x)[None, None].float()
    t = F.interpolate(t, size=(size, size), mode="area")[0]
    return minmax(t)


class SilhouetteDataset(Dataset):
    """(radial coordinate, F-actin) pairs for the outline-only model. The coordinate is computed once per
    section; flips and rotations are applied to both, as in the full-brightfield model's training."""
    def __init__(self, records, canon, size=256, augment=False):
        self.records = list(records); self.canon = Path(canon); self.size = size; self.augment = augment
        self.cache = {}
        for r in self.records:
            bfN = load_channel_intensity(self.canon / r["id"] / f"{r['id']}_brightfield.tif", BRIGHTFIELD_CHANNEL)
            dt, _, _ = masks_at(bfN, size)
            self.cache[r["id"]] = torch.from_numpy(dt.astype("float32"))[None]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        r = self.records[i]
        dt = self.cache[r["id"]].clone()
        tg = load_channel_intensity(self.canon / r["id"] / f"{r['id']}_actin.tif", r["target_channel"])
        tg = torch.from_numpy(tg)[None, None]
        tg = F.interpolate(tg, size=(self.size, self.size), mode="area")[0]
        tg = minmax(tg)
        if self.augment:
            dt, tg = augment_pair(dt, tg)
        return dt.float(), tg.float()


def radial_profile(depth, mask, images):
    """(bin centres, profiles): mean intensity against the radial coordinate inside the mask, one curve per image."""
    edges = np.linspace(0, 1, NBINS + 1); centers = (edges[:-1] + edges[1:]) / 2.0
    dm = depth[mask]
    prof = {name: np.full(NBINS, np.nan) for name in images}
    for b in range(NBINS):
        sel = (dm >= edges[b]) & (dm <= edges[b + 1]) if b == NBINS - 1 else (dm >= edges[b]) & (dm < edges[b + 1])
        if sel.sum() < 3:
            continue
        for name, img in images.items():
            prof[name][b] = img[mask][sel].mean()
    return centers, prof


def cortex_core_ratio(depth, mask, img):
    dm = depth[mask]; v = img[mask]
    c = v[(dm >= CORTEX[0]) & (dm <= CORTEX[1])]
    k = v[(dm >= CORE[0]) & (dm <= CORE[1])]
    return float(c.mean() / (k.mean() + 1e-9)) if c.size and k.size else float("nan")


def radial_reconstruction(depth, mask, img, nbins=NBINS):
    """R(img): each pixel replaced by the mean of img over its bin of the radial coordinate, inside the mask.
    A bin with fewer than 3 pixels is NaN. radial_residual_corr subtracts this R, and the inputs of the five
    steps are built from it, so it has no second implementation."""
    di = np.clip((depth * nbins).astype(int), 0, nbins - 1)
    rad = np.full(nbins, np.nan)
    for b in range(nbins):
        sel = mask & (di == b)
        if sel.sum() >= 3:
            rad[b] = img[sel].mean()
    return rad[di]


def radial_residual_corr(depth, mask, truth, pred, nbins=NBINS):
    """The residual correlation: Pearson correlation, inside the mask, of the prediction and the ground truth
    each less its own R. NaN when fewer than 3 pixels remain or a residual has no variance."""
    def residual(img):
        return img - radial_reconstruction(depth, mask, img, nbins)

    rt, rp = residual(truth), residual(pred)
    sel = mask & np.isfinite(rt) & np.isfinite(rp)
    if sel.sum() < 3 or rt[sel].std() < 1e-8 or rp[sel].std() < 1e-8:
        return float("nan")
    return pearson(rt[sel], rp[sel])


def train_unet(records, cfg, args, dev, tag):
    ds = SilhouetteDataset(records, cfg.canon, size=args.size, augment=True)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True)
    net = UNet(base=args.base).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    lossfn = torch.nn.L1Loss()
    from contextlib import nullcontext
    amp = (lambda: torch.autocast(device_type="cuda", dtype=torch.bfloat16)) if dev == "cuda" else (lambda: nullcontext())
    print(f"training {tag} ({sum(p.numel() for p in net.parameters())/1e6:.2f}M params, {len(ds)} spheroids)")
    for ep in range(1, args.epochs + 1):
        net.train(); tl, nb = 0.0, 0
        for x, y in dl:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            with amp():
                loss = lossfn(net(x), y)
            loss.backward(); opt.step()
            tl += loss.item() * x.shape[0]; nb += x.shape[0]
        if ep == 1 or ep % 40 == 0:
            print(f"  epoch {ep:4d}   train L1 {tl/nb:.4f}")
    return net


def find_bf_run(cfg, holdout, seed, size, override):
    if override:
        return Path(override)
    cands = []
    for d in sorted(cfg.runs.glob(f"hmsc_actin_holdout{holdout}_seed{seed}_*")):
        meta = d / "run_metadata.json"
        if meta.exists() and json.loads(meta.read_text()).get("hyperparams", {}).get("size") == size:
            cands.append(d)
    if not cands:
        raise SystemExit(f"no brightfield run at size {size} for holdout {holdout} seed {seed} in {cfg.runs}; "
                         f"pass --bf-run <run_dir> (run names do not encode resolution, so matched size is required)")
    return cands[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", default="2020-06-23")
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bf-run", default=None, help="brightfield run dir; default = latest matching")
    args = ap.parse_args()

    set_seed(args.seed)
    cfg = load_config()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr, va = build_hmsc_loo_splits(cfg.manifest, holdout_date=args.holdout)
    print(f"fold: hold out {args.holdout}  |  train {len(tr)}  val {len(va)}  |  seed {args.seed}  |  device {dev}")

    bf_dir = find_bf_run(cfg, args.holdout, args.seed, args.size, args.bf_run)
    bf_meta = json.loads((bf_dir / "run_metadata.json").read_text()) if (bf_dir / "run_metadata.json").exists() else {}
    bf_base = bf_meta.get("hyperparams", {}).get("base", 32)
    bf_model = UNet(base=bf_base)
    bf_model.load_state_dict(torch.load(bf_dir / "model.pt", map_location=dev))
    bf_model.to(dev).eval()
    print(f"brightfield weights: {bf_dir/'model.pt'}  (base {bf_base})")

    sil = train_unet(tr, cfg, args, dev, "silhouette-only")
    # actin_crossdate.py finds these runs by the prefix "silhouette_", so the prefix stays.
    run = f"silhouette_holdout{args.holdout}_seed{args.seed}_{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir = cfg.runs / run; run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(sil.state_dict(), run_dir / "model.pt")
    (run_dir / "run_metadata.json").write_text(json.dumps({
        "run": run, "kind": "silhouette_only", "seed": args.seed, "holdout_date": args.holdout,
        "input": "interior_distance_transform_of_raw_mask", "brightfield_run": bf_dir.name,
        "hyperparams": {"epochs": args.epochs, "batch": args.batch, "lr": args.lr, "base": args.base,
                        "size": args.size, "loss": "L1"},
        "bands": {"cortex": CORTEX, "core": CORE}, "train_ids": [r["id"] for r in tr],
        "val_ids": [r["id"] for r in va],
    }, indent=2))
    sil.eval()
    print(f"silhouette checkpoint: {run_dir/'model.pt'}")

    train_profiles = []
    for r in tr:
        bfN = load_channel_intensity(cfg.canon / r["id"] / f"{r['id']}_brightfield.tif", BRIGHTFIELD_CHANNEL)
        dt, raw, _ = masks_at(bfN, args.size)
        true = load_input(cfg.canon / r["id"] / f"{r['id']}_actin.tif", r["target_channel"], args.size)[0].numpy()
        _, prof = radial_profile(dt, raw, {"t": true})
        train_profiles.append(prof["t"])
    ring_curve = np.nanmedian(np.vstack(train_profiles), axis=0)

    rows, per_prof, ratios, resid = [], [], [], []
    with torch.no_grad():
        for rec in va:
            sid = rec["id"]
            bfN = load_channel_intensity(cfg.canon / sid / f"{sid}_brightfield.tif", BRIGHTFIELD_CHANNEL)
            dt, raw, voi = masks_at(bfN, args.size)
            true = load_input(cfg.canon / sid / f"{sid}_actin.tif", rec["target_channel"], args.size)[0].numpy().astype(np.float64)
            otsu = otsu_actin_mask(true)
            bf_in = load_input(cfg.canon / sid / f"{sid}_brightfield.tif", BRIGHTFIELD_CHANNEL, args.size)
            bf_pred = bf_model(bf_in[None].to(dev))[0, 0].float().cpu().numpy().astype(np.float64)
            sil_pred = sil(torch.from_numpy(dt.astype("float32"))[None, None].to(dev))[0, 0].float().cpu().numpy().astype(np.float64)
            preds = {"bf_model": bf_pred, "silhouette": sil_pred}
            for mn, mask in (("voi", voi), ("otsu", otsu)):
                for en in ("bf_model", "silhouette"):
                    rows.append({"id": sid, "mask": mn, "entity": en, **metrics(preds[en], true, mask)})
            centers, prof = radial_profile(dt, raw, {"truth": true, "bf_model": bf_pred, "silhouette": sil_pred})
            per_prof.append((sid, centers, prof))
            ratios.append({"id": sid, "truth": cortex_core_ratio(dt, raw, true),
                           "bf_model": cortex_core_ratio(dt, raw, bf_pred),
                           "silhouette": cortex_core_ratio(dt, raw, sil_pred)})
            resid.append({"id": sid,
                          "bf_model": radial_residual_corr(dt, raw, true, bf_pred),
                          "silhouette": radial_residual_corr(dt, raw, true, sil_pred)})

    def agg(mask, entity, metric):
        vals = [r[metric] for r in rows if r["mask"] == mask and r["entity"] == entity and not np.isnan(r[metric])]
        return float(np.mean(vals)) if vals else float("nan")

    def block(mask, title):
        print(f"\n{title}")
        print(f"  {'entity':11} {'Pearson':>8} {'SSIM':>7} {'MAE':>7} {'nRMSE':>7}")
        for en in ("bf_model", "silhouette"):
            print(f"  {en:11} {agg(mask,en,'pearson'):8.3f} {agg(mask,en,'ssim'):7.3f} "
                  f"{agg(mask,en,'mae'):7.3f} {agg(mask,en,'nrmse'):7.3f}")

    block("voi", f"PRIMARY - inside the frozen VOI (mean over {len(va)} held-out):")
    block("otsu", "SENSITIVITY - inside the old Otsu-on-actin mask:")

    print("\npaired per-spheroid  brightfield - silhouette  (Pearson):")
    print(f"  {'id':7} {'voi_bf':>7} {'voi_sil':>7} {'d_voi':>7}   {'otsu_bf':>7} {'otsu_sil':>8} {'d_otsu':>7}")
    dv, do = [], []
    for sid in [r["id"] for r in va]:
        vb = next(r["pearson"] for r in rows if r["id"] == sid and r["mask"] == "voi" and r["entity"] == "bf_model")
        vs = next(r["pearson"] for r in rows if r["id"] == sid and r["mask"] == "voi" and r["entity"] == "silhouette")
        ob = next(r["pearson"] for r in rows if r["id"] == sid and r["mask"] == "otsu" and r["entity"] == "bf_model")
        os_ = next(r["pearson"] for r in rows if r["id"] == sid and r["mask"] == "otsu" and r["entity"] == "silhouette")
        dv.append(vb - vs); do.append(ob - os_)
        print(f"  {sid:7} {vb:7.3f} {vs:7.3f} {vb-vs:+7.3f}   {ob:7.3f} {os_:8.3f} {ob-os_:+7.3f}")
    dv, do = np.array(dv), np.array(do)
    print(f"  {'MEAN':7} {'':7} {'':7} {dv.mean():+7.3f}   {'':7} {'':8} {do.mean():+7.3f}")
    print(f"  {'MEDIAN':7} {'':7} {'':7} {np.median(dv):+7.3f}   {'':7} {'':8} {np.median(do):+7.3f}")

    print(f"\ncortical-to-core actin ratio (cortex {CORTEX} / core {CORE}, inside raw mask):")
    print(f"  {'id':7} {'truth':>7} {'bf_model':>8} {'silhouette':>10}")
    for r in ratios:
        print(f"  {r['id']:7} {r['truth']:7.2f} {r['bf_model']:8.2f} {r['silhouette']:10.2f}")
    for lab, fn in (("MEAN", np.mean), ("MEDIAN", np.median)):
        print(f"  {lab:7} {fn([r['truth'] for r in ratios]):7.2f} {fn([r['bf_model'] for r in ratios]):8.2f} "
              f"{fn([r['silhouette'] for r in ratios]):10.2f}")

    print("\nradial-residual correlation vs truth (non-radial local structure, inside raw mask):")
    print(f"  {'id':7} {'bf_model':>8} {'silhouette':>10}")
    for r in resid:
        print(f"  {r['id']:7} {r['bf_model']:8.3f} {r['silhouette']:10.3f}")
    rb = np.array([r["bf_model"] for r in resid]); rs = np.array([r["silhouette"] for r in resid])
    print(f"  {'MEAN':7} {np.nanmean(rb):8.3f} {np.nanmean(rs):10.3f}")
    print(f"  {'MEDIAN':7} {np.nanmedian(rb):8.3f} {np.nanmedian(rs):10.3f}")
    print(f"  paired bf - silhouette residual-corr: mean {np.nanmean(rb-rs):+.3f}, median {np.nanmedian(rb-rs):+.3f}")

    beats_voi = agg("voi", "bf_model", "pearson") > agg("voi", "silhouette", "pearson")
    beats_otsu = agg("otsu", "bf_model", "pearson") > agg("otsu", "silhouette", "pearson")
    resid_gap = float(np.nanmean(rb - rs))
    cc_truth = float(np.mean([r["truth"] for r in ratios])); cc_bf = float(np.mean([r["bf_model"] for r in ratios]))
    print("\n=== READING (held to tiers; this script does not conclude 'mesh') ===")
    print(f"under VOI:  brightfield {'>' if beats_voi else '<='} silhouette (delta {dv.mean():+.3f}).")
    print(f"under Otsu: brightfield {'>' if beats_otsu else '<='} silhouette (delta {do.mean():+.3f}).")
    print(f"radial-residual corr (beyond-geometry): bf {np.nanmean(rb):.3f} vs silhouette {np.nanmean(rs):.3f} "
          f"(paired {resid_gap:+.3f}).")
    print(f"cortex/core toward truth?  truth {cc_truth:.2f}, bf {cc_bf:.2f} "
          f"({'over-concentrated' if cc_bf > cc_truth else 'not over-concentrated'} at the rim).")
    print("Beyond-geometry recovery is NOT one number. It needs the CONJUNCTION: positive paired")
    print("Otsu-Pearson delta AND positive radial-residual delta AND cortex/core moving toward truth")
    print("AND better inward-of-cortex profile agreement (inspect the plot), consistent across")
    print("spheroids. Any single one alone (least of all Otsu Pearson) does not earn the claim.")

    _save_radial(per_prof, ring_curve, cfg.outputs / f"{run}_radial.png")
    with open(cfg.outputs / f"{run}_metrics.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "mask", "entity", "pearson", "ssim", "mae", "nrmse"])
        for r in rows:
            w.writerow([r["id"], r["mask"], r["entity"],
                        f"{r['pearson']:.4f}", f"{r['ssim']:.4f}", f"{r['mae']:.4f}", f"{r['nrmse']:.4f}"])
    with open(cfg.outputs / f"{run}_diagnostics.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "cc_truth", "cc_bf", "cc_silhouette", "residcorr_bf", "residcorr_silhouette"])
        rmap = {r["id"]: r for r in resid}
        for r in ratios:
            rr = rmap[r["id"]]
            w.writerow([r["id"], f"{r['truth']:.4f}", f"{r['bf_model']:.4f}", f"{r['silhouette']:.4f}",
                        f"{rr['bf_model']:.4f}", f"{rr['silhouette']:.4f}"])
    print(f"\nradial:  {cfg.outputs/(run+'_radial.png')}   (rim at 0 left, core at 1 right)")
    print(f"metrics: {cfg.outputs/(run+'_metrics.csv')}   diagnostics: {cfg.outputs/(run+'_diagnostics.csv')}")


def _save_radial(per_prof, ring_curve, out_path):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    colors = {"truth": "black", "bf_model": "tab:blue", "silhouette": "tab:orange"}
    n = len(per_prof); ncol = 3; nrow = int(np.ceil((n + 1) / ncol))
    fig, ax = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 3.0 * nrow), squeeze=False)
    stack = {k: [] for k in colors}
    for i, (sid, centers, prof) in enumerate(per_prof):
        a = ax[i // ncol][i % ncol]
        for name, c in colors.items():
            a.plot(centers, prof[name], color=c, lw=1.6, label=name)
            stack[name].append(prof[name])
        a.plot(centers, ring_curve, color="grey", lw=1.0, ls=":", label="frozen ring")
        a.axvspan(CORTEX[0], CORTEX[1], color="tab:green", alpha=0.08)
        a.axvspan(CORE[0], CORE[1], color="tab:red", alpha=0.06)
        a.set_title(sid, fontsize=9); a.set_xlim(0, 1); a.set_ylim(0, 1)
        a.set_xlabel("rim -> core", fontsize=8)
        if i == 0:
            a.legend(fontsize=7, loc="upper right")
    a = ax[n // ncol][n % ncol]
    for name, c in colors.items():
        a.plot(per_prof[0][1], np.nanmean(np.vstack(stack[name]), axis=0), color=c, lw=2.0, label=name)
    a.plot(per_prof[0][1], ring_curve, color="grey", lw=1.2, ls=":", label="frozen ring")
    a.axvspan(CORTEX[0], CORTEX[1], color="tab:green", alpha=0.08)
    a.axvspan(CORE[0], CORE[1], color="tab:red", alpha=0.06)
    a.set_title("mean across held-out", fontsize=9, fontweight="bold")
    a.set_xlim(0, 1); a.set_ylim(0, 1); a.set_xlabel("rim -> core", fontsize=8); a.legend(fontsize=7)
    for j in range(n + 1, nrow * ncol):
        ax[j // ncol][j % ncol].axis("off")
    fig.suptitle("Boundary-normalized radial actin profile (inside raw mask): truth vs brightfield vs silhouette",
                 fontsize=10)
    fig.tight_layout(); out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=115); plt.close(fig)


if __name__ == "__main__":
    main()
