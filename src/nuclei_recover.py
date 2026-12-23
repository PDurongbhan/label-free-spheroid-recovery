#!/usr/bin/env python3
r"""
nuclei_recover.py - trains the full-brightfield and the outline-only nuclei models on one fold and
scores them, with two untrained references, on its held-out hMSC sections.

Starts only if nuclei_audit_<holdout>.json is present, approved, not collapsed, and holds the hash that
nuclei_audit.config_hash gives now; sigma is taken from it. The references are the mean nuclei image of
the training sections and blurred brightfield. Scores inside the evaluation region V: conventional
scores, footprint Pearson, and density Pearson at sigma and sigma/2; an undefined score is written NA,
never 0. Saves both models and run_metadata.json under cfg.runs in nuclei_holdout<holdout>_seed<n>_<time>/,
and writes that run name's _{val,density,radial}.png and _metrics.csv. nuclei_crossdate.py imports
NucleiSilhouetteDataset and train_model from here.
Run:  python src/nuclei_recover.py
      python src/nuclei_recover.py --epochs 2      # short trial run
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from scipy.ndimage import gaussian_filter

from dataset import (build_hmsc_loo_splits, load_config, load_channel_intensity,
                     BRIGHTFIELD_CHANNEL, SpheroidDataset, minmax, augment_pair,
                     set_seed)
from model import UNet
from measures import (masks_at, load_input, radial_profile, blurred_bf_baseline,
                      density_map, density_pearson, footprint_pearson, read_frozen_sigma)
import ladder_common as LC
from metrics import otsu_threshold, pearson, metrics
from nuclei_audit import config_hash

HOLDOUT = "2020-06-23"
SIZE = 512
NUCLEI_CHANNEL = "C001"
NRMSE_COLLAPSE_RATIO = 1.25       # full-brightfield over outline-only model, inside V; bounds MAE as well as NRMSE
ENTITIES = ("bf_model", "silhouette", "mean_image", "blurred_bf")


class NucleiSilhouetteDataset(Dataset):
    """(normalised distance transform of the spheroid mask M, nuclei image) pairs for the outline-only model."""
    def __init__(self, records, canon, size=SIZE, augment=False):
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
        tg = load_channel_intensity(self.canon / r["id"] / f"{r['id']}_nuclei.tif", r["target_channel"])
        tg = torch.from_numpy(tg)[None, None]
        tg = F.interpolate(tg, size=(self.size, self.size), mode="area")[0]
        tg = minmax(tg)
        if self.augment:
            dt, tg = augment_pair(dt, tg)
        return dt.float(), tg.float()


def train_model(ds, args, dev, tag):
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
    net.eval()
    return net


def check_gate(cfg, tr, va, holdout):
    path = cfg.outputs / f"nuclei_audit_{holdout}.json"
    if not path.exists():
        raise SystemExit(f"no audit at {path}; run nuclei_audit.py and sign it first")
    audit = json.loads(path.read_text())
    h = config_hash(cfg, tr, va)
    if h != audit.get("config_data_hash"):
        raise SystemExit(f"config/data hash mismatch (now {h}, audit {audit.get('config_data_hash')}): "
                         f"pipeline or data changed since the audit; re-audit before training.")
    if not audit.get("approved"):
        raise SystemExit(f"audit not approved (approved=false in {path.name}); inspect and sign it first.")
    if audit.get("collapse_guard", {}).get("collapsed"):
        raise SystemExit("audit recorded estimator collapse; do not train.")
    sigma = audit.get("density_sigma")
    if sigma is None:
        raise SystemExit("audit sigma is null; cannot proceed.")
    print(f"gate OK: audit approved, hash {h} matches, inherited density sigma = {sigma:.3f}px")
    return float(sigma)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", default=HOLDOUT)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.size = SIZE

    set_seed(args.seed)
    cfg = load_config()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr, va = build_hmsc_loo_splits(cfg.manifest, holdout_date=args.holdout, target_role="nuclei")
    print(f"nuclei recovery | hold out {args.holdout} | train {len(tr)} val {len(va)} | seed {args.seed} | {dev}")
    sigma = check_gate(cfg, tr, va, args.holdout)

    bf_ds = SpheroidDataset(tr, cfg.canon, target_role="nuclei", size=SIZE, augment=True)
    bf_model = train_model(bf_ds, args, dev, "brightfield->nuclei")
    sil_model = train_model(NucleiSilhouetteDataset(tr, cfg.canon, size=SIZE, augment=True), args, dev, "silhouette->nuclei")
    with torch.no_grad():
        acc, n = None, 0
        for _, y in DataLoader(SpheroidDataset(tr, cfg.canon, target_role="nuclei", size=SIZE, augment=False), batch_size=8):
            acc = y.sum(0) if acc is None else acc + y.sum(0); n += y.shape[0]
        mean_nuclei = (acc / n)[0].numpy().astype(np.float64)

    run = f"nuclei_holdout{args.holdout}_seed{args.seed}_{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir = cfg.runs / run; run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(bf_model.state_dict(), run_dir / "bf_model.pt")
    torch.save(sil_model.state_dict(), run_dir / "silhouette_model.pt")
    (run_dir / "run_metadata.json").write_text(json.dumps({
        "run": run, "kind": "nuclei_recovery", "seed": args.seed, "holdout_date": args.holdout,
        "target_channel": NUCLEI_CHANNEL, "density_sigma": sigma,
        "hyperparams": {"epochs": args.epochs, "batch": args.batch, "lr": args.lr, "base": args.base,
                        "size": SIZE, "loss": "L1"},
        "train_ids": [r["id"] for r in tr], "val_ids": [r["id"] for r in va],
    }, indent=2))

    rows, per_prof, montage, dens_panels = [], [], [], []
    with torch.no_grad():
        for rec in va:
            sid = rec["id"]
            bfN = load_channel_intensity(cfg.canon / sid / f"{sid}_brightfield.tif", BRIGHTFIELD_CHANNEL)
            dt, raw, voi = masks_at(bfN, SIZE)
            truth = load_input(cfg.canon / sid / f"{sid}_nuclei.tif", rec["target_channel"], SIZE)[0].numpy().astype(np.float64)
            bf_in = load_input(cfg.canon / sid / f"{sid}_brightfield.tif", BRIGHTFIELD_CHANNEL, SIZE)
            bf_pred = bf_model(bf_in[None].to(dev))[0, 0].float().cpu().numpy().astype(np.float64)
            sil_pred = sil_model(torch.from_numpy(dt.astype("float32"))[None, None].to(dev))[0, 0].float().cpu().numpy().astype(np.float64)
            preds = {"bf_model": bf_pred, "silhouette": sil_pred,
                     "mean_image": mean_nuclei, "blurred_bf": blurred_bf_baseline(bf_in[0].numpy().astype(np.float64), SIZE)}
            row = {"id": sid}
            for en in ENTITIES:
                A = metrics(preds[en], truth, voi)
                fp_r, fp = footprint_pearson(truth, preds[en], voi, sigma)
                row[f"{en}_voi_pearson"] = A["pearson"]; row[f"{en}_voi_ssim"] = A["ssim"]
                row[f"{en}_voi_mae"] = A["mae"]; row[f"{en}_voi_nrmse"] = A["nrmse"]
                row[f"{en}_footprint"] = fp_r
                row[f"{en}_dens_sigma"] = density_pearson(truth, preds[en], voi, sigma)
                row[f"{en}_dens_half"] = density_pearson(truth, preds[en], voi, sigma / 2.0)
            rows.append(row)
            centers, prof = radial_profile(dt, raw, {"truth": density_map(truth, sigma),
                                                     "bf_model": density_map(bf_pred, sigma),
                                                     "silhouette": density_map(sil_pred, sigma)})
            per_prof.append((sid, centers, prof))
            montage.append((sid, bf_in[0].numpy(), truth, bf_pred, sil_pred, voi))
            if len(dens_panels) < 4:
                dens_panels.append((sid, density_map(truth, sigma), density_map(bf_pred, sigma),
                                    density_map(sil_pred, sigma), voi))

    _report(rows, per_prof, sigma, args, cfg, run, montage, dens_panels)


def _paired(rows, key):
    """Per-section full-brightfield minus outline-only score for `key`; a missing score gives NaN."""
    d = []
    for r in rows:
        b, s = r.get(f"bf_model_{key}"), r.get(f"silhouette_{key}")
        d.append(np.nan if (b is None or s is None) else b - s)
    return np.array(d, dtype=float)


def _mean_metric(rows, ent, key):
    vals = [r[f"{ent}_{key}"] for r in rows if r.get(f"{ent}_{key}") is not None]
    return float(np.mean(vals)) if vals else float("nan")


def _report(rows, per_prof, sigma, args, cfg, run, montage, dens_panels):
    def cell(x):
        return " NA " if x is None else f"{x:+.3f}"

    print(f"\n=== NUCLEI RESULT (density is the primary measure; sigma={sigma:.2f}px) ===")
    print("\nA. image-space inside VOI (context, NOT the claim) - mean over held-out:")
    print(f"  {'entity':11} {'Pearson':>8} {'SSIM':>7} {'MAE':>7} {'nRMSE':>7}")
    for en in ENTITIES:
        print(f"  {en:11} {_mean_metric(rows,en,'voi_pearson'):8.3f} {_mean_metric(rows,en,'voi_ssim'):7.3f} "
              f"{_mean_metric(rows,en,'voi_mae'):7.3f} {_mean_metric(rows,en,'voi_nrmse'):7.3f}")

    print("\nB/C. per-spheroid footprint and density Pearson (bf | sil | delta):")
    print(f"  {'id':7} {'fp_bf':>6} {'fp_sil':>6} {'fp_d':>6}   {'dS_bf':>6} {'dS_sil':>6} {'dS_d':>6}   {'dH_d':>6}")
    for r in rows:
        fb, fs = r["bf_model_footprint"], r["silhouette_footprint"]
        sb, ss = r["bf_model_dens_sigma"], r["silhouette_dens_sigma"]
        hb, hs = r["bf_model_dens_half"], r["silhouette_dens_half"]
        fd = None if (fb is None or fs is None) else fb - fs
        sd = None if (sb is None or ss is None) else sb - ss
        hd = None if (hb is None or hs is None) else hb - hs
        print(f"  {r['id']:7} {cell(fb):>6} {cell(fs):>6} {cell(fd):>6}   {cell(sb):>6} {cell(ss):>6} {cell(sd):>6}   {cell(hd):>6}")

    fp_d = _paired(rows, "footprint"); dS_d = _paired(rows, "dens_sigma"); dH_d = _paired(rows, "dens_half")
    na_present = bool(np.isnan(fp_d).any() or np.isnan(dS_d).any() or np.isnan(dH_d).any())

    def frac_pos(d):
        v = d[~np.isnan(d)]
        return float((v > 0).mean()) if v.size else float("nan")
    print(f"\n  footprint delta: mean {np.nanmean(fp_d):+.3f}, positive {frac_pos(fp_d):.0%}")
    print(f"  density(sigma)  : mean {np.nanmean(dS_d):+.3f}, positive {frac_pos(dS_d):.0%}")
    print(f"  density(sigma/2): mean {np.nanmean(dH_d):+.3f}, positive {frac_pos(dH_d):.0%}")

    bf_nrmse, sil_nrmse = _mean_metric(rows, "bf_model", "voi_nrmse"), _mean_metric(rows, "silhouette", "voi_nrmse")
    bf_mae, sil_mae = _mean_metric(rows, "bf_model", "voi_mae"), _mean_metric(rows, "silhouette", "voi_mae")
    collapse = (bf_nrmse > NRMSE_COLLAPSE_RATIO * sil_nrmse) or (bf_mae > NRMSE_COLLAPSE_RATIO * sil_mae)

    c1 = np.nanmean(fp_d) > 0
    c2 = np.nansum(fp_d > 0) >= 4
    c3 = np.nanmean(dS_d) > 0
    c4 = np.nansum(dS_d > 0) >= 5
    c5 = (np.nanmean(dH_d) > 0) and (np.nansum(dH_d > 0) >= 3)
    c6 = not collapse

    def mk(b): return "PASS" if b else "FAIL"
    print("\n=== SIX-CRITERION GATE (density delta is primary) ===")
    print(f"  [1] mean footprint delta > 0            : {mk(c1)}  ({np.nanmean(fp_d):+.3f})")
    print(f"  [2] footprint delta positive >=4/6      : {mk(c2)}  ({int(np.nansum(fp_d>0))}/6)")
    print(f"  [3] mean density delta (sigma) > 0      : {mk(c3)}  ({np.nanmean(dS_d):+.3f})")
    print(f"  [4] density delta (sigma) positive >=5/6: {mk(c4)}  ({int(np.nansum(dS_d>0))}/6)")
    print(f"  [5] density delta (sigma/2) holds       : {mk(c5)}  (mean {np.nanmean(dH_d):+.3f}, {int(np.nansum(dH_d>0))}/6 pos)")
    print(f"  [6] no major VOI MAE/nRMSE collapse     : {mk(c6)}  (bf/sil nRMSE {bf_nrmse:.3f}/{sil_nrmse:.3f}, MAE {bf_mae:.3f}/{sil_mae:.3f})")

    all_pass = c1 and c2 and c3 and c4 and c5 and c6
    both_primary_neg = (not c3) and (not c4) and (not c1) and (not c2)
    if na_present:
        verdict = "MIXED - NA present (undefined metric on at least one specimen); launch nothing."
    elif all_pass:
        verdict = "CLEARS GEOMETRY (provisional) -> eligible for cross-date validation, frozen setup."
    elif both_primary_neg:
        verdict = "DOES NOT CLEAR GEOMETRY -> record nuclei as geometry-limited under this protocol; ladder is actin-only."
    else:
        verdict = "MIXED - criteria conflict (guards and primary disagree); launch nothing."
    print(f"\n  ==> {verdict}")
    if na_present:
        print("      (all available numbers are shown above; the NA is flagged, not hidden.)")

    print("\nD. radial nuclear-signal profile produced (measured signal density, NOT biological cell density).")

    _save_montage(montage, cfg.outputs / f"{run}_val.png")
    _save_density(dens_panels, cfg.outputs / f"{run}_density.png", sigma)
    _save_radial(per_prof, cfg.outputs / f"{run}_radial.png")
    cols = (["id"] + [f"{en}_{k}" for en in ENTITIES for k in
            ("voi_pearson", "voi_ssim", "voi_mae", "voi_nrmse", "footprint", "dens_sigma", "dens_half")])
    with open(cfg.outputs / f"{run}_metrics.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(cols)
        for r in rows:
            w.writerow([r["id"]] + ["NA" if r.get(c) is None else (f"{r[c]:.4f}" if isinstance(r.get(c), float) else r.get(c)) for c in cols[1:]])
    print(f"\nmontage: {cfg.outputs/(run+'_val.png')}   density: {cfg.outputs/(run+'_density.png')}")
    print(f"radial:  {cfg.outputs/(run+'_radial.png')}   metrics: {cfg.outputs/(run+'_metrics.csv')}")


def _save_montage(items, out_path):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    cols = ["brightfield", "nuclei truth", "predicted (brightfield)", "silhouette (geometry)"]
    n = len(items); fig, ax = plt.subplots(n, 4, figsize=(9, 2.3 * n), squeeze=False)
    for i, (sid, bf, truth, bfp, silp, voi) in enumerate(items):
        for j, (img, cm) in enumerate([(LC.st(bf), "gray"), (truth, "magma"), (bfp, "magma"), (silp, "magma")]):
            ax[i][j].imshow(img, cmap=cm, vmin=(None if j == 0 else 0), vmax=(None if j == 0 else 1))
            ax[i][j].contour(voi, [0.5], colors="cyan", linewidths=0.8)
            ax[i][j].set_xticks([]); ax[i][j].set_yticks([])
            if i == 0:
                ax[i][j].set_title(cols[j], fontsize=9)
        ax[i][0].set_ylabel(sid, fontsize=8)
    fig.suptitle("Held-out nuclei recovery (cyan = VOI). Nuclei are scored on density agreement, not pixel match.", fontsize=9)
    fig.tight_layout(); out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=115); plt.close(fig)


def _save_density(panels, out_path, sigma):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    if not panels:
        return
    cols = [f"truth density (s={sigma:.1f})", "brightfield density", "silhouette density"]
    n = len(panels); fig, ax = plt.subplots(n, 3, figsize=(7.5, 2.5 * n), squeeze=False)
    for i, (sid, dt, db, ds, voi) in enumerate(panels):
        for j, img in enumerate([dt, db, ds]):
            ax[i][j].imshow(img, cmap="viridis"); ax[i][j].contour(voi, [0.5], colors="white", linewidths=0.5)
            ax[i][j].set_xticks([]); ax[i][j].set_yticks([])
            if i == 0:
                ax[i][j].set_title(cols[j], fontsize=9)
        ax[i][0].set_ylabel(sid, fontsize=8)
    fig.suptitle("Nuclear-signal density maps (the primary comparison)", fontsize=10)
    fig.tight_layout(); fig.savefig(out_path, dpi=115); plt.close(fig)


def _save_radial(per_prof, out_path):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    colors = {"truth": "black", "bf_model": "tab:blue", "silhouette": "tab:orange"}
    n = len(per_prof); ncol = 3; nrow = int(np.ceil((n + 1) / ncol))
    fig, ax = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 3.0 * nrow), squeeze=False)
    stack = {k: [] for k in colors}
    for i, (sid, centers, prof) in enumerate(per_prof):
        a = ax[i // ncol][i % ncol]
        for name, c in colors.items():
            a.plot(centers, prof[name], color=c, lw=1.6, label=name); stack[name].append(prof[name])
        a.set_title(sid, fontsize=9); a.set_xlim(0, 1); a.set_xlabel("rim -> core", fontsize=8)
        if i == 0:
            a.legend(fontsize=7)
    a = ax[n // ncol][n % ncol]
    for name, c in colors.items():
        a.plot(per_prof[0][1], np.nanmean(np.vstack(stack[name]), axis=0), color=c, lw=2.0, label=name)
    a.set_title("mean across held-out", fontsize=9, fontweight="bold"); a.set_xlim(0, 1)
    a.set_xlabel("rim -> core", fontsize=8); a.legend(fontsize=7)
    for j in range(n + 1, nrow * ncol):
        ax[j // ncol][j % ncol].axis("off")
    fig.suptitle("Radial nuclear-signal density profile (measured signal, NOT biological cell density)", fontsize=10)
    fig.tight_layout(); fig.savefig(out_path, dpi=115); plt.close(fig)


if __name__ == "__main__":
    main()
