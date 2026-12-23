#!/usr/bin/env python3
r"""
gridding_check.py - images and radial power spectra that show whether the compact networks produce gridding.

For the first --n held-out sections of one fold (--fold), shows ground truth and the predictions of the
all-hMSC U-Net, the linear model (ridge regression, refitted here, since it saves no checkpoint) and the
compact networks at maximum dilation 1 and 64, with the radially averaged power spectrum of each beneath.
A lattice of period p shows as a peak near 1/p. Stops if a saved model is missing.
Writes gridding_check_{role}.png and gridding_spectra_{role}_per_spheroid.csv, one row per section,
series and frequency bin.
Run:  python src/gridding_check.py                          # actin, the 2020-06-23 fold, three sections
      python src/gridding_check.py --role nuclei --n 4
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import csv
import json

import numpy as np
import torch

from dataset import build_hmsc_loo_splits, build_loo_splits, load_config, seed_suffix
from measures import load_input
from model import UNet
import ladder_common as LC
from dilated_stack import DilatedStack, CHANNELS
import ridge_baseline as RB

HOLDOUT = "2020-06-23"
NO_HOLDOUT = "1900-01-01"
FINAL = {"actin": "hmsc_actin_final_all_seed{seed}", "nuclei": "hmsc_nuclei_final_all_seed{seed}"}
DILATIONS = [1, 64]          # 1 is the control; 64 is the largest of dilated_stack.DILATIONS


def _load_unet(cfg, name, dev):
    d = cfg.runs / name
    if not (d / "model.pt").exists():
        raise SystemExit(f"MISSING: {d/'model.pt'}")
    base = 32
    m = d / "run_metadata.json"
    if m.exists():
        base = json.loads(m.read_text()).get("hyperparams", {}).get("base", 32)
    net = UNet(base=base); net.load_state_dict(torch.load(d / "model.pt", map_location=dev))
    return net.to(dev).eval()


def _load_dilated(cfg, D, role, dev, seed):
    d = cfg.runs / f"dilated_d{D}_c{CHANNELS}_{role}_all30_r5_seed{seed}"
    if not (d / "model.pt").exists():
        raise SystemExit(f"MISSING: {d/'model.pt'}\n  run dilated_arm.py first")
    net = DilatedStack(max_dilation=D)
    net.load_state_dict(torch.load(d / "model.pt", map_location=dev))
    return net.to(dev).eval()


def _predict(net, q, dev):
    with torch.no_grad():
        x = torch.from_numpy(LC.build_rung("full", q).astype("float32"))[None, None].to(dev)
        return net(x)[0, 0].float().cpu().numpy().astype(np.float64)


def radial_spectrum(img, mask, nbins=120):
    """Radially averaged power spectrum of the image inside the mask, divided by its maximum."""
    a = np.where(mask, img, 0.0)
    a = a - a[mask].mean()
    F = np.abs(np.fft.fftshift(np.fft.fft2(a))) ** 2
    h, w = F.shape
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt((yy - h / 2) ** 2 + (xx - w / 2) ** 2)
    rb = np.clip((r / (min(h, w) / 2) * nbins).astype(int), 0, nbins - 1)
    prof = np.array([F[rb == b].mean() if (rb == b).any() else 0.0 for b in range(nbins)])
    freq = np.linspace(0, 0.5, nbins)          # cycles per pixel
    return freq, prof / (prof.max() + 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=["actin", "nuclei"], default="actin")
    ap.add_argument("--n", type=int, default=3, help="how many held-out specimens")
    ap.add_argument("--fold", type=str, default=HOLDOUT)
    ap.add_argument("--seed", type=int, default=0,
                    help="which seed's checkpoints to compare")
    args = ap.parse_args()
    sfx = seed_suffix(args.seed)

    cfg = load_config()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    role = args.role

    _, val = build_hmsc_loo_splits(cfg.manifest, holdout_date=args.fold, target_role=role)
    recs = val[:args.n]

    print(f"GRIDDING CHECK - {role}, fold {args.fold}, {len(recs)} specimen(s) | {dev}")
    print("  columns: truth | U-Net | ridge | dilated d1 (RF 19) | dilated d64 (RF 259)")
    print("  d1 is the control: gridding cannot arise at that receptive field.\n")

    unet = _load_unet(cfg, FINAL[role].format(seed=args.seed), dev)
    dils = {D: _load_dilated(cfg, D, role, dev, args.seed) for D in DILATIONS}
    src, _ = build_loo_splits(cfg.manifest, cell_type="hMSC", holdout_date=NO_HOLDOUT, target_role=role)
    print("  refitting ridge inline (it saves no checkpoint)...")
    ridge = RB.fit_ridge(cfg, src, "full", role)

    rows = []
    for rec in recs:
        sid = rec["id"]
        q = LC.frozen_quantities(cfg, sid, LC.SIZE)
        truth = load_input(cfg.canon / sid / f"{sid}_{role}.tif",
                           rec["target_channel"], LC.SIZE)[0].numpy().astype(np.float64)
        _, r_pred = RB.predict(cfg, ridge, sid, "full")
        preds = [("truth", truth), ("U-Net", _predict(unet, q, dev)), ("ridge", r_pred)]
        for D in DILATIONS:
            preds.append((f"dilated d{D}", _predict(dils[D], q, dev)))
        rows.append((sid, q["M"], preds))
        print(f"    {sid} done")

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ncol = len(rows[0][2])
    fig, ax = plt.subplots(len(rows) + 1, ncol, figsize=(2.5 * ncol, 2.6 * len(rows) + 3.0),
                           squeeze=False)
    for i, (sid, M, preds) in enumerate(rows):
        for j, (name, img) in enumerate(preds):
            b = ax[i][j]
            b.imshow(LC.st(img), cmap="magma", vmin=0, vmax=1)
            b.contour(M, [0.5], colors="cyan", linewidths=0.5)
            b.set_xticks([]); b.set_yticks([])
            if i == 0:
                b.set_title(name, fontsize=9)
        ax[i][0].set_ylabel(sid, fontsize=8)

    sf = cfg.outputs / f"gridding_spectra_{role}_per_spheroid{sfx}.csv"
    n_bins = 0
    with sf.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["target", "id", "series", "frequency_cycles_px", "power_normalised"])
        for sid, M, preds in rows:
            for name, img in preds:
                f, p = radial_spectrum(img, M)
                n_bins = len(f)
                for fq, pw in zip(f, p):
                    w.writerow([role, sid, name, f"{fq:.6f}", f"{pw:.8g}"])
    print(f"  wrote {sf.name}: {len(rows)} specimens x {ncol} series x {n_bins} bins")

    for j in range(ncol):
        b = ax[len(rows)][j]
        for (sid, M, preds) in rows:
            f, p = radial_spectrum(preds[j][1], M)
            b.plot(f, p, linewidth=0.9)
        b.set_yscale("log"); b.set_ylim(1e-6, 1.5)
        b.set_xlabel("cycles/px", fontsize=7)
        b.tick_params(labelsize=6)
        if j == 0:
            b.set_ylabel("radial power\n(normalised)", fontsize=7)
        b.set_title("spectrum", fontsize=7)

    fig.suptitle(f"gridding check - {role}, fold {args.fold}. A dilation lattice would appear as a bump in "
                 f"the d64 spectrum\nabsent from d1 and truth. Images are 1-99 percentile stretched.",
                 fontsize=9)
    fig.tight_layout()
    out = cfg.outputs / f"gridding_check_{role}{sfx}.png"
    fig.savefig(out, dpi=140); plt.close(fig)

    print(f"\n  wrote {out.name}")
    print("  READ: compare the d64 spectrum against d1 and truth. A bump present only in d64 is a")
    print("  dilation lattice and would qualify the series' top point. No bump means the cycling schedule")
    print("  worked and the series stands as reported.")


if __name__ == "__main__":
    main()
