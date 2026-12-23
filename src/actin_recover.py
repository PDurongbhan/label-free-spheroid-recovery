#!/usr/bin/env python3
r"""
actin_recover.py - one fold of the actin cross-validation with one imaging day held out: the U-Net trained on
brightfield, and two baselines, scored on the held-out sections.

The evaluation region from compute_voi of masks.py uses brightfield alone and masks the ground truth, the
prediction and both baselines alike: the mean training image, and a blurred, renormalised brightfield. The
same predictions are scored again inside an Otsu mask of the ground truth. Saves model.pt and
run_metadata.json under runs_dir/hmsc_actin_holdout<date>_seed<n>_<time> before scoring, then writes
<run>_metrics.csv and <run>_val.png.

    python src/actin_recover.py
    python src/actin_recover.py --holdout 2020-06-27 --epochs 600
    python src/actin_recover.py --size 512
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")   # must precede torch/numpy/scipy import

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import (build_hmsc_loo_splits, SpheroidDataset, load_config, image_hw,
                     load_channel_intensity, BRIGHTFIELD_CHANNEL, set_seed)
from model import UNet
from masks import compute_voi
from metrics import metrics, otsu_actin_mask
from measures import blurred_bf_baseline


def _resize_mask(m, size):
    if m.shape[0] == size:
        return m
    return np.asarray(Image.fromarray((m.astype(np.uint8) * 255)).resize((size, size))) > 127


ENTITIES = ("model", "mean_image", "blurred_bf")
MASKS = ("voi", "otsu")


def save_montage(items, out_path):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

    def st(x):
        lo, hi = np.percentile(x, 1), np.percentile(x, 99)
        return np.clip((x - lo) / (hi - lo + 1e-6), 0, 1)

    cols = ["brightfield + VOI", "true actin", "predicted actin", "mean-image", "blurred-bf"]
    n = len(items)
    fig, ax = plt.subplots(n, 5, figsize=(11, 2.3 * n))
    if n == 1:
        ax = ax[None, :]
    for i, (sid, bf, true, pred, meanb, blurb, voi, rp) in enumerate(items):
        panels = [(st(bf), "gray", None), (true, "magma", (0, 1)), (pred, "magma", (0, 1)),
                  (meanb, "magma", (0, 1)), (blurb, "magma", (0, 1))]
        for j, (img, cm, vl) in enumerate(panels):
            if vl:
                ax[i, j].imshow(img, cmap=cm, vmin=vl[0], vmax=vl[1])
            else:
                ax[i, j].imshow(img, cmap=cm)
            ax[i, j].contour(voi, [0.5], colors="cyan", linewidths=1.0)
            ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
            if i == 0:
                ax[i, j].set_title(cols[j], fontsize=9)
        ax[i, 0].set_ylabel(f"{sid}\nVOI r={rp:.2f}", fontsize=8)
    fig.suptitle("Held-out predictions; cyan = frozen VOI = the region every metric is scored in", fontsize=10)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", default="2020-06-23", help="experiment date to hold out")
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--base", type=int, default=32, help="U-Net base channel width")
    ap.add_argument("--size", type=int, default=256, help="square size images are resized to")
    ap.add_argument("--seed", type=int, default=0, help="RNG seed for a reproducible run")
    args = ap.parse_args()

    set_seed(args.seed)
    cfg = load_config()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu":
        print("WARNING: CUDA not available; CPU training will be slow.")

    tr, va = build_hmsc_loo_splits(cfg.manifest, holdout_date=args.holdout)
    print(f"fold: hold out {args.holdout}  |  train {len(tr)}  val {len(va)}  "
          f"|  size {args.size}  seed {args.seed}  |  device {dev}")

    train_ds = SpheroidDataset(tr, cfg.canon, target_role="actin", size=args.size, augment=True)
    val_ds = SpheroidDataset(va, cfg.canon, target_role="actin", size=args.size, augment=False)
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=1, shuffle=False)

    net = UNet(base=args.base).to(dev)
    print(f"UNet params: {sum(p.numel() for p in net.parameters())/1e6:.2f}M")
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    lossfn = torch.nn.L1Loss()

    with torch.no_grad():
        acc, n = None, 0
        for _, y in DataLoader(SpheroidDataset(tr, cfg.canon, size=args.size, augment=False), batch_size=8):
            acc = y.sum(0) if acc is None else acc + y.sum(0)
            n += y.shape[0]
        mean_actin = (acc / n)[0].numpy().astype(np.float64)

    def amp_ctx():
        from contextlib import nullcontext
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16) if dev == "cuda" else nullcontext()

    for ep in range(1, args.epochs + 1):
        net.train(); tl, nb = 0.0, 0
        for x, y in train_dl:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            with amp_ctx():
                loss = lossfn(net(x), y)
            loss.backward(); opt.step()
            tl += loss.item() * x.shape[0]; nb += x.shape[0]
        if ep == 1 or ep % 20 == 0:
            net.eval(); vl, nv = 0.0, 0
            with torch.no_grad():
                for x, y in val_dl:
                    x, y = x.to(dev), y.to(dev)
                    vl += lossfn(net(x), y).item() * x.shape[0]; nv += x.shape[0]
            print(f"  epoch {ep:4d}   train L1 {tl/nb:.4f}   val L1 {vl/nv:.4f}")

    run = f"hmsc_actin_holdout{args.holdout}_seed{args.seed}_{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir = cfg.runs / run; run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), run_dir / "model.pt")
    print(f"checkpoint saved: {run_dir/'model.pt'}")

    def _sizes(recs):
        return {r["id"]: {"native_hw": list(image_hw(cfg.canon / r["id"] / f"{r['id']}_brightfield.tif")),
                          "resize_factor": round(image_hw(cfg.canon / r["id"] / f"{r['id']}_brightfield.tif")[0] / args.size, 3)}
                for r in recs}
    meta = {
        "run": run, "seed": args.seed, "holdout_date": args.holdout,
        "hyperparams": {"epochs": args.epochs, "batch": args.batch, "lr": args.lr, "base": args.base,
                        "size": args.size, "loss": "L1", "normalisation": "per_image_minmax",
                        "eval_mask": "frozen_brightfield_VOI", "sensitivity_mask": "otsu_on_actin",
                        "baselines": ["mean_image", "blurred_bf"]},
        "train_ids": [r["id"] for r in tr], "val_ids": [r["id"] for r in va],
        "native_sizes": {"train": _sizes(tr), "val": _sizes(va)},
    }
    (run_dir / "run_metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"metadata saved: {run_dir/'run_metadata.json'}")

    net.eval(); rows, montage = [], []
    with torch.no_grad():
        for rec, (x, y) in zip(va, val_dl):
            pred = net(x.to(dev))[0, 0].float().cpu().numpy().astype(np.float64)
            true = y[0, 0].numpy().astype(np.float64)
            bf = x[0, 0].numpy().astype(np.float64)
            # compute_voi returns V at 256 pixels whatever --size is; it is resized to the model size here
            bfN = load_channel_intensity(cfg.canon / rec["id"] / f"{rec['id']}_brightfield.tif", BRIGHTFIELD_CHANNEL)
            _, voi256, _ = compute_voi(bfN)
            voi = _resize_mask(voi256, args.size)
            otsu = otsu_actin_mask(true)
            preds = {"model": pred, "mean_image": mean_actin, "blurred_bf": blurred_bf_baseline(bf, args.size)}
            masks = {"voi": voi, "otsu": otsu}
            for mn in MASKS:
                for en in ENTITIES:
                    rows.append({"id": rec["id"], "mask": mn, "entity": en, **metrics(preds[en], true, masks[mn])})
            montage.append((rec["id"], bf, true, pred, preds["mean_image"], preds["blurred_bf"],
                            voi, metrics(pred, true, voi)["pearson"]))

    def agg(mask, entity, metric):
        vals = [r[metric] for r in rows if r["mask"] == mask and r["entity"] == entity and not np.isnan(r[metric])]
        return float(np.mean(vals)) if vals else float("nan")

    def block(mask, title):
        print(f"\n{title}")
        print(f"  {'entity':11} {'Pearson':>8} {'SSIM':>7} {'MAE':>7} {'nRMSE':>7}")
        for en in ENTITIES:
            print(f"  {en:11} {agg(mask,en,'pearson'):8.3f} {agg(mask,en,'ssim'):7.3f} "
                  f"{agg(mask,en,'mae'):7.3f} {agg(mask,en,'nrmse'):7.3f}")

    block("voi", f"PRIMARY - scored inside the frozen brightfield VOI (mean over {len(va)} held-out):")
    block("otsu", "SENSITIVITY - same predictions, old Otsu-on-actin mask (isolates the mask swap):")

    mr, mir, bbr = agg("voi", "model", "pearson"), agg("voi", "mean_image", "pearson"), agg("voi", "blurred_bf", "pearson")
    beats = mr > mir and mr > bbr
    print("\n" + (f"under the VOI, model beats both baselines on Pearson "
                  f"(model {mr:.3f} vs mean {mir:.3f}, blurred-bf {bbr:.3f})."
                  if beats else
                  f"under the VOI, model does NOT beat both baselines on Pearson "
                  f"(model {mr:.3f}, mean {mir:.3f}, blurred-bf {bbr:.3f}); read the montage before trusting."))
    print(f"mask-swap effect on model Pearson: otsu {agg('otsu','model','pearson'):.3f} -> "
          f"voi {mr:.3f}  (delta {mr - agg('otsu','model','pearson'):+.3f}); reported, not steered.")

    save_montage(montage, cfg.outputs / f"{run}_val.png")
    with open(cfg.outputs / f"{run}_metrics.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "mask", "entity", "pearson", "ssim", "mae", "nrmse"])
        for r in rows:
            w.writerow([r["id"], r["mask"], r["entity"],
                        f"{r['pearson']:.4f}", f"{r['ssim']:.4f}", f"{r['mae']:.4f}", f"{r['nrmse']:.4f}"])

    print(f"\nmontage: {cfg.outputs/(run+'_val.png')}   (cyan VOI = scored region on every panel)")
    print(f"metrics: {cfg.outputs/(run+'_metrics.csv')}   (long format: mask=voi|otsu, entity=model|mean_image|blurred_bf)")


if __name__ == "__main__":
    main()
