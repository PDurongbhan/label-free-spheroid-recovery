#!/usr/bin/env python3
r"""
prediction_montage.py - montages of brightfield, ground truth and predictions for every scored section.

Scores saved models and trains nothing. Each hMSC section is predicted by the cross-validation model that
held out its own imaging day; MC3T3-E1 and ATDC5 sections by the models trained on all hMSC sections.
A row shows brightfield, ground truth, the full-brightfield and the outline-only prediction, each image
stretched to its own 1st-99th percentile with the mask outlined, and beside it the shell-to-core ratio,
residual correlation, Pearson correlation and SSIM. Scores use the spheroid mask M for actin in hMSC and
the evaluation region V otherwise.
Writes prediction_montage_{role}_{group}_{k}.png, six sections per file, and
prediction_collage_{role}_{group}.png, ground truth above prediction for every section.
Run:  python src/prediction_montage.py
      python src/prediction_montage.py --role actin --groups mc3t3 atdc5
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse

import numpy as np
import torch

from dataset import build_hmsc_loo_splits, cohort_records, load_config, seed_suffix
from measures import load_input, cortex_core_ratio
from measures import read_frozen_sigma
from model import UNet
import ladder_common as LC
import ladder_eval as LE

FOLDS = ["2020-06-20", "2020-06-23", "2020-06-25", "2020-06-27", "2020-06-30", "2020-07-02"]
FOLD_CKPT = "hmsc_{role}_ladder_{date}_{rung}_seed{seed}"
ALL_CKPT = {"full": "hmsc_{role}_final_all_seed{seed}",
            "geometry_only": "hmsc_{role}_geom_all_seed{seed}"}
PER_FILE = 6


def _load(cfg, name, dev):
    d = cfg.runs / name
    if not (d / "model.pt").exists():
        raise SystemExit(f"checkpoint missing: {d}")
    net = UNet(base=32)
    net.load_state_dict(torch.load(d / "model.pt", map_location=dev))
    return net.to(dev).eval()


def _mask(q, role, group):
    if group != "hmsc":
        return q["voi"]
    return q["voi"] if role == "nuclei" else q["M"]


def one(cfg, rec, nets, role, group, sigma, dev):
    sid = rec["id"]
    q = LC.frozen_quantities(cfg, sid, LC.SIZE)
    truth = load_input(cfg.canon / sid / f"{sid}_{role}.tif",
                       rec["target_channel"], LC.SIZE)[0].numpy().astype(np.float64)
    voi = _mask(q, role, group)
    s5 = LE.score_rung(nets["full"], LC.build_rung("full", q), q, voi, truth, role,
                       sigma=sigma, dev=dev)
    s1 = LE.score_rung(nets["geometry_only"], LC.build_rung("geometry_only", q), q, voi, truth,
                       role, sigma=sigma, dev=dev)
    return {"id": sid, "q": q, "truth": truth, "p5": s5["pred"], "p1": s1["pred"],
            "cc_truth": float(cortex_core_ratio(q["S"], q["M"], truth)),
            "cc5": s5["shell_core"], "resid5": s5["local"], "resid1": s1["local"],
            "pearson": s5["voi_p"], "ssim": s5["voi_ssim"]}


def montage(cfg, items, role, group, sfx):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cmap = "magma" if role == "actin" else "cividis"
    cols = ["brightfield", f"{role} truth", "prediction (full input)", "prediction (geometry only)"]
    for k in range(0, len(items), PER_FILE):
        chunk = items[k:k + PER_FILE]
        fig, ax = plt.subplots(len(chunk), 4, figsize=(10.4, 2.6 * len(chunk)), squeeze=False)
        for i, it in enumerate(chunk):
            q = it["q"]
            for j, (img, cm) in enumerate(((q["B"], "gray"), (it["truth"], cmap),
                                           (it["p5"], cmap), (it["p1"], cmap))):
                b = ax[i][j]
                b.imshow(LC.stretch(img), cmap=cm, vmin=0, vmax=1)
                b.contour(q["M"], [0.5], colors="cyan", linewidths=0.7)
                b.set_xticks([]); b.set_yticks([])
                if i == 0:
                    b.set_title(cols[j], fontsize=9)
            ax[i][0].set_ylabel(
                f"{it['id']}\ncc {it['cc_truth']:.2f} -> {it['cc5']:.2f}\n"
                f"r {it['resid5']:+.2f} (geom {it['resid1']:+.2f})\n"
                f"Pearson {it['pearson']:.2f}  SSIM {it['ssim']:.2f}", fontsize=7)
        fig.suptitle(f"{group} {role}: truth, full-input prediction, geometry-only prediction. "
                     f"cyan = mask.\nConventional scores printed per row.", fontsize=10)
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        fig.savefig(cfg.outputs / f"prediction_montage_{role}_{group}_{k // PER_FILE + 1}{sfx}.png",
                    dpi=110)
        plt.close(fig)


def collage(cfg, items, role, group, sfx, ncol=6):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cmap = "magma" if role == "actin" else "cividis"
    nrow = int(np.ceil(len(items) / ncol))
    fig, ax = plt.subplots(2 * nrow, ncol, figsize=(2.0 * ncol, 2.2 * 2 * nrow), squeeze=False)
    for k, it in enumerate(items):
        rr, cc = divmod(k, ncol)
        for band, (img, lbl) in enumerate(((it["truth"], "truth"), (it["p5"], "pred"))):
            b = ax[2 * rr + band][cc]
            b.imshow(LC.stretch(img), cmap=cmap, vmin=0, vmax=1)
            b.contour(it["q"]["M"], [0.5], colors="cyan", linewidths=0.6)
            b.set_xticks([]); b.set_yticks([])
            b.set_title(f"{it['id']} {lbl}  cc "
                        f"{it['cc_truth'] if band == 0 else it['cc5']:.2f}", fontsize=6.5)
    for k in range(len(items), nrow * ncol):
        rr, cc = divmod(k, ncol)
        ax[2 * rr][cc].axis("off"); ax[2 * rr + 1][cc].axis("off")
    fig.suptitle(f"{group} {role}: truth above full-input prediction, cyan = mask", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(cfg.outputs / f"prediction_collage_{role}_{group}{sfx}.png", dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=["actin", "nuclei", "both"], default="both")
    ap.add_argument("--groups", nargs="*", default=["hmsc", "mc3t3", "atdc5"])
    ap.add_argument("--seed", type=int, default=0,
                    help="which seed's checkpoints to render")
    args = ap.parse_args()
    sfx = seed_suffix(args.seed)

    cfg = load_config()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sigma, _ = read_frozen_sigma(cfg)
    roles = ("actin", "nuclei") if args.role == "both" else (args.role,)

    print("PREDICTION MONTAGES - scoring only, no training")
    print("  in-domain specimens are out of fold; transfer uses the all-30 models\n")

    for role in roles:
        for group in args.groups:
            items = []
            if group == "hmsc":
                for date in FOLDS:
                    nets = {r: _load(cfg, FOLD_CKPT.format(role=role, date=date, rung=r, seed=args.seed), dev)
                            for r in ("full", "geometry_only")}
                    _, val = build_hmsc_loo_splits(cfg.manifest, holdout_date=date,
                                                   target_role=role)
                    for rec in val:
                        items.append(one(cfg, rec, nets, role, group, sigma, dev))
            else:
                nets = {r: _load(cfg, ALL_CKPT[r].format(role=role, seed=args.seed), dev)
                        for r in ("full", "geometry_only")}
                for rec in cohort_records(cfg, group, role):
                    items.append(one(cfg, rec, nets, role, group, sigma, dev))

            montage(cfg, items, role, group, sfx)
            collage(cfg, items, role, group, sfx)
            cc_t = np.median([it["cc_truth"] for it in items])
            cc_5 = np.median([it["cc5"] for it in items])
            print(f"  {role:6} {group:6} n={len(items):2}  cc truth {cc_t:6.2f} -> pred {cc_5:6.2f}  "
                  f"resid {np.median([it['resid5'] for it in items]):+.3f}  "
                  f"Pearson {np.median([it['pearson'] for it in items]):.2f}  "
                  f"SSIM {np.median([it['ssim'] for it in items]):.2f}")

    print(f"\n  outputs: prediction_montage_{{role}}_{{group}}_{{n}}{sfx}.png, "
          f"prediction_collage_{{role}}_{{group}}{sfx}.png")
    print("  the collage is the scanning view; the montage carries the geometry arm and the scores")


if __name__ == "__main__":
    main()
