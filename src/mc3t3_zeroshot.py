#!/usr/bin/env python3
r"""
mc3t3_zeroshot.py - the two full-brightfield models trained on all hMSC sections, applied to MC3T3-E1
without retraining and scored section by section in the evaluation region V. Trains nothing.

Loads hmsc_{actin,nuclei}_final_all_seed{seed}, written by train_final_models.py, and stops if either is
missing. Each MC3T3-E1 section that pool_records() returns, less those in EXCLUDE_TARGET, is scored at
Step 5 (full brightfield) inside q["voi"]; nuclei use the smoothing scale of read_frozen_sigma(), which
stops if its audit is absent or failed. The summary gives every section and the qc=yes subset.

Writes mc3t3_zeroshot_{actin,nuclei}_per_spheroid.csv, mc3t3_zeroshot_summary.json and
mc3t3_zeroshot_{actin,nuclei}_montage.png.
Run:  python src/train_final_models.py    # first: trains and saves the two models
      python src/mc3t3_zeroshot.py        # then: loads them and scores the MC3T3-E1 sections
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json

import numpy as np
import torch

from dataset import load_config, qc_map, pool_records, seed_suffix
from measures import load_input, cortex_core_ratio
from measures import read_frozen_sigma
import ladder_common as LC
import ladder_eval as LE

SOURCE = "hMSC"
TARGET = "MC3T3-E1"
NO_HOLDOUT = "1900-01-01"   # matches no imaging day, so build_loo_splits holds out nothing
RUNG = "full"
CKPT = {"actin": "hmsc_actin_final_all_seed{seed}", "nuclei": "hmsc_nuclei_final_all_seed{seed}"}
# decided on the inputs alone: MC018 (qc=yes) holds a fragment of a neighbouring spheroid that the manifest
# does not flag as is_crop_split; MC029, MC032 and MC033 are out of focus. Removed from the qc=yes subset too.
EXCLUDE_TARGET = {"MC018", "MC029", "MC032", "MC033"}



def _save_montage(items, out_path, target_role):
    """Saves one row per section: brightfield, ground truth and prediction, each with V outlined in cyan."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

    def st(x):
        lo, hi = np.percentile(x, 1), np.percentile(x, 99)
        return np.clip((x - lo) / (hi - lo + 1e-6), 0, 1)

    cols = ["brightfield + VOI", f"true {target_role}", f"predicted {target_role}"]
    n = len(items)
    fig, ax = plt.subplots(n, 3, figsize=(7.5, 2.4 * n), squeeze=False)
    for i, (sid, qc, bf, true, pred, voi, score) in enumerate(items):
        panels = [(st(bf), "gray", None), (true, "magma", (0, 1)), (pred, "magma", (0, 1))]
        for j, (img, cm, vl) in enumerate(panels):
            if vl:
                ax[i][j].imshow(img, cmap=cm, vmin=vl[0], vmax=vl[1])
            else:
                ax[i][j].imshow(img, cmap=cm)
            ax[i][j].contour(voi, [0.5], colors="cyan", linewidths=1.0)
            ax[i][j].set_xticks([]); ax[i][j].set_yticks([])
            if i == 0:
                ax[i][j].set_title(cols[j], fontsize=9)
        ax[i][0].set_ylabel(f"{sid} ({qc})\n{score}", fontsize=8)
    fig.suptitle(f"hMSC-trained model, zero-shot on MC3T3 {target_role}; cyan = scored VOI", fontsize=10)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=115); plt.close(fig)



def run_actin(cfg, dev, qc, seed):
    net = LE.load_checkpoint(cfg, CKPT["actin"].format(seed=seed), dev,
                             "Run python src/train_final_models.py first.")
    per = []; panels = []
    for rec in pool_records(cfg, TARGET, EXCLUDE_TARGET, "actin"):
        sid = rec["id"]; q = LC.frozen_quantities(cfg, sid, LC.SIZE)
        rung_input = LC.build_rung(RUNG, q)
        truth = load_input(cfg.canon / sid / f"{sid}_actin.tif", rec["target_channel"], LC.SIZE)[0].numpy().astype(np.float64)
        s = LE.score_rung(net, rung_input, q, q["voi"], truth, "actin", dev=dev)
        per.append({"id": sid, "qc": qc.get(sid, "?"),
                    "resid": round(s["local"], 5), "voi_p": round(s["voi_p"], 5),
                    "footprint": round(s["footprint"], 5), "voi_ssim": round(s["voi_ssim"], 4),
                    "voi_mae": round(s["voi_mae"], 4), "voi_nrmse": round(s["voi_nrmse"], 4),
                    "cc_truth": round(cortex_core_ratio(q["S"], q["M"], truth), 4),
                    "cc_pred": round(s["shell_core"], 4)})
        pred = LE.predict(net, rung_input, dev)
        panels.append((sid, qc.get(sid, "?"), q["B"], truth, pred, q["voi"], f"voi_p={s['voi_p']:.2f}"))
    _save_montage(panels, cfg.outputs / f"mc3t3_zeroshot_actin_montage{seed_suffix(seed)}.png", "actin")
    return per


def run_nuclei(cfg, dev, qc, sigma, seed):
    net = LE.load_checkpoint(cfg, CKPT["nuclei"].format(seed=seed), dev,
                             "Run python src/train_final_models.py first.")
    per = []; panels = []
    for rec in pool_records(cfg, TARGET, EXCLUDE_TARGET, "nuclei"):
        sid = rec["id"]; q = LC.frozen_quantities(cfg, sid, LC.SIZE)
        rung_input = LC.build_rung(RUNG, q)
        truth = load_input(cfg.canon / sid / f"{sid}_nuclei.tif", rec["target_channel"], LC.SIZE)[0].numpy().astype(np.float64)
        s = LE.score_rung(net, rung_input, q, q["voi"], truth, "nuclei", sigma=sigma, dev=dev)
        per.append({"id": sid, "qc": qc.get(sid, "?"),
                    "dres": round(s["local"], 5), "rawres": round(s["raw_residual"], 5),
                    "dS": round(s["global_agreement"], 5), "dH": round(s["density_half"], 5),
                    "footprint": round(s["footprint"], 5), "voi_nrmse": round(s["voi_nrmse"], 4),
                    "cc_truth": round(cortex_core_ratio(q["S"], q["M"], truth), 4),
                    "cc_pred": round(s["shell_core"], 4)})
        pred = LE.predict(net, rung_input, dev)
        panels.append((sid, qc.get(sid, "?"), q["B"], truth, pred, q["voi"], f"dS={s['global_agreement']:.2f}"))
    _save_montage(panels, cfg.outputs / f"mc3t3_zeroshot_nuclei_montage{seed_suffix(seed)}.png", "nuclei")
    return per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0,
                    help="which seed's source checkpoints to score")
    args = ap.parse_args()
    sfx = seed_suffix(args.seed)
    cfg = load_config()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sigma, _ = read_frozen_sigma(cfg)
    qc = qc_map(cfg)

    ameta = cfg.runs / CKPT["actin"].format(seed=args.seed) / "run_metadata.json"
    if not ameta.exists():
        raise SystemExit(f"REQUIRED CHECKPOINT MISSING: {cfg.runs / CKPT['actin'].format(seed=args.seed)}/model.pt\n"
                         "  Run Step A first:  python src/train_final_models.py")
    n_src = json.loads(ameta.read_text()).get("n_train", "?")
    n_tgt = len(pool_records(cfg, TARGET, EXCLUDE_TARGET, "actin"))

    print(f"MC3T3 ZERO-SHOT - hMSC -> MC3T3, cross-cell-type transfer (Step B, inference only) | {dev} | rung {RUNG} | mask q['voi']")
    print(f"final source models trained on {n_src} hMSC core (Step A); applied to {n_tgt} MC3T3 zero-shot specimens\n")

    actin = run_actin(cfg, dev, qc, args.seed)
    nuclei = run_nuclei(cfg, dev, qc, sigma, args.seed)

    A_COLS = ["id","qc","resid","voi_p","footprint","voi_ssim","voi_mae","voi_nrmse","cc_truth","cc_pred"]
    N_COLS = ["id","qc","dres","rawres","dS","dH","footprint","voi_nrmse","cc_truth","cc_pred"]
    LE.write_csv(cfg.outputs / f"mc3t3_zeroshot_actin_per_spheroid{sfx}.csv", A_COLS, actin)
    LE.write_csv(cfg.outputs / f"mc3t3_zeroshot_nuclei_per_spheroid{sfx}.csv", N_COLS, nuclei)

    yes = lambda rows: [r for r in rows if r["qc"] == "yes"]
    summary = {
        "stage": "mc3t3_zeroshot", "direction": "hMSC->MC3T3", "rung": RUNG,
        "n_source_hmsc": n_src, "n_target_mc3t3": n_tgt, "sigma": sigma,
        "source_checkpoints": {k: str(cfg.runs / v.format(seed=args.seed) / "model.pt") for k, v in CKPT.items()},
        "mask": "q['voi'] (dilated)", "scale_bars": "untouched (background, spheroid-masked)",
        "framing": "transfer relative to established in-domain range; not a causal cell-type degradation estimate",
        "actin_full": LE.summarise(actin, ["resid","voi_p","footprint","voi_nrmse","cc_pred"]),
        "actin_yes_subset":  LE.summarise(yes(actin), ["resid","voi_p","footprint","voi_nrmse","cc_pred"]),
        "nuclei_full": LE.summarise(nuclei, ["dres","dS","dH","footprint","voi_nrmse","cc_pred"]),
        "nuclei_yes_subset":  LE.summarise(yes(nuclei), ["dres","dS","dH","footprint","voi_nrmse","cc_pred"]),
        "note": "in-domain comparator = Blocks 1-3 cross-date hMSC results (established source benchmark)",
    }
    (cfg.outputs / f"mc3t3_zeroshot_summary{sfx}.json").write_text(json.dumps(summary, indent=2))

    def line(tag, s15, s10, keys):
        print(f"  {tag} (full {s15[keys[0]]['n']}):", "  ".join(f"{k} {s15[k]['mean']:+.3f}" for k in keys))
        print(f"  {tag} (yes {s10[keys[0]]['n']}):  ", "  ".join(f"{k} {s10[k]['mean']:+.3f}" for k in keys))
    print("=== ACTIN zero-shot on MC3T3 ===")
    line("actin", summary["actin_full"], summary["actin_yes_subset"], ["resid","voi_p","footprint","cc_pred"])
    print(f"    truth cc mean {np.mean([r['cc_truth'] for r in actin]):.2f}")
    print("=== NUCLEI zero-shot on MC3T3 ===")
    line("nuclei", summary["nuclei_full"], summary["nuclei_yes_subset"], ["dres","dS","footprint","cc_pred"])
    print(f"    truth cc mean {np.mean([r['cc_truth'] for r in nuclei]):.2f}")
    print(f"\n  outputs: mc3t3_zeroshot_{{actin,nuclei}}_per_spheroid{sfx}.csv / _summary{sfx}.json / _{{actin,nuclei}}_montage{sfx}.png")
    print("  (read relative to the in-domain range from Blocks 1-3; transfer, not causal degradation)")


if __name__ == "__main__":
    main()
