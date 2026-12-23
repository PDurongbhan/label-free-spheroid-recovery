#!/usr/bin/env python3
r"""
train_geometry_nuclei.py - trains and saves the outline-only nuclei model on all hMSC sections, the
counterpart of the full-brightfield model of train_final_models.py.

The input is Step 1 of the input series, build_rung("geometry_only", q): the distance transform inside the
spheroid outline found in brightfield, zero outside it, with no fluorescence. Trained with train_rung() on
every hMSC section that build_loo_splits() admits, for --epochs at --seed (default: the configured seed).
It saves over a model of the same name, a short --epochs run included.

Writes cfg.runs/hmsc_nuclei_geom_all_seed{seed}/model.pt and run_metadata.json.
Run:  python src/train_geometry_nuclei.py                 # train + save (~10 min)
      python src/train_geometry_nuclei.py --epochs 2      # short trial run; it saves over the saved model
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
from types import SimpleNamespace

import torch

from dataset import build_loo_splits, load_config, NO_HOLDOUT
import ladder_common as LC
from ladder_train_common import train_rung

SOURCE = "hMSC"
RUNG = "geometry_only"
TARGET_ROLE = "nuclei"
RUN_NAME = "hmsc_nuclei_geom_all_seed{seed}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--seed", type=int, default=None, help="default: the configured seed")
    args = ap.parse_args()

    cfg = load_config()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    seed = cfg.seed if args.seed is None else args.seed
    hp = SimpleNamespace(epochs=args.epochs, batch=16, lr=1e-3, base=32, seed=seed)
    print(f"GEOMETRY FIT (nuclei) - all-hMSC silhouette/r1 comparator | {dev} | rung {RUNG} | epochs {hp.epochs}")

    train, val = build_loo_splits(cfg.manifest, cell_type=SOURCE, holdout_date=NO_HOLDOUT, target_role=TARGET_ROLE)
    assert len(val) == 0, f"expected empty holdout, got {len(val)}"
    qtr = {r["id"]: LC.frozen_quantities(cfg, r["id"], LC.SIZE) for r in train}
    net, init_hash, rng_start = train_rung(cfg, RUNG, train, qtr, hp, dev, target_role=TARGET_ROLE)

    run_dir = cfg.runs / RUN_NAME.format(seed=hp.seed); run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), run_dir / "model.pt")
    (run_dir / "run_metadata.json").write_text(json.dumps({
        "stage": "geometry_fit_all_hmsc", "target_role": TARGET_ROLE, "rung": RUNG,
        "cell_type": SOURCE, "n_train": len(train),
        "train_ids": [r["id"] for r in train],
        "hyperparams": {"size": LC.SIZE, "epochs": hp.epochs, "batch": hp.batch,
                        "lr": hp.lr, "base": hp.base, "seed": hp.seed},
        "init_hash": init_hash, "rng_start_hash": rng_start,
    }, indent=2))
    print(f"  {TARGET_ROLE:6}: trained on {len(train)} hMSC core, saved -> {run_dir}/model.pt  (init {init_hash} rng {rng_start})")
    print(f"  next: run the transfer-floor scorer (both geometry models now exist)")


if __name__ == "__main__":
    main()
