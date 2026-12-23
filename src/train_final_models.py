#!/usr/bin/env python3
r"""
train_final_models.py - trains and saves the full-brightfield actin and nuclei models on all hMSC sections.

Trains on every hMSC section of the pool (usable, x60, no condition, not a crop split, qc_pass not "no"),
with nothing held out, on the full brightfield (input "full") through train_rung, and checks first that
the held-out set is empty. The scripts that score MC3T3-E1 and ATDC5 without retraining load these models;
a run overwrites a saved model of the same name.

Writes cfg.runs/hmsc_{actin,nuclei}_final_all_seed<seed>/model.pt and run_metadata.json.
Run:  python src/train_final_models.py                 # train + save both (~8 min)
      python src/train_final_models.py --epochs 2      # short trial run; it saves over both saved models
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
RUNG = "full"
RUN_NAME = {"actin": "hmsc_actin_final_all_seed{seed}", "nuclei": "hmsc_nuclei_final_all_seed{seed}"}


def train_and_save(cfg, target_role, hp, dev):
    train, val = build_loo_splits(cfg.manifest, cell_type=SOURCE, holdout_date=NO_HOLDOUT, target_role=target_role)
    assert len(val) == 0, f"expected empty holdout, got {len(val)}"
    qtr = {r["id"]: LC.frozen_quantities(cfg, r["id"], LC.SIZE) for r in train}
    net, init_hash, rng_start = train_rung(cfg, RUNG, train, qtr, hp, dev, target_role=target_role)

    run_dir = cfg.runs / RUN_NAME[target_role].format(seed=hp.seed); run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), run_dir / "model.pt")
    (run_dir / "run_metadata.json").write_text(json.dumps({
        "stage": "final_fit_all_hmsc", "target_role": target_role, "rung": RUNG,
        "cell_type": SOURCE, "n_train": len(train),
        "train_ids": [r["id"] for r in train],
        "hyperparams": {"size": LC.SIZE, "epochs": hp.epochs, "batch": hp.batch,
                        "lr": hp.lr, "base": hp.base, "seed": hp.seed},
        "init_hash": init_hash, "rng_start_hash": rng_start,
    }, indent=2))
    return run_dir, len(train), init_hash, rng_start


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--seed", type=int, default=None, help="default: the configured seed")
    args = ap.parse_args()

    cfg = load_config()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    seed = cfg.seed if args.seed is None else args.seed
    hp = SimpleNamespace(epochs=args.epochs, batch=16, lr=1e-3, base=32, seed=seed)
    print(f"FINAL FIT - all-hMSC source models (actin + nuclei) | {dev} | rung {RUNG} | epochs {hp.epochs}")

    for role in ("actin", "nuclei"):
        run_dir, n, ih, rs = train_and_save(cfg, role, hp, dev)
        print(f"  {role:6}: trained on {n} hMSC core, saved -> {run_dir}/model.pt  (init {ih} rng {rs})")

    print(f"\n  both final source checkpoints saved under {cfg.runs}")
    print("  next: python src/mc3t3_zeroshot.py  (loads these, scores the 15 MC3T3)")


if __name__ == "__main__":
    main()
