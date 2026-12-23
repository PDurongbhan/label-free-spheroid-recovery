#!/usr/bin/env python3
r"""
block0_retrain_check.py - retrains one model and checks that the training path reproduces a reference result.

Trains the full-brightfield actin model of the fold that holds out HOLDOUT, with the primary initialisation
(seed 0), and compares three values with REF_INIT, REF_RNG and REF_RR: the hash of the initial weights, the
hash of the generator state at the first step, and the mean residual correlation on the held-out sections.
The two hashes must be equal, since any change in the order of random draws changes them, and a hash
that differs fails the check whatever the residual correlation; the residual correlation must lie within
RR_TOL, since a CUDA forward pass is not bit-reproducible, and is not checked below 50 epochs.
Prints "RETRAIN CHECK PASSED", or "RETRAIN CHECK FAILED" with the value that differs. Writes nothing.

Run:  python src/block0_retrain_check.py             # about four minutes
      python src/block0_retrain_check.py --epochs 2  # hashes still exact, the metric meaningless
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
from types import SimpleNamespace

import numpy as np
import envcheck  # noqa: F401  crashes here, with a diagnosis, if the BLAS is mixed
import torch

from dataset import build_hmsc_loo_splits, load_config
from measures import load_input
import ladder_common as LC
import ladder_eval as LE
from ladder_train_common import train_rung

HOLDOUT = "2020-06-23"
REF_INIT = "b53c06d2a0e80f58"
REF_RNG = "06c62c76d6f6551d"
REF_RR = 0.46987824714080123
RR_TOL = 0.03


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=400)
    args = ap.parse_args()

    cfg = load_config()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    hp = SimpleNamespace(epochs=args.epochs, batch=16, lr=1e-3, base=32, seed=0)

    train, val = build_hmsc_loo_splits(cfg.manifest, holdout_date=HOLDOUT, target_role="actin")
    print(f"RETRAIN CHECK | {dev} | input=full | {len(train)} train / {len(val)} val | epochs={hp.epochs}")
    print(f"committed reference: init {REF_INIT}  rng_start {REF_RNG}  concordance {REF_RR:.4f}\n")

    quantities = {r["id"]: LC.frozen_quantities(cfg, r["id"], LC.SIZE) for r in train}
    net, init_hash, rng_start = train_rung(cfg, "full", train, quantities, hp, dev, target_role="actin")

    rrs = []
    for rec in val:
        sid = rec["id"]
        q = LC.frozen_quantities(cfg, sid, LC.SIZE)
        truth = load_input(cfg.canon / sid / f"{sid}_actin.tif", rec["target_channel"], LC.SIZE)[0].numpy().astype(np.float64)
        s = LE.score_rung(net, LC.build_rung("full", q), q, q["voi"], truth, "actin", dev=dev)
        rrs.append(s["local"])
    rr_mean = float(np.mean(rrs))

    init_ok = init_hash == REF_INIT
    rng_ok = rng_start == REF_RNG
    rr_ok = abs(rr_mean - REF_RR) <= RR_TOL or hp.epochs < 50

    print(f"  init_hash      {init_hash}   {'MATCH' if init_ok else 'DIFF <-- PATH CHANGED'}")
    print(f"  rng_start_hash {rng_start}   {'MATCH' if rng_ok else 'DIFF <-- PATH CHANGED'}")
    print(f"  concordance    {rr_mean:.4f}   ref {REF_RR:.4f}   |d| {abs(rr_mean-REF_RR):.4f}   "
          f"{'within noise' if rr_ok else 'OUT OF TOLERANCE'}" + ("  (epochs<50, not checked)" if hp.epochs < 50 else ""))

    print("\n" + "=" * 60)
    if init_ok and rng_ok and rr_ok:
        print("RETRAIN CHECK PASSED - the training path reproduces the committed result.")
    else:
        print("RETRAIN CHECK FAILED - the training path has diverged. Do not train until this passes:")
        if not init_ok: print("  - init_hash differs: weight initialisation or the seed path changed.")
        if not rng_ok: print("  - rng_start_hash differs: the generator or the order of random draws changed.")
        if not rr_ok and hp.epochs >= 50: print("  - concordance outside CUDA noise: something substantive changed.")


if __name__ == "__main__":
    main()
