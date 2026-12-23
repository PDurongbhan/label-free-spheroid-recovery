#!/usr/bin/env python3
r"""
actin_ladder.py - the five inputs of the spatial input ablation for the held-out actin sections of one fold,
built, checked and drawn; trains nothing.

For each section, build_rung makes the five inputs from one min-max normalised brightfield B, and
assert_tensors checks their construction. Outside the spheroid mask M (q["M"]), Steps 2 to 5 must hold the same
pixels (within FTOL): an input normalised on its own would rescale the same exterior pixel differently from
step to step. A failure is printed and sets gate_ok false in the JSON; the inputs are then not to be trained
on. Writes actin_ladder_ctx_inputs_2020-06-23.png, actin_ladder_ctx_diffs_2020-06-23.png and
actin_ladder_ctx_stageA_2020-06-23.json.

Run:  python src/actin_ladder.py     # checks the inputs and draws them; trains nothing
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import hashlib
import json
from pathlib import Path

import numpy as np

from ladder_common import (frozen_quantities, build_rung, assert_tensors, RUNGS,
                           input_montage, diff_montage, config_hash, SIZE, FTOL)
from dataset import build_hmsc_loo_splits, load_config, load_channel_intensity, BRIGHTFIELD_CHANNEL
from measures import masks_at, load_input, radial_reconstruction, CORTEX, NBINS
import masks

HOLDOUT = "2020-06-23"





def main():
    cfg = load_config()
    _, va = build_hmsc_loo_splits(cfg.manifest, holdout_date=HOLDOUT, target_role="actin")
    print(f"ACTIN LADDER (context-held-constant) - STAGE A: gate + montages, NO training")
    print(f"hold out {HOLDOUT}, {len(va)} spheroids | five rungs: {', '.join(RUNGS)}")
    print(f"K = d<=CORTEX[1]={CORTEX[1]} (outer 20% support shell); {NBINS} bins; B min-maxed ONCE upstream\n")

    all_assert_ok = True
    ext_equal_all = True
    montage_data = []
    tensor_hashes = {}
    ext_stats = []
    for rec in va:
        sid = rec["id"]
        q = frozen_quantities(cfg, sid)
        rungs = {name: build_rung(name, q) for name in RUNGS}

        checks, failures = assert_tensors(rungs, q)
        if failures:
            all_assert_ok = False
            print(f"  {sid}: TENSOR ASSERTION FAILURE {[(n, f'{v:.2e}') for n, v in failures]}")

        ext = ~q["M"]
        ref = rungs["geometry_context"][ext]
        ext_diffs = {name: float(np.abs(rungs[name][ext] - ref).max()) for name in RUNGS[1:]}
        if max(ext_diffs.values()) > FTOL:
            ext_equal_all = False
            print(f"  {sid}: EXTERIOR-EQUALITY GATE FAIL {[(n, f'{v:.2e}') for n, v in ext_diffs.items() if v > FTOL]}")
        ext_stats.append((sid, float(ext.mean()), max(ext_diffs.values())))

        tensor_hashes[sid] = {name: hashlib.sha256(np.ascontiguousarray(rungs[name]).tobytes()).hexdigest()[:16] for name in RUNGS}
        montage_data.append((sid, rungs, q))

    print(f"\ntensor assertions (8-point):        {'ALL PASS' if all_assert_ok else 'FAILURES ABOVE'}")
    print(f"exterior-equality GATE (rungs 2-5): {'PASS - context is held numerically identical' if ext_equal_all else 'FAIL - loader re-normalised per rung; FIX before stage B'}")
    print(f"  {'id':7} {'exterior%':>9} {'max |exterior diff r2..r5|':>27}")
    for sid, ef, md in ext_stats:
        print(f"  {sid:7} {ef:9.0%} {md:27.2e}")

    input_montage(montage_data, cfg.outputs / f"actin_ladder_ctx_inputs_{HOLDOUT}.png")
    diff_montage(montage_data, cfg.outputs / f"actin_ladder_ctx_diffs_{HOLDOUT}.png")

    gate_ok = all_assert_ok and ext_equal_all
    chash = config_hash(cfg, va, "CTX")
    audit = {
        "stage": "actin_ladder_ctx_stageA", "design": "context_held_constant", "holdout": HOLDOUT, "size": SIZE,
        "cortex_band": [CORTEX[0], CORTEX[1]], "nbins": NBINS, "rungs": RUNGS,
        "tensor_assertions_pass": all_assert_ok, "exterior_equality_gate_pass": ext_equal_all,
        "gate_ok": gate_ok, "tensor_hashes": tensor_hashes,
        "exterior_fraction_mean": float(np.mean([e for _, e, _ in ext_stats])),
        "val_ids": [r["id"] for r in va], "config_data_hash": chash, "approved": False,
    }
    out = cfg.outputs / f"actin_ladder_ctx_stageA_{HOLDOUT}.json"
    out.write_text(json.dumps(audit, indent=2))
    print(f"\n  montages: {cfg.outputs/('actin_ladder_ctx_inputs_'+HOLDOUT+'.png')}")
    print(f"            {cfg.outputs/('actin_ladder_ctx_diffs_'+HOLDOUT+'.png')}")
    print(f"  audit JSON: {out}")
    print(f"  CONFIG/DATA HASH: {chash}")
    if gate_ok:
        print("\n  STAGE A GATE GREEN - construction correct and context held numerically identical.")
        print("  Inspect the montages, then stage B (matched five-rung training + endpoint reproduction) may proceed.")
    else:
        print("\n  STAGE A GATE FAILED - do NOT run stage B. Fix the construction/loader and re-run. No number is")
        print("  interpretable until both the 8-point assertions and the exterior-equality gate pass.")






if __name__ == "__main__":
    main()
