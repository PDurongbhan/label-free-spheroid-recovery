#!/usr/bin/env python3
r"""
nuclei_ladder.py - checks the nuclei input series on the development fold and sets the nuclei smoothing
scale sigma from its training sections. Trains nothing.

Builds the five steps for each held-out section with ladder_common, runs its tensor assertions, and
checks that Steps 2 to 5 are equal outside the spheroid mask M within FTOL. sigma comes from the training
sections by the rule and collapse guard of nuclei_audit.py. Also gives the shell-to-core ratio of each
held-out ground truth. Writes nuclei_ladder_{inputs,diffs,truth}_<HOLDOUT>.png and
nuclei_ladder_stageA_<HOLDOUT>.json, with sigma and gate_ok; measures.read_frozen_sigma reads sigma from
that file for every later nuclei script and stops unless gate_ok is true.
Run:  python src/nuclei_ladder.py     # checks the inputs, sets sigma and draws them; trains nothing
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import hashlib
import json
from pathlib import Path

import numpy as np

from dataset import build_hmsc_loo_splits, load_config, load_channel_intensity, BRIGHTFIELD_CHANNEL
from measures import masks_at, load_input, cortex_core_ratio, CORTEX, NBINS
from ladder_common import (frozen_quantities, build_rung, assert_tensors, RUNGS,
                           input_montage, diff_montage, config_hash, st, SIZE, FTOL)
from nuclei_crossdate import estimate_fold_sigma
from nuclei_audit import NUCLEI_CHANNEL

HOLDOUT = "2020-06-23"


def main():
    cfg = load_config()
    tr, va = build_hmsc_loo_splits(cfg.manifest, holdout_date=HOLDOUT, target_role="nuclei")
    print(f"NUCLEI LADDER (context-held-constant) - STAGE A: gates + montages, NO training")
    print(f"hold out {HOLDOUT}, train {len(tr)} val {len(va)} | target {NUCLEI_CHANNEL} | five rungs: {', '.join(RUNGS)}")
    print(f"input builder REUSED from actin ladder (target-agnostic); K = d<=CORTEX[1]={CORTEX[1]}, {NBINS} bins\n")

    all_assert_ok, ext_equal_all = True, True
    montage_data, tensor_hashes, ext_stats, truth_sc = [], {}, [], []
    for rec in va:
        sid = rec["id"]
        q = frozen_quantities(cfg, sid)
        rungs = {name: build_rung(name, q) for name in RUNGS}
        _, failures = assert_tensors(rungs, q)
        if failures:
            all_assert_ok = False
            print(f"  {sid}: TENSOR ASSERTION FAILURE {[(n, f'{v:.2e}') for n, v in failures]}")
        ext = ~q["M"]; ref = rungs["geometry_context"][ext]
        emax = max(float(np.abs(rungs[n][ext] - ref).max()) for n in RUNGS[1:])
        if emax > FTOL:
            ext_equal_all = False
            print(f"  {sid}: EXTERIOR-EQUALITY GATE FAIL max {emax:.2e}")
        ext_stats.append((sid, float(ext.mean()), emax))
        tensor_hashes[sid] = {name: hashlib.sha256(np.ascontiguousarray(rungs[name]).tobytes()).hexdigest()[:16] for name in RUNGS}

        truth = load_input(cfg.canon / sid / f"{sid}_nuclei.tif", rec["target_channel"], SIZE)[0].numpy().astype(np.float64)
        truth_sc.append((sid, float(cortex_core_ratio(q["S"], q["M"], truth))))
        montage_data.append((sid, rungs, q, truth))

    print(f"\ntensor assertions (8-point):        {'ALL PASS' if all_assert_ok else 'FAILURES ABOVE'}")
    print(f"exterior-equality GATE (rungs 2-5): {'PASS - context held numerically identical' if ext_equal_all else 'FAIL - fix loader before stage B'}")
    print(f"  {'id':7} {'exterior%':>9} {'max|ext diff|':>13}   {'truth shell/core':>16}")
    scmap = dict(truth_sc)
    for sid, ef, md in ext_stats:
        print(f"  {sid:7} {ef:9.0%} {md:13.2e}   {scmap[sid]:16.2f}")
    print(f"  nuclei TRUTH shell/core (mean over held-out): {np.mean([v for _, v in truth_sc]):.2f}  "
          f"(standalone; for the actin-vs-nuclei spatial-distribution contrast)")

    sigma, guard, collapsed = estimate_fold_sigma(cfg, tr)
    print("\n--- frozen nuclei Gaussian scale (training truth only) ---")
    print(f"  sigma (median of per-image median radii): {None if sigma is None else round(sigma,4)} px @ {SIZE}")
    print(f"  collapse guard: median count {guard['median_count']:.1f} (fail<5: {guard['g1']}); "
          f"<=1-comp images {guard['frac_le1']:.0%} (fail>25%: {guard['g2']}); "
          f"merged {guard['frac_merged']:.0%} (fail>25%: {guard['g3']})")
    if collapsed:
        print("  => SIGMA COLLAPSED - HARD STOP. There is no fallback sigma.")
    else:
        print(f"  => sigma OK, frozen at {sigma:.4f}px for ALL five rungs")

    input_montage([(s, r, q) for s, r, q, _ in montage_data], cfg.outputs / f"nuclei_ladder_inputs_{HOLDOUT}.png")
    diff_montage([(s, r, q) for s, r, q, _ in montage_data], cfg.outputs / f"nuclei_ladder_diffs_{HOLDOUT}.png")
    _truth_montage(montage_data, scmap, cfg.outputs / f"nuclei_ladder_truth_{HOLDOUT}.png")

    gate_ok = all_assert_ok and ext_equal_all and not collapsed and sigma is not None
    chash = config_hash(cfg, va, "NUC")
    audit = {
        "stage": "nuclei_ladder_stageA", "design": "context_held_constant", "holdout": HOLDOUT, "size": SIZE,
        "target_channel": NUCLEI_CHANNEL, "cortex_band": [CORTEX[0], CORTEX[1]], "nbins": NBINS, "rungs": RUNGS,
        "tensor_assertions_pass": all_assert_ok, "exterior_equality_gate_pass": ext_equal_all,
        "density_sigma": sigma, "sigma_collapse_guard": guard, "sigma_collapsed": collapsed,
        "gate_ok": gate_ok, "tensor_hashes": tensor_hashes,
        "exterior_fraction_mean": float(np.mean([e for _, e, _ in ext_stats])),
        "truth_shell_core": {s: v for s, v in truth_sc},
        "truth_shell_core_mean": float(np.mean([v for _, v in truth_sc])),
        "val_ids": [r["id"] for r in va], "config_data_hash": chash, "approved": False,
    }
    out = cfg.outputs / f"nuclei_ladder_stageA_{HOLDOUT}.json"
    out.write_text(json.dumps(audit, indent=2))
    print(f"\n  montages: {cfg.outputs/('nuclei_ladder_inputs_'+HOLDOUT+'.png')}")
    print(f"            {cfg.outputs/('nuclei_ladder_diffs_'+HOLDOUT+'.png')}")
    print(f"            {cfg.outputs/('nuclei_ladder_truth_'+HOLDOUT+'.png')}")
    print(f"  audit JSON: {out}")
    print(f"  CONFIG/DATA HASH: {chash}")
    if gate_ok:
        print("\n  STAGE A GATES GREEN - exterior held identical AND sigma stable. Inspect montages,")
        print("  then stage B (matched five-rung nuclei training + density read) may proceed bound to this hash.")
    else:
        why = []
        if not (all_assert_ok and ext_equal_all): why.append("exterior/assertion gate")
        if collapsed or sigma is None: why.append("sigma collapse guard")
        print(f"\n  STAGE A FAILED ({', '.join(why)}) - do NOT run stage B.")


def _truth_montage(data, scmap, out_path):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    n = len(data); ncol = 3; nrow = int(np.ceil(n / ncol))
    fig, ax = plt.subplots(nrow, ncol, figsize=(3.4 * ncol, 3.2 * nrow), squeeze=False)
    for i, (sid, rungs, q, truth) in enumerate(data):
        a = ax[i // ncol][i % ncol]
        a.imshow(st(truth), cmap="magma"); a.contour(q["M"], [0.5], colors="cyan", linewidths=0.5)
        a.set_title(f"{sid}  shell/core {scmap[sid]:.2f}", fontsize=8)
        a.set_xticks([]); a.set_yticks([])
    for j in range(n, nrow * ncol):
        ax[j // ncol][j % ncol].axis("off")
    fig.suptitle("Nuclei truth (cyan = support mask). Shell/core scalar per spheroid - for the actin-vs-nuclei "
                 "spatial-distribution contrast (actin rim-peaked vs nuclei sub-cortical).", fontsize=8)
    fig.tight_layout(); out_path.parent.mkdir(parents=True, exist_ok=True); fig.savefig(out_path, dpi=115); plt.close(fig)



if __name__ == "__main__":
    main()
