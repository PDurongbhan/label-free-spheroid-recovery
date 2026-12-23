#!/usr/bin/env python3
r"""
ladder_eval.py - scoring of one trained model on one section, and the read-out helpers that the
input-series scripts share.

score_rung takes any network, a section's precomputed quantities and its ground truth, and returns the
conventional scores inside the given region, the shell-to-core ratio, the residual correlation and a
footprint Pearson; for nuclei these are taken at the smoothing scale sigma, with density Pearson at
sigma and sigma/2 added, and it raises without sigma. The measures are imported from the modules that
define them, not reimplemented. characterise_transition labels a change between two steps by the
direction of its scores and by the number of sections that gain (CONSISTENT); the size of a change
enters its stated reason alone. write_csv, shell_core_parts, `logcal`, load_committed, check_r1,
predict, load_checkpoint and summarise are shared by the input-series scripts; load_committed and
load_checkpoint stop when their file is missing.
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import csv
import json
import math

import numpy as np
import torch

from measures import radial_residual_corr, cortex_core_ratio, load_input, CORTEX, CORE
from metrics import metrics, otsu_actin_mask
from model import UNet
import ladder_common as LC
from measures import density_map, density_pearson, footprint_pearson

CONSISTENT = 5           # a count of sections, set for six; not a fraction of n


def agg(rows, key):
    v = np.array([r[key] for r in rows], float); v = v[np.isfinite(v)]
    return {"median": round(float(np.median(v)), 5), "n_pos": int((v > 0).sum()), "n": len(v)}


def load_truth(cfg, rec, role):
    sid = rec["id"]
    return load_input(cfg.canon / sid / f"{sid}_{role}.tif",
                      rec["target_channel"], LC.SIZE)[0].numpy().astype(np.float64)


def score_mask(q, role, arm):
    if arm == "transfer":
        return q["voi"]
    return q["voi"] if role == "nuclei" else q["M"]


def truth_stats(cfg, rec, role):
    q = LC.frozen_quantities(cfg, rec["id"], LC.SIZE)
    t = load_truth(cfg, rec, role)
    sh, co, _ = shell_core_parts(q["S"], q["M"], t)
    return q, t, {"cc_truth": round(float(cortex_core_ratio(q["S"], q["M"], t)), 4),
                  "shell_truth": round(sh, 5), "core_truth": round(co, 5)}


def improvement(hi, lo, key, lower):
    """Signed gain of `hi` over `lo`, positive when better. `lower` is the caller's set of keys for
    which smaller is better: the callers name the same score differently ("voi_mae" against "mae")."""
    return (lo - hi) if key in lower else (hi - lo)


def score_rung(net, rung_input, q, voi, truth, target_role, sigma=None, dev="cpu"):
    """The prediction ("pred") and its scores; nuclei carry every key of F-actin and two more."""
    with torch.no_grad():
        p = net(torch.from_numpy(rung_input.astype("float32"))[None, None].to(dev))[0, 0].float().cpu().numpy().astype(np.float64)
    dt, M = q["S"], q["M"]
    vm = metrics(p, truth, voi)
    out = {"pred": p, "shell_core": cortex_core_ratio(dt, M, p),
           "voi_p": vm["pearson"], "voi_ssim": vm["ssim"], "voi_mae": vm["mae"], "voi_nrmse": vm["nrmse"]}
    if target_role == "actin":
        out["local"] = radial_residual_corr(dt, M, truth, p)
        out["global_agreement"] = vm["pearson"]
        out["footprint"] = metrics(p, truth, otsu_actin_mask(truth))["pearson"]
    elif target_role == "nuclei":
        if sigma is None:
            raise ValueError("nuclei scoring requires sigma")
        dtruth, dpred = density_map(truth, sigma), density_map(p, sigma)
        out["local"] = radial_residual_corr(dt, M, dtruth, dpred)
        out["raw_residual"] = radial_residual_corr(dt, M, truth, p)
        out["global_agreement"] = density_pearson(truth, p, voi, sigma)
        out["density_half"] = density_pearson(truth, p, voi, sigma / 2.0)
        out["footprint"] = footprint_pearson(truth, p, voi, sigma)[0]
    else:
        raise ValueError(target_role)
    return out


def _mean(rows, k):
    return float(np.mean([r[k] for r in rows]))


def characterise_transition(hi_rows, lo_rows, truth_sc, target_role):
    """Label of the change from `lo_rows` to `hi_rows` and its numbers; the lists are zipped by section."""
    inc = np.array([h["local"] - l["local"] for h, l in zip(hi_rows, lo_rows)], dtype=float)
    n = len(inc); n_pos = int((inc > 0).sum())

    local_mean, local_med = float(inc.mean()), float(np.median(inc))
    if local_mean > 0 and n_pos >= CONSISTENT:
        local_state = "improves"
    elif local_mean > 0:
        local_state = "heterogeneous"
    else:
        local_state = "negative"

    agree_delta = _mean(hi_rows, "global_agreement") - _mean(lo_rows, "global_agreement")
    fp_delta = _mean(hi_rows, "footprint") - _mean(lo_rows, "footprint")
    lo_dist = float(np.mean([abs(l["shell_core"] - t) for l, t in zip(lo_rows, truth_sc)]))
    hi_dist = float(np.mean([abs(h["shell_core"] - t) for h, t in zip(hi_rows, truth_sc)]))
    shellcore_toward = hi_dist < lo_dist
    agree_up = agree_delta > 0
    global_improves = agree_up and shellcore_toward
    global_worsens = (agree_delta < 0) or (not shellcore_toward and hi_dist > 2.0 * max(lo_dist, 1e-6))

    if local_state == "improves" and global_improves:
        label = "CONCORDANT"
        reason = "local residual and global spatial adequacy both improve"
    elif local_state == "improves" and not global_improves:
        label = "LOCAL_ONLY"
        reason = ("residual improves but global adequacy does not"
                  + (" (gross shell/core redistribution)" if global_worsens else ""))
    elif global_improves and local_state in ("heterogeneous", "negative"):
        label = "GLOBAL_RESTORE"
        reason = f"broad spatial fidelity improves (shell/core toward truth) with {local_state} local increment"
    else:
        label = "AMBIGUOUS"
        reason = f"local {local_state}, global {'improves' if global_improves else ('worsens' if global_worsens else 'flat')}"

    return {
        "label": label, "reason": reason,
        "local": {"state": local_state, "mean": local_mean, "median": local_med, "n_pos": n_pos, "n": n},
        "global": {"agreement_delta": agree_delta, "footprint_delta": fp_delta,
                   "shellcore_lo_dist": lo_dist, "shellcore_hi_dist": hi_dist,
                   "shellcore_toward_truth": bool(shellcore_toward),
                   "improves": bool(global_improves), "worsens": bool(global_worsens)},
    }


TRANSITIONS = [("geometry_context", "geometry_only", "r2-r1 observed context | explicit geometry"),
               ("radial_context", "geometry_context", "r3-r2 radial-photometry VS silhouette (context held) [REPRESENTATION SWAP]"),
               ("outershell_context", "radial_context", "r4-r3 outer-support-shell local structure"),
               ("full", "outershell_context", "r5-r4 deeper-within-support local structure")]


def read_ladder(scores, truth_sc_map, records, target_role, rungs):
    """Print the mean scores of each step and the label of each adjacent change; return the labels."""
    ids = [r["id"] for r in records]
    print(f"\n=== TWO-AXIS LADDER READ ({target_role}) - local recovery + global adequacy, read jointly ===")
    print(f"  {'rung':20} {'local':>7} {'agree':>7} {'foot':>7} {'shell/core':>10}  (truth s/c mean {np.mean(list(truth_sc_map.values())):.2f})")
    for rung in rungs:
        rows = [scores[rung][i] for i in ids]
        print(f"  {rung:20} {_mean(rows,'local'):7.3f} {_mean(rows,'global_agreement'):7.3f} "
              f"{_mean(rows,'footprint'):7.3f} {_mean(rows,'shell_core'):10.2f}")
    truth_sc = [truth_sc_map[i] for i in ids]
    chars = []
    print("\n  adjacent transitions (two-axis characterisation):")
    for hi, lo, label in TRANSITIONS:
        c = characterise_transition([scores[hi][i] for i in ids], [scores[lo][i] for i in ids], truth_sc, target_role)
        L, G = c["local"], c["global"]
        print(f"  {label}")
        print(f"      A local: {L['state']:13} mean {L['mean']:+.3f} med {L['median']:+.3f} pos {L['n_pos']}/{L['n']}")
        print(f"      B global: agree {G['agreement_delta']:+.3f}, footprint {G['footprint_delta']:+.3f}, "
              f"shell/core {'TOWARD' if G['shellcore_toward_truth'] else 'AWAY'} truth "
              f"({G['shellcore_lo_dist']:.2f}->{G['shellcore_hi_dist']:.2f})")
        print(f"      => {c['label']}: {c['reason']}")
        chars.append({"transition": label, **c})
    print("\n  (CONCORDANT = local+global both improve; LOCAL_ONLY = residual up but spatial adequacy not;")
    print("   GLOBAL_RESTORE = spatial fidelity restored with heterogeneous residual. Read jointly, not one metric.)")
    return chars


def write_csv(path, cols, rows):
    """One row per dict; a key a row does not carry is written blank rather than raising."""
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in cols})


def shell_core_parts(depth, mask, img):
    """Shell mean, core mean and their ratio, over the same bands and mask as cortex_core_ratio."""
    dm = depth[mask]; v = img[mask]
    c = v[(dm >= CORTEX[0]) & (dm <= CORTEX[1])]
    k = v[(dm >= CORE[0]) & (dm <= CORE[1])]
    shell = float(c.mean()) if c.size else float("nan")
    core = float(k.mean()) if k.size else float("nan")
    ratio = float(shell / (core + 1e-9)) if (c.size and k.size) else float("nan")
    return shell, core, ratio


def logcal(cc_pred, cc_truth):
    """Log ratio of predicted to true shell-to-core; undefined unless both are positive."""
    if not (cc_pred > 0 and cc_truth > 0) or math.isnan(cc_pred) or math.isnan(cc_truth):
        return float("nan")
    return float(math.log(cc_pred / cc_truth))


def load_committed(cfg, fname, why):
    """Reference rows of `fname` keyed by (fold, id) as strings; stops with `why` if the file is missing."""
    p = cfg.outputs / fname
    if not p.exists():
        raise SystemExit(f"REQUIRED ARTEFACT MISSING: {p}\n  {why}")
    import pandas as pd
    d = pd.read_csv(p)
    return {(str(r["fold"]), str(r["id"])): r for _, r in d.iterrows()}


def check_r1(committed, per, check_map):
    """Largest gap between the Step 1 scores in `per` and the reference rows, and where it lies.
    `check_map` names only scores that do not depend on the mask."""
    worst, where = 0.0, ""
    for row in per:
        ref = committed.get((str(row["fold"]), str(row["id"])))
        if ref is None:
            return float("inf"), f"{row['id']} absent from committed endpoint CSV"
        for m, col in check_map.items():
            if col not in ref:
                continue
            d = abs(float(row[f"{m}_r1"]) - float(ref[col]))
            if d > worst:
                worst, where = d, f"{row['id']} {m}_r1 refit {row[f'{m}_r1']} vs endpoint {col} {ref[col]}"
    return worst, where


def predict(net, rung_input, dev):
    """One forward pass, returned as a float64 array."""
    with torch.no_grad():
        p = net(torch.from_numpy(rung_input.astype("float32"))[None, None].to(dev))
        return p[0, 0].float().cpu().numpy().astype(np.float64)


def load_checkpoint(cfg, name, dev, why):
    """The network in `cfg.runs / name`, in eval mode at its metadata's base width; stops with `why`."""
    d = cfg.runs / name
    pt = d / "model.pt"
    if not pt.exists():
        raise SystemExit(f"REQUIRED CHECKPOINT MISSING: {pt}\n  {why}")
    base = 32
    meta = d / "run_metadata.json"
    if meta.exists():
        base = json.loads(meta.read_text()).get("hyperparams", {}).get("base", 32)
    net = UNet(base=base)
    net.load_state_dict(torch.load(pt, map_location=dev))
    return net.to(dev).eval()


def summarise(rows, keys):
    """Mean, median and count over each named key."""
    out = {}
    for k in keys:
        v = np.array([r[k] for r in rows], float)
        out[k] = {"mean": round(float(v.mean()), 5), "median": round(float(np.median(v)), 5),
                  "n": len(v)}
    return out
