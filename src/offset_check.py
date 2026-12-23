#!/usr/bin/env python3
r"""
offset_check.py - whether per-image min-max scaling of the ground truth changes its shell-to-core ratio, for
every hMSC section and both targets. Reads images only; no model.

Each target image is read at its native intensities and area-resampled to the model's size, and again through
load_input, which also min-max scales it. A ratio of means absorbs the scaling but not the subtraction of the
frame minimum, so the two ratios agree only where that minimum is zero. Records per target the frame minimum
after resampling, the median ratio both ways, and the relative change; invariant is true where the largest
change is below 0.05 per cent.
Writes offset_check_summary.json.
Run:  python src/offset_check.py
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json

import numpy as np
import torch
import torch.nn.functional as F

from dataset import build_loo_splits, load_config, load_channel_intensity
from measures import load_input, cortex_core_ratio
import ladder_common as LC

NO_HOLDOUT = "1900-01-01"


def main():
    cfg = load_config()
    summary = {"stage": "offset_check",
               "question": "does per-image min-max normalisation change the shell-to-core ratio",
               "roles": {}}
    print("OFFSET CHECK - does min-max normalisation change Eq (3)? (methods check, no models)\n")
    for role in ("actin", "nuclei"):
        recs, _ = build_loo_splits(cfg.manifest, cell_type="hMSC",
                                   holdout_date=NO_HOLDOUT, target_role=role)
        mins, ccs_raw, ccs_mm, rel = [], [], [], []
        for rec in recs:
            sid = rec["id"]
            q = LC.frozen_quantities(cfg, sid, LC.SIZE)
            path = cfg.canon / sid / f"{sid}_{role}.tif"

            native = load_channel_intensity(path, rec["target_channel"])
            t = torch.from_numpy(native)[None, None].float()
            raw = F.interpolate(t, size=(LC.SIZE, LC.SIZE), mode="area")[0, 0].numpy().astype(np.float64)
            mm = load_input(path, rec["target_channel"], LC.SIZE)[0].numpy().astype(np.float64)

            cr = cortex_core_ratio(q["S"], q["M"], raw)
            cm = cortex_core_ratio(q["S"], q["M"], mm)
            mins.append(float(raw.min())); ccs_raw.append(cr); ccs_mm.append(cm)
            if cr > 0:
                rel.append(abs(cm - cr) / cr)

        mins = np.array(mins); rel = np.array(rel) * 100
        summary["roles"][role] = {
            "n": len(recs),
            "frame_minimum": {"min": float(mins.min()), "median": float(np.median(mins)),
                              "max": float(mins.max()),
                              "exactly_zero": int((mins == 0).sum())},
            "cc_median_raw": round(float(np.median(ccs_raw)), 5),
            "cc_median_minmax": round(float(np.median(ccs_mm)), 5),
            "relative_change_pct": {"median": round(float(np.median(rel)), 6),
                                    "max": round(float(rel.max()), 6)},
            "invariant": bool(rel.max() < 0.05)}
        print(f"  {role}  (n={len(recs)})")
        print(f"    frame minimum after resampling: min {mins.min():.6g}  median {np.median(mins):.6g}  "
              f"max {mins.max():.6g}")
        print(f"    exactly zero on {int((mins == 0).sum())}/{len(mins)} specimens")
        print(f"    cc raw    median {np.median(ccs_raw):.4f}")
        print(f"    cc minmax median {np.median(ccs_mm):.4f}")
        print(f"    |relative change in cc|: median {np.median(rel):.4f}%  max {rel.max():.4f}%")
        print(f"    -> {'INVARIANT: safe to state Eq (3) is unaffected by the normalisation' if rel.max() < 0.05 else 'NOT invariant: report the magnitude in the methods'}\n")

    rng = [(r, v["frame_minimum"]["min"], v["frame_minimum"]["max"])
           for r, v in summary["roles"].items()]
    summary["frame_minimum_across_roles"] = {
        "min": min(x[1] for x in rng), "max": max(x[2] for x in rng),
        "per_role": {r: [lo, hi] for r, lo, hi in rng},
        "note": "quote the combined range, or name the role; the two differ"}
    (cfg.outputs / "offset_check_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"  frame minimum across both roles: {summary['frame_minimum_across_roles']['min']:.3g} to "
          f"{summary['frame_minimum_across_roles']['max']:.3g}  "
          f"(per role: {summary['frame_minimum_across_roles']['per_role']})")
    print("  If invariant, the methods can say: Eq (3) is a ratio of means and is therefore invariant to")
    print("  the per-image scaling; the additive term of the min-max is zero because the fluorescence")
    print("  frame minimum is zero, so the ratio is unaffected. Quote the max relative change as evidence.")


if __name__ == "__main__":
    main()
