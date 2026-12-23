#!/usr/bin/env python3
r"""
one_per_spheroid_compare.py - the one-section-per-spheroid models beside the all-30 models on the MC3T3-E1 and
ATDC5 sections, per target, cell type and seed 0 to 9; placement error is exp(median log predicted/true
shell-to-core). Stops unless the ground truths agree by section and each fit's two hashes equal the all-30's.
Run:  python src/one_per_spheroid_compare.py    # writes one_per_spheroid_compare{,_per_section}.csv
"""

import json

import numpy as np
import pandas as pd

from dataset import load_config, seed_suffix

SEEDS = range(10)
CELL = {"mc3t3": "MC3T3-E1", "atdc5": "ATDC5"}


def main():
    cfg = load_config()
    P = cfg.outputs
    rows, per = [], []
    for role in ("actin", "nuclei"):
        for ck in CELL:
            for s in SEEDS:
                a = pd.read_csv(P / f"transfer_metcal_{ck}_{role}_per_spheroid{seed_suffix(s)}.csv")
                o = pd.read_csv(P / f"one_per_spheroid_{ck}_{role}_per_spheroid{seed_suffix(s)}.csv")
                m = a.merge(o, on="id", suffixes=("_all30", "_one"), validate="one_to_one")
                assert len(m) == len(a) == len(o), (role, ck, s)
                assert (m.cc_truth_all30 == m.cc_truth_one).all(), (role, ck, s)
                d_res = m.resid_full_one - m.resid_full_all30
                d_log = m.logcal_full_one - m.logcal_full_all30
                rows.append({
                    "target": role, "cell_type": CELL[ck], "seed": s, "n": len(m),
                    "resid_median_all30": m.resid_full_all30.median(), "resid_median_one": m.resid_full_one.median(),
                    "placement_error_all30": float(np.exp(m.logcal_full_all30.median())),
                    "placement_error_one": float(np.exp(m.logcal_full_one.median())),
                    "above_truth_all30": int((m.cc_full_all30 > m.cc_truth_all30).sum()),
                    "above_truth_one": int((m.cc_full_one > m.cc_truth_one).sum()),
                    "paired_resid_median": float(d_res.median()), "paired_resid_n_higher": int((d_res > 0).sum()),
                    "paired_log_placement_median": float(d_log.median()),
                    "paired_log_placement_n_higher": int((d_log > 0).sum())})
                for _, r in m.iterrows():
                    per.append({"target": role, "cell_type": CELL[ck], "seed": s, "id": r.id,
                                "cc_truth": r.cc_truth_all30, "cc_all30": r.cc_full_all30, "cc_one": r.cc_full_one,
                                "resid_all30": r.resid_full_all30, "resid_one": r.resid_full_one,
                                "resid_diff": r.resid_full_one - r.resid_full_all30,
                                "log_placement_all30": r.logcal_full_all30, "log_placement_one": r.logcal_full_one,
                                "log_placement_diff": r.logcal_full_one - r.logcal_full_all30})
    t = pd.DataFrame(rows)
    t.to_csv(P / "one_per_spheroid_compare.csv", index=False)
    pd.DataFrame(per).to_csv(P / "one_per_spheroid_compare_per_section.csv", index=False)
    hashes = {}
    for s in SEEDS:
        sm = json.loads((P / f"one_per_spheroid_summary{seed_suffix(s)}.json").read_text())
        for role, f in sm["fits"].items():
            hashes[(role, s)] = (f["init_hash"] == f["all30_init_hash"], f["rng_start_hash"] == f["all30_rng_start_hash"])
    assert all(a and b for a, b in hashes.values()), {k: v for k, v in hashes.items() if not all(v)}
    print(f"ONE SECTION PER SPHEROID against ALL 30 | {len(t)} target-cell-seed rows; both hashes equal the "
          f"all-30 model's at all {len(hashes)} fits")
    for (role, cell), g in t.groupby(["target", "cell_type"], sort=False):
        q = lambda c: f"{g[c].median():.3f} ({g[c].min():.3f} to {g[c].max():.3f})"
        print(f"  {role:6} {cell:8} residual all-30 {q('resid_median_all30')}  one {q('resid_median_one')}")
        print(f"  {'':15} placement all-30 {q('placement_error_all30')}  one {q('placement_error_one')}")
        print(f"  {'':15} above truth all-30 {g.above_truth_all30.tolist()}  one {g.above_truth_one.tolist()}")
        print(f"  {'':15} paired residual {q('paired_resid_median')}, paired log placement "
              f"{q('paired_log_placement_median')}")
    print("  outputs: one_per_spheroid_compare.csv, one_per_spheroid_compare_per_section.csv")


if __name__ == "__main__":
    main()
