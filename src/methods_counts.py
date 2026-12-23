#!/usr/bin/env python3
r"""
methods_counts.py - the counts the Methods give for the analysed sections and their spheroids, from the
export records and the manifest's spheroid_group column, each asserted against the stated value; and the
one section per hMSC spheroid that the one-section-per-spheroid fit trains on: of two sections of one
z-stack, the one nearer the stack midpoint; of a spheroid scanned twice, the first scan.

Run:  python src/methods_counts.py    # writes methods_counts.json and one_per_spheroid_choice.csv
"""

import json

import pandas as pd

from dataset import manifest, load_config

STATED = {"sections": 48, "spheroids": 43, "spheroids_by_cell_type": {"hMSC": 27, "MC3T3-E1": 9, "ATDC5": 7},
          "sections_from_z_stacks": 42, "single_plane_scans": 6, "z_stacks_with_two_sections": 3,
          "spheroids_scanned_twice": 2, "test_sections": 18, "test_spheroids": 16,
          "doubly_stained_hmsc_sections": 9, "doubly_stained_hmsc_spheroids": 7,
          "mc3t3_sections_1000_cells_per_well": 5, "mc3t3_spheroids_1000_cells_per_well": 4}
COHORT = {"hmsc": "hMSC", "mc3t3": "MC3T3-E1", "atdc5": "ATDC5"}


def sections(cfg):
    """One row per analysed section: export record, cell type and spheroid group."""
    E = pd.read_csv(cfg.outputs / "export_records.csv")
    m = manifest(cfg.manifest)[["spheroid_id", "cell_type", "marker_name", "spheroid_group"]]
    d = E.merge(m, left_on="id", right_on="spheroid_id", how="left", validate="one_to_one")
    assert d.spheroid_group.notna().all() and (d.cohort.map(COHORT) == d.cell_type).all()
    d["time"] = pd.to_datetime(d.timestamp)
    d["slice"] = d.exported_index.str.extract(r"Z(\d+)", expand=False).astype(float)
    d["offset"] = (d.slice - (d.z_slices + 1) / 2).abs()
    return d


def counts(d):
    per = d.groupby("spheroid_group")
    stack = d[d.scan_mode == "XYZ"].groupby(["oir_name", "timestamp"]).id.nunique()
    twice = [g for g, s in per if len(s) == 2 and s.oir_name.nunique() == 2]
    test = d[d.cohort.isin(["mc3t3", "atdc5"])]
    dbl = d[(d.cohort == "hmsc") & (d.marker_name == "G-actin")]
    named = d.oir_name.str.contains(r"G-?ACTIN", case=False) & d.oir_name.str.contains(r"F-?ACTIN", case=False)
    assert set(dbl.id) == set(d[(d.cohort == "hmsc") & named].id), "marker_name and acquisition name disagree"
    k = d[(d.cohort == "mc3t3") & d.oir_name.str.contains("1000")]
    return {"sections": len(d), "spheroids": d.spheroid_group.nunique(),
            "spheroids_by_cell_type": {COHORT[c]: d[d.cohort == c].spheroid_group.nunique() for c in COHORT},
            "sections_from_z_stacks": int((d.scan_mode == "XYZ").sum()),
            "single_plane_scans": int((d.scan_mode == "XY").sum()),
            "z_stacks_with_two_sections": int((stack == 2).sum()), "spheroids_scanned_twice": len(twice),
            "test_sections": len(test), "test_spheroids": test.spheroid_group.nunique(),
            "doubly_stained_hmsc_sections": len(dbl), "doubly_stained_hmsc_spheroids": dbl.spheroid_group.nunique(),
            "mc3t3_sections_1000_cells_per_well": len(k), "mc3t3_spheroids_1000_cells_per_well": k.spheroid_group.nunique(),
            "ids": {"single_plane_scans": sorted(d[d.scan_mode == "XY"].id),
                    "z_stacks_with_two_sections": sorted(sorted(g.id) for _, g in d[d.scan_mode == "XYZ"]
                                                         .groupby(["oir_name", "timestamp"]) if len(g) == 2),
                    "spheroids_scanned_twice": sorted(sorted(per.get_group(g).id) for g in twice),
                    "doubly_stained_hmsc_sections": sorted(dbl.id),
                    "mc3t3_sections_1000_cells_per_well": sorted(k.id)}}


def choice(d):
    rows = []
    for g, s in d[d.cohort == "hmsc"].groupby("spheroid_group"):
        if len(s) == 1:
            keep, rule = s.iloc[0], "only section"
        elif s.oir_name.nunique() == 1:
            assert s.offset.nunique() == 2, g
            keep, rule = s.sort_values("offset").iloc[0], "nearer the stack midpoint"
        else:
            keep, rule = s.sort_values("time").iloc[0], "first of two scans"
        for _, r in s.iterrows():
            rows.append({"id": r.id, "spheroid_group": g, "kept": r.id == keep.id, "rule": rule,
                         "scan_mode": r.scan_mode, "exported_index": r.exported_index,
                         "z_slices": r.z_slices, "slices_from_midpoint": r.offset, "timestamp": r.timestamp})
    return pd.DataFrame(rows)


def main():
    cfg = load_config()
    d = sections(cfg)
    c = counts(d)
    bad = {k: (c[k], v) for k, v in STATED.items() if c[k] != v}
    assert not bad, f"counts that differ from the Methods (found, stated): {bad}"
    ch = choice(d)
    left = sorted(ch[~ch.kept].id)
    assert len(ch) == 30 and int(ch.kept.sum()) == 27, (len(ch), int(ch.kept.sum()))
    c["one_per_spheroid_left_out"] = left
    (cfg.outputs / "methods_counts.json").write_text(json.dumps(c, indent=2))
    ch.to_csv(cfg.outputs / "one_per_spheroid_choice.csv", index=False)
    for k in STATED:
        print(f"  {k:38} {c[k]}")
    for k, v in c["ids"].items():
        print(f"  {k:38} {v}")
    print("\n  one section per hMSC spheroid; the sections of a pair:")
    print(ch[ch.rule != "only section"].to_string(index=False))
    print(f"\n  left out of the one-section-per-spheroid fit: {left}")
    print("  every count equals the Methods' value. outputs: methods_counts.json, one_per_spheroid_choice.csv")


if __name__ == "__main__":
    main()
