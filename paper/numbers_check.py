"""
numbers_check.py - every number of the Supplementary Methods section "Effect of optical sections from
the same spheroid", recomputed from the repository's outputs and asserted at the rounding of the text,
each paragraph of the section under its own heading. Decimals are compared as the text prints them.

Prints one line per check, ok or NO, with the value found and the text's, and a summary, and exits 1 if
any check fails. Reads outputs/methods_counts.json, export_records.csv, one_per_spheroid_choice.csv,
one_per_spheroid_compare.csv, one_per_spheroid_recount.csv and trained_models.csv; writes nothing.

Run:  python paper/numbers_check.py [folder]   (default: the folder config.yaml names; else <folder>/outputs)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
if len(sys.argv) > 1:
    O = sys.argv[1].rstrip("/") + "/outputs/"
else:
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
    from dataset import load_config
    O = os.path.join(str(load_config().outputs), "")
ok = []


def check(label, got, want=None, cond=None):
    good = cond if cond is not None else (got == want)
    ok.append(bool(good))
    print("  %s %-92s %s%s" % ("ok " if good else "NO ", label, got,
                               "" if want is None else "   (text: %s)" % (want,)))


r2 = lambda x: "%.2f" % x
r1 = lambda x: "%.1f" % x
SECTION = "Supplementary Methods, Effect of optical sections from the same spheroid, "

print(SECTION + "paragraph 1: the sections and their spheroids")
mc = json.load(open(O + "methods_counts.json"))
check("sections", mc["sections"], 48)
check("spheroids", mc["spheroids"], 43)
stack, twice = ([tuple(p) for p in mc["ids"]["z_stacks_with_two_sections"]],
                [tuple(p) for p in mc["ids"]["spheroids_scanned_twice"]])
ct = lambda i: {"HM": "hMSC", "MC": "MC3T3-E1", "AT": "ATDC5"}[i[:2]]
pairs = stack + twice
check("spheroids with two sections, by cell type", sorted(ct(a) for a, b in pairs),
      ["MC3T3-E1", "MC3T3-E1", "hMSC", "hMSC", "hMSC"])
check("of these, two sections from one z-stack", sorted(ct(a) for a, b in stack),
      ["MC3T3-E1", "hMSC", "hMSC"])
check("of these, scanned twice", sorted(ct(a) for a, b in twice), ["MC3T3-E1", "hMSC"])
e = pd.read_csv(O + "export_records.csv").set_index("id")
dist = []
for a, b in stack:
    ra, rb = e.loc[a], e.loc[b]
    assert ra.scan_mode == rb.scan_mode == "XYZ"
    check("%s and %s: one acquisition file and one time stamp" % (a, b),
          (ra.oir_name == rb.oir_name, ra.timestamp == rb.timestamp), (True, True))
    dist.append(abs(int(ra.exported_index[1:]) - int(rb.exported_index[1:])) * float(ra.z_step_um))
check("distances along the optical axis, um", [round(d, 2) for d in sorted(dist)],
      cond=(round(min(dist)) == 14 and round(max(dist)) == 24))
gap = {}
for a, b in twice:
    ra, rb = e.loc[a], e.loc[b]
    check("%s and %s: separate acquisition files" % (a, b), ra.oir_name != rb.oir_name, True)
    gap[ct(a)] = abs((pd.to_datetime(ra.timestamp) - pd.to_datetime(rb.timestamp)).total_seconds())
check("hMSC spheroid scanned twice, seconds apart", round(gap["hMSC"]), 76)
check("MC3T3-E1 spheroid scanned twice, minutes apart", round(gap["MC3T3-E1"] / 60), 41)

print("\n" + SECTION + "paragraph 2: the splits")
for a, b in pairs:
    check("%s and %s: one cell type and one imaging day" % (a, b),
          (e.loc[a].cohort == e.loc[b].cohort, e.loc[a].date_in_manifest == e.loc[b].date_in_manifest),
          (True, True))
t = pd.read_csv(O + "trained_models.csv")
cur = t[t.status == "current"]
check("current models; of them with one spheroid on both sides",
      (len(cur), int((cur.spheroid_on_both_sides == True).sum())), (476, 0))   # noqa: E712
mixed = cur[cur.family == "mixed arm"]
check("mixed-arm models, current: training sizes", sorted(mixed.n_train.unique().tolist()), [30, 37, 41])

print("\n" + SECTION + "paragraph 3: one section per hMSC spheroid")
ch = pd.read_csv(O + "one_per_spheroid_choice.csv")
check("hMSC sections kept, and left out (the kept ones named in Supplementary Table 19)",
      (int(ch.kept.sum()), sorted(ch[~ch.kept].id)),
      (27, ["HM010", "HM024", "HM027"]))
check("rules of the choice", sorted(ch[~ch.kept].rule.unique()),
      ["first of two scans", "nearer the stack midpoint"])
for i in ch[~ch.kept].id:
    row, mate = (ch[ch.id == i].iloc[0],
                 ch[(ch.spheroid_group == ch[ch.id == i].spheroid_group.iloc[0]) & ch.kept].iloc[0])
    if row.rule == "nearer the stack midpoint":
        check("%s kept over %s: planes from the stack midpoint" % (mate.id, i),
              (float(mate.slices_from_midpoint), float(row.slices_from_midpoint)),
              cond=mate.slices_from_midpoint < row.slices_from_midpoint)
    else:
        check("%s kept over %s: the earlier scan" % (mate.id, i),
              (mate.timestamp[11:19], row.timestamp[11:19]),
              cond=pd.to_datetime(mate.timestamp) < pd.to_datetime(row.timestamp))
c = pd.read_csv(O + "one_per_spheroid_compare.csv")
check("initialisations per target and test cell type",
      sorted(c.groupby(["target", "cell_type"]).seed.nunique().tolist()), [10, 10, 10, 10])
g = lambda tg, ck: c[(c.target == tg) & (c.cell_type == ck)]
check("F-actin error in radial placement, median of ten, 27 sections (MC3T3-E1, ATDC5)",
      (r2(g("actin", "MC3T3-E1").placement_error_one.median()),
       r2(g("actin", "ATDC5").placement_error_one.median())),
      ("3.65", "2.15"))
check("the same with all 30 sections",
      (r2(g("actin", "MC3T3-E1").placement_error_all30.median()),
       r2(g("actin", "ATDC5").placement_error_all30.median())), ("3.41", "1.98"))
a = c[c.target == "actin"].groupby("seed")[["above_truth_one", "above_truth_all30"]].sum()
check("F-actin: test sections above the ground truth per initialisation, 27 sections (min, max of 18)",
      (int(a.above_truth_one.min()), int(a.above_truth_one.max())), (17, 18))
check("the same with all 30 sections", (int(a.above_truth_all30.min()), int(a.above_truth_all30.max())),
      (16, 18))
for tg in ("actin", "nuclei"):
    for ck in ("MC3T3-E1", "ATDC5"):
        x = g(tg, ck)
        for one, al, name in (("placement_error_one", "placement_error_all30", "error in radial placement"),
                              ("resid_median_one", "resid_median_all30", "residual correlation")):
            lo, hi, m1, m0 = x[al].min(), x[al].max(), x[one].median(), x[al].median()
            check("%s, %s, %s: median with 27 inside the range with 30; change of the median below that range"
                  % (tg, ck, name),
                  "%.3f in %.3f to %.3f; %.3f against %.3f" % (m1, lo, hi, abs(m1 - m0), hi - lo),
                  cond=(lo <= m1 <= hi and abs(m1 - m0) < hi - lo))

print("\n" + SECTION + "paragraph 4: the count by spheroid")
r = pd.read_csv(O + "one_per_spheroid_recount.csv")
v = lambda ck, m: r[(r.cell_type == ck) & (r.measure == m)].iloc[0]
check("choices of one section per spheroid (MC3T3-E1, hMSC)",
      (int(v("MC3T3-E1", "n").n_choices), int(v("hMSC", "n").n_choices)), (4, 8))
x = v("MC3T3-E1", "err_actin")
check("MC3T3-E1 F-actin error: by section, averaged, across the choices",
      (r2(x.by_section), r2(x.by_spheroid_averaged), r2(x.choice_min), r2(x.choice_max)),
      ("4.48", "4.48", "4.01", "4.70"))
x = v("MC3T3-E1", "above_actin")
check("MC3T3-E1 spheroids with the predicted ratio above the ground truth, of the spheroids",
      (int(x.by_spheroid_averaged), int(v("MC3T3-E1", "n").by_spheroid_averaged), int(x.choice_min)),
      (9, 9, 9))
x = v("hMSC", "rres_full_actin")
check("hMSC F-actin residual correlation, held out: by section, averaged, across the choices",
      (r2(x.by_section), r2(x.by_spheroid_averaged), r2(x.choice_min), r2(x.choice_max)),
      ("0.48", "0.48", "0.48", "0.48"))
x = v("hMSC", "rres_full_nuclei")
check("hMSC nuclei residual correlation, held out: by section, by spheroid",
      (r2(x.by_section), r2(x.by_spheroid_averaged)), ("0.33", "0.34"))
x = v("MC3T3-E1", "pred_actin")
check("MC3T3-E1 median predicted F-actin ratio: by section, by spheroid",
      (r2(x.by_section), r2(x.by_spheroid_averaged)), ("6.95", "5.36"))
x = v("hMSC", "kept_actin")
check("hMSC F-actin relative core residual SD, per cent: by section, by spheroid",
      (r1(x.by_section), r1(x.by_spheroid_averaged)), ("28.5", "25.6"))
d = r[(r.measure != "n") & ~r.estimator.str.contains("count")].copy()
d["rel"] = (d.by_spheroid_averaged - d.by_section).abs() / d.by_section.abs()
top = d.sort_values("rel", ascending=False).iloc[0]
check("the value that changed most (relative change by spheroid against by section)",
      "%s %s, %.1f per cent" % (top.cell_type, top.measure, 100 * top.rel),
      cond=(top.cell_type == "MC3T3-E1" and top.measure == "pred_actin"))
keys = [("MC3T3-E1", "err_actin"), ("MC3T3-E1", "err_nuclei"), ("MC3T3-E1", "rres_actin"),
        ("MC3T3-E1", "rres_nuclei"),
        ("hMSC", "rres_full_actin"), ("hMSC", "rres_full_nuclei"), ("hMSC", "rres_outline_actin"),
        ("hMSC", "rres_outline_nuclei")]
worst = max(float(d[(d.cell_type == ck) & (d.measure == m)].rel.iloc[0]) for ck, m in keys)
check("error in radial placement and residual correlation at the primary initialisation: "
      "largest relative change, per cent", "%.1f" % (100 * worst), cond=worst < 0.05)

print("\n%d checks, %d agree with the text" % (len(ok), sum(ok)))
sys.exit(0 if all(ok) else 1)
