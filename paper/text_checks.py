#!/usr/bin/env python3
"""
text_checks.py - the numbers of the main text and of the Supplementary Methods, recomputed from the
repository's per-section outputs and asserted at the rounding the text uses. The claims stand under the
paper's own headings (the six of the Results, the Methods, the Supplementary Methods), each under the
section of the sentence it checks; a number only a table prints is named by the table's number. The
section on optical sections from the same spheroid is checked by numbers_check.py beside this file.

Prints one line per claim, OK or FAIL, and a summary, and exits 1 if any claim fails. A FAIL means that
the text and the artefact disagree at the text's rounding. Statistics follow the Methods: medians of
per-section differences, exponentiated medians of per-section log-ratios, and Spearman for rank order
and for the tracking statistic. Seed 0 is the unsuffixed file. Reads outputs/; writes nothing.

Run:  python paper/text_checks.py [folder]     (default: the folder config.yaml names; else <folder>/outputs)
"""
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
if len(sys.argv) > 1:
    OUT = os.path.join(sys.argv[1], "outputs", "")
else:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
    from dataset import load_config
    OUT = os.path.join(str(load_config().outputs), "")
CK = ("mc3t3", "atdc5")
TG = ("actin", "nuclei")
SEEDS = range(10)
N = {"ok": 0, "fail": 0}


def rd(name, seed=0):
    return pd.read_csv(OUT + name + ("" if not seed else f"_seed{seed}") + ".csv")


def med(x):
    return float(np.median(np.asarray(x, float)))


def gmed(a, b):
    return float(np.exp(np.median(np.log(np.asarray(a, float) / np.asarray(b, float)))))


def spear(a, b):
    ra = pd.Series(np.asarray(a, float)).rank()
    rb = pd.Series(np.asarray(b, float)).rank()
    return float(np.corrcoef(ra, rb)[0, 1])


def ck(label, value, text, dec=None):
    """value: computed; text: the number as the manuscript prints it; dec: its decimals (None: exact)."""
    if dec is None:
        ok = value == text
        shown, printed = value, text
    else:
        ok = abs(round(float(value), dec) - float(text)) < 10 ** (-dec) * 0.01 + 1e-12
        shown, printed = round(float(value), dec + 2), f"{float(text):.{dec}f}"
    N["ok" if ok else "fail"] += 1
    print(("OK   " if ok else "FAIL ") + f"{label}: text {printed}, artefact {shown}")


def sec(t):
    print("\n== " + t)


def T(c, t, s=0):
    return rd(f"transfer_metcal_{c}_{t}_per_spheroid", s)


def F(c, t, s=0):
    return rd(f"transfer_floor_{c}_{t}_per_spheroid", s)


BAND0 = rd("band_residual_per_spheroid")


def bsel(g, r, s=0):
    b = BAND0 if s == 0 else rd("band_residual_transfer_per_spheroid", s)
    return b[(b.group == g) & (b.role == r)]


def kept(g, r, s=0):
    d = bsel(g, r, s)
    return 100 * gmed(d.sd_pred_core_r5, d.sd_truth_core_r5)


def gain(d, band):
    return med(d[f"r_{band}_r5"] - d[f"r_{band}_r1"])


a = rd("actin_endpoint_crossdate_per_spheroid")
n = rd("nuclei_endpoint_crossdate_per_spheroid")
nb = rd("nuclei_ladder_base_per_spheroid")
nr = rd("nuclei_ladder_refit_per_spheroid")
cnt_m = json.load(open(OUT + "methods_counts.json"))

sec("Results: Conventional scores indicate agreement in the training cell type")
ck("hMSC sections", len(a), 30)
ck("hMSC spheroids", cnt_m["spheroids_by_cell_type"]["hMSC"], 27)
ck("imaging days of the hMSC sections (the six folds)", a.fold.nunique(), 6)
ck("F-actin Pearson", med(a.voi_p_bf), 0.72, 2)
ck("F-actin SSIM", med(a.bf_voi_ssim), 0.56, 2)
ck("F-actin NRMSE", med(a.bf_voi_nrmse), 0.14, 2)
ck("nuclei Pearson (Supplementary Table 1)", med(nr.voi_p_r5), 0.62, 2)
ck("nuclei SSIM (Supplementary Table 1)", med(nr.voi_ssim_r5), 0.49, 2)
ck("nuclei NRMSE (Supplementary Table 1)", med(nr.voi_nrmse_r5), 0.13, 2)
ck("ties in the SSIM count, hMSC F-actin (Supplementary Table 1 legend)",
   int((a.bf_voi_ssim == a.sil_voi_ssim).sum()), 1)
ck("outline-only model, F-actin Pearson (Supplementary Table 1)", med(a.voi_p_sil), 0.59, 2)
ck("outline-only model, nuclei Pearson (Supplementary Table 1)", med(nb.voi_p_r1), 0.56, 2)

sec("Results: The same image is read differently for F-actin and nuclei")
ck("F-actin, full above outline-only, of 30", int((a.resid_bf > a.resid_sil).sum()), 30)
ck("nuclei, full above outline-only, of 30", int((n.dres_bf > n.dres_sil).sum()), 30)
ck("F-actin residual correlation, full", med(a.resid_bf), 0.48, 2)
ck("F-actin residual correlation, outline-only", med(a.resid_sil), 0.16, 2)
ck("nuclei residual correlation, full", med(n.dres_bf), 0.33, 2)
ck("nuclei residual correlation, outline-only", med(n.dres_sil), 0.13, 2)
h = bsel("hmsc_heldout", "actin")
ck("F-actin gain in the outer shell", gain(h, "shell"), 0.309, 3)
ck("F-actin gain in the core", gain(h, "core"), 0.043, 3)
h = bsel("hmsc_heldout", "nuclei")
ck("nuclei gain in the outer shell (Supplementary Table 1)", gain(h, "shell"), 0.261, 3)
ck("nuclei gain in the core (Supplementary Table 1)", gain(h, "core"), 0.053, 3)
ck("F-actin relative core residual SD, per cent", kept("hmsc_heldout", "actin"), 28.5, 1)
ck("nuclei relative core residual SD, per cent", kept("hmsc_heldout", "nuclei"), 40.1, 1)
A = rd("actin_ladder_base_per_spheroid").merge(rd("actin_ladder_refit_per_spheroid"), on="id",
                                               suffixes=("", "_y"))
NU = nb.merge(nr, on="id", suffixes=("", "_y"))
ck("F-actin Step 3 to 4, raised in", int((A.resid_r4 > A.resid_r3).sum()), 30)
ck("F-actin Step 3 to 4, median", med(A.resid_r4 - A.resid_r3), 0.36, 2)
ck("F-actin Step 4 to 5, median", med(A.resid_r5 - A.resid_r4), 0.06, 2)
ck("F-actin Step 1 to 2, raised in", int((A.resid_r2 > A.resid_r1).sum()), 11)
ck("nuclei Step 3 to 4, median", med(NU.dres_r4 - NU.dres_r3), 0.16, 2)
ck("nuclei Step 4 to 5, median", med(NU.dres_r5 - NU.dres_r4), 0.20, 2)
ck("nuclei Step 4 to 5, raised in, of 30", int((NU.dres_r5 > NU.dres_r4).sum()), 27)
ck("hMSC ground-truth F-actin ratio", med(a.cc_truth), 6.5, 1)
ck("hMSC ground-truth nuclei ratio", med(n.cc_truth), 0.77, 2)
ck("hMSC F-actin tracking, full (Spearman)", spear(a.cc_bf, a.cc_truth), 0.63, 2)
ck("hMSC F-actin tracking, outline-only (Spearman)", spear(a.cc_sil, a.cc_truth), 0.58, 2)
ck("hMSC nuclei tracking, full (Spearman)", spear(n.cc_bf, n.cc_truth), 0.87, 2)
ck("hMSC nuclei tracking, outline-only (Spearman)", spear(n.cc_sil, n.cc_truth), 0.65, 2)

sec("Results: F-actin predictions remain dark in brightly stained cores")
ck("MC3T3-E1 sections", len(T("mc3t3", "actin")), 11)
ck("ATDC5 sections", len(T("atdc5", "actin")), 7)
ck("MC3T3-E1 ground-truth F-actin ratio", med(T("mc3t3", "actin").cc_truth), 0.88, 2)
ck("ATDC5 ground-truth F-actin ratio", med(T("atdc5", "actin").cc_truth), 2.73, 2)
ck("MC3T3-E1 ground-truth nuclei ratio", med(T("mc3t3", "nuclei").cc_truth), 0.76, 2)
ck("ATDC5 ground-truth nuclei ratio", med(T("atdc5", "nuclei").cc_truth), 0.85, 2)
ck("F-actin residual correlation, full above outline-only, of 18",
   sum(int((T(c, "actin").resid_full > T(c, "actin").resid_geom).sum()) for c in CK), 17)
for (c, t), v in {("mc3t3", "actin"): 0.35, ("atdc5", "actin"): 0.29}.items():
    ck(f"residual correlation, full, {c} {t}", med(T(c, t).resid_full), v, 2)
for (c, t), v in {("mc3t3", "nuclei"): 0.44, ("atdc5", "nuclei"): 0.44}.items():
    ck(f"residual correlation, full, {c} {t} (Supplementary Table 1)", med(T(c, t).resid_full), v, 2)
for c, sh, co, kp in (("mc3t3", 0.238, 0.020, 8.8), ("atdc5", 0.221, 0.009, 7.8)):
    d = bsel(c, "actin")
    ck(f"{c} F-actin shell gain", gain(d, "shell"), sh, 3)
    ck(f"{c} F-actin core gain", gain(d, "core"), co, 3)
    ck(f"{c} F-actin relative core residual SD, per cent", kept(c, "actin"), kp, 1)
above = [sum(int((T(c, "actin", s).cc_full > T(c, "actin", s).cc_truth).sum()) for c in CK) for s in SEEDS]
ck("F-actin predicted above ground truth, of 18, primary", above[0], 18)
m = T("mc3t3", "actin")
ck("MC3T3-E1 F-actin predictions with the outer shell brighter (shell-to-core ratio above 1), of 11, primary",
   int((m.cc_full > 1).sum()), 11)
ck("MC3T3-E1 F-actin ground truths with the core brighter (shell-to-core ratio below 1), of 11",
   int((m.cc_truth < 1).sum()), 6)
ck("MC3T3-E1 predicted F-actin ratio", med(T("mc3t3", "actin").cc_full), 6.95, 2)
ck("ATDC5 predicted F-actin ratio", med(T("atdc5", "actin").cc_full), 11.17, 2)
E = {(c, t): [gmed(T(c, t, s).cc_full, T(c, t, s).cc_truth) for s in SEEDS] for c in CK for t in TG}
ck("F-actin error, MC3T3-E1", E["mc3t3", "actin"][0], 4.5, 1)
ck("F-actin error, ATDC5", E["atdc5", "actin"][0], 3.8, 1)
ck("F-actin error range, MC3T3-E1, low", min(E["mc3t3", "actin"]), 2.1, 1)
ck("F-actin error range, MC3T3-E1, high", max(E["mc3t3", "actin"]), 4.8, 1)
ck("F-actin error range, ATDC5, low", min(E["atdc5", "actin"]), 1.6, 1)
ck("F-actin error range, ATDC5, high", max(E["atdc5", "actin"]), 3.8, 1)
ck("F-actin error, median of the ten initialisations, MC3T3-E1", med(E["mc3t3", "actin"]), 3.41, 2)
ck("F-actin error, median of the ten initialisations, ATDC5", med(E["atdc5", "actin"]), 1.98, 2)
ck("lowest of ten", min(above), 16)
ck("highest of ten", max(above), 18)
SC = {c: {b: [gmed(T(c, "actin", s)[f"{b}_full"], T(c, "actin", s)[f"{b}_truth"]) for s in SEEDS]
          for b in ("shell", "core")} for c in CK}
for c, sh, co in (("mc3t3", 1.07, 0.17), ("atdc5", 1.35, 0.35)):
    ck(f"{c} shell intensity relative to ground truth (Supplementary Fig. 4)", SC[c]["shell"][0], sh, 2)
    ck(f"{c} core intensity relative to ground truth (Supplementary Fig. 4)", SC[c]["core"][0], co, 2)
for c, lo, hi in (("mc3t3", 0.17, 0.31), ("atdc5", 0.35, 0.76)):
    ck(f"{c} core intensity relative to ground truth, lowest of ten", min(SC[c]["core"]), lo, 2)
    ck(f"{c} core intensity relative to ground truth, highest of ten", max(SC[c]["core"]), hi, 2)
ck("core below the outer shell, relative to the ground truth, at every initialisation, both cell types",
   all(x < y for c in CK for x, y in zip(SC[c]["core"], SC[c]["shell"])), True)
ck("median gain positive for both cell types and targets at every initialisation",
   all(med(T(c, t, s).resid_delta) > 0 for c in CK for t in TG for s in SEEDS), True)
ck("evaluations, 18 sections and two targets", sum(len(T(c, t)) for c in CK for t in TG), 36)
gains = [sum(int((T(c, t, s).resid_delta > 0).sum()) for c in CK for t in TG) for s in SEEDS]
ck("evaluations with a gain, of 36, primary (Supplementary Table 3)", gains[0], 34)
ck("lowest of ten", min(gains), 30)
ck("highest of ten", max(gains), 34)
for c, v in (("mc3t3", 0.138), ("atdc5", 0.256)):
    ck(f"{c} nuclei core gain", gain(bsel(c, "nuclei"), "core"), v, 3)
ck("nuclei core gain above F-actin core gain, initialisations of ten (MC3T3-E1, ATDC5)",
   tuple(sum(bool(gain(bsel(c, "nuclei", s), "core") > gain(bsel(c, "actin", s), "core")) for s in SEEDS)
         for c in CK), (8, 10))
ck("nuclei over F-actin relative core residual SD, MC3T3-E1",
   kept("mc3t3", "nuclei") / kept("mc3t3", "actin"), 3.6, 1)
ck("nuclei over F-actin relative core residual SD, ATDC5", kept("atdc5", "nuclei") / kept("atdc5", "actin"), 4.5, 1)
ck("more than twice at every initialisation",
   all(kept(c, "nuclei", s) / kept(c, "actin", s) > 2 for c in CK for s in SEEDS), True)
ck("nuclei error, MC3T3-E1", E["mc3t3", "nuclei"][0], 0.64, 2)
ck("nuclei error, ATDC5", E["atdc5", "nuclei"][0], 1.07, 2)
ck("nuclei error range, MC3T3-E1, low", min(E["mc3t3", "nuclei"]), 0.45, 2)
ck("nuclei error range, MC3T3-E1, high", max(E["mc3t3", "nuclei"]), 1.03, 2)
ck("nuclei error range, ATDC5, low", min(E["atdc5", "nuclei"]), 0.96, 2)
ck("nuclei error range, ATDC5, high", max(E["atdc5", "nuclei"]), 1.33, 2)

sec("Results: Predicted F-actin distribution reflects spheroid geometry and training cell organisation")
m = T("mc3t3", "actin")
ck("MC3T3-E1 F-actin Spearman with ground truth", spear(m.cc_full, m.cc_truth), 0.79, 2)
ck("MC3T3-E1 F-actin Spearman with outline-only", spear(m.cc_full, m.cc_geom), 0.77, 2)
R10 = {k: [spear(T("mc3t3", "actin", s).cc_full, T("mc3t3", "actin", s)[k]) for s in SEEDS]
       for k in ("cc_truth", "cc_geom")}
ck("MC3T3-E1 F-actin Spearman with ground truth, lowest of ten", min(R10["cc_truth"]), 0.77, 2)
ck("MC3T3-E1 F-actin Spearman with ground truth, highest of ten", max(R10["cc_truth"]), 0.93, 2)
ck("MC3T3-E1 F-actin Spearman with outline-only, lowest of ten", min(R10["cc_geom"]), 0.18, 2)
ck("MC3T3-E1 F-actin Spearman with outline-only, highest of ten", max(R10["cc_geom"]), 0.80, 2)
m = T("atdc5", "actin")
ck("ATDC5 F-actin Spearman with outline-only", spear(m.cc_full, m.cc_geom), 0.61, 2)
ck("ATDC5 F-actin Spearman with ground truth", spear(m.cc_full, m.cc_truth), -0.71, 2)
ck("negative at all ten initialisations",
   all(spear(T("atdc5", "actin", s).cc_full, T("atdc5", "actin", s).cc_truth) < 0 for s in SEEDS), True)
for c in CK:
    ck(f"hMSC average profile on {c}", med(rd(f"source_prior_{c}_actin_per_spheroid").cc_prior), 5.2, 1)
MED10 = {c: [med(T(c, "actin", s).cc_full) for s in SEEDS] for c in CK}
for c, lo, hi in (("mc3t3", 3.69, 6.95), ("atdc5", 4.67, 11.17)):
    ck(f"ten initialisations, lowest median, {c} (Supplementary Table 5)", min(MED10[c]), lo, 2)
    ck(f"ten initialisations, highest median, {c} (Supplementary Table 5)", max(MED10[c]), hi, 2)
for c in CK:
    ck(f"nuclei training average on {c}", med(rd(f"source_prior_{c}_nuclei_per_spheroid").cc_prior), 0.88, 2)
f = rd("transfer_foldsrc_mc3t3_actin_per_spheroid")
fm = [med(d.cc_full) for s_, d in f.groupby("source") if s_ != "all30"]
ck("six models from cross-validation, lowest median (Supplementary Table 5)", min(fm), 2.86, 2)
ck("six models from cross-validation, highest median (Supplementary Table 5)", max(fm), 8.20, 2)


def within(c, t, s=0):
    x = T(c, t, s)
    return int(((x.cc_full >= x.cc_truth.min()) & (x.cc_full <= x.cc_truth.max())).sum())


ck("nuclei within the ground-truth range, MC3T3-E1 of 11 (Supplementary Table 3)", within("mc3t3", "nuclei"), 8)
ck("nuclei within the ground-truth range, ATDC5 of 7 (Supplementary Table 3)", within("atdc5", "nuclei"), 6)
ck("MC3T3-E1 F-actin within the ground-truth range, of 11 (Supplementary Table 3)", within("mc3t3", "actin"), 3)
W10 = {(c, t): [within(c, t, s) for s in SEEDS] for c in CK for t in TG}
ck("nuclei within the range across ten initialisations, MC3T3-E1 (lowest, highest; Supplementary Table 3)",
   (min(W10["mc3t3", "nuclei"]), max(W10["mc3t3", "nuclei"])), (6, 8))
ck("nuclei within the range across ten initialisations, ATDC5 (lowest, highest; Supplementary Table 3)",
   (min(W10["atdc5", "nuclei"]), max(W10["atdc5", "nuclei"])), (1, 6))
ck("F-actin within the range across ten initialisations, MC3T3-E1 (lowest, highest; Supplementary Table 3)",
   (min(W10["mc3t3", "actin"]), max(W10["mc3t3", "actin"])), (3, 6))
ck("F-actin within the range across ten initialisations, ATDC5, at most (Supplementary Table 3)",
   max(W10["atdc5", "actin"]), 1)

sec("Results: Conventional scores largely miss an error of this size")
dv = rd("diagnostic_validation_per_spheroid")
red = dv[(dv.target == "actin") & (dv.family == "radial_redistribution")]
m2 = red[red.severity == 2].cc_ratio.median()
m3 = red[red.severity == 3].cc_ratio.median()
ck("multiplier at alpha 2", m2, 2.9, 1)
ck("multiplier at alpha 3", m3, 4.9, 1)
ck("These alterations spanned the median errors observed in the F-actin predictions at the primary "
   "initialisation", m2 < E["atdc5", "actin"][0] < E["mc3t3", "actin"][0] < m3, True)
sv = rd("severity_mapping").set_index(["target", "cohort"])
ck("Pearson at the matching severity, MC3T3-E1", sv.loc[("actin", "mc3t3"), "pearson"], 0.97, 2)
ck("Pearson at the matching severity, ATDC5", sv.loc[("actin", "atdc5"), "pearson"], 0.98, 2)
ck("SSIM at the matching severity, MC3T3-E1", sv.loc[("actin", "mc3t3"), "ssim"], 0.78, 2)
ck("SSIM at the matching severity, ATDC5", sv.loc[("actin", "atdc5"), "ssim"], 0.81, 2)
# interpolated as the figure draws its lines, straight between settings on a logarithmic axis: the setting
# at each error from the log ratio, then Pearson and SSIM at the largest error from their logs
errs = E["mc3t3", "actin"] + E["atdc5", "actin"]
ck("median error across the ten initialisations, lowest of both cell types", min(errs), 1.6, 1)
ck("median error across the ten initialisations, highest of both cell types", max(errs), 4.8, 1)
cv = dv[(dv.target == "actin") & dv.family.isin(["radial_redistribution", "identity"])]
cv = cv.groupby("severity")[["cc_ratio", "pearson", "ssim"]].median().sort_index()
al = np.asarray(cv.index, float)
span = [float(np.interp(np.log(v), np.log(cv.cc_ratio.to_numpy(float)), al)) for v in (min(errs), max(errs))]
for k, v in (("pearson", 0.97), ("ssim", 0.76)):
    at_largest = float(np.exp(np.interp(span[1], al, np.log(cv[k].to_numpy(float)))))
    ck(f"interpolated median {'Pearson' if k == 'pearson' else 'SSIM'} at the largest of these errors "
       "(Supplementary Table 7)", at_largest, v, 2)
ck("residual correlation under redistribution, lowest median (F-actin)",
   red.groupby("severity").local.median().min(), 0.97, 2)
rep = dv[(dv.target == "actin") & (dv.family == "radial_blob") & (dv.severity == 1)]
ck("residual correlation at full replacement", rep.local.median(), 0.15, 2)
for c, full, geom in (("mc3t3", 0.53, 0.47), ("atdc5", 0.55, 0.48)):
    ck(f"transferred F-actin Pearson, full, {c}", med(F(c, "actin").voi_p_full), full, 2)
    ck(f"transferred F-actin Pearson, outline-only, {c}", med(F(c, "actin").voi_p_geom), geom, 2)
cnt = {"p": 0, "s": 0, "n": 0, "r": 0}
for c in CK:
    j = T(c, "actin").merge(F(c, "actin")[["id", "voi_p_full", "voi_p_geom"]], on="id")
    cnt["p"] += int((j.voi_p_full > j.voi_p_geom).sum())
    cnt["s"] += int((j.ssim_full > j.ssim_geom).sum())
    cnt["n"] += int((j.nrmse_geom < j.nrmse_full).sum())
    cnt["r"] += int((j.resid_full > j.resid_geom).sum())
ck("Pearson favours full, of 18", cnt["p"], 11)
ck("SSIM favours full, of 18", cnt["s"], 12)
ck("NRMSE favours outline-only, of 18", cnt["n"], 12)
ck("residual correlation favours full, of 18", cnt["r"], 17)

sec("Results: The F-actin error depends on the network’s receptive field")


def D(c, t, s=0):
    return rd(f"dilated_transfer_{c}_{t}_per_spheroid", s)


def rf(c, t, s, num, den):
    x = D(c, t, s)
    return pd.Series({r: float(np.median(np.log(q[num] / q[den])))
                      for r, q in x.groupby("receptive_field_px")})


ck("receptive fields", sorted(D("atdc5", "actin").receptive_field_px.unique().tolist()), [19, 37, 79, 259])
ck("19 px in micrometres", 19 * 212.132 / 512, 8, 0)
ck("259 px in micrometres", 259 * 212.132 / 512, 107, 0)
e = np.exp(rf("atdc5", "actin", 0, "cc_full", "cc_truth"))
ck("ATDC5 error at 19 px", e[19], 0.74, 2)
ck("ATDC5 error at 259 px", e[259], 2.40, 2)
mono = [bool((np.diff(rf("atdc5", "actin", s, "cc_full", "cc_truth")[[19, 37, 79, 259]].values) > 0).all())
        for s in SEEDS]
ck("ATDC5 rise monotone at, of ten", sum(mono), 9)
ck("primary among them", mono[0], True)
lh = pd.Series({r: gmed(g.cc_r5, g.cc_truth)
                for r, g in rd("dilated_ladder_actin_per_spheroid").groupby("receptive_field_px")})
ck("hMSC held out, error at 19 px (Supplementary Table 9)", lh[19], 0.36, 2)
ck("hMSC held out, error at 259 px (Supplementary Table 9)", lh[259], 0.79, 2)
ck("hMSC held out, error rises at every step", bool((np.diff(lh[[19, 37, 79, 259]].values) > 0).all()), True)
e = np.exp(rf("mc3t3", "actin", 0, "cc_full", "cc_truth"))
for r, v in ((19, 1.85), (37, 2.22), (79, 3.25), (259, 2.76)):
    ck(f"MC3T3-E1 error at {r} px (Supplementary Table 9)", e[r], v, 2)
ck("MC3T3-E1 overestimated by all four compact networks", bool((e > 1).all()), True)
big = [rf("mc3t3", "actin", s, "cc_full", "cc_truth") for s in SEEDS]
ck("MC3T3-E1 largest above smallest at, of ten", sum(bool(x[259] > x[19]) for x in big), 9)
ck("outline-only networks predict the higher ratio at the primary initialisation, receptive fields (MC3T3-E1; ATDC5)",
   tuple(tuple(int(r) for r, v in rf(c, "actin", 0, "cc_geom", "cc_full").items() if v > 0) for c in CK),
   ((19, 37, 79), (19, 37, 79, 259)))
for c, c19, c259 in (("mc3t3", 0.37, 0.23), ("atdc5", 0.68, 0.49)):
    k = np.exp(rf(c, "actin", 0, "core_full", "core_truth"))
    ck(f"{c} core at 19 px", k[19], c19, 2)
    ck(f"{c} core at 259 px", k[259], c259, 2)
la = rd("dilated_ladder_actin_per_spheroid").groupby("receptive_field_px").resid_r5.median()
ck("hMSC residual correlation at 19 px", la[19], 0.27, 2)
ck("hMSC residual correlation at 259 px", la[259], 0.45, 2)
ck("ATDC5 error at 37 px", np.exp(rf("atdc5", "actin", 0, "cc_full", "cc_truth"))[37], 0.93, 2)
ra = rd("ridge_ladder_actin_per_spheroid")
rn = rd("ridge_ladder_nuclei_per_spheroid")
for c, v in (("mc3t3", 1.58), ("atdc5", 0.64)):
    m = rd(f"ridge_transfer_{c}_actin_per_spheroid")
    ck(f"linear model F-actin error, {c}", gmed(m.cc_full, m.cc_truth), v, 2)
ck("linear model Step 5 under 0.2, both targets", med(ra.resid_r5) < 0.2 and med(rn.resid_r5) < 0.2, True)
for c, vals in (("mc3t3", ((37, 0.6421), (79, 0.5798), (259, 0.5906))),
                ("atdc5", ((37, 0.8203), (79, 0.7515), (259, 1.0787)))):
    e = np.exp(rf(c, "nuclei", 0, "cc_full", "cc_truth"))
    for r, v in vals:
        ck(f"{'MC3T3-E1' if c == 'mc3t3' else 'ATDC5'} nuclei error at {r} px (Supplementary Table 9)", e[r], v, 4)
k = np.exp(rf("atdc5", "actin", 0, "shell_full", "shell_truth"))
ck("ATDC5 shell at 19 px (Supplementary Table 9)", k[19], 0.6005, 4)
ck("ATDC5 shell at 259 px (Supplementary Table 9)", k[259], 1.0409, 4)
MX = {k: {t: [rd(f"mixed_A{k}_{t}_per_spheroid", s) for s in SEEDS] for t in TG} for k in range(5)}
TEST = {1: "mc3t3", 2: "atdc5", 3: "mc3t3", 4: "atdc5"}


def pair(k, s, grp=None, t="actin"):
    gname = grp or "test_" + TEST[k]
    x = MX[k][t][s]
    y = MX[0][t][s]
    return x[x.group == gname].merge(y[y.group == ("train_hmsc" if grp else gname)], on="id",
                                     suffixes=("", "_0"))


exp = {k: 100 * (np.exp(np.median(np.log(pair(k, 0).cc_prior / pair(k, 0).cc_prior_0))) - 1)
       for k in (1, 2, 3, 4)}
ck("every arm's training profile less rim-heavy than MX0's", all(v < 0 for v in exp.values()), True)
ck("smallest expected fall, per cent", -max(exp.values()), 13.7, 1)
ck("largest expected fall, per cent", -min(exp.values()), 44.4, 1)
chg = {k: np.array([np.median(np.log(pair(k, s).cc_model / pair(k, s).cc_model_0)) for s in SEEDS])
       for k in (1, 2, 3, 4)}
ck("every arm rose at some initialisations and fell at others",
   all(bool((v > 0).any() and (v < 0).any()) for v in chg.values()), True)
ck("fell at, of ten: MX3, MX4, MX1 (Supplementary Table 3)",
   (int((chg[3] < 0).sum()), int((chg[4] < 0).sum()), int((chg[1] < 0).sum())), (6, 6, 4))
ck("MX2 upward at, of ten (Supplementary Table 3)", int((chg[2] > 0).sum()), 8)


def mx_error(k, c, s):
    x = MX[k]["actin"][s]
    x = x[x.group == "test_" + c]
    return gmed(x.cc_model, x.cc_truth)


for k, c, v in ((1, "mc3t3", 3.93), (3, "mc3t3", 3.52), (0, "mc3t3", 3.41),
                (2, "atdc5", 2.56), (4, "atdc5", 1.94), (0, "atdc5", 1.98)):
    ck(f"MX{k} error on {c}, median of the ten initialisations", med([mx_error(k, c, s) for s in SEEDS]), v, 2)
ck("MX4 the largest expected decrease", min(exp, key=exp.get), 4)
ck("MX4 above the ground truth at, of ten",
   sum(bool(np.median(np.log(pair(4, s).cc_model / pair(4, s).cc_truth)) > 0) for s in SEEDS), 9)
low = {k: sum(bool(np.median(pair(k, s, "train_hmsc").resid - pair(k, s, "train_hmsc").resid_0) < 0)
              for s in SEEDS) for k in (1, 2, 3, 4)}
ck("MX2 residual correlation below MX0 at, of ten", low[2], 9)
ck("MX4 residual correlation below MX0 at, of ten", low[4], 9)
ck("MX1 and MX3 not consistent (4 and 6 of ten)", (low[1], low[3]), (4, 6))

sec("Methods")
mc = rd("mask_check")
er = rd("export_records")
ck("sections", len(mc), 48)
ck("sections imaged through the UPLSAPO 60XS at NA 1.3",
   int(((er.objective == "UPLSAPO 60XS") & (er.numerical_aperture == 1.3)).sum()), 47)
ck("sections imaged through the UPLSAPO 60XO at NA 1.35",
   int(((er.objective == "UPLSAPO 60XO") & (er.numerical_aperture == 1.35)).sum()), 1)
ck("sections imaged at 1.5x zoom", int((er.zoom == "x1.5").sum()), 1)
one = er[er.zoom == "x1.0"]
ck("field of view, micrometres (the 47 sections at 1x zoom, one value)",
   float(one.field_um.iloc[0]) if one.field_um.nunique() == 1 else float("nan"), 212, 0)
ck("micrometres per pixel of the 512-pixel frame (the same 47, one value)",
   float(one.um_per_px_at_512.iloc[0]) if one.um_per_px_at_512.nunique() == 1 else float("nan"), 0.41, 2)
ck("the same, the section imaged at 1.5x zoom", float(er[er.zoom == "x1.5"].um_per_px_at_512.iloc[0]), 0.28, 2)
ck("spheroids (all; hMSC, MC3T3-E1, ATDC5)",
   (cnt_m["spheroids"],) + tuple(cnt_m["spheroids_by_cell_type"][k] for k in ("hMSC", "MC3T3-E1", "ATDC5")),
   (43, 27, 9, 7))
ck("sections from z-stacks and single-plane scans",
   (cnt_m["sections_from_z_stacks"], cnt_m["single_plane_scans"]), (42, 6))
ck("z-stacks with two sections, and spheroids scanned twice",
   (cnt_m["z_stacks_with_two_sections"], cnt_m["spheroids_scanned_twice"]), (3, 2))
ck("doubly stained hMSC sections", cnt_m["doubly_stained_hmsc_sections"], 9)
ck("MC3T3-E1 sections at 1,000 cells per well", cnt_m["mc3t3_sections_1000_cells_per_well"], 5)
# the seeding density of the other MC3T3-E1 sections, read from their acquisition names as
# src/methods_counts.py counts those at 1,000
m3 = er[er.cohort == "mc3t3"]
named = {n: m3.oir_name.str.contains(rf"(?<!\d){n}(?!\d)") for n in (1000, 2500)}
ck("MC3T3-E1 sections at 2,500 cells per well", int(named[2500].sum()), 3)
ck("MC3T3-E1 sections with no seeding density in the acquisition name", int((~named[1000] & ~named[2500]).sum()), 3)
ck("native frame sizes, pixels", sorted(int(v) for v in er.native_px.unique()), [512, 640, 1024])
ck("imaging days of the included MC3T3-E1 sections (Table 1)", er[er.cohort == "mc3t3"].date_in_manifest.nunique(), 6)
ck("imaging days of the ATDC5 sections (Table 1)", er[er.cohort == "atdc5"].date_in_manifest.nunique(), 2)
ck("containment at least 99.9 per cent in", int((mc.contain_voi >= 0.999).sum()), 46)
lowc = sorted(mc[mc.contain_voi < 0.999].contain_voi.tolist())
ck("second lowest containment, per cent", 100 * lowc[1], 98.6, 1)
ck("lowest containment, per cent", 100 * lowc[0], 93.7, 1)
bs = rd("band_support_per_spheroid")


def q(r, c):
    return bs[(bs.role == r) & (bs.cohort == c)]


ck("hMSC F-actin peak", q("actin", "hmsc").peak.median(), 0.125, 3)
ck("hMSC F-actin plateau", q("actin", "hmsc").plateau.median(), 0.525, 3)
ck("hMSC profiles with a plateau", int(q("actin", "hmsc").plateau.notna().sum()), 27)
cols = [c for c in bs.columns if c.startswith("cc_")]
lm = {c: {x: float(np.exp(np.median(np.log(q("actin", c)[x])))) for x in cols}
      for c in ("hmsc", "mc3t3", "atdc5")}
ck("band settings", len(cols), 15)
ck("largest factor across the grid", max(max(v.values()) / min(v.values()) for v in lm.values()), 1.92, 2)
ck("order kept in all settings", sum(bool(lm["mc3t3"][x] < lm["atdc5"][x] < lm["hmsc"][x]) for x in cols), 15)


def unet_params(base=32, depth=4):
    """Parameter count of src/model.py's UNet, from its layers."""
    def cb(i, o):
        return 9 * i * o + 9 * o * o + 6 * o
    ch = [base * 2 ** k for k in range(depth)]
    tot, prev = 0, 1
    for c in ch:
        tot += cb(prev, c)
        prev = c
    tot += cb(ch[-1], 2 * ch[-1])
    prev = 2 * ch[-1]
    for c in reversed(ch):
        tot += prev * c * 4 + c + cb(2 * c, c)
        prev = c
    return tot + ch[0] + 1


ck("U-Net parameters (from the layers of src/model.py)", unet_params(), 7765409)
ck("compact-network parameters", 320 + 64 + 8 * (9248 + 64) + 33, 74913)
ck("receptive fields from the schedules",
   [1 + 2 + 2 * sum(s_) for s_ in ([1] * 8, [1, 2, 4, 1, 2, 4, 1, 2], [1, 2, 4, 8, 16, 1, 2, 4],
                                  [1, 2, 4, 8, 16, 32, 64, 1])],
   [19, 37, 79, 259])
x = MX[3]["actin"][0]
ck("MX3 hMSC kept and removed",
   (int((x.group == "train_hmsc").sum()), int((x.group == "heldout_hmsc").sum())), (23, 7))
x = MX[4]["actin"][0]
ck("MX4 hMSC kept and removed",
   (int((x.group == "train_hmsc").sum()), int((x.group == "heldout_hmsc").sum())), (19, 11))
ck("hMSC sections each set shares with MX0 (MX0, MX1, MX2, MX3, MX4)",
   tuple(int((MX[k]["actin"][0].group == "train_hmsc").sum()) for k in range(5)), (30, 30, 30, 23, 19))
na = json.load(open(OUT + "nuclei_audit_2020-06-23.json"))
ck("smoothing scale, pixels (Methods)", na["density_sigma"], 5.52, 2)
ck("training sections used for the nuclei smoothing scale", len(na["train_ids"]), 24)
ck("held out in the development fold (H2)", len(na["val_ids"]), 6)
ck("sections from the other five days (Supplementary Table 2)", int((a.fold != na["holdout"]).sum()), 24)
sa = json.load(open(OUT + "nuclei_ladder_stageA_2020-06-23.json"))["sigma_collapse_guard"]
ck("median components per image", sa["median_count"], 38.5, 1)
ck("images collapsed to one component, fraction (the text: no image)", sa["frac_le1"], 0.0, 1)
repn = dv[(dv.target == "nuclei") & (dv.family == "radial_blob") & (dv.severity == 1)]
ck("ground truth's own radial profile scored as a prediction, nuclei (Methods: 0.15 for both targets)",
   repn.local.median(), 0.15, 2)
ck("alteration families", dv[dv.family != "identity"].family.nunique(), 5)
ck("altered sections", dv.id.nunique(), 30)
ck("scorings", len(dv), 1440)
ck("controls", int((dv.family == "identity").sum()), 60)
ck("alterations", int((dv.family != "identity").sum()), 1380)
ck("settings per target", dv[dv.target == "actin"][["family", "severity"]].drop_duplicates().shape[0], 24)
idn = dv[dv.family == "identity"]
ck("controls return the no-error value", bool(((idn.local == 1) & (idn.cc_ratio == 1)).all()), True)
ck("full-brightfield models from cross-validation applied to the mouse cohorts", len(fm), 6)

sec("Supplementary Methods")
g = rd("gactin_control_per_spheroid")
ck("doubly stained sections", len(g), 9)
ck("doubly stained hMSC spheroids", cnt_m["doubly_stained_hmsc_spheroids"], 7)
ck("G-actin core brighter in", int((g.G_core > g.F_core).sum()), 9)
ck("F-actin ratio above G-actin ratio in", int((g.F_cc > g.G_cc).sum()), 9)
ck("F-actin median ratio", med(g.F_cc), 10.41, 2)
ck("G-actin median ratio", med(g.G_cc), 4.75, 2)
ck("F-actin profiles with a peak (hMSC, ATDC5, MC3T3-E1)",
   tuple(int(q("actin", c).peak.notna().sum()) for c in ("hmsc", "atdc5", "mc3t3")), (30, 7, 11))
ck("ATDC5 F-actin peak", q("actin", "atdc5").peak.median(), 0.125, 3)
ck("MC3T3-E1 F-actin peak", q("actin", "mc3t3").peak.median(), 0.225, 3)
ck("ATDC5 plateau", q("actin", "atdc5").plateau.median(), 0.875, 3)
ck("ATDC5 profiles with a plateau", int(q("actin", "atdc5").plateau.notna().sum()), 6)
ck("MC3T3-E1 plateau", q("actin", "mc3t3").plateau.median(), 0.625, 3)
ck("MC3T3-E1 profiles with a plateau", int(q("actin", "mc3t3").plateau.notna().sum()), 4)
ck("nuclei plateaus defined in (hMSC, MC3T3-E1, ATDC5)",
   tuple(int(q("nuclei", c).plateau.notna().sum()) for c in ("hmsc", "mc3t3", "atdc5")), (5, 2, 0))
ck("hMSC grid, lowest median", min(lm["hmsc"].values()), 4.14, 2)
ck("hMSC grid, highest median", max(lm["hmsc"].values()), 7.95, 2)
oc = json.load(open(OUT + "offset_check_summary.json"))["roles"]
ck("median frame minimum, F-actin", oc["actin"]["frame_minimum"]["median"], 8, 0)
ck("median frame minimum, nuclei", oc["nuclei"]["frame_minimum"]["median"], 9, 0)
ck("normalisation shift, F-actin, median (Supplementary Table 13)",
   oc["actin"]["relative_change_pct"]["median"], 53.56, 2)
ck("normalisation shift, F-actin, maximum (Supplementary Table 13)", oc["actin"]["relative_change_pct"]["max"],
   207.76, 2)
ck("normalisation shift, nuclei, median (Supplementary Table 13)", oc["nuclei"]["relative_change_pct"]["median"],
   12.52, 2)
ck("normalisation shift, nuclei, maximum (Supplementary Table 13)", oc["nuclei"]["relative_change_pct"]["max"],
   47.86, 2)
FORMS = {}
for c, mean_, medn in (("mc3t3", 5.24, 5.93), ("atdc5", 5.22, 5.91)):
    s_ = rd(f"source_prior_stat_{c}_actin_per_spheroid")
    FORMS[c] = (med(s_.cc_prior_mean), med(s_.cc_prior_median))
    ck(f"mean form on {c}", FORMS[c][0], mean_, 2)
    ck(f"median form on {c}", FORMS[c][1], medn, 2)
for t, v in (("actin", 13), ("nuclei", 3)):
    for c in CK:
        s_ = rd(f"source_prior_stat_{c}_{t}_per_spheroid")
        ck(f"the two forms differ, {t}, {c}, per cent (about {v})",
           abs(100 * (med(s_.cc_prior_median) / med(s_.cc_prior_mean) - 1)), v, 0)
ck("the ten initialisations' medians extend on both sides of the two forms, both cell types",
   all(min(MED10[c]) < min(FORMS[c]) and max(MED10[c]) > max(FORMS[c]) for c in CK), True)
ck("both forms more rim-heavy than the ground truth of either test cell type",
   all(min(FORMS[c]) > med(T(k, "actin").cc_truth) for c in CK for k in CK), True)
ck("smoothing scale, pixels", na["density_sigma"], 5.5218, 4)
fs = rd("nuclei_crossdate_fold_summary")
sig = fs.loc[fs.status == "validation", "sigma"].tolist()
assert len(sig) == 5, sig
ck("scales for the other five folds, low", min(sig), 5.89, 2)
ck("scales for the other five folds, high", max(sig), 6.09, 2)
adm = {}
for t in TG:
    for r, gr in rd(f"dilated_ladder_{t}_per_spheroid").groupby("receptive_field_px"):
        fo = gr.groupby("fold").agg(r1=("resid_r1", "median"), r5=("resid_r5", "median"))
        adm[(t, int(r))] = fo
ad = adm[("nuclei", 19)]
ck("19-pixel nuclei setting positive in, of six folds", int((ad.r5 > 0).sum()), 5)
ck("19-pixel nuclei setting above its Step 1 value on", int((ad.r5 > ad.r1).sum()), 3)
ck("every other setting passed on every date",
   all(bool(((fo.r5 > 0) & (fo.r5 > fo.r1)).all()) for key, fo in adm.items() if key != ("nuclei", 19)), True)
ck("linear-model window, pixels (2 x 4 x 8 + 1 for the Gaussian, + 2 for the gradient)",
   2 * 4 * 8 + 1 + 2, 67)


def level(p, f):
    """Mean log10 power of the three bins around f's, binned as src/gridding_check.py's radial_spectrum."""
    k = min(int(f * 2 * len(p)), len(p) - 1)
    return float(np.mean(np.log10(p[k - 1:k + 2])))


under, rises, n_spec, n_sec = [], 0, 0, set()
for t in TG:
    gs = rd(f"gridding_spectra_{t}_per_spheroid")
    sp = {key: gr.sort_values("frequency_cycles_px").power_normalised.to_numpy(float)
          for key, gr in gs.groupby(["series", "id"])}
    for i in sorted(gs.id.unique()):
        n_sec.add(i)
        big_, truth = sp[("dilated d64", i)], sp[("truth", i)]
        if t == "nuclei":
            under.append(level(truth, 1 / 4) - level(big_, 1 / 4))
        n_spec += 1
        if level(big_, 0.49) - level(big_, 0.40) > 0:
            rises += 1
            under.append(level(truth, 0.49) - level(big_, 0.49))
ck("hMSC sections of the spectra", len(n_sec), 3)
ck("259-pixel spectra rising towards the 2-pixel lattice frequency (five of the six)", (rises, n_spec), (5, 6))
ck("both features below the ground-truth spectrum, decades, least", min(under), 2.2, 1)
ck("both features below the ground-truth spectrum, decades, most", max(under), 3.0, 1)
tm = pd.read_csv(OUT + "trained_models.csv")
ck("current models with one spheroid on both sides of a split",
   int((tm[tm.status == "current"].spheroid_on_both_sides == True).sum()), 0)   # noqa: E712

print(f"\n{N['ok']} claims agree, {N['fail']} disagree")
sys.exit(1 if N["fail"] else 0)
