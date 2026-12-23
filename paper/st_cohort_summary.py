#!/usr/bin/env python3
r"""
st_cohort_summary.py - Supplementary Table 1, the full-brightfield and outline-only models by target
and cohort, as printed: one quantity per row; columns F-actin and nuclei on hMSC (30 sections held
out, each by the model of its fold, trained on the other five imaging days), MC3T3-E1 (11) and ATDC5
(7) (transfer, the model trained on all 30), all at the primary initialisation.

Rows: the gain in residual correlation in the outer shell and the core with the n positive, the
ground-truth core SD, the relative core residual SD, the four measures of both models with the n better (a
tie counts as not better), and, hMSC only, Spearman of the shell-to-core ratio with the ground truth
and the n nearer it on logs. Every number the text quotes from the table is asserted, and the note
beside it is the printed legend.

Run:  python paper/st_cohort_summary.py
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tablekit as T  # noqa: E402
from data import SEEDS, csv, gmed_ratio, med  # noqa: E402

sys.path.insert(0, str(T.HERE.parent / "src"))
import prose_numbers as PN  # noqa: E402
from dataset import load_config  # noqa: E402

N = {"hmsc": 30, "mc3t3": 11, "atdc5": 7}
TRANSFER = ("mc3t3", "atdc5")
TARGET_NAME = {"actin": "F-actin", "nuclei": "Nuclei"}
BAND_GROUP = {"hmsc": "hmsc_heldout", "mc3t3": "mc3t3", "atdc5": "atdc5"}
EVALUATION = {"hmsc": "Held out", "mc3t3": "Transfer", "atdc5": "Transfer"}
NOTE = T.TABLE_OUT / "ST_cohort_summary_note.md"
TITLE = "Summary of the full-brightfield and outline-only models by target and cohort"

GAIN = "Gain in residual correlation within the"
COL = {
    "shell_med": f"{GAIN} outer shell, median",
    "shell_pos": f"{GAIN} outer shell, n positive",
    "core_med": f"{GAIN} core, median",
    "core_pos": f"{GAIN} core, n positive",
    "sd_true": "Ground-truth core SD, median",
    "retained": "Relative core residual SD (%)",
    "track_full": "Shell-to-core ratio, correlation with the ground truth, full-brightfield model",
    "track_geom": "Shell-to-core ratio, correlation with the ground truth, outline-only model",
    "track_near": "Shell-to-core ratio, n full-brightfield model nearer the ground truth",
}
SCORES = (("rc", "Residual correlation", 2, True), ("p", "Pearson correlation", 2, True),
          ("ssim", "SSIM", 2, True), ("nrmse", "NRMSE", 2, False))
HIGHER = {k: h for k, _, _, h in SCORES}
for key, name, _, higher in SCORES:
    COL[f"{key}_full"] = f"{name}, full-brightfield model, median"
    COL[f"{key}_geom"] = f"{name}, outline-only model, median"
    COL[f"{key}_n"] = f"{name}, n full-brightfield model better" + ("" if higher else " (lower)")
PLACES = {"shell_med": 3, "core_med": 3, "sd_true": 3, "retained": 1,
          "track_full": 3, "track_geom": 3, **{f"{k}_{a}": p for k, _, p, _ in SCORES
                                                for a in ("full", "geom")}}
TIES = {("actin", "ssim"): 1}
ORDER = ["shell_med", "shell_pos", "core_med", "core_pos", "sd_true", "retained",
         *[f"{k}_{a}" for k, *_ in SCORES for a in ("full", "geom", "n")],
         "track_full", "track_geom", "track_near"]

# The numbers the text quotes from or beside this table, by cell, at its precision, the plus sign dropped.
TRAIN, ACROSS = "Results, the training cell type", "Results, across cell types"
TRACKING, PLACEMENT = "Results, placement in the training cell type", "Results, the error lay in the core"
QUOTED = [
    (TRAIN, "actin", "hmsc", "rc_full", "0.48"), (TRAIN, "actin", "hmsc", "rc_geom", "0.16"),
    (TRAIN, "nuclei", "hmsc", "rc_full", "0.33"), (TRAIN, "nuclei", "hmsc", "rc_geom", "0.13"),
    (TRAIN, "actin", "hmsc", "rc_n", 30), (TRAIN, "nuclei", "hmsc", "rc_n", 30),
    (TRAIN, "actin", "hmsc", "p_full", "0.72"), (TRAIN, "actin", "hmsc", "ssim_full", "0.56"),
    (TRAIN, "actin", "hmsc", "nrmse_full", "0.14"),
    (TRAIN, "actin", "hmsc", "shell_med", "0.309"), (TRAIN, "actin", "hmsc", "core_med", "0.043"),
    (TRAIN, "actin", "hmsc", "retained", "28.5"), (TRAIN, "nuclei", "hmsc", "retained", "40.1"),
    (ACROSS, "actin", "mc3t3", "rc_full", "0.35"), (ACROSS, "actin", "atdc5", "rc_full", "0.29"),
    (ACROSS, "nuclei", "mc3t3", "rc_full", "0.44"), (ACROSS, "nuclei", "atdc5", "rc_full", "0.44"),
    (ACROSS, "actin", "mc3t3", "shell_med", "0.238"), (ACROSS, "actin", "atdc5", "shell_med", "0.221"),
    (ACROSS, "actin", "mc3t3", "core_med", "0.020"), (ACROSS, "actin", "atdc5", "core_med", "0.009"),
    (ACROSS, "actin", "mc3t3", "retained", "8.8"), (ACROSS, "actin", "atdc5", "retained", "7.8"),
    (TRACKING, "actin", "hmsc", "track_full", "0.63"), (TRACKING, "actin", "hmsc", "track_geom", "0.58"),
    (TRACKING, "nuclei", "hmsc", "track_full", "0.87"), (TRACKING, "nuclei", "hmsc", "track_geom", "0.65"),
    (PLACEMENT, "actin", "mc3t3", "retained", "8.8"),
]
# as the text quotes them, at its precision: nuclei's relative core residual SD over F-actin's
NUCLEI_OVER_ACTIN = {"mc3t3": "3.6", "atdc5": "4.5"}
# as the text quotes them: transferred F-actin sections each score favours, and evaluations with a gain
F_ACTIN_COUNTS = {"p": 11, "ssim": 12, "nrmse_outline": 12, "rc": 17}
EVALUATIONS_WITH_A_GAIN = 34
# counted on a linear scale; the printed count is taken on logarithms, and for F-actin the two differ
NEAR_LINEAR = {"actin": 16, "nuclei": 22}


def same(a, b, what, tol=0.0):
    """Raise unless both per-section columns are finite, of one shape, and equal within tol."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape or not np.all(np.isfinite(a) & np.isfinite(b)) \
            or np.max(np.abs(a - b)) > tol:
        raise AssertionError(f"{what}: the two tables disagree")


def paired(full, geom, higher, what, ties=0):
    """Both medians and the n full-brightfield model better; a tie is not better, and only `ties` pass."""
    full, geom = np.asarray(full, float), np.asarray(geom, float)
    if not (np.all(np.isfinite(full)) and np.all(np.isfinite(geom))):
        raise AssertionError(f"{what}: a missing score")
    if int(np.sum(full == geom)) != ties:
        raise AssertionError(f"{what}: {int(np.sum(full == geom))} ties, expected {ties}")
    better = full > geom if higher else full < geom
    return med(full), med(geom), int(better.sum())


def retained_share(d, what):
    """Relative core residual SD, per cent, as the exponentiated median log-ratio, and two unprinted forms."""
    ratio = (d.sd_pred_core_r5 / d.sd_truth_core_r5).to_numpy(float)
    if not (np.all(np.isfinite(ratio)) and np.all(ratio > 0)):
        raise AssertionError(f"{what}: a core SD ratio that is not finite and positive")
    return (100.0 * gmed_ratio(d.sd_pred_core_r5, d.sd_truth_core_r5), 100.0 * med(ratio),
            100.0 * med(d.sd_pred_core_r5) / med(d.sd_truth_core_r5))


def band(ck, t):
    d = csv("band_residual_per_spheroid")
    d = d[(d.group == BAND_GROUP[ck]) & (d.role == t)].set_index("id").sort_index()
    if len(d) != N[ck]:
        raise AssertionError(f"{ck} {t}: {len(d)} sections in the band table")
    same(d.sd_truth_core_r5, d.sd_truth_core_r1, f"{ck} {t} true core SD at Steps 5 and 1")
    out = {}
    for b in ("shell", "core"):
        gain = (d[f"r_{b}_r5"] - d[f"r_{b}_r1"]).to_numpy(float)
        if not np.all(np.isfinite(gain)):
            raise AssertionError(f"{ck} {t} {b}: a missing band concordance")
        out[f"{b}_med"], out[f"{b}_pos"] = med(gain), int((gain > 0).sum())
    out["sd_true"] = med(d.sd_truth_core_r5)
    out["retained"], out["retained_plain"], out["retained_of_medians"] = retained_share(
        d, f"{ck} {t}")
    return d, out


def hmsc_scores(t, d_band, cfg):
    e = csv(f"{t}_endpoint_crossdate_per_spheroid").set_index("id").sort_index()
    if list(e.index) != list(d_band.index):
        raise AssertionError(f"hMSC {t}: the endpoint and band tables hold different sections")
    if e.fold.nunique() != 6:
        raise AssertionError(f"hMSC {t}: {e.fold.nunique()} folds, expected six")
    rc_full, rc_geom = ("resid_bf", "resid_sil") if t == "actin" else ("dres_bf", "dres_sil")
    same(d_band.r_all_r5, e[rc_full], f"hMSC {t} full residual concordance, band against endpoint")
    same(d_band.r_all_r1, e[rc_geom], f"hMSC {t} geometry residual concordance, band against endpoint")
    if t == "actin":
        p, ssim = (e.voi_p_bf, e.voi_p_sil), (e.bf_voi_ssim, e.sil_voi_ssim)
    else:
        # the input-series tables hold the same fold models, but the `endpoint_crossdate` table rounds NRMSE
        # to four decimals where the input series gives five
        r5 = csv("nuclei_ladder_refit_per_spheroid").set_index("id").loc[e.index]
        r1 = csv("nuclei_ladder_base_per_spheroid").set_index("id").loc[e.index]
        same(r5.dres_r5, e.dres_bf, "hMSC nuclei Step 5, ladder against endpoint")
        same(r1.dres_r1, e.dres_sil, "hMSC nuclei Step 1, ladder against endpoint")
        same(r5.cc_r5, e.cc_bf, "hMSC nuclei Step 5 shell-to-core, ladder against endpoint")
        same(r1.cc_r1, e.cc_sil, "hMSC nuclei Step 1 shell-to-core, ladder against endpoint")
        same(r5.voi_nrmse_r5, e.bf_voi_nrmse, "hMSC nuclei Step 5 NRMSE", tol=5.01e-5)
        same(r1.voi_nrmse_r1, e.sil_voi_nrmse, "hMSC nuclei Step 1 NRMSE", tol=5.01e-5)
        p, ssim = (r5.voi_p_r5, r1.voi_p_r1), (r5.voi_ssim_r5, r1.voi_ssim_r1)
    out = {}
    for key, arms in (("rc", (e[rc_full], e[rc_geom])), ("p", p), ("ssim", ssim),
                      ("nrmse", (e.bf_voi_nrmse, e.sil_voi_nrmse))):
        out[f"{key}_full"], out[f"{key}_geom"], out[f"{key}_n"] = paired(
            *arms, HIGHER[key], f"hMSC {t} {key}", ties=TIES.get((t, key), 0))
    pp = PN.placement_parity(cfg, t)
    lt, lf, lg = (np.log(e[c].to_numpy(float)) for c in ("cc_truth", "cc_bf", "cc_sil"))
    near = int((np.abs(lf - lt) < np.abs(lg - lt)).sum())
    et, ef, eg = (e[c].to_numpy(float) for c in ("cc_truth", "cc_bf", "cc_sil"))
    near_linear = int((np.abs(ef - et) < np.abs(eg - et)).sum())
    rs_full, rs_geom = (float(spearmanr(et, x).statistic) for x in (ef, eg))
    if pp["n"] != N["hmsc"] or pp["full_nearer_truth"] != f"{near}/{N['hmsc']}" \
            or abs(pp["full_vs_truth"] - rs_full) > 5e-5 or abs(pp["geometry_vs_truth"] - rs_geom) > 5e-5:
        raise AssertionError(f"hMSC {t}: prose_numbers and the endpoint table disagree")
    out["track_full"], out["track_geom"] = rs_full, rs_geom
    out["track_near"], out["track_near_linear"] = near, near_linear
    return out


def transfer_scores(ck, t, d_band, seed=0):
    mc = csv(f"transfer_metcal_{ck}_{t}_per_spheroid", seed).set_index("id").sort_index()
    fl = csv(f"transfer_floor_{ck}_{t}_per_spheroid", seed).set_index("id").sort_index()
    if list(mc.index) != list(d_band.index) or list(fl.index) != list(d_band.index):
        raise AssertionError(f"{ck} {t} seed {seed}: the transfer and band tables hold different "
                             f"sections")
    tag = f"{ck} {t} seed {seed}"
    same(mc.resid_full, fl.resid_full, f"{tag} full residual concordance, metcal against floor")
    same(mc.resid_geom, fl.resid_geom, f"{tag} geometry residual concordance, metcal against floor")
    same(mc.nrmse_full, fl.nrmse_full, f"{tag} full NRMSE, metcal against floor")
    same(mc.nrmse_geom, fl.nrmse_geom, f"{tag} geometry NRMSE, metcal against floor")
    same(d_band.r_all_r5, mc.resid_full, f"{tag} full residual concordance, band against metcal")
    same(d_band.r_all_r1, mc.resid_geom, f"{tag} geometry residual concordance, band against metcal")
    out = {}
    for key, arms in (("rc", (mc.resid_full, mc.resid_geom)), ("p", (fl.voi_p_full, fl.voi_p_geom)),
                      ("ssim", (mc.ssim_full, mc.ssim_geom)),
                      ("nrmse", (mc.nrmse_full, mc.nrmse_geom))):
        out[f"{key}_full"], out[f"{key}_geom"], out[f"{key}_n"] = paired(*arms, HIGHER[key],
                                                                          f"{tag} {key}")
    return out


def fmt(key, v):
    if v is None:
        return ""
    if key in PLACES:
        return T.fixed(v, PLACES[key])
    return str(int(v))


def build():
    """The table as printed: target, cohort, evaluation and n as header rows, then one row per quantity."""
    cfg = load_config()
    raw, columns = {}, []
    for t in ("actin", "nuclei"):
        for ck in ("hmsc", "mc3t3", "atdc5"):
            d, vals = band(ck, t)
            vals.update(hmsc_scores(t, d, cfg) if ck == "hmsc" else transfer_scores(ck, t, d))
            for k in ("track_full", "track_geom", "track_near"):
                vals.setdefault(k, None)
            raw[(t, ck)] = vals
            columns.append((t, ck, len(d)))
    rows = [["Cohort"] + [T.CELL_TYPE[ck] for _t, ck, _n in columns],
            ["Evaluation"] + [EVALUATION[ck] for _t, ck, _n in columns],
            ["n"] + [str(n) for _t, _ck, n in columns]]
    rows += [[COL[k]] + [fmt(k, raw[(t, ck)][k]) for t, ck, _n in columns] for k in ORDER]
    header = ["Target"] + [TARGET_NAME[t] for t, _ck, _n in columns]
    return pd.DataFrame(rows, columns=header), raw


def check(df, raw):
    """Every number the text quotes from the table, at the text's precision."""
    for where, t, ck, key, quoted in QUOTED:
        v = raw[(t, ck)][key]
        ok = int(v) == quoted if isinstance(quoted, int) else T.fixed(v, len(quoted.split(".")[1])) == quoted
        if not ok:
            raise AssertionError(f"{where}, {t} {ck} {key}: the text quotes {quoted}, the data give {v}")
    if [int(x) for x in df.iloc[2, 1:]] != [N[ck] for _t in ("actin", "nuclei") for ck in N]:
        raise AssertionError("a cohort is not its stated size")
    for ck, quoted in NUCLEI_OVER_ACTIN.items():
        fold = raw[("nuclei", ck)]["retained"] / raw[("actin", ck)]["retained"]
        if T.fixed(fold, 1) != quoted:
            raise AssertionError(f"{ck}: nuclei's relative core residual SD is {fold:.2f} times "
                                 f"F-actin's, the text {quoted}")
    got = {"p": sum(raw[("actin", ck)]["p_n"] for ck in TRANSFER),
           "ssim": sum(raw[("actin", ck)]["ssim_n"] for ck in TRANSFER),
           "nrmse_outline": sum(N[ck] - raw[("actin", ck)]["nrmse_n"] for ck in TRANSFER),
           "rc": sum(raw[("actin", ck)]["rc_n"] for ck in TRANSFER)}
    if got != F_ACTIN_COUNTS:
        raise AssertionError(f"transferred F-actin, counts of 18: {got}, the text {F_ACTIN_COUNTS}")
    if sum(raw[(t, ck)]["rc_n"] for t in ("actin", "nuclei") for ck in TRANSFER) != EVALUATIONS_WITH_A_GAIN:
        raise AssertionError(f"the full-brightfield model is not above the outline-only model in "
                             f"{EVALUATIONS_WITH_A_GAIN} of 36")
    for t, k in NEAR_LINEAR.items():
        if raw[(t, "hmsc")]["track_near_linear"] != k:
            raise AssertionError(f"hMSC {t}: {raw[(t, 'hmsc')]['track_near_linear']} nearer the ground "
                                 f"truth on a linear scale, not {k}")
    if raw[("actin", "hmsc")]["track_near_linear"] == raw[("actin", "hmsc")]["track_near"]:
        raise AssertionError("hMSC F-actin: the scale no longer changes the count the legend qualifies")
    for t in ("actin", "nuclei"):
        for ck in TRANSFER:
            if abs(raw[(t, ck)]["retained"] - raw[(t, ck)]["retained_plain"]) > 1e-9:
                raise AssertionError(f"{t} {ck}: odd n, yet the two medians differ")
    print(f"  {len(QUOTED)} quoted numbers, the fold ratios, the transfer counts and the linear "
          f"shell-to-core counts asserted")


def ten_initialisations(raw):
    """At every initialisation, nuclei's relative core residual SD is over twice F-actin's, both cohorts."""
    for s in SEEDS:
        b = csv("band_residual_per_spheroid") if s == 0 else csv("band_residual_transfer_per_spheroid", s)
        for ck in TRANSFER:
            kept = {}
            for t in ("actin", "nuclei"):
                d = b[(b.group == ck) & (b.role == t)].set_index("id").sort_index()
                if len(d) != N[ck]:
                    raise AssertionError(f"seed {s} {ck} {t}: {len(d)} sections in the band table")
                transfer_scores(ck, t, d, seed=s)
                kept[t] = retained_share(d, f"seed {s} {ck} {t}")[0]
                if s == 0 and abs(kept[t] - raw[(t, ck)]["retained"]) > 1e-12:
                    raise AssertionError(f"{ck} {t}: seed 0 here is not the table's cell")
            if not kept["nuclei"] > 2 * kept["actin"]:
                raise AssertionError(f"seed {s} {ck}: nuclei's relative core residual SD "
                                     f"{kept['nuclei']:.1f} per cent, not more than twice F-actin's "
                                     f"{kept['actin']:.1f}")
    print("  ten initialisations: nuclei's relative core residual SD more than twice F-actin's at every "
          "one")


def write_note():
    """The table note: the printed title and legend, with the counts read from the data."""
    ((tie_t, tie_score), tie_n), = TIES.items()
    if (tie_t, tie_score, tie_n) != ("actin", "ssim", 1):
        raise AssertionError("the note's tie sentence names one SSIM tie, in F-actin")
    text = (
        f"**{TITLE}.** "
        f"The hMSC columns give results for the {N['hmsc']} hMSC optical sections, each predicted by a "
        "model trained on sections from the other five imaging days (held out). The MC3T3-E1 and ATDC5 "
        "columns give the "
        f"{N['mc3t3']} and {N['atdc5']} sections of these cell types, predicted by the model trained on "
        f"all {N['hmsc']} hMSC sections (transfer). All values are at the primary initialisation, and n "
        "is the number of sections. The gain in residual correlation is the per-section difference, "
        "full-brightfield model (Step 5) minus outline-only model (Step 1). The ground-truth core SD is "
        "the standard deviation, in normalised intensity, of the ground truth’s residual within the "
        "core. Relative core residual SD is the standard deviation of the predicted residual in the core "
        "expressed as a percentage of the corresponding ground-truth value. "
        "For nuclei, residual correlation and the core SD were computed on the density field. In the "
        "counts of sections in which the full-brightfield model scored better, a tie counts as not "
        "better. One tie occurred, in the SSIM of one hMSC F-actin optical section. The Spearman "
        "correlation of the shell-to-core ratio with the ground truth is given for the hMSC sections "
        "only. The last row gives the number of hMSC sections in which the full-brightfield model’s "
        "ratio was nearer the ground-truth ratio on a logarithmic scale. The measures, the regions over "
        "which they were computed, and their summaries are defined in the Methods.\n")
    if re.search(r"(?<![A-Za-z0-9])-|-(?=\d)| - ", text):
        raise AssertionError("the note carries a hyphen where a minus sign or a dash belongs")
    NOTE.write_text(text, encoding="utf-8")
    print(f"  note -> {NOTE.name} ({len(text.split())} words)")


if __name__ == "__main__":
    table, values = build()
    check(table, values)
    ten_initialisations(values)
    T.write("ST_cohort_summary", table)
    write_note()
