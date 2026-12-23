#!/usr/bin/env python3
r"""
one_per_spheroid_recount.py - the headline measures counted three ways: by section, as the paper counts
them; by spheroid, with the sections of one spheroid averaged; and over every choice of one section per
spheroid. Reads the manifest's spheroid_group column and the per-section tables in the outputs. No model.

Averaging works on the scale a column is summarised on: shell-to-core ratios and standard deviations
(columns cc_* and sd_*) on logarithms, correlations and scores arithmetically. A choice keeps one
section of every spheroid that has two: four choices on MC3T3-E1, eight on hMSC. ATDC5 has no pair.

Outputs:  one_per_spheroid_recount.csv
Run:      python src/one_per_spheroid_recount.py
"""

import itertools
import warnings

import numpy as np
import pandas as pd

from dataset import manifest, load_config

warnings.filterwarnings("ignore")
SEEDS = range(10)
TRACK = "Spearman"


def med(x):
    return float(np.median(np.asarray(x, dtype=float)))


def gmed(num, den):
    return float(np.exp(np.median(np.log(np.asarray(num, dtype=float) / np.asarray(den, dtype=float)))))


def spearman(a, b):
    a, b = pd.Series(np.asarray(a, dtype=float)).rank(), pd.Series(np.asarray(b, dtype=float)).rank()
    return float(np.corrcoef(a, b)[0, 1])


def pearson(a, b):
    return float(np.corrcoef(np.asarray(a, dtype=float), np.asarray(b, dtype=float))[0, 1])


def track(pred, truth):
    """The tracking statistic: predicted against true shell-to-core, Spearman."""
    return spearman(pred, truth)


def collapse(df, group, keys=()):
    """One row per spheroid: cc_* and sd_* averaged on logarithms, other numbers arithmetically."""
    d = df.copy()
    d["sph"] = d.id.map(lambda i: group.get(i, i))
    num = [c for c in d.columns if c not in ("id", "sph", *keys) and pd.api.types.is_numeric_dtype(d[c])]
    logs = [c for c in num if c.startswith("cc_") or c.startswith("sd_")]
    for c in logs:
        d[c] = np.log(d[c].astype(float))
    g = d.groupby(["sph", *keys], sort=False)[num].mean().reset_index()
    for c in logs:
        g[c] = np.exp(g[c])
    return g.rename(columns={"sph": "id"})


MC = {"n": "sections, or spheroids when averaged",
      "err_actin": "F-actin error in radial placement: exp of the median per-section log(predicted/true shell-to-core)",
      "err_nuclei": "nuclei error in radial placement, as err_actin",
      "truth_actin": "F-actin median true shell-to-core", "pred_actin": "F-actin median predicted shell-to-core",
      "truth_nuclei": "nuclei median true shell-to-core",
      "rres_actin": "F-actin median residual correlation, full input",
      "rres_nuclei": "nuclei median residual correlation, full input",
      "above_actin": "F-actin sections with predicted shell-to-core above the truth's (count)",
      "gain_pos_actin": "F-actin sections where the full input's residual correlation exceeds geometry's (count)",
      "gain_pos_nuclei": "nuclei, as gain_pos_actin (count)",
      "sp_truth": "F-actin Spearman of predicted with true shell-to-core",
      "sp_outline": "F-actin Spearman of predicted with geometry-only shell-to-core",
      "sp_truth_n": "nuclei Spearman of predicted with true shell-to-core",
      "sp_outline_n": "nuclei Spearman of predicted with geometry-only shell-to-core",
      "inrange_actin": "F-actin sections with predicted shell-to-core inside the true range (count)",
      "inrange_nuclei": "nuclei, as inrange_actin (count)"}


def mc_stats(a, n):
    def inrange(d):
        return int(((d.cc_full >= d.cc_truth.min()) & (d.cc_full <= d.cc_truth.max())).sum())
    return {"n": len(a), "err_actin": gmed(a.cc_full, a.cc_truth), "err_nuclei": gmed(n.cc_full, n.cc_truth),
            "truth_actin": med(a.cc_truth), "pred_actin": med(a.cc_full), "truth_nuclei": med(n.cc_truth),
            "rres_actin": med(a.resid_full), "rres_nuclei": med(n.resid_full),
            "above_actin": int((a.cc_full > a.cc_truth).sum()),
            "gain_pos_actin": int((a.resid_delta > 0).sum()), "gain_pos_nuclei": int((n.resid_delta > 0).sum()),
            "sp_truth": spearman(a.cc_full, a.cc_truth), "sp_outline": spearman(a.cc_full, a.cc_geom),
            "sp_truth_n": spearman(n.cc_full, n.cc_truth), "sp_outline_n": spearman(n.cc_full, n.cc_geom),
            "inrange_actin": inrange(a), "inrange_nuclei": inrange(n)}


HM = {"n": "sections, or spheroids when averaged",
      "rres_full_actin": "F-actin median residual correlation, full input, held out by date",
      "rres_outline_actin": "F-actin median residual correlation, geometry only, held out by date",
      "full_above_actin": "F-actin sections where the full input's residual correlation exceeds geometry's (count)",
      "rres_full_nuclei": "nuclei median residual correlation, full input, held out by date",
      "rres_outline_nuclei": "nuclei median residual correlation, geometry only, held out by date",
      "full_above_nuclei": "nuclei, as full_above_actin (count)",
      "truth_actin": "F-actin median true shell-to-core", "truth_nuclei": "nuclei median true shell-to-core",
      "shell_gain": "F-actin median paired gain in shell-band residual correlation, step 1 to step 5",
      "core_gain": "F-actin median paired gain in core-band residual correlation, step 1 to step 5",
      "kept_actin": "F-actin core variability retained, per cent: 100 x exp median log(SD predicted / SD true core), step 5",
      "kept_nuclei": "nuclei core variability retained, as kept_actin",
      "step34_actin": "F-actin median paired change in residual correlation, step 3 to step 4",
      "step45_actin": "F-actin median paired change in residual correlation, step 4 to step 5",
      "step34_nuclei": "nuclei median paired change in residual correlation, step 3 to step 4",
      "step45_nuclei": "nuclei median paired change in residual correlation, step 4 to step 5",
      "track_full_actin": f"F-actin tracking, {TRACK}: predicted (full input) against true shell-to-core",
      "track_outline_actin": f"F-actin tracking, {TRACK}: predicted (geometry only) against true shell-to-core",
      "track_full_nuclei": f"nuclei tracking, {TRACK}: predicted (full input) against true shell-to-core",
      "track_outline_nuclei": f"nuclei tracking, {TRACK}: predicted (geometry only) against true shell-to-core",
      "pearson_actin": "F-actin median Pearson in the evaluation region, full input",
      "ssim_actin": "F-actin median SSIM in the evaluation region, full input",
      "nrmse_actin": "F-actin median NRMSE in the evaluation region, full input"}


def hm_stats(A, N, B, R, Q):
    ba, bn = B[B.role == "actin"], B[B.role == "nuclei"]
    return {"n": len(A), "rres_full_actin": med(A.resid_bf), "rres_outline_actin": med(A.resid_sil),
            "full_above_actin": int((A.resid_bf > A.resid_sil).sum()),
            "rres_full_nuclei": med(N.dres_bf), "rres_outline_nuclei": med(N.dres_sil),
            "full_above_nuclei": int((N.dres_bf > N.dres_sil).sum()),
            "truth_actin": med(A.cc_truth), "truth_nuclei": med(N.cc_truth),
            "shell_gain": med(ba.r_shell_r5 - ba.r_shell_r1), "core_gain": med(ba.r_core_r5 - ba.r_core_r1),
            "kept_actin": 100 * gmed(ba.sd_pred_core_r5, ba.sd_truth_core_r5),
            "kept_nuclei": 100 * gmed(bn.sd_pred_core_r5, bn.sd_truth_core_r5),
            "step34_actin": med(R.resid_r4 - R.resid_r3), "step45_actin": med(R.resid_r5 - R.resid_r4),
            "step34_nuclei": med(Q.dres_r4 - Q.dres_r3), "step45_nuclei": med(Q.dres_r5 - Q.dres_r4),
            "track_full_actin": track(A.cc_bf, A.cc_truth), "track_outline_actin": track(A.cc_sil, A.cc_truth),
            "track_full_nuclei": track(N.cc_bf, N.cc_truth), "track_outline_nuclei": track(N.cc_sil, N.cc_truth),
            "pearson_actin": med(A.voi_p_bf), "ssim_actin": med(A.bf_voi_ssim), "nrmse_actin": med(A.bf_voi_nrmse)}


def choices(ids, group):
    """Every set of sections to drop that leaves one section per spheroid."""
    per = {}
    for i in ids:
        per.setdefault(group[i], []).append(i)
    multi = [sorted(v) for _, v in sorted(per.items()) if len(v) > 1]
    return [sorted(i for m, k in zip(multi, kept) for i in m if i != k) for kept in itertools.product(*multi)]


def rows_for(cohort, desc, by_section, by_spheroid, per_choice, n_choices):
    out = []
    for k, est in desc.items():
        v = [c[k] for c in per_choice]
        out.append({"cell_type": cohort, "measure": k, "estimator": est, "by_section": by_section[k],
                    "by_spheroid_averaged": by_spheroid[k], "choice_min": min(v), "choice_max": max(v),
                    "n_choices": n_choices, "seed": 0})
    return out


def main():
    cfg = load_config()
    P = cfg.outputs
    m = manifest(cfg.manifest)
    group = {str(i).strip(): str(g).strip() for i, g in zip(m.spheroid_id, m.spheroid_group)
             if isinstance(g, str) and g.strip()}
    rd = lambda name, s=0: pd.read_csv(P / f"{name}{'' if s == 0 else f'_seed{s}'}.csv")
    T = lambda ck, t, s=0: rd(f"transfer_metcal_{ck}_{t}_per_spheroid", s)
    rows = []

    a, n = T("mc3t3", "actin"), T("mc3t3", "nuclei")
    assert list(a.id) == list(n.id) and all(i in group for i in a.id)
    drops = choices(list(a.id), group)
    per = [mc_stats(a[~a.id.isin(d)], n[~n.id.isin(d)]) for d in drops]
    rows += rows_for("MC3T3-E1", MC, mc_stats(a, n), mc_stats(collapse(a, group), collapse(n, group)),
                     per, len(drops))
    for t in ("actin", "nuclei"):
        tabs = {s: T("mc3t3", t, s) for s in SEEDS}
        e = [gmed(d.cc_full, d.cc_truth) for d in tabs.values()]
        e2 = [gmed(collapse(d, group).cc_full, collapse(d, group).cc_truth) for d in tabs.values()]
        ec = [[gmed(d[~d.id.isin(x)].cc_full, d[~d.id.isin(x)].cc_truth) for d in tabs.values()] for x in drops]
        for name, f in (("min", min), ("max", max), ("median", lambda v: float(np.median(v)))):
            v = [f(x) for x in ec]
            rows.append({"cell_type": "MC3T3-E1", "measure": f"err_{t}_{name}_over_seeds",
                         "estimator": f"{name} over the ten initialisations of err_{t}",
                         "by_section": f(e), "by_spheroid_averaged": f(e2), "choice_min": min(v),
                         "choice_max": max(v), "n_choices": len(drops), "seed": "0-9"})
    at = T("atdc5", "actin")
    assert at.id.map(group).nunique() == len(at)
    rows.append({"cell_type": "ATDC5", "measure": "n", "estimator": MC["n"] + "; no pair, so unchanged",
                 "by_section": len(at), "by_spheroid_averaged": len(at), "choice_min": len(at),
                 "choice_max": len(at), "n_choices": 1, "seed": 0})

    ea, en = rd("actin_endpoint_crossdate_per_spheroid"), rd("nuclei_endpoint_crossdate_per_spheroid")
    b = rd("band_residual_per_spheroid")
    b = b[b.group == "hmsc_heldout"]
    ar = rd("actin_ladder_refit_per_spheroid").merge(rd("actin_ladder_base_per_spheroid"), on="id", suffixes=("", "_b"))
    nr = rd("nuclei_ladder_refit_per_spheroid").merge(rd("nuclei_ladder_base_per_spheroid"), on="id", suffixes=("", "_b"))
    assert all(i in group for i in ea.id) and len(ea) == 30
    drops = choices(list(ea.id), group)
    tabs = (ea, en, b, ar, nr)
    per = [hm_stats(*[x[~x.id.isin(d)] for x in tabs]) for d in drops]
    keys = tuple(c for c in ("role", "group") if c in b.columns)
    avg = hm_stats(collapse(ea, group), collapse(en, group), collapse(b, group, keys), collapse(ar, group),
                   collapse(nr, group))
    rows += rows_for("hMSC", HM, hm_stats(*tabs), avg, per, len(drops))

    out = pd.DataFrame(rows)
    out.to_csv(P / "one_per_spheroid_recount.csv", index=False)
    show = lambda x: f"{x:.3f}" if isinstance(x, float) else str(x)
    for _, r in out.iterrows():
        print(f"  {r.cell_type:8} {r.measure:28} by section {show(r.by_section):>7}  by spheroid "
              f"{show(r.by_spheroid_averaged):>7}  choices {show(r.choice_min)} to {show(r.choice_max)}")
    for i in ("MC016", "MC017", "MC051", "MC052"):
        r, rn = a[a.id == i].iloc[0], n[n.id == i].iloc[0]
        print(f"    {i} F-actin truth {r.cc_truth:.2f} pred {r.cc_full:.2f} r_res {r.resid_full:.3f} | "
              f"nuclei truth {rn.cc_truth:.2f} pred {rn.cc_full:.2f} r_res {rn.resid_full:.3f}")
    for i in ("HM009", "HM010"):
        r, rn = ea[ea.id == i].iloc[0], en[en.id == i].iloc[0]
        print(f"    {i} F-actin truth {r.cc_truth:.2f} pred {r.cc_bf:.2f} r_res {r.resid_bf:.3f} | "
              f"nuclei truth {rn.cc_truth:.2f} pred {rn.cc_bf:.2f} r_res {rn.dres_bf:.3f}")
    print(f"\n  {len(out)} rows written: one_per_spheroid_recount.csv")


if __name__ == "__main__":
    main()
