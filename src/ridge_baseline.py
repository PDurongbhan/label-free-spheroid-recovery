#!/usr/bin/env python3
r"""
ridge_baseline.py - the linear model (ridge regression) on per-pixel filter features of each step's input,
fitted on hMSC sections and scored as the U-Net is.
Features in the mask: the input and its Gaussian mean, local SD and gradient magnitude at SIGMAS, standardised
by the training sections; ALPHA on the weights, none on the intercept, solved over every in-mask pixel.
Predictions are clipped at zero and scored by ladder_eval.score_rung in the U-Net's regions. `--arm ladder`:
Steps 1 to 5 per fold, on its held-out sections. `transfer`: Steps 5 and 1 fitted on all hMSC sections, applied
to MC3T3-E1 (less COHORTS["mc3t3"]["exclude"]) and ATDC5; `foldsrc` adds the pair fitted per fold.
Writes ridge_ladder_{actin,nuclei}_per_spheroid.csv, ridge_ladder_transitions.csv,
ridge_transfer[_foldsrc]_{mc3t3,atdc5}_{actin,nuclei}_per_spheroid.csv and ridge_summary.json, which holds
only what the run that wrote it computed.
Run:  python src/ridge_baseline.py
      python src/ridge_baseline.py --arm ladder|transfer|foldsrc|all
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

from dataset import build_loo_splits, build_hmsc_loo_splits, load_config, qc_map
from measures import load_input, cortex_core_ratio
from measures import read_frozen_sigma
import ladder_common as LC
import ladder_eval as LE

SIGMAS = (1.0, 2.0, 4.0, 8.0)
ALPHA = 1.0
NFEAT = 1 + 3 * len(SIGMAS)
NO_HOLDOUT = "1900-01-01"
FOLDS = ["2020-06-20", "2020-06-23", "2020-06-25", "2020-06-27", "2020-06-30", "2020-07-02"]
DEV = "2020-06-23"
RUNG_TAGS = (("r1", "geometry_only"), ("r2", "geometry_context"), ("r3", "radial_context"),
             ("r4", "outershell_context"), ("r5", "full"))
COHORTS = {
    "mc3t3": {"cell_type": "MC3T3-E1", "exclude": {"MC018", "MC029", "MC032", "MC033"}},
    "atdc5": {"cell_type": "ATDC5",    "exclude": set()},
}
FAMILY = ["resid", "voi_p", "voi_ssim", "voi_mae", "voi_nrmse"]
LOWER_IS_BETTER = {"voi_mae", "voi_nrmse"}


class _FixedNet:
    def __init__(self, pred_hw):
        self._p = torch.from_numpy(pred_hw.astype("float32"))[None, None]
    def __call__(self, x):
        return self._p.to(x.device if hasattr(x, "device") else "cpu")
    def eval(self):
        return self
    def to(self, *a, **k):
        return self


def features(A):
    out = [A]
    for s in SIGMAS:
        g = gaussian_filter(A, s)
        g2 = gaussian_filter(A * A, s)
        var = np.clip(g2 - g * g, 0.0, None)
        gy, gx = np.gradient(g)
        out += [g, np.sqrt(var), np.sqrt(gy * gy + gx * gx)]
    return np.stack(out, axis=-1)


def fit_ridge(cfg, records, rung, role):
    n = 0
    s1 = np.zeros(NFEAT); s2 = np.zeros(NFEAT)
    for rec in records:
        q = LC.frozen_quantities(cfg, rec["id"], LC.SIZE)
        F = features(LC.build_rung(rung, q))[q["M"]]
        n += F.shape[0]; s1 += F.sum(0); s2 += (F * F).sum(0)
    mu = s1 / n
    sd = np.sqrt(np.clip(s2 / n - mu * mu, 1e-12, None))

    XtX = np.zeros((NFEAT + 1, NFEAT + 1)); Xty = np.zeros(NFEAT + 1)
    for rec in records:
        q = LC.frozen_quantities(cfg, rec["id"], LC.SIZE)
        F = (features(LC.build_rung(rung, q))[q["M"]] - mu) / sd
        X = np.hstack([F, np.ones((F.shape[0], 1))])
        y = LE.load_truth(cfg, rec, role)[q["M"]]
        XtX += X.T @ X; Xty += X.T @ y
    R = np.eye(NFEAT + 1) * ALPHA; R[-1, -1] = 0.0
    return {"w": np.linalg.solve(XtX + R, Xty), "mu": mu, "sd": sd,
            "n_pixels": int(n), "n_specimens": len(records)}


def predict(cfg, model, sid, rung):
    q = LC.frozen_quantities(cfg, sid, LC.SIZE)
    F = (features(LC.build_rung(rung, q))[q["M"]] - model["mu"]) / model["sd"]
    X = np.hstack([F, np.ones((F.shape[0], 1))])
    p = np.zeros_like(q["S"], dtype=np.float64)
    p[q["M"]] = X @ model["w"]
    return q, np.clip(p, 0.0, None)



def score_pred(q, truth, pred, role, arm, rung, sigma, dev, cc_t):
    s = LE.score_rung(_FixedNet(pred), LC.build_rung(rung, q), q, LE.score_mask(q, role, arm),
                      truth, role, sigma=sigma, dev=dev)
    sh, co, _ = LE.shell_core_parts(q["S"], q["M"], pred)
    return {"resid": round(s["local"], 5), "voi_p": round(s["voi_p"], 5),
            "fp": round(s["footprint"], 5), "cc": round(s["shell_core"], 4),
            "voi_ssim": round(s["voi_ssim"], 4), "voi_mae": round(s["voi_mae"], 4),
            "voi_nrmse": round(s["voi_nrmse"], 4), "shell": round(sh, 5), "core": round(co, 5),
            "logcal": round(LE.logcal(s["shell_core"], cc_t), 5)}


def transitions(rows, role):
    """Change in each score from one step to the next, both scopes; positive means the later step is better."""
    out = []
    scopes = {"all": rows, "validation": [r for r in rows if r["status"] == "validation"]}
    tags = [t for t, _ in RUNG_TAGS]
    for lo, hi in zip(tags[:-1], tags[1:]):
        for m in FAMILY:
            for sc, sub in scopes.items():
                v = np.array([LE.improvement(r[f"{m}_{hi}"], r[f"{m}_{lo}"], m, LOWER_IS_BETTER) for r in sub], float)
                out.append({"target": role, "transition": f"{lo}->{hi}", "scope": sc, "metric": m,
                            "n": len(v), "n_pos": int((v > 0).sum()),
                            "median": round(float(np.median(v)), 5),
                            "min": round(float(v.min()), 5), "max": round(float(v.max()), 5),
                            "lower_is_better": m in LOWER_IS_BETTER})
    return out


def transfer_rows(cfg, m_full, m_geom, recs, role, sigma, dev, qc, source):
    rows = []
    for rec in recs:
        q, truth, ts = LE.truth_stats(cfg, rec, role)
        _, pf = predict(cfg, m_full, rec["id"], "full")
        _, pg = predict(cfg, m_geom, rec["id"], "geometry_only")
        f = score_pred(q, truth, pf, role, "transfer", "full", sigma, dev, ts["cc_truth"])
        g = score_pred(q, truth, pg, role, "transfer", "geometry_only", sigma, dev, ts["cc_truth"])
        row = {"source": source, "id": rec["id"], "qc": qc.get(rec["id"], "?"), **ts}
        row.update({f"{k}_full": v for k, v in f.items()})
        row.update({f"{k}_geom": v for k, v in g.items()})
        for m in FAMILY:
            row[f"{m}_delta"] = round(LE.improvement(f[m], g[m], m, LOWER_IS_BETTER), 5)
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["ladder", "transfer", "foldsrc", "all"], default="all")
    args = ap.parse_args()

    cfg = load_config()
    dev = "cpu"
    sigma, _ = read_frozen_sigma(cfg)
    qc = qc_map(cfg)
    summary = {"stage": "ridge_baseline", "features": NFEAT, "sigmas": list(SIGMAS), "alpha": ALPHA,
               "mask": {"ladder": "actin q['M'], nuclei q['voi']", "transfer": "q['voi'] both"},
               "note": "fixed bank, no search, no subsampling; alpha nearly inert at n>>p. Per-fold "
                       "sources are reported separately and never pooled; the all-30 fit stays primary.",
               "ladder": {}, "transfer": {}, "foldsrc": {}}
    all_trans = []
    tags = [t for t, _ in RUNG_TAGS]

    print(f"CLASSICAL RIDGE BASELINE - {NFEAT} fixed features, sigmas {SIGMAS}, alpha {ALPHA}, no search")
    print("  masks mirror the U-Net: ladder per-target, transfer dilated voi for both\n")

    for role in ("actin", "nuclei"):
        if args.arm in ("ladder", "all"):
            rows = []
            for date in FOLDS:
                tr, va = build_hmsc_loo_splits(cfg.manifest, holdout_date=date, target_role=role)
                models = {rg: fit_ridge(cfg, tr, rg, role) for _, rg in RUNG_TAGS}
                for rec in va:
                    q, truth, ts = LE.truth_stats(cfg, rec, role)
                    row = {"fold": date, "status": "development" if date == DEV else "validation",
                           "id": rec["id"], "train_n": len(tr), **ts}
                    for tag, rg in RUNG_TAGS:
                        _, p = predict(cfg, models[rg], rec["id"], rg)
                        m = score_pred(q, truth, p, role, "ladder", rg, sigma, dev, ts["cc_truth"])
                        row.update({f"{k}_{tag}": v for k, v in m.items()})
                    rows.append(row)
            LE.write_csv(cfg.outputs / f"ridge_ladder_{role}_per_spheroid.csv",
                         list(rows[0]), rows)
            tr_rows = transitions(rows, role); all_trans += tr_rows
            summary["ladder"][role] = {
                "levels": {t: round(float(np.median([r[f"resid_{t}"] for r in rows])), 5) for t in tags},
                "transitions": {f"{d['transition']}|{d['metric']}":
                                f"{d['n_pos']}/{d['n']} {d['median']:+.4f}"
                                for d in tr_rows if d["scope"] == "all"}}
            lv = summary["ladder"][role]["levels"]
            print(f"  {role:6} LADDER resid levels: " + "  ".join(f"{t} {v:+.3f}" for t, v in lv.items()))
            for lo, hi in zip(tags[:-1], tags[1:]):
                s = [d for d in tr_rows if d["transition"] == f"{lo}->{hi}" and d["scope"] == "all"]
                print(f"      {lo}->{hi}  " + "  ".join(
                    f"{d['metric'].replace('voi_', ''):5} {d['n_pos']:2}/{d['n']:<2} {d['median']:+.4f}"
                    for d in s))

        if args.arm in ("transfer", "foldsrc", "all"):
            src, _ = build_loo_splits(cfg.manifest, cell_type="hMSC",
                                      holdout_date=NO_HOLDOUT, target_role=role)
            sources = [("all30", src)]
            if args.arm in ("foldsrc", "all"):
                sources += [(d, build_hmsc_loo_splits(cfg.manifest, holdout_date=d,
                                                      target_role=role)[0]) for d in FOLDS]
            fits = {name: (fit_ridge(cfg, recs, "full", role),
                           fit_ridge(cfg, recs, "geometry_only", role)) for name, recs in sources}

            for ck, c in COHORTS.items():
                recs, _ = build_loo_splits(cfg.manifest, cell_type=c["cell_type"],
                                           holdout_date=NO_HOLDOUT, target_role=role)
                recs = [r for r in recs if r["id"] not in c["exclude"]]
                key = f"{ck}_{role}"
                allrows = []
                for name, (mf, mg) in fits.items():
                    rr = transfer_rows(cfg, mf, mg, recs, role, sigma, dev, qc, name)
                    allrows += rr
                    if name == "all30":
                        LE.write_csv(cfg.outputs / f"ridge_transfer_{ck}_{role}_per_spheroid.csv",
                                     list(rr[0]), rr)
                        summary["transfer"][key] = {
                            "n": len(rr),
                            "cc_truth": round(float(np.median([r["cc_truth"] for r in rr])), 4),
                            "cc_full": round(float(np.median([r["cc_full"] for r in rr])), 4),
                            "cc_geom": round(float(np.median([r["cc_geom"] for r in rr])), 4),
                            "shell_ratio": round(float(np.median(
                                [r["shell_full"] / r["shell_truth"] for r in rr])), 4),
                            "core_ratio": round(float(np.median(
                                [r["core_full"] / r["core_truth"] for r in rr])), 4),
                            "logcal_full": round(float(np.median([r["logcal_full"] for r in rr])), 4),
                            **{f"{m}_delta": LE.agg(rr, f"{m}_delta") for m in FAMILY}}
                        t = summary["transfer"][key]
                        print(f"  {role:6} TRANSFER {ck.upper():6} n={t['n']:2}  cc truth/full/geom "
                              f"{t['cc_truth']:.2f}/{t['cc_full']:.2f}/{t['cc_geom']:.2f}   "
                              f"shell {t['shell_ratio']:.2f} core {t['core_ratio']:.2f} "
                              f"logcal {t['logcal_full']:+.3f}")
                        print("        deltas: " + "  ".join(
                            f"{m.replace('voi_', ''):5} {t[f'{m}_delta']['n_pos']}/{t[f'{m}_delta']['n']} "
                            f"{t[f'{m}_delta']['median']:+.4f}" for m in FAMILY))
                    else:
                        summary["foldsrc"].setdefault(key, {})[name] = {
                            "cc_full": round(float(np.median([r["cc_full"] for r in rr])), 4),
                            "resid_delta": LE.agg(rr, "resid_delta")}
                if len(fits) > 1:
                    LE.write_csv(cfg.outputs / f"ridge_transfer_foldsrc_{ck}_{role}_per_spheroid.csv",
                                 list(allrows[0]), allrows)
                    fs = summary["foldsrc"][key]
                    cc = [v["cc_full"] for v in fs.values()]
                    rd = [v["resid_delta"]["median"] for v in fs.values()]
                    print(f"        per-fold sources ({len(fs)}): cc_full {min(cc):.2f}-{max(cc):.2f}, "
                          f"resid_delta {min(rd):+.3f}..{max(rd):+.3f}   all-30 stays primary")
        print()

    if all_trans:
        LE.write_csv(cfg.outputs / "ridge_ladder_transitions.csv",
                     list(all_trans[0]), all_trans)
    (cfg.outputs / "ridge_summary.json").write_text(json.dumps(summary, indent=2))
    print("  outputs: ridge_ladder_{actin,nuclei}_per_spheroid.csv, ridge_ladder_transitions.csv,")
    print("           ridge_transfer_{mc3t3,atdc5}_{actin,nuclei}_per_spheroid.csv,")
    print("           ridge_transfer_foldsrc_*_per_spheroid.csv, ridge_summary.json")
    print("  READ against the committed U-Net numbers, NOT as a competitive ranking.")


if __name__ == "__main__":
    main()
