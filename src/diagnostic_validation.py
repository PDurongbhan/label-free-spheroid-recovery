#!/usr/bin/env python3
r"""
diagnostic_validation.py - scores of controlled alterations of the ground truth, for every hMSC section and
both targets, taken through the scoring path of a model's prediction. No model is run.
Each altered image is built from the ground truth at the settings of SWEEPS (severity):
  identity               control: the unaltered ground truth, which must score no error.
  radial_redistribution  multiplied by exp(-setting x radial coordinate), then renormalised.
  radial_blob            blended with the section's radial profile, replacing its structure; renormalised.
  blur                   Gaussian blur of the whole image, which removes local structure; renormalised.
  amplitude              multiplied by a constant factor; NOT renormalised.
  noise                  Gaussian noise scaled to the SD in M, seeded by section ID; negatives set to zero.

Blur apart, only the pixels inside the mask M change. Renormalised means rescaled to the ground truth's total
intensity inside M. Each image is scored by ladder_eval.score_rung as a prediction, in M for F-actin and in V
for nuclei. The control's worst deviation is printed, identity_gate_passes records whether it scored no
error, and the files are written either way.
Writes diagnostic_validation_per_spheroid.csv, diagnostic_validation_summary.json and, per target,
diagnostic_validation_{actin,nuclei}_{sensitivity,failure_panels}.png and _failure_arrays.npz.
Run:  python src/diagnostic_validation.py                 # every hMSC section, both targets
      python src/diagnostic_validation.py --limit 3       # short trial run on three sections
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import csv
import json
import zlib

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

from dataset import build_loo_splits, load_config
from measures import load_input, cortex_core_ratio
from measures import read_frozen_sigma
import ladder_common as LC
import ladder_eval as LE

SOURCE = "hMSC"
NO_HOLDOUT = "1900-01-01"
NBINS = 64          # bins of the radial_blob profile only, not measures.NBINS


class _FixedNet:
    """A stand-in model that returns the given image whatever its input."""
    def __init__(self, pred_hw):
        self._p = torch.from_numpy(pred_hw.astype("float32"))[None, None]
    def __call__(self, x):
        return self._p.to(x.device if hasattr(x, "device") else "cpu")
    def eval(self):
        return self
    def to(self, *a, **k):
        return self


def _renorm(p, truth, M):
    """Rescales p to the ground truth's total intensity inside M."""
    t0, t1 = float(truth[M].sum()), float(p[M].sum())
    if t1 > 0:
        p = p.copy(); p[M] = p[M] * (t0 / t1)
    return p


def _radial_profile_map(truth, S, M, nbins=NBINS):
    """The section's mean intensity in each depth bin, mapped back to the pixels of M; zero outside M."""
    d = S[M]; v = truth[M]
    edges = np.linspace(0.0, 1.0, nbins + 1)
    idx = np.clip(np.digitize(d, edges) - 1, 0, nbins - 1)
    means = np.zeros(nbins)
    for b in range(nbins):
        sel = idx == b
        means[b] = v[sel].mean() if sel.any() else 0.0
    out = np.zeros_like(truth)
    out[M] = means[idx]
    return out


def degrade(family, sev, truth, q, rng):
    """Returns the ground truth altered by `family` at setting `sev`, and an empty note."""
    S, M = q["S"], q["M"]
    if family == "identity":
        return truth.copy(), ""
    if family == "radial_redistribution":
        p = truth.copy()
        p[M] = truth[M] * np.exp(-sev * S[M])
        return _renorm(p, truth, M), ""
    if family == "radial_blob":
        prof = _radial_profile_map(truth, S, M)
        p = truth.copy()
        p[M] = (1.0 - sev) * truth[M] + sev * prof[M]
        return _renorm(p, truth, M), ""
    if family == "blur":
        p = gaussian_filter(truth, sev)
        return _renorm(p, truth, M), ""
    if family == "amplitude":
        p = truth.copy(); p[M] = truth[M] * sev      # not renormalised, unlike the radial alterations and blur
        return p, ""
    if family == "noise":
        p = truth.copy()
        p[M] = truth[M] + rng.normal(0.0, sev * float(truth[M].std()), int(M.sum()))
        return np.clip(p, 0.0, None), ""
    raise ValueError(family)


def _save_exemplar(cfg, sid, rec, target_role, sigma, dev):
    """Saves every alteration of one section as panels and as arrays; returns its ID and both file names."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

    q = LC.frozen_quantities(cfg, sid, LC.SIZE)
    truth = load_input(cfg.canon / sid / f"{sid}_{target_role}.tif",
                       rec["target_channel"], LC.SIZE)[0].numpy().astype(np.float64)
    cc_t = cortex_core_ratio(q["S"], q["M"], truth)
    rng = np.random.default_rng(zlib.crc32(sid.encode()))

    ncol = 1 + max(len(v) for v in SWEEPS.values())
    fig, ax = plt.subplots(len(SWEEPS), ncol, figsize=(2.0 * ncol, 2.15 * len(SWEEPS)), squeeze=False)
    store = {"truth": truth, "mask": q["M"].astype("uint8"), "depth": q["S"]}

    for i, (family, sweep) in enumerate(SWEEPS.items()):
        ax[i][0].imshow(truth, cmap="magma", vmin=0, vmax=1)
        ax[i][0].contour(q["M"], [0.5], colors="cyan", linewidths=0.6)
        ax[i][0].set_ylabel(family, fontsize=8)
        ax[i][0].set_xticks([]); ax[i][0].set_yticks([])
        if i == 0:
            ax[i][0].set_title("truth", fontsize=8)
        for j, sev in enumerate(sweep, start=1):
            pred, _ = degrade(family, sev, truth, q, rng)
            store[f"{family}|{sev}"] = pred
            cc_p = cortex_core_ratio(q["S"], q["M"], pred)
            sc = _score(pred, q, truth, target_role, sigma, dev)
            ax[i][j].imshow(pred, cmap="magma", vmin=0, vmax=1)
            ax[i][j].contour(q["M"], [0.5], colors="cyan", linewidths=0.6)
            ax[i][j].set_xticks([]); ax[i][j].set_yticks([])
            ax[i][j].set_title(
                f"{sev:g}   cc x{cc_p / cc_t:.2f}\n"
                f"loc {sc['local']:.2f}  ssim {sc['voi_ssim']:.2f}  nrmse {sc['voi_nrmse']:.3f}",
                fontsize=6)
        for j in range(len(sweep) + 1, ncol):
            ax[i][j].axis("off")

    fig.suptitle(f"constructed failures - {sid} ({target_role}), truth cc {cc_t:.2f}. Column 1 is truth; "
                 f"each row breaks it one way. No model involved - the broken image stands in for a failed "
                 f"prediction. cyan = raw mask", fontsize=9)
    fig.tight_layout()
    out_png = cfg.outputs / f"diagnostic_validation_{target_role}_failure_panels.png"
    fig.savefig(out_png, dpi=130); plt.close(fig)
    out_npz = cfg.outputs / f"diagnostic_validation_{target_role}_failure_arrays.npz"
    np.savez_compressed(out_npz, **store)
    return sid, out_png.name, out_npz.name


def _save_sensitivity(cfg, rows, target_role):
    """Plots each score's distance from its no-error value against severity; returns the PNG's name."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

    IDENT = {"cc_ratio": 1.0, "local": 1.0, "pearson": 1.0, "ssim": 1.0, "mae": 0.0, "nrmse": 0.0}
    fams = [f for f in SWEEPS if f != "identity"]
    ncol = 3; nrow = int(np.ceil(len(fams) / ncol))
    fig, ax = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.4 * nrow), squeeze=False)

    for k, family in enumerate(fams):
        a_ = ax[k // ncol][k % ncol]
        sevs = SWEEPS[family]
        for metric, ident in IDENT.items():
            med, lo, hi = [], [], []
            for sev in sevs:
                v = np.array([abs(r[metric] - ident) for r in rows
                              if r["target"] == target_role and r["family"] == family
                              and r["severity"] == sev and not np.isnan(r[metric])], float)
                med.append(np.median(v) if v.size else np.nan)
                lo.append(np.percentile(v, 25) if v.size else np.nan)
                hi.append(np.percentile(v, 75) if v.size else np.nan)
            a_.plot(sevs, med, marker="o", ms=3.5, lw=1.4, label=metric)
            a_.fill_between(sevs, lo, hi, alpha=0.12)
        a_.axhline(0, color="k", lw=0.6, ls=":")
        a_.set_title(family, fontsize=10)
        a_.set_xlabel("severity", fontsize=8)
        a_.set_ylabel("|deviation from perfect|", fontsize=8)
        try:
            a_.set_yscale("symlog", linthresh=1e-3)
        except (TypeError, ValueError):          # older matplotlib names the argument linthreshy
            try:
                a_.set_yscale("symlog", linthreshy=1e-3)
            except Exception:
                pass
        a_.tick_params(labelsize=7)
    for k in range(len(fams), nrow * ncol):
        ax[k // ncol][k % ncol].axis("off")
    ax[0][0].legend(fontsize=7, loc="upper left")
    fig.suptitle(f"diagnostic sensitivity to constructed failures - {target_role} "
                 f"(median over specimens, IQR shaded; flat = not detected)", fontsize=11)
    fig.tight_layout()
    out = cfg.outputs / f"diagnostic_validation_{target_role}_sensitivity.png"
    fig.savefig(out, dpi=140); plt.close(fig)
    return out.name


SWEEPS = {
    "identity":              [0.0],
    "radial_redistribution": [-2.0, -1.0, -0.5, 0.5, 1.0, 2.0, 3.0],
    "radial_blob":           [0.25, 0.5, 0.75, 1.0],
    "blur":                  [1.0, 2.0, 4.0, 8.0],
    "amplitude":             [0.5, 0.8, 1.25, 2.0],
    "noise":                 [0.1, 0.25, 0.5, 1.0],
}


def _score(pred, q, truth, target_role, sigma, dev):
    """Scores an image through ladder_eval.score_rung as if a model had predicted it."""
    net = _FixedNet(pred)
    voi = q["voi"] if target_role == "nuclei" else q["M"]
    return LE.score_rung(net, LC.build_rung("full", q), q, voi, truth, target_role,
                         sigma=sigma, dev=dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="use only the first N specimens")
    args = ap.parse_args()

    cfg = load_config()
    dev = "cpu"                      # no model runs; _FixedNet returns a constant
    sigma, _ = read_frozen_sigma(cfg)

    COLS = ["id", "target", "family", "severity", "cc_truth", "cc_pred", "cc_ratio",
            "local", "pearson", "ssim", "mae", "nrmse", "footprint"]
    rows, exemplars = [], {}
    gate = {"worst_local_dev": 0.0, "worst_pearson_dev": 0.0, "worst_cc_dev": 0.0, "detail": ""}

    print(f"DIAGNOSTIC VALIDATION - constructed failures, no model, no external data | sigma {sigma:.4f}")
    print(f"  families: {', '.join(SWEEPS)}")
    print("  identity is the GATE: it must return perfect scores, otherwise the injection path is wrong\n")

    for target_role in ("actin", "nuclei"):
        recs, _ = build_loo_splits(cfg.manifest, cell_type=SOURCE,
                                   holdout_date=NO_HOLDOUT, target_role=target_role)
        if args.limit:
            recs = recs[:args.limit]
        for rec in recs:
            sid = rec["id"]
            q = LC.frozen_quantities(cfg, sid, LC.SIZE)
            truth = load_input(cfg.canon / sid / f"{sid}_{target_role}.tif",
                               rec["target_channel"], LC.SIZE)[0].numpy().astype(np.float64)
            cc_t = cortex_core_ratio(q["S"], q["M"], truth)
            rng = np.random.default_rng(zlib.crc32(sid.encode()))   # stable across processes, unlike hash()

            for family, sweep in SWEEPS.items():
                for sev in sweep:
                    pred, _ = degrade(family, sev, truth, q, rng)
                    s = _score(pred, q, truth, target_role, sigma, dev)
                    cc_p = s["shell_core"]
                    rows.append({
                        "id": sid, "target": target_role, "family": family, "severity": sev,
                        "cc_truth": round(cc_t, 4), "cc_pred": round(cc_p, 4),
                        "cc_ratio": round(cc_p / cc_t, 4) if cc_t > 0 else float("nan"),
                        "local": round(s["local"], 5),
                        "pearson": round(s["voi_p"], 5),
                        "ssim": round(s["voi_ssim"], 5), "mae": round(s["voi_mae"], 5),
                        "nrmse": round(s["voi_nrmse"], 5), "footprint": round(s["footprint"], 5)})
                    if family == "identity":
                        for k, v, ref in (("worst_local_dev", s["local"], 1.0),
                                          ("worst_pearson_dev", s["voi_p"], 1.0),
                                          ("worst_cc_dev", cc_p, cc_t)):
                            d = abs(v - ref)
                            if d > gate[k]:
                                gate[k] = d; gate["detail"] = f"{sid} {target_role} {k}"

        tcc = {r["id"]: r["cc_truth"] for r in rows if r["target"] == target_role}
        med = float(np.median(list(tcc.values())))
        ex_sid = min(tcc, key=lambda k: abs(tcc[k] - med))
        by_id = {r["id"]: r for r in recs}
        exemplars[target_role] = {
            "id": ex_sid, "cc_truth": tcc[ex_sid], "cohort_median_cc": round(med, 4),
            "files": list(_save_exemplar(cfg, ex_sid, by_id[ex_sid], target_role, sigma, dev)[1:])
                     + [_save_sensitivity(cfg, rows, target_role)]}

    with open(cfg.outputs / "diagnostic_validation_per_spheroid.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS); w.writeheader()
        for r in rows:
            w.writerow(r)

    summ = {}
    for target_role in ("actin", "nuclei"):
        for family, sweep in SWEEPS.items():
            for sev in sweep:
                sel = [r for r in rows if r["target"] == target_role and r["family"] == family
                       and r["severity"] == sev]
                if not sel:
                    continue
                summ[f"{target_role}|{family}|{sev}"] = {
                    m: round(float(np.median([r[m] for r in sel])), 5)
                    for m in ("cc_ratio", "local", "pearson", "ssim", "mae", "nrmse", "footprint")}
                summ[f"{target_role}|{family}|{sev}"]["n"] = len(sel)

    ok = max(gate["worst_local_dev"], gate["worst_pearson_dev"]) < 1e-6 and gate["worst_cc_dev"] < 1e-6
    (cfg.outputs / "diagnostic_validation_summary.json").write_text(json.dumps(
        {"stage": "diagnostic_validation", "sigma": sigma, "sweeps": SWEEPS, "nbins": NBINS,
         "identity_gate": gate, "identity_gate_passes": bool(ok),
         "exemplars": exemplars, "medians": summ}, indent=2))

    print(f"  IDENTITY GATE: {'PASS' if ok else 'FAIL'}  "
          f"(worst deviation local {gate['worst_local_dev']:.2e}, pearson {gate['worst_pearson_dev']:.2e}, "
          f"cc {gate['worst_cc_dev']:.2e})")
    if not ok:
        print(f"    {gate['detail']} - the injection path is wrong; nothing below is trustworthy\n")

    for target_role in ("actin", "nuclei"):
        print(f"\n=== {target_role.upper()} (median over specimens) ===")
        print(f"  {'family':22} {'sev':>6} {'cc_ratio':>9} {'local':>8} {'pearson':>8} "
              f"{'ssim':>7} {'mae':>7} {'nrmse':>7}")
        for family, sweep in SWEEPS.items():
            for sev in sweep:
                k = f"{target_role}|{family}|{sev}"
                if k not in summ:
                    continue
                m = summ[k]
                print(f"  {family:22} {sev:>6.2f} {m['cc_ratio']:>9.3f} {m['local']:>8.3f} "
                      f"{m['pearson']:>8.3f} {m['ssim']:>7.3f} {m['mae']:>7.4f} {m['nrmse']:>7.4f}")

    for t, e in exemplars.items():
        print(f"\n  exemplar {t}: {e['id']} (truth cc {e['cc_truth']}, cohort median {e['cohort_median_cc']})"
              f" -> {', '.join(e['files'])}")
    print("\n  outputs: diagnostic_validation_per_spheroid.csv / diagnostic_validation_summary.json")
    print("           diagnostic_validation_{actin,nuclei}_sensitivity.png    THE RESULT: metric response curves")
    print("           diagnostic_validation_{actin,nuclei}_failure_panels.png  the broken images themselves")
    print("           diagnostic_validation_{actin,nuclei}_failure_arrays.npz  raw arrays for refiguring")
    print("  read as a sweep, not a threshold: which metrics move, in what order, at what severity")


if __name__ == "__main__":
    main()
