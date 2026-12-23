#!/usr/bin/env python3
r"""
prose_numbers.py - numbers and definitions the paper quotes, in one file: placement agreement on hMSC,
out of fold, for the full-brightfield and outline-only models; the covariance of mask occupancy with true
and predicted shell-to-core; and definitions read from the modules, not transcribed (evaluation bands,
feature bank of the linear model, dilation schedules and receptive fields, admissibility, pairing of
training average and model, origin of the nuclei smoothing scale). Pearson on logs for anything derived
from shell-to-core, except the tracking statistic, predicted against true shell-to-core, which is Spearman;
statistic_choice gives the three candidates side by side. Imports dilated_stack, so it needs PyTorch.

Run:  python src/prose_numbers.py    # writes prose_numbers.json
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import inspect
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from dataset import load_config
from measures import CORTEX, CORE, NBINS
import ridge_baseline as RB
import dilated_stack as DS

ENDPOINT = "{role}_endpoint_crossdate_per_spheroid.csv"
MASKS = "mask_check.csv"
PRIOR = "source_prior_hmsc_{role}_per_spheroid.csv"


def logs(*cols):
    a = [np.log(np.asarray(c, float)) for c in cols]
    return a


def statistic_choice(cfg, role):
    """Placement agreement by each of the three candidate statistics, for both models."""
    d = pd.read_csv(cfg.outputs / ENDPOINT.format(role=role))
    t, f, g = d.cc_truth, d.cc_bf, d.cc_sil
    r = lambda x: round(float(x), 4)
    return {
        "pearson_on_logs": {"full": r(np.corrcoef(np.log(t), np.log(f))[0, 1]),
                            "geometry": r(np.corrcoef(np.log(t), np.log(g))[0, 1])},
        "pearson_on_raw": {"full": r(np.corrcoef(t, f)[0, 1]),
                           "geometry": r(np.corrcoef(t, g)[0, 1])},
        "spearman": {"full": r(spearmanr(t, f).statistic),
                     "geometry": r(spearmanr(t, g).statistic)},
    }


def placement_parity(cfg, role):
    """Predicted against true shell-to-core for both models, out of fold; the coefficients are Spearman."""
    d = pd.read_csv(cfg.outputs / ENDPOINT.format(role=role))
    lt, lf, lg = logs(d.cc_truth, d.cc_bf, d.cc_sil)
    return {
        "n": int(len(d)),
        "full_vs_truth": round(float(spearmanr(d.cc_truth, d.cc_bf).statistic), 4),
        "geometry_vs_truth": round(float(spearmanr(d.cc_truth, d.cc_sil).statistic), 4),
        "full_nearer_truth": f"{int((abs(lf - lt) < abs(lg - lt)).sum())}/{len(d)}",
        "median_log_ratio_full": round(float(np.median(lf - lt)), 4),
        "median_log_ratio_geometry": round(float(np.median(lg - lt)), 4),
    }


def covariance(cfg, role):
    """Mask occupancy against true and predicted shell-to-core on hMSC, and which profiles are inverted."""
    m = pd.read_csv(cfg.outputs / MASKS)
    p = pd.read_csv(cfg.outputs / PRIOR.format(role=role))
    d = m[m.cohort == "hmsc"].merge(p[["id", "cc_truth", "cc_model"]], on="id")
    lt, lm = logs(d.cc_truth, d.cc_model)
    occ = np.asarray(d.occupancy, float)
    return {
        "n": int(len(d)),
        "occupancy_vs_truth": round(float(np.corrcoef(occ, lt)[0, 1]), 4),
        "occupancy_vs_model": round(float(np.corrcoef(occ, lm)[0, 1]), 4),
        "model_vs_truth": round(float(spearmanr(d.cc_truth, d.cc_model).statistic), 4),
        "cc_truth_range": [round(float(d.cc_truth.min()), 4), round(float(d.cc_truth.max()), 4)],
        "cc_model_range": [round(float(d.cc_model.min()), 4), round(float(d.cc_model.max()), 4)],
        "truth_inverted": sorted(d.loc[d.cc_truth < 1.0, "id"]),
        "model_inverted": sorted(d.loc[d.cc_model < 1.0, "id"]),
        "sign_disagreement": sorted(d.loc[(d.cc_truth < 1.0) != (d.cc_model < 1.0), "id"]),
        "inversion_rule": "shell-to-core below 1, meaning the core is brighter than the shell",
    }


def definitions():
    """The definitions the paper quotes; bands and constants are read from their modules."""
    src = inspect.getsource(RB.features)
    bank = ["the rung input itself"] + [
        f"{n} at sigma {s} px" for s in RB.SIGMAS
        for n in ("Gaussian mean", "local standard deviation", "gradient magnitude")]
    return {
        "evaluation_bands": {"cortex": list(CORTEX), "core": list(CORE),
                             "radial_bins": NBINS,
                             "gap": [CORTEX[1], CORE[0]]},
        "ridge": {"n_features": RB.NFEAT, "sigmas_px": list(RB.SIGMAS),
                  "alpha": RB.ALPHA, "features": bank,
                  "note": "standardised with training-set statistics; intercept unpenalised; "
                          "normal equations accumulated per specimen with no subsampling",
                  "source": src.strip().splitlines()[0]},
        "dilated": {"channels": DS.CHANNELS, "blocks": DS.BLOCKS,
                    "params_per_model": None,
                    "series": [{"max_dilation": D, "schedule": DS.schedule(D, DS.BLOCKS),
                                "receptive_field_px": 1 + 2 * 1 + 2 * sum(DS.schedule(D, DS.BLOCKS))}
                               for D in DS.DILATIONS],
                    "note": "schedule cycles 1, 2, 4 upward rather than holding every layer at the "
                            "maximum, which would sample on a coarse lattice; parameter count is "
                            "independent of dilation"},
        "admissibility": {"rule": "in every fold, the median held-out radial residual at step 5 must "
                                  "be positive and exceed the median at step 1",
                          "evaluated_on": "source domain only",
                          "failed": "nuclei at receptive field 19 px, positive in 5 of 6 folds and "
                                    "exceeding step 1 in 3 of 6"},
        "prior_arm_pairing": {"primary": "all-30 prior with the all-30 model on the transfer cohorts",
                              "control": "per-fold prior from that fold's training split with that "
                                         "fold's model, on that fold's held-out hMSC",
                              "note": "prior and model always share source composition; never crossed, "
                                      "never pooled"},
        "nuclei_sigma": {"derived_from": "the 24-specimen training split of the development fold, "
                                         "hMSC only",
                         "frozen_in": "nuclei_ladder_stageA_2020-06-23.json",
                         "note": "read by every downstream runner, which stops if the audit is absent "
                                 "or failed; no transfer specimen was involved"},
    }


def main():
    cfg = load_config()
    out = {"stage": "prose_numbers",
           "statistic": "Pearson on logs for anything derived from shell-to-core, except the tracking "
                        "statistic (predicted against true shell-to-core), which is Spearman",
           "statistic_choice": {}, "placement_parity": {}, "covariance": {},
           "definitions": definitions()}
    out["definitions"]["dilated"]["params_per_model"] = DS.param_count(
        DS.DilatedStack(max_dilation=1))

    for role in ("actin", "nuclei"):
        out["statistic_choice"][role] = statistic_choice(cfg, role)
        out["placement_parity"][role] = placement_parity(cfg, role)
        out["covariance"][role] = covariance(cfg, role)

    (cfg.outputs / "prose_numbers.json").write_text(json.dumps(out, indent=2))

    print("PROSE NUMBERS")
    print(f"  statistic: {out['statistic']}\n")
    for role in ("actin", "nuclei"):
        p, c = out["placement_parity"][role], out["covariance"][role]
        print(f"  {role.upper()}  (n={p['n']}, in domain, out of fold)")
        print(f"    placement agreement   full {p['full_vs_truth']:+.3f}   "
              f"geometry {p['geometry_vs_truth']:+.3f}   full nearer on {p['full_nearer_truth']}")
        print(f"    median log ratio      full {p['median_log_ratio_full']:+.3f}   "
              f"geometry {p['median_log_ratio_geometry']:+.3f}")
        print(f"    occupancy vs truth {c['occupancy_vs_truth']:+.3f}   "
              f"vs model {c['occupancy_vs_model']:+.3f}   model vs truth {c['model_vs_truth']:+.3f}")
        print(f"    cc truth {c['cc_truth_range']}   cc model {c['cc_model_range']}")
        print(f"    inverted (cc < 1): truth {len(c['truth_inverted'])}/{c['n']}, "
              f"model {len(c['model_inverted'])}/{c['n']}, "
              f"disagree on {c['sign_disagreement'] or 'none'}")
        print()
    for role in ("actin", "nuclei"):
        sc = out["statistic_choice"][role]
        print(f"  {role} placement agreement by statistic (full / geometry):")
        for k, v in sc.items():
            print(f"    {k:16} {v['full']:+.4f} / {v['geometry']:+.4f}")
    print()
    d = out["definitions"]
    print(f"  ridge: {d['ridge']['n_features']} features at sigmas {d['ridge']['sigmas_px']}, "
          f"alpha {d['ridge']['alpha']}")
    print(f"  dilated: {d['dilated']['params_per_model']:,} parameters, receptive fields "
          f"{[s['receptive_field_px'] for s in d['dilated']['series']]} px")
    print(f"  bands: cortex {d['evaluation_bands']['cortex']}, core {d['evaluation_bands']['core']}, "
          f"gap {d['evaluation_bands']['gap']}, {d['evaluation_bands']['radial_bins']} bins")
    print("\n  output: prose_numbers.json")


if __name__ == "__main__":
    main()
