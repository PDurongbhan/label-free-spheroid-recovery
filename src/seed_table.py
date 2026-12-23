#!/usr/bin/env python3
r"""
seed_table.py - the seed-replication read-out: each claim, as independent single-direction components,
scored at every seed as true or not, with its magnitude beside the verdict. The read-out is "true at n/N".
Agreement with seed 0 is printed as a diagnostic only: where seed 0 is false the two are complements, so
a claim false at seed 0 and true at seven seeds agrees with it at three; such rows are marked (s0 F). A
component with no direction (None), such as a count within the range of the ground truth, is a
measurement: it prints - at every seed and is not counted. No seed is pooled with another. A missing
input marks its cells miss. The in-domain full-against-geometry read-out is absent, since it rests on
fold checkpoints that were not reseeded. score() gives the table to another module, and COUNT_OF names
the components whose scalar is a count of sections.

Run:  python src/seed_table.py <outputs_dir> [seeds...]    # seeds 0 to 4 unless given
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

OUT = None           # the outputs directory; set by configure(), or by main() from argv
SEEDS = [0, 1, 2, 3, 4]


def configure(outputs, seeds=None):
    """Point the claim functions at `outputs` and `seeds`; call it before any claim function."""
    global OUT, SEEDS
    OUT = Path(outputs)
    if seeds is not None:
        SEEDS = list(seeds)
    return OUT
COHORTS = ("mc3t3", "atdc5")
ROLES = ("actin", "nuclei")


def sfx(seed):
    return "" if seed == 0 else f"_seed{seed}"


def read(name, seed):
    p = OUT / f"{name}{sfx(seed)}.csv"
    return pd.read_csv(p) if p.exists() else None


def band_rows(seed):
    """The MC3T3-E1 and ATDC5 rows; at seed 0 they sit in the table of every cell type, else in their own."""
    d = read("band_residual_transfer_per_spheroid", seed)
    if d is None:
        d = read("band_residual_per_spheroid", seed)
    return None if d is None else d[d.group.isin(COHORTS)]


def med(v):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    return float(np.median(v)) if v.size else float("nan")


# Each returns {component: (direction, printable value, magnitude)} or None when an input is missing;
# a direction is a bool, a tuple of bools that must all hold, or None for a measurement.

def claim_transfer(seed):
    out, tot, n = {}, 0, 0
    for role in ROLES:
        for ck in COHORTS:
            d = read(f"transfer_floor_{ck}_{role}_per_spheroid", seed)
            if d is None:
                return None
            k = int((d.resid_delta > 0).sum())
            tot += k
            n += len(d)
            m = med(d.resid_delta)
            out[f"{ck} {role} median positive"] = (m > 0, f"median {m:+.3f}, {k}/{len(d)} positive", m)
    out["all 36 specimens recover"] = (tot == n, f"{tot}/{n}", tot)
    return out


def claim_placement(seed):
    """Placement on MC3T3-E1 and ATDC5: log ratio above 0, all sections above ground truth, the count in range."""
    tab = {}
    for role in ROLES:
        for ck in COHORTS:
            tab[ck, role] = read(f"transfer_metcal_{ck}_{role}_per_spheroid", seed)
            if tab[ck, role] is None:
                return None
    out = {}
    for role in ROLES:
        for ck in COHORTS:
            d = tab[ck, role]
            lr = med(np.log(d.cc_full / d.cc_truth))
            out[f"{ck} {role} placement above truth"] = (
                lr > 0, f"median log ratio {lr:+.4f}, ratio {np.exp(lr):.2f}", lr)
    for role in ROLES:
        above, n, parts = 0, 0, []
        for ck in COHORTS:
            r = tab[ck, role].cc_full / tab[ck, role].cc_truth
            above += int((r > 1).sum())
            n += len(r)
            parts.append(f"{ck} {np.exp(med(np.log(r))):.3f}")
        out[f"{role} above 1 on all 18"] = (above == n,
                                            f"{above}/{n}; ratios " + ", ".join(parts), above)
    for role in ROLES:
        for ck in COHORTS:
            d = tab[ck, role]
            lo, hi = float(d.cc_truth.min()), float(d.cc_truth.max())
            k = int(((d.cc_full >= lo) & (d.cc_full <= hi)).sum())
            out[f"{ck} {role} within truth range of {len(d)}"] = (
                None, f"{k}/{len(d)} within the ground truth's {lo:.2f} to {hi:.2f}", k)
    return out


def claim_band(seed):
    d = band_rows(seed)
    if d is None:
        return None
    out = {}
    for ck in COHORTS:
        a = med(pd.to_numeric(d[(d.group == ck) & (d.role == "actin")].r_core_r5, errors="coerce"))
        nu = med(pd.to_numeric(d[(d.group == ck) & (d.role == "nuclei")].r_core_r5, errors="coerce"))
        out[f"{ck} actin core below nuclei"] = (
            a < nu, f"actin {a:+.4f} vs nuclei {nu:+.4f}, gap {nu - a:+.4f}", nu - a)
    return out


def claim_track(seed):
    out = {}
    for role in ROLES:
        for ck in COHORTS:
            d = read(f"transfer_metcal_{ck}_{role}_per_spheroid", seed)
            if d is None:
                return None
            t = float(spearmanr(d.cc_full, d.cc_truth).statistic)
            g = float(spearmanr(d.cc_full, d.cc_geom).statistic)
            out[f"{ck} {role} tracking signs"] = (
                (t > 0, g > 0), f"truth {t:+.3f}, geometry {g:+.3f}  (n={len(d)})", min(t, g))
    return out


MX_TEST = {"A1": "mc3t3", "A2": "atdc5", "A3": "mc3t3", "A4": "atdc5"}


def claim_mixed(seed):
    b = read("mixed_A0_actin_per_spheroid", seed)
    if b is None:
        return None
    out = {}
    for arm, ck in MX_TEST.items():
        d = read(f"mixed_{arm}_actin_per_spheroid", seed)
        if d is None:
            return None
        x = d[d.group == f"test_{ck}"].set_index("id").cc_model
        y = b[b.group == f"test_{ck}"].set_index("id").cc_model
        common = x.index.intersection(y.index)
        delta = np.log(x[common]) - np.log(y[common])
        m = med(delta)
        out[f"MX{arm[1]} shift on {ck}"] = (
            m > 0, f"median {m:+.3f}, {int((delta > 0).sum())}/{len(common)} positive", m)
    return out


def claim_mx4_truth(seed):
    d = read("mixed_A4_actin_per_spheroid", seed)
    if d is None:
        return None
    s = d[d.group == "test_atdc5"]
    r = med(np.log(s.cc_model) - np.log(s.cc_truth))
    return {"MX4 placement above truth": (
        r > 0, f"median log ratio {r:+.3f}, model {med(s.cc_model):.2f} vs truth "
               f"{med(s.cc_truth):.2f}, {int((s.cc_model > s.cc_truth).sum())}/{len(s)} above", r)}


def claim_source_degradation(seed):
    """The same hMSC sections, seen in training by MX0 and held out by MX3 and MX4."""
    b = read("mixed_A0_actin_per_spheroid", seed)
    if b is None:
        return None
    out = {}
    for arm in ("A3", "A4"):
        d = read(f"mixed_{arm}_actin_per_spheroid", seed)
        if d is None:
            return None
        held = d[d.group == "heldout_hmsc"].set_index("id").resid
        seen = b[b.group == "train_hmsc"].set_index("id").resid
        common = held.index.intersection(seen.index)
        delta = held[common] - seen[common]
        m = med(delta)
        out[f"MX{arm[1]} degrades on held-out hMSC"] = (
            m < 0, f"median {m:+.4f}, {int((delta < 0).sum())}/{len(common)} lower", m)
    return out


def claim_dilated(seed):
    out = {}
    for ck in COHORTS:
        d = read(f"dilated_transfer_{ck}_actin_per_spheroid", seed)
        if d is None:
            return None
        seq = []
        for _, g in d.groupby("max_dilation"):
            # log of predicted over true shell-to-core per section, then the median; its exponential
            # agrees with cc_ratio of dilated_decomposition.csv
            lr = med(np.log(pd.to_numeric(g.cc_full, errors="coerce")
                            / pd.to_numeric(g.cc_truth, errors="coerce")))
            seq.append((int(g.receptive_field_px.iloc[0]),
                        f"{int((g.cc_geom > g.cc_full).sum())}/{len(g)}", lr))
        seq.sort()
        pr = [v for _, _, v in seq]
        steps = [b - a for a, b in zip(pr, pr[1:])]
        detail = ("paired ratio " + "/".join(f"{np.exp(v):.2f}" for v in pr)
                  + "; geom>full " + ",".join(s for _, s, _ in seq))
        out[f"{ck} largest reach exceeds smallest"] = (
            pr[-1] > pr[0],
            detail + f"; largest minus smallest {pr[-1] - pr[0]:+.4f} in log",
            pr[-1] - pr[0])
        out[f"{ck} strictly monotone"] = (
            all(x > 0 for x in steps),
            detail + f"; smallest step {min(steps):+.4f} in log",
            min(steps))
    return out


def claim_geom_stronger(seed):
    """Outline-only over full-brightfield shell-to-core, per cell type and maximum dilation: median log ratio."""
    out = {}
    for ck in COHORTS:
        d = read(f"dilated_transfer_{ck}_actin_per_spheroid", seed)
        if d is None:
            return None
        for dil, g in d.groupby("max_dilation"):
            gm = pd.to_numeric(g.cc_geom, errors="coerce")
            fl = pd.to_numeric(g.cc_full, errors="coerce")
            lr = med(np.log(gm / fl))        # per section, then the median; not the ratio of the medians
            f, ge = med(fl), med(gm)
            out[f"{ck} d{int(dil)} geometry above full"] = (
                lr > 0, f"paired median log {lr:+.4f}; medians geom {ge:.2f} vs full {f:.2f}", lr)
    return out


def claim_core_retention(seed):
    """Relative core residual SD at Step 5 (per cent), F-actin against nuclei; not a correlation."""
    d = band_rows(seed)
    if d is None:
        return None
    out = {}
    for ck in COHORTS:
        v = {}
        for role in ROLES:
            r = d[(d.group == ck) & (d.role == role)]
            v[role] = med(pd.to_numeric(r.sd_pred_core_r5, errors="coerce")
                          / pd.to_numeric(r.sd_truth_core_r5, errors="coerce")) * 100
        out[f"{ck} actin retains less core than nuclei"] = (
            v["actin"] < v["nuclei"],
            f"actin {v['actin']:.1f}% vs nuclei {v['nuclei']:.1f}%, {v['nuclei'] / v['actin']:.1f}x",
            v["nuclei"] / v["actin"])
    return out


def claim_band_gain(seed):
    """Paired core gain from Step 1 to Step 5, F-actin against nuclei; claim_band compares Step 5 levels."""
    d = band_rows(seed)
    if d is None:
        return None
    out = {}
    for ck in COHORTS:
        g = {}
        for role in ROLES:
            r = d[(d.group == ck) & (d.role == role)]
            g[role] = med(pd.to_numeric(r.r_core_r5, errors="coerce")
                          - pd.to_numeric(r.r_core_r1, errors="coerce"))
        out[f"{ck} actin gains less core than nuclei"] = (
            g["actin"] < g["nuclei"],
            f"actin {g['actin']:+.4f} vs nuclei {g['nuclei']:+.4f}, gap {g['nuclei'] - g['actin']:+.4f}",
            g["nuclei"] - g["actin"])
    return out


CLAIMS = [("transfer recovery", claim_transfer),
          ("placement", claim_placement),
          ("band-resolved core", claim_band),
          ("Spearman tracking", claim_track),
          ("mixed-arm shifts", claim_mixed),
          ("MX4 against truth", claim_mx4_truth),
          ("source degradation", claim_source_degradation),
          ("dilated sequence", claim_dilated),
          ("geometry above full", claim_geom_stronger),
          ("core retention", claim_core_retention),
          ("band-resolved paired gain", claim_band_gain)]

# Components whose scalar is a count of sections, with its n; keys match the names the claims build.
COUNT_OF = {"all 36 specimens recover": 36,
            "actin above 1 on all 18": 18,
            "nuclei above 1 on all 18": 18,
            **{f"{ck} {role} within truth range of {n}": n
               for ck, n in (("mc3t3", 11), ("atdc5", 7)) for role in ("actin", "nuclei")}}


def is_true(v):
    """A claim's verdict at one seed. Some claims carry a tuple of directions; all must hold."""
    return all(v) if isinstance(v, tuple) else bool(v)


def build_rows():
    """One entry per component: (group, component, {seed: (mark, detail)}, {seed: verdict}, {seed: magnitude})."""
    rows = []
    for group, fn in CLAIMS:
        per = {s: fn(s) for s in SEEDS}
        ref = per.get(0)
        if ref is None:
            rows.append((group, "(no seed-0 reference)",
                        {s: ("miss", "") for s in SEEDS}, {}, {}))
            continue
        for comp in ref:
            cell, direction, mag = {}, {}, {}
            for s in SEEDS:
                r = per[s]
                if r is None or comp not in r:
                    cell[s] = ("miss", "inputs not present"); mag[s] = None
                elif r[comp][0] is None:
                    cell[s] = ("-", r[comp][1])
                    mag[s] = r[comp][2] if len(r[comp]) > 2 else None
                else:
                    direction[s] = r[comp][0]
                    cell[s] = ("T" if is_true(r[comp][0]) else "F", r[comp][1])
                    mag[s] = r[comp][2] if len(r[comp]) > 2 else None
            rows.append((group, comp, cell, direction, mag))
    return rows


def score(outputs, seeds=range(10)):
    """The whole table for `outputs` and `seeds`; sets OUT and SEEDS of the module."""
    configure(outputs, seeds)
    return build_rows()


def true_at(direction):
    """The read-out: "k/N" of the initialisations at which the claim is true, and k."""
    if not direction:
        return "", 0
    k = sum(1 for v in direction.values() if is_true(v))
    return f"{k}/{len(direction)}", k


def agrees_s0(direction):
    """A diagnostic only: "k/N" of the initialisations carrying seed 0's direction, true or not, and k."""
    if not direction or 0 not in direction:
        return "", 0
    k = sum(1 for v in direction.values() if v == direction[0])
    return f"{k}/{len(direction)}", k


def main():
    configure(sys.argv[1], [int(x) for x in sys.argv[2:]] or [0, 1, 2, 3, 4])
    rows = build_rows()
    print("SEED REPLICATION - claim by seed.")
    print("  TRUE AT n/N  seeds at which the claim holds. This is the read-out. Cells are T or F.")
    print("  = SEED 0     seeds agreeing with seed 0, true or not. Diagnostic only: it says whether the")
    print("               published fit was typical, NOT whether the claim stands.")
    print("Where seed 0 is false the two are complements and agreement reads backwards. Rows whose seed-0")
    print("verdict is false are marked (s0 F). Never pooled: seeds establish reproducibility, not sample size.")
    print("A row marked - is a measurement with no stated direction: it has no verdict and is not counted.\n")

    last = None
    for group, comp, cell, direction, _mag in rows:
        if group != last:
            print(f"\n{group.upper()}")
            last = group
        tfrac, _ = true_at(direction)
        afrac, _ = agrees_s0(direction)
        flag = "  (s0 F)" if direction and 0 in direction and not is_true(direction[0]) else ""
        if not direction and all(cell[s][0] == "-" for s in SEEDS):
            print(f"  {comp}   [a measurement; no verdict]")
        else:
            print(f"  {comp}   [true at {tfrac}; agrees with seed 0 at {afrac}]{flag}")
        for s in SEEDS:
            v, detail = cell[s]
            print(f"      seed {s}  {v:<4}  {detail}")

    w = max(len(c) for _, c, _, _, _ in rows)
    width = w + 6 * len(SEEDS) + 26
    print("\n" + "=" * width)
    print(f"{'claim':<{w}}  " + "  ".join(f"s{s:<4}" for s in SEEDS) + "    true   = seed 0")
    for group, comp, cell, direction, _mag in rows:
        tfrac, _ = true_at(direction)
        afrac, _ = agrees_s0(direction)
        print(f"{comp:<{w}}  " + "  ".join(f"{cell[s][0]:>5}" for s in SEEDS)
              + f"   {tfrac:>5}   {afrac:>7}")
    print("=" * width)
    print("T = the claim holds at that seed. F = it does not. Read the 'true' column.")
    print("'= seed 0' is agreement, not truth. On a row whose seed-0 verdict is F the two are")
    print("complements: 3/10 agreement there means the claim is TRUE at 7 of 10 seeds.\n")

    false_at_0 = [(c, true_at(d)[0], agrees_s0(d)[0])
                  for _, c, _, d, _m in rows if d and 0 in d and not is_true(d[0])]
    if false_at_0:
        print("SEED 0 IS FALSE on these, so their agreement column reads backwards:")
        for c, t, a in false_at_0:
            print(f"   {c:<44} true at {t:>5}   agrees {a:>5}")

    weak = [(c, true_at(d)[0], true_at(d)[1], len(d))
            for _, c, _, d, _m in rows if d and true_at(d)[1] * 2 <= len(d)]
    if weak:
        print("\nTRUE AT HALF THE SEEDS OR FEWER, so these do not support a general claim:")
        for c, frac, k, n in sorted(weak, key=lambda x: x[2]):
            print(f"   {c:<44} true at {frac}")

    n_cell = sum(len(d) for _, _, _, d, _m in rows)
    n_true = sum(true_at(d)[1] for _, _, _, d, _m in rows)
    print(f"\n{n_true}/{n_cell} claim-seed cells are true.")
    disagree = [(c, s) for _, c, cell, d, _m in rows for s in SEEDS
                if d and 0 in d and s in d and s != 0 and d[s] != d[0]]
    print(f"{len(disagree)} cell(s) differ from seed 0:")
    for c, s in disagree:
        print(f"   differs from seed 0: {c} @ seed {s}")


if __name__ == "__main__":
    main()
