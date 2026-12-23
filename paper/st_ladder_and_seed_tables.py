#!/usr/bin/env python3
r"""
st_ladder_and_seed_tables.py - Supplementary Tables 17, 3, 2 and 9, from the per-section artefacts.

Table 17, admissibility: each compact-network setting by fold (held-out imaging day) and target, the
Step 1 and Step 5 medians, and whether the fold passes the rule prose_numbers.json records: the Step 5
median positive and above Step 1. A setting is admissible only if all six folds pass; nuclei at 19 px
fails. Asserted against dilated_summary.json. Table 3, the seed table: each result over the ten
initialisations from src/seed_table.score; four decimals, a count whole, Positive and Negative blank.
Table 2, the metric-family transitions, code names read against src/metric_family_read.py. Table 9,
the receptive-field decomposition: sixteen mouse rows from the dilated_transfer files, asserted against
dilated_decomposition.csv, then eight hMSC rows from the dilated_ladder files; admissibility as Table 17.

Run:  python paper/st_ladder_and_seed_tables.py
"""

import functools
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tablekit as T  # noqa: E402
from data import COHORTS, OUT, SEEDS, TARGETS, csv, med  # noqa: E402

sys.path.insert(0, str(T.HERE.parent / "src"))
import ladder_common as LC  # noqa: E402
import metric_family_read as MFR  # noqa: E402
import seed_table as ST  # noqa: E402

RUN_RECORD = OUT / "dilated_summary.json"
SEED_DECIMALS = 4

# targets capitalised where they open a cell (TARGET), not inside one (TARGET_IN)
COHORT = T.CELL_TYPE
TARGET = {"actin": "F-actin", "nuclei": "Nuclei"}
TARGET_IN = {"actin": "F-actin", "nuclei": "nuclei"}
EXCLUDED = "no, excluded"
HELD_OUT = "hMSC, held out"
N_HMSC = 30
DEC_COHORT = {**{ck: COHORT[ck] for ck in COHORTS}, "hmsc": HELD_OUT}

ADM_HEADERS = {"target": "Target", "receptive field, px": "Receptive field, px",
               "fold": "Held-out imaging day",
               "n": "n", "step 1 median": "Step 1 median", "step 5 median": "Step 5 median",
               "fold passes": "Fold passes", "setting admissible": "Setting admissible"}
SEED_HEADERS = {"claim group": "Result", "component": "Quantity",
                **{f"seed {s}": f"Seed {s}" for s in SEEDS}, "positive": "Positive",
                "negative": "Negative"}
MF_HEADERS = {"target": "Target", "transition": "Transition", "scope": "Sections",
              "metric": "Measure", "mask": "Conventional-score region", "n": "n",
              "n_pos": "n improved", "median": "Median", "min": "Minimum", "max": "Maximum",
              "lower_is_better": "Lower is better"}
DEC_HEADERS = {"cohort": "Cohort", "target": "Target", "max dilation": "Maximum dilation",
               "receptive field, px": "Receptive field, px", "n": "n",
               "shell ratio": "Outer shell, ratio", "shell log-ratio": "Outer shell, log-ratio",
               "core ratio": "Core, ratio", "core log-ratio": "Core, log-ratio",
               "cc ratio": "Error in radial placement, ratio",
               "cc log-ratio": "Error in radial placement, log-ratio",
               "setting admissible": "Setting admissible"}

MEASURE = {"resid": "residual correlation", "dres": "residual correlation",
           "pearson": "Pearson correlation", "ssim": "SSIM", "mae": "MAE", "nrmse": "NRMSE"}
REGION = {"raw M": "*M*", "dilated voi": "*V*"}
LOWER = {True: "yes", False: "no"}

GROUP = {"transfer recovery": "Gain in residual correlation over the outline-only model, transfer",
         "placement": "Radial placement, transfer",
         "band-resolved core": "Residual correlation in the core at Step 5",
         "Spearman tracking": "Spearman correlation of the predicted shell-to-core ratio",
         "mixed-arm shifts": "Change in the predicted shell-to-core ratio from MX0, F-actin",
         "MX4 against truth": "MX4 error in radial placement, F-actin",
         "source degradation": "Residual correlation on hMSC sections removed from training, F-actin",
         "dilated sequence": "Compact networks, F-actin error in radial placement",
         "geometry above full": "Compact networks, outline-only against full-brightfield, F-actin",
         "core retention": "Relative core residual SD",
         "band-resolved paired gain": "Core gain in residual correlation over the outline-only model"}
CK = "(?P<ck>" + "|".join(COHORTS) + ")"
TG = "(?P<t>" + "|".join(TARGETS) + ")"
# Per claim group: the component's pattern, and its reader name from the match m, the receptive
# fields px by maximum dilation, and n, which returns a count's n (asserted).
COMPONENT = {
    "transfer recovery": [
        (rf"{CK} {TG} median positive",
         lambda m, px, n: f"{COHORT[m['ck']]}, {TARGET_IN[m['t']]}: median gain"),
        (r"all (?P<n>\d+) specimens recover",
         lambda m, px, n: f"Evaluations with a gain, of {n(m)}")],
    "placement": [
        (rf"{CK} {TG} placement above truth",
         lambda m, px, n: f"{COHORT[m['ck']]}, {TARGET_IN[m['t']]}: median log-ratio of the predicted "
                          "to the ground-truth shell-to-core ratio"),
        (rf"{TG} above 1 on all (?P<n>\d+)",
         lambda m, px, n: f"{TARGET[m['t']]}: sections with the predicted shell-to-core ratio above "
                          f"the ground truth, of {n(m)}"),
        (rf"{CK} {TG} within truth range of (?P<n>\d+)",
         lambda m, px, n: f"{COHORT[m['ck']]}, {TARGET_IN[m['t']]}: sections with the predicted "
                          f"shell-to-core ratio within the range of the ground truth, of {n(m)}")],
    "band-resolved core": [
        (rf"{CK} actin core below nuclei",
         lambda m, px, n: f"{COHORT[m['ck']]}: nuclei median minus F-actin median")],
    "Spearman tracking": [
        (rf"{CK} {TG} tracking signs",
         lambda m, px, n: f"{COHORT[m['ck']]}, {TARGET_IN[m['t']]}: smaller of the coefficients "
                          "with the ground truth and with the outline-only model")],
    "mixed-arm shifts": [
        (rf"MX(?P<k>\d) shift on {CK}",
         lambda m, px, n: f"MX{m['k']} on {COHORT[test_cohort(m['k'], m['ck'])]}: median log-ratio "
                          "to MX0")],
    "MX4 against truth": [
        (r"MX(?P<k>4) placement above truth",
         lambda m, px, n: f"MX4 on {COHORT[test_cohort(m['k'])]}: median log-ratio of the predicted "
                          "to the ground-truth shell-to-core ratio")],
    "source degradation": [
        (r"MX(?P<k>\d) degrades on held-out hMSC",
         lambda m, px, n: f"MX{m['k']}: median change from MX0")],
    "dilated sequence": [
        (rf"{CK} largest reach exceeds smallest",
         lambda m, px, n: f"{COHORT[m['ck']]}: median log-ratio to the ground truth, "
                          f"{max(px.values())} px minus {min(px.values())} px"),
        (rf"{CK} strictly monotone",
         lambda m, px, n: f"{COHORT[m['ck']]}: smallest step in the median log-ratio to the ground "
                          "truth between consecutive receptive fields")],
    "geometry above full": [
        (rf"{CK} d(?P<d>\d+) geometry above full",
         lambda m, px, n: f"{COHORT[m['ck']]}, {px[int(m['d'])]} px: median log-ratio of the "
                          "outline-only to the full-brightfield shell-to-core ratio")],
    "core retention": [
        (rf"{CK} actin retains less core than nuclei",
         lambda m, px, n: f"{COHORT[m['ck']]}: nuclei over F-actin")],
    "band-resolved paired gain": [
        (rf"{CK} actin gains less core than nuclei",
         lambda m, px, n: f"{COHORT[m['ck']]}: nuclei median gain minus F-actin median gain")],
}

CODE_NAME = re.compile(r"\b(mc3t3|atdc5|resid|dres|voi|validation|pearson|ssim|mae|nrmse|cc|True|"
                       r"False)\b|(?<![FG]-)\bactin\b|->|\braw M\b|\bd\d+\b|_|\bheld-out\b|"
                       r"\b[Mm](ax|in)\b|^(nuclei|all)$")


def reader_headers(df, names):
    """Every column renamed to its reader name; a column without one stops the run."""
    missing = [c for c in df.columns if c not in names]
    if missing:
        raise AssertionError(f"no reader name for column(s) {missing}")
    return df.rename(columns=names)


@functools.lru_cache(maxsize=None)
def run_record():
    """dilated_summary.json, the receptive-field run's record of its settings and its `gate` verdicts."""
    return json.loads(RUN_RECORD.read_text(encoding="utf-8"))


def admissibility():
    rows, failing = [], set()
    for t in TARGETS:
        d = csv(f"dilated_ladder_{t}_per_spheroid")
        for (md, fold), g in d.groupby(["max_dilation", "fold"]):
            r1, r5 = med(g.resid_r1), med(g.resid_r5)
            ok = r5 > 0 and r5 > r1
            rows.append({"target": t, "receptive field, px": int(g.receptive_field_px.iloc[0]),
                         "fold": fold, "n": len(g), "step 1 median": round(r1, 4),
                         "step 5 median": round(r5, 4), "fold passes": "yes" if ok else "no"})
            if not ok:
                failing.add((t, int(g.receptive_field_px.iloc[0])))
            check_fold_record(t, int(md), fold, r1, r5)
    if failing != {("nuclei", 19)}:
        raise AssertionError(f"inadmissible settings are {sorted(failing)}")
    df = pd.DataFrame(rows)
    df["setting admissible"] = [
        EXCLUDED if (r["target"], r["receptive field, px"]) in failing else "yes"
        for _, r in df.iterrows()]
    check_setting_record(df)
    return df


def check_fold_record(t, md, fold, r1, r5):
    """One fold's verdicts and medians against its `gate` entry in the run record."""
    f = run_record()["gate"][f"d{md}_{t}"]["per_fold"][fold]
    if (r5 > 0) != f["positive"] or (r5 > r1) != f["beats_geometry"]:
        raise AssertionError(f"{t} d{md} {fold}: verdicts differ from dilated_summary.json")
    if max(abs(r1 - f["r1"]), abs(r5 - f["r5"])) > 5e-6 + 1e-12:
        raise AssertionError(f"{t} d{md} {fold}: medians {r1}, {r5} against the record's "
                             f"{f['r1']}, {f['r5']}")


def check_setting_record(adm):
    """Each setting's admissibility, one value per setting, and its folds against the run record's `gate`."""
    gate = run_record()["gate"]
    for (t, rf), g in adm.groupby(["target", "receptive field, px"]):
        keys = [k for k, e in gate.items() if k.endswith(f"_{t}") and e["receptive_field_px"] == rf]
        if len(keys) != 1 or g["setting admissible"].nunique() != 1:
            raise AssertionError(f"{t} at {rf} px: gate entries {keys}")
        if gate[keys[0]]["passed"] != (g["setting admissible"].iloc[0] == "yes"):
            raise AssertionError(f"{t} at {rf} px: admissibility differs from dilated_summary.json")
        if set(gate[keys[0]]["per_fold"]) != set(g.fold):
            raise AssertionError(f"{t} at {rf} px: folds differ from dilated_summary.json")


def admissibility_table(adm):
    out = adm.assign(target=adm.target.map(TARGET), fold=adm.fold.map(lambda f: T.imaging_day(f, "hmsc")))
    for c in ("step 1 median", "step 5 median"):
        out[c] = T.pad(list(out[c]))
    return reader_headers(out, ADM_HEADERS)


def receptive_fields():
    """Maximum dilation -> receptive field in px, alike in every dilated_transfer file and the run record."""
    seen = {}
    for ck in COHORTS:
        for t in TARGETS:
            for s in SEEDS:
                d = csv(f"dilated_transfer_{ck}_{t}_per_spheroid", seed=s)
                for md, g in d.groupby("max_dilation"):
                    seen.setdefault(int(md), set()).update(int(v) for v in g.receptive_field_px)
    if any(len(v) != 1 for v in seen.values()):
        raise AssertionError(f"receptive fields differ between files: {seen}")
    px = {md: v.pop() for md, v in seen.items()}
    series = {int(k): v["receptive_field_px"] for k, v in run_record()["series"].items()}
    if px != series:
        raise AssertionError(f"receptive fields {px} against the run record's {series}")
    return px


def test_cohort(k, ck=None):
    """The cohort that MX{k} is tested on, from seed_table.MX_TEST, asserted equal to ck when given."""
    tested = ST.MX_TEST[f"A{k}"]
    if ck is not None and ck != tested:
        raise AssertionError(f"MX{k} is tested on {tested}, its component names {ck}")
    return tested


def sections_scored(comp):
    """The n a count component counts over, from the files it scores at the primary initialisation."""
    if comp == "all 36 specimens recover":
        return sum(len(csv(f"transfer_floor_{ck}_{t}_per_spheroid")) for ck in COHORTS
                   for t in TARGETS)
    m = re.fullmatch(rf"{CK} {TG} within truth range of \d+", comp)
    if m:
        return len(csv(f"transfer_metcal_{m['ck']}_{m['t']}_per_spheroid"))
    t = comp.split(" ")[0]
    return sum(len(csv(f"transfer_metcal_{ck}_{t}_per_spheroid")) for ck in COHORTS)


def count_n(comp):
    """For a count component: its n, from its name, asserted equal to COUNT_OF and to the data."""
    def n(m):
        k = int(m["n"])
        if k != ST.COUNT_OF.get(comp) or k != sections_scored(comp):
            raise AssertionError(f"{comp!r}: n {k}, COUNT_OF {ST.COUNT_OF.get(comp)}, "
                                 f"scored {sections_scored(comp)}")
        return k
    return n


def component_name(group, comp, px):
    """The reader name of one src/seed_table.py component: exactly one pattern of its group."""
    hits = [(f, m) for pat, f in COMPONENT[group] for m in [re.fullmatch(pat, comp)] if m]
    if len(hits) != 1:
        raise AssertionError(f"{group!r} / {comp!r}: {len(hits)} reader names, not one")
    f, m = hits[0]
    return f(m, px, count_n(comp))


def seed_cell(v):
    """One value of the seed table: four decimals, rounded half away from zero."""
    cell = T.fixed(v, SEED_DECIMALS)
    if float(v) != 0 and float(cell) == 0:
        raise AssertionError(f"{v!r} prints as zero at {SEED_DECIMALS} decimals, hiding the sign the "
                             "Positive and Negative columns count")
    return cell


def seed_table():
    """The seed table as printed, in reader names, and the claim groups and components it renamed."""
    px = receptive_fields()
    rows, names, raw = [], set(), set()
    for group, comp, _cell, _dir, mag in ST.score(OUT, list(SEEDS)):
        raw |= {group, comp}
        vals = [mag.get(s) for s in SEEDS]
        fin = [float(v) for v in vals if v is not None and np.isfinite(float(v))]
        if len(fin) != len(SEEDS):
            raise AssertionError(f"{comp!r}: not scored at every initialisation: {vals}")
        name = component_name(group, comp, px)
        if name in names:
            raise AssertionError(f"two rows are named {name!r}")
        names.add(name)
        row = {"claim group": GROUP[group], "component": name}
        if comp in ST.COUNT_OF:
            if any(not v.is_integer() or not 0 <= v <= ST.COUNT_OF[comp] for v in fin):
                raise AssertionError(f"{comp!r} is not a count within its n at every seed: {vals}")
            row.update({f"seed {s}": str(int(v)) for s, v in zip(SEEDS, fin)})
            row.update({"positive": "", "negative": ""})
        else:
            row.update({f"seed {s}": seed_cell(v) for s, v in zip(SEEDS, fin)})
            row.update({"positive": str(sum(v > 0 for v in fin)), "negative": str(sum(v < 0 for v in fin))})
        rows.append(row)
    if len(rows) != 44:
        raise AssertionError(f"seed table has {len(rows)} components, expected 44")
    if set(COMPONENT) != set(GROUP) or set(GROUP) != {g for g, _ in ST.CLAIMS}:
        raise AssertionError("the display mapping's claim groups are not src/seed_table.py's")
    return reader_headers(pd.DataFrame(rows), SEED_HEADERS), raw


def metric_family():
    mf = csv("metric_family_transitions")
    if len(mf) != 40:
        raise AssertionError("metric-family transitions is not forty rows")
    spec = MFR.SPEC
    keys = {k for s in spec.values() for k, _ in [s["primary"]] + s["families"]}
    if set(MEASURE) != keys or set(mf.metric) != keys:
        raise AssertionError(f"measures {sorted(set(mf.metric))} against the code's {sorted(keys)}")
    masks = {t: s["mask"] for t, s in spec.items()}
    if set(REGION) != set(masks.values()) or (mf["mask"] != mf.target.map(masks)).any():
        raise AssertionError("conventional-score regions differ from metric_family_read.SPEC")
    if (mf.lower_is_better != mf.metric.isin(MFR.LOWER_IS_BETTER)).any():
        raise AssertionError("lower_is_better differs from metric_family_read.LOWER_IS_BETTER")
    steps = {}
    for tr in sorted(set(mf.transition)):
        m = re.fullmatch(r"r(\d)->r(\d)", tr)
        if not m or not all((f"r{m[1]}", f"r{m[2]}") in s["transitions"] for s in spec.values()):
            raise AssertionError(f"transition {tr!r} is not one metric_family_read.SPEC lists")
        a, b = int(m[1]), int(m[2])
        if not 1 <= a < b <= len(LC.RUNGS):
            raise AssertionError(f"transition {tr!r} is not between two of the five steps")
        steps[tr] = f"Steps {a} to {b}"
    n_all, dev_fold = set(), set()
    for t in spec:
        d = csv(MFR.SRC[t])
        dev = d[d.status != "validation"]
        if set(dev.status) != {"development"} or dev.fold.nunique() != 1:
            raise AssertionError(f"{t}: the sections outside validation are not one development "
                                 "fold")
        sub = mf[mf.target == t]
        if (set(sub[sub.scope == "validation"].n) != {int((d.status == "validation").sum())}
                or set(sub[sub.scope == "all"].n) != {len(d)}):
            raise AssertionError(f"{t}: scope n differs from {MFR.SRC[t]}")
        n_all.add(len(d))
        dev_fold |= set(dev.fold)
    if len(n_all) != 1 or len(dev_fold) != 1 or set(mf.scope) != {"all", "validation"}:
        raise AssertionError(f"scopes {sorted(set(mf.scope))}, all-scope n {sorted(n_all)}, "
                             f"development folds {sorted(dev_fold)}")
    dev_day = T.imaging_day(next(iter(dev_fold)), "hmsc")
    scope = {"all": f"all {n_all.pop()}", "validation": f"all except those from {dev_day}"}
    raw = pd.read_csv(OUT / "metric_family_transitions.csv", dtype=str, keep_default_na=False)
    out = mf.assign(target=mf.target.map(TARGET), transition=mf.transition.map(steps),
                    scope=mf.scope.map(scope), metric=mf.metric.map(MEASURE),
                    mask=mf["mask"].map(REGION), lower_is_better=mf.lower_is_better.map(LOWER))
    for c in ("median", "min", "max"):
        out[c] = T.pad(list(raw[c]))
    return reader_headers(out, MF_HEADERS)


def decomposition(adm):
    summary = csv("dilated_decomposition")
    transfer = run_record()["transfer"]
    admissible = {k: g["setting admissible"].iloc[0]
                  for k, g in adm.groupby(["target", "receptive field, px"])}
    rows = []
    for ck in COHORTS:
        for t in TARGETS:
            d = csv(f"dilated_transfer_{ck}_{t}_per_spheroid")
            for md, g in d.groupby("max_dilation"):
                row = {"cohort": ck, "target": t, "max dilation": int(md),
                       "receptive field, px": int(g.receptive_field_px.iloc[0]), "n": len(g)}
                ref = summary[(summary.cohort == ck) & (summary.target == t)
                              & (summary.max_dilation == md)].iloc[0]
                for q, num_, den in (("shell", "shell_full", "shell_truth"),
                                     ("core", "core_full", "core_truth"),
                                     ("cc", "cc_full", "cc_truth")):
                    lr = med(np.log(g[num_] / g[den]))
                    if abs(np.exp(lr) - ref[f"{q}_ratio"]) > 6e-4:
                        raise AssertionError(f"{ck} {t} {md} {q}: per-section {np.exp(lr)} "
                                             f"against summary {ref[f'{q}_ratio']}")
                    row[f"{q} ratio"] = round(float(np.exp(lr)), 4)
                    row[f"{q} log-ratio"] = round(float(lr), 4)
                row["setting admissible"] = admissible[(t, row["receptive field, px"])]
                e = transfer[f"{ck}_{t}_d{int(md)}"]
                if (e["receptive_field_px"] != row["receptive field, px"]
                        or e["admissible"] != (row["setting admissible"] == "yes")):
                    raise AssertionError(f"{ck} {t} d{int(md)}: admissibility differs from "
                                         "dilated_summary.json")
                rows.append(row)
    if len(rows) != 16:
        raise AssertionError("decomposition is not sixteen mouse rows")
    rows.extend(held_out_rows(admissible))
    if len(rows) != 24:
        raise AssertionError("decomposition is not sixteen mouse rows and eight hMSC rows")
    df = pd.DataFrame(rows)
    for c in [c for c in df.columns if c.endswith("ratio")]:
        df[c] = T.pad(list(df[c]))
    df = df.assign(cohort=df.cohort.map(DEC_COHORT), target=df.target.map(TARGET))
    if df.cohort.isna().any() or df.target.isna().any():
        raise AssertionError("a decomposition row has no reader name for its cohort or target")
    return reader_headers(df, DEC_HEADERS)


def held_out_rows(admissible):
    """The rows "hMSC, held out": each section at Step 5 by its fold's network, against its ground truth."""
    px, record = receptive_fields(), run_record()
    rows = []
    for t in TARGETS:
        d = csv(f"dilated_ladder_{t}_per_spheroid")
        first = None
        for md, g in d.groupby("max_dilation"):
            what = f"hMSC {t} d{int(md)}"
            rf = int(g.receptive_field_px.iloc[0])
            if g.receptive_field_px.nunique() != 1 or rf != px[int(md)]:
                raise AssertionError(f"{what}: receptive field {rf} against the transfer files' "
                                     f"{px.get(int(md))}")
            if record["ladder"][f"d{int(md)}_{t}"]["receptive_field_px"] != rf:
                raise AssertionError(f"{what}: receptive field differs from dilated_summary.json")
            if len(g) != N_HMSC or g.id.nunique() != N_HMSC:
                raise AssertionError(f"{what}: {len(g)} rows, not the {N_HMSC} hMSC sections")
            if set(g.fold) != set(record["gate"][f"d{int(md)}_{t}"]["per_fold"]):
                raise AssertionError(f"{what}: folds differ from dilated_summary.json")
            g = g.set_index("id").sort_index()
            if first is None:
                first = g
            elif not (g.index.equals(first.index) and (g.fold == first.fold).all()
                      and all(np.array_equal(g[c].to_numpy(float), first[c].to_numpy(float))
                              for c in ("shell_truth", "core_truth", "cc_truth"))):
                raise AssertionError(f"{what}: not the sections, folds and ground truths of "
                                     "the other settings")
            row = {"cohort": "hmsc", "target": t, "max dilation": int(md),
                   "receptive field, px": rf, "n": len(g)}
            for q, num_, den in (("shell", "shell_r5", "shell_truth"),
                                 ("core", "core_r5", "core_truth"),
                                 ("cc", "cc_r5", "cc_truth")):
                a, b = g[num_].to_numpy(float), g[den].to_numpy(float)
                if not (np.isfinite(a).all() and np.isfinite(b).all() and (a > 0).all()
                        and (b > 0).all()):
                    raise AssertionError(f"{what} {q}: a value is missing or not positive")
                lr = float(np.median(np.log(a / b)))
                if lr != med(np.log(a / b)):
                    raise AssertionError(f"{what} {q}: the median dropped a value")
                row[f"{q} ratio"] = round(float(np.exp(lr)), 4)
                row[f"{q} log-ratio"] = round(lr, 4)
            row["setting admissible"] = admissible[(t, rf)]
            if record["gate"][f"d{int(md)}_{t}"]["passed"] != (row["setting admissible"] == "yes"):
                raise AssertionError(f"{what}: admissibility differs from dilated_summary.json")
            rows.append(row)
    if len(rows) != 8:
        raise AssertionError("not eight hMSC rows")
    return rows


def check_written(seeds, raw):
    """The four tables as written, read back as text, every cell a string."""
    read = {name: pd.read_csv(T.TABLE_OUT / f"{name}.csv", dtype=str, keep_default_na=False)
            for name in ("ST_admissibility", "ST_seed_table", "ST_metric_family_transitions",
                         "ST_receptive_field_decomposition")}
    adm, dec = read["ST_admissibility"], read["ST_receptive_field_decomposition"]
    rf = "Receptive field, px"
    for _, r in dec.iterrows():
        a = adm[(adm["Target"] == r["Target"]) & (adm[rf] == r[rf])]
        if len(a) != 6 or set(a["Setting admissible"]) != {r["Setting admissible"]}:
            raise AssertionError(f"{r['Cohort']} {r['Target']} {r[rf]} px: Setting admissible "
                                 "differs from Supplementary Table 17")
    marked = dec[dec["Setting admissible"] != "yes"]
    if (set(marked["Setting admissible"]) != {EXCLUDED}
            or sorted(zip(marked["Cohort"], marked["Target"], marked[rf]))
            != sorted((DEC_COHORT[ck], TARGET["nuclei"], "19") for ck in (*COHORTS, "hmsc"))):
        raise AssertionError(f"rows marked excluded: {marked.values.tolist()}")
    if not read["ST_seed_table"].equals(seeds.astype(str)):
        raise AssertionError("ST_seed_table.csv does not read back as built")
    for name, df in read.items():
        for h in df.columns:
            if CODE_NAME.search(h) or not (h[0].isupper() or h == "n" or h.startswith("n ")):
                raise AssertionError(f"{name}: header {h!r} is a code name or not in sentence case")
        for v in df.to_numpy().ravel():
            if CODE_NAME.search(v) or v in raw:
                raise AssertionError(f"{name}: cell {v!r} still carries a code name")


if __name__ == "__main__":
    adm = admissibility()
    T.write("ST_admissibility", admissibility_table(adm))
    seeds, raw = seed_table()
    T.write("ST_seed_table", seeds)
    T.write("ST_metric_family_transitions", metric_family())
    T.write("ST_receptive_field_decomposition", decomposition(adm))
    check_written(seeds, raw)
    print("  checked: decomposition admissibility equals Supplementary Table 17's; seed table read back as "
          "built; no code name left")
