#!/usr/bin/env python3
r"""
st_source_composition.py - Supplementary Table 5, the predicted shell-to-core ratio on the test cell
types for each hMSC training set, in four blocks: MC3T3-E1 and ATDC5 for F-actin, then for nuclei. A
block is a label row, the model trained on all 30 hMSC sections, and the six models of the
cross-validation, each trained without one imaging day, in the order of the days: training and test
counts, the median predicted and ground-truth ratios, and the median error in radial placement (the
exponentiated median of per-section log-ratios); its first row adds the range over ten initialisations.

Each block's all-30 model is checked: its per-section predictions and ground truths must equal the
reference primary table, transfer_metcal_<cell type>_<target>_per_spheroid.csv. The numbers the text
quotes from the MC3T3-E1 F-actin block are asserted; the note beside the table is the printed legend.

Run:  python paper/st_source_composition.py
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tablekit as T  # noqa: E402
from data import SEEDS, csv, gmed_ratio, med  # noqa: E402

ALL30 = "all30"
HMSC_POOL = 30
BLOCKS = (("mc3t3", "actin"), ("atdc5", "actin"), ("mc3t3", "nuclei"), ("atdc5", "nuclei"))  # as printed
GATE = ("mc3t3", "actin")
N_TEST = {"mc3t3": 11, "atdc5": 7}
STAIN_IN = {"actin": "F-actin", "nuclei": "nuclei"}
# the MC3T3-E1 F-actin block's values as the text prints them, at its precision
TEXT = {"low": 2.86, "high": 8.20, "seed_low": 3.69, "all30": 6.95, "truth": 0.88, "ratio": 4.5}
OVER_TEN = "over ten initialisations"
TITLE = "Predicted shell-to-core ratio on the test cell types for each hMSC training set"
WORDS = {5: "five", 6: "six", 7: "seven"}

COL_MODEL = "Training set"
COL_DATE = "Imaging day omitted"
COL_TRAIN = "hMSC training sections"
COL_N = "Test sections"
COL_PRED = "Median predicted shell-to-core ratio"
COL_TRUTH = "Median ground-truth shell-to-core ratio"
COL_RATIO = "Median error in radial placement (predicted over ground truth, per section)"
COLUMNS = [COL_MODEL, COL_DATE, COL_TRAIN, COL_N, COL_PRED, COL_TRUTH, COL_RATIO]
ALL_SECTIONS = f"All {WORDS[6]} days"
ONE_OMITTED = f"{WORDS[5].capitalize()} days"


def check(value, expected, what, places):
    if round(value, places) != round(expected, places):
        raise AssertionError(f"{what}: data give {value:.4f}, expected {expected} "
                             f"at {places} decimal places")


def label(ck, t):
    """A block's label row, as printed: the cell type and the stain."""
    return f"{T.CELL_TYPE[ck]}, {STAIN_IN[t]}"


def training_counts(t, dates):
    r = csv(f"{t}_ladder_refit_per_spheroid")
    held = r.groupby("fold").id.nunique()
    train = r.groupby("fold").train_n.unique()
    if sorted(held.index) != sorted(dates):
        raise AssertionError(f"{t} refit folds {sorted(held.index)} are not the source models' folds "
                             f"{dates}")
    if int(held.sum()) != HMSC_POOL or r.id.nunique() != HMSC_POOL:
        raise AssertionError(f"{t}: held-out hMSC sections sum to {held.sum()}, not {HMSC_POOL}")
    out = {}
    for d in dates:
        if len(train[d]) != 1 or int(train[d][0]) + int(held[d]) != HMSC_POOL:
            raise AssertionError(f"{t} {d}: train_n {train[d]} plus held-out {held[d]} is not "
                                 f"{HMSC_POOL}")
        out[d] = int(train[d][0])
    return out


def full_pool_over_seeds(primary, ids, truth):
    """The all-30 model's median and ratio at each initialisation, the primary first, on one ground truth."""
    meds, ratios = [], []
    for k in SEEDS:
        s = csv(primary, k)
        if len(s) != len(ids) or set(s.id) != ids:
            raise AssertionError(f"{primary} seed {k}: not the sections of the primary table")
        s = s.set_index("id").loc[sorted(ids)]
        if not np.array_equal(s.cc_truth.values, truth.loc[sorted(ids)].values):
            raise AssertionError(f"{primary} seed {k}: the truth differs from the primary table's")
        meds.append(med(s.cc_full))
        ratios.append(ratio(s, f"{primary} seed {k}"))
    return meds, ratios


def ratio(g, what):
    """The exponentiated median of per-section log-ratios, none dropped; at odd n, the median ratio."""
    for col in ("cc_full", "cc_truth"):
        v = g[col].to_numpy(float)
        if not (np.isfinite(v).all() and (v > 0).all()):
            raise AssertionError(f"{what}: a {col} value is missing or not positive")
    r = gmed_ratio(g.cc_full, g.cc_truth)
    plain = float(np.median(g.cc_full.values / g.cc_truth.values))
    if len(g) % 2 != 1 or not np.isclose(r, plain, rtol=1e-12, atol=0):
        raise AssertionError(f"{what}: exponentiated median log-ratio {r} is not the median ratio "
                             f"{plain} at n = {len(g)}")
    return r


def with_range(value, over):
    """A value at the primary initialisation, which must be over[0], with its range over ten beside it."""
    if value != over[0]:
        raise AssertionError("the cell's value is not the primary initialisation's")
    return f"{T.fixed(value, 2)} ({T.fixed(min(over), 2)} to {T.fixed(max(over), 2)} {OVER_TEN})"


def block(ck, t):
    """One block's seven rows, and the facts its legend and its checks need."""
    what = label(ck, t)
    primary_name = f"transfer_metcal_{ck}_{t}_per_spheroid"
    d = csv(f"transfer_foldsrc_{ck}_{t}_per_spheroid")
    primary = csv(primary_name).set_index("id")
    sources = list(dict.fromkeys(d.source))
    dates = sorted(s for s in sources if s != ALL30)
    if ALL30 not in sources or len(dates) != 6 or len(sources) != 7:
        raise AssertionError(f"{what}: sources are {sources}, expected all30 and six folds")
    ids = set(primary.index)
    if len(ids) != len(primary) or len(ids) != N_TEST[ck]:
        raise AssertionError(f"{what}: {len(primary)} sections in {primary_name}, not {N_TEST[ck]}")
    for s, g in d.groupby("source"):
        if len(g) != len(ids) or set(g.id) != ids:
            raise AssertionError(f"{what}, {s}: {len(g)} sections, not those of the primary table")
    truth = d.pivot(index="id", columns="source", values="cc_truth")
    if not (truth.nunique(axis=1) == 1).all():
        raise AssertionError(f"{what}: the truth differs between source models")

    a = d[d.source == ALL30].set_index("id").loc[sorted(ids)]
    p = primary.loc[sorted(ids)]
    for col in ("cc_full", "cc_truth"):
        if not np.array_equal(a[col].values, p[col].values):
            raise AssertionError(f"{what}: full-pool {col} does not reproduce the committed primary "
                                 "table")

    n_train = training_counts(t, dates)
    if n_train != training_counts("actin", dates):
        raise AssertionError(f"{what}: training counts differ from the F-actin refit table's")
    n_train[ALL30] = HMSC_POOL
    truth_med = med(truth.iloc[:, 0])
    check(med(a.cc_full), med(p.cc_full), f"{what}: the all-30 model's median against the primary "
          "table", 4)
    fold_med = {s: med(d.loc[d.source == s, "cc_full"]) for s in dates}
    seed_meds, seed_ratios = full_pool_over_seeds(primary_name, ids, p.cc_truth)
    check(seed_meds[0], med(a.cc_full), f"{what}: the all-30 model's median, seed 0 against the fold "
          "table", 4)
    fold_ratio = {s: ratio(d[d.source == s], f"{what}, {s}") for s in dates}
    full_ratio = ratio(a, f"{what}, all-30")
    check(full_ratio, gmed_ratio(p.cc_full, p.cc_truth), f"{what}: the all-30 model's error against "
          "the primary table", 6)
    check(seed_ratios[0], full_ratio, f"{what}: the all-30 model's error, seed 0 against the fold "
          "table", 6)

    if (ck, t) == GATE:
        check(truth_med, TEXT["truth"], "MC3T3-E1 F-actin ground-truth median", 2)
        check(med(a.cc_full), TEXT["all30"], "the all-30 model's median predicted shell-to-core", 2)
        check(min(fold_med.values()), TEXT["low"],
              "lowest median of the six models from cross-validation", 2)
        check(max(fold_med.values()), TEXT["high"],
              "highest median of the six models from cross-validation", 2)
        check(min(seed_meds), TEXT["seed_low"], "the all-30 model's median, lowest of ten", 2)
        check(max(seed_meds), TEXT["all30"], "the all-30 model's median, highest of ten", 2)
        check(full_ratio, TEXT["ratio"], "the error in radial placement on MC3T3-E1", 1)
        if T.fixed(full_ratio, 2) == T.fixed(med(a.cc_full) / truth_med, 2):
            raise AssertionError("the error column equals the quotient of the two medians, which the "
                                 "legend says it is not")
    coincide = [row for row, e, m in [(ALL_SECTIONS, full_ratio, med(a.cc_full))]
                + [(s, fold_ratio[s], fold_med[s]) for s in dates]
                if T.fixed(e, 2) == T.fixed(m / truth_med, 2)]

    rows = [{
        COL_MODEL: ALL_SECTIONS,
        COL_DATE: f"None (all {WORDS[len(dates)]} used)",
        COL_TRAIN: n_train[ALL30],
        COL_N: int((d.source == ALL30).sum()),
        COL_PRED: with_range(med(a.cc_full), seed_meds),
        COL_TRUTH: T.fixed(truth_med, 2),
        COL_RATIO: with_range(full_ratio, seed_ratios)}]
    for s in dates:
        rows.append({
            COL_MODEL: ONE_OMITTED,
            COL_DATE: T.imaging_day(s, "hmsc"),
            COL_TRAIN: n_train[s],
            COL_N: int((d.source == s).sum()),
            COL_PRED: T.fixed(fold_med[s], 2),
            COL_TRUTH: T.fixed(truth_med, 2),
            COL_RATIO: T.fixed(fold_ratio[s], 2)})
    if len(rows) != 7:
        raise AssertionError(f"{what}: not seven rows")
    folds = [n_train[s] for s in dates]
    return rows, {"n_lo": min(folds), "n_hi": max(folds), "n_dates": len(dates),
                  "extreme": {COL_PRED: extreme(seed_meds), COL_RATIO: extreme(seed_ratios)},
                  "coincide": coincide}


def build():
    """The table, four blocks of a label row and seven rows in the printed order, and each block's facts."""
    rows, facts = [], {}
    for ck, t in BLOCKS:
        mine, facts[(ck, t)] = block(ck, t)
        rows.append({c: (label(ck, t) if c == COL_MODEL else "") for c in COLUMNS})
        rows.extend(mine)
    df = pd.DataFrame(rows, columns=COLUMNS)
    if len(df) != 8 * len(BLOCKS) or df[COL_MODEL].iloc[1] != ALL_SECTIONS:
        raise AssertionError("Supplementary Table 5 is not four blocks of a label row and seven rows")
    return df, facts


def extreme(over):
    """'highest' or 'lowest' where the primary initialisation is the extreme of the ten, else None."""
    if over[0] == max(over):
        return "highest"
    if over[0] == min(over):
        return "lowest"
    return None


def note(facts):
    """The table note: the printed title and legend, its counts and the primary initialisation's places."""
    first = facts[GATE]
    shared = {(f["n_dates"], f["n_lo"], f["n_hi"]) for f in facts.values()}
    if len(shared) != 1:
        raise AssertionError(f"the blocks' folds and training counts differ: {shared}")
    n = first["n_dates"]
    places = {t: {facts[(ck, t)]["extreme"][COL_PRED] for ck in N_TEST} for t in STAIN_IN}
    if places["actin"] != {"highest"} or "highest" in places["nuclei"]:
        raise AssertionError(f"seed 0's place among the ten medians is {places}, not the highest for "
                             "F-actin in both cell types and not for nuclei in either")
    cells = " or ".join(f"{N_TEST[ck]} {T.CELL_TYPE[ck]}" for ck in N_TEST)
    body = (
        "The table has one block for each test cell type and target. The first row of each block gives "
        f"the results of the model trained on all {HMSC_POOL} hMSC sections. The next {WORDS[n]} rows "
        "give the results of the models from cross-validation, each trained on "
        f"{first['n_lo']} to {first['n_hi']} sections from {WORDS[n - 1]} imaging days. All "
        f"{WORDS[n + 1]} models in a block predicted the same {cells} sections, so the median "
        "ground-truth ratio is the same in every row of the block. The predicted ratio, the ground-truth "
        "ratio, and the error in radial placement are presented as medians across the test sections. "
        "The error in radial "
        "placement (last column) was summarised as the exponentiated median of per-section log-ratios "
        "and is therefore not the quotient of the two medians. All values are at the primary "
        f"initialisation. For the model trained on all {HMSC_POOL} sections, the range over its ten "
        "initialisations follows in parentheses. Its median predicted ratio at the primary "
        "initialisation was the highest of the ten for F-actin in both cell types, but not for nuclei in "
        f"either cell type. The {WORDS[n]} models from cross-validation were trained at the primary "
        "initialisation only and are reported one by one, without pooling. All models received the full "
        "brightfield image (Step 5).")
    text = f"**{TITLE}.** {body}\n"
    if re.search(r"(?<![A-Za-z0-9])-|-(?=\d)| - ", text):
        raise AssertionError("the note carries a hyphen where a minus sign or a dash belongs")
    return text


if __name__ == "__main__":
    table, facts = build()
    for b, f in facts.items():
        for row in f["coincide"]:
            name = row if row == ALL_SECTIONS else f"{ONE_OMITTED} without {T.imaging_day(row, 'hmsc')}"
            print(f"  {label(*b)}, {name}: the error equals the quotient of the two medians at two "
                  "decimals (allowed outside the gate)")
    T.write("ST_source_composition", table)
    p = T.TABLE_OUT / "ST_source_composition_note.md"
    p.write_text(note(facts), encoding="utf-8")
    print(f"  table note -> {p.name}")
