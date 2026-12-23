#!/usr/bin/env python3
r"""
mt2_arms.py - Supplementary Table 8, the models and training sets and their configurations: the
full-brightfield model (the U-Net), the outline-only model, the linear model, the four compact networks
of the receptive-field series and the mixed training sets MX0 to MX4, with architecture, parameters,
input, training set, initialisations, the groups each is evaluated on, and the training average.

Nothing is typed that the code or the runs record. Parameters are counted on networks built from their
own classes and asserted against the text's 7,765,409 and 74,913, and architectures on the networks
counted; the fold design, the initialisations on disk, the mixed training sets' configuration, their run
summaries and their per-section groups are checked against one another. Removed hMSC share an
imaging day with a retained one, so "held out" never reaches an MX row.

Run:  python paper/mt2_arms.py
"""

import ast
import inspect
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tablekit as T  # noqa: E402
from data import OUT, SEEDS, csv  # noqa: E402

sys.path.insert(0, str(T.HERE.parent / "src"))
import dilated_stack as DS  # noqa: E402
from dataset import load_config, seed_suffix  # noqa: E402
from model import UNet  # noqa: E402

UNET_PARAMS, DILATED_PARAMS = 7_765_409, 74_913
SRC = T.HERE.parent / "src"
MIXED_CONFIG = SRC / "mixed_lineage.py"
N_HMSC = 30
ROLES = ("actin", "nuclei")
TRANSFER = ("mc3t3", "atdc5")
COLUMNS = ["Model or training set", "Architecture", "Parameters", "Input", "Training set (n)",
           "Initialisations (seeds)", "Evaluated on", "Training average"]
ARM = COLUMNS[0]
AS_FULL = "As the full-brightfield model"
EXPECTATION = "Mean radial profile of the training images, mapped onto the outline of each evaluated section"
NUMBER_WORD = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}
FOLD_TABLES = ("actin_ladder_base", "nuclei_ladder_base", "actin_ladder_refit", "nuclei_ladder_refit",
               "ridge_ladder_actin", "ridge_ladder_nuclei", "dilated_ladder_actin", "dilated_ladder_nuclei")
RETIRED = (r"dilated stack", r"\bfull U-Net\b", r"as above", r"as the U-Net", r"\bgroup norm\b",
           r"\bbase 32\b", r"schedule", r"[\[\]]", r"feature bank", r"deterministic", r"single-fit",
           r"painted", r"held out", r"[Pp]recomputed", r"_", r"\b(hmsc|mc3t3|atdc5)\b", r"\bA[0-4]\b",
           r"\bnan\b")


def literal(path, name):
    """A module-level literal, read from the source without importing the module."""
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError(f"src/{path.name} no longer defines {name}")


def mixed_arms():
    """The `ARMS` literal of `src/mixed_lineage.py`."""
    return literal(MIXED_CONFIG, "ARMS")


def check_against_runs(arms):
    """Every initialisation's run summary records the configured added cohort and hMSC count, both targets."""
    summaries = sorted(OUT.glob("mixed_summary*.json"))
    if len(summaries) != 10:
        raise AssertionError(f"expected ten mixed-lineage run summaries, found {len(summaries)}")
    for p in summaries:
        recorded = json.load(open(p, encoding="utf-8"))["arms"]
        for arm, spec in arms.items():
            for role in ("actin", "nuclei"):
                r = recorded[f"{arm}_{role}"]
                if r["added_cohort"] != spec["add"]:
                    raise AssertionError(f"{p.name} {arm} {role}: trained with {r['added_cohort']}, "
                                         f"configuration adds {spec['add']}")
                if r["n_hmsc"] != (spec["hmsc"] or N_HMSC):
                    raise AssertionError(f"{p.name} {arm} {role}: {r['n_hmsc']} hMSC, configuration "
                                         f"{spec['hmsc'] or N_HMSC}")


def seeds_on_disk(stem, ext=".csv"):
    """The initialisations an output exists at in the configured folder; the unsuffixed file is seed 0."""
    found = {0} if (OUT / f"{stem}{ext}").exists() else set()
    for p in OUT.glob(f"{stem}_seed*{ext}"):
        tail = p.name[len(f"{stem}_seed"):-len(ext)]
        if tail.isdigit():
            found.add(int(tail))
    return sorted(found)


def seed_range(stems, ext=".csv"):
    """'0 to 9', read from the files on disk: one run of initialisations, the same for every stem."""
    runs = {tuple(seeds_on_disk(s, ext)) for s in stems}
    if len(runs) != 1:
        raise AssertionError(f"{stems[0]} and its kin exist at different initialisations: {sorted(runs)}")
    (run,) = runs
    if len(run) < 2 or list(run) != list(range(run[0], run[-1] + 1)):
        raise AssertionError(f"{stems[0]}: initialisations {list(run)} are not one run")
    return f"{run[0]} to {run[-1]}"


def n_params(net):
    return int(sum(p.numel() for p in net.parameters() if p.requires_grad))


def check_unet(net):
    """The architecture cell, on the U-Net counted: four levels, base width 32, group norms, sigmoid head."""
    levels, base = len(net.enc), net.enc[0][0].out_channels
    norms = {type(m).__name__ for m in net.modules() if "Norm" in type(m).__name__}
    if (levels, base, norms) != (4, 32, {"GroupNorm"}):
        raise AssertionError(f"U-Net built with {levels} encoder levels, base width {base}, norms {norms}; "
                             "the cell says four, 32 and group normalisation")
    if "torch.sigmoid(self.head(" not in inspect.getsource(UNet.forward):
        raise AssertionError("the U-Net's output head is no longer a sigmoid")


def check_compact(net, s, pn):
    """A compact network's architecture cell: blocks, channels and dilations as built, and its reach."""
    got = (type(net.stem[0]).__name__, len(net.dilations), net.stem[0].out_channels, net.dilations,
           net.receptive_field)
    want = ("Conv2d", pn["dilated"]["blocks"], pn["dilated"]["channels"], s["schedule"],
            s["receptive_field_px"])
    if got != want:
        raise AssertionError(f"compact network at max dilation {s['max_dilation']}: built {got}, "
                             f"recorded {want}")


def check_ridge(pn):
    """The linear model's cells: its feature count, Step 5 in its fold and all-30 fits, no initialisation."""
    if len(pn["ridge"]["features"]) != pn["ridge"]["n_features"]:
        raise AssertionError("the ridge's feature list and feature count disagree")
    rungs = literal(SRC / "ladder_common.py", "RUNGS")
    if (len(rungs), rungs.index("geometry_only") + 1, rungs.index("full") + 1) != (5, 1, 5):
        raise AssertionError(f"the input series no longer runs geometry only (Step 1) to full (Step 5): "
                             f"{rungs}")
    for role in ROLES:
        if "resid_r5" not in csv(f"ridge_ladder_{role}_per_spheroid").columns:
            raise AssertionError(f"ridge_ladder_{role}: no Step 5 fold fits")
        for ck in TRANSFER:
            d = csv(f"ridge_transfer_{ck}_{role}_per_spheroid")
            if "cc_full" not in d.columns or set(d.source) != {"all30"}:
                raise AssertionError(f"ridge_transfer_{ck}_{role}: no all-30 Step 5 fit")
    tree = ast.parse((SRC / "ridge_baseline.py").read_text(encoding="utf-8"))
    fit = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "fit_ridge"), None)
    body = ast.unparse(fit) if fit else ""
    if "np.linalg.solve(" not in body or re.search(r"random|seed|rng", body):
        raise AssertionError("src/ridge_baseline.py fit_ridge is no longer a closed-form solve")
    stray = sorted(p.name for p in OUT.glob("ridge_*_seed*"))
    if stray:
        raise AssertionError(f"ridge outputs at another initialisation: {stray[:3]}")


def fold_design(d, name):
    """Each held-out section's fold, an imaging day named by its date, and each fold's training n."""
    if d.id.duplicated().any() or d.groupby("fold").train_n.nunique().max() != 1:
        raise AssertionError(f"{name}: not one row per section and one training n per fold")
    return dict(zip(d.id, d.fold)), d.groupby("fold").train_n.first().to_dict()


def check_folds(cfg):
    """Every fold table has the U-Net's folds and training n, both targets, at `cfg.seed` only."""
    design = fold_design(csv("actin_ladder_refit_per_spheroid"), "actin_ladder_refit")
    for name in FOLD_TABLES:
        stem = f"{name}_per_spheroid"
        d = csv(stem)
        parts = d.groupby("max_dilation") if "max_dilation" in d.columns else [("", d)]
        for reach, g in parts:
            if fold_design(g, f"{name} {reach}") != design:
                raise AssertionError(f"{name} {reach}: folds or training n differ from the "
                                     "full-brightfield model's")
        if seeds_on_disk(stem) != [cfg.seed]:
            raise AssertionError(f"{stem}: fold models at initialisations {seeds_on_disk(stem)}, "
                                 f"not only {cfg.seed}")
    for s in SEEDS:
        if s == cfg.seed:
            continue
        gate = json.load(open(OUT / f"dilated_summary{seed_suffix(s)}.json", encoding="utf-8"))["gate"]
        if any(g.get("passed") is not None or not str(g.get("note", "")).startswith("not run")
               for g in gate.values()):
            raise AssertionError(f"dilated_summary{seed_suffix(s)}.json: a compact network's fold ladder "
                                 f"ran at seed {s}")
    if len(design[0]) != N_HMSC:
        raise AssertionError(f"the fold tables hold {len(design[0])} hMSC, not {N_HMSC}")
    return design


def transfer_seeds(pn):
    """The all-30 models' initialisations, from their tables: both fits at every initialisation and reach."""
    reaches = sorted(s["max_dilation"] for s in pn["dilated"]["series"])
    spans = []
    for family, need in (("transfer_floor", None), ("dilated_transfer", reaches)):
        stems = [f"{family}_{ck}_{role}_per_spheroid" for ck in TRANSFER for role in ROLES]
        spans.append(seed_range(stems))
        for stem in stems:
            for s in seeds_on_disk(stem):
                d = csv(stem, s)
                if not {"cc_full", "cc_geom"} <= set(d.columns):
                    raise AssertionError(f"{stem} seed {s}: not both the full and the geometry-only fit")
                if need and sorted(d.max_dilation.unique()) != need:
                    raise AssertionError(f"{stem} seed {s}: reaches {sorted(d.max_dilation.unique())}")
    return spans


def mixed_runs(arms):
    """Every initialisation's run summary, by seed; each file's suffix agrees with the seed it records."""
    runs = {}
    for s in seeds_on_disk("mixed_summary", ".json"):
        rec = json.load(open(OUT / f"mixed_summary{seed_suffix(s)}.json", encoding="utf-8"))
        if rec["seed"] != s:
            raise AssertionError(f"mixed_summary{seed_suffix(s)}.json records seed {rec['seed']}")
        runs[s] = rec
    stems = [f"mixed_{arm}_{role}_per_spheroid" for arm in arms for role in ROLES]
    span = seed_range(["mixed_summary"], ".json")
    if seed_range(stems) != span:
        raise AssertionError("the mixed-arm per-section CSVs and run summaries cover different seeds")
    return runs, span


def mx_scored(arm, spec):
    """Scored groups and sections of `arm`, alike over initialisations and targets, all with a training average."""
    ref = csv(f"mixed_{arm}_actin_per_spheroid")
    ids = {g: sorted(d.id) for g, d in ref.groupby("group")}
    for role in ROLES:
        for s in SEEDS:
            d = csv(f"mixed_{arm}_{role}_per_spheroid", s)
            if {g: sorted(x.id) for g, x in d.groupby("group")} != ids:
                raise AssertionError(f"{arm} {role} seed {s}: scored groups or sections differ from "
                                     "seed 0 F-actin")
            if not np.isfinite(pd.to_numeric(d.cc_prior, errors="coerce")).all():
                raise AssertionError(f"{arm} {role} seed {s}: an evaluated section has no expectation")
    known = {"train_hmsc", "heldout_hmsc"} | {f"test_{ck}" for ck in T.CELL_TYPE}
    if set(ids) - known:
        raise AssertionError(f"{arm}: scored on unknown groups {sorted(set(ids) - known)}")
    if ("heldout_hmsc" in ids) != (spec["hmsc"] is not None):
        raise AssertionError(f"{arm}: removed hMSC scored {'heldout_hmsc' in ids}, configuration "
                             f"subsamples to {spec['hmsc']}")
    if len(ids["train_hmsc"]) + len(ids.get("heldout_hmsc", [])) != N_HMSC:
        raise AssertionError(f"{arm}: retained and removed hMSC do not make the {N_HMSC}")
    return ids


def check_groups_against_runs(arm, ids, runs):
    """Every run summary agrees with the CSV on groups, n and removed hMSC, its retained hMSC in training."""
    n = {g: len(v) for g, v in ids.items()}
    for s, rec in runs.items():
        for role in ROLES:
            r = rec["arms"][f"{arm}_{role}"]
            recorded = {g: m["n"] for g, m in r["groups"].items()}
            if recorded != n:
                raise AssertionError(f"seed {s} {arm} {role}: summary groups {recorded}, CSV {n}")
            if (r["n_hmsc"], r["n_heldout_hmsc"]) != (n["train_hmsc"], n.get("heldout_hmsc", 0)):
                raise AssertionError(f"seed {s} {arm} {role}: summary keeps {r['n_hmsc']} and removes "
                                     f"{r['n_heldout_hmsc']} hMSC, the CSV scores {n}")
            if sorted(r["heldout_hmsc_ids"]) != ids.get("heldout_hmsc", []):
                raise AssertionError(f"seed {s} {arm} {role}: removed hMSC differ from the CSV's")
            if not set(ids["train_hmsc"]) <= set(r["train_ids"]):
                raise AssertionError(f"seed {s} {arm} {role}: a retained hMSC is not in training")


def added_cohort(arm, spec, ids, runs, whole):
    """n_added and n_train, alike in every run summary; the added sections are the whole cohort MX0 tests."""
    got = set()
    for s, rec in runs.items():
        for role in ROLES:
            r = rec["arms"][f"{arm}_{role}"]
            added = sorted(set(r["train_ids"]) - set(ids["train_hmsc"]))
            if (r["n_train"] != r["n_hmsc"] + r["n_added"] or len(r["train_ids"]) != r["n_train"]
                    or len(added) != r["n_added"]):
                raise AssertionError(f"seed {s} {arm} {role}: n_train {r['n_train']} is not "
                                     f"{r['n_hmsc']} hMSC + {r['n_added']} added")
            if added != (whole[spec["add"]] if spec["add"] else []):
                raise AssertionError(f"seed {s} {arm} {role}: added sections are not the whole "
                                     f"{spec['add']} cohort")
            got.add((r["n_added"], r["n_train"]))
    if len(got) != 1:
        raise AssertionError(f"{arm}: n_added and n_train vary across initialisations or targets: {got}")
    (n_added, n_train), = got
    return n_added, n_train


def check_removed_share_dates(arm, ids, runs, date_of):
    """'Removed', not 'held out': each imaging day keeps a retained section, their count the date quota."""
    if "heldout_hmsc" not in ids:
        return
    if not set(ids["train_hmsc"]) | set(ids["heldout_hmsc"]) <= set(date_of):
        raise AssertionError(f"{arm}: an evaluated hMSC has no fold in the fold tables")
    kept = dict(Counter(date_of[i] for i in ids["train_hmsc"]))
    for s, rec in runs.items():
        for role in ROLES:
            if rec["arms"][f"{arm}_{role}"]["date_quota"] != kept:
                raise AssertionError(f"seed {s} {arm} {role}: retained hMSC per imaging day {kept}, "
                                     f"the run's quota {rec['arms'][f'{arm}_{role}']['date_quota']}")
    lone = [i for i in ids["heldout_hmsc"] if date_of[i] not in kept]
    if lone:
        raise AssertionError(f"{arm}: removed {lone} share no imaging day with a retained hMSC; "
                             "'held out' would then be the term")


def mx_training(spec, n_hmsc, n_added, n_train, n_removed):
    cell = f"{n_hmsc} hMSC"
    if spec["add"] is not None:
        cell += f" + {n_added} {T.CELL_TYPE[spec['add']]} ({n_train})"
    return cell + (f"; {n_removed} hMSC removed" if n_removed else "")


def mx_evaluated(ids):
    parts = [f"{len(ids['train_hmsc'])} hMSC retained"]
    if "heldout_hmsc" in ids:
        parts.append(f"{len(ids['heldout_hmsc'])} hMSC removed")
    parts += [f"{len(ids[f'test_{ck}'])} {name}" for ck, name in T.CELL_TYPE.items() if f"test_{ck}" in ids]
    return "; ".join(parts)


def row(arm, architecture, parameters, input_, training, seeds, evaluated, expectation=""):
    return dict(zip(COLUMNS, (arm, architecture, parameters, input_, training, seeds, evaluated,
                              expectation)))


def check_reader_names(df):
    """No code name in a header or cell; every header and cell in sentence case."""
    if list(df.columns) != COLUMNS:
        raise AssertionError(f"headers {list(df.columns)}")
    for i, r in df.iterrows():
        for c in COLUMNS:
            v = str(r[c])
            hit = next((p for p in RETIRED if re.search(p, v) or re.search(p, c)), None)
            if hit:
                raise AssertionError(f"row {i + 1} [{c}] {v!r} still carries the code name {hit!r}")
            if v and not (v[0].isupper() or v[0].isdigit() or v.startswith("hMSC")):
                raise AssertionError(f"row {i + 1} [{c}] {v!r} does not start in sentence case")
        if r[ARM].startswith("MX") and any("held" in str(r[c]).lower() for c in COLUMNS):
            raise AssertionError(f"{r[ARM]}: its hMSC are retained or removed, never held out")


def build():
    cfg = load_config()
    if cfg.seed != 0:
        raise AssertionError(f"configured seed {cfg.seed}; the unsuffixed tables are seed 0")
    pn = json.load(open(OUT / "prose_numbers.json", encoding="utf-8"))["definitions"]
    net = UNet(base=32)
    unet = n_params(net)
    if unet != UNET_PARAMS:
        raise AssertionError(f"U-Net back-solves to {unet}, text states {UNET_PARAMS}")
    check_unet(net)
    date_of, tn = check_folds(cfg)
    folds = (f"{min(tn.values())} to {max(tn.values())} hMSC sections in each of "
             f"{NUMBER_WORD[len(tn)]} folds")
    fold_seed = f"{cfg.seed} for each fold"
    all30 = f"the model trained on all {N_HMSC} sections"
    unet_seeds, compact_seeds = transfer_seeds(pn)
    check_ridge(pn)
    held_out = "Held-out hMSC; MC3T3-E1; ATDC5"
    rows = [
        row("Full-brightfield model",
            "U-Net, four encoder levels, base width 32, group normalisation, sigmoid output head",
            f"{unet:,}", "Brightfield, Step 5", f"{folds}, all {N_HMSC} for transfer",
            f"{fold_seed}, {unet_seeds} for {all30}", held_out),
        row("Outline-only model", AS_FULL, f"{unet:,}", "Distance transform D inside M, Step 1", AS_FULL,
            AS_FULL, AS_FULL),
        row("Linear model",
            f"Per-pixel linear ridge regression on {pn['ridge']['n_features']} local features",
            f"{pn['ridge']['n_features'] + 1:,}", "Brightfield, Step 5", AS_FULL, "None (closed-form fit)",
            held_out),
    ]
    for s in pn["dilated"]["series"]:
        md = s["max_dilation"]
        compact = DS.DilatedStack(max_dilation=md)
        k = n_params(compact)
        if k != DILATED_PARAMS:
            raise AssertionError(f"dilated stack at max dilation {md} has {k}, text {DILATED_PARAMS}")
        check_compact(compact, s, pn)
        rows.append(row(f"Compact network, {s['receptive_field_px']} px",
                        f"Input convolution and {pn['dilated']['blocks']} dilated blocks, "
                        f"{pn['dilated']['channels']} channels, "
                        f"dilations {', '.join(str(d) for d in s['schedule'])}",
                        f"{k:,}", "Brightfield, Step 5", AS_FULL,
                        f"{fold_seed}, {compact_seeds} for {all30}", held_out))
    arms = mixed_arms()
    if sorted(arms) != ["A0", "A1", "A2", "A3", "A4"]:
        raise AssertionError(f"mixed-lineage arms changed: {sorted(arms)}")
    check_against_runs(arms)
    runs, mx_seeds = mixed_runs(arms)
    scored = {}
    for arm in ("A0", "A1", "A2", "A3", "A4"):
        spec = arms[arm]
        if spec["add"] is not None and spec["add"] in spec["test"]:
            raise AssertionError(f"{arm} is tested on the cohort it adds, {spec['add']}")
        ids = mx_scored(arm, spec)
        n_train = len(ids["train_hmsc"])
        if n_train != (spec["hmsc"] or N_HMSC):
            raise AssertionError(f"{arm}: {n_train} hMSC retained in the CSV, configuration {spec['hmsc']}")
        tested = sorted(g[len("test_"):] for g in ids if g.startswith("test_"))
        if tested != sorted(spec["test"]):
            raise AssertionError(f"{arm}: CSV tests on {tested}, configuration {spec['test']}")
        check_groups_against_runs(arm, ids, runs)
        scored[arm] = ids
    whole = {ck: scored["A0"][f"test_{ck}"] for ck in arms["A0"]["test"]}
    for arm in ("A0", "A1", "A2", "A3", "A4"):
        spec, ids = arms[arm], scored[arm]
        if spec["add"] is not None and spec["add"] not in whole:
            raise AssertionError(f"{arm} adds {spec['add']}, which MX0 does not test")
        n_added, n_total = added_cohort(arm, spec, ids, runs, whole)
        check_removed_share_dates(arm, ids, runs, date_of)
        rows.append(row(f"MX{arm[1]}", AS_FULL, f"{unet:,}", "Brightfield, Step 5",
                        mx_training(spec, len(ids["train_hmsc"]), n_added, n_total,
                                    len(ids.get("heldout_hmsc", []))),
                        mx_seeds, mx_evaluated(ids), EXPECTATION))
    table = pd.DataFrame(rows, columns=COLUMNS)
    check_reader_names(table)
    return table


if __name__ == "__main__":
    T.write("MT-2_arms_and_configurations", build())
