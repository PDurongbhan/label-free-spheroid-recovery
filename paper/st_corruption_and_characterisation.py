#!/usr/bin/env python3
r"""
st_corruption_and_characterisation.py - Supplementary Tables 18 and 7, from one module and one CSV.

Table 18: the unaltered-image control and the five alterations, each with its reader definition, its
settings as the per-section CSV holds them, and whether degrade() rescales the altered image; every
claim a definition makes about the code is asserted against degrade()'s source. Table 7: per family,
target and setting, the median and IQR of the four measures and, for radial redistribution, the
achieved shell-to-core multiplier. Its Note column marks the two exceptions to the measures'
complementarity, found from the medians against the radial redistribution grid with no threshold
typed, and asserted to be the two expected: the shell-to-core ratio lowered by additive noise on
F-actin, and residual correlation insensitive to blur on nuclei.

Run:  python paper/st_corruption_and_characterisation.py
"""

import ast
import inspect
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tablekit as T  # noqa: E402
from data import csv, iqr, med  # noqa: E402

sys.path.insert(0, str(T.HERE.parent / "src"))
import diagnostic_validation as DV  # noqa: E402

CONTROL, REDISTRIBUTION = "identity", "radial_redistribution"
CONTROL_NAME = "Unaltered image (control)"
TARGET_NAME = {"actin": "F-actin", "nuclei": "Nuclei"}
MEASURES = (("local", "Residual correlation", "Residual correlation"),
            ("logplace", "Error in radial placement (log)", "Shell-to-core ratio"),
            ("pearson", "Pearson correlation", "Pearson correlation"),
            ("ssim", "SSIM", "SSIM"))
# the alterations' reader names, in the order the tables list them after the control
FAMILY_NAME = {"radial_redistribution": "Radial redistribution", "radial_blob": "Structure replacement",
               "amplitude": "Amplitude scaling", "blur": "Blur", "noise": "Additive noise"}
EXPECTED_CAVEATS = {("actin", "noise", "logplace"): ("lowered", "0.452"),
                    ("nuclei", "blur", "local"): ("insensitive", "0.939")}

# {nbins} is filled with the module's NBINS; check_definitions() asserts each claim about the code
DEFINITION = {
    "identity": "Control: the unaltered ground truth, scored against itself.",
    "radial_redistribution": (
        "Ground truth within M multiplied by exp(−αρ), where ρ is the radial coordinate (0 at the rim, 1 "
        "at the deepest point), then rescaled to the ground truth's total intensity within M; α > 0 "
        "moves intensity towards the rim and α < 0 towards the core."),
    "radial_blob": (
        "Ground truth within M blended with its own mean intensity in {nbins} bins of ρ, as (1 − f) × "
        "ground truth + f × that profile at fraction f, then rescaled to the ground truth's total "
        "intensity within M; at f = 1 the image within M varies with ρ alone."),
    "blur": (
        "Whole image convolved with an isotropic Gaussian of standard deviation σ pixels, then "
        "rescaled within M to the ground truth's total intensity there."),
    "amplitude": "Ground truth within M multiplied by a constant factor, without rescaling.",
    "noise": (
        "Zero-mean Gaussian noise added within M, its standard deviation the stated multiple of the "
        "ground truth's within M; negative values set to zero, without rescaling."),
}


def _name(node):
    """The bare name of a called function: _renorm for _renorm(...), clip for np.clip(...)."""
    return node.id if isinstance(node, ast.Name) else getattr(node, "attr", "")


def _filters_whole_frame(inner, img):
    """Whether a branch returns the Gaussian filter of the whole `truth`, with no part then overwritten."""
    var = img.args[0] if isinstance(img, ast.Call) and img.args else img
    if not isinstance(var, ast.Name):
        return False
    assigns = [n for n in inner if isinstance(n, ast.Assign)]

    def filter_of_truth(v):
        return (isinstance(v, ast.Call) and _name(v.func) == "gaussian_filter"
                and isinstance(v.args[0], ast.Name) and v.args[0].id == "truth")

    filtered = any(len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)
                   and n.targets[0].id == var.id and filter_of_truth(n.value) for n in assigns)
    partly = any(isinstance(t, ast.Subscript) and _name(t.value) == var.id
                 for n in assigns for t in n.targets)
    return filtered and not partly


def degrade_branches():
    """Each branch of DV.degrade(), from its source: rescaled, clipped, whole frame, profile calls."""
    fn = ast.parse(inspect.getsource(DV.degrade)).body[0]
    out = {}
    for node in fn.body:
        while isinstance(node, ast.If):
            t = node.test
            if not (isinstance(t, ast.Compare) and isinstance(t.left, ast.Name)
                    and t.left.id == "family" and len(t.ops) == 1 and isinstance(t.ops[0], ast.Eq)
                    and isinstance(t.comparators[0], ast.Constant)):
                raise AssertionError(f"degrade(): a branch that does not test the family: "
                                     f"{ast.unparse(t)}")
            fam = t.comparators[0].value
            if fam in out:
                raise AssertionError(f"degrade(): two branches for {fam}")
            inner = [n for s in node.body for n in ast.walk(s)]
            rets = [n for n in inner if isinstance(n, ast.Return)]
            if len(rets) != 1 or not isinstance(rets[0].value, ast.Tuple):
                raise AssertionError(f"degrade(), {fam}: not one return of (image, note)")
            img = rets[0].value.elts[0]
            renorm = isinstance(img, ast.Call) and _name(img.func) == "_renorm"
            if not renorm and any(isinstance(n, ast.Name) and n.id == "_renorm" for n in inner):
                raise AssertionError(f"degrade(), {fam}: _renorm is used, but not on the returned image")
            clip0 = (isinstance(img, ast.Call) and _name(img.func) == "clip" and len(img.args) >= 2
                     and isinstance(img.args[1], ast.Constant) and img.args[1].value == 0)
            profile = [n for n in inner if isinstance(n, ast.Call)
                       and _name(n.func) == "_radial_profile_map"]
            out[fam] = {"renormalised": renorm, "clips at zero": clip0,
                        "filters the whole frame": _filters_whole_frame(inner, img),
                        "profile calls": profile}
            node = node.orelse[0] if len(node.orelse) == 1 else None
    if not out:
        raise AssertionError("degrade(): no family branches found")
    return out


def definitions(families):
    """Each family's entry in the definition list of DV's module docstring, read from its first entry."""
    doc = inspect.getdoc(DV) or ""
    names = "|".join(families)
    start = re.search(r"^[ \t]*identity[ \t]+control", doc, flags=re.M)
    if not start:
        raise AssertionError("the family definition list was not found")
    doc = doc[start.start():]
    out = {}
    for fam in families:
        m = re.search(rf"^[ \t]*{fam}[ \t]+(.+?)(?=^[ \t]*(?:{names})[ \t]+|\n[ \t]*\n|\Z)",
                      doc, flags=re.S | re.M)
        if not m:
            raise AssertionError(f"no definition-list entry for {fam} in the module docstring")
        out[fam] = " ".join(m.group(1).split())
    if "NOT renormalised" not in out["amplitude"]:
        raise AssertionError(f"amplitude parsed as: {out['amplitude']!r}")
    return out


def check_renormalisation(branches, entries):
    """Where a definition-list entry states renormalisation, the code agrees."""
    stated = {}
    for fam, e in entries.items():
        if re.search(r"\bNOT renormalised\b", e):
            stated[fam] = False
        elif re.search(r"\brenormalis(?:e|ed)\b", e, flags=re.I):
            stated[fam] = True
    for fam, s in stated.items():
        if s != branches[fam]["renormalised"]:
            raise AssertionError(f"{fam}: the docstring says renormalised {s}, degrade() does "
                                 f"{branches[fam]['renormalised']}")
    if stated.get("amplitude") is not False:
        raise AssertionError("the docstring's amplitude entry was not read as NOT renormalised")
    return stated


def check_definitions(branches):
    """Every claim a reader definition makes about the code, against degrade()'s source."""
    if set(DEFINITION) != set(branches):
        raise AssertionError(f"definitions for {sorted(DEFINITION)}, branches {sorted(branches)}")
    if inspect.signature(DV._radial_profile_map).parameters["nbins"].default != DV.NBINS:
        raise AssertionError("_radial_profile_map does not default to NBINS")
    for c in (c for b in branches.values() for c in b["profile calls"]):
        if len(c.args) > 3 or any(k.arg == "nbins" for k in c.keywords):
            raise AssertionError("degrade() overrides the profile's bin count")
    out = {}
    for fam, b in branches.items():
        text = DEFINITION[fam].format(nbins=DV.NBINS)
        if ("rescaled" in text) != b["renormalised"]:
            raise AssertionError(f"{fam}: the definition and degrade() disagree on rescaling")
        if fam != CONTROL and not b["renormalised"] and "without rescaling" not in text:
            raise AssertionError(f"{fam}: the definition does not say it is not rescaled")
        if ("negative values set to zero" in text) != b["clips at zero"]:
            raise AssertionError(f"{fam}: the definition and degrade() disagree on clipping at zero")
        if text.startswith("Whole image") != b["filters the whole frame"]:
            raise AssertionError(f"{fam}: the definition and degrade() disagree on the whole frame")
        if bool(b["profile calls"]) != (f"{DV.NBINS} bins" in text):
            raise AssertionError(f"{fam}: the definition and degrade() disagree on the profile")
        out[fam] = text
    return out


def find_caveats(m, families, targets):
    """The exceptions in the medians m, {(target, family, measure): direction}, and structure alterations."""
    red = {t: m.loc[(REDISTRIBUTION, t)] for t in targets}
    place_floor = {t: float(red[t].logplace.abs().min()) for t in targets}
    rc_floor = {t: float(red[t].local.min()) for t in targets}
    others = [f for f in families if f not in (CONTROL, REDISTRIBUTION)]
    found, moves_place = {}, {}
    for f in others:
        for t in targets:
            v = m.loc[(f, t)].logplace
            moves_place[(f, t)] = bool(v.abs().max() >= place_floor[t])
            if moves_place[(f, t)]:
                if not ((v < 0).all() or (v > 0).all()):
                    raise AssertionError(f"{f}, {t}: placement changes sign across severities")
                found[(t, f, "logplace")] = "lowered" if (v < 0).all() else "raised"
    structure = []
    for f in others:
        if any(moves_place[(f, t)] for t in targets):
            continue
        below = {t: bool(m.loc[(f, t)].local.min() < rc_floor[t]) for t in targets}
        if any(below.values()):
            structure.append(f)
            for t in targets:
                if not below[t]:
                    found[(t, f, "local")] = "insensitive"
    return found, structure


def caveat_phrases(found, m, family_name):
    """The Note cell of each exception, once the exceptions found from the medians are the two expected."""
    if set(found) != set(EXPECTED_CAVEATS):
        raise AssertionError(f"exceptions found {sorted(found)}; expected {sorted(EXPECTED_CAVEATS)}")
    measure_name = {k: phrase for k, _head, phrase in MEASURES}
    phrase = {}
    for (t, f, meas), direction in found.items():
        want, quoted = EXPECTED_CAVEATS[(t, f, meas)]
        top = max(DV.SWEEPS[f])
        v = float(m.loc[(f, t, top), meas])
        shown = float(np.exp(v)) if meas == "logplace" else v
        if direction != want or f"{shown:.3f}" != quoted:
            raise AssertionError(f"{t} {f}: {direction}, {shown:.3f} at {top:g}; expected {want}, {quoted}")
        to = "to" if direction == "insensitive" else "by"
        phrase[(f, t)] = f"{measure_name[meas]} {direction} {to} {family_name[f].lower()}"
    return phrase


def build():
    d = csv("diagnostic_validation_per_spheroid")
    d["logplace"] = np.log(d.cc_ratio)

    branches = degrade_branches()
    families = list(branches)
    if set(families) != set(DV.SWEEPS) or set(families) != set(d.family):
        raise AssertionError(f"degrade() {families}, SWEEPS {list(DV.SWEEPS)}, "
                             f"CSV {sorted(set(d.family))}")
    for fam in families:
        if sorted(d[d.family == fam].severity.unique()) != sorted(DV.SWEEPS[fam]):
            raise AssertionError(f"{fam}: the CSV's grid is not SWEEPS's")
    targets = sorted(d.target.unique())
    if set(targets) != set(TARGET_NAME):
        raise AssertionError(f"targets {targets}")
    family_name = {CONTROL: CONTROL_NAME, **FAMILY_NAME}
    if set(family_name) != set(families):
        raise AssertionError(f"reader names for {sorted(family_name)}, families {sorted(families)}")
    order = list(family_name)

    entries = definitions(families)
    check_renormalisation(branches, entries)
    defs = check_definitions(branches)

    grid = []
    for fam in order:
        sev = sorted(d[d.family == fam].severity.unique())
        grid.append({"Family": family_name[fam], "Definition": defs[fam],
                     "Settings": ", ".join(f"{s:g}" for s in sev), "Number of settings": len(sev),
                     "Rescaled": "yes" if branches[fam]["renormalised"] else "no"})
    if sum(g["Number of settings"] for g in grid) != 24:
        raise AssertionError("the grid is not 24 settings")

    m = d.groupby(["family", "target", "severity"])[["local", "logplace"]].agg(med)
    found, structure = find_caveats(m, families, targets)
    doc_structure = {f for f, e in entries.items() if "structure" in e.lower()}
    if set(structure) != doc_structure:
        raise AssertionError(f"structure failures {structure}; the docstring's {sorted(doc_structure)}")
    phrase = caveat_phrases(found, m, family_name)

    vals = []
    for fam in order:
        for (t, s), g in d[d.family == fam].groupby(["target", "severity"]):
            row = {"Family": family_name[fam], "Target": TARGET_NAME[t], "Setting": s, "n": len(g),
                   "Achieved shell-to-core multiplier": (round(med(g.cc_ratio), 4)
                                                         if fam == REDISTRIBUTION else ""),
                   "Note": phrase.get((fam, t), "")}
            for col, head, _phrase in MEASURES:
                q1, q3 = iqr(g[col])
                row[f"{head}, median"] = round(med(g[col]), 4)
                row[f"{head}, IQR"] = f"{q1:.4f} to {q3:.4f}"
            vals.append(row)
    v = pd.DataFrame(vals)
    for col in ["Setting", "Achieved shell-to-core multiplier"] + [f"{h}, median" for _c, h, _p in MEASURES]:
        v[col] = T.pad(list(v[col]))
    return pd.DataFrame(grid), v


if __name__ == "__main__":
    g, v = build()
    T.write("ST_corruption_definitions_and_grids", g)
    T.write("ST_characterisation_values", v)
