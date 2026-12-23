#!/usr/bin/env python3
r"""
st_mask_region_parameters.py - Supplementary Table 12, every parameter of the spheroid mask, the
evaluation region, the radial coordinate's bands and bins, the nuclei smoothing scale and the two
inspection flags, read from the module that uses it: constants imported, and the three literals inside
masks.py's function bodies (the pre-Sobel sigma, the frame margin, the evaluation-region threshold)
read from the source and asserted to occur once. Units name their frame, each side read from the code.

Each row's pointer into the code is asserted to exist, though only group, parameter, value and unit
print. Also asserted: the two flag thresholds decide nothing (only masks._flags and print calls read
them), so "inspection only" holds; the flag units match masks._process_one's arithmetic; and no cell or
header carries an underscore, a code spelling, or a variable outside italics (*M*, *V*, *ρ*, *σ*).

Run:  python paper/st_mask_region_parameters.py
"""

import ast
import inspect
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tablekit as T  # noqa: E402
from data import OUT  # noqa: E402

sys.path.insert(0, str(T.HERE.parent / "src"))
import ladder_common as LC  # noqa: E402
import masks  # noqa: E402
import nuclei_audit  # noqa: E402
import measures  # noqa: E402

NAME = "ST_mask_and_region_parameters"
STAGE_A = "nuclei_ladder_stageA_2020-06-23.json"
COLUMNS = ["Group", "Parameter", "Value", "Unit", "Source"]
PRINTED = COLUMNS[:4]                   # the pointer is checked, not printed
MASK, REGION, RADIAL, NUCLEI, FLAGS = ("Spheroid mask *M*", "Evaluation region *V*", "Radial coordinate *ρ*",
                                       "Nuclei smoothing scale", "Inspection flags")
CODE_SPELLING = re.compile(r"\b(sigma|rho|pi|sqrt)\b|px at|_")
FLAG_ARITHMETIC = {
    masks._process_one: ["ext = actin_extent(", "total = float(ext.sum())",
                         "contain = float((voi & ext).sum()) / total", '"voi_occ": float(voi.mean())'],
    masks._flags: ['r["voi_occ"] > OCC_CEILING', 'r["containment"] < GATE_CONTAIN'],
}
INSPECTION_ONLY = {"GATE_CONTAIN", "OCC_CEILING"}


def literal(module, pattern, what):
    """A literal inside a function body, found once in the module's source, and the function that holds it."""
    src = Path(inspect.getsourcefile(module)).read_text(encoding="utf-8")
    hits = re.findall(pattern, src)
    if len(hits) != 1:
        raise AssertionError(f"{what}: expected one occurrence in {module.__name__}.py, found {len(hits)}")
    holders = [n for n, f in inspect.getmembers(module, inspect.isfunction)
               if f.__module__ == module.__name__ and re.search(pattern, inspect.getsource(f))]
    if len(holders) != 1:
        raise AssertionError(f"{what}: expected one function holding it in {module.__name__}.py, "
                             f"found {holders}")
    return hits[0], holders[0]


def ref(module, name):
    """A Source pointer, 'file, name', to a constant or function that exists in that module."""
    if not hasattr(module, name):
        raise AssertionError(f"Source points to {module.__name__}.{name}, which does not exist")
    return f"{Path(inspect.getsourcefile(module)).name}, {name}"


def side(n):
    return f"{n} × {n}"


def check_flag_units():
    for fn, needles in FLAG_ARITHMETIC.items():
        src = inspect.getsource(fn)
        for needle in needles:
            if needle not in src:
                raise AssertionError(f"masks.{fn.__name__} no longer has {needle!r}: re-derive the units "
                                     "of the inspection flags")


def check_inspection_only():
    """GATE_CONTAIN and OCC_CEILING decide nothing: only masks._flags and print calls read them."""
    for path in sorted((T.HERE.parent / "src").glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        parent = {c: p for p in ast.walk(tree) for c in ast.iter_child_nodes(p)}
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                used = {a.name for a in node.names}
            elif isinstance(node, ast.Attribute):
                used = {node.attr}
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                used = {node.id}
            else:
                continue
            hit = used & (INSPECTION_ONLY | {"_flags"})
            if not hit:
                continue
            if path.name != "masks.py":
                raise AssertionError(f"{path.name} refers to masks' {sorted(hit)}, so the flag thresholds "
                                     "may decide something: 'inspection only' needs re-checking")
            if not hit & INSPECTION_ONLY:
                continue
            p, ok = node, False
            while p in parent and not ok:
                p = parent[p]
                ok = ((isinstance(p, ast.FunctionDef) and p.name == "_flags") or
                      (isinstance(p, ast.Call) and isinstance(p.func, ast.Name) and p.func.id == "print"))
            if not ok:
                raise AssertionError(f"masks.py reads {sorted(hit)} at line {node.lineno} outside _flags and "
                                     "print: 'inspection only' needs re-checking")


def check_reader(df):
    reader = df.drop(columns=["Source"])
    for cell in list(df.columns) + [str(v) for v in reader.to_numpy().ravel()]:
        roman = re.sub(r"\*[^*]+\*", "", cell)
        if (CODE_SPELLING.search(cell) or re.search(r"(?<![\w-])[A-Z](?![\w-])", roman)
                or re.search("[ρσα]", roman)):
            raise AssertionError(f"a code name or roman variable survives in {cell!r}")
    for col in ("Group", "Parameter"):
        low = [v for v in df[col] if v[:1].islower()]
        if low:
            raise AssertionError(f"{col} cells not in sentence case: {low}")
    if any(h[:1].islower() for h in df.columns):
        raise AssertionError(f"headers not in sentence case: {list(df.columns)}")


def build():
    floor = inspect.signature(masks._central).parameters["min_frac"].default
    eight = int(nuclei_audit.EIGHT.sum())
    stage_a = json.load(open(OUT / STAGE_A))
    sigma = stage_a["density_sigma"]
    if not nuclei_audit.SIZE == LC.SIZE == stage_a["size"]:
        raise AssertionError(f"the nuclei rule's frame {nuclei_audit.SIZE}, the working frame {LC.SIZE} "
                             f"and the sigma record's size {stage_a['size']} disagree")
    pre_sigma, pre_fn = literal(masks, r"gaussian_filter\(bf_native, (\d+)\)", "sigma")
    margin, margin_fn = literal(masks, r"int\((0\.\d+) \* N\)", "frame margin")
    v_thr, v_fn = literal(masks, r"BLUR\) > (0\.\d+)", "V threshold")
    (close_min, close_ref), _ = literal(masks, r"cl = max\((\d+), int\(round\(CLOSE_REF \* N / (\d+)\)\)\)",
                                       "closing reference frame and minimum")
    _, radius_fn = literal(nuclei_audit, r"np\.sqrt\(sizes\[i\] / np\.pi\)", "equivalent radius")
    check_flag_units()
    check_inspection_only()
    v256, work = f"px, {side(masks.SIZE)} frame", side(LC.SIZE)
    n512 = f"{side(nuclei_audit.SIZE)} frame"
    R = [
        (MASK, "Gaussian smoothing before Sobel, *σ*", pre_sigma, "px, native frame", ref(masks, pre_fn)),
        (MASK, "Sobel magnitude threshold", masks.EDGE_PCT, "percentile", ref(masks, "EDGE_PCT")),
        (MASK, "Frame margin cleared", margin, "fraction of frame side", ref(masks, margin_fn)),
        (MASK, f"Closing iterations at a {close_ref} px frame, scaled with frame side, at least {close_min}",
         masks.CLOSE_REF, "iterations", ref(masks, "CLOSE_REF")),
        (MASK, "Component size floor", floor, "fraction of frame area", ref(masks, "_central")),
        (MASK, "Component kept", "nearest the frame centre", "", ref(masks, "_central")),
        (REGION, "Dilation", masks.DILATE, v256, ref(masks, "DILATE")),
        (REGION, "Gaussian blur, *σ*", masks.BLUR, v256, ref(masks, "BLUR")),
        (REGION, "Threshold on the blurred mask", v_thr, "", ref(masks, v_fn)),
        (REGION, "Erosion", masks.ERODE, v256, ref(masks, "ERODE")),
        (REGION, f"Frame on which *V* is built, before resizing to {work} working frame", masks.SIZE,
         "px, frame side", ref(masks, "SIZE")),
        (RADIAL, "Outer-shell band", f"{measures.CORTEX[0]} to {measures.CORTEX[1]}", "*ρ*",
         ref(measures, "CORTEX")),
        (RADIAL, "Core band", f"{measures.CORE[0]} to {measures.CORE[1]}", "*ρ*", ref(measures, "CORE")),
        (RADIAL, "Radial bins", measures.NBINS, "bins", ref(measures, "NBINS")),
        (NUCLEI, "Nuclear component floor", nuclei_audit.MIN_COMPONENT_PX, f"pixels of area, {n512}",
         ref(nuclei_audit, "MIN_COMPONENT_PX")),
        (NUCLEI, "Connectivity", f"{eight - 1}-connected", "", ref(nuclei_audit, "EIGHT")),
        (NUCLEI, "Equivalent radius", "√(area/π)", f"px, {n512}", ref(nuclei_audit, radius_fn)),
        (NUCLEI, "Smoothing scale, *σ*", round(float(sigma), 4), f"px, {n512}",
         f"{OUT.name}/{STAGE_A}, density_sigma"),
        (FLAGS, "Containment flag threshold, inspection only", masks.GATE_CONTAIN,
         "fraction of the F-actin extent", ref(masks, "GATE_CONTAIN")),
        (FLAGS, "Frame occupancy by *V*, flag threshold, inspection only", masks.OCC_CEILING,
         "fraction of frame area", ref(masks, "OCC_CEILING")),
    ]
    if eight != 9:
        raise AssertionError("nuclei structuring element is not 8-connected")
    df = pd.DataFrame(R, columns=COLUMNS)
    check_reader(df)
    return df[PRINTED]


if __name__ == "__main__":
    T.write(NAME, build())
