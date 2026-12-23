#!/usr/bin/env python3
r"""
st_input_series_algebra.py - Supplementary Table 14, the five input steps: each step's name, its input
inside and outside M, and what changes from the step before. Each row is checked against
ladder_common.build_rung on random arrays, and each symbol's meaning against the code that builds it.

Run:  python paper/st_input_series_algebra.py
"""

import inspect
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tablekit as T  # noqa: E402

sys.path.insert(0, str(T.HERE.parent / "src"))
import ladder_common as LC  # noqa: E402
import measures  # noqa: E402

MINUS = "−"

STEPS = [
    ("geometry_only", "S", "0", lambda q: np.where(q["M"], q["S"], 0.0),
     "*D*, outline only",
     "the distance transform alone; no brightfield anywhere"),
    ("geometry_context", "S", "B", lambda q: np.where(q["M"], q["S"], q["B"]),
     "*D* + brightfield outside the mask",
     "brightfield outside *M*; inside *M* unchanged"),
    ("radial_context", "R", "B", lambda q: np.where(q["M"], q["R"], q["B"]),
     "*R*(*B*), radial profile",
     "inside *M*, *D* replaced by the radial profile *R*(*B*) of the brightfield"),
    ("outershell_context", "R + K E", "B", lambda q: np.where(q["M"], q["R"] + q["K"] * q["E"], q["B"]),
     "*R*(*B*) + residual in the outer shell",
     f"the residual *B* {MINUS} *R*(*B*) restored in the outer shell only"),
    ("full", "B", "B", lambda q: q["B"].copy(),
     "*B*, full brightfield",
     "the residual restored in the interior; the full brightfield"),
]

READER = {"S": "*D*", "R": "*R*(*B*)", "B": "*B*", "0": "0",
          "R + K E": f"*R*(*B*), plus *B* {MINUS} *R*(*B*) in the outer shell"}

MEANING = ["S, M, voi = masks_at(bfN, size)", "R = radial_reconstruction(S, M, B)", "E = B - R",
           "K = M & (S <= CORTEX[1])"]
COLUMNS = ["Step", "Name", "Inside *M*", "Outside *M*", "Change from the previous step"]


def check_meaning():
    """The reader map's symbols are the code's: S the distance transform of masks_at, and so on."""
    fq = inspect.getsource(LC.frozen_quantities)
    for line in MEANING:
        if line not in fq:
            raise AssertionError(f"ladder_common.frozen_quantities no longer builds {line!r}: re-derive "
                                 "the reader names of its symbols")
    ma = inspect.getsource(measures.masks_at)
    if "dt_nat = distance_transform_edt(sel_nat)" not in ma or "return dt, raw, voi" not in ma:
        raise AssertionError("measures.masks_at no longer returns the distance transform first, so S "
                             "may not be the text's D")
    if LC.CORTEX is not measures.CORTEX:
        raise AssertionError("the input series' shell K is not built on measures.py's outer-shell band")


def check_reader(df):
    """Nothing printed is a code symbol: no underscore, capital outside italics or 'radial reconstruction'."""
    for cell in list(df.columns) + [str(v) for v in df.drop(columns="Step").to_numpy().ravel()]:
        roman = re.sub(r"\*[^*]+\*", "", cell)
        if "_" in cell or re.search(r"(?<![\w-])[A-Z](?![\w-])", roman) or "radial reconstruction" in cell:
            raise AssertionError(f"a code name or roman symbol survives in {cell!r}")
    if any(h[:1].islower() for h in df.columns):
        raise AssertionError(f"headers not in sentence case: {list(df.columns)}")


def build():
    check_meaning()
    rng = np.random.default_rng(0)
    shape = (32, 32)
    M = rng.random(shape) > 0.3
    S = np.where(M, rng.random(shape), 0.0)
    B, R = rng.random(shape), rng.random(shape)
    q = {"B": B, "S": S, "M": M, "R": R, "E": B - R, "K": M & (S <= LC.CORTEX[1])}
    rows = []
    for k, (name, inside, outside, fn, reader, change) in enumerate(STEPS, start=1):
        if name != LC.RUNGS[k - 1]:
            raise AssertionError(f"step {k} is {LC.RUNGS[k - 1]} in the code, {name} here")
        if not np.allclose(LC.build_rung(name, q), fn(q)):
            raise AssertionError(f"step {k} algebra disagrees with build_rung")
        missing = {inside, outside} - set(READER)
        if missing:
            raise AssertionError(f"step {k}: no reader form for {sorted(missing)}")
        rows.append(dict(zip(COLUMNS, [k, reader, READER[inside], READER[outside], change])))
    df = pd.DataFrame(rows, columns=COLUMNS)
    check_reader(df)
    return df


if __name__ == "__main__":
    T.write("ST_input_series_algebra", build())
