#!/usr/bin/env python3
r"""
tablekit.py - shared by the table builders of paper/: where a table is written, its number format, and
the imaging days.

Tables are read from the folder config.yaml names as outputs_dir, and written to tables/ under it.
fixed() and pad() give one number of decimals per column, trailing zeros kept, and 1,000 with a comma.
The paper prints no acquisition date. imaging_day() gives each date its imaging day (H, M or A with a
number), numbered within each cell type in calendar order over every section the manifest lists; a
cell type with another number of days than DAYS raises.
"""

import functools
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from dataset import core_pool, load_config, manifest  # noqa: E402

from data import OUT  # noqa: E402

TABLE_OUT = OUT / "tables"
CELL_TYPE = {"hmsc": "hMSC", "mc3t3": "MC3T3-E1", "atdc5": "ATDC5"}
DAY_LETTER = {"hmsc": "H", "mc3t3": "M", "atdc5": "A"}
DAYS = {"hmsc": 6, "mc3t3": 7, "atdc5": 2}


def write(name, df):
    TABLE_OUT.mkdir(parents=True, exist_ok=True)
    p = TABLE_OUT / f"{name}.csv"
    df.to_csv(p, index=False)
    print(f"  {name} -> {p.name} ({len(df)} rows x {len(df.columns)} columns)")
    return p


@functools.lru_cache(maxsize=None)
def imaging_days():
    """{acquisition date 'YYYY-MM-DD': (cohort, imaging day)}, numbered from 1 in calendar order within each
    cell type. The sections config.yaml excludes count too, as in the paper's numbering."""
    m = manifest(load_config().manifest)
    out = {}
    for ck, letter in DAY_LETTER.items():
        pool = core_pool(m, cell_type=CELL_TYPE[ck], exclude_crop_splits=False, exclude_qc_no=False)
        dates = sorted(set(pool["date_str"].astype(str)))
        if len(dates) != DAYS[ck] or not all(re.fullmatch(r"\d{4}-\d{2}-\d{2}", x) for x in dates):
            raise AssertionError(f"{ck}: acquisition dates {dates}, not {DAYS[ck]} dates")
        for i, x in enumerate(dates, 1):
            if x in out:
                raise AssertionError(f"{x} is an acquisition date of {out[x][0]} and of {ck}")
            out[x] = (ck, f"{letter}{i}")
    return out


def imaging_day(date, cohort=None):
    """The imaging day of an acquisition date, or of a fold name or a time stamp that starts with one."""
    x = str(date)[:10]
    days = imaging_days()
    if x not in days:
        raise AssertionError(f"{date!r} is not the acquisition date of a section of the manifest")
    ck, day = days[x]
    if cohort is not None and cohort != ck:
        raise AssertionError(f"{x} is an acquisition date of {ck}, not of {cohort}")
    return day


def fixed(v, decimals):
    """v at `decimals` places, the half rounded away from zero on v as first written at ten decimals."""
    q = Decimal(format(float(v), ".10f")).quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)
    return f"{q:,f}"


def places(v):
    """The decimals a value is held at: its shortest representation, or its text as read."""
    s = v if isinstance(v, str) else repr(float(v))
    if "e" in s.lower():
        raise AssertionError(f"{v!r}: a value in exponent form has no fixed number of decimals")
    return len(s.split(".")[1]) if "." in s else 0


def pad(values):
    """A column at the decimals of its most precise cell, so no value is rounded beyond how it is held."""
    held = [v for v in values if not (isinstance(v, str) and not v.strip()) and not pd.isna(v)]
    d = max((places(v) for v in held), default=0)
    return ["" if (isinstance(v, str) and not v.strip()) or pd.isna(v) else fixed(v, d) for v in values]
