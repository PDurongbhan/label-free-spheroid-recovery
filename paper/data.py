#!/usr/bin/env python3
r"""
data.py - where the table builders of paper/ read the scored tables, and the statistics they share.

Tables are read from the folder config.yaml names as outputs_dir, and written to tables/ under it.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from dataset import load_config  # noqa: E402

OUT = load_config().outputs
SEEDS = range(10)
COHORTS = ("mc3t3", "atdc5")
TARGETS = ("actin", "nuclei")


def csv(name, seed=None):
    """A scored table of the configured folder; seed 0 is the unsuffixed file, as in src/."""
    stem = name[:-4] if name.endswith(".csv") else name
    suffix = "" if not seed else f"_seed{seed}"
    p = OUT / f"{stem}{suffix}.csv"
    if not p.exists():
        raise FileNotFoundError(f"table missing from the configured outputs folder: {p}")
    return pd.read_csv(p)


def num(x):
    return pd.to_numeric(x, errors="coerce")


def med(x):
    v = num(pd.Series(x)).dropna()
    return float(np.median(v)) if len(v) else float("nan")


def iqr(x):
    v = num(pd.Series(x)).dropna()
    return (float(np.percentile(v, 25)), float(np.percentile(v, 75))) if len(v) else (np.nan, np.nan)


def gmed_ratio(num_, den):
    """Group ratio as the exponentiated median of per-section log-ratios, the paper's convention."""
    r = np.log(num(pd.Series(num_)).values / num(pd.Series(den)).values)
    r = r[np.isfinite(r)]
    return float(np.exp(np.median(r))) if len(r) else float("nan")
