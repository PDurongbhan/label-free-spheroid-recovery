#!/usr/bin/env python3
r"""
ladder_common.py - the inputs of the five steps of the spatial input ablation, with their checks and figures.

frozen_quantities() computes, once per section and from the brightfield image alone: B, the brightfield
min-max normalised once by measures.load_input; the spheroid mask M; S, the radial coordinate; R = R(B)
inside M; the residual E = B - R; and the outer shell K (S <= `CORTEX[1]`). build_rung() makes each step's
input from them by array operations alone, so no step is normalised again (inside M | outside M):
    Step 1  S | 0    Step 2  S | B    Step 3  R | B    Step 4  R + K*E | B    Step 5  B everywhere
run_gate() checks this algebra on the final arrays, and that Steps 2 to 5 are equal outside M.

config_hash() digests the bytes of this file and of masks.py, measures.py and dataset.py, a comment included,
and nuclei_ladder.py writes the digest into the record a person signs. nuclei_audit.config_hash digests the
other three files, and nuclei_recover.py refuses to train when its digest is not the signed audit's.
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import hashlib
from pathlib import Path

import numpy as np

from dataset import load_channel_intensity, BRIGHTFIELD_CHANNEL
from measures import masks_at, load_input, radial_reconstruction, CORTEX, NBINS

SIZE = 512
FTOL = 1e-6
RUNGS = ["geometry_only", "geometry_context", "radial_context", "outershell_context", "full"]


def frozen_quantities(cfg, sid, size=SIZE):
    """B, S, M, R, E and K of one section; B and S come normalised once, and nothing here normalises again."""
    bfN = load_channel_intensity(cfg.canon / sid / f"{sid}_brightfield.tif", BRIGHTFIELD_CHANNEL)
    S, M, voi = masks_at(bfN, size)
    B = load_input(cfg.canon / sid / f"{sid}_brightfield.tif", BRIGHTFIELD_CHANNEL, size)[0].numpy().astype(np.float64)
    R = radial_reconstruction(S, M, B)
    if np.isnan(R[M]).any():
        raise SystemExit(f"HARD STOP ({sid}): radial reconstruction has empty/undefined bins inside M; "
                         "no interpolation is invented here.")
    E = B - R
    K = M & (S <= CORTEX[1])
    return {"B": B, "S": S, "M": M, "R": R, "E": E, "K": K, "voi": voi}


def build_rung(name, q):
    """One step's input from frozen_quantities, by array operations alone, with no normalisation."""
    B, S, M, R, E, K = (q[k] for k in ("B", "S", "M", "R", "E", "K"))
    if name == "geometry_only":      return np.where(M, S, 0.0)
    if name == "geometry_context":   return np.where(M, S, B)
    if name == "radial_context":     return np.where(M, R, B)
    if name == "outershell_context": return np.where(M, R + K * E, B)
    if name == "full":               return B.copy()
    raise ValueError(name)


def assert_tensors(rungs, q):
    """The algebra of the five inputs, checked to FTOL. Returns (checks, failures)."""
    B, S, M, E, K = (q[k] for k in ("B", "S", "M", "E", "K"))
    r1, r2, r3, r4, r5 = (rungs[k] for k in RUNGS)
    ext = ~M
    mx = lambda a, sel: (float(np.abs(a[sel]).max()) if sel.any() else 0.0)
    checks = [
        ("r1 == r2 in M",         mx(r1 - r2, M)),
        ("r2-r1 == B out M",      mx(r2 - r1 - B, ext)),
        ("r2-r1 == 0 in M",       mx(r2 - r1, M)),
        ("out M: r2==r3",         mx(r2 - r3, ext)),
        ("out M: r2==r4",         mx(r2 - r4, ext)),
        ("out M: r2==r5",         mx(r2 - r5, ext)),
        ("r4-r3 == K*E in M",     mx(r4 - r3 - K * E, M)),
        ("r4-r3 == 0 out M",      mx(r4 - r3, ext)),
        ("r5-r4 == (1-K)*E in M", mx(r5 - r4 - (~K & M) * E, M)),
        ("r5-r4 == 0 out M",      mx(r5 - r4, ext)),
        ("r5 == B",               mx(r5 - B, np.ones_like(M, dtype=bool))),
        ("r1 == S in M",          mx(r1 - S, M)),
        ("r1 == 0 out M",         mx(r1, ext)),
    ]
    return checks, [(n, v) for n, v in checks if v > FTOL]


def run_gate(cfg, records, size=SIZE):
    """Builds and checks the five inputs of every record: their algebra, and Steps 2 to 5 equal outside M.
    Returns (all_assert_ok, ext_equal_all, per_spheroid, quantities, tensor_hashes); an entry of per_spheroid
    is (sid, fraction outside M, largest difference outside M), with the failures appended when the algebra fails."""
    all_assert_ok, ext_equal_all = True, True
    per_spheroid, quantities, tensor_hashes = [], {}, {}
    for rec in records:
        sid = rec["id"]
        q = frozen_quantities(cfg, sid, size)
        quantities[sid] = q
        rungs = {name: build_rung(name, q) for name in RUNGS}
        _, failures = assert_tensors(rungs, q)
        if failures:
            all_assert_ok = False
            per_spheroid.append((sid, float((~q["M"]).mean()), float("nan"), failures))
            continue
        ext = ~q["M"]; ref = rungs["geometry_context"][ext]
        emax = max(float(np.abs(rungs[n][ext] - ref).max()) for n in RUNGS[1:])
        if emax > FTOL:
            ext_equal_all = False
        per_spheroid.append((sid, float(ext.mean()), emax))
        tensor_hashes[sid] = {n: hashlib.sha256(np.ascontiguousarray(rungs[n]).tobytes()).hexdigest()[:16] for n in RUNGS}
    return all_assert_ok, ext_equal_all, per_spheroid, quantities, tensor_hashes


def st(x):
    """Percentile stretch to [0, 1] for display. stretch is the same at an epsilon of 1e-9 against 1e-6;
    the two give different images of a flat input, so they are not merged."""
    lo, hi = np.percentile(x, 1), np.percentile(x, 99)
    return np.clip((x - lo) / (hi - lo + 1e-6), 0, 1)


def stretch(x):
    lo, hi = np.percentile(x, 1), np.percentile(x, 99)
    return np.clip((x - lo) / (hi - lo + 1e-9), 0, 1)


def input_montage(data, out_path):
    """Figure of the five inputs, one row per (`sid`, `rungs`, `q`) of `data`."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    cols = ["geometry only\n(S | 0)", "geometry+context\n(S | B)", "radial+context\n(R | B)",
            "outer-shell+context\n(R+KE | B)", "full\n(B)"]
    n = len(data); fig, ax = plt.subplots(n, 5, figsize=(12, 2.3 * n), squeeze=False)
    for i, (sid, rungs, q) in enumerate(data):
        for j, key in enumerate(RUNGS):
            ax[i][j].imshow(st(rungs[key]), cmap="magma")
            ax[i][j].contour(q["M"], [0.5], colors="cyan", linewidths=0.5)
            ax[i][j].set_xticks([]); ax[i][j].set_yticks([])
            if i == 0:
                ax[i][j].set_title(cols[j], fontsize=8.5)
        ax[i][0].set_ylabel(sid, fontsize=8)
    fig.suptitle("Context-held-constant rungs (cyan = support mask). Rungs 2-5 share an IDENTICAL "
                 "exterior; only the within-support representation changes.", fontsize=8.5)
    fig.tight_layout(); out_path.parent.mkdir(parents=True, exist_ok=True); fig.savefig(out_path, dpi=115); plt.close(fig)


def diff_montage(data, out_path):
    """Figure of the differences between adjacent steps, one row per (`sid`, `rungs`, `q`) of `data`."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    cols = ["r2-r1\n(context | geom)", "r3-r2\n(R vs S, ctx held)", "r4-r3\n(outer-shell E)", "r5-r4\n(deeper E)"]
    keys = [("geometry_context", "geometry_only"), ("radial_context", "geometry_context"),
            ("outershell_context", "radial_context"), ("full", "outershell_context")]
    n = len(data); fig, ax = plt.subplots(n, 4, figsize=(10, 2.3 * n), squeeze=False)
    for i, (sid, rungs, q) in enumerate(data):
        for j, (a, b) in enumerate(keys):
            diff = rungs[a] - rungs[b]
            lim = max(np.abs(diff).max(), 1e-6)
            ax[i][j].imshow(diff, cmap="seismic", vmin=-lim, vmax=lim)
            ax[i][j].contour(q["M"], [0.5], colors="black", linewidths=0.5)
            ax[i][j].set_xticks([]); ax[i][j].set_yticks([])
            if i == 0:
                ax[i][j].set_title(cols[j], fontsize=8.5)
        ax[i][0].set_ylabel(sid, fontsize=8)
    fig.suptitle("Adjacent differences. r2-r1 lives OUTSIDE the mask (context); r3-r2 is a representation "
                 "swap inside; r4-r3, r5-r4 are interior increments. NOT additive fractions.", fontsize=8)
    fig.tight_layout(); fig.savefig(out_path, dpi=115); plt.close(fig)


def config_hash(cfg, records, tag, extra=""):
    h = hashlib.sha256()
    for r in sorted(records, key=lambda x: x["id"]):
        h.update(f"{r['id']}:{r['target_channel']}".encode())
    h.update(f"{tag};CORTEX:{CORTEX[1]};NBINS:{NBINS};SIZE:{SIZE};RUNGS:{','.join(RUNGS)};{extra}".encode())
    for f in ("src/masks.py", "src/measures.py", "src/dataset.py", "src/ladder_common.py"):
        p = cfg.repo / f          # anchored at the repository, so the digest does not depend on the
        if p.exists():            # working directory
            h.update(p.read_bytes())
    return h.hexdigest()[:16]
