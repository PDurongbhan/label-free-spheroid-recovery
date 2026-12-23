#!/usr/bin/env python3
r"""
dataset.py - reads the configuration, the manifest and the channel images, and serves (brightfield, target) pairs.

The images are pseudocoloured RGB exports, not greyscale. Each fluorescence channel is in its lookup-table plane:
    C001 nuclei (DAPI)      blue
    C002 Alexa 488          green
    C003 Alexa 546          red
    C004 transmitted light  greyscale, read as luminance
Averaging the three planes halves the contrast. Which of 488 and 546 carries F-actin varies between
acquisitions, so the plane is read per section from the manifest, not from the target's name.

Run:  python src/dataset.py     # checks every file's plane, prints the first fold, writes one sample image
"""

import os
import random
from collections import namedtuple
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

# the index of each channel's plane in the RGB array: 0 red, 1 green, 2 blue
CHANNEL_TO_PLANE = {"C001": 2, "C002": 1, "C003": 0}
BRIGHTFIELD_CHANNEL = "C004"


def _longpath(p):
    """On Windows, the extended-length prefix, so that a path of over 260 characters opens."""
    p = os.path.abspath(str(p))
    if os.name == "nt" and not p.startswith("\\\\?\\"):
        p = "\\\\?\\" + p.replace("/", "\\")
    return p


def _read_rgb(path):
    """Load a channel TIFF as an HxWx3 float32 array, tolerating a few edge layouts."""
    import tifffile
    a = np.asarray(tifffile.imread(_longpath(path)))
    if a.ndim == 2:
        a = np.stack([a, a, a], axis=-1)
    if a.ndim == 3 and a.shape[0] in (3, 4) and a.shape[-1] not in (3, 4):
        a = np.moveaxis(a, 0, -1)
    if a.shape[-1] == 4:
        a = a[..., :3]
    return a.astype(np.float32)


def load_channel_intensity(path, channel):
    """RGB export to single-channel intensity. channel is 'C001' to 'C004'."""
    rgb = _read_rgb(path)
    if channel == BRIGHTFIELD_CHANNEL:
        return rgb.mean(axis=-1)                                # R = G = B in the brightfield export
    return rgb[..., CHANNEL_TO_PLANE[channel]]


def image_hw(path):
    """Native (H, W) of a channel file."""
    return tuple(int(v) for v in _read_rgb(path).shape[:2])


# Other modules read these fields by name: add a field at the end, and extend the defaults to match.
Cfg = namedtuple("Cfg", "repo manifest canon runs outputs seed cohorts",
                 defaults=(0, {}))


def load_config(path=None):
    """Read config.yaml. `path` overrides the location, for tests."""
    repo = Path(__file__).resolve().parents[1]
    src = Path(path) if path else repo / "config.yaml"
    if not src.exists():
        raise SystemExit(f"config not found: {src}\n"
                         "  copy config.example.yaml to config.yaml and set the paths.")
    cfg = yaml.safe_load(src.read_text())
    canon = Path(cfg["processed_dir"])
    return Cfg(
        repo=repo,
        manifest=(repo / cfg["manifest_path"]).resolve(),
        canon=canon,
        runs=Path(cfg["runs_dir"]) if cfg.get("runs_dir") else canon.parent / "runs",
        outputs=repo / cfg.get("outputs_dir", "outputs"),
        seed=int(cfg.get("seed", 0)),
        cohorts=cfg.get("cohorts", {}) or {},
    )

def qc_map(cfg):
    """spheroid_id to qc_pass. Blank rows are dropped, so that a trailing empty row of the sheet is not an entry."""
    df = manifest(cfg.manifest).dropna(how="all")
    return {str(r["spheroid_id"]).strip(): str(r["qc_pass"]).strip() for _, r in df.iterrows()}

def set_seed(seed):
    """Sets the random state of Python, NumPy and PyTorch. With num_workers=0 the augmentation draws from the
    main-process torch generator, so it is covered too. torch is imported here, so the module imports without it."""
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


NO_HOLDOUT = "1900-01-01"      # the date of no section, so that nothing is held out


def seed_suffix(seed):
    """'' for the primary initialisation, else '_seed<n>', so that the outputs of initialisations do not collide."""
    return "" if int(seed) == 0 else f"_seed{int(seed)}"


def pool_records(cfg, cell_type, exclude, target_role):
    """Every usable section of one cell type but those of `exclude`; nothing is held out."""
    train, _ = build_loo_splits(cfg.manifest, cell_type=cell_type, holdout_date=NO_HOLDOUT,
                               target_role=target_role)
    return [r for r in train if r["id"] not in exclude]


def cohort_records(cfg, key, target_role, holdout_date=NO_HOLDOUT):
    """Records for a cohort in config, minus its exclusions. Order follows the manifest."""
    if key not in cfg.cohorts:
        raise SystemExit(f"cohort '{key}' not in config; known: {sorted(cfg.cohorts)}")
    c = cfg.cohorts[key]
    train, _ = build_loo_splits(cfg.manifest, cell_type=c["cell_type"],
                                holdout_date=holdout_date, target_role=target_role)
    exclude = set(c.get("exclude") or [])
    return [r for r in train if r["id"] not in exclude]


def manifest(manifest_path):
    df = pd.read_excel(manifest_path, sheet_name="manifest", header=1, engine="openpyxl")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def core_pool(df, cell_type="hMSC", exclude_crop_splits=True, exclude_qc_no=True):
    """Usable, x60, unperturbed sections of one cell type, by default without crop splits and qc_pass=no."""
    m = ((df["usable"].astype(str) == "yes") &
         (df["cell_type"].astype(str) == cell_type) &
         (df["magnification"].astype(str) == "x60") &
         (df["condition"].astype(str) == "none"))
    pool = df[m].copy()
    if exclude_crop_splits:
        pool = pool[pool["is_crop_split"].astype(str) != "yes"]
    if exclude_qc_no:
        pool = pool[pool["qc_pass"].astype(str) != "no"]
    pool["date_str"] = pd.to_datetime(pool["experiment_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    return pool


def hmsc_core_pool(df, exclude_crop_splits=True, exclude_qc_no=True):
    return core_pool(df, cell_type="hMSC", exclude_crop_splits=exclude_crop_splits, exclude_qc_no=exclude_qc_no)


def _records(pool, target_role):
    ch_col = {"actin": "actin_channel", "nuclei": "nuclei_channel"}[target_role]
    recs = []
    for _, r in pool.iterrows():
        recs.append({
            "id": str(r["spheroid_id"]).strip(),
            "target_channel": str(r[ch_col]).strip(),
            "date": str(r["date_str"]),
        })
    return recs


def available_dates(manifest_path, cell_type="hMSC", **pool_kw):
    """The number of sections of each imaging day, the largest first."""
    pool = core_pool(manifest(manifest_path), cell_type=cell_type, **pool_kw)
    return pool.groupby("date_str").size().sort_values(ascending=False)


def build_loo_splits(manifest_path, cell_type="hMSC", holdout_date="2020-06-23",
                     target_role="actin", **pool_kw):
    """(training records, held-out records) of the fold that holds out one imaging day. Sections are grouped
    by imaging day, not by folder, since one sitting shares illumination and staining."""
    pool = core_pool(manifest(manifest_path), cell_type=cell_type, **pool_kw)
    val = pool[pool["date_str"] == holdout_date]
    train = pool[pool["date_str"] != holdout_date]
    return _records(train, target_role), _records(val, target_role)


def build_hmsc_loo_splits(manifest_path, holdout_date="2020-06-23",
                          target_role="actin", **pool_kw):
    return build_loo_splits(manifest_path, cell_type="hMSC", holdout_date=holdout_date,
                            target_role=target_role, **pool_kw)


def minmax(x):
    lo, hi = x.amin(), x.amax()
    return (x - lo) / (hi - lo + 1e-6)


def augment_pair(bf, tg):
    """Flips and 90-degree rotations, applied identically to input and target."""
    import torch
    if torch.rand(1).item() < 0.5:
        bf, tg = bf.flip(-1), tg.flip(-1)
    if torch.rand(1).item() < 0.5:
        bf, tg = bf.flip(-2), tg.flip(-2)
    k = int(torch.randint(0, 4, (1,)).item())
    if k:
        bf, tg = torch.rot90(bf, k, (-2, -1)), torch.rot90(tg, k, (-2, -1))
    return bf, tg


class SpheroidDataset:
    """(brightfield, target) pairs, area-downsampled to `size` and min-max normalised per image, so absolute
    intensity is not modelled. Not a torch Dataset, so the module imports without torch."""

    def __init__(self, records, canon_dir, target_role="actin", size=256, augment=False):
        self.records = list(records)
        self.canon_dir = Path(canon_dir)
        self.target_role = target_role
        self.size = size
        self.augment = augment

    def __len__(self):
        return len(self.records)

    def _paths(self, rid):
        d = self.canon_dir / rid
        return d / f"{rid}_brightfield.tif", d / f"{rid}_{self.target_role}.tif"

    def __getitem__(self, i):
        import torch
        import torch.nn.functional as F
        r = self.records[i]
        bf_path, tg_path = self._paths(r["id"])
        bf = load_channel_intensity(bf_path, BRIGHTFIELD_CHANNEL)
        tg = load_channel_intensity(tg_path, r["target_channel"])
        assert bf.shape == tg.shape and bf.shape[0] == bf.shape[1], (
            f"{r['id']}: expected a square, aligned pair, got bf {bf.shape} tg {tg.shape}. "
            "Resize warps to a square, so a non-square crop must be handled before it reaches here."
        )
        bf = torch.from_numpy(bf)[None, None]
        tg = torch.from_numpy(tg)[None, None]
        bf = F.interpolate(bf, size=(self.size, self.size), mode="area")[0]
        tg = F.interpolate(tg, size=(self.size, self.size), mode="area")[0]
        bf, tg = minmax(bf), minmax(tg)
        if self.augment:
            bf, tg = augment_pair(bf, tg)
        return bf.float(), tg.float()


def verify_channel_convention(manifest_path, canon_dir, tol=2.0):
    """Check every usable file uses its lookup-table plane. Returns (tally, violations)."""
    df = manifest(manifest_path)
    usable = df[df["usable"].astype(str) == "yes"]
    role_channel = {
        "brightfield": lambda r: "C004",
        "actin":       lambda r: str(r["actin_channel"]).strip(),
        "nuclei":      lambda r: str(r["nuclei_channel"]).strip(),
        "marker":      lambda r: str(r["marker_channel"]).strip(),
    }
    tally, violations = {}, []
    for _, r in usable.iterrows():
        rid = str(r["spheroid_id"]).strip()
        for role, getch in role_channel.items():
            ch = getch(r)
            if ch in ("", "none", "nan", "None"):
                continue
            path = Path(canon_dir) / rid / f"{rid}_{role}.tif"
            if not os.path.exists(_longpath(path)):
                violations.append((rid, role, ch, "file-missing"))
                continue
            rgb = _read_rgb(path)
            means = [float(rgb[..., k].mean()) for k in range(3)]
            if ch == BRIGHTFIELD_CHANNEL:
                spread = float((rgb.max(-1) - rgb.min(-1)).mean())
                ok = spread < 3.0
                detail = f"grayscale spread={spread:.1f}"
            else:
                exp = CHANNEL_TO_PLANE[ch]
                ok = (int(np.argmax(means)) == exp) or (means[exp] >= max(means) - tol)
                detail = f"means R/G/B={means[0]:.0f}/{means[1]:.0f}/{means[2]:.0f}, expect plane {exp}"
            t = tally.setdefault(ch, [0, 0])
            t[1] += 1
            t[0] += int(ok)
            if not ok:
                violations.append((rid, role, ch, detail))
    return tally, violations


def _save_sanity(record, canon_dir, out_path, target_role="actin"):
    """The brightfield and target images of one section, side by side."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = Path(canon_dir) / record["id"]
    bf = load_channel_intensity(d / f"{record['id']}_brightfield.tif", BRIGHTFIELD_CHANNEL)
    tg = load_channel_intensity(d / f"{record['id']}_{target_role}.tif", record["target_channel"])

    def stretch(x):
        lo, hi = np.percentile(x, 1), np.percentile(x, 99)
        return np.clip((x - lo) / (hi - lo + 1e-6), 0, 1)

    fig, ax = plt.subplots(1, 2, figsize=(6, 3))
    ax[0].imshow(stretch(bf), cmap="gray")
    ax[0].set_title(f"{record['id']} brightfield (input)")
    ax[1].imshow(stretch(tg), cmap="magma")
    ax[1].set_title(f"{target_role} target  (ch {record['target_channel']})")
    for a in ax:
        a.axis("off")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main():
    cfg = load_config()

    print("verifying plane convention on all usable specimens...")
    tally, violations = verify_channel_convention(cfg.manifest, cfg.canon)
    plane_name = {0: "RED", 1: "GREEN", 2: "BLUE"}
    print("\n  channel  plane   files   obey")
    for ch in sorted(tally):
        ok, tot = tally[ch]
        pl = "gray" if ch == BRIGHTFIELD_CHANNEL else plane_name[CHANNEL_TO_PLANE[ch]]
        print(f"    {ch}    {pl:6}  {tot:4}   {ok}/{tot}")
    if violations:
        print(f"\n{len(violations)} VIOLATIONS - do NOT train until resolved:")
        for v in violations[:40]:
            print("   ", *v)
    else:
        print("\nall files obey the convention. plane extraction is safe.")

    print("\nhMSC core, spheroids per experiment date (leave-one-out fold candidates):")
    print(available_dates(cfg.manifest).to_string())

    train, val = build_hmsc_loo_splits(cfg.manifest)
    print("\nfirst fold (hold out 2020-06-23):")
    print(f"  train: {len(train):2d}  {[r['id'] for r in train]}")
    print(f"  val  : {len(val):2d}  {[r['id'] for r in val]}")

    out = cfg.outputs / "loader_sanity.png"
    try:
        _save_sanity(train[0], cfg.canon, out)
        print(f"\nsanity image written: {out}")
        print("open it: left should look like a transmitted-light spheroid, right like actin structure.")
    except Exception as e:
        print(f"\n(sanity image skipped: {e.__class__.__name__}: {e}; `pip install matplotlib` if missing)")


if __name__ == "__main__":
    main()
