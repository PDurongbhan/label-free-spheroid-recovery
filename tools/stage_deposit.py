#!/usr/bin/env python3
r"""
stage_deposit.py - copies what is deposited into an empty staging folder.

Copied are the images, the trained models of the paper, the manifest, and imaging_days.csv. The sections
are those the released code reaches from the public manifest (--manifest) through cohort_records. Each
gives its brightfield, actin and nuclei images, and where marker_name is G-actin also its fourth channel.
The fourth channel of the other sections held an immunostained marker from a separate experiment, which
is not used here and is not deposited. The models are the folders of runs_dir, outside superseded*, that
trained_models_table.FAMILIES marks as a model family of the paper. Stops before copying if a source
file is missing or the staging folder is not empty. Files are copied, never moved, and checked by size.

Run:  python tools/stage_deposit.py --out <dir>            # images/<ID>/, models/<run>/ and two tables
      python tools/stage_deposit.py --out <dir> --dry-run
"""

import argparse
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dataset import cohort_records, load_config, manifest  # noqa: E402
from trained_models_table import FAMILIES  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "paper"))
from tablekit import CELL_TYPE, imaging_days  # noqa: E402

ROLES = ("brightfield", "actin", "nuclei")
MARKER_ROLE = "marker"
MARKER_DEPOSITED = "G-actin"
COHORTS = ("hmsc", "mc3t3", "atdc5")
MODEL_FILES = ("model.pt", "run_metadata.json")


def deposited_specimens(cfg, manifest_path):
    """Identifiers the released code can reach, and which of them contribute a fourth channel."""
    cfg = cfg._replace(manifest=manifest_path)
    ids = sorted({r["id"] for ck in COHORTS for r in cohort_records(cfg, ck, "actin")})
    df = manifest(manifest_path)
    name = df["marker_name"].astype(str).str.strip()
    marker = set(df.loc[name == MARKER_DEPOSITED, "spheroid_id"].astype(str).str.strip())
    return ids, sorted(marker & set(ids))


def deposited_models(cfg):
    """The run folders of the paper's model families, by family, from the patterns of trained_models_table."""
    out = {}
    for d in sorted(cfg.runs.iterdir()):
        if not d.is_dir() or d.name.startswith("superseded"):
            continue
        fam = next((f for f in FAMILIES if re.match(f[0], d.name)), None)
        if fam is None:
            raise SystemExit(f"unrecognised run folder: {d}")
        if fam[2]:
            out.setdefault(fam[1], []).append(d)
    return out


def imaging_day_rows():
    """(cell type, imaging day, acquisition date) of every imaging day, in the paper's order."""
    order = list(CELL_TYPE)
    rows = [(ck, day, date) for date, (ck, day) in imaging_days().items()]
    rows.sort(key=lambda r: (order.index(r[0]), int(r[1][1:])))
    return [(CELL_TYPE[ck], day, date) for ck, day, date in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest", default="manifest/spheroid_data_catalogue_public.xlsx")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    cfg = load_config()
    mpath = (cfg.repo / a.manifest).resolve()
    if not mpath.exists():
        raise SystemExit(f"manifest not found: {mpath}")
    out = Path(a.out)
    if out.exists() and any(out.iterdir()) and not a.dry_run:
        raise SystemExit(f"staging directory is not empty: {out}")

    ids, with_marker = deposited_specimens(cfg, mpath)
    models = deposited_models(cfg)
    days = imaging_day_rows()
    print(f"DEPOSIT STAGING{'  (dry run)' if a.dry_run else ''}")
    print(f"  images:   {cfg.canon}")
    print(f"  models:   {cfg.runs}")
    print(f"  manifest: {mpath}")
    print(f"  staging:  {out}\n")
    print(f"  {len(ids)} sections, {len(ROLES)} channels each, "
          f"plus the fourth channel on {len(with_marker)}: {', '.join(with_marker)}")
    for family, folders in models.items():
        print(f"  {len(folders):4} models  {family}")
    print(f"  {sum(len(f) for f in models.values()):4} models in all, {len(MODEL_FILES)} files each")
    print(f"  {len(days)} imaging days")

    plan = [(mpath, out / mpath.name)]
    for sid in ids:
        roles = list(ROLES) + ([MARKER_ROLE] if sid in with_marker else [])
        plan += [(cfg.canon / sid / f"{sid}_{role}.tif", out / "images" / sid / f"{sid}_{role}.tif") for role in roles]
    for folders in models.values():
        plan += [(d / name, out / "models" / d.name / name) for d in folders for name in MODEL_FILES]
    missing = [str(s) for s, _ in plan if not s.exists()]
    print(f"  {len(plan)} files to copy, {len(missing)} expected but absent")
    for m in missing[:8]:
        print(f"    missing: {m}")
    if missing:
        raise SystemExit("source files are missing; nothing copied")

    total = sum(s.stat().st_size for s, _ in plan)
    print(f"  total size: {total/1e9:.2f} GB")
    if a.dry_run:
        print("\n  dry run, nothing written")
        return

    for i, (src, dst) in enumerate(plan, 1):
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        if i % 100 == 0 or i == len(plan):
            print(f"    copied {i}/{len(plan)}")
    day_file = out / "imaging_days.csv"
    with open(day_file, "w", newline="\n", encoding="utf-8") as f:
        f.write("cell_type,imaging_day,acquisition_date\n")
        f.writelines(f"{c},{d},{x}\n" for c, d, x in days)

    bad = [str(d) for s, d in plan if not d.exists() or d.stat().st_size != s.stat().st_size]
    extra = [str(p) for p in out.rglob("*") if p.is_file() and p != day_file and p not in {d for _, d in plan}]
    print(f"\n  verified {len(plan) - len(bad)}/{len(plan)} files match the source in size")
    for b in bad[:8]:
        print(f"    mismatch: {b}")
    for e in extra[:8]:
        print(f"    unexpected file in staging: {e}")

    print("\n" + "=" * 60)
    if bad or extra:
        print("STAGING FAILED - do not upload:")
        if bad:
            print(f"  - {len(bad)} file(s) differ in size from the source")
        if extra:
            print(f"  - {len(extra)} file(s) in staging were not in the plan")
        raise SystemExit(1)
    print(f"STAGING COMPLETE - {len(plan)} files and {day_file.name}, {total/1e9:.2f} GB.")
    print("  The one command reads them with processed_dir at images/ and runs_dir at models/.")

if __name__ == "__main__":
    main()
