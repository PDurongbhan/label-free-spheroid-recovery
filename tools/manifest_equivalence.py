#!/usr/bin/env python3
r"""
manifest_equivalence.py - checks that the deposited manifest yields the same splits as the working one.

Fold membership comes from experiment_date through pd.to_datetime with errors="coerce", so a re-export that
writes the dates in another order, or a value that fails to parse, changes the folds without an error,
and counts would not show it. For both manifests every date must parse strictly with none coerced; dates
of the source missing from the public one are listed. Then the identifier lists are compared in order: the
train and held-out sections of build_hmsc_loo_splits for every fold of FOLDS, and cohort_records for each
cohort, for both targets. Every identifier the public manifest makes reachable must have a folder.
Prints "EQUIVALENCE PASSED", or "EQUIVALENCE FAILED" with what failed.

Run:  python tools/manifest_equivalence.py --public manifest/spheroid_data_catalogue_public.xlsx
      python tools/manifest_equivalence.py --public <new> --source <old>   # compare two manifests
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dataset import build_hmsc_loo_splits, cohort_records, load_config, manifest  # noqa: E402

FOLDS = ["2020-06-20", "2020-06-23", "2020-06-25", "2020-06-27", "2020-06-30", "2020-07-02"]
COHORTS = ["hmsc", "mc3t3", "atdc5"]
ROLES = ["actin", "nuclei"]


def ids(records):
    return [r["id"] for r in records]


def splits(manifest_path, cfg):
    """Every identifier list the released code can construct from one manifest."""
    out = {}
    for role in ROLES:
        for date in FOLDS:
            tr, va = build_hmsc_loo_splits(manifest_path, holdout_date=date, target_role=role)
            out[f"hmsc/{role}/{date}/train"] = ids(tr)
            out[f"hmsc/{role}/{date}/val"] = ids(va)
        for ck in COHORTS:
            out[f"cohort/{role}/{ck}"] = ids(cohort_records(cfg._replace(manifest=manifest_path),
                                                            ck, role))
    return out


def check_dates(path, label):
    df = manifest(path)
    raw = df["experiment_date"]
    coerced = pd.to_datetime(raw, errors="coerce")
    n_bad = int(coerced.isna().sum() - raw.isna().sum())
    strict_ok = True
    try:
        pd.to_datetime(raw.dropna(), errors="raise")
    except Exception as e:
        strict_ok = False
        print(f"    strict parse failed: {type(e).__name__}: {e}")
    print(f"  {label:8} {len(df):3} rows, {coerced.notna().sum():3} dates parsed, "
          f"{n_bad} coerced to NaT, strict parse {'ok' if strict_ok else 'FAILED'}")
    return set(coerced.dropna().dt.strftime("%Y-%m-%d")), n_bad == 0 and strict_ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--public", required=True)
    ap.add_argument("--source", default=None,
                    help="manifest to compare against; defaults to the one in config")
    a = ap.parse_args()

    cfg = load_config()
    pub = Path(a.public).resolve()
    src = Path(a.source).resolve() if a.source else cfg.manifest
    if not pub.exists():
        raise SystemExit(f"public manifest not found: {pub}")

    print("MANIFEST EQUIVALENCE")
    print(f"  source: {src}")
    print(f"  public: {pub}\n")

    print("dates")
    src_dates, src_ok = check_dates(src, "source")
    pub_dates, pub_ok = check_dates(pub, "public")
    date_ok = src_ok and pub_ok
    lost = src_dates - pub_dates
    print(f"  dates present in the source and absent from the public manifest: {sorted(lost) or 'none'}")

    print("\nsplits")
    s_sp, p_sp = splits(src, cfg), splits(pub, cfg)
    bad = []
    for k in sorted(set(s_sp) | set(p_sp)):
        s, p = s_sp.get(k), p_sp.get(k)
        if s != p:
            bad.append((k, s, p))
    print(f"  {len(s_sp)} identifier lists compared, {len(bad)} differ")
    for k, s, p in bad[:6]:
        only_s = sorted(set(s or []) - set(p or []))
        only_p = sorted(set(p or []) - set(s or []))
        print(f"    {k}: source only {only_s or '-'}, public only {only_p or '-'}, "
              f"lengths {len(s or [])} vs {len(p or [])}")
    if len(bad) > 6:
        print(f"    ... {len(bad)-6} more")

    print("\ndirectories")
    needed = sorted({i for k, v in p_sp.items() if k.startswith("cohort/") for i in v}
                    | {i for k, v in p_sp.items() if k.endswith("/val") for i in v})
    absent = [i for i in needed if not (cfg.canon / i).is_dir()]
    print(f"  {len(needed)} identifiers reachable from the public manifest, "
          f"{len(absent)} without a directory")
    if absent:
        print(f"    missing: {absent[:12]}{' ...' if len(absent) > 12 else ''}")

    print("\n" + "=" * 62)
    if date_ok and not bad and not absent:
        print("EQUIVALENCE PASSED - the deposited manifest yields identical splits.")
    else:
        print("EQUIVALENCE FAILED - do not deposit this manifest:")
        if not date_ok:
            print("  - a date did not parse strictly, or was coerced away")
        if bad:
            print(f"  - {len(bad)} identifier list(s) differ; fold membership has changed")
        if absent:
            print(f"  - {len(absent)} identifier(s) have no directory on disk")


if __name__ == "__main__":
    main()
