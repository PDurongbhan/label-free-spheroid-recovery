#!/usr/bin/env python3
r"""
make_public_manifest.py - builds the deposited manifest from the working one.

Keeps the rows of the standard pool (usable, x60, no condition, not a crop split, qc_pass not "no"), which
include the sections config.yaml excludes, so that its exclusions name rows that exist, and the columns of
KEEP. qc_pass is copied as recorded, since the reference per-section tables carry it. experiment_date is
written as year-month-day text; a date that does not parse, or a missing column, stops the run.
frame_notes holds only the notes of FRAME_NOTES. The fourth channel of most sections held an immunostained
marker from a separate experiment, which is not used here and is not deposited, so marker_name and
marker_channel are kept only where the marker is G-actin and are blank elsewhere.
Writes manifest/spheroid_data_catalogue_public.xlsx by default (--out), one title row above the header.
Run:  python tools/make_public_manifest.py --source <working manifest> --out <public manifest>
"""

import argparse
from pathlib import Path

import pandas as pd

MARKER_DEPOSITED = "G-actin"

KEEP = ["spheroid_id", "cell_type", "usable", "experiment_date", "condition", "magnification",
        "actin_channel", "nuclei_channel", "marker_name", "marker_channel", "qc_pass",
        "is_crop_split", "frame_notes",
        "spheroid_group", "spheroid_group_basis", "scan_mode", "objective", "numerical_aperture",
        "zoom", "native_frame_px", "field_of_view_um", "um_per_px_native", "um_per_px_512",
        "bit_depth"]

FRAME_NOTES = {
    "AT015": "Fluorescence present outside the spheroid; excluded by the mask and by the "
             "evaluation region, so it does not enter any score. Edited before analysis "
             "(Adobe Photoshop): an out-of-focus object was removed from the brightfield "
             "background, outside the mask.",
    "AT016": "Edited before analysis (Adobe Photoshop): an out-of-focus object was removed "
             "from the brightfield background. The edit also changes some pixels of the "
             "spheroid.",
    "AT018": "Fluorescence present outside the spheroid; excluded by the mask and by the "
             "evaluation region, so it does not enter any score.",
    "HM009": "An artefact outside the spheroid in the 546 channel only, absent from the "
             "other channels.",
    "HM010": "An artefact outside the spheroid in the 546 channel only, absent from the "
             "other channels.",
    "MC012": "Edited before analysis (Adobe Photoshop): uneven background illumination in "
             "the brightfield image was evened out. The edit reaches into the spheroid.",
    "MC016": "Edited before analysis (Adobe Photoshop): the scale bar was removed from all "
             "three channels, and an out-of-focus object from the brightfield background, "
             "both outside the mask.",
    "MC017": "Edited before analysis (Adobe Photoshop): the scale bar was removed from all "
             "three channels, and an out-of-focus object from the brightfield background, "
             "both outside the mask.",
    "MC018": "Part of a neighbouring spheroid in the frame.",
    "MC019": "Edited before analysis (Adobe Photoshop): uneven background illumination in "
             "the brightfield image was evened out. The change inside the mask is slight.",
    "MC030": "Edited before analysis (Adobe Photoshop): the scale bar was removed from all "
             "three channels. In the fluorescence images the edited area just touches the "
             "mask.",
    "MC034": "Edited before analysis (Adobe Photoshop): the scale bar was removed from all "
             "three channels. In the fluorescence images the edited area overlaps the lower "
             "edge of the mask.",
    "MC035": "Edited before analysis (Adobe Photoshop): the scale bar was removed from all "
             "three channels, outside the evaluation region.",
}


def pool(df):
    s = lambda c: df[c].astype(str).str.strip()
    return df[(s("usable") == "yes") & (s("magnification") == "x60")
              & (s("condition") == "none") & (s("is_crop_split") != "yes")
              & (s("qc_pass") != "no")].copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="the working catalogue; not part of the deposit, so there is no default")
    ap.add_argument("--out", default="manifest/spheroid_data_catalogue_public.xlsx")
    a = ap.parse_args()

    df = pd.read_excel(a.source, sheet_name="manifest", header=1, engine="openpyxl")
    df.columns = [str(c).strip() for c in df.columns]
    p = pool(df)

    p["experiment_date"] = pd.to_datetime(p["experiment_date"], errors="raise").dt.strftime("%Y-%m-%d")
    p["frame_notes"] = p["spheroid_id"].astype(str).str.strip().map(FRAME_NOTES).fillna("")

    deposited = p["marker_name"].astype(str).str.strip() == MARKER_DEPOSITED
    p.loc[~deposited, ["marker_name", "marker_channel"]] = ""

    missing = [c for c in KEEP if c not in p.columns]
    if missing:
        raise SystemExit(f"source manifest lacks: {missing}")
    out = p[KEEP].sort_values("spheroid_id").reset_index(drop=True)

    print(f"PUBLIC MANIFEST  {len(df)} rows in -> {len(out)} out, "
          f"{len(df.columns)} columns -> {len(KEEP)}")
    print(f"  by cell type: {out.cell_type.value_counts().to_dict()}")
    print(f"  dates: {out.experiment_date.min()} to {out.experiment_date.max()}, "
          f"{out.experiment_date.nunique()} distinct, written as ISO text")
    print(f"  frame_notes on {int((out.frame_notes != '').sum())} rows")
    print(f"  marker columns retained on {int((out.marker_name != '').sum())} rows "
          f"({MARKER_DEPOSITED}), blank on {int((out.marker_name == '').sum())}")
    const = [c for c in KEEP if out[c].nunique(dropna=False) == 1]
    print(f"  constant across the deposit: {', '.join(const)}")
    blanks = {c: int(out[c].isna().sum() + (out[c].astype(str).str.strip() == '').sum())
              for c in KEEP}
    print(f"  columns with blanks: "
          f"{ {c: n for c, n in blanks.items() if n} or 'none'}")
    print(f"  dropped columns: {', '.join(c for c in df.columns if c not in KEEP)}")

    dest = Path(a.out); dest.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(dest, engine="openpyxl") as w:
        # src/dataset.py reads the sheet with header=1, so one title row stays above the header
        pd.DataFrame([["Deposited manifest. See README for column meanings."] + [""] * (len(KEEP) - 1)]
                     ).to_excel(w, sheet_name="manifest", index=False, header=False)
        out.to_excel(w, sheet_name="manifest", index=False, startrow=1)
    print(f"  written: {dest}")
    print("  run tools/manifest_equivalence.py next; it must pass before this replaces the working copy")


if __name__ == "__main__":
    main()
