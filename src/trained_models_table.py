#!/usr/bin/env python3
r"""
trained_models_table.py - every trained model in cfg.runs: target, seed, the sections it trained on and those
it was scored on as unseen, its two hashes, and whether a spheroid (the manifest's spheroid_group) sits on both
sides. A cross-validation model is scored on the hMSC sections of its held-out imaging day, an all-30 model on
the MC3T3-E1 and ATDC5 sections, a model of the mixed training sets (MX0 to MX4) on its test cell type and the
hMSC sections it removed, checked against its per-section table.
Folders under any superseded* folder are listed as superseded; paper_family marks a model family of the paper.
Run:  python src/trained_models_table.py    # writes trained_models.csv
"""

import json
import re

import pandas as pd

from dataset import manifest, build_loo_splits, cohort_records, load_config, seed_suffix

ARM_TEST = {"A0": ("mc3t3", "atdc5"), "A1": ("mc3t3",), "A2": ("atdc5",), "A3": ("mc3t3",),
            "A4": ("atdc5",)}
FAMILIES = [   # (pattern on the folder name, family, a model family of the paper, how it was scored)
    (r"^hmsc_(actin|nuclei)_ladder_(\d{4}-\d\d-\d\d)_(\w+)_seed(\d+)$", "date-held-out input series", True, "date"),
    (r"^hmsc_(actin|nuclei)_final_all_seed(\d+)$", "all 30, full input", True, "transfer"),
    (r"^hmsc_(actin|nuclei)_geom_all_seed(\d+)$", "all 30, outline only", True, "transfer"),
    (r"^dilated_d(\d+)_c32_(actin|nuclei)_(\d{4}-\d\d-\d\d)_(r\d)_seed(\d+)$", "compact network, date-held-out", True, "date"),
    (r"^dilated_d(\d+)_c32_(actin|nuclei)_all30_(r\d)_seed(\d+)$", "compact network, all 30", True, "transfer"),
    (r"^mixed_(A\d)_(actin|nuclei)_seed(\d+)$", "mixed arm", True, "mixed"),
    (r"^one_per_spheroid_(actin|nuclei)_seed(\d+)$", "one section per spheroid", True, "transfer"),
    (r"^(?:hmsc_actin|silhouette|nuclei)_holdout(\d{4}-\d\d-\d\d)(?:_seed\d+)?_\d{8}-\d{6}$", "earlier cross-date run", False, "val_ids"),
    (r"^unext2_.*", "second architecture", False, "none"),
]


def scored(cfg, kind, name, meta, role, groups_of_date, transfer):
    """(sections scored as unseen, sections scored that the model trained on)."""
    if kind == "date":
        date = re.search(r"\d{4}-\d\d-\d\d", name).group(0)
        return groups_of_date[(date, role)], []
    if kind == "transfer":
        return transfer[role], []
    if kind == "val_ids":
        return list(meta.get("val_ids", [])), []
    if kind == "mixed":
        arm = re.match(r"mixed_(A\d)_", name).group(1)
        pool = [r["id"] for r in cohort_records(cfg, "hmsc", role)]
        trained = set(meta["train_ids"])
        test = [r["id"] for ck in ARM_TEST[arm] for r in cohort_records(cfg, ck, role)]
        return test + [i for i in pool if i not in trained], [i for i in pool if i in trained]
    return [], []


def main():
    cfg = load_config()
    m = manifest(cfg.manifest)
    group = {str(i).strip(): str(g).strip() for i, g in zip(m.spheroid_id, m.spheroid_group)
             if isinstance(g, str) and g.strip()}
    groups_of_date, transfer = {}, {}
    for role in ("actin", "nuclei"):
        for date in sorted({r["date"] for r in cohort_records(cfg, "hmsc", role)}):
            _, va = build_loo_splits(cfg.manifest, cell_type="hMSC", holdout_date=date, target_role=role)
            groups_of_date[(date, role)] = [r["id"] for r in va]
        transfer[role] = [r["id"] for ck in ("mc3t3", "atdc5") for r in cohort_records(cfg, ck, role)]
    folders = [(d, "current") for d in sorted(cfg.runs.iterdir()) if d.is_dir() and not d.name.startswith("superseded")]
    folders += [(d, "superseded") for s in sorted(cfg.runs.glob("superseded*")) if s.is_dir()
                for d in sorted(s.iterdir()) if d.is_dir()]
    rows = []
    for d, status in folders:
        fam = next((f for f in FAMILIES if re.match(f[0], d.name)), None)
        assert fam is not None, f"unrecognised run folder: {d.name}"
        _, family, listed, kind = fam
        mpath = d / "run_metadata.json"
        meta = json.loads(mpath.read_text()) if mpath.exists() else {}
        role = "nuclei" if "nuclei" in d.name else "actin"
        seed = meta.get("seed", meta.get("hyperparams", {}).get("seed"))
        train = list(meta.get("train_ids", []))
        unseen, seen = scored(cfg, kind, d.name, meta, role, groups_of_date, transfer)
        if kind == "mixed" and status == "current":
            tab = pd.read_csv(cfg.outputs / f"mixed_{d.name.split('_')[1]}_{role}_per_spheroid{seed_suffix(seed)}.csv")
            assert sorted(tab[tab.group != "train_hmsc"].id) == sorted(unseen), d.name
            assert sorted(tab[tab.group == "train_hmsc"].id) == sorted(seen), d.name
        both = sorted({group.get(i, i) for i in train} & {group.get(i, i) for i in unseen})
        rows.append({"model": d.name, "family": family, "paper_family": listed, "status": status,
                     "target": role, "seed": seed, "n_train": len(train), "train_ids": ";".join(train),
                     "n_scored_unseen": len(unseen), "scored_unseen_ids": ";".join(unseen),
                     "scored_seen_ids": ";".join(seen), "init_hash": meta.get("init_hash", ""),
                     "rng_start_hash": meta.get("rng_start_hash", ""),
                     "spheroid_on_both_sides": bool(both) if train and unseen else "",
                     "shared_spheroid_groups": ";".join(both)})
    t = pd.DataFrame(rows)
    t["seed"] = t["seed"].astype("Int64")   # one earlier cross-validation folder has no `seed`; keep the rest integers
    t.to_csv(cfg.outputs / "trained_models.csv", index=False)
    print(f"TRAINED MODELS  {len(t)} folders, {int(t.paper_family.sum())} of a model family of the paper")
    for (fam, st), g in t.groupby(["family", "status"], sort=False):
        b = g.spheroid_on_both_sides
        print(f"  {fam:34} {st:10} {len(g):4}  spheroid on both sides: {int((b == True).sum())}"
              f"{'  ' + str(sorted(set(g.shared_spheroid_groups) - {''})) if (b == True).any() else ''}")
    print("  output: trained_models.csv")


if __name__ == "__main__":
    main()
