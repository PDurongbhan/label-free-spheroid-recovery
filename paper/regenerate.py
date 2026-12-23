#!/usr/bin/env python3
r"""
regenerate.py - the paper's scored tables, the numbers its text quotes, and 18 of its 21 tables, rebuilt
from the images, the trained models, and four record tables. Nothing is trained.

Each step is a script of this repository run in its own interpreter, in a fixed order. The folder that
config.yaml names as outputs_dir must be empty when the run starts, or hold only the record tables. The
run stops at the first step that fails or leaves a table unwritten, and each step's output is kept under
regenerate_logs/. With --reference the record tables are copied from that folder, and every table the
run wrote is compared with the file of the same name there.

Run:  python paper/regenerate.py --reference /path/to/reference/tables
      python paper/regenerate.py --list          the steps, without running them
      python paper/regenerate.py --from 63       go on from step 63 after a stop
"""

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "src"))
from dataset import load_config  # noqa: E402

ROLES, COHORTS, SEEDS = ("actin", "nuclei"), ("mc3t3", "atdc5"), range(10)
RECORDS = ("export_records.csv", "nuclei_crossdate_fold_summary.csv",
           "actin_ladder_crossdate_per_spheroid.csv", "nuclei_ladder_crossdate_per_spheroid.csv")
LOGS, REPORT, WRITTEN = "regenerate_logs", "regenerate_report.csv", "written.tsv"
NO_TRAINING = "SPHEROID_NO_TRAINING"      # ladder_train_common.train_rung stops while this is set
TABLE = (".csv", ".json", ".md", ".txt")
CHOICE = "one_per_spheroid_choice.csv"
LEAVE_OUT = f"<the sections {CHOICE} marks as not kept>"
PAPER = {"mt2_arms": ["MT-2_arms_and_configurations"],
         "st_cohort_summary": ["ST_cohort_summary", "ST_cohort_summary_note.md"],
         "st_ladder_and_seed_tables": ["ST_admissibility", "ST_seed_table", "ST_metric_family_transitions",
                                       "ST_receptive_field_decomposition"],
         "st_source_composition": ["ST_source_composition", "ST_source_composition_note.md"],
         "st_definitions_from_code": ["ST_ridge_feature_bank", "ST_dilation_schedules", "ST_severity_mapping"],
         "st_corruption_and_characterisation": ["ST_corruption_definitions_and_grids",
                                                "ST_characterisation_values"],
         "st_mask_region_parameters": ["ST_mask_and_region_parameters"],
         "st_derived_constants": ["ST_derived_constants"],
         "st_input_series_algebra": ["ST_input_series_algebra"],
         "st_same_spheroid": ["ST_sections_per_spheroid", "ST_one_section_per_spheroid",
                              "ST_count_by_spheroid"]}


def sfx(seed):
    return "" if seed == 0 else f"_seed{seed}"


def per(stem, seed=0, cohorts=COHORTS):
    return [f"{stem}_{c}_{r}_per_spheroid{sfx(seed)}.csv" for c in cohorts for r in ROLES]


def steps():
    """Every step in order: its stage, its script, its arguments, and the tables it must write."""
    plan = []

    def add(stage, script, args=(), tables=()):
        plan.append({"stage": stage, "script": script, "args": [str(a) for a in args], "tables": list(tables)})

    a = "from the images alone"
    add(a, "src/nuclei_audit.py", tables=["nuclei_audit_2020-06-23.json"])
    add(a, "src/nuclei_ladder.py", tables=["nuclei_ladder_stageA_2020-06-23.json"])
    add(a, "src/mask_check.py", tables=["mask_check.csv"])
    add(a, "src/band_support.py", tables=["band_support_per_spheroid.csv", "band_support_summary.json",
                                          "band_support_profiles_per_spheroid.csv"])
    add(a, "src/gactin_control.py", tables=["gactin_control_per_spheroid.csv", "gactin_control_summary.json"])
    add(a, "src/offset_check.py", tables=["offset_check_summary.json"])
    add(a, "src/diagnostic_validation.py", tables=["diagnostic_validation_per_spheroid.csv",
                                                   "diagnostic_validation_summary.json"])
    add(a, "src/ridge_baseline.py", tables=[f"ridge_ladder_{r}_per_spheroid.csv" for r in ROLES]
        + per("ridge_transfer") + per("ridge_transfer_foldsrc")
        + ["ridge_ladder_transitions.csv", "ridge_summary.json"])

    b = "the hMSC models with each imaging day held out"
    for kind, more in (("endpoint_crossdate", ("fold_summary.csv", "summary.json")),
                       ("ladder_base", ("summary.json",)), ("ladder_refit", ("summary.json",))):
        for r in ROLES:
            add(b, f"src/{r}_{kind}.py", ["--seed", 0],
                [f"{r}_{kind}_per_spheroid.csv"] + [f"{r}_{kind}_{m}" for m in more])

    c = "the models trained on all hMSC sections"
    for s in SEEDS:
        add(c, "src/transfer_geometry_floor.py", ["--seed", s],
            per("transfer_floor", s) + [f"transfer_floor_summary{sfx(s)}.json"])
    for s in SEEDS:
        add(c, "src/transfer_metric_calibration.py", ["--seed", s],
            per("transfer_metcal", s) + [f"transfer_metcal_summary{sfx(s)}.json"])
    add(c, "src/band_residual.py", ["--seed", 0],
        ["band_residual_per_spheroid.csv", "band_residual_summary.json"])
    for s in SEEDS[1:]:
        add(c, "src/band_residual.py", ["--seed", s, "--groups", "transfer"],
            [f"band_residual_transfer_per_spheroid{sfx(s)}.csv", f"band_residual_summary{sfx(s)}.json"])
    add(c, "src/source_prior_baseline.py", ["--seed", 0],
        per("source_prior", 0, ("hmsc",) + COHORTS) + ["source_prior_summary.json"])
    add(c, "src/source_prior_median.py", ["--seed", 0],
        per("source_prior_stat", 0, ("hmsc",) + COHORTS) + ["source_prior_stat_summary.json"])
    add(c, "src/transfer_fold_source.py", ["--seed", 0], per("transfer_foldsrc") + ["transfer_foldsrc_summary.json"])

    d = "the compact networks of the receptive-field series"
    add(d, "src/dilated_arm.py", ["--seed", 0], [f"dilated_ladder_{r}_per_spheroid.csv" for r in ROLES]
        + per("dilated_transfer") + ["dilated_summary.json"])
    for s in SEEDS[1:]:
        add(d, "src/dilated_arm.py", ["--seed", s, "--no-folds"],
            per("dilated_transfer", s) + [f"dilated_summary{sfx(s)}.json"])
    for r in ROLES:
        add(d, "src/gridding_check.py", ["--role", r, "--seed", 0], [f"gridding_spectra_{r}_per_spheroid.csv"])

    e = "the mixed-training arms"
    for s in SEEDS:
        add(e, "src/mixed_lineage.py", ["--seed", s],
            [f"mixed_A{k}_{r}_per_spheroid{sfx(s)}.csv" for k in range(5) for r in ROLES]
            + [f"mixed_summary{sfx(s)}.json"])

    f = "one section per spheroid"
    add(f, "src/methods_counts.py", tables=["methods_counts.json", CHOICE])
    for s in SEEDS:
        add(f, "src/one_per_spheroid_fit.py", ["--leave-out", LEAVE_OUT, "--seed", s],
            per("one_per_spheroid", s) + [f"one_per_spheroid_summary{sfx(s)}.json"])

    g = "numbers computed from the tables"
    add(g, "src/trained_models_table.py", tables=["trained_models.csv"])
    add(g, "src/derived_tables.py", tables=["severity_mapping.csv", "dilated_decomposition.csv",
                                            "derived_tables_summary.json"])
    add(g, "src/metric_family_read.py", tables=["metric_family_transitions.csv"])
    add(g, "src/one_per_spheroid_compare.py", tables=["one_per_spheroid_compare.csv",
                                                      "one_per_spheroid_compare_per_section.csv"])
    add(g, "src/one_per_spheroid_recount.py", tables=["one_per_spheroid_recount.csv"])
    add(g, "src/prose_numbers.py", tables=["prose_numbers.json"])

    for name, files in PAPER.items():
        add("the tables of the paper", f"paper/{name}.py",
            tables=[f"tables/{t if t.endswith('.md') else t + '.csv'}" for t in files])
    for name in ("text_checks", "numbers_check"):
        add("the text against the tables", f"paper/{name}.py")
    return plan


def label(step):
    return " ".join([step["script"], *step["args"]])


def log_name(i, step):
    words = [a.lstrip("-") for a in step["args"] if a != LEAVE_OUT and a != "--leave-out"]
    return f"{i:03d}_{'_'.join([Path(step['script']).stem, *words])}.log"


def duration(seconds):
    m = int(seconds // 60)
    return f"{seconds:.0f} s" if m == 0 else (f"{m} min" if m < 60 else f"{m // 60} h {m % 60:02d} min")


def snapshot(out):
    """Size and modification time of every file under the results folder, the logs and the report apart."""
    seen = {}
    for p in out.rglob("*"):
        rel = p.relative_to(out).as_posix()
        if p.is_file() and rel != REPORT and not rel.startswith(LOGS + "/"):
            st = p.stat()
            seen[rel] = (st.st_mtime_ns, st.st_size)
    return seen


def lf(path):
    return path.read_bytes().replace(b"\r\n", b"\n")


def compare(mine, ref):
    """('identical' | 'differs' | 'no copy', where it differs), with CRLF read as LF on both sides."""
    if not ref.is_file():
        return "no copy", ""
    x, y = lf(mine), lf(ref)
    if x == y:
        return "identical", ""
    if mine.suffix == ".json":
        try:
            p, q = json.loads(x), json.loads(y)
        except ValueError:
            p = q = None
        if isinstance(p, dict) and isinstance(q, dict):
            keys = [k for k in dict.fromkeys([*p, *q]) if p.get(k, KeyError) != q.get(k, KeyError)]
            return "differs", "in " + ", ".join(f'"{k}"' for k in keys)
    lx, ly = x.splitlines(), y.splitlines()
    rows = [n for n, (u, v) in enumerate(zip(lx, ly), 1) if u != v]
    first = rows[0] if rows else min(len(lx), len(ly)) + 1
    count = len(rows) + abs(len(lx) - len(ly))
    return "differs", f"in {count} of {max(len(lx), len(ly))} lines, the first at line {first}"


def leave_out(out):
    with open(out / CHOICE, newline="", encoding="utf-8") as f:
        ids = [r["id"] for r in csv.DictReader(f) if r["kept"].strip().lower() == "false"]
    if not ids:
        raise SystemExit(f"regenerate: {CHOICE} marks no section as not kept")
    return ids


def preflight(cfg, out, reference):
    """Stop before the first step unless the results folder, the record tables, and the data are in place."""
    if cfg.seed != 0:
        raise SystemExit(f"regenerate: config.yaml sets seed {cfg.seed}. The unsuffixed tables are those of "
                         "seed 0, so the run needs seed: 0.")
    for what, folder, key in (("image", cfg.canon, "processed_dir"), ("model", cfg.runs, "runs_dir")):
        if not folder.is_dir():
            raise SystemExit(f"regenerate: the {what} folder does not exist: {folder}\n"
                             f"  set {key} in config.yaml")
    if reference is not None:
        missing = [r for r in RECORDS if not (reference / r).is_file()]
        if missing or reference.resolve() == out.resolve():
            raise SystemExit(f"regenerate: --reference must be another folder that holds the record tables; "
                             f"{reference} lacks {missing or 'nothing, but it is the results folder itself'}")
    out.mkdir(parents=True, exist_ok=True)
    other = sorted(p.name for p in out.iterdir() if p.name not in RECORDS and p.name != LOGS)
    if other:
        raise SystemExit(f"regenerate: the results folder is not empty: {out}\n"
                         f"  it holds {len(other)} entries besides the record tables, for example "
                         f"{', '.join(other[:3])}\n  set outputs_dir in config.yaml to a new, empty folder; "
                         "the run writes only there")
    copied = [r for r in RECORDS if reference is not None and not (out / r).exists()]
    for r in copied:
        shutil.copyfile(reference / r, out / r)
    missing = [r for r in RECORDS if not (out / r).is_file()]
    if missing:
        raise SystemExit(f"regenerate: the results folder lacks the record tables {missing}\n"
                         "  copy them there, or name the folder that holds them with --reference")
    return len(copied)


def run(plan, first, out, resume):
    """Run steps first to last. Returns the seconds taken, or stops the program at the step that fails."""
    logs = out / LOGS
    logs.mkdir(exist_ok=True)
    if first == 1:
        (logs / WRITTEN).write_text("")
    env = dict(os.environ, PYTHONIOENCODING="utf-8", **{NO_TRAINING: "1"})
    start = time.monotonic()
    for i, step in enumerate(plan, 1):
        if i < first:
            continue
        args = [x for a in step["args"] for x in (leave_out(out) if a == LEAVE_OUT else [a])]
        print(f"[{i}/{len(plan)}] {' '.join([step['script'], *args]):50}", end="", flush=True)
        before, t0, log = snapshot(out), time.monotonic(), logs / log_name(i, step)
        with open(log, "wb") as f:
            rc = subprocess.run([sys.executable, "-u", "-B", str(REPO / step["script"]), *args],
                                cwd=REPO, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
        took, after = time.monotonic() - t0, snapshot(out)
        wrote = sorted(k for k, v in after.items() if before.get(k) != v)
        unwritten = [t for t in step["tables"] if t not in wrote]
        tail = [l for l in log.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
        if rc != 0 or unwritten:
            why = f"exit {rc}" if rc != 0 else f"it did not write {', '.join(unwritten)}"
            print(f"FAILED after {duration(took)} ({why})\n\nregenerate: stopped at step {i} of {len(plan)}. "
                  + (f"Steps 1 to {i - 1} are done, and n" if i > 1 else "N") + f"othing after step {i} was run.\n"
                  f"  its last lines (all of its output is in {log}):")
            print("\n".join("      " + l for l in tail[-12:]))
            print(f"  to go on from this step:   python paper/regenerate.py --from {i}{resume}")
            sys.exit(rc if rc > 0 else 1)
        with open(logs / WRITTEN, "a", encoding="utf-8") as f:
            f.writelines(f"{i}\t{k}\n" for k in wrote)
        check = step["script"].startswith("paper/") and not step["tables"]
        files = f"{len(wrote)} file" + "s" * (len(wrote) != 1)
        print(f"{duration(took):>7}   {tail[-1].strip() if check and tail else files}")
    return time.monotonic() - start


def report(plan, out, reference):
    """Write one line per file the run wrote, and return the lines of the tables."""
    last = {}
    for line in (out / LOGS / WRITTEN).read_text(encoding="utf-8").splitlines():
        i, rel = line.split("\t", 1)
        last[rel] = int(i)
    rows = []
    for rel, i in sorted(last.items(), key=lambda kv: (kv[1], kv[0])):
        p = out / rel
        if not p.is_file():
            continue
        table = p.suffix in TABLE
        verdict, where = ("", "") if reference is None else (compare(p, reference / rel) if table
                                                             else ("not compared", ""))
        rows.append({"file": rel, "step": i, "script": plan[i - 1]["script"], "bytes": p.stat().st_size,
                     "sha256": hashlib.sha256(lf(p) if table else p.read_bytes()).hexdigest(),
                     "table": "yes" if table else "no", "reference": verdict, "detail": where})
    with open(out / REPORT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return [r for r in rows if r["table"] == "yes"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", type=Path, default=None, help="folder of tables to compare with")
    ap.add_argument("--from", dest="first", type=int, default=1, help="go on from this step")
    ap.add_argument("--list", action="store_true", help="print the steps and stop")
    args = ap.parse_args()
    sys.stdout.reconfigure(errors="replace")
    plan = steps()
    if args.list:
        print(f"regenerate: {len(plan)} steps")
        for i, step in enumerate(plan, 1):
            if i == 1 or step["stage"] != plan[i - 2]["stage"]:
                print(f"\n  {step['stage']}")
            print(f"  {i:4d}  {label(step)}")
        return
    if not 1 <= args.first <= len(plan):
        raise SystemExit(f"regenerate: --from takes a step from 1 to {len(plan)}")
    cfg = load_config()
    out = cfg.outputs
    copied = 0
    if args.first == 1:
        copied = preflight(cfg, out, args.reference)
    elif not (out / LOGS / WRITTEN).is_file():
        raise SystemExit(f"regenerate: --from {args.first} goes on from an earlier run, and {out} holds none")
    took = run(plan, args.first, out, f" --reference {args.reference}" if args.reference else "")
    tables = report(plan, out, args.reference)

    n = len(plan)
    scored = sum("/" not in r["file"] for r in tables)
    done = f"all {n} steps ran" if args.first == 1 else f"steps {args.first} to {n} ran"
    print(f"\nregenerate: {done} in {duration(took)}, and no model was trained.")
    print(f"  results folder   {out}   ({scored} scored tables, {len(tables) - scored} tables of the paper, "
          "and the diagnostic images)")
    print(f"  record tables    {len(RECORDS)}" + (", copied from the reference" if copied == len(RECORDS) else ""))
    for k, name in enumerate(("text_checks", "numbers_check")):
        i = next(j for j, s in enumerate(plan, 1) if s["script"] == f"paper/{name}.py")
        log = (out / LOGS / log_name(i, plan[i - 1])).read_text(encoding="utf-8", errors="replace")
        print(f"  {'the text' if k == 0 else '':16} {([l.strip() for l in log.splitlines() if l.strip()] or [''])[-1]}")
    if args.reference is None:
        print("  not compared     no --reference folder was given")
    else:
        print(f"  the {len(tables)} tables against {args.reference}")
        for verdict, word in (("identical", "identical"), ("differs", "differ:"),
                              ("no copy", "have no copy there:")):
            hit = [r for r in tables if r["reference"] == verdict]
            if hit or verdict == "identical":
                print(f"  {'':16} {len(hit):3d} {word}")
            for r in hit if verdict != "identical" else []:
                print(f"  {'':16}     {r['file']:40}{r['detail']}")
    print(f"  every file       {out / REPORT}")


if __name__ == "__main__":
    main()
