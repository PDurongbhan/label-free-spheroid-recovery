#!/usr/bin/env python3
r"""
module_map.py - regenerate docs/module_map.md from the source tree.

The map is derived, never edited by hand: every layer, dependency and label below comes from
parsing src/. Re-run it after any import change and commit the result, so a stale map is a diff
rather than a thing a reader has to notice.

Run:  python tools/module_map.py            # writes docs/module_map.md
      python tools/module_map.py --check    # non-zero exit if docs/module_map.md is stale
"""

import argparse
import ast
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
OUT = ROOT / "docs" / "module_map.md"

STUDY_MARKERS = ("2020-06-", "2020-07-", "hmsc", "mc3t3", "atdc5", "hMSC", "MC3T3", "ATDC5")



def parse():
    mods = {}
    for f in sorted(SRC.glob("*.py")):
        mods[f.stem] = (ast.parse(f.read_text(encoding="utf-8", errors="replace")),
                        f.read_text(encoding="utf-8", errors="replace"))
    return mods


def summary(tree, name):
    """The docstring's first paragraph less its name prefix, cut at the first sentence end past 60 characters."""
    d = (ast.get_docstring(tree) or "").strip()
    if not d:
        return "(no module docstring)"
    para = []
    for line in d.splitlines():
        if not line.strip():
            break
        para.append(line.strip())
    text = " ".join(para)
    for prefix in (f"{name}.py - ", f"{name}.py: ", f"{name} - "):
        if text.startswith(prefix):
            text = text[len(prefix):]
            break
    out = ""
    for part in text.split(". "):
        out = f"{out}. {part}" if out else part
        if len(out) >= 60:
            break
    return out.rstrip(".")


def surface(tree, text):
    """The module's source without main() and the __main__ block."""
    drop = []
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name == "main":
            drop.append((n.lineno, n.end_lineno))
        if isinstance(n, ast.If) and ast.unparse(n.test).replace(" ", "") == "__name__=='__main__'":
            drop.append((n.lineno, n.end_lineno))
    lines = text.splitlines()
    keep = [l for i, l in enumerate(lines, 1) if not any(a <= i <= b for a, b in drop)]
    return chr(10).join(keep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true",
                    help="compare against the committed map instead of writing it")
    a = ap.parse_args()

    mods = parse()
    names = set(mods)

    imports, entry, private_x, dual = {}, {}, defaultdict(list), []
    for m, (tree, text) in mods.items():
        deps = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                deps |= {x.name for x in n.names if x.name in names}
            elif isinstance(n, ast.ImportFrom) and n.module in names:
                deps.add(n.module)
                for x in n.names:
                    if x.name.startswith("_"):
                        private_x[m].append(f"{n.module}.{x.name}")
        imports[m] = deps - {m}
        entry[m] = "__main__" in text

    importers = defaultdict(set)
    for m, ds in imports.items():
        for d in ds:
            importers[d].add(m)

    layer, seen = {}, {}
    def depth(m, stack=()):
        if m in seen:
            return seen[m]
        if m in stack:                          # an import cycle would otherwise recurse without end
            return 0
        d = 0 if not imports[m] else 1 + max(depth(x, stack + (m,)) for x in imports[m])
        seen[m] = d
        return d
    for m in mods:
        layer[m] = depth(m)

    def label(m):
        tree, text = mods[m]
        surf = surface(tree, text)
        # total order: str.lower alone ties hMSC with hmsc and lets set order into the output,
        # which would make the generated file non-reproducible and --check meaningless
        found = sorted({k for k in STUDY_MARKERS if k in surf}, key=lambda k: (k.lower(), k))
        if entry[m] and importers[m]:
            dual.append(m)
        if not entry[m]:
            kind = "library"
        elif "cfg.outputs" in text or "outputs /" in text:
            kind = "entry point"
        else:
            kind = "self-check"
        scope = f"study-specific: {', '.join(found)}" if found else "CORE"
        return kind, scope

    lines = [
        "# Module map",
        "",
        f"Generated from `src/` by `tools/module_map.py`. {len(mods)} modules. Do not edit by hand;",
        "re-run the generator and commit the result.",
        "",
        "**Layer** is the longest chain of project-internal imports beneath a module, so layer 0",
        "imports nothing from this repository and each layer only depends on lower ones.",
        "",
        "**CORE** marks a module whose importable surface - everything except `main()` and the",
        "`__main__` block - names none of this study's specimens, cohorts or dates, and which would",
        "therefore survive being forked for a different dataset. **study-specific** lists the markers",
        "found, so the claim can be checked. A module can hold a study-specific runner over a",
        "shape-agnostic library; the label describes the library.",
        "",
        "The rule is a string match, so it errs in both directions: it flags a module that only",
        "names cell types in its prose, and it misses one bound to this study by a pinned filename.",
        "Read the markers, not the verdict.",
        "",
        "**library** has no `__main__`. **self-check** is runnable but persists nothing.",
        "**entry point** is runnable and writes to the outputs directory.",
        "",
    ]

    for L in sorted(set(layer.values())):
        members = sorted(m for m in mods if layer[m] == L)
        lines += [f"## Layer {L}", ""]
        for m in members:
            kind, scope = label(m)
            tree, _ = mods[m]
            imp = ", ".join(sorted(imports[m])) or "-"
            by = ", ".join(sorted(importers[m])) or "-"
            lines += [f"### `{m}.py`  ({scope}, {kind})",
                      f"{summary(tree, m)}.",
                      "",
                      f"- imports: {imp}",
                      f"- imported by: {by}",
                      ""]

    libs = sorted(m for m in mods if not entry[m])
    def closure(seed):
        seen, stack = set(seed), list(seed)
        while stack:
            for d in imports[stack.pop()] - seen:
                seen.add(d); stack.append(d)
        return sorted(seen)
    fork = closure(libs)

    core = sorted(m for m in mods if label(m)[1] == "CORE")
    arms = sorted(m for m in mods if label(m)[1] != "CORE")
    lines += ["## Forking", "",
              "The library modules (no `__main__`) are the shared surface. Copying them means also",
              "copying everything they import, which is the closure below. This is the concrete answer",
              "to what a follow-up study takes; the CORE label above is the looser reading.",
              "",
              f"- libraries ({len(libs)}): {', '.join(libs)}",
              "",
              f"- closure to copy ({len(fork)}): {', '.join(fork)}",
              "",
              f"- entry points left behind ({len(mods) - len(fork)}): "
              f"{', '.join(sorted(set(mods) - set(fork)))}",
              "",
              "## Summary", "",
              f"- shape-agnostic core ({len(core)}): {', '.join(core)}",
              "",
              f"- study-specific ({len(arms)}): {', '.join(arms)}",
              ""]

    kind_of = {m: label(m)[0] for m in mods}
    inverted = [(m, d) for m in mods for d in sorted(imports[m])
                if kind_of[m] == "library" and kind_of[d] == "entry point"]
    single_use = []
    for m in mods:
        if len(importers[m]) == 1 and not entry[m]:
            single_use.append((m, next(iter(importers[m]))))
    lines += ["## Observations", "",
              "Detected by the generator, not curated. Each is a question to answer, not a defect.",
              ""]
    lines += ["### Libraries importing modules that write results", "",
              "A shared helper depending on a runner means forking the helper drags the runner with it.",
              ""]
    lines += ([f"- `{m}` imports `{d}`, which is an entry point" for m, d in inverted] or ["- none"])
    lines += ["", "### Modules that both write results and are imported as libraries", ""]
    lines += ([f"- `{m}` writes results and is imported by {len(importers[m])} module(s)"
               for m in sorted(set(dual)) if kind_of[m] == "entry point"] or ["- none"])
    lines += ["", "### Private names crossing module boundaries", ""]
    flat = [f"- `{m}` imports {', '.join(sorted(set(v)))}" for m, v in sorted(private_x.items())]
    lines += (flat or ["- none"])
    lines += ["", "### Libraries with a single consumer", ""]
    lines += ([f"- `{m}` is imported only by `{d}`" for m, d in sorted(single_use)] or ["- none"])
    lines += [""]

    text = "\n".join(lines)
    if a.check:
        if not OUT.exists():
            print(f"module map missing: {OUT}"); return 1
        if OUT.read_text(encoding="utf-8") != text:
            print(f"module map is stale: regenerate with python tools/module_map.py"); return 1
        print("module map is current"); return 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}  ({len(mods)} modules, {max(layer.values())+1} layers)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
