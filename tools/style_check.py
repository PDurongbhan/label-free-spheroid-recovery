#!/usr/bin/env python3
r"""
style_check.py - measures the comment standard so it is enforced by a rule rather than by judgement.

The standard: comment only where a wrong assumption silently corrupts output. Module docstring covering
what the module does, how to run it, and any such trap. Function docstrings one line or none. Reasoning,
rejected alternatives and project history belong in the commit message, not the source.

Reports the prose fraction and flags the patterns that indicate drift. A flag is a prompt to look, not a
verdict: a docstring may legitimately exceed the budget, and a number may legitimately be a parameter
rather than a stale count.

Run:  python tools/style_check.py src/*.py
      python tools/style_check.py src/dataset.py --verbose
"""

import argparse
import ast
import re
import sys
from pathlib import Path

PROSE_MAX = 0.12          # fraction of lines that are comment or docstring
MODULE_DOC_MAX = 14       # lines
FUNC_DOC_MAX = 4          # lines

PATTERNS = [
    ("first or second person", re.compile(r"\b(we|our|ours|you|your|yours|I|my)\b", re.I)),
    ("absolute path", re.compile(r"[A-Z]:\\|/mnt/|/home/|/Users/")),
    ("rhetorical framing", re.compile(
        r"\b(note that|importantly|crucially|of course|obviously|simply|just remember|"
        r"the point is|worth noting|deliberately|on purpose|by design)\b", re.I)),
    ("hedge or judgement", re.compile(
        r"\b(probably|arguably|unfortunately|sadly|nicely|cleverly|elegant|ugly|hack)\b", re.I)),
    ("project history", re.compile(
        r"\b(previously|originally|used to|we tried|turned out|it emerged|earlier version|"
        r"Run \d+|part \d+|snapshot)\b", re.I)),
    ("possible stale count", re.compile(r"\b\d{2,}\s+(specimens?|files?|spheroids?|images?|rows?)\b", re.I)),
]


def prose_lines(src):
    """The comment and docstring line numbers, and each docstring's length and first line by name."""
    lines = src.split("\n")
    marked = set()
    for i, l in enumerate(lines, 1):
        if l.strip().startswith("#"):
            marked.add(i)
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return marked, {}
    docs = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            d = ast.get_docstring(node, clean=False)
            if d is None:
                continue
            body = node.body[0]
            lo, hi = body.lineno, getattr(body, "end_lineno", body.lineno)
            marked.update(range(lo, hi + 1))
            name = "<module>" if isinstance(node, ast.Module) else node.name
            docs[name] = (hi - lo + 1, lo)
    return marked, docs


def check(path, verbose=False):
    src = Path(path).read_text(encoding="utf-8")
    lines = src.split("\n")
    marked, docs = prose_lines(src)
    total = sum(1 for l in lines if l.strip())
    frac = len(marked) / max(total, 1)

    flags = []
    for i, l in enumerate(lines, 1):
        if i not in marked:
            continue
        for label, pat in PATTERNS:
            m = pat.search(l)
            if m:
                flags.append((i, label, m.group(0), l.strip()[:70]))

    over = []
    for name, (n, lo) in docs.items():
        cap = MODULE_DOC_MAX if name == "<module>" else FUNC_DOC_MAX
        if n > cap:
            over.append((name, n, cap, lo))

    status = "OK  " if (frac <= PROSE_MAX and not flags and not over) else "LOOK"
    print(f"  {status} {Path(path).name:28} {len(marked):4}/{total:4} lines prose "
          f"({frac:5.1%})" + (f"  {len(flags)} flag(s)" if flags else "")
          + (f"  {len(over)} long docstring(s)" if over else ""))
    if verbose or flags or over:
        for name, n, cap, lo in over:
            print(f"        line {lo:4}  docstring '{name}' is {n} lines, budget {cap}")
        for i, label, hit, text in flags[:12 if not verbose else 999]:
            print(f"        line {i:4}  {label}: {hit!r}")
            print(f"                  {text}")
        if len(flags) > 12 and not verbose:
            print(f"        ... {len(flags)-12} more, use --verbose")
    return frac, len(flags), len(over)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()

    files = [p for arg in a.paths for p in sorted(Path().glob(arg))] or [Path(p) for p in a.paths]
    print(f"STYLE CHECK  prose budget {PROSE_MAX:.0%}, module docstring {MODULE_DOC_MAX} lines, "
          f"function {FUNC_DOC_MAX}\n")
    tot_pl = tot_l = worst = 0
    nflag = nover = 0
    for p in files:
        if not p.exists() or p.suffix != ".py":
            continue
        f, nf, no = check(p, a.verbose)
        src = p.read_text(encoding="utf-8")
        m, _ = prose_lines(src)
        tot_pl += len(m); tot_l += sum(1 for l in src.split("\n") if l.strip())
        worst = max(worst, f); nflag += nf; nover += no
    print(f"\n  {len(files)} file(s): {tot_pl}/{tot_l} lines prose ({tot_pl/max(tot_l,1):5.1%} overall, "
          f"worst file {worst:.1%}), {nflag} flag(s), {nover} long docstring(s)")
    print("  a flag is a prompt to look, not a verdict")


if __name__ == "__main__":
    main()
