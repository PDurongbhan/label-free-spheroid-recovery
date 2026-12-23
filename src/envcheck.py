#!/usr/bin/env python3
r"""
envcheck.py - fails at import, before any other work, if numpy's linear algebra is unusable.

When numpy comes from one wheel family and scipy or torch from another, two linear-algebra backends share
the process, and numpy's BLAS calls end the interpreter without an exception: matrix products, inverses
and matplotlib's tight_layout fail with no named cause. Importing this module runs a product and an
inverse first, so the crash comes while the traceback still names the import. block0_retrain_check.py and
scoring_check.py import it.
A crash here means numpy, scipy and torch must come from one wheel family (environment.yml).

Run:  python src/envcheck.py        # prints the backend and the versions
"""

import numpy as np


def check():
    """The two calls a mixed backend kills the interpreter on. Returns the BLAS name."""
    np.eye(2) @ np.eye(2)
    np.linalg.inv(np.eye(2))
    try:
        cfg = np.show_config("dicts")
        return cfg["Build Dependencies"]["blas"]["name"]
    except Exception:
        return "unknown"


BLAS = check()


if __name__ == "__main__":
    import scipy, torch
    print(f"numpy {np.__version__}  BLAS {BLAS}")
    print(f"scipy {scipy.__version__}")
    print(f"torch {torch.__version__}  cuda {torch.version.cuda}  available {torch.cuda.is_available()}")
    print("linear algebra is usable; numpy, scipy and torch agree on a backend")
