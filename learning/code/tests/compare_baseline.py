"""Check that two baseline folders hold exactly the same numbers.

    python tests/compare_baseline.py tests/baseline <new folder>

Values must match bit for bit (NaN equals NaN); key order does not matter.
Exits with status 1 and lists the differences otherwise.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np


def diff_json(a, b, where, out):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{where}/{k}: only in {'new' if k not in a else 'baseline'}")
            else:
                diff_json(a[k], b[k], f"{where}/{k}", out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{where}: length {len(a)} vs {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            diff_json(x, y, f"{where}/{i}", out)
    elif isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        pass
    elif a != b:
        out.append(f"{where}: {a!r} vs {b!r}")


def diff_npz(a, b, where, out):
    for k in sorted(set(a.files) | set(b.files)):
        if k not in a.files or k not in b.files:
            out.append(f"{where}/{k}: only in {'new' if k not in a.files else 'baseline'}")
        elif a[k].shape != b[k].shape or a[k].dtype != b[k].dtype:
            out.append(f"{where}/{k}: {a[k].dtype}{a[k].shape} vs {b[k].dtype}{b[k].shape}")
        elif not np.array_equal(a[k], b[k], equal_nan=a[k].dtype.kind == "f"):
            n = int((a[k] != b[k]).sum())
            out.append(f"{where}/{k}: {n} values differ")


def main(baseline, new):
    baseline, new = Path(baseline), Path(new)
    out = []
    for f in sorted(p.name for p in baseline.iterdir()):
        if f == "meta.json":
            continue
        if not (new / f).exists():
            out.append(f"{f}: missing in {new}")
        elif f.endswith(".json"):
            diff_json(json.loads((baseline / f).read_text()), json.loads((new / f).read_text()), f, out)
        elif f.endswith(".npz"):
            diff_npz(np.load(baseline / f), np.load(new / f), f, out)
    print("\n".join(out) if out else "identical")
    return 1 if out else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
