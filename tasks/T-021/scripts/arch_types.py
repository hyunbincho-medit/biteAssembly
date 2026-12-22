"""T-021 E015: arch-shape numbers for the test split (no model, no predictions).

  python tasks/T-021/scripts/arch_types.py desktop/build/t021/e015/arch_test.csv

Per set and jaw, from refine/runs/T-020/points/<set>.npz (8,192 full-surface points, GT
occlusion frame): the occlusal direction is the lower→upper centroid direction; points are
projected onto the plane normal to it and measured along their 2-D principal axes
(2–98 % percentile extents L1 ≥ L2) and by how far both ends of the long axis reach.
"""

import csv
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
POINTS = REPO / "refine/runs/T-020/points"


def shape(p, normal):
    q = p - p.mean(0)
    q = q - np.outer(q @ normal, normal)
    _, _, vt = np.linalg.svd(q, full_matrices=False)
    a, b = q @ vt[0], q @ vt[1]
    lo1, hi1 = np.percentile(a, [2, 98])
    lo2, hi2 = np.percentile(b, [2, 98])
    return hi1 - lo1, hi2 - lo2


def main():
    names = [
        r["set"]
        for r in csv.DictReader((REPO / "bitedata/splits/split_v1.csv").open(encoding="utf-8-sig"))
        if r["split"] == "test"
    ]
    out = []
    for n in names:
        z = np.load(POINTS / f"{n}.npz")
        up, lp = z["upper_full_p"], z["lower_full_p"]
        normal = up.mean(0) - lp.mean(0)
        normal /= np.linalg.norm(normal)
        row = {"set": n}
        for key, p in (("upper", up), ("lower", lp)):
            l1, l2 = shape(p, normal)
            row[f"{key}_L1"], row[f"{key}_L2"] = round(l1, 2), round(l2, 2)
        out.append(row)
    path = Path(sys.argv[1])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(len(out), "sets")


if __name__ == "__main__":
    main()
