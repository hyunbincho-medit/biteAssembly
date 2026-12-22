"""T-021 E015: missing-tooth dips along partial-arch (single side) scans. No model output.

  python tasks/T-021/scripts/tooth_gaps.py desktop/build/t021/e015/arch_test.csv desktop/build/t021/e015/gaps_test.csv

Per jaw (8,192 stored full-surface points, GT frame): height = position towards the other
jaw; the long axis is the 2-D principal axis in the occlusal plane. In 2 mm bins along it,
the crown level is the 95th percentile height. A dip is how far an interior bin lies below
the lower of the highest bins on its two sides (a gap between teeth or an edentulous span).
Reports the deepest dip and the widest run of bins at least 2 mm below both sides.
"""

import csv
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
POINTS = REPO / "refine/runs/T-020/points"


def profile(p, toward):
    c = p.mean(0)
    h = (p - c) @ toward
    q = p - c
    q = q - np.outer(q @ toward, toward)
    _, _, vt = np.linalg.svd(q, full_matrices=False)
    a = q @ vt[0]
    lo, hi = np.percentile(a, [2, 98])
    edges = np.arange(lo, hi + 2, 2.0)
    level = []
    for x0, x1 in zip(edges[:-1], edges[1:]):
        m = (a >= x0) & (a < x1)
        level.append(np.percentile(h[m], 95) if m.sum() >= 20 else np.nan)
    level = np.array(level)
    level = level[np.isfinite(level)]
    dips = np.zeros(len(level))
    for i in range(1, len(level) - 1):
        dips[i] = min(level[:i].max(), level[i + 1 :].max()) - level[i]
    run = best = 0
    for d in dips:
        run = run + 1 if d >= 2.0 else 0
        best = max(best, run)
    return float(dips.max()), 2.0 * best


def main():
    rows = list(csv.DictReader(Path(sys.argv[1]).open(encoding="utf-8-sig")))
    out = []
    for r in rows:
        z = np.load(POINTS / f"{r['set']}.npz")
        up, lp = z["upper_full_p"], z["lower_full_p"]
        n = up.mean(0) - lp.mean(0)
        n /= np.linalg.norm(n)
        row = {"set": r["set"]}
        for key, p, toward in (("upper", up, -n), ("lower", lp, n)):
            depth, width = profile(p, toward)
            row[f"{key}_dip_mm"], row[f"{key}_dip_width_mm"] = round(depth, 2), width
        out.append(row)
    with Path(sys.argv[2]).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)


if __name__ == "__main__":
    main()
