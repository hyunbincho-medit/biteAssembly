"""T-021 E015: choose 5 full-arch and 5 partial-arch (single side) test sets for app testing.

  python tasks/T-021/scripts/select_testset.py desktop/build/t021/e015

Uses only arch-shape numbers (arch_types.py), review flags and scan areas: no model output.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
DATA = REPO / "data/eda_out/clean_all"
FULL = {"L2_min": 35.0, "L1_min": 45.0}  # both jaws: U-shaped arch
PARTIAL = {"L2_max": 22.0, "L1_max": 60.0}  # both jaws: one narrow side segment
QUANTILES = (10, 30, 50, 70, 90)
GAP_MAX = 0.5  # mm: T-020 gap group (> 0.5 mm) excluded; added after full_02 set_3855 (0.986 mm)
PROBLEM = ("fail", "separat", "misalign", "swap", "flip", "die", "fragment", "red sheet")


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return {r["set"]: r for r in csv.DictReader(f)}


def main():
    out = Path(sys.argv[1])
    shape = read(out / "arch_test.csv")
    summ = read(DATA / "set_summary.csv")
    sets = read(DATA / "training_sets.csv")
    split = read(REPO / "bitedata/splits/split_v1.csv")
    gap = read(REPO / "refine/runs/T-020/partial.csv")
    groups = {"full": [], "partial": []}
    excluded = {}
    for name, s in shape.items():
        assert split[name]["split"] == "test"
        m, t = summ[name], sets[name]
        memo = (m["claude_메모"] + " " + m["사유"]).lower()
        reason = (
            "판정 " + m["판정유형"] if m["판정유형"] != "사용 가능"
            else "방향 뒤집힘" if split[name]["orientation_flipped"] == "True"
            or t["orientation_flipped"] == "True" or m["재분류 2026-12-09"]
            else "상하악 교체" if t["swap_upper_lower"] == "True"
            else f"간격 > {GAP_MAX} mm" if float(gap[name]["gap_min"]) > GAP_MAX
            else "메모 " + memo[:40] if any(w in memo for w in PROBLEM)
            else ""
        )
        l1 = [float(s["upper_L1"]), float(s["lower_L1"])]
        l2 = [float(s["upper_L2"]), float(s["lower_L2"])]
        kind = (
            "full" if min(l2) >= FULL["L2_min"] and min(l1) >= FULL["L1_min"]
            else "partial" if max(l2) <= PARTIAL["L2_max"] and max(l1) <= PARTIAL["L1_max"]
            else ""
        )
        if reason:
            excluded[name] = reason
            continue
        if kind:
            area = float(m["upper_area"]) + float(m["lower_area"])
            groups[kind].append((name, area, l1, l2, "partial" in memo))
    rng = np.random.default_rng(0)
    chosen = []
    for kind, items in groups.items():
        items = [items[i] for i in rng.permutation(len(items))]  # seed-0 tie order
        areas = np.array([a for _, a, *_ in items])
        used = set()
        for k, q in enumerate(QUANTILES, 1):
            target = np.percentile(areas, q)
            order = np.argsort(np.abs(areas - target), kind="stable")
            i = next(i for i in order if i not in used)
            used.add(i)
            name, area, l1, l2, memo = items[i]
            t = sets[name]
            chosen.append({
                "folder": f"{kind}_{k:02d}_{name}",
                "set": name,
                "split": "test",
                "arch": kind,
                "area_quantile": q,
                "area_mm2": round(area, 1),
                "upper_L1_mm": l1[0], "upper_L2_mm": l2[0],
                "lower_L1_mm": l1[1], "lower_L2_mm": l2[1],
                "memo_partial": int(memo),
                "gap_min_mm": round(float(gap[name]["gap_min"]), 3),
                "upper_file": t["upper_file"],
                "lower_file": t["lower_file"],
            })
    summary = {
        "test_sets": len(shape),
        "excluded": len(excluded),
        "full_candidates": len(groups["full"]),
        "partial_candidates": len(groups["partial"]),
        "rules": {"full": FULL, "partial": PARTIAL, "quantiles": QUANTILES, "gap_max_mm": GAP_MAX},
        "excluded_reasons": sorted(set(excluded.values())),
    }
    (out / "selection.json").write_text(json.dumps({"summary": summary, "chosen": chosen}, ensure_ascii=False, indent=1), encoding="utf8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    for c in chosen:
        print(c["folder"], c["area_mm2"], c["upper_L1_mm"], c["upper_L2_mm"], c["lower_L1_mm"], c["lower_L2_mm"], c["memo_partial"])


if __name__ == "__main__":
    main()
