"""Read only local split metadata and existing summaries. Print aggregates only."""
import csv
import hashlib
import json
import math
import statistics
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KST = timezone(timedelta(hours=9))


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def split_ids():
    path = ROOT / "bitedata/splits/split_v1.csv"
    rows = read(path)
    ids = {r["set"] for r in rows}
    source = read(ROOT / "data/eda_out/clean_all/training_sets.csv")
    check(len(ids) == len(rows) == len(source) and ids == {r["set"] for r in source},
          "split and training inventory differ or contain duplicate set IDs")
    counts = Counter(r["split"] for r in rows)
    candidates = Counter(r["split"] for r in rows if r["pen_candidate"] == "True")
    print("split_v1 SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    print("sets", dict(counts), "pen_candidate", dict(candidates))
    check(counts == dict(train=3419, val=428, test=428), "unexpected split sizes")
    check(candidates == dict(train=28, val=1), "unexpected candidate split")
    return {r["set"] for r in rows if r["split"] == "test"}


def audit(test):
    folder = ROOT / "GARF/runs/eval"
    for suffix, k, osi in [("", 1, False), ("_osi", 1, True), ("_k5", 5, False)]:
        name = "bite_garf_pub" + suffix + "_test"
        summary = folder / (name + "_summary.json")
        if not summary.is_file():
            print(name, "UNKNOWN")
            continue
        meta = json.loads(summary.read_text(encoding="utf-8-sig"))
        check((meta["exp_name"], meta["subset"], meta["n_samples"], meta["one_step_init"],
               meta["seed"], meta["input"]["pose_seed"], meta["num_steps"]) ==
              ("bite_garf_pub", "test", k, osi, 0, 0, 20), "evaluation settings changed")
        for variant in ("full", "cut"):
            path = folder / f"{name}_{variant}.csv"
            if not path.is_file():
                print(name, variant, "UNKNOWN")
                continue
            rows = read(path)
            check(len(rows) == len(test) == meta[variant]["n"] and
                  {r["set"] for r in rows} == test and all(r["variant"] == variant for r in rows),
                  "evaluation coverage or variant differs")
            a = [float(r["rmse_mm"]) for r in rows]
            check(all(math.isfinite(x) and x >= 0 for x in a), "invalid RMSE")
            values = {"rmse_mm_median": statistics.median(a), "rmse_mm_mean": statistics.mean(a),
                      "rmse<2.0mm": sum(x < 2 for x in a) / len(a)}
            check(all(math.isclose(v, meta[variant][key], abs_tol=1e-10)
                      for key, v in values.items()), "CSV and summary differ")
            print(name, variant, len(a), {key: round(v, 5) for key, v in values.items()})


if __name__ == "__main__":
    audit(split_ids())
    for rel in ["GARF/runs/eval/*test_summary.json", "RPF/runs/compare3/report/report.md",
                "refine/runs/review/test/sheet.csv", "VoxelMIP/reports/C4_C5_COMPARISON.md"]:
        for path in sorted(ROOT.glob(rel)):
            info = path.stat()
            print(path.relative_to(ROOT), datetime.fromtimestamp(info.st_mtime, KST).isoformat(),
                  info.st_size, "bytes")
