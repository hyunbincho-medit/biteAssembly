"""T-021 E013: is the VTK signed surface distance a usable penetration sign on real scans?

Windows (desktop venv), repository root as the working directory:
  python tasks/T-021/scripts/signed_check.py --limit 30 --out desktop/build/t021/e013

For val sets (split_v1, never test) and the local E009 pair, loads both meditMesh jaws in
their stored (GT) positions, as the app does, and evaluates every vertex of one jaw against
the other jaw's surface in both directions:
- vtk: desktop visualization.geometry.distance (signed, as shown in the app).
- plane: tangent-plane sign at the nearest opposing vertex (vertex normals), the convention of
  refinement.contact.signed used by the comparison panel.
- shift: the same after moving the jaw 0.3 mm towards / away from the other jaw (centroids).
Only aggregates are written (no meshes or per-vertex values). Each set is appended to
rows_<shard>.jsonl as soon as it finishes; --summarize combines all shards.
  python tasks/T-021/scripts/signed_check.py --limit 30 --shard 0 --shards 3 --out ...
  python tasks/T-021/scripts/signed_check.py --summarize --out ...
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "desktop")]
SPLIT = REPO / "bitedata/splits/split_v1.csv"
DATA = REPO / "data"


def find_sets():
    index = {}
    for folder in (DATA / "Scan for Labs Scan data").iterdir():
        if folder.is_dir():
            for case in folder.iterdir():
                index.setdefault(case.name, case)
    with (DATA / "eda_out/clean_all/training_sets.csv").open(encoding="utf-8-sig") as f:
        rows = {r["set"]: r for r in csv.DictReader(f)}
    return index, rows


def stats(d, s, near=2.0):
    m = np.abs(d) < near
    firm = m & (np.abs(s) > 0.05) & (np.abs(d) > 0.05)
    return {
        "points": int(len(d)),
        "near": int(m.sum()),
        "sign_agree": float((np.sign(d[firm]) == np.sign(s[firm])).mean())
        if firm.any()
        else None,
        "neg_near_frac": float((m & (d < 0)).sum() / max(1, m.sum())),
        "min_near": float(d[m].min()) if m.any() else None,
        "p01_near": float(np.percentile(d[m], 1)) if m.any() else None,
        "lt_05": int((d < -0.5).sum()),
        "lt_1": int((d < -1).sum()),
        "lt_2": int((d < -2).sum()),
        "lt_1_far_plane": int(((d < -1) & (s > -0.5)).sum()),
        "min_all": float(d.min()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=30)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    if a.summarize:
        results = [
            json.loads(line)
            for f in sorted(out.glob("rows_*.jsonl"))
            for line in f.read_text(encoding="utf8").splitlines()
        ]
        return summarize(results, out)
    import trimesh
    from scipy.spatial import cKDTree

    from mesh_io import load
    from visualization.geometry import distance

    index, rows = find_sets()
    with SPLIT.open(encoding="utf-8-sig") as f:
        val = [r["set"] for r in csv.DictReader(f) if r["split"] == "val"]
    names = [n for n in val if n in index and n in rows][: a.limit]
    first = next(csv.DictReader((DATA / "eda_out/clean_all/training_sets.csv").open(encoding="utf-8-sig")))
    jobs = [("local_e009", first)] + [(n, rows[n]) for n in names]
    jobs = jobs[a.shard :: a.shards]
    out.mkdir(parents=True, exist_ok=True)
    stream = (out / f"rows_{a.shard}.jsonl").open("a", encoding="utf8")
    for name, row in jobs:
        case = index[row["set"]]
        began = time.perf_counter()
        upper = load(case / row["upper_file"])
        lower = load(case / row["lower_file"])
        pts = [m.pair()[0] for m in (upper, lower)]
        normals = [
            np.asarray(trimesh.Trimesh(p, m.faces, process=False).vertex_normals)
            for p, m in zip(pts, (upper, lower))
        ]
        toward = pts[1].mean(0) - pts[0].mean(0)
        toward /= np.linalg.norm(toward)
        rec = {"set": name, "split": "local" if name == "local_e009" else "val"}
        for k, (src, dst) in enumerate(((0, 1), (1, 0))):
            key = ("upper_on_lower", "lower_on_upper")[k]
            t0 = time.perf_counter()
            d = distance(pts[src], pts[dst], (upper, lower)[dst].faces)
            rec[key + "_s"] = time.perf_counter() - t0
            tree = cKDTree(pts[dst])
            _, j = tree.query(pts[src])
            s = ((pts[src] - pts[dst][j]) * normals[dst][j]).sum(1)
            rec[key] = stats(d, s)
            direction = toward if src == 0 else -toward
            for label, step in (("closer", 0.3), ("apart", -0.3)):
                moved = pts[src] + step * direction
                dm = distance(moved, pts[dst], (upper, lower)[dst].faces)
                m = np.abs(dm) < 2
                rec[key][f"neg_near_frac_{label}"] = float(
                    (m & (dm < 0)).sum() / max(1, m.sum())
                )
        rec["seconds"] = time.perf_counter() - began
        stream.write(json.dumps(rec) + "\n")
        stream.flush()
        u = rec["upper_on_lower"]
        print(
            f"{name}: agree {u['sign_agree']:.4f} neg {u['neg_near_frac']:.3f} "
            f"(closer {u['neg_near_frac_closer']:.3f}, apart {u['neg_near_frac_apart']:.3f}) "
            f"min_near {u['min_near']:.3f} lt1 {u['lt_1']} lt2 {u['lt_2']} min {u['min_all']:.2f} "
            f"{rec['seconds']:.1f}s",
            flush=True,
        )


def summarize(results, out):
    (out / "signed_check.json").write_text(json.dumps(results, indent=1), encoding="utf8")
    keys = ("upper_on_lower", "lower_on_upper")
    summary = {}
    for key in keys:
        vals = [r[key] for r in results if r["split"] == "val"]
        summary[key] = {
            "sets": len(vals),
            "local_included": any(r["split"] == "local" for r in results),
            "sign_agree_min": min(v["sign_agree"] for v in vals),
            "sign_agree_median": float(np.median([v["sign_agree"] for v in vals])),
            "neg_near_frac_median": float(np.median([v["neg_near_frac"] for v in vals])),
            "closer_gt_apart": sum(
                v["neg_near_frac_closer"] > v["neg_near_frac"] > v["neg_near_frac_apart"]
                for v in vals
            ),
            "sets_with_lt_1": sum(v["lt_1"] > 0 for v in vals),
            "sets_with_lt_2": sum(v["lt_2"] > 0 for v in vals),
            "lt_1_total": sum(v["lt_1"] for v in vals),
            "lt_1_far_plane_total": sum(v["lt_1_far_plane"] for v in vals),
            "points_total": sum(v["points"] for v in vals),
            "min_near_median": float(np.median([v["min_near"] for v in vals])),
            "time_s_median": float(np.median([r[key + "_s"] for r in results])),
        }
    (out / "signed_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
