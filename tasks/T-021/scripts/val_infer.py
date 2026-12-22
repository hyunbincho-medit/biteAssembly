"""T-021 E003/E008: run the Desktop v1.2.0 modules on T-018 val inputs (test is never used).

Windows (desktop venv), repository root as the working directory:
  python tasks/T-021/scripts/val_infer.py --device cuda --limit 16 --out desktop/build/t021/e003/cuda16.npz
  python tasks/T-021/scripts/val_infer.py --device cuda --legacy --refine --out desktop/build/t021/e008/val_cuda.npz

Inputs are exactly T-018 E006: bitedata.poses.sample_pair(z, pose_rng(set, 0), 2500, cut_prob 1/0)
on GARF/runs/torchscript/points_v1_local (8,192 stored points per jaw and variant).
- ts: desktop inference.garf_ts.Engine on mm points (input frame), K=1, OSI+20, fixed seed-0 start.
- refined: desktop refinement.run('w07_a15_lp') in the GT frame on the stored points of the same
  variant, started from the ts prediction (same formulation as GARF/t015_eval.py).
- legacy: v1.1.1 safetensors engine (bite_garf_pub last.ckpt) on the same inputs.
All transforms are saved in bitedata input units (translation / 50) for bitedata.metrics.
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "desktop"), str(REPO)]
from bitedata.poses import pose_rng, sample_pair  # noqa: E402

SCALE = 50.0
POINTS = REPO / "GARF/runs/torchscript/points_v1_local"
SPLIT = REPO / "bitedata/splits/split_v1.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--variants", default="full,cut")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--legacy", action="store_true")
    ap.add_argument("--refine", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    with SPLIT.open(encoding="utf-8-sig") as f:
        names = [r["set"] for r in csv.DictReader(f) if r["split"] == "val"]
    assert names and all(n.startswith("set_") for n in names)
    if a.limit:
        names = names[: a.limit]

    from inference.garf_ts import Engine

    engine = Engine(a.device)
    if a.device != "cpu":
        engine.prepare()
    legacy = None
    if a.legacy:
        from inference.engine import Engine as Legacy

        legacy = Legacy("cuda" if engine.device == "cuda" else "cpu")
    import refinement

    out = {"names": np.array(names)}
    for variant in a.variants.split(","):
        rows = {k: [] for k in ("ts", "ts_sec", "refined", "ref_sec", "ref_status", "legacy", "legacy_sec")}
        start = time.time()
        for i, name in enumerate(names):
            z = np.load(POINTS / f"{name}.npz")
            pair = sample_pair(z, pose_rng(name, 0), 2500, cut_prob=1.0 if variant == "cut" else 0.0)
            def f(k, s=1.0, pair=pair):  # T-018 eval_val: float32(points) * float32(50)
                return pair[k].astype(np.float32) * np.float32(s)

            pred = engine.align(f("ref_points", SCALE), f("ref_normals"), f("src_points", SCALE), f("src_normals"))
            t = pred.matrix.copy()
            t[:3, 3] /= SCALE
            rows["ts"].append(t)
            rows["ts_sec"].append(pred.seconds)
            if a.refine:
                ver = pair["ver"]
                up, lp, ln = (np.asarray(z[f"{j}_{ver}_{k}"], np.float64) for j, k in (("upper", "p"), ("lower", "p"), ("lower", "n")))
                n_ref, n_src = np.asarray(pair["N_ref"], np.float64), np.asarray(pair["N_src"], np.float64)
                a0 = np.linalg.inv(n_ref) @ t @ n_src  # GT-frame maxilla displacement
                r = refinement.run("w07_a15_lp", up, lp, ln, a0)
                pose = a0 if r.pose is None else r.pose
                rows["refined"].append(n_ref @ pose @ np.linalg.inv(n_src))
                rows["ref_sec"].append(r.seconds)
                rows["ref_status"].append(r.status)
            if legacy is not None:
                from inference.preprocessing import normalize

                p = np.stack((pair["ref_points"], pair["src_points"]))
                n = np.stack((pair["ref_normals"], pair["src_normals"]))
                sample = normalize(p, n, np.eye(4), np.eye(4))
                t0 = time.perf_counter()
                rows["legacy"].append(sample.to_mm(legacy.predict(sample)))
                rows["legacy_sec"].append(time.perf_counter() - t0)
            if i % 50 == 0 or i == len(names) - 1:
                print(f"{variant} {i + 1}/{len(names)} {time.time() - start:.0f}s", flush=True)
        for k, v in rows.items():
            if v:
                out[f"{variant}_{k}"] = np.array(v)
    out["device"] = str(engine.device)  # resolved after the first call
    out["fallback"] = str(engine.fallback)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **out)
    print("saved", a.out, engine.device, engine.device_name())


if __name__ == "__main__":
    main()
