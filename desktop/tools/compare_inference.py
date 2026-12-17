"""Run python -m tools.compare_inference reference.npz --device cuda|cpu."""

import argparse
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from inference.engine import Engine
from inference.preprocessing import normalize


def compare(engine: Engine, path: Path, variant: str) -> tuple[float, float, float]:
    with np.load(path) as src:
        data = {
            k.removeprefix(variant + "_"): src[k]
            for k in src
            if k.startswith(variant + "_")
        }
        from safetensors import safe_open

        with safe_open(str(engine.path), framework="pt") as weights:
            assert weights.metadata()["sha256"] == src["sha"].item()
            assert len(weights.keys()) == 563
    p = np.stack((data["ref_points"], data["src_points"]))
    n = np.stack((data["ref_normals"], data["src_normals"]))
    sample = normalize(p, n, data["N_ref"], data["N_src"])
    for a, b in [
        (sample.xyz, "pointclouds"),
        (sample.scale, "scale"),
        (sample.normals, "pointclouds_normals"),
    ]:
        np.testing.assert_allclose(a, data[b], rtol=0, atol=1e-6)
    start = time.perf_counter()
    trace = {}
    from inference.engine import INITIAL

    np.testing.assert_allclose(INITIAL, data["poses"][0], atol=1e-7)
    t = engine.predict(sample, trace=trace)
    if engine.device == "cuda":
        import torch

        print("peak allocated MiB", torch.cuda.max_memory_allocated() / 2**20)
    print(variant, engine.device, round(time.perf_counter() - start, 3), "s")
    for k in ("stem", "first", "latent"):
        print(k, "MAE", float(np.abs(trace[k].float().cpu().numpy() - data[k]).mean()))
    print("step 1", trace["preds"][0][1], data["preds"][0, 1])
    a, b = sample.to_mm(t), sample.to_mm(data["T"])
    deg = np.rad2deg(Rotation.from_matrix(a[:3, :3] @ b[:3, :3].T).magnitude())
    mm = np.linalg.norm(a[:3, 3] - b[:3, 3])
    diff = (p[1] @ (t - data["T"])[:3, :3].T + (t - data["T"])[:3, 3]) * 50
    rmse = np.sqrt(np.mean(np.sum(diff**2, axis=1)))
    print(
        f"{deg:.5f} deg, {mm:.5f} mm translation, {rmse:.5f} mm point RMSE", flush=True
    )
    return deg, mm, rmse


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("reference", type=Path)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    engine = Engine(args.device)
    for variant in ("full", "cut"):
        compare(engine, args.reference, variant)
