"""Offline smoke check for packaged applications, using synthetic geometry only."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import trimesh


def verify(window, cpu: bool) -> dict:
    from meditmesh import load_mesh  # noqa: F401

    from inference.engine import Engine
    from mesh_io import load
    from mesh_io.exporter import export_files
    from visualization.geometry import distance

    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        meshes = []
        for i, ext in enumerate(("stl", "ply")):
            path = root / f"시험 {i}.{ext}"
            obj = trimesh.creation.icosphere(subdivisions=2, radius=20)
            obj.apply_scale([1, 0.5, 0.85])
            obj.apply_translation([0, 9 - 18 * i, 0])
            obj.export(path)
            meshes.append(load(path))
        window.loaded(list(enumerate(meshes)))
        upper, lower = meshes
        engine = Engine("cpu" if cpu else "auto")
        t = engine.align(lower.pair(), upper.pair())
        if not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-5):
            raise RuntimeError("Rotation failed")
        window.commit(t, t)
        gap = distance(upper.points(t), lower.vertices, lower.faces)
        window.view.color(0, gap, 0, 1)
        window.view.fit()
        result = export_files(root, "ply", lower, upper, t, t)
        if not np.allclose(
            json.loads((result / "transform.json").read_text(encoding="utf8"))["final"],
            t,
        ):
            raise RuntimeError("Matrix export failed")
        return {
            "ok": True,
            "device": engine.device,
            "points": len(gap),
            "min_mm": float(gap.min()),
        }
