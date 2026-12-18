"""Offline smoke check for packaged applications, using synthetic geometry only."""

import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import trimesh


def verify(window, cpu: bool) -> dict:
    from meditmesh import load_mesh  # noqa: F401
    from PySide6.QtWidgets import QPushButton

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
        panel = window.random_panel
        panel.mark_reference()
        panel.fixed.setChecked(True)
        panel.randomize()
        panel.overlay.setChecked(True)
        state = window.state.infer(engine, upper, lower, lambda *_: None)
        t = state.upper
        if not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-5):
            raise RuntimeError("Rotation failed")
        window.record(state)
        original = next(
            b for b in window.edit.findChildren(QPushButton) if b.text() == "원본"
        )
        original.click()
        if not window.reset_ai.isEnabled() or not np.allclose(window.pose, np.eye(4)):
            raise RuntimeError("Original position did not preserve the AI result")
        window.reset_ai.click()
        if not np.allclose(window.pose, t):
            raise RuntimeError("AI position restore failed")
        gap = distance(upper.points(t), lower.points(state.lower), lower.faces)
        window.view.color(0, gap, 0, 1)
        window.view.fit()
        result = export_files(root, "ply", lower, upper, state)
        data = json.loads((result / "transform.json").read_text(encoding="utf8"))
        if data["random"]["seed"] != 0 or not np.allclose(
            data["mandible_final"], state.lower
        ):
            raise RuntimeError("Random pose export failed")
        if not np.allclose(data["final"], t):
            raise RuntimeError("Matrix export failed")

        # Exercise the post-decoding UI without shipping research scans.
        if not window.apply_xform.isVisible() or not window.apply_xform.isChecked():
            raise RuntimeError("Missing default XFORM selection")
        scans = []
        for i, mesh in enumerate(meshes):
            xform = np.eye(4)
            xform[0, 3] = 5 - 10 * i
            scans.append(
                replace(mesh, path=mesh.path.with_suffix(".meditMesh"), xform=xform)
            )
        window.loaded(list(enumerate(scans)))
        for enabled in (True, False, True):
            window.apply_xform.setChecked(enabled)
            for mesh in scans:
                expected = mesh.xform if enabled else np.eye(4)
                if not np.allclose(mesh.initial, expected):
                    raise RuntimeError("XFORM switch failed")
        return {
            "ok": True,
            "title": window.windowTitle(),
            "xform_switch": True,
            "ai_restore": True,
            "device": engine.device,
            "points": len(gap),
            "min_mm": float(gap.min()),
        }
