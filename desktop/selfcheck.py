"""Offline smoke check for packaged applications, using synthetic geometry only."""

import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import trimesh


def verify(window, cpu: bool) -> dict:
    from meditmesh import load_mesh  # noqa: F401

    from inference.garf_ts import INFO, idle
    from mesh_io import load
    from mesh_io.exporter import export_files
    from version import VERSION

    began = perf_counter()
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
        # Loaded positions are GT by default; no button marks GT any more.
        if not window.use_gt.isChecked() or window.state.reference is None:
            raise RuntimeError("Loaded positions were not used as GT")
        window.device.setCurrentIndex(2 if cpu else 0)
        engine = window.engine_for("cpu" if cpu else "auto")
        start = perf_counter()
        engine.prepare()
        prepared = perf_counter() - start
        if not engine.verified:
            raise RuntimeError("Model hash was not verified")
        panel = window.random_panel
        panel.fixed.setChecked(True)
        panel.randomize()
        if not np.array_equal(window.state.lower, np.eye(4)):
            raise RuntimeError("Default random transform moved the mandible")
        panel.overlay.setChecked(True)
        if not window.refine.isChecked():
            raise RuntimeError("Refinement is not enabled by default")
        state = window.state.infer(engine, upper, lower, idle, window.method())
        t = state.ai
        if not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-5):
            raise RuntimeError("Rotation failed")
        window.record(state)
        expected = "refined" if state.refinement.status == "ok" else "ai"
        if state.choice != expected or not np.array_equal(
            window.pose, state.result(expected)
        ):
            raise RuntimeError("Default result selection failed")
        calls = engine.calls
        for key in ("input", "ai", "refined", "gt", expected):
            button = window.compare.buttons[key]
            if state.result(key) is None:
                continue
            button.click()
            if not np.array_equal(window.pose, state.result(key)):
                raise RuntimeError(f"Result switch failed: {key}")
        if engine.calls != calls:
            raise RuntimeError("Switching results ran the model again")
        window.compare.buttons["gt"].click()
        if not np.allclose(window.pose, window.state.target()):
            raise RuntimeError("GT result switch failed")
        window.compare.buttons["ai"].click()
        if not np.allclose(window.pose, t):
            raise RuntimeError("AI position restore failed")
        window.compare.buttons[expected].click()
        current = window.state
        window.view.fit()
        if not window.save_inputs.isChecked():
            raise RuntimeError("Random input export is not enabled by default")
        result = export_files(root, "ply", lower, upper, current, inputs=True)
        data = json.loads((result / "transform.json").read_text(encoding="utf8"))
        if data["random"]["seed"] != 0 or not np.allclose(
            data["mandible_final"], current.lower
        ):
            raise RuntimeError("Random pose export failed")
        if (
            not np.allclose(data["final"], current.upper)
            or data["selected"] != expected
        ):
            raise RuntimeError("Matrix export failed")
        saved = load(result / "maxilla_aligned.ply").vertices
        if np.abs(saved - upper.points(current.upper)).max() > 1e-3:
            raise RuntimeError("Saved mesh does not match the selected result")
        start = current.trial.start
        for name, mesh, t in (
            ("maxilla_input", upper, start.upper),
            ("mandible_input", lower, start.lower),
        ):
            saved = load(result / f"{name}.ply").vertices
            if np.abs(saved - mesh.points(t @ mesh.initial)).max() > 1e-3:
                raise RuntimeError(f"Random input export failed: {name}")
        if not data["random_input"]["saved"]:
            raise RuntimeError("Random input export not recorded")
        if (
            data["model"]["sha256"] != INFO["sha256"]
            or data["app"]["version"] != VERSION
        ):
            raise RuntimeError("Model or version record missing")

        # Exercise the post-decoding UI without shipping research scans.
        if not window.use_gt.isVisible():
            raise RuntimeError("Missing GT selection")
        scans = []
        for i, mesh in enumerate(meshes):
            xform = np.eye(4)
            xform[0, 3] = 5 - 10 * i
            scans.append(
                replace(mesh, path=mesh.path.with_suffix(".meditMesh"), xform=xform)
            )
        window.loaded(list(enumerate(scans)))
        for mesh in scans:  # meditMesh always uses its stored position
            if not mesh.stored or not np.allclose(mesh.initial, mesh.xform):
                raise RuntimeError("meditMesh XFORM was not applied")
        for enabled in (False, True):
            window.use_gt.setChecked(enabled)
            if (window.state.reference is not None) != enabled:
                raise RuntimeError("GT selection failed")
            if not np.array_equal(window.pose, np.eye(4)):
                raise RuntimeError("GT selection moved the maxilla")
        run = state.run
        return {
            "ok": True,
            "title": window.windowTitle(),
            "version": VERSION,
            "model_sha256": INFO["sha256"],
            "gt_auto": True,
            "meditmesh_xform": True,
            "gt_switch": True,
            "ai_restore": True,
            "result_switch_calls": engine.calls - calls,
            "device": engine.device,
            "device_name": engine.device_name(),
            "cpu_fallback": engine.fallback,
            "prepare_s": prepared,
            "load_s": engine.load_seconds,
            "warmup_s": engine.warmup_seconds,
            "ai_s": run.timing["ai_s"],
            "refine_s": run.timing["refine_s"],
            "pipeline_s": run.timing["total_s"],
            "refinement": state.refinement.status,
            "selected": expected,
            "random_input_saved": True,
            "selftest_s": perf_counter() - began,
        }
