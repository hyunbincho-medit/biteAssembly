import csv
import json

import numpy as np
import pytest
from PySide6.QtWidgets import QInputDialog, QPushButton
from vtkmodules.util.numpy_support import vtk_to_numpy

from core.pipeline import sample_pair
from core.session import PoseState
from inference.garf_ts import Prediction
from mesh_io import load
from tests.test_io import case_paths
from tests.test_ui import pair
from ui.window import MainWindow
from visualization.geometry import distance


class Fake:
    device = "cpu"

    def __init__(self):
        self.calls = []

    def align(self, lp, ln, up, un, report):
        self.calls.append((lp, up))
        report(80, "테스트")
        t = np.eye(4)
        t[0, 3] = 1
        return Prediction(t, "cpu", 0.01, not self.calls[1:])


def expected_inputs(w, state):
    """Model inputs: 2,500 surface samples per jaw moved by the scene poses."""
    upper, lower = w.meshes
    ls, us = sample_pair(lower, upper)
    return ls.moved(state.lower, True)[0], us.moved(state.upper, True)[0]


def matrix(actor):
    m = actor.GetUserMatrix()
    return np.array([[m.GetElement(i, j) for j in range(4)] for i in range(4)])


@pytest.fixture
def window(qtbot):
    w = MainWindow()
    qtbot.addWidget(w)
    w.show()
    w.view.Initialize()
    w.loaded(pair())
    next(
        b
        for b in w.findChildren(QPushButton)
        if "무작위" in b.text() and b.isCheckable()
    ).click()
    w.mode, w.engine = "auto", Fake()
    errors = []
    w.error = errors.append
    yield w
    assert not errors
    w.close()


def test_meditmesh_xform_and_loaded_gt(window, qtbot, monkeypatch, tmp_path):
    """E011: meditMesh always uses its XFORM once; the loaded positions are GT."""
    w = window
    assert w.use_gt.isChecked() and w.state.reference is not None

    def unexpected_dialog(*args):
        raise AssertionError("Unexpected coordinate selection dialog")

    monkeypatch.setattr(QInputDialog, "getItem", unexpected_dialog)
    scans = pair()
    for i, mesh in scans:
        mesh.path = mesh.path.with_suffix(".meditMesh" if i == 0 else ".MEDITMESH")
        mesh.xform[:3, 3] = [10 + i, 20 - i, 30]
        w.loaded([(i, mesh)])
    assert w.state.reference is not None and not w.undo.isEnabled()
    np.testing.assert_array_equal(w.state.target(), np.eye(4))
    w.align_button.click()
    assert not w.use_gt.isEnabled()
    qtbot.waitUntil(lambda: not w.busy, timeout=30000)
    for i, mesh in scans:
        assert mesh.stored
        expected = mesh.vertices + mesh.xform[:3, 3]
        actor_data = w.view.actors[i].GetMapper().GetInput()
        np.testing.assert_allclose(
            vtk_to_numpy(actor_data.GetPoints().GetData()), expected
        )
        # The XFORM is applied exactly once: every model input lies on the surface.
        points = w.engine.calls[0][1 - i]
        assert len(points) == 2500
        assert np.abs(distance(points, expected, mesh.faces)).max() < 1e-4
        np.testing.assert_allclose(w.centers[i], expected.mean(0))
    for got, want in zip(w.engine.calls[0], expected_inputs(w, PoseState())):
        np.testing.assert_allclose(got, want)
    assert "gt" in w.state.run.metrics
    saved = []
    w.saved = saved.append
    w.save_to(tmp_path)
    qtbot.waitUntil(lambda: not w.busy, timeout=10000)
    data = json.loads((saved[0] / "transform.json").read_text(encoding="utf8"))
    for key, mesh in zip(("upper", "lower"), w.meshes):
        assert data[key]["use_stored"]
        np.testing.assert_array_equal(data[key]["initial"], mesh.xform)
    assert data["evaluation"] is not None
    np.testing.assert_allclose(data["manual"], np.eye(4), atol=1e-12)


@pytest.mark.parametrize("ext", [".stl", ".ply"])
def test_standard_mesh_ignores_xform(window, ext):
    w = window
    scans = pair()
    for _, mesh in scans:
        mesh.path = mesh.path.with_suffix(ext)
        mesh.xform[1, 3] = 4
    w.loaded(scans)
    for _, mesh in scans:
        assert not mesh.stored
        np.testing.assert_array_equal(mesh.initial, np.eye(4))
    assert w.state.reference is not None


def test_gt_toggle_and_compare(window, qtbot, tmp_path):
    """E011: GT on/off never moves a jaw, is undoable and adds a GT result."""
    w = window
    p = w.random_panel
    assert not hasattr(p, "mark") and not hasattr(p, "restore")
    assert w.compare.buttons["gt"].isVisibleTo(w)
    p.fixed.click()
    p.apply.click()
    trial = w.state
    w.align_button.click()
    qtbot.waitUntil(lambda: not w.busy, timeout=30000)
    aligned = w.state
    m = aligned.run.metrics
    assert set(m) == {"input", "ai", "refined", "gt"}
    assert w.compare.cells["rmse", "gt"].text() == "0.00 mm"
    assert w.compare.cells["contact", "gt"].text() != "–"
    w.compare.buttons["gt"].click()
    assert w.state.choice == "gt" and len(w.engine.calls) == 1
    np.testing.assert_array_equal(w.pose, aligned.target())
    np.testing.assert_array_equal(matrix(w.view.actors[0]), aligned.target())
    np.testing.assert_array_equal(w.state.lower, trial.lower)
    at_gt = w.state
    w.use_gt.click()
    assert w.state.reference is None and w.state.choice is None
    np.testing.assert_array_equal(w.pose, at_gt.upper)
    assert not w.compare.buttons["gt"].isVisibleTo(w)
    assert not w.compare.cells["rmse", "ai"].isVisibleTo(w)
    assert not p.batch.isEnabled() and not p.overlay.isEnabled()
    w.undo.click()
    assert w.state is at_gt and w.use_gt.isChecked()
    w.redo.click()
    assert not w.use_gt.isChecked()
    w.use_gt.click()
    assert w.state.reference is not None
    w.compare.buttons["ai"].click()
    np.testing.assert_array_equal(w.pose, aligned.ai)
    saved = []
    w.saved = saved.append
    w.compare.buttons["gt"].click()
    w.save_to(tmp_path)
    qtbot.waitUntil(lambda: not w.busy, timeout=10000)
    data = json.loads((saved[0] / "transform.json").read_text(encoding="utf8"))
    assert data["selected"] == "gt"
    np.testing.assert_allclose(data["alignment"], aligned.target())
    assert data["evaluation"]["current"]["rmse_mm"] == pytest.approx(0)
    p.original.click()
    np.testing.assert_array_equal(w.pose, np.eye(4))
    assert w.state.reference is not None and w.state.ai is None
    # GT off applies to the next load as well.
    w.use_gt.click()
    w.loaded(pair())
    assert w.state.reference is None and not w.use_gt.isChecked()
    w.use_gt.click()
    assert w.state.reference is not None


def test_pose_workflow(window, qtbot):
    w = window
    p = w.random_panel
    assert p.batch.isEnabled()  # loaded positions are GT by default
    # v1.2.0 default: maxilla only, joint transform unavailable.
    assert p.upper.isChecked() and not p.lower.isChecked()
    assert not p.joint.isEnabled() and not p.settings().lower
    p.upper.click()
    assert not p.apply.isEnabled()
    p.upper.click()
    p.lower.click()
    assert p.joint.isEnabled()
    p.fixed.click()
    p.preset.setCurrentText("Normal")
    assert p.settings().limits == (5, 5, 5) and p.settings().degrees == 15
    p.overlay.click()
    p.apply.click()
    trial = w.state
    np.testing.assert_allclose(matrix(w.view.actors[1]), trial.lower)
    np.testing.assert_allclose(matrix(w.view.ghost), trial.target())
    assert w.view.ghost.GetVisibility()
    w.align_button.click()
    qtbot.waitUntil(lambda: not w.busy, timeout=30000)
    for got, want in zip(w.engine.calls[0], expected_inputs(w, trial)):
        np.testing.assert_allclose(got, want)
    assert w.ai[0, 3] == pytest.approx(trial.upper[0, 3] + 1)
    aligned = w.state
    assert aligned.choice == "refined" and aligned.refinement.status == "ok"
    np.testing.assert_array_equal(w.pose, aligned.refinement.pose)
    w.compare.buttons["ai"].click()
    np.testing.assert_array_equal(w.pose, aligned.ai)
    w.compare.buttons["refined"].click()
    np.testing.assert_array_equal(w.pose, aligned.upper)
    p.apply.click()
    assert w.ai is None
    np.testing.assert_array_equal(w.pose, trial.upper)
    w.undo.click()
    np.testing.assert_array_equal(w.pose, aligned.upper)
    w.redo.click()
    np.testing.assert_array_equal(w.state.lower, trial.lower)
    assert not hasattr(w, "contact")  # E016: no analysis panel
    p.original.click()
    np.testing.assert_allclose(w.pose, np.eye(4))
    np.testing.assert_allclose(w.state.lower, np.eye(4))
    assert w.state.reference is not None
    p.joint.click()
    p.preset.setCurrentText("GARF Training")
    assert p.settings().recenter and not p.settings().joint
    p.apply.click()
    w.loaded([pair()[1]])
    assert not w.undo.isEnabled() and not w.view.ghost.GetVisibility()
    assert w.state.reference is not None and w.state.trial is None


def test_batch_and_cancel(window, qtbot, tmp_path):
    w = window
    p = w.random_panel
    p.fixed.click()
    p.seed.setValue(17)
    p.lower.click()
    p.joint.click()
    p.count.setValue(3)
    original = w.state
    out = tmp_path / "교합.csv"
    p.run_batch(out)
    assert w.busy and not p.apply.isEnabled()
    qtbot.waitUntil(lambda: not w.busy, timeout=30000)
    assert w.state is original and "100.0%" in p.summary.text()
    with out.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert [int(r["seed"]) for r in rows] == [17, 18, 19]
    for row in rows:
        assert float(row["rmse_mm"]) == pytest.approx(1)
        assert json.loads(row["settings"])["joint"]
    previous = out.read_bytes()
    p.count.setValue(100)
    p.run_batch(out)
    w.cancel.click()
    qtbot.waitUntil(lambda: not w.busy, timeout=30000)
    assert previous == out.read_bytes() and w.state is original


def test_real_random_batch(window, qtbot, tmp_path):
    w = window
    lower, upper = [load(path) for path in case_paths()]
    for mesh in (lower, upper):
        mesh.warnings = []
    w.loaded([(0, upper), (1, lower)])
    assert upper.stored and lower.stored
    w.engine = None
    p = w.random_panel
    # Exercise the saved frame mechanically, without assuming clinical ground truth.
    assert w.state.reference is not None
    p.fixed.click()
    p.preset.setCurrentText("Hard")
    p.apply.click()
    initial = w.state
    w.align()
    qtbot.waitUntil(lambda: not w.busy, timeout=240000)
    assert w.state.ai is not None
    np.testing.assert_array_equal(w.state.lower, initial.lower)
    np.testing.assert_allclose(w.state.correction @ initial.upper, w.state.ai)
    aligned = w.state
    out = tmp_path / "real.csv"
    p.count.setValue(2)
    p.run_batch(out)
    qtbot.waitUntil(lambda: not w.busy, timeout=480000)
    assert aligned is w.state
    with out.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    np.testing.assert_allclose(json.loads(rows[0]["input_upper"]), initial.upper)
    np.testing.assert_allclose(json.loads(rows[0]["input_lower"]), initial.lower)
    assert all(np.isfinite(float(r["rmse_mm"])) for r in rows)


def test_default_upper_only_and_modes(window):
    """E004: maxilla only by default; mandible-only, both, joint and restores still work."""
    w = window
    p = w.random_panel
    p.fixed.click()
    p.seed.setValue(11)
    p.preset.setCurrentText("Hard")
    before = w.state
    p.apply.click()
    upper_only = w.state
    np.testing.assert_array_equal(upper_only.lower, before.lower)
    np.testing.assert_array_equal(upper_only.trial.delta.lower, np.eye(4))
    np.testing.assert_allclose(matrix(w.view.actors[1]), before.lower)
    assert not np.allclose(upper_only.upper, before.upper)
    s = upper_only.trial.settings
    assert s.upper and not s.lower and not s.joint
    assert s.rotation == "limited" and s.degrees == 45 and s.limits == (10, 10, 10)
    p.apply.click()  # regenerate: same seed, no accumulation
    np.testing.assert_array_equal(w.state.upper, upper_only.upper)
    p.lower.click()
    p.apply.click()
    both = w.state
    np.testing.assert_array_equal(both.trial.delta.upper, upper_only.trial.delta.upper)
    assert not np.allclose(both.lower, before.lower)
    p.upper.click()
    p.apply.click()
    lower_only = w.state
    np.testing.assert_array_equal(lower_only.upper, before.upper)
    np.testing.assert_array_equal(lower_only.trial.delta.lower, both.trial.delta.lower)
    p.upper.click()
    p.joint.click()
    p.apply.click()
    joint = w.state
    np.testing.assert_allclose(joint.target(), joint.upper, atol=1e-12)
    p.original.click()
    np.testing.assert_array_equal(w.state.upper, before.upper)
    np.testing.assert_array_equal(w.state.lower, before.lower)
    w.undo.click()
    assert w.state is joint
    w.restore_original()
    np.testing.assert_array_equal(w.state.upper, np.eye(4))
    np.testing.assert_array_equal(w.state.lower, np.eye(4))
    assert w.state.reference is not None and w.state.trial is None


def test_model_error_and_refinement_failure_recovery(
    window, qtbot, tmp_path, monkeypatch
):
    """E009: a missing model or a failed refinement never changes the scene."""
    import refinement
    from inference.garf_ts import Engine

    w = window
    errors = []
    w.error = errors.append
    before = w.state
    w.device.setCurrentIndex(2)  # CPU
    w.engine, w.mode = Engine("cpu", tmp_path / "missing.pt"), "cpu"
    w.align_button.click()
    qtbot.waitUntil(lambda: not w.busy, timeout=30000)
    assert errors and "모델 파일" in errors[0]
    assert w.state is before and w.align_button.isEnabled()
    # Recovery: a working engine on the next attempt.
    w.engine = Fake()
    w.align_button.click()
    qtbot.waitUntil(lambda: not w.busy, timeout=30000)
    assert w.state.ai is not None and w.state.choice == "refined"

    def broken(self, *args, **kwargs):
        raise RuntimeError("시험 보정 오류")

    monkeypatch.setattr(type(refinement.METHODS["w07_a15_lp"]), "__call__", broken)
    w.align_button.click()
    qtbot.waitUntil(lambda: not w.busy, timeout=30000)
    s = w.state
    assert s.refinement.status == "failed" and s.choice == "ai"
    np.testing.assert_array_equal(w.pose, s.ai)
    assert not w.compare.buttons["refined"].isEnabled()
    assert "AI 결과를 유지" in w.compare.status.text()
    assert w.refine_button.isEnabled()
    monkeypatch.undo()
    w.refine_button.click()
    qtbot.waitUntil(lambda: not w.busy, timeout=30000)
    assert w.state.refinement.status == "ok" and w.state.choice == "refined"
    np.testing.assert_array_equal(w.state.ai, s.ai)
    assert len(w.engine.calls) == 2  # refinement-only run did not call the model
    w.refine.setChecked(False)
    w.align_button.click()
    qtbot.waitUntil(lambda: not w.busy, timeout=30000)
    assert w.state.refinement.status == "off" and w.state.choice == "ai"
    for _ in range(5):  # repeated alignment keeps the history consistent
        w.align_button.click()
        qtbot.waitUntil(lambda: not w.busy, timeout=30000)
    assert len(w.engine.calls) == 8 and w.undo.isEnabled()
    errors.clear()


def test_theme_images_exist():
    import re
    from pathlib import Path

    from ui.style import STYLE

    urls = re.findall(r'url\("([^"]+)"\)', STYLE)
    assert len(urls) >= 4
    assert all(Path(u).is_file() for u in urls)
