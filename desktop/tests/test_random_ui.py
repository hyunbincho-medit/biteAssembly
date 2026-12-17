import csv
import json

import numpy as np
import pytest
from PySide6.QtWidgets import QInputDialog, QPushButton
from vtkmodules.util.numpy_support import vtk_to_numpy

from mesh_io import load
from tests.test_io import case_paths
from tests.test_ui import pair
from ui.window import MainWindow
from visualization.geometry import distance


class Fake:
    device = "cpu"

    def __init__(self):
        self.calls = []

    def align(self, lower, upper, report):
        self.calls.append((lower[0], upper[0]))
        report(80, "테스트")
        t = np.eye(4)
        t[0, 3] = 1
        return t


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
        b for b in w.findChildren(QPushButton) if "GT" in b.text() and b.isCheckable()
    ).click()
    w.mode, w.engine = "auto", Fake()
    errors = []
    w.error = errors.append
    yield w
    assert not errors
    w.close()


def test_meditmesh_xform_switch(window, qtbot, monkeypatch, tmp_path):
    w = window
    assert w.apply_xform.isChecked()

    def unexpected_dialog(*args):
        raise AssertionError("Unexpected coordinate selection dialog")

    monkeypatch.setattr(QInputDialog, "getItem", unexpected_dialog)
    scans = pair()
    for i, mesh in scans:
        mesh.path = mesh.path.with_suffix(".meditMesh" if i == 0 else ".MEDITMESH")
        mesh.xform[:3, 3] = [10 + i, 20 - i, 30]
        w.loaded([(i, mesh)])
    assert w.state.reference is None
    w.random_panel.mark.click()
    w.align_button.click()
    assert not w.apply_xform.isEnabled()
    qtbot.waitUntil(lambda: not w.busy, timeout=30000)
    aligned = w.state
    for i, mesh in scans:
        expected = mesh.vertices + mesh.xform[:3, 3]
        actor_data = w.view.actors[i].GetMapper().GetInput()
        np.testing.assert_allclose(
            vtk_to_numpy(actor_data.GetPoints().GetData()), expected
        )
        np.testing.assert_allclose(w.engine.calls[0][1 - i], expected)
        np.testing.assert_allclose(w.centers[i], expected.mean(0))
    saved = []
    w.saved = saved.append
    w.save_to(tmp_path)
    qtbot.waitUntil(lambda: not w.busy, timeout=10000)
    data = json.loads((saved[0] / "transform.json").read_text(encoding="utf8"))
    for key, mesh in zip(("upper", "lower"), w.meshes):
        assert data[key]["use_stored"]
        np.testing.assert_array_equal(data[key]["initial"], mesh.xform)

    w.alphas[1].setValue(42)
    w.shows[0].setChecked(False)
    w.apply_xform.click()
    assert w.ai is None and w.state.reference is None and not w.undo.isEnabled()
    assert not w.view.actors[0].GetVisibility()
    assert w.view.actors[1].GetProperty().GetOpacity() == pytest.approx(0.42)
    for i, mesh in scans:
        assert not mesh.stored
        actor_data = w.view.actors[i].GetMapper().GetInput()
        np.testing.assert_allclose(
            vtk_to_numpy(actor_data.GetPoints().GetData()), mesh.vertices
        )
    w.entries[0].setValue(2)
    assert not w.apply_xform.isEnabled()
    w.apply_button.click()
    w.apply_xform.click()
    assert w.state is aligned and w.reset_ai.isEnabled()
    w.undo.click()
    assert w.ai is None
    w.apply_xform.click()
    assert w.pose[0, 3] == pytest.approx(2)
    w.apply_xform.click()
    assert w.redo.isEnabled()
    w.redo.click()
    assert w.state is aligned
    w.loaded([pair()[0]])
    w.apply_xform.click()
    assert not w.undo.isEnabled() and w.state.reference is None
    np.testing.assert_array_equal(w.pose, np.eye(4))


@pytest.mark.parametrize("ext", [".stl", ".ply"])
def test_xform_ignores_standard_mesh(window, ext):
    w = window
    scans = pair()
    scans[0][1].path = scans[0][1].path.with_suffix(ext)
    w.loaded(scans)
    w.entries[0].setValue(2)
    w.apply_button.click()
    state = w.state
    w.apply_xform.click()
    assert w.state is state
    lower = scans[1][1]
    lower.path = lower.path.with_suffix(".meditMesh")
    lower.xform[1, 3] = 4
    w.loaded([scans[1]])
    assert not lower.stored
    w.apply_xform.click()
    assert lower.stored and not scans[0][1].stored
    np.testing.assert_array_equal(scans[0][1].initial, np.eye(4))


def test_pose_workflow(window, qtbot):
    w = window
    p = w.random_panel
    assert not p.batch.isEnabled()
    p.upper.click()
    p.lower.click()
    assert not p.apply.isEnabled()
    p.upper.click()
    p.lower.click()
    p.fixed.click()
    p.preset.setCurrentText("Normal")
    assert p.settings().limits == (5, 5, 5) and p.settings().degrees == 15
    p.mark.click()
    p.overlay.click()
    p.apply.click()
    trial = w.state
    np.testing.assert_allclose(matrix(w.view.actors[1]), trial.lower)
    np.testing.assert_allclose(matrix(w.view.ghost), trial.target())
    assert w.view.ghost.GetVisibility()
    w.align_button.click()
    qtbot.waitUntil(lambda: not w.busy, timeout=30000)
    l, u = w.engine.calls[0]
    np.testing.assert_allclose(l, w.meshes[1].points(trial.lower))
    np.testing.assert_allclose(u, w.meshes[0].points(trial.upper))
    assert w.pose[0, 3] == pytest.approx(trial.upper[0, 3] + 1)
    aligned = w.state
    w.entries[0].setValue(1.25)
    assert not p.apply.isEnabled()
    w.apply_numeric()
    w.reset_ai.click()
    np.testing.assert_array_equal(w.pose, aligned.upper)
    p.apply.click()
    assert w.ai is None
    np.testing.assert_array_equal(w.pose, trial.upper)
    w.undo.click()
    np.testing.assert_array_equal(w.pose, aligned.upper)
    w.redo.click()
    np.testing.assert_array_equal(w.state.lower, trial.lower)
    w.contact.click()
    qtbot.waitUntil(
        lambda: bool(w.view.bar.GetVisibility()) and not w.busy, timeout=10000
    )
    actual = vtk_to_numpy(
        w.view.actors[0].GetMapper().GetInput().GetPointData().GetScalars()
    )
    np.testing.assert_allclose(actual, distance(u, l, w.meshes[1].faces))
    w.contact.click()
    p.restore.click()
    np.testing.assert_allclose(w.pose, np.eye(4))
    np.testing.assert_allclose(w.state.lower, np.eye(4))
    p.joint.click()
    p.preset.setCurrentText("GARF Training")
    assert p.settings().recenter and not p.settings().joint
    p.apply.click()
    w.loaded([pair()[1]])
    assert not w.undo.isEnabled() and not w.view.ghost.GetVisibility()
    assert w.state.reference is None and w.state.trial is None


@pytest.mark.parametrize("randomized", [False, True])
def test_original_keeps_ai_position(window, qtbot, tmp_path, randomized):
    w = window
    original = next(b for b in w.edit.findChildren(QPushButton) if b.text() == "원본")
    original.click()
    assert not w.reset_ai.isEnabled()
    if randomized:
        w.random_panel.mark.click()
        w.random_panel.fixed.click()
        w.random_panel.apply.click()
    w.align_button.click()
    qtbot.waitUntil(lambda: not w.busy, timeout=30000)
    aligned = w.state
    assert aligned.ai is not None
    w.entries[1].setValue(2)
    w.apply_button.click()
    modified = w.pose.copy()
    original.click()
    assert w.reset_ai.isEnabled()
    np.testing.assert_array_equal(w.pose, np.eye(4))
    np.testing.assert_array_equal(w.state.lower, aligned.lower)
    assert w.state.reference is aligned.reference and w.state.trial is aligned.trial
    w.undo.click()
    np.testing.assert_array_equal(w.pose, modified)
    w.redo.click()
    np.testing.assert_array_equal(w.pose, np.eye(4))

    saved = []
    w.saved = saved.append
    w.save_to(tmp_path)
    qtbot.waitUntil(lambda: not w.busy, timeout=10000)
    data = json.loads((saved[0] / "transform.json").read_text(encoding="utf8"))
    np.testing.assert_array_equal(data["alignment"], np.eye(4))
    np.testing.assert_array_equal(data["ai"], aligned.ai)
    np.testing.assert_array_equal(data["ai_input_upper"], aligned.ai_input)
    np.testing.assert_array_equal(data["ai_correction"], aligned.correction)
    assert data["ai_seconds"] == aligned.seconds
    w.reset_ai.click()
    np.testing.assert_array_equal(matrix(w.view.actors[0]), aligned.ai)
    np.testing.assert_array_equal(matrix(w.view.actors[1]), aligned.lower)
    assert len(w.engine.calls) == 1
    w.loaded([pair()[0]])
    assert not w.reset_ai.isEnabled()


def test_batch_and_cancel(window, qtbot, tmp_path):
    w = window
    p = w.random_panel
    p.mark.click()
    p.fixed.click()
    p.seed.setValue(17)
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
    p.mark.click()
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
