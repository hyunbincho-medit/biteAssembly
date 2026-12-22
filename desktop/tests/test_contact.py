import json
from dataclasses import replace

import numpy as np
import trimesh

from tests.test_ui import pair
from ui.window import MainWindow
from visualization.geometry import distance


def test_triangle():
    """E013: the sign follows the target normal (+z here); behind it is penetration."""
    points = np.array([[0.2, 0.2, 0.123], [0.2, 0.2, -0.314], [0.2, 0.2, 0.0]])
    v = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]])
    np.testing.assert_allclose(
        distance(points, v, np.array([[0, 1, 2]])), [0.123, -0.314, 0.0], atol=1e-9
    )


def test_sphere_penetration():
    sphere = trimesh.creation.icosphere(subdivisions=5, radius=10)
    points = np.array([[0, 0, 10.5], [0, 0, 9.7], [0, 0, 7.0], [12, 0, 0]])
    d = distance(points, np.array(sphere.vertices), np.array(sphere.faces))
    np.testing.assert_allclose(d, [0.5, -0.3, -3.0, 2.0], atol=0.02)


def save(w, qtbot, folder):
    done = []
    w.saved = done.append
    w.save_to(folder)
    qtbot.waitUntil(lambda: not w.busy, timeout=10000)
    return done[0]


def test_random_input_export(qtbot, tmp_path):
    """E016: the analysis panel is gone; the random input pair is saved by default."""
    from mesh_io import load

    w = MainWindow()
    qtbot.addWidget(w)
    w.show()
    w.view.Initialize()
    w.loaded(pair())
    assert not hasattr(w, "contact") and not hasattr(w.view, "bar")
    assert w.save_inputs.isChecked() and w.save_inputs.isEnabled()
    # No random transform yet: nothing to add.
    out = save(w, qtbot, tmp_path / "a")
    data = json.loads((out / "transform.json").read_text(encoding="utf8"))
    assert data["random_input"] == {"saved": False, "reason": "no random transform"}
    assert sorted(f.name for f in out.iterdir()) == [
        "mandible.stl",
        "maxilla_aligned.stl",
        "transform.json",
    ]
    p = w.random_panel
    p.fixed.click()
    p.lower.click()  # move both jaws
    p.apply.click()
    start = w.state.trial.start
    moved = w.pose.copy()
    moved[1, 3] -= 1  # current pose differs from the random input
    w.record(replace(w.state, upper=moved))
    w.format.setCurrentText("PLY")
    out = save(w, qtbot, tmp_path / "b")
    data = json.loads((out / "transform.json").read_text(encoding="utf8"))
    assert data["random_input"]["saved"]
    upper, lower = w.meshes
    for name, mesh, t in (
        ("maxilla_input", upper, start.upper),
        ("mandible_input", lower, start.lower),
    ):
        saved = load(out / f"{name}.ply")
        np.testing.assert_allclose(saved.vertices, mesh.points(t), atol=1e-5)
        np.testing.assert_allclose(data["random_input"][name]["final"], t)
    aligned = load(out / "maxilla_aligned.ply")
    np.testing.assert_allclose(aligned.vertices, upper.points(moved), atol=1e-5)
    w.save_inputs.click()
    out = save(w, qtbot, tmp_path / "c")
    data = json.loads((out / "transform.json").read_text(encoding="utf8"))
    assert data["random_input"] == {"saved": False, "reason": "not requested"}
    assert not (out / "maxilla_input.ply").exists()
    w.close()
