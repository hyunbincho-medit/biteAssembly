import numpy as np

from tests.test_ui import pair
from ui.window import MainWindow
from visualization.geometry import distance


def test_triangle():
    points = np.array([[0.2, 0.2, 0.123], [0.2, 0.2, -0.314], [0.2, 0.2, 0.0]])
    v = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]])
    np.testing.assert_allclose(
        distance(points, v, np.array([[0, 1, 2]])), [0.123, 0.314, 0.0], atol=1e-9
    )


def test_report(qtbot, tmp_path):
    w = MainWindow()
    qtbot.addWidget(w)
    w.show()
    w.view.Initialize()
    w.loaded(pair())
    done = []
    w.saved = done.append
    w.contact.setChecked(True)
    for i in (0, 1):
        w.side.setCurrentIndex(i)
        qtbot.waitUntil(
            lambda: bool(w.view.bar.GetVisibility()) and not w.busy, timeout=10000
        )
        assert w.view.actors[i].GetMapper().GetScalarVisibility()
    w.entries[1].setValue(-1)
    assert not w.save.isEnabled()
    w.apply_numeric()
    qtbot.waitUntil(
        lambda: bool(w.view.bar.GetVisibility()) and not w.busy, timeout=10000
    )
    w.save_to(tmp_path)
    qtbot.waitUntil(lambda: not w.busy, timeout=10000)
    assert (done[0] / "transform.json").exists()
    w.close()
