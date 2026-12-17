import numpy as np
from PySide6.QtCore import QPointF, Qt

from tests.test_ui import pair
from ui.window import MainWindow


class Pointer:
    def __init__(self, pos):
        self.pos = QPointF(*pos)

    def position(self):
        return self.pos

    def button(self):
        return Qt.MouseButton.LeftButton

    def modifiers(self):
        return Qt.KeyboardModifier.NoModifier


def test_edits(qtbot):
    w = MainWindow()
    qtbot.addWidget(w)
    w.show()
    w.view.Initialize()
    w.loaded(pair())
    w.entries[0].setValue(1.25)
    w.entries[5].setValue(90)
    w.apply_numeric()
    g = w.view.gizmo
    np.testing.assert_allclose(g.pivot, g.center + [1.25, 0, 0], atol=1e-8)
    t = w.pose.copy()
    w.travel(-1)
    np.testing.assert_allclose(w.pose, np.eye(4))
    w.travel(1)
    np.testing.assert_allclose(w.pose, t)
    w.handle.setChecked(True)
    w.view.fit("정면")
    for i, j in [(0, 1), (5, 10)]:
        start = g.project(g.pivot + g.coords[i][j])
        assert g.press(Pointer(start))
        assert g.drag[0] == i
        g.move(Pointer(start + g.drag[2] * 5))
        g.release()
    assert np.isclose(g.pivot[0], 6.25)
    assert np.isclose(w.pose[0, 0], np.cos(np.deg2rad(95)))
    np.testing.assert_allclose(w.pose[:3, :3].T @ w.pose[:3, :3], np.eye(3), atol=1e-9)
    w.close()
