import numpy as np
from PySide6.QtCore import QTimer

from mesh_io import load
from tests.test_io import case_paths
from ui.window import MainWindow


def test_real_alignment(qtbot):
    w = MainWindow()
    qtbot.addWidget(w)
    w.show()
    w.view.Initialize()
    lower, upper = [load(p) for p in case_paths()]
    for m in [lower, upper]:
        m.warnings = []
    w.use_gt.setChecked(False)
    w.loaded([(0, upper), (1, lower)])
    assert upper.stored and lower.stored and w.state.reference is None
    errors = []
    w.error = errors.append
    ticks = []
    timer = QTimer(w)
    timer.timeout.connect(lambda: ticks.append(1))
    timer.start(100)
    w.align()
    assert w.busy
    qtbot.waitUntil(lambda: not w.busy, timeout=240000)
    assert not errors, errors
    assert w.ai is not None and len(ticks) > 1
    assert np.isclose(np.linalg.det(w.ai[:3, :3]), 1)
    saved = w.pose.copy()
    w.align()
    w.cancel_align()
    qtbot.waitUntil(lambda: not w.busy, timeout=15000)
    np.testing.assert_array_equal(saved, w.pose)
    w.close()
