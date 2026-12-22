"""T-021 E007/E014: capture the themed window at several Qt scale factors (synthetic meshes only).

Windows desktop session, repository root:
  python tasks/T-021/scripts/screens.py desktop/build/t021/e007 1 1.25 1.5 2
Each scale runs in its own process (QT_SCALE_FACTOR must be set before QApplication).
"""

import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


def capture(out: Path, scale: str) -> None:
    sys.path.insert(0, str(REPO / "desktop"))
    import numpy as np
    import trimesh
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from inference.garf_ts import idle
    from mesh_io import Mesh
    from ui.style import apply_theme
    from ui.window import MainWindow

    app = QApplication(sys.argv)
    apply_theme(app)
    w = MainWindow()
    geo = app.primaryScreen().availableGeometry()
    w.resize(min(1440, int(geo.width() * 0.93)), min(920, int(geo.height() * 0.9)))
    w.move(geo.topLeft())
    w.show()
    w.view.Initialize()

    def shot(name):
        for _ in range(5):
            app.processEvents()
        QTest.qWait(250)
        w.raise_()
        w.activateWindow()
        img = w.screen().grabWindow(w.winId())  # this window only
        img.save(str(out / f"scale{scale}_{name}.png"))

    print("devicePixelRatio", w.devicePixelRatioF(), "logical", w.width(), w.height(), flush=True)
    shot("empty")
    obj = trimesh.creation.icosphere(subdivisions=4, radius=18)
    obj.apply_scale([1.4, 0.45, 1.0])
    meshes = [
        (i, Mesh(Path(f"{'upper' if i == 0 else 'lower'}.stl"), np.array(obj.vertices) + [0, 8.5 - 17 * i, 0], np.array(obj.faces)))
        for i in range(2)
    ]
    w.loaded(meshes)
    p = w.random_panel  # E014: the loaded positions are GT automatically
    p.fixed.setChecked(True)
    p.preset.setCurrentText("Normal")
    p.randomize()
    if os.environ.get("T021_FAKE"):
        # No CUDA work: return the GT correction with an offset (theme check only).
        # E014 uses T021_FAKE_OFFSET=1.0, which makes the AI result penetrate by ~0.2 mm.
        from inference.garf_ts import Prediction

        t = w.state.target() @ np.linalg.inv(w.state.upper)
        t[1, 3] -= float(os.environ.get("T021_FAKE_OFFSET", "0.6"))

        class Fake:
            calls = 0

            def align(self, *args):
                return Prediction(t, "cuda", 1.61, False)

        engine = w.engine = Fake()
        w.mode = "auto"
    else:
        engine = w.engine_for("auto")
    state = w.state.infer(engine, meshes[0][1], meshes[1][1], idle, w.method())
    w.record(state, fit=True)
    w.show_model_status()
    toggle = next(b for b in w.findChildren(type(w.align_button)) if b.objectName() == "toggle")
    toggle.setChecked(True)
    w.contact.setChecked(True)
    QTest.qWait(1500)
    shot("aligned")
    # Scroll the side panel to the AI group and comparison panel.
    from PySide6.QtWidgets import QScrollArea

    w.findChild(QScrollArea).ensureWidgetVisible(w.compare, 0, 30)
    shot("compare")
    # Hover over the primary button, focus on the device box.
    w.findChild(QScrollArea).ensureWidgetVisible(w.align_button, 0, 200)
    QTest.mouseMove(w.align_button, QPoint(10, 10))
    w.device.setFocus(Qt.FocusReason.TabFocusReason)
    shot("hover_focus")
    # E014: GT result and the signed (penetration) map on the AI result.
    w.compare.buttons["gt"].click()
    w.findChild(QScrollArea).ensureWidgetVisible(w.compare, 0, 30)
    QTest.qWait(1500)
    shot("gt")
    w.compare.buttons["ai"].click()
    w.side.setCurrentIndex(1)
    w.findChild(QScrollArea).ensureWidgetVisible(w.map_box, 0, 30)
    w.shows[0].setChecked(False)  # look at the mandible's occlusal side from above
    w.view.fit("위")
    QTest.qWait(4000)
    shot("penetration")
    print("status", w.statusBar().currentMessage(), flush=True)
    w.close()


if __name__ == "__main__":
    out = (REPO / sys.argv[1]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if os.environ.get("T021_CHILD"):
        capture(out, sys.argv[2])
    else:
        for scale in sys.argv[2:]:
            env = dict(os.environ, QT_SCALE_FACTOR=scale, T021_CHILD="1")
            subprocess.run([sys.executable, __file__, sys.argv[1], scale], env=env, check=True, timeout=600)
            print("captured", scale, flush=True)
