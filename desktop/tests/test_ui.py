from pathlib import Path

import numpy as np
import trimesh

from mesh_io import Mesh
from ui.window import MainWindow


def pair():
    obj = trimesh.creation.icosphere(subdivisions=2, radius=18)
    return [
        (
            i,
            Mesh(
                Path(str(i) + ".stl"),
                np.array(obj.vertices) + [0, 18 - i * 36, 0],
                np.array(obj.faces),
            ),
        )
        for i in range(2)
    ]


def test_view(qtbot):
    w = MainWindow()
    qtbot.addWidget(w)
    w.show()
    w.view.Initialize()
    w.loaded(pair())
    assert w.windowTitle().startswith("MEDIT Bite Assembly 1.2.0")
    w.shows[0].toggle()
    assert not w.view.actors[0].GetVisibility()
    w.alphas[1].setValue(37)
    assert w.view.actors[1].GetProperty().GetOpacity() == 0.37
    w.view.fit("정면")
    qtbot.wait(80)
    w.close()
