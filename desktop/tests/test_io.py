import csv
import json
from pathlib import Path

import numpy as np
import pytest
import trimesh

from mesh_io import Mesh, load, validate
from mesh_io.exporter import export_files


@pytest.mark.parametrize("ext", ["stl", "ply"])
def test_export(tmp_path, ext):
    path = tmp_path / f"테스트 파일.{ext}"
    trimesh.creation.icosphere(subdivisions=1, radius=30).export(path)
    m = load(path)
    t = np.eye(4)
    t[:3, 3] = [10, 2, -10]
    out = export_files(tmp_path, ext, m, m, t, None)
    j = json.loads((out / "transform.json").read_text(encoding="utf8"))
    new = load(out / f"maxilla_aligned.{ext}")
    from scipy.spatial import cKDTree

    assert cKDTree(new.vertices).query(m.points(np.array(j["final"])))[0].max() < 1e-5
    assert out != export_files(tmp_path, ext, m, m, t, None)


def test_invalid(tmp_path):
    p = tmp_path / "empty.stl"
    p.touch()
    with pytest.raises(ValueError, match="빈 파일"):
        load(p)
    for v, f in [
        (np.eye(3), [[0, 0, 0]]),
        (np.eye(3), [[1, 2, 3]]),
        (np.full((3, 3), np.inf), [[0, 1, 2]]),
    ]:
        with pytest.raises(ValueError):
            validate(Mesh(p, v, np.array(f)))
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, -1, 0]], float)
    m = validate(Mesh(p, v, np.array([[0, 1, 2], [0, 1, 3], [0, 1, 4]])))
    assert any("비매니폴드" in w for w in m.warnings)


def case_paths():
    root = Path(__file__).resolve().parents[2] / "data"
    if not (root / "Scan for Labs Scan data").is_dir():
        pytest.skip("local test data unavailable")
    with (root / "eda_out/clean_all/training_sets.csv").open(encoding="utf-8-sig") as f:
        row = next(csv.DictReader(f))
    case = next((root / "Scan for Labs Scan data").iterdir()) / row["set"]
    return [case / row[k + "_file"] for k in ("lower", "upper")]


def test_real_medit():
    for path in case_paths():
        m = load(path)
        assert len(m.faces) > 0 and m.stored
        np.testing.assert_allclose(m.initial, m.xform)
        np.testing.assert_allclose(m.pair()[0], m.points(m.xform))
        m.stored = False
        np.testing.assert_allclose(m.pair()[0], m.vertices)
