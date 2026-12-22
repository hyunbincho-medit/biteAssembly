"""Independent geometry checks for displayed, evaluated and exported coordinates."""

import json
from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from core.evaluation import Geometry
from core.pipeline import sample_pair
from core.random_transform import Settings
from core.session import PoseState
from inference.garf_ts import Prediction
from mesh_io import load
from mesh_io.exporter import export_files
from tests.test_ui import pair
from visualization.geometry import distance

CENTERS = np.array([[31.0, -25.0, 19.0], [-4.0, 22.0, 85.0]])


def transform(matrix, points):
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def test_default_moves_maxilla_only():
    config = Settings()
    assert config.upper and not config.lower and not config.joint
    a, b = config.matrices(5, *CENTERS)
    assert not np.allclose(a, np.eye(4))
    np.testing.assert_array_equal(b, np.eye(4))
    base = PoseState().mark_reference()
    moved = base.randomize(config, 5, CENTERS)
    np.testing.assert_array_equal(moved.lower, base.lower)
    # Same seed, same upper stream as the two-jaw setting (independent streams).
    both = replace(config, lower=True).matrices(5, *CENTERS)
    np.testing.assert_array_equal(both[0], a)
    lower_only = Settings(upper=False, lower=True).matrices(5, *CENTERS)
    np.testing.assert_array_equal(lower_only[0], np.eye(4))
    np.testing.assert_array_equal(lower_only[1], both[1])


@pytest.mark.parametrize("mode", ["full", "limited", "none"])
def test_bounds_and_replay(mode):
    config = Settings(mode, 12, (0, 2, 8), lower=True)
    for seed in [0, 1, 2147483647]:
        a, b = config.matrices(seed, *CENTERS)
        assert not np.allclose(a, b)
        for matrix, center in zip((a, b), CENTERS):
            rotation = matrix[:3, :3]
            assert np.linalg.det(rotation) == pytest.approx(1)
            np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)
            if mode != "full":
                limit = 0 if mode == "none" else 12
                assert np.degrees(Rotation.from_matrix(rotation).magnitude()) <= limit
            assert (
                np.abs(transform(matrix, center) - center)
                <= np.array(config.limits) + 1e-12
            ).all()
        for key, expected in [("upper", b), ("lower", a)]:
            m = replace(config, **{key: False}).matrices(seed, *CENTERS)
            np.testing.assert_array_equal(m[key == "lower"], np.eye(4))
            np.testing.assert_array_equal(m[key == "upper"], expected)
        first = PoseState().randomize(config, seed, CENTERS)
        repeat = first.randomize(config, seed, CENTERS)
        np.testing.assert_array_equal(first.upper, repeat.upper)
        np.testing.assert_array_equal(first.lower, repeat.lower)


@pytest.mark.parametrize(
    "options",
    [
        {"upper": False, "lower": False},
        {"joint": True, "lower": False},
        {"limits": (-1, 1, 1)},
        {"limits": (1, np.nan, 5)},
        {"degrees": 181},
        {"rotation": "bad"},
    ],
)
def test_invalid(options):
    with pytest.raises(ValueError):
        Settings(**options)


def test_reference_and_rigid_pair():
    config = Settings(recenter=True, lower=True)
    base = PoseState().randomize(config, 7, CENTERS)
    with pytest.raises(ValueError):
        base.target()
    for m, c in zip((base.upper, base.lower), CENTERS):
        assert np.max(np.abs(transform(m, c))) <= 10
    ref = base.mark_reference()
    both = ref.randomize(Settings(joint=True, lower=True), 2, CENTERS)
    np.testing.assert_allclose(both.target(), both.upper, atol=1e-12)
    independent = both.randomize(Settings(lower=True), 3, CENTERS)
    trial = independent.trial
    correction = trial.delta.lower @ np.linalg.inv(trial.delta.upper)
    np.testing.assert_allclose(
        correction @ independent.upper, independent.target(), atol=1e-12
    )
    restored = independent.restore_reference()
    np.testing.assert_array_equal(restored.lower, base.lower)
    np.testing.assert_array_equal(restored.upper, base.upper)
    assert restored.trial is None


def test_geometry_matches_all_vertices():
    cloud = np.random.default_rng(4).normal(size=(350, 3)) * [1, 3, 4] + CENTERS[0]
    a, b = Settings(lower=True).matrices(12, *CENTERS)
    diff = transform(a, cloud) - transform(b, cloud)
    metrics = Geometry.from_points(cloud).errors(a, b)
    assert metrics["rmse_mm"] == pytest.approx(np.sqrt((diff**2).sum(1).mean()))
    assert metrics["center_mm"] == pytest.approx(np.linalg.norm(diff.mean(0)))
    assert metrics["rotation_deg"] == pytest.approx(
        np.rad2deg(np.arccos((np.trace(a[:3, :3].T @ b[:3, :3]) - 1) / 2))
    )


@pytest.mark.parametrize("ext", ["stl", "ply"])
def test_ai_frame_and_export(tmp_path, ext):
    upper, lower = [m for _, m in pair()]
    for i, mesh in enumerate((upper, lower)):
        mesh.stored = True
        mesh.scale = i + 1.5
        mesh.xform = Settings(lower=True).matrices(18, *CENTERS)[i]
    centers = np.stack([mesh.pair()[0].mean(0) for mesh in (upper, lower)])
    state = PoseState().mark_reference().randomize(Settings(lower=True), 0, centers)
    correction = state.target() @ np.linalg.inv(state.upper)
    samples = sample_pair(lower, upper)

    class Perfect:
        def align(self, lp, ln, up, un, report):
            for (points, normals), s, mesh, t in [
                ((lp, ln), samples[0], lower, state.lower),
                ((up, un), samples[1], upper, state.upper),
            ]:
                # Scale, stored xform and scene pose are each applied exactly once.
                world = transform(t @ mesh.initial, mesh.vertices)
                assert distance(points, world, mesh.faces).max() < 1e-4
                np.testing.assert_allclose(
                    points, transform(t, s.points[s.ids]), atol=1e-9
                )
                np.testing.assert_allclose(
                    np.linalg.norm(normals, axis=1), 1, atol=1e-6
                )
            return Prediction(correction, "cpu", 0.0, True)

    result = state.infer(Perfect(), upper, lower, lambda *_: None, None)
    assert result.refinement.status == "off" and result.choice == "ai"
    np.testing.assert_allclose(result.upper, result.lower, atol=1e-12)
    moved = result.upper.copy()
    moved[2, 3] += 1
    result = replace(result, upper=moved)
    out = export_files(tmp_path, ext, lower, upper, result)
    data = json.loads((out / "transform.json").read_text(encoding="utf8"))
    assert data["random"]["seed"] == 0
    assert data["evaluation"]["ai"]["rmse_mm"] < 1e-10
    assert data["evaluation"]["current"]["rmse_mm"] == pytest.approx(1)
    np.testing.assert_allclose(
        np.array(data["ai_correction"]) @ data["ai_input_upper"], result.ai
    )
    for key, label, mesh, t in [
        ("final", "maxilla_aligned", upper, result.upper),
        ("mandible_final", "mandible", lower, result.lower),
    ]:
        expected = t @ mesh.initial
        np.testing.assert_allclose(data[key], expected)
        actual = load(out / f"{label}.{ext}").vertices
        assert cKDTree(actual).query(mesh.points(expected))[0].max() < 2e-5
