"""Contact refinement: reference parity, failure fallback, GT isolation and export."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import refinement
from core.pipeline import sample_pair
from core.random_transform import Settings
from core.session import PoseState
from inference.garf_ts import Prediction
from mesh_io import load
from mesh_io.exporter import export_files
from refinement import contact
from tests.test_ui import pair

ROOT = Path(__file__).resolve().parents[2]
PARAMS = refinement.METHODS["w07_a15_lp"].params


def surfaces(seed=3, n=4000):
    """Two wavy sheets 0.4 mm apart (mandible below, maxilla above)."""
    rng = np.random.default_rng(seed)
    xy = rng.uniform(-20, 20, (n, 2))
    z = np.sin(xy[:, 0] / 4) + 0.5 * np.cos(xy[:, 1] / 3)
    gx, gy = np.cos(xy[:, 0] / 4) / 4, -0.5 * np.sin(xy[:, 1] / 3) / 3
    normals = np.stack([-gx, -gy, np.ones(n)], 1)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    lower = np.c_[xy, z]
    xy2 = rng.uniform(-20, 20, (n, 2))
    upper = np.c_[xy2, np.sin(xy2[:, 0] / 4) + 0.5 * np.cos(xy2[:, 1] / 3) + 0.4]
    return upper, lower, normals


def offset(deg, mm, seed=1):
    rng = np.random.default_rng(seed)
    a = np.eye(4)
    axis = rng.normal(size=3)
    a[:3, :3] = Rotation.from_rotvec(
        np.deg2rad(deg) * axis / np.linalg.norm(axis)
    ).as_matrix()
    a[:3, 3] = rng.normal(size=3) * mm
    return a


def test_matches_research_reference(monkeypatch):
    if not (ROOT / "bitedata/refine.py").is_file():
        pytest.skip("research reference unavailable")
    monkeypatch.syspath_prepend(str(ROOT))
    from bitedata import refine as reference

    up, lp, ln = surfaces()
    for deg, mm in [(0, 0), (2, 0.5), (6, 1.5)]:
        a0 = offset(deg, mm)
        ours = contact.refine(up, lp, ln, a0, **PARAMS)
        theirs = reference.refine(up, lp, ln, a0, **PARAMS)
        np.testing.assert_array_equal(ours[0], theirs[0])
        assert ours[1] == theirs[1]
        assert contact.occlusion_stats(
            up, lp, ln, ours[0]
        ) == reference.occlusion_stats(up, lp, ln, ours[0])
    assert {**reference.DEFAULTS} == contact.DEFAULTS


def test_frame_invariance():
    """Maxilla samples in the loaded frame with a full pose = GT-frame formulation."""
    up, lp, ln = surfaces()
    a0 = offset(3, 1.0)
    g = offset(70, 30, seed=9)  # loaded frame → GT frame of the maxilla
    loaded = (up - g[:3, 3]) @ g[:3, :3]  # g⁻¹ applied
    a, _ = contact.refine(up, lp, ln, a0, **PARAMS)
    b, _ = contact.refine(loaded, lp, ln, a0 @ g, **PARAMS)
    np.testing.assert_allclose(b, a @ g, atol=1e-9)


def test_run_statuses(monkeypatch):
    up, lp, ln = surfaces()
    ok = refinement.run("w07_a15_lp", up, lp, ln, offset(2, 0.5))
    assert ok.status == "ok" and ok.usable and ok.info["iters"] > 1
    far = np.eye(4)
    far[2, 3] = 50
    unchanged = refinement.run("w07_a15_lp", up, lp, ln, far)
    assert unchanged.status == "unchanged"
    np.testing.assert_array_equal(unchanged.pose, far)
    bad = np.eye(4)
    bad[:3, :3] *= 2
    assert refinement.run("w07_a15_lp", up, lp, ln, bad).status == "failed"
    nan = up.copy()
    nan[0] = np.nan
    assert refinement.run("w07_a15_lp", nan, lp, ln, np.eye(4)).status == "failed"
    assert refinement.run("missing", up, lp, ln, np.eye(4)).status == "failed"

    def broken(*args, **kwargs):
        a = np.eye(4)
        a[0, 0] = np.inf
        return a, {
            "iters": 1,
            "energy0": 1.0,
            "energy1": 1.0,
            "n_near0": 9,
            "n_near1": 9,
        }

    monkeypatch.setattr(contact, "refine", broken)
    failed = refinement.run("w07_a15_lp", up, lp, ln, np.eye(4))
    assert (
        failed.status == "failed" and failed.pose is None and "AI 결과" in failed.reason
    )
    json.dumps(failed.record(), allow_nan=False)


class Counting:
    """Fake engine: returns a fixed correction and counts model calls."""

    def __init__(self, t):
        self.t = t
        self.calls = 0

    def align(self, lp, ln, up, un, report):
        self.calls += 1
        report(50, "테스트")
        return Prediction(self.t, "cpu", 0.01, self.calls == 1)


def touching():
    upper, lower = [m for _, m in pair()]
    return upper, lower


def test_pipeline_choice_isolation_and_export(tmp_path, monkeypatch):
    upper, lower = touching()
    t = np.eye(4)
    t[1, 3] = -0.7  # pushes the maxilla 0.7 mm into the mandible
    engine = Counting(t)
    centers = np.stack([m.pair()[0].mean(0) for m in (upper, lower)])
    base = PoseState()
    result = base.infer(engine, upper, lower, lambda *_: None)
    assert engine.calls == 1 and result.choice == "refined"
    assert result.refinement.status == "ok"
    np.testing.assert_array_equal(result.upper, result.refinement.pose)
    np.testing.assert_array_equal(result.ai, t)
    m = result.run.metrics
    assert m["refined"]["pen03_frac"] <= m["ai"]["pen03_frac"]

    # Ground truth never reaches the refiner: same result with an arbitrary reference.
    gt = PoseState().randomize(Settings(lower=True), 4, centers).mark_reference()
    gt = replace(gt, upper=np.eye(4), lower=np.eye(4))
    assert not np.allclose(gt.target(), np.eye(4))
    with_gt = gt.infer(engine, upper, lower, lambda *_: None)
    np.testing.assert_array_equal(with_gt.refinement.pose, result.refinement.pose)

    # Switching between stored results never calls the model.
    calls = engine.calls
    for choice in ("input", "ai", "refined", "ai"):
        result = result.select(choice)
        np.testing.assert_array_equal(result.upper, result.result(choice))
    assert engine.calls == calls

    # Saved mesh = selected result (+ manual edit); JSON records both results.
    moved = result.upper.copy()
    moved[0, 3] += 0.25
    edited = replace(result, upper=moved)
    out = export_files(tmp_path, "ply", lower, upper, edited)
    data = json.loads((out / "transform.json").read_text(encoding="utf8"))
    assert data["selected"] == "ai" and data["app"]["version"] == "1.2.0"
    assert (
        data["model"]["sha256"].startswith("39d289cf")
        and data["run"]["device"] == "cpu"
    )
    assert data["refinement"]["status"] == "ok"
    assert data["refinement"]["method"] == "w07_a15_lp"
    np.testing.assert_allclose(data["manual_base"], result.ai)
    np.testing.assert_allclose(np.array(data["manual"]) @ result.ai, moved, atol=1e-12)
    np.testing.assert_allclose(data["refined"], result.refinement.pose)
    np.testing.assert_allclose(data["final"], moved @ upper.initial)
    saved = load(out / "maxilla_aligned.ply").vertices
    np.testing.assert_allclose(saved, upper.points(moved @ upper.initial), atol=1e-4)
    for key in ("sampling_s", "ai_s", "refine_s", "total_s"):
        assert data["run"]["timing"][key] >= 0

    # A failed refinement keeps the AI pose and explains why.
    monkeypatch.setattr(
        refinement.METHODS["w07_a15_lp"].__class__,
        "__call__",
        lambda self, *a, **k: (_ for _ in ()).throw(RuntimeError("시험 오류")),
    )
    failed = base.infer(engine, upper, lower, lambda *_: None)
    assert failed.choice == "ai" and failed.refinement.status == "failed"
    np.testing.assert_array_equal(failed.upper, t)
    assert "시험 오류" in failed.refinement.reason
    assert failed.result("refined") is None
    with pytest.raises(ValueError):
        failed.select("refined")
    off = base.infer(engine, upper, lower, lambda *_: None, None)
    assert off.refinement.status == "off" and off.choice == "ai"


def test_refine_only_matches_pipeline():
    from core.pipeline import refine_only

    upper, lower = touching()
    t = np.eye(4)
    t[1, 3] = -0.7
    state = PoseState().infer(Counting(t), upper, lower, lambda *_: None, None)
    refined, metrics = refine_only(upper, lower, state.ai, state.lower)
    later = state.with_refinement(refined, metrics)
    direct = PoseState().infer(Counting(t), upper, lower, lambda *_: None)
    np.testing.assert_array_equal(later.upper, direct.upper)
    assert (
        later.choice == "refined"
        and later.run.metrics["refined"] == direct.run.metrics["refined"]
    )


def test_samples_are_pose_independent():
    upper, lower = touching()
    a = sample_pair(lower, upper)
    b = sample_pair(lower, upper)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x.points, y.points)
        np.testing.assert_array_equal(x.ids, y.ids)
        assert len(x.points) == 8192 and len(np.unique(x.ids)) == 2500
