import numpy as np
import pytest

from inference.engine import Cancelled, Engine


def test_fallback_and_cancel(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert Engine().device == "cpu"
    engine = Engine("cuda")
    attempts = []

    def predict(sample, progress):
        attempts.append(engine.device)
        if engine.device == "cuda":
            raise torch.cuda.OutOfMemoryError("test")
        return sample.lower @ np.linalg.inv(sample.upper)

    monkeypatch.setattr(engine, "predict", predict)
    mesh = (np.eye(3), np.array([[0, 1, 2]]))
    np.testing.assert_allclose(engine.align(mesh, mesh), np.eye(4), atol=1e-10)
    assert attempts == ["cuda", "cpu"]

    def cancel(*args):
        raise Cancelled()

    with pytest.raises(Cancelled):
        engine.align(mesh, mesh, cancel)


def test_source_sampling_and_poses(monkeypatch):
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    if not (root / "bitedata").exists():
        pytest.skip("Original preprocessing unavailable")
    monkeypatch.syspath_prepend(str(root))
    from bitedata.poses import sample_pair
    from bitedata.sampling import sample_surface

    from inference.preprocessing import prepare

    mesh = (np.eye(3) * 40, np.array([[0, 1, 2]]))
    rng = np.random.default_rng(0)
    z = {}
    for jaw in ("lower", "upper"):
        z[jaw + "_full_p"], z[jaw + "_full_n"] = sample_surface(*mesh, 8192, rng)
    pair = sample_pair(z, np.random.default_rng(0), 2500, cut_prob=0.0)
    sample = prepare(mesh, mesh)
    np.testing.assert_allclose(sample.lower, pair["N_ref"])
    np.testing.assert_allclose(sample.upper, pair["N_src"])
    for i, key in enumerate(("ref", "src")):
        p = pair[key + "_points"].astype(float)
        p -= p.mean(0)
        np.testing.assert_allclose(
            sample.xyz[i * 2500 : (i + 1) * 2500], p / np.abs(p).max(), atol=1e-6
        )
        np.testing.assert_allclose(
            sample.normals[i * 2500 : (i + 1) * 2500], pair[key + "_normals"], atol=1e-6
        )
