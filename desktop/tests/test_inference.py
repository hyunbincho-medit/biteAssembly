import os
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from inference.preprocessing import prepare
from inference.sampling import sample_surface


def test_sample_surface():
    vertices = np.eye(3)
    p, n = sample_surface(
        vertices, np.array([[0, 1, 2], [0, 0, 0]]), 8192, np.random.default_rng(7)
    )
    np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
    np.testing.assert_allclose(n, 1 / np.sqrt(3), atol=1e-6)


def test_coordinates_roundtrip():
    mesh = (np.eye(3), np.array([[0, 1, 2]]))
    s = prepare(mesh, mesh)
    t = s.lower @ np.linalg.inv(s.upper)
    rot = Rotation.from_matrix(t[:3, :3])
    pose = np.r_[
        t[:3, 3] - s.centers[0] + rot.apply(s.centers[1]), rot.as_quat()[[3, 0, 1, 2]]
    ]
    np.testing.assert_allclose(s.to_mm(s.matrix(pose)), np.eye(4), atol=1e-9)
    np.testing.assert_array_equal(prepare(mesh, mesh).xyz, s.xyz)


@pytest.mark.parametrize("variant", ["full", "cut"])
@pytest.mark.parametrize("device", ["cuda", "cpu"])
def test_reference(variant, device):
    path = Path(os.getenv("GARF_REFERENCE", "../.garf-validation/reference.npz"))
    if not path.is_file():
        pytest.skip("See README for the original GARF CUDA fixture")
    import torch

    from inference.engine import Engine
    from tools.compare_inference import compare

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    deg, mm, rmse = compare(Engine(device), path, variant)
    assert deg <= 0.1 and mm <= 0.05 and rmse <= 0.1
