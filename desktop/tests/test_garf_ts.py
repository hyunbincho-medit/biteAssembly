"""TorchScript engine: device selection, model checks, fallback and T-018 parity."""

import os
from pathlib import Path

import numpy as np
import pytest

from inference import garf_ts
from inference.garf_ts import (
    INITIAL,
    MODEL,
    DeviceError,
    Engine,
    InvalidOutput,
    ModelError,
    rigid_error,
    synthetic_jaw,
)

ROOT = Path(__file__).resolve().parents[2]
SAMPLE = Path(os.getenv("T018_SAMPLE", ROOT / "GARF/runs/torchscript/t015_e006/sample"))


class FakeModule:
    """Stands in for torch.jit.load: records calls, returns a fixed transform."""

    def __init__(self, device, output=None, fail_on=()):
        self.device = device
        self.output = np.eye(4) if output is None else output
        self.fail_on = fail_on
        self.calls = []

    def eval(self):
        return self

    def __call__(self, lp, ln, up, un, k, steps, initial, osi):
        import torch

        self.calls.append((lp.device.type, k, steps, osi, initial.cpu().numpy()))
        if lp.device.type in self.fail_on:
            raise torch.cuda.OutOfMemoryError("test")
        t = torch.as_tensor(self.output, dtype=torch.float64)[None]
        return t.to(lp.device)


@pytest.fixture
def fake(monkeypatch):
    import torch

    modules = []

    def load(path, map_location):
        m = FakeModule(map_location, *fake.config)
        modules.append(m)
        return m

    fake.config = ()
    fake.modules = modules
    monkeypatch.setattr(torch.jit, "load", load)
    return fake


def inputs():
    p, n = synthetic_jaw()
    return p, n, p + [0, 0, 10], n


def test_missing_and_damaged_model(tmp_path):
    with pytest.raises(ModelError, match="찾을 수 없습니다"):
        Engine("cpu", tmp_path / "none.pt").align(*inputs())
    bad = tmp_path / "garf_ts.pt"
    bad.write_bytes(b"not a model")
    with pytest.raises(ModelError, match="손상"):
        Engine("cpu", bad).align(*inputs())
    # Hash check disabled: the loader error is still reported as a model error.
    with pytest.raises(ModelError, match="불러오지"):
        Engine("cpu", bad, verify=False).align(*inputs())


def test_device_selection(fake, monkeypatch, tmp_path):
    import torch

    path = tmp_path / "m.pt"
    path.write_bytes(b"x")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert Engine("auto", path, verify=False).resolve() == "cpu"
    with pytest.raises(DeviceError):
        Engine("cuda", path, verify=False).align(*inputs())
    e = Engine("cpu", path, verify=False)
    r = e.align(*inputs())
    assert r.device == "cpu" and r.first_call and r.load_seconds is not None
    r = e.align(*inputs())
    assert not r.first_call and r.load_seconds is None
    call = fake.modules[0].calls[0]
    assert call[1:4] == (1, 20, True)
    np.testing.assert_array_equal(call[4], INITIAL)
    with pytest.raises(ValueError):
        Engine("gpu")


def test_auto_falls_back_to_cpu(fake, monkeypatch, tmp_path):
    import torch

    path = tmp_path / "m.pt"
    path.write_bytes(b"x")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(
        torch.Tensor, "to", lambda self, *a, **k: self
    )  # no CUDA needed: tensors stay on CPU
    fake.config = (None, ("cpu",))
    # Pretend the CUDA module fails: patch the fake to fail on first module only.
    calls = {"n": 0}

    def load(path, map_location):
        calls["n"] += 1
        m = FakeModule(map_location, None, ("cpu",) if calls["n"] == 1 else ())
        fake.modules.append(m)
        return m

    monkeypatch.setattr(torch.jit, "load", load)
    e = Engine("auto", path, verify=False)
    r = e.align(*inputs())
    assert [m.device for m in fake.modules] == ["cuda", "cpu"]
    assert r.device == "cpu" and "OutOfMemory" in r.fallback
    # Forced CUDA never falls back silently.
    calls["n"] = 0
    with pytest.raises(torch.cuda.OutOfMemoryError):
        Engine("cuda", path, verify=False).align(*inputs())


def test_invalid_output_and_inputs(fake, tmp_path):
    path = tmp_path / "m.pt"
    path.write_bytes(b"x")
    bad = np.eye(4)
    bad[0, 0] = np.nan
    fake.config = (bad,)
    with pytest.raises(InvalidOutput):
        Engine("cpu", path, verify=False).align(*inputs())
    reflection = np.diag([1.0, 1, -1, 1])
    assert rigid_error(reflection) and rigid_error(np.eye(4)) is None
    p, n, up, un = inputs()
    with pytest.raises(ValueError, match="단위"):
        Engine("cpu", path, verify=False).align(p, n * 2, up, un)
    p = p.copy()
    p[3] = np.inf
    with pytest.raises(ValueError, match="NaN"):
        Engine("cpu", path, verify=False).align(p, n, up, un)


def t018_case():
    rows = ROOT / "GARF/runs/torchscript/t015_e006/e006_val/ts_cuda_full.csv"
    if not (SAMPLE / "lower_points.f32").is_file() or not rows.is_file():
        pytest.skip("T-018 sample (research data) unavailable")
    import csv
    import json

    name = json.loads((SAMPLE / "sample.json").read_text())["set"]
    with rows.open(encoding="utf-8-sig") as f:
        row = next(r for r in csv.DictReader(f) if r["set"] == name)
    t = np.array([float(row[f"p{k:02d}"]) for k in range(16)]).reshape(4, 4)
    t[:3, 3] *= 50  # bitedata input units → mm
    arrays = [
        np.fromfile(SAMPLE / f"{k}.f32", dtype=np.float32).reshape(-1, 3)
        for k in ("lower_points", "lower_normals", "upper_points", "upper_normals")
    ]
    return arrays, t


@pytest.mark.parametrize("device", ["cuda", "cpu"])
def test_t018_parity(device):
    import torch

    if not MODEL.is_file():
        pytest.skip("weights/garf_ts.pt unavailable")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    arrays, expected = t018_case()
    e = Engine(device)
    r = e.align(*arrays)
    from scipy.spatial.transform import Rotation

    deg = np.rad2deg(
        Rotation.from_matrix(r.matrix[:3, :3] @ expected[:3, :3].T).magnitude()
    )
    mm = np.linalg.norm(r.matrix[:3, 3] - expected[:3, 3])
    # T-018 E006 ran on WSL CUDA; CPU and Windows differ by ~0.003° (T-018 E003/E005).
    assert deg <= 0.02 and mm <= 0.01, (deg, mm)
    again = e.align(*arrays)
    np.testing.assert_array_equal(again.matrix, r.matrix)
    assert garf_ts.SHA256.startswith("39d289cf")


def test_loads_from_non_ascii_path(tmp_path):
    """torch.jit.load(str) fails on Korean Windows paths (fopen errno 42)."""
    import torch

    class Tiny(torch.nn.Module):
        def forward(self, x):
            return x + 1

    folder = tmp_path / "한글 경로"
    folder.mkdir()
    path = folder / "model.pt"
    with open(path, "wb") as f:
        torch.jit.save(torch.jit.script(Tiny()), f)
    engine = Engine("cpu", path, verify=False)
    engine.load()
    assert engine.device == "cpu"
    assert float(engine.module(torch.zeros(1))) == 1.0
