"""Check release preflight and transfer checksums without installing software."""

import hashlib
import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "packaging" / "build_installer.py"
spec = importlib.util.spec_from_file_location("build_installer", SCRIPT)
release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release)


def test_release_preflight(tmp_path):
    with pytest.raises(SystemExit, match="Missing"):
        release.check_source(tmp_path)
    for relative in (
        "BiteAlignment.exe",
        "README.md",
        "licenses/GARF.txt",
        "weights/bite_garf.safetensors",
        "_internal/python311.dll",
        "_internal/torch/lib/torch_cuda.dll",
        "_internal/torch/lib/torch_cpu.dll",
        "_internal/torch/testing/_internal/logging_tensor.py",
        "_internal/turbojpeg.dll",
    ):
        path = tmp_path / relative
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(b"test")
    release.check_source(tmp_path)
    (tmp_path / "_internal" / "test.meditMesh").touch()
    with pytest.raises(SystemExit, match="Unexpected research data"):
        release.check_source(tmp_path)


def test_release_manifest(tmp_path):
    names = ["Setup.exe", "Setup-1.bin", "Setup-2.bin"]
    for name in names + ["Other.exe"]:
        (tmp_path / name).write_bytes(name.encode())
    manifest = release.checksums(tmp_path, "Setup")
    assert manifest.read_text().splitlines() == [
        f"{hashlib.sha256(name.encode()).hexdigest()}  {name}" for name in names
    ]


def test_release_product_by_version(tmp_path):
    """v1.2.0 packages MEDIT Bite Assembly with the TorchScript model."""
    assert release.product("1.1.0")["name"] == "BiteAlignment"
    spec = release.product("1.2.0")
    assert spec["name"] == "MEDITBiteAssembly"
    assert (release.ROOT / "packaging" / spec["script"]).is_file()
    for relative in (
        "MEDITBiteAssembly.exe",
        "README.md",
        "licenses/GARF.txt",
        "weights/garf_ts.pt",
        "_internal/python311.dll",
        "_internal/torch/lib/torch_cuda.dll",
        "_internal/torch/lib/torch_cpu.dll",
        "_internal/torch/testing/_internal/logging_tensor.py",
        "_internal/turbojpeg.dll",
    ):
        path = tmp_path / relative
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(b"test")
    release.check_source(tmp_path, spec)
    with pytest.raises(SystemExit, match="Missing"):
        release.check_source(tmp_path, release.LEGACY)
