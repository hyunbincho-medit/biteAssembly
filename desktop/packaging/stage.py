"""Stage the decoder's runtime library, notices and user documentation."""

import shutil
from importlib.metadata import distribution
from pathlib import Path


def stage(root: Path) -> None:
    dest = root / "dist/1.1.1/BiteAlignment"
    if not (dest / "BiteAlignment.exe").exists():
        raise FileNotFoundError("Build BiteAlignment.exe before staging.")
    # torch.utils.checkpoint imports this helper eagerly even for inference.
    # Collect just that module from the otherwise excluded test suite.
    package = Path("torch/testing/_internal")
    helpers = dest / "_internal" / package
    helpers.mkdir(parents=True, exist_ok=True)
    for filename in ("__init__.py", "logging_tensor.py"):
        shutil.copy2(
            distribution("torch").locate_file(package / filename), helpers / filename
        )
    turbo = distribution("turbojpeg")
    dll = next(turbo.locate_file(f) for f in turbo.files if f.suffix == ".dll")
    shutil.copy2(dll, dest / "_internal/turbojpeg.dll")
    for pkg in [
        "numpy",
        "scipy",
        "torch",
        "trimesh",
        "safetensors",
        "vtk",
        "PySide6",
        "shiboken6",
        "jpeg4py",
        "lz4",
        "cffi",
        "turbojpeg",
        "pillow",
    ]:
        dist = distribution(pkg)
        for entry in dist.files or []:
            if entry.name.lower().startswith(
                ("license", "copying", "notice")
            ) and ".dist-info/" in str(entry):
                path = dest / "licenses" / pkg / Path(*entry.parts[1:])
                path.parent.mkdir(exist_ok=True, parents=True)
                shutil.copy2(dist.locate_file(entry), path)
    shutil.copytree(root / "licenses", dest / "licenses", dirs_exist_ok=True)
    shutil.copy2(root / "README.md", dest / "README.md")


if __name__ == "__main__":
    stage(Path(__file__).resolve().parents[1])
