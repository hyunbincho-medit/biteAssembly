"""Build PyInstaller onedir under desktop/dist/<version>. Existing releases are kept."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from version import EXE_NAME, VERSION

# v1.1.1 inference path (safetensors weights and the eager port) is not shipped.
LEGACY = [
    "safetensors",
    "inference.engine",
    "inference.encoder",
    "inference.denoiser",
    "inference.ops",
    "inference.preprocessing",
    "inference.metadata",
    "bitedata",
]


def build() -> None:
    if (
        sys.version_info[:2] != (3, 11)
        or sys.platform != "win32"
        or sys.maxsize < 2**32
    ):
        raise SystemExit("Use Windows Python 3.11 x64")
    sys.path.insert(0, str(ROOT / "packaging"))
    from prepare_model import prepare

    weights = prepare()
    name = EXE_NAME
    dist = ROOT / "dist" / VERSION
    if (dist / name).exists():
        raise SystemExit(f"{dist / name} already exists. Move it away to rebuild.")
    work = ROOT / "build" / VERSION
    args = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--onedir",
        "--windowed",
        "--noupx",
        "--specpath",
        str(work),
        "--workpath",
        str(work),
        "--distpath",
        str(dist),
        "--paths",
        str(ROOT.parent),
        "--name",
        name,
        "--add-data",
        f"{ROOT / 'ui' / 'icons'}{os.pathsep}ui/icons",
        "--hidden-import",
        "meditmesh",
        "--hidden-import",
        "vtkmodules.vtkRenderingOpenGL2",
        "--hidden-import",
        "vtkmodules.vtkRenderingFreeType",
        "--hidden-import",
        "vtkmodules.vtkRenderingUI",
        "--hidden-import",
        "vtkmodules.vtkInteractionStyle",
    ]
    for module in (
        "matplotlib",
        "pandas",
        "IPython",
        "tkinter",
        "pytest",
        "PySide6.QtWebEngineCore",
        "PySide6.QtWebEngineWidgets",
        "torch.utils.tensorboard",
        "torch.testing._internal",
        *LEGACY,
    ):
        args.extend(["--exclude-module", module])
    subprocess.run(args + ["main.py"], cwd=ROOT, check=True)
    out = dist / name
    (out / "weights").mkdir(exist_ok=True)
    shutil.copy2(weights, out / "weights" / weights.name)
    from stage import stage

    stage(ROOT, VERSION, EXE_NAME)
    print("Ready:", out)


if __name__ == "__main__":
    build()
