"""Build PyInstaller onedir. Always stage under desktop/dist."""

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build() -> None:
    if (
        sys.version_info[:2] != (3, 11)
        or sys.platform != "win32"
        or sys.maxsize < 2**32
    ):
        raise SystemExit("Use Windows Python 3.11 x64")
    weights = ROOT / "weights/bite_garf.safetensors"
    if not weights.exists():
        subprocess.run(
            [sys.executable, "tools/extract_weights.py"], cwd=ROOT, check=True
        )
    name = "BiteAlignment"
    args = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--onedir",
        "--windowed",
        "--noupx",
        "--specpath",
        str(ROOT / "build"),
        "--workpath",
        str(ROOT / "build"),
        "--distpath",
        str(ROOT / "dist" / "1.1.0"),
        "--paths",
        str(ROOT.parent),
        "--name",
        name,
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
    ):
        args.extend(["--exclude-module", module])
    subprocess.run(args + ["main.py"], cwd=ROOT, check=True)
    out = ROOT / "dist" / "1.1.0" / name
    (out / "weights").mkdir(exist_ok=True)
    shutil.copy2(weights, out / "weights" / weights.name)
    from stage import stage

    stage(ROOT)
    print("Ready:", out)


if __name__ == "__main__":
    build()
