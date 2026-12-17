"""Create the Inno Setup installer from a finished PyInstaller onedir tree."""

import argparse
import hashlib
import os
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "dist" / "1.1.0" / "BiteAlignment"
SCRIPT = ROOT / "packaging" / "BiteAlignment.iss"
OUTPUT = ROOT / "installer"


def compiler() -> Path:
    override = os.environ.get("ISCC")
    if override:
        options = [Path(override)]
    else:
        options = [ROOT / "build" / "InnoSetup7" / "ISCC.exe"]
        if exe := shutil.which("ISCC.exe"):
            options.append(Path(exe))
        for var in ("LOCALAPPDATA", "ProgramFiles", "ProgramFiles(x86)"):
            if folder := os.environ.get(var):
                base = (
                    Path(folder) / "Programs" if var == "LOCALAPPDATA" else Path(folder)
                )
                options.append(base / "Inno Setup 7" / "ISCC.exe")
    for path in options:
        if path.is_file():
            version = subprocess.check_output(
                [str(path), "--version"], text=True
            ).strip()
            if version.startswith("7."):
                return path.resolve()
    raise SystemExit(
        "Inno Setup 7 required. Set ISCC to the absolute path of ISCC.exe."
    )


def check_source(source: Path) -> None:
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
        file = source / relative
        if not file.is_file() or not file.stat().st_size:
            raise SystemExit(f"Missing {file}. Build the desktop distribution first.")
    for file in source.rglob("*"):
        if file.suffix.lower() in {".meditmesh", ".ply", ".stl", ".npz", ".ckpt"}:
            raise SystemExit(f"Unexpected research data in the distribution: {file}")


def checksums(output: Path, base: str) -> Path:
    files = [output / (base + ".exe"), *sorted(output.glob(base + "-*.bin"))]
    rows = []
    for path in files:
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        rows.append(f"{digest}  {path.name}\n")
        print(f"{path.name} ({path.stat().st_size:,} bytes)")
    target = output / (base + ".sha256")
    target.write_text("".join(rows), encoding="ascii")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default="1.1.0")
    parser.add_argument("--split", action="store_true", help="Use 2 GB data slices")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", args.version):
        parser.error("Use a version such as 1.1.0")
    check_source(SOURCE)
    base = "BiteAlignment_Setup_v" + args.version
    if (OUTPUT / (base + ".exe")).exists() or list(OUTPUT.glob(base + "-*.bin")):
        parser.error(
            "A release already exists. Archive it or specify another --version."
        )
    args_iscc = [
        str(compiler()),
        "--no-ide-signtools",
        "--define=ReleaseVersion=" + args.version,
    ]
    if args.split:
        args_iscc.append("--define=SplitMedia=1")
    subprocess.run([*args_iscc, str(SCRIPT)], cwd=ROOT, check=True)
    print("Checksums:", checksums(OUTPUT, base))


if __name__ == "__main__":
    main()
