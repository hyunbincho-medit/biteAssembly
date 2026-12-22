"""Create the Inno Setup installer from a finished PyInstaller onedir tree."""

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "installer"
sys.path.insert(0, str(ROOT))
# v1.1.0 and earlier: "Bite Alignment" with safetensors weights. From v1.2.0 the product
# is "MEDIT Bite Assembly" with the TorchScript model.
LEGACY = {
    "name": "BiteAlignment",
    "script": "BiteAlignment.iss",
    "weights": "weights/bite_garf.safetensors",
}
CURRENT = {
    "name": "MEDITBiteAssembly",
    "script": "MEDITBiteAssembly.iss",
    "weights": "weights/garf_ts.pt",
}


def product(version: str) -> dict:
    parts = tuple(int(x) for x in version.split("."))
    return LEGACY if parts < (1, 2, 0) else CURRENT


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


def check_source(source: Path, spec: dict = LEGACY) -> None:
    for relative in (
        spec["name"] + ".exe",
        "README.md",
        "licenses/GARF.txt",
        spec["weights"],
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
    from version import VERSION

    parser.add_argument("--version", default=VERSION)
    parser.add_argument("--split", action="store_true", help="Use 2 GB data slices")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", args.version):
        parser.error("Use a version such as 1.1.0")
    spec = product(args.version)
    check_source(ROOT / "dist" / args.version / spec["name"], spec)
    base = spec["name"] + "_Setup_v" + args.version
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
    script = ROOT / "packaging" / spec["script"]
    subprocess.run([*args_iscc, str(script)], cwd=ROOT, check=True)
    print("Checksums:", checksums(OUTPUT, base))


if __name__ == "__main__":
    main()
