"""Inspect a finished portable folder, then run its self-test from a temporary non-ASCII path.

python packaging/verify_distribution.py [--version 1.2.0] [--modes auto,hidden-gpu,forced-cpu] [--no-copy]
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# Research inputs and the retired v1.1.1 inference path must not be shipped.
FORBIDDEN_SUFFIXES = {
    ".safetensors",
    ".ckpt",
    ".npz",
    ".meditmesh",
    ".f32",
    ".csv",
    ".h5",
}
FORBIDDEN_DIRS = {"bitedata", "safetensors", "GARF", "data", "refine"}
ICONS = ("up", "down", "up_disabled", "down_disabled")
NAME = "MEDITBiteAssembly"  # version.EXE_NAME
FORBIDDEN_MODULES = (
    "inference/engine",
    "inference/encoder",
    "inference/denoiser",
    "inference/ops",
    "inference/preprocessing",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def inspect(source: Path) -> dict:
    from inference.garf_ts import SHA256

    exe, model = source / f"{NAME}.exe", source / "weights/garf_ts.pt"
    if not exe.is_file() or not model.is_file():
        raise FileNotFoundError("Missing application or weights/garf_ts.pt")
    icons = [source / "_internal/ui/icons" / f"{n}.svg" for n in ICONS]
    if not all(p.is_file() for p in icons):
        raise FileNotFoundError("Missing _internal/ui/icons arrow images")
    if sha256(model) != SHA256:
        raise RuntimeError("weights/garf_ts.pt SHA-256 mismatch")
    files = [p for p in source.rglob("*") if p.is_file()]
    problems = []
    for p in files:
        rel = p.relative_to(source)
        parts = {q.lower() for q in rel.parts[:-1]}
        if p.suffix.lower() in FORBIDDEN_SUFFIXES and "licenses" not in parts:
            problems.append(str(rel))
        # Research folders would sit at the top of the app or of _internal; deeper
        # names such as torch/utils/data belong to third-party packages.
        dirs = rel.parts[:-1]
        top = dirs[1:2] if dirs[:1] == ("_internal",) else dirs[:1]
        if {q.lower() for q in top} & {d.lower() for d in FORBIDDEN_DIRS}:
            problems.append(str(rel))
    # PyInstaller keeps pure modules in the PYZ archive: scan its table of contents.
    from PyInstaller.archive.readers import CArchiveReader

    archive = CArchiveReader(str(exe))
    pyz = next(n for n in archive.toc if n.endswith(".pyz"))
    modules = set(archive.open_embedded_archive(pyz).toc)
    for name in FORBIDDEN_MODULES:
        if name.replace("/", ".") in modules:
            problems.append("module " + name.replace("/", "."))
    for required in (
        "inference.garf_ts",
        "refinement.contact",
        "core.pipeline",
        "ui.compare",
    ):
        if required not in modules:
            problems.append("missing module " + required)
    if problems:
        raise RuntimeError(
            "Unexpected distribution content:\n" + "\n".join(sorted(set(problems)))
        )
    return {
        "files": len(files),
        "bytes": sum(p.stat().st_size for p in files),
        "exe_sha256": sha256(exe),
        "model_sha256": SHA256,
        "modules": len(modules),
    }


def self_tests(app: Path, work: Path, modes: list[str]) -> list[dict]:
    exe = app / f"{NAME}.exe"
    env = {
        key: value
        for key, value in os.environ.items()
        if key.upper()
        in {
            "SYSTEMROOT",
            "WINDIR",
            "APPDATA",
            "LOCALAPPDATA",
            "PROGRAMDATA",
            "USERPROFILE",
            "SYSTEMDRIVE",
            "COMSPEC",
            "HOMEDRIVE",
            "HOMEPATH",
            "PROGRAMFILES",
            "PROGRAMFILES(X86)",
            "COMMONPROGRAMFILES",
            "PROCESSOR_ARCHITECTURE",
            "NUMBER_OF_PROCESSORS",
            "USERNAME",
        }
    }
    env["PATH"] = os.pathsep.join(
        [str(Path(env["SYSTEMROOT"]) / "System32"), env["SYSTEMROOT"]]
    )
    results = []
    for mode in modes:
        sub = work / mode
        sub.mkdir(parents=True)
        cfg = dict(env, TEMP=str(sub), TMP=str(sub))
        args = [str(exe), "--self-test"]
        if mode == "hidden-gpu":
            cfg["CUDA_VISIBLE_DEVICES"] = "-1"
        if mode == "forced-cpu":
            args.append("--cpu")
        start = time.monotonic()
        proc = subprocess.run(args, cwd=sub, env=cfg, timeout=900, check=False)
        report = sub / f"{NAME}-selftest.json"
        if not report.is_file():
            raise RuntimeError(f"{mode} missing report, exit {proc.returncode}")
        result = json.loads(report.read_text(encoding="utf8"))
        result["mode"], result["process_s"] = mode, round(time.monotonic() - start, 2)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        if (
            not result.get("ok")
            or proc.returncode
            or (mode != "auto" and result["device"] != "cpu")
        ):
            raise RuntimeError(f"{mode} failed")
        results.append(result)
    return results


def verify(source: Path, modes: list[str], copy: bool = True) -> dict:
    summary = inspect(source)
    print(json.dumps(summary), flush=True)
    with TemporaryDirectory(prefix="교합 검증 ") as temp:
        work = Path(temp)
        app = source
        if copy:
            print("Copying standalone folder to", work, flush=True)
            app = shutil.copytree(source, work / "MEDIT Bite Assembly")
        summary["self_tests"] = self_tests(app, work / "runs", modes)
    return summary


if __name__ == "__main__":
    from version import VERSION

    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default=VERSION)
    ap.add_argument("--modes", default="auto,hidden-gpu,forced-cpu")
    ap.add_argument("--no-copy", action="store_true")
    ap.add_argument("--json")
    a = ap.parse_args()
    result = verify(ROOT / "dist" / a.version / NAME, a.modes.split(","), not a.no_copy)
    if a.json:
        Path(a.json).write_text(
            json.dumps(result, ensure_ascii=False, indent=1), encoding="utf8"
        )
