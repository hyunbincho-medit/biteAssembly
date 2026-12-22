"""Copy the T-018 TorchScript model into desktop/weights after checking its SHA-256."""

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from inference.garf_ts import SHA256, SIZE, file_sha256

SOURCE = ROOT.parent / "GARF/runs/torchscript/t015_e006/garf_ts.pt"
TARGET = ROOT / "weights/garf_ts.pt"


def check(path: Path) -> bool:
    return (
        path.is_file() and path.stat().st_size == SIZE and file_sha256(path) == SHA256
    )


def prepare(source: Path = SOURCE, target: Path = TARGET) -> Path:
    if check(target):
        return target
    if target.exists():
        raise SystemExit(
            f"{target} exists but does not match SHA-256 {SHA256}. Move it away first."
        )
    if not check(source):
        raise SystemExit(f"Verified TorchScript model not found: {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    if not check(target):
        raise SystemExit("Copied model failed the SHA-256 check.")
    return target


if __name__ == "__main__":
    print("Ready:", prepare(Path(sys.argv[1]) if len(sys.argv) > 1 else SOURCE))
