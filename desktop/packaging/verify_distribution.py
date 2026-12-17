"""Copy only the finished distribution to a temporary non-ASCII path for offline checks."""

import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory


def verify(source: Path) -> None:
    if (
        not (source / "BiteAlignment.exe").is_file()
        or not (source / "weights/bite_garf.safetensors").is_file()
    ):
        raise FileNotFoundError("Missing application or inference weights")
    with TemporaryDirectory(prefix="교합 검증 ") as temp:
        work = Path(temp)
        print("Copying standalone folder to", work, flush=True)
        app = shutil.copytree(source, work / "Bite Alignment")
        exe = app / "BiteAlignment.exe"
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
        for mode in ["auto", "hidden-gpu", "forced-cpu"]:
            sub = work / mode
            sub.mkdir()
            cfg = dict(env, TEMP=str(sub), TMP=str(sub))
            args = [str(exe), "--self-test"]
            if mode == "hidden-gpu":
                cfg["CUDA_VISIBLE_DEVICES"] = "-1"
            if mode == "forced-cpu":
                args.append("--cpu")
            start = time.monotonic()
            proc = subprocess.run(args, cwd=sub, env=cfg, timeout=300, check=False)
            report = sub / "BiteAlignment-selftest.json"
            if not report.is_file():
                raise RuntimeError(f"{mode} missing report, exit {proc.returncode}")
            result = json.loads(report.read_text(encoding="utf8"))
            print(mode, round(time.monotonic() - start, 2), "s", result, flush=True)
            if (
                not result.get("ok")
                or proc.returncode
                or (mode != "auto" and result["device"] != "cpu")
            ):
                raise RuntimeError(f"{mode} failed")


if __name__ == "__main__":
    verify(Path(__file__).resolve().parents[1] / "dist/1.1.0/BiteAlignment")
