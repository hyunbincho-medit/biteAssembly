"""One read-only SSH snapshot of approved servers and the VoxelMIP container."""
import argparse
import json
import os
import subprocess
import sys

HOSTS = (46, 47, 160, 45, 75)
# No shell interpolation or remote files. Output excludes raw logs and command lines.
PROBE = r'''
import datetime as dt
import sys
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

zone = dt.timezone(dt.timedelta(hours=9))
root = Path.cwd()
clinical = sys.argv[1:] == ["clinical"]
if clinical and root != Path("/mnt/c/repo/biteAssembly"):
    raise RuntimeError("unexpected T-017 root")
gpu_tool = shutil.which("nvidia-smi") or ("/usr/lib/wsl/lib/nvidia-smi" if clinical else "nvidia-smi")
container = sys.argv[1:] == ["container"]
if container and root != Path("/workspace/biteAssembly"):
    raise RuntimeError("unexpected container root")
def stamp(f):
    return dt.datetime.fromtimestamp(f.stat().st_mtime, zone).isoformat(timespec="seconds")

def safe(f):
    return f.is_file() and root in f.resolve().parents

def run(*args):
    return subprocess.check_output(args, text=True, timeout=8).strip()

out = {"kst": dt.datetime.now(zone).isoformat(timespec="seconds"),
       "head": run("git", "rev-parse", "HEAD"), "reports": {}, "runs": {}}
for key, query in [("gpu", "--query-gpu=index,name,utilization.gpu,memory.used,memory.total"),
                   ("compute_pid_mib", "--query-compute-apps=pid,used_gpu_memory")]:
    if container and key == "compute_pid_mib":
        continue  # GPU process IDs can belong to the host namespace.
    try:
        out[key] = run(gpu_tool, query, "--format=csv,noheader,nounits").splitlines()
    except (OSError, subprocess.SubprocessError):
        out[key] = "UNKNOWN"
out["processes"] = {}
for line in run("ps","-u",str(os.getuid()),"-o","pid=,ppid=,etime=,args=").splitlines():
    fields = line.split(None, 3)
    if len(fields) < 4:
        continue
    pid, parent, elapsed, cmd = fields
    tags = re.findall(r"VoxelMIP\.followup\.study|c[45]_261217_v1|(?:GARF|BiTr|RPF)/(?:train_bite|train_contact|infer_study|eval_bite)\.py|refine/apply_garf\.py|VoxelMIP/diagnostics/(?:resolution|starts|matched)\.py",cmd)
    if clinical:
        tags = re.findall(r"refine[./]clinical\b|refine/runs/T-017\b|refine/gt_check\.py", cmd)
    if container:
        tags = re.findall(r"VoxelMIP(?:[./](?:flow|diagnostics|followup))?|\btrain\w*\.py\b", cmd)
    if tags:
        out["processes"][pid] = [parent, elapsed, tags[:4]]
patterns = ["GARF/runs/*jobs.log", "RPF/runs/stage_jobs.log",
                "GARF/runs/eval/infer_study/bite_garf_pub_ft_*/summary.csv",
                "refine/runs/apply/bite_garf_pub_ft_*/summary.csv"]
if clinical:
    patterns = ["refine/runs/T-017/*/summary.csv", "refine/runs/T-017/*/status.json",
                "refine/runs/T-017/*/summary.json"]
    out["inputs"] = {"scans": (root / "data/Scan for Labs Scan data/MED-95-202611-20005828").is_dir(),
                     "points": (root / "data/points/v1").is_dir(),
                     "manifest": safe(root / "data/eda_out/clean_all/training_sets.csv")}
for pattern in ([] if container else patterns):
    for f in root.glob(pattern):
        if safe(f) and re.fullmatch(r"[A-Za-z0-9_./-]+",str(f.relative_to(root))):
            out["reports"][str(f.relative_to(root))] = stamp(f)
names = () if clinical else ("c4_261217_v1", "c5_261217_v1")
if container:
    runs = root / "VoxelMIP/runs"
    names = [f.name for f in runs.iterdir() if not f.is_symlink() and f.is_dir()
             and f.name not in {"contact-flow-v1", "surface-v1"}]
    out["run_directory_count"] = len(names)
    names = [name for name in names if re.fullmatch(r"c[0-9]+_[0-9]{6}_v[0-9]+", name)]
for name in names:
    folder = root / "VoxelMIP" / "runs" / name
    study = folder / "study"
    if not safe(study / "status.json"):
        continue
    record = out["runs"][name] = {"status_updated": stamp(study / "status.json")}
    record["resolution_dir"] = (folder / "resolution_v1").is_dir()
    for log in ("watch.log", "worker.log"):
        f = study / log
        if safe(f):
            with f.open("rb") as handle:
                handle.seek(max(0, f.stat().st_size - 16384))
                hits = re.findall(rb"Traceback|RuntimeError|out of memory|Error:", handle.read())
            record[log] = {"updated": stamp(f), "error_hits_last_16KiB": len(hits)}
    for decision in sorted(study.glob("round-*/decision.json")):
        if safe(decision) and re.fullmatch("round-[0-9]+-[a-z_]+", decision.parent.name):
            record[decision.parent.name] = [json.loads(decision.read_text())["accepted"], stamp(decision)]
    curves = [p for p in study.glob("round-*/*/*/curve.json") if safe(p)
              and re.fullmatch(r"round-[0-9]+-[a-z_]+/(control|candidate)/(full|pilot|fit[0-9]+)/curve.json",
                               str(p.relative_to(study)))]
    if curves:
        f = max(curves, key=lambda p:p.stat().st_mtime)
        data = json.loads(f.read_text())
        record["latest_curve"] = [str(f.relative_to(study)), int(data[-1]["epoch"]) if data else None, stamp(f)]
print(json.dumps(out))
'''


def snapshot(number):
    if number not in HOSTS:
        raise ValueError("unapproved host")
    args = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
            "-o", "UpdateHostKeys=no", "-o", "ForwardAgent=no", "-o", "ClearAllForwardings=yes",
            "-o", "ConnectTimeout=7"]
    if number == 45:
        identity = os.environ.get("VOXELMIP_SSH_IDENTITY")
        if identity:
            args += ["-i", identity, "-o", "IdentitiesOnly=yes"]
        args += ["-p", "8790", "agent@10.100.1.45",
                 "cd /workspace/biteAssembly && python3 -IB - container"]
    elif number == 75:
        args += ["-p", "2222", "hbcho@10.100.16.75",
                 "cd /mnt/c/repo/biteAssembly && python3 -IB - clinical"]
    else:
        args += [f"hbcho@10.100.16.{number}", "cd /data1/hbcho/biteAssembly && python3 -IB -"]
    result = subprocess.run(args, input=PROBE, capture_output=True, text=True, check=True, timeout=35)
    return json.loads(result.stdout)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", type=int, choices=HOSTS)
    options = parser.parse_args()
    failed = False
    for host in ([options.host] if options.host else HOSTS):
        try:
            info = snapshot(host)
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            failed = True
            info = {"state": "UNKNOWN", "error": type(exc).__name__}
        print(host, json.dumps(info, ensure_ascii=False, indent=2))
    sys.exit(int(failed))
