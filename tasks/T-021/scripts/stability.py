"""T-021 E009: repeated alignment on one local research scan pair (results stay in desktop/build).

Windows desktop venv, repository root:
  python tasks/T-021/scripts/stability.py --device cuda --runs 100 --out desktop/build/t021/e009/cuda100.json
  python tasks/T-021/scripts/stability.py --device cpu --runs 3 --out desktop/build/t021/e009/cpu3.json
Each run randomizes the maxilla (Hard preset, seed = run index, mandible fixed) and runs the
full Desktop pipeline (sampling, TorchScript, w07_a15_lp, contact metrics). Run 0's pose is
repeated at the end to check determinism. No GT is used by the pipeline.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "desktop"))


def memory_mib() -> dict:
    """Process working set and private bytes (Windows psapi; psutil is not installed)."""
    import ctypes
    from ctypes import wintypes as w

    class Counters(ctypes.Structure):
        _fields_ = [("cb", w.DWORD), ("PageFaultCount", w.DWORD)] + [
            (n, ctypes.c_size_t)
            for n in (
                "PeakWorkingSetSize",
                "WorkingSetSize",
                "QuotaPeakPagedPoolUsage",
                "QuotaPagedPoolUsage",
                "QuotaPeakNonPagedPoolUsage",
                "QuotaNonPagedPoolUsage",
                "PagefileUsage",
                "PeakPagefileUsage",
            )
        ]

    c = Counters()
    c.cb = ctypes.sizeof(c)
    k32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
    k32.GetCurrentProcess.restype = w.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [w.HANDLE, ctypes.POINTER(Counters), w.DWORD]
    psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
    return {"working_set": c.WorkingSetSize / 2**20, "private": c.PagefileUsage / 2**20}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from core.random_transform import PRESETS, Settings
    from core.session import PoseState
    from inference.garf_ts import Engine, idle, rigid_error
    from mesh_io import load
    from tests.test_io import case_paths

    lower, upper = [load(p) for p in case_paths()]
    centers = np.stack([m.pair()[0].mean(0) for m in (upper, lower)])
    mode, deg, mm = PRESETS["Hard"]
    settings = Settings(mode, deg, (mm, mm, mm))
    engine = Engine(a.device)
    t0 = time.perf_counter()
    engine.prepare()
    prepare_s = time.perf_counter() - t0
    peak = None
    if engine.device == "cuda":
        import torch

        torch.cuda.reset_peak_memory_stats()
    def cuda_allocated():
        if engine.device != "cuda":
            return None
        import torch

        return torch.cuda.memory_allocated() / 2**20

    rows, first = [], None
    for i in list(range(a.runs)) + [0]:
        state = PoseState().randomize(settings, i, centers)
        assert np.array_equal(state.lower, np.eye(4))
        t = time.perf_counter()
        out = state.infer(engine, upper, lower, idle)
        wall = time.perf_counter() - t
        r = out.run
        rows.append(
            {
                "seed": i,
                "wall_s": wall,
                "sampling_s": r.timing["sampling_s"],
                "ai_s": r.timing["ai_s"],
                "refine_s": r.timing["refine_s"],
                "total_s": r.timing["total_s"],
                "first_call": r.first_call,
                "refinement": out.refinement.status,
                "ai_valid": rigid_error(out.ai) is None,
                "upper_valid": rigid_error(out.upper) is None,
                "contact_ai": r.metrics["ai"]["contact_frac"],
                "contact_refined": (r.metrics.get("refined") or {}).get("contact_frac"),
                "pen03_ai": r.metrics["ai"]["pen03_frac"],
                "pen03_refined": (r.metrics.get("refined") or {}).get("pen03_frac"),
                **{f"{k}_mib": v for k, v in memory_mib().items()},
                "cuda_allocated_mib": cuda_allocated(),
            }
        )
        if first is None:
            first = out.upper.copy(), out.ai.copy()
        print(i, f"{wall:.2f}s", out.refinement.status, flush=True)
    repeat = np.array_equal(first[0], out.upper) and np.array_equal(first[1], out.ai)
    if engine.device == "cuda":
        import torch

        peak = torch.cuda.max_memory_allocated() / 2**20
    body = rows[1:-1] if len(rows) > 2 else rows
    stat = lambda k: {
        "p50": float(np.median([r[k] for r in body])),
        "p95": float(np.quantile([r[k] for r in body], 0.95)),
        "max": float(max(r[k] for r in body)),
    }
    summary = {
        "device": engine.device,
        "device_name": engine.device_name(),
        "runs": a.runs,
        "prepare_s": prepare_s,
        "load_s": engine.load_seconds,
        "warmup_s": engine.warmup_seconds,
        "first_run": rows[0],
        "ai_s": stat("ai_s"),
        "refine_s": stat("refine_s"),
        "total_s": stat("total_s"),
        "wall_s": stat("wall_s"),
        "invalid": int(sum(not (r["ai_valid"] and r["upper_valid"]) for r in rows)),
        "refinement": {s: sum(r["refinement"] == s for r in rows) for s in {r["refinement"] for r in rows}},
        "repeat_identical": bool(repeat),
        "peak_allocated_mib": peak,
        # Leak check: memory after run 1 vs after the last of the N runs (repeat excluded).
        "memory_after_first": {k: rows[0][k] for k in ("working_set_mib", "private_mib", "cuda_allocated_mib")},
        "memory_after_last": {k: rows[-2][k] for k in ("working_set_mib", "private_mib", "cuda_allocated_mib")},
        "fallback": engine.fallback,
        "faces": [len(upper.faces), len(lower.faces)],
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"summary": summary, "rows": rows}, indent=1), encoding="utf8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
