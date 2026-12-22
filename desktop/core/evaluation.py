"""GT comparison and replayable batch results. All vertex correspondences are fixed."""

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .session import PoseState


@dataclass(frozen=True)
class Geometry:
    center: np.ndarray
    covariance: np.ndarray

    @classmethod
    def from_points(cls, points: np.ndarray) -> "Geometry":
        center = points.mean(0)
        centered = points - center
        return cls(center, centered.T @ centered / len(points))

    def errors(self, pose: np.ndarray, target: np.ndarray) -> dict[str, float]:
        diff = pose - target
        a = diff[:3, :3]
        shift = a @ self.center + diff[:3, 3]
        # E[||A x + b||²] = ||A mean(x) + b||² + tr(A Cov(x) Aᵀ).
        variance = np.trace(a @ self.covariance @ a.T)
        rotation = Rotation.from_matrix(pose[:3, :3] @ target[:3, :3].T)
        return {
            "rotation_deg": float(np.rad2deg(rotation.magnitude())),
            "center_mm": float(np.linalg.norm(shift)),
            "rmse_mm": float(np.sqrt(shift @ shift + max(0.0, variance))),
        }


def evaluation(state: PoseState, geometry: Geometry) -> dict:
    target = state.target()
    refined = state.result("refined")
    return {
        "reference": asdict(state.reference),
        "target_upper": target,
        "current": geometry.errors(state.upper, target),
        "ai": None if state.ai is None else geometry.errors(state.ai, target),
        "refined": None if refined is None else geometry.errors(refined, target),
    }


def batch_row(
    state: PoseState, geometry: Geometry, threshold: float, device: str
) -> dict:
    trial = state.trial
    errors = geometry.errors(state.ai, state.target())
    refined = state.result("refined")
    after = None if refined is None else geometry.errors(refined, state.target())
    run = state.run
    return {
        "seed": trial.seed,
        "device": device,
        **errors,
        "seconds": state.seconds,
        "threshold_mm": threshold,
        "success": int(errors["rmse_mm"] < threshold),
        "refinement": state.refinement.status if state.refinement else "",
        "refined_rotation_deg": None if after is None else after["rotation_deg"],
        "refined_center_mm": None if after is None else after["center_mm"],
        "refined_rmse_mm": None if after is None else after["rmse_mm"],
        "refined_success": "" if after is None else int(after["rmse_mm"] < threshold),
        "ai_seconds": None if run is None else run.timing["ai_s"],
        "refine_seconds": None if run is None else run.timing["refine_s"],
        "settings": json.dumps(asdict(trial.settings)),
        "input_upper": json.dumps(trial.start.upper.tolist()),
        "input_lower": json.dumps(trial.start.lower.tolist()),
        "target_upper": json.dumps(state.target().tolist()),
        "ai_upper": json.dumps(state.ai.tolist()),
        "refined_upper": "" if refined is None else json.dumps(refined.tolist()),
    }


def save_batch(path: Path, rows: list[dict]) -> str:
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    rmse = [r["rmse_mm"] for r in rows]
    passed = sum(r["success"] for r in rows)
    text = (
        f"{len(rows)}회  ·  AI RMSE < {rows[0]['threshold_mm']:g} mm 성공 {passed}/{len(rows)} ({passed / len(rows):.1%})\n"
        f"AI RMSE 평균 {np.mean(rmse):.3f} mm  ·  중앙값 {np.median(rmse):.3f} mm"
    )
    after = [r["refined_rmse_mm"] for r in rows if r.get("refined_rmse_mm") is not None]
    if after:
        ok = sum(int(r["refined_success"]) for r in rows if r["refined_success"] != "")
        text += (
            f"\n보정 RMSE 성공 {ok}/{len(after)}  ·  평균 {np.mean(after):.3f} mm  ·  "
            f"중앙값 {np.median(after):.3f} mm"
        )
    return text
