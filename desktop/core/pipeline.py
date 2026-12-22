"""One alignment run: surface samples → GARF TorchScript → optional contact refinement.

Coordinates
- Samples are drawn once per mesh in its loaded frame (file scale and optional
  stored xform applied), so they do not depend on the current pose.
- Model inputs are the mandible and maxilla samples moved by the current scene poses
  (mm). The model output T maps maxilla scene points onto the mandible, so the AI
  maxilla pose is T @ current maxilla pose. Mesh initial transforms are applied once,
  inside Mesh.pair(), never again.
- Refinement runs in the mandible scene frame: maxilla samples in the loaded frame,
  start pose = AI maxilla pose, mandible samples at the current mandible pose.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np

import refinement
from inference.sampling import sample_surface

if TYPE_CHECKING:
    from inference.garf_ts import Progress
    from mesh_io import Mesh

STORED = 8192
POINTS = 2500


@dataclass(frozen=True)
class Samples:
    points: np.ndarray  # (8192, 3) float64, loaded frame
    normals: np.ndarray  # (8192, 3) float64, unit
    ids: np.ndarray  # (2500,) model input subset

    def moved(self, pose: np.ndarray, subset: bool = False):
        p, n = (
            (self.points[self.ids], self.normals[self.ids])
            if subset
            else (
                self.points,
                self.normals,
            )
        )
        return p @ pose[:3, :3].T + pose[:3, 3], n @ pose[:3, :3].T


def sample_pair(lower: Mesh, upper: Mesh, seed: int = 0) -> tuple[Samples, Samples]:
    """Same random stream as v1.1.1 and bitedata: 8,192 area samples per jaw, then 2,500."""
    rng = np.random.default_rng(seed)
    stored = [sample_surface(*m.pair(), STORED, rng) for m in (lower, upper)]
    rng = np.random.default_rng(seed)
    rng.random()  # full/cut choice in bitedata.poses.sample_pair
    ids = [rng.choice(STORED, POINTS, replace=False) for _ in stored]
    return tuple(
        Samples(p.astype(np.float64), n.astype(np.float64), i)
        for (p, n), i in zip(stored, ids, strict=True)
    )


def plain(value):
    """JSON-safe copy: arrays to lists, non-finite floats to None."""
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


@dataclass(frozen=True)
class Run:
    """Everything a single alignment produced, except the poses kept in PoseState."""

    correction: np.ndarray
    ai: np.ndarray
    refinement: refinement.Refinement
    device: str
    seed: int
    first_call: bool
    timing: dict
    metrics: dict
    fallback: str | None = None
    model: dict = field(default_factory=dict)

    def record(self) -> dict:
        return plain(
            {
                "device": self.device,
                "seed": self.seed,
                "first_call": self.first_call,
                "cpu_fallback": self.fallback,
                "timing": self.timing,
                "metrics": self.metrics,
            }
        )


def contact_metrics(
    upper: Samples, lower_points, lower_normals, poses: dict, tree=None
) -> dict:
    from scipy.spatial import cKDTree

    tree = tree or cKDTree(lower_points)
    return {
        key: refinement.contact.occlusion_stats(
            upper.points, lower_points, lower_normals, pose, tree
        )
        for key, pose in poses.items()
        if pose is not None
    }


def align(
    engine,
    upper: Mesh,
    lower: Mesh,
    upper_pose: np.ndarray,
    lower_pose: np.ndarray,
    report: Progress,
    method: str | None = refinement.DEFAULT,
    seed: int = 0,
    gt: np.ndarray | None = None,
) -> Run:
    from scipy.spatial import cKDTree

    from inference.garf_ts import INFO

    began = perf_counter()
    report(2, "메시 표면 샘플링")
    lower_s, upper_s = sample_pair(lower, upper, seed)
    lp, ln = lower_s.moved(lower_pose)
    inputs = (*lower_s.moved(lower_pose, True), *upper_s.moved(upper_pose, True))
    sampled = perf_counter()
    report(8, "AI 정렬 준비")
    prediction = engine.align(*inputs, report)
    ai = prediction.matrix @ upper_pose
    predicted = perf_counter()
    report(85, "정밀 보정" if method else "보정 생략")
    tree = cKDTree(lp)
    refined = (
        refinement.run(method, upper_s.points, lp, ln, ai, tree)
        if method
        else refinement.off()
    )
    report(95, "접촉 근사 지표 계산")
    metrics = contact_metrics(
        upper_s,
        lp,
        ln,
        {"input": upper_pose, "ai": ai, "refined": refined.pose, "gt": gt},
        tree,
    )
    timing = {
        "sampling_s": sampled - began,
        "ai_s": prediction.seconds,
        "model_load_s": prediction.load_seconds,
        "ai_stage_s": predicted - sampled,
        "refine_s": refined.seconds,
        "total_s": perf_counter() - began,
    }
    report(100, "정렬 완료")
    return Run(
        prediction.matrix,
        ai,
        refined,
        prediction.device,
        seed,
        prediction.first_call,
        timing,
        metrics,
        prediction.fallback,
        dict(INFO),
    )


def refine_only(
    upper: Mesh,
    lower: Mesh,
    ai: np.ndarray,
    lower_pose: np.ndarray,
    method: str = refinement.DEFAULT,
    seed: int = 0,
) -> tuple[refinement.Refinement, dict]:
    """Refine a stored AI pose without running the model again."""
    from scipy.spatial import cKDTree

    lower_s, upper_s = sample_pair(lower, upper, seed)
    lp, ln = lower_s.moved(lower_pose)
    tree = cKDTree(lp)
    refined = refinement.run(method, upper_s.points, lp, ln, ai, tree)
    metrics = contact_metrics(upper_s, lp, ln, {"refined": refined.pose}, tree)
    return refined, metrics
