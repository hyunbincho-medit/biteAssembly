"""Replaceable post-processing for the AI maxilla pose.

A refiner receives only surface samples and the AI pose. Ground truth, quality
groups and evaluation poses are never passed in. Any failure keeps the AI pose.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from . import contact

DEFAULT = "w07_a15_lp"


@dataclass(frozen=True)
class Method:
    name: str
    label: str
    params: dict

    def __call__(self, up, lp, ln, start, tree=None):
        return contact.refine(up, lp, ln, start, tree=tree, **self.params)


# Same settings as refine/apply_garf.py SETTINGS. Register new candidates here.
METHODS = {
    "w07_a15_lp": Method(
        "w07_a15_lp",
        "접촉 정밀 보정 w07_a15_lp",
        {"sigma": 0.7, "sigma0": 1.5, "band": 3.0, "lam_t": 0.001, "lam_r": 1.0},
    ),
}


@dataclass(frozen=True)
class Refinement:
    method: str | None
    status: str  # ok | unchanged | failed | off
    pose: np.ndarray | None = None
    reason: str = ""
    seconds: float = 0.0
    info: dict = field(default_factory=dict)

    @property
    def usable(self) -> bool:
        return self.status in ("ok", "unchanged") and self.pose is not None

    def record(self) -> dict:
        from core.pipeline import plain

        method = METHODS.get(self.method) if self.method else None
        return plain(
            {
                "method": self.method,
                "params": None
                if method is None
                else {**contact.DEFAULTS, **method.params},
                "status": self.status,
                "reason": self.reason,
                "pose": None if self.pose is None else self.pose.tolist(),
                "seconds": self.seconds,
                **self.info,
            }
        )


def off(reason: str = "정밀 보정을 끈 상태로 실행했습니다.") -> Refinement:
    return Refinement(None, "off", reason=reason)


def motion(a: np.ndarray, b: np.ndarray, center: np.ndarray) -> dict:
    """Rotation angle and centre displacement from pose a to pose b."""
    angle = Rotation.from_matrix(b[:3, :3] @ a[:3, :3].T).magnitude()
    shift = (b[:3, :3] - a[:3, :3]) @ center + b[:3, 3] - a[:3, 3]
    return {
        "rotation_deg": float(np.rad2deg(angle)),
        "center_mm": float(np.linalg.norm(shift)),
    }


def run(
    name: str,
    upper_points: np.ndarray,
    lower_points: np.ndarray,
    lower_normals: np.ndarray,
    start: np.ndarray,
    tree: cKDTree | None = None,
) -> Refinement:
    """Refine start (maxilla pose in the mandible frame). Never raises."""
    from inference.garf_ts import rigid_error

    began = perf_counter()
    try:
        method = METHODS[name]
        ln = np.asarray(lower_normals, np.float64)
        ln = ln / np.linalg.norm(ln, axis=1, keepdims=True)
        lp = np.asarray(lower_points, np.float64)
        up = np.asarray(upper_points, np.float64)
        if not (
            np.isfinite(up).all() and np.isfinite(lp).all() and np.isfinite(ln).all()
        ):
            raise ValueError("보정 입력에 NaN 또는 Inf가 있습니다.")
        if rigid_error(start):
            raise ValueError("AI 결과가 올바른 강체 변환이 아닙니다.")
        pose, info = method(up, lp, ln, start, tree or cKDTree(lp))
        reason = rigid_error(pose)
        if reason or not all(np.isfinite(v) for v in info.values()):
            return Refinement(
                name,
                "failed",
                reason=f"보정 결과가 유효하지 않아 AI 결과를 유지합니다 ({reason or '비유한 지표'}).",
                seconds=perf_counter() - began,
            )
        info = {**info, "change": motion(start, pose, up.mean(0))}
        if info["n_near0"] < 6:
            return Refinement(
                name,
                "unchanged",
                pose,
                "AI 결과에서 상·하악 거리가 멀어 보정할 접촉 후보가 없습니다.",
                perf_counter() - began,
                info,
            )
        return Refinement(name, "ok", pose, "", perf_counter() - began, info)
    except Exception as exc:  # noqa: BLE001 - any failure keeps the AI result
        return Refinement(
            name,
            "failed",
            reason=f"보정 실패로 AI 결과를 유지합니다. {type(exc).__name__}: {exc}"[
                :300
            ],
            seconds=perf_counter() - began,
        )
