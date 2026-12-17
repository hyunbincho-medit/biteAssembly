"""Undo snapshots. All poses operate after file scale and optional stored xform."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np

from .random_transform import Settings

if TYPE_CHECKING:
    from inference.engine import Engine, Progress
    from mesh_io import Mesh


@dataclass(frozen=True)
class Pair:
    upper: np.ndarray = field(default_factory=lambda: np.eye(4))
    lower: np.ndarray = field(default_factory=lambda: np.eye(4))


@dataclass(frozen=True)
class Trial:
    settings: Settings
    seed: int
    delta: Pair
    start: Pair


@dataclass(frozen=True)
class PoseState(Pair):
    reference: Pair | None = None
    trial: Trial | None = None
    ai: np.ndarray | None = None
    ai_input: np.ndarray | None = None
    correction: np.ndarray | None = None
    seconds: float | None = None

    def mark_reference(self) -> PoseState:
        return PoseState(self.upper, self.lower, Pair(self.upper, self.lower))

    def restore_reference(self) -> PoseState:
        if self.reference is None:
            raise ValueError("기준 교합을 먼저 지정하세요.")
        return PoseState(self.reference.upper, self.reference.lower, self.reference)

    def target(self) -> np.ndarray:
        if self.reference is None:
            raise ValueError("기준 교합을 먼저 지정하세요.")
        return self.lower @ np.linalg.inv(self.reference.lower) @ self.reference.upper

    def randomize(
        self, settings: Settings, seed: int, centers: np.ndarray
    ) -> PoseState:
        base = self.reference or Pair()
        pivots = [
            t[:3, :3] @ c + t[:3, 3]
            for t, c in zip((base.upper, base.lower), centers, strict=True)
        ]
        u, l = settings.matrices(seed, *pivots)
        start = Pair(u @ base.upper, l @ base.lower)
        return PoseState(
            start.upper,
            start.lower,
            self.reference,
            Trial(settings, seed, Pair(u, l), start),
        )

    def infer(
        self, engine: Engine, upper: Mesh, lower: Mesh, report: Progress
    ) -> PoseState:
        inputs = lower.pair(self.lower), upper.pair(self.upper)
        start = perf_counter()
        correction = engine.align(*inputs, report)
        elapsed = perf_counter() - start
        result = correction @ self.upper
        return replace(
            self,
            upper=result,
            ai=result,
            ai_input=self.upper,
            correction=correction,
            seconds=elapsed,
        )
