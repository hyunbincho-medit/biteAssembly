"""Undo snapshots. All poses operate after file scale and the stored meditMesh xform."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np

from .random_transform import Settings

if TYPE_CHECKING:
    from core.pipeline import Run
    from inference.garf_ts import Engine, Progress
    from mesh_io import Mesh
    from refinement import Refinement

CHOICES = ("input", "ai", "refined", "gt")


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
    refinement: Refinement | None = None
    run: Run | None = None
    choice: str | None = None  # result the current maxilla pose was taken from

    def mark_reference(self) -> PoseState:
        return PoseState(self.upper, self.lower, Pair(self.upper, self.lower))

    def with_gt(self, enabled: bool) -> PoseState:
        """Use (or stop using) the loaded positions as GT. No jaw moves."""
        if enabled:
            return replace(self, reference=Pair())
        choice = None if self.choice == "gt" else self.choice
        return replace(self, reference=None, choice=choice)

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

    def result(self, choice: str) -> np.ndarray | None:
        """Pose of a stored result: AI input, AI output, refined output or GT."""
        if choice == "input":
            return self.ai_input
        if choice == "ai":
            return self.ai
        if choice == "refined":
            r = self.refinement
            return r.pose if r is not None and r.usable else None
        if choice == "gt":
            return None if self.reference is None else self.target()
        raise ValueError(choice)

    def select(self, choice: str) -> PoseState:
        """Show a stored result. Never runs the model again."""
        pose = self.result(choice)
        if pose is None:
            raise ValueError("선택한 결과가 없습니다.")
        return replace(self, upper=pose.copy(), choice=choice)

    def base(self) -> np.ndarray:
        """Pose that manual edits are measured from."""
        if self.choice is not None and self.result(self.choice) is not None:
            return self.result(self.choice)
        if self.ai is not None:
            return self.ai
        if self.trial:
            return self.trial.start.upper
        return self.reference.upper if self.reference else np.eye(4)

    def infer(
        self,
        engine: Engine,
        upper: Mesh,
        lower: Mesh,
        report: Progress,
        method: str | None = "w07_a15_lp",
    ) -> PoseState:
        from core.pipeline import align

        start = perf_counter()
        gt = self.target() if self.reference is not None else None
        run = align(engine, upper, lower, self.upper, self.lower, report, method, gt=gt)
        elapsed = perf_counter() - start
        refined = run.refinement.usable and run.refinement.status == "ok"
        return replace(
            self,
            upper=(run.refinement.pose if refined else run.ai).copy(),
            ai=run.ai,
            ai_input=self.upper,
            correction=run.correction,
            seconds=elapsed,
            refinement=run.refinement,
            run=run,
            choice="refined" if refined else "ai",
        )

    def with_refinement(self, refinement: Refinement, metrics: dict) -> PoseState:
        """Attach a refinement computed later from the stored AI pose."""
        run = self.run
        if run is not None:
            run = replace(
                run,
                refinement=refinement,
                metrics={**run.metrics, **metrics},
                timing={**run.timing, "refine_s": refinement.seconds},
            )
        state = replace(self, refinement=refinement, run=run)
        return state.select("refined") if refinement.status == "ok" else state
