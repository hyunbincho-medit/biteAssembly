"""Random rigid transforms in the loaded, millimetre coordinate system."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

PRESETS = {
    "Easy": ("limited", 5, 2),
    "Normal": ("limited", 15, 5),
    "Hard": ("limited", 45, 10),
    "Extreme": ("full", 180, 30),
    "GARF Training": ("full", 180, 10),
}


@dataclass(frozen=True)
class Settings:
    rotation: str = "full"
    degrees: float = 180
    limits: tuple[float, float, float] = (10, 10, 10)
    upper: bool = True
    lower: bool = False  # v1.2.0: maxilla only by default, the mandible keeps its pose
    joint: bool = False
    recenter: bool = False

    def __post_init__(self) -> None:
        if not (self.upper or self.lower):
            raise ValueError("변환할 턱을 선택하세요.")
        if (
            self.rotation not in ("none", "limited", "full")
            or not 0 <= self.degrees <= 180
        ):
            raise ValueError("회전 방식과 범위를 확인하세요.")
        if len(self.limits) != 3 or not all(
            np.isfinite(v) and v >= 0 for v in self.limits
        ):
            raise ValueError("각 축의 이동 범위는 0 이상이어야 합니다.")
        if self.joint and not (self.upper and self.lower):
            raise ValueError("동일 변환은 두 턱을 모두 선택하세요.")

    def sample(self, pivot: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        t = np.eye(4)
        if self.rotation == "full":
            t[:3, :3] = Rotation.random(random_state=rng).as_matrix()
        elif self.rotation == "limited":
            axis = rng.normal(size=3)
            angle = np.deg2rad(rng.uniform(0, self.degrees))
            t[:3, :3] = Rotation.from_rotvec(
                axis * angle / np.linalg.norm(axis)
            ).as_matrix()
        offset = rng.uniform(-np.asarray(self.limits), self.limits)
        t[:3, 3] = offset - t[:3, :3] @ pivot
        if not self.recenter:
            t[:3, 3] += pivot
        return t

    def matrices(
        self, seed: int, upper: np.ndarray, lower: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        a, b = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))
        if self.joint:
            both = self.sample((upper + lower) / 2, a)
            return both, both.copy()
        return (
            self.sample(upper, a) if self.upper else np.eye(4),
            self.sample(lower, b) if self.lower else np.eye(4),
        )
