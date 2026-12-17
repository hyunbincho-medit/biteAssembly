"""Standalone single-pair GARF inference. No upstream runtime imports."""

import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from .denoiser import step, velocity
from .encoder import encode
from .ops import Weights
from .preprocessing import Sample, prepare

BASE = (
    Path(sys.executable).parent
    if getattr(sys, "frozen", False)
    else Path(__file__).resolve().parents[1]
)
WEIGHTS = BASE / "weights/bite_garf.safetensors"
# torch.manual_seed(0), batch one, randn(2,7) then random_quaternions(2) on CUDA.
# Keep this data-independent noise identical on CPU (different RNG implementation).
INITIAL = [
    [0, 0, 0, 1, 0, 0, 0],
    [
        -0.32838690280914307,
        -1.0745419263839722,
        -0.3631439507007599,
        0.7315207719802856,
        0.4599219858646393,
        0.06872925907373428,
        -0.49862349033355713,
    ],
]
Progress = Callable[[int, str], None]


def idle(percent: int, label: str) -> None:
    pass


class Cancelled(Exception):
    pass


class Engine:
    def __init__(self, device: str = "auto", path: Path = WEIGHTS):
        self.device = (
            ("cuda" if torch.cuda.is_available() else "cpu")
            if device == "auto"
            else device
        )
        self.path = path
        self.weights: Weights | None = None

    @torch.inference_mode()
    def predict(
        self,
        sample: Sample,
        progress: Progress = idle,
        trace: dict | None = None,
        initial: np.ndarray | None = None,
    ) -> np.ndarray:
        device = self.device
        if self.weights is None:
            if not self.path.is_file():
                raise FileNotFoundError(f"모델 가중치를 찾을 수 없습니다. {self.path}")
            self.weights = Weights(load_file(str(self.path), device=device))
        w = self.weights
        xyz, normals, scale = (
            torch.as_tensor(a, device=device)
            for a in (sample.xyz, sample.normals, sample.scale)
        )
        x = torch.tensor(
            INITIAL if initial is None else initial, dtype=torch.float32, device=device
        )
        progress(12, f"{device.upper()} · 특징 추출")
        with torch.autocast("cuda", enabled=device == "cuda", dtype=torch.float16):
            features = encode(
                w.sub("feature_extractor.encoder"),
                xyz,
                normals,
                {} if trace is None else trace,
            )
        schedule = torch.arange(20, -1, -1, dtype=torch.float32) / 20
        for i in range(20):
            progress(18 + i * 4, f"{device.upper()} · AI 정렬 {i + 1}/20")
            with torch.autocast("cuda", enabled=device == "cuda", dtype=torch.float16):
                v = velocity(
                    w.sub("denoiser"),
                    x,
                    (schedule[i] * 1000).to(device),
                    xyz,
                    normals,
                    scale,
                    features,
                )
            if trace is not None:
                trace.setdefault("preds", []).append(v.float().cpu().numpy())
            x = step(x, v.float(), float(schedule[i + 1] - schedule[i]))
            if device == "cuda":
                torch.cuda.synchronize()
        result = x[1].double().cpu().numpy()
        if not np.isfinite(result).all():
            raise RuntimeError("모델 출력이 유효하지 않습니다.")
        return sample.matrix(result)

    def align(
        self, lower: tuple, upper: tuple, progress: Progress = idle
    ) -> np.ndarray:
        progress(3, "메시 표면 샘플링")
        sample = prepare(lower, upper)
        try:
            t = self.predict(sample, progress)
        except RuntimeError:
            if self.device != "cuda":
                raise
            self.weights = None
            self.device = "cpu"
            progress(10, "GPU 실행 실패 · CPU 재시도")
            t = None
        if t is None:
            t = self.predict(sample, progress)
        progress(100, f"{self.device.upper()} · 정렬 완료")
        return sample.to_mm(t)
