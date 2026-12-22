"""GARF TorchScript inference (T-015-E006 non-EMA weights, exported by T-018).

Contract (GARF/torchscript/README.md): mandible points, mandible normals, maxilla
points, maxilla normals; 2,500 points per jaw, float32, millimetres, unit normals.
The module normalizes internally, so callers pass scene coordinates unchanged.
The result is a float64 [K, 4, 4] rigid transform from maxilla scene coordinates
to mandible scene coordinates. K = 1, one-step initialization then 20 steps.
"""

from __future__ import annotations

import hashlib
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

BASE = (
    Path(sys.executable).parent
    if getattr(sys, "frozen", False)
    else Path(__file__).resolve().parents[1]
)
MODEL = BASE / "weights" / "garf_ts.pt"
SHA256 = "39d289cfb332b109b2f039c6124cb6ac1cfc45724bc706044d7a1990231ced07"
SIZE = 225_219_859
INFO = {
    "name": "GARF T-015-E006 (non-EMA, epoch 259) TorchScript",
    "file": "garf_ts.pt",
    "source": "T-018",
    "sha256": SHA256,
    "points_per_jaw": 2500,
    "samples": 1,
    "steps": 20,
    "one_step_init": True,
    "seed": 0,
}
POINTS = 2500
# torch.manual_seed(0); initial_poses(1) on CUDA ([translation, quaternion wxyz] per
# part). Identical to T-018 sample/initial.f32[0]. Part 0 is overwritten by the model.
# Fixed here so that CPU runs start from the same pose as CUDA runs.
INITIAL = np.array(
    [
        [
            [
                -0.9246624112129211,
                -0.42534422874450684,
                -2.643845796585083,
                0.13742752373218536,
                -0.4197193682193756,
                0.7020975947380066,
                -0.5585771203041077,
            ],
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
    ],
    dtype=np.float32,
)
DEVICES = ("auto", "cuda", "cpu")
Progress = Callable[[int, str], None]


def idle(percent: int, label: str) -> None:
    pass


class Cancelled(Exception):
    pass


class ModelError(Exception):
    """Missing, damaged or incompatible model file. Never retried on another device."""


class DeviceError(Exception):
    """The requested device cannot be used."""


class InvalidOutput(RuntimeError):
    """Non-finite or non-rigid model output."""


@dataclass(frozen=True)
class Prediction:
    matrix: np.ndarray
    device: str
    seconds: float
    first_call: bool
    load_seconds: float | None = None
    fallback: str | None = None


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def rigid_error(t: np.ndarray) -> str | None:
    """Return a reason if t is not a finite proper rigid 4x4 transform."""
    t = np.asarray(t)
    if t.shape != (4, 4):
        return f"행렬 크기 {t.shape}"
    if not np.isfinite(t).all():
        return "NaN 또는 Inf"
    r = t[:3, :3]
    if np.abs(r.T @ r - np.eye(3)).max() > 1e-6:
        return "회전 행렬 직교성 오류"
    if abs(np.linalg.det(r) - 1) > 1e-6:
        return "회전 행렬식 오류(반사 또는 배율)"
    if np.abs(t[3] - [0, 0, 0, 1]).max() > 1e-9:
        return "동차 좌표 마지막 행 오류"
    return None


def check_inputs(*arrays: np.ndarray) -> None:
    for a in arrays:
        a = np.asarray(a)
        if a.ndim != 2 or a.shape[1] != 3 or len(a) < 16:
            raise ValueError("모델 입력은 (n, 3) 점과 법선이어야 합니다.")
        if not np.isfinite(a).all():
            raise ValueError("모델 입력에 NaN 또는 Inf가 있습니다.")
    for normals in arrays[1::2]:
        norm = np.linalg.norm(normals, axis=1)
        if np.abs(norm - 1).max() > 1e-3:
            raise ValueError("법선은 단위 벡터여야 합니다.")


class Engine:
    """Thread-safe single-pair TorchScript runner with CUDA → CPU fallback in auto mode."""

    def __init__(self, device: str = "auto", path: Path = MODEL, verify: bool = True):
        if device not in DEVICES:
            raise ValueError(f"지원하지 않는 장치입니다: {device}")
        self.requested = device
        self.path = Path(path)
        self.verify = verify
        self.verified = False
        self.module = None
        self.device: str | None = None
        self.load_seconds: float | None = None
        self.warmup_seconds: float | None = None
        self.calls = 0
        self.fallback: str | None = None
        self.lock = threading.RLock()

    # ----------------------------------------------------------------- loading
    def resolve(self) -> str:
        import torch

        if self.requested == "cpu":
            return "cpu"
        if torch.cuda.is_available():
            return "cuda"
        if self.requested == "cuda":
            raise DeviceError(
                "CUDA를 사용할 수 없습니다. 장치를 자동 또는 CPU로 바꾸세요."
            )
        return "cpu"

    def check_file(self) -> None:
        if not self.path.is_file():
            raise ModelError(
                f"모델 파일을 찾을 수 없습니다. 배포 폴더의 weights를 복구하세요.\n{self.path}"
            )
        if self.verify and not self.verified:
            if self.path.stat().st_size != SIZE or file_sha256(self.path) != SHA256:
                raise ModelError(
                    "모델 파일이 손상되었거나 다른 버전입니다. "
                    f"weights/garf_ts.pt를 복구하세요.\n{self.path}"
                )
            self.verified = True

    def load(self, device: str | None = None, progress: Progress = idle) -> float:
        """Load the module on device. Returns the load time in seconds."""
        import torch

        with self.lock:
            device = device or self.resolve()
            self.check_file()
            progress(5, f"{device.upper()} · 모델 불러오기")
            # Same numerics as T-018 validation (fuser changes CUDA results ~0.003°).
            torch._C._jit_set_texpr_fuser_enabled(False)
            start = perf_counter()
            try:
                # torch.jit.load(str) opens the path with C fopen, which fails on
                # non-ASCII Windows paths (e.g. Korean folder names): pass a file object.
                with open(self.path, "rb") as f:
                    module = torch.jit.load(f, map_location=device)
            except OSError as exc:
                raise ModelError(f"모델 파일을 열지 못했습니다.\n{exc}") from exc
            except RuntimeError as exc:
                if device == "cuda" and "CUDA" in str(exc).upper():
                    raise
                raise ModelError(f"모델을 불러오지 못했습니다.\n{exc}") from exc
            module.eval()
            self.module, self.device = module, device
            self.load_seconds = perf_counter() - start
            self.calls = 0
            return self.load_seconds

    def unload(self) -> None:
        with self.lock:
            cuda = self.device == "cuda"
            self.module = None
            self.device = None
            self.calls = 0
            if cuda:
                import torch

                torch.cuda.empty_cache()

    def device_name(self) -> str:
        if self.device == "cuda":
            import torch

            return "CUDA · " + torch.cuda.get_device_name(0)
        if self.device == "cpu":
            import torch

            return f"CPU · {torch.get_num_threads()} 스레드"
        return "미준비"

    def prepare(self, progress: Progress = idle) -> None:
        """Load and, on CUDA, run one synthetic call so later calls skip profiling."""
        with self.lock:
            if self.module is None:
                try:
                    self.load(progress=progress)
                except RuntimeError as exc:
                    self._fall_back(exc, progress)
            if self.device == "cuda" and self.calls == 0:
                p, n = synthetic_jaw()
                start = perf_counter()
                try:
                    self._forward(p, n, p + [0, 0, 12], n)
                except RuntimeError as exc:
                    self._fall_back(exc, progress)
                    return
                self.warmup_seconds = perf_counter() - start

    # --------------------------------------------------------------- inference
    def _forward(self, lower_points, lower_normals, upper_points, upper_normals):
        import torch

        tensors = [
            torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(self.device)
            for a in (lower_points, lower_normals, upper_points, upper_normals)
        ]
        initial = torch.from_numpy(INITIAL).to(self.device)
        with torch.inference_mode():
            out = self.module(*tensors, 1, 20, initial, True)
            if self.device == "cuda":
                torch.cuda.synchronize()
        self.calls += 1
        t = out.cpu().numpy()[0].astype(np.float64)
        reason = rigid_error(t)
        if reason:
            raise InvalidOutput(f"모델 출력이 유효하지 않습니다 ({reason}).")
        return t

    def _fall_back(self, exc: Exception, progress: Progress) -> None:
        if self.requested != "auto" or self.device == "cpu":
            raise exc
        self.unload()
        self.fallback = f"{type(exc).__name__}: {exc}"[:300]
        progress(10, "GPU 실행 실패 · CPU로 다시 시도")
        self.load("cpu", progress)

    def align(
        self,
        lower_points: np.ndarray,
        lower_normals: np.ndarray,
        upper_points: np.ndarray,
        upper_normals: np.ndarray,
        progress: Progress = idle,
    ) -> Prediction:
        check_inputs(lower_points, lower_normals, upper_points, upper_normals)
        with self.lock:
            loaded = None
            if self.module is None:
                try:
                    loaded = self.load(progress=progress)
                except RuntimeError as exc:
                    self._fall_back(exc, progress)
                    loaded = self.load_seconds
            progress(
                15,
                f"{self.device.upper()} · AI 정렬"
                + (" · 최초 실행 준비 포함" if self.calls == 0 else ""),
            )
            args = (lower_points, lower_normals, upper_points, upper_normals)
            first = self.calls == 0
            start = perf_counter()
            try:
                t = self._forward(*args)
            except RuntimeError as exc:
                self._fall_back(exc, progress)
                loaded = self.load_seconds
                first = True
                start = perf_counter()
                t = self._forward(*args)
            return Prediction(
                t,
                self.device,
                perf_counter() - start,
                first,
                loaded,
                self.fallback,
            )


def synthetic_jaw(n: int = POINTS) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic arch-shaped surface used only to warm up the CUDA graph."""
    rng = np.random.default_rng(0)
    a = rng.uniform(-1.2, 1.2, n)
    w = rng.uniform(-4, 4, n)
    p = np.stack([25 * np.sin(a), 20 * np.cos(a) - 10, w], 1)
    normals = np.stack([np.sin(a), np.cos(a), np.zeros(n)], 1)
    return p.astype(np.float32), normals.astype(np.float32)
