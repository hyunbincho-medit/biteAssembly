"""Triangle mesh plug-ins. Geometry is kept in raw file coordinates (mm)."""

from __future__ import annotations

import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import trimesh


@dataclass
class Mesh:
    path: Path
    vertices: np.ndarray
    faces: np.ndarray
    xform: np.ndarray = field(default_factory=lambda: np.eye(4))
    warnings: list[str] = field(default_factory=list)
    scale: float = 1.0
    stored: bool = False

    @property
    def is_meditmesh(self) -> bool:
        return self.path.suffix.lower() == ".meditmesh"

    @property
    def initial(self) -> np.ndarray:
        return (self.xform if self.stored else np.eye(4)) @ np.diag(
            [self.scale] * 3 + [1.0]
        )

    def points(self, transform: np.ndarray) -> np.ndarray:
        return self.vertices @ transform[:3, :3].T + transform[:3, 3]

    def pair(self, pose: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        matrix = self.initial if pose is None else pose @ self.initial
        return self.points(matrix), self.faces


class Loader(ABC):
    @abstractmethod
    def read(self, path: Path) -> Mesh: ...


class Standard(Loader):
    def read(self, path: Path) -> Mesh:
        with path.open("rb") as stream:
            obj = trimesh.load(stream, file_type=path.suffix.lower()[1:], process=False)
        if not isinstance(obj, trimesh.Trimesh):
            raise TypeError("삼각형 면이 있는 단일 메시를 선택하세요.")
        return Mesh(path, np.asarray(obj.vertices), np.asarray(obj.faces))


class Medit(Loader):
    def read(self, path: Path) -> Mesh:
        if not getattr(sys, "frozen", False):
            root = str(Path(__file__).resolve().parents[2])
            if root not in sys.path:
                sys.path.insert(0, root)
            # The Windows wheel embeds the turbojpeg DLL with a hashed filename.
            from importlib.metadata import distribution

            from jpeg4py import _cffi

            turbo = distribution("turbojpeg")
            dll = next(turbo.locate_file(f) for f in turbo.files if f.suffix == ".dll")
            _cffi.initialize((str(dll),))
        from meditmesh import load_mesh

        v, f, m = load_mesh(path, apply_xform=False, return_xform=True)
        # Keep raw vertices for switching frames. Mesh.initial applies XFORM once.
        return Mesh(path, v, f, m, stored=True)


LOADERS: dict[str, Loader] = {
    ".stl": Standard(),
    ".ply": Standard(),
    ".meditmesh": Medit(),
}


def validate(mesh: Mesh) -> Mesh:
    v, f = mesh.vertices, mesh.faces
    if (
        v.ndim != 2
        or v.shape[1] != 3
        or f.ndim != 2
        or f.shape[1] != 3
        or not len(v)
        or not len(f)
    ):
        raise ValueError("정점 또는 삼각형이 없는 메시입니다.")
    if not np.isfinite(v).all() or not np.isfinite(mesh.xform).all():
        raise ValueError("좌표 또는 변환 행렬에 NaN/Inf가 있습니다.")
    if f.min() < 0 or f.max() >= len(v):
        raise ValueError("메시의 삼각형 인덱스가 유효하지 않습니다.")
    obj = trimesh.Trimesh(v, f, process=False)
    obj.merge_vertices(merge_tex=True, merge_norm=True)
    ok = obj.nondegenerate_faces() & obj.unique_faces()
    if not ok.any():
        raise ValueError("면적이 있는 삼각형을 찾을 수 없습니다.")
    if not ok.all():
        mesh.warnings.append(f"퇴화 또는 중복 면 {int((~ok).sum()):,}개 제외")
        obj.update_faces(ok)
    obj.remove_unreferenced_vertices()
    counts = np.bincount(obj.edges_unique_inverse)
    if (counts > 2).any():
        mesh.warnings.append(
            "비매니폴드 모서리가 있습니다. 법선과 접촉 표시를 확인하세요."
        )
    if not obj.is_winding_consistent:
        mesh.warnings.append(
            "면 법선 방향이 일관되지 않습니다. 정렬 정확도에 영향을 줄 수 있습니다."
        )
    if obj.is_watertight and obj.volume < 0:
        obj.invert()
        mesh.warnings.append("닫힌 메시의 안쪽 법선을 바깥쪽으로 변경했습니다.")
    if not np.isfinite(obj.face_normals).all():
        raise ValueError("유효한 면 법선을 계산하지 못했습니다.")
    mesh.vertices = np.asarray(obj.vertices, dtype=float).copy()
    mesh.faces = np.asarray(obj.faces, dtype=np.int64).copy()
    return mesh


def load(path: Path) -> Mesh:
    loader = LOADERS.get(path.suffix.lower())
    if loader is None:
        raise ValueError("STL, PLY 또는 meditMesh 파일을 선택하세요.")
    try:
        if not path.stat().st_size:
            raise ValueError("빈 파일입니다.")
        return validate(loader.read(path))
    except Exception as exc:
        raise ValueError(
            f"{path.name}을(를) 읽을 수 없습니다. 파일과 형식을 확인하세요.\n{exc}"
        ) from exc
