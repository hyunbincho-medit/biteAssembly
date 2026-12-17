import json
import tempfile
from pathlib import Path

import numpy as np
import trimesh

from . import Mesh


def export_files(
    directory: Path,
    ext: str,
    lower: Mesh,
    upper: Mesh,
    pose: np.ndarray,
    ai: np.ndarray | None,
) -> Path:
    if ext not in ("ply", "stl"):
        raise ValueError("저장 형식은 STL 또는 PLY입니다.")
    from inference.metadata import SHA

    def description(m: Mesh) -> dict:
        return {
            "file": m.path.name,
            "scale_to_mm": m.scale,
            "stored_xform": m.xform.tolist(),
            "use_stored": m.stored,
            "initial": m.initial.tolist(),
        }

    info = {
        "unit": "mm",
        "vectors": "column",
        "frame": "loaded mandible",
        "lower": description(lower),
        "upper": description(upper),
        "ai": None if ai is None else ai.tolist(),
        "manual": (pose @ np.linalg.inv(ai if ai is not None else np.eye(4))).tolist(),
        "alignment": pose.tolist(),
        "final": (pose @ upper.initial).tolist(),
        "mandible_final": lower.initial.tolist(),
        "model": None
        if ai is None
        else {
            "name": "bite_garf_pub/last.ckpt",
            "sha256": SHA,
            "steps": 20,
            "seed": 0,
            "points_per_jaw": 2500,
        },
    }
    directory.mkdir(parents=True, exist_ok=True)
    # Publish only complete results, never overwrite an existing case.
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        staging = Path(tmp) / "pair"
        staging.mkdir()
        for label, m, t in [
            ("mandible", lower, lower.initial),
            ("maxilla_aligned", upper, pose @ upper.initial),
        ]:
            mesh = trimesh.Trimesh(m.points(t), m.faces, process=False)
            (staging / f"{label}.{ext}").write_bytes(mesh.export(file_type=ext))
        (staging / "transform.json").write_text(
            json.dumps(info, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf8",
        )
        for i in range(10000):
            result = directory / ("BiteResult" if i == 0 else f"BiteResult_{i:03}")
            if not result.exists():
                staging.rename(result)
                return result
    raise FileExistsError("다른 결과 저장 폴더를 선택하세요.")
