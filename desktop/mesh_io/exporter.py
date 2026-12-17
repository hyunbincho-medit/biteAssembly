import json
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import trimesh

from core.evaluation import Geometry, evaluation
from core.session import PoseState

from . import Mesh


def export_files(
    directory: Path,
    ext: str,
    lower: Mesh,
    upper: Mesh,
    pose: np.ndarray | PoseState,
    ai: np.ndarray | None = None,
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

    state = pose if isinstance(pose, PoseState) else PoseState(upper=pose, ai=ai)
    pose, ai = state.upper, state.ai
    lower_final = state.lower @ lower.initial
    base = (
        state.trial.start.upper
        if state.trial
        else (state.reference.upper if state.reference else np.eye(4))
    )
    info = {
        "unit": "mm",
        "vectors": "column",
        "frame": "loaded mandible"
        if np.array_equal(state.lower, np.eye(4))
        else "display",
        "mandible_alignment": state.lower,
        "random": asdict(state.trial) if state.trial else None,
        "ai_input_upper": state.ai_input,
        "ai_correction": state.correction,
        "ai_seconds": state.seconds,
        "evaluation": evaluation(state, Geometry.from_points(upper.pair()[0]))
        if state.reference
        else None,
        "lower": description(lower),
        "upper": description(upper),
        "ai": None if ai is None else ai.tolist(),
        "manual": (pose @ np.linalg.inv(ai if ai is not None else base)).tolist(),
        "alignment": pose.tolist(),
        "final": (pose @ upper.initial).tolist(),
        "mandible_final": lower_final.tolist(),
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
            ("mandible", lower, lower_final),
            ("maxilla_aligned", upper, pose @ upper.initial),
        ]:
            mesh = trimesh.Trimesh(m.points(t), m.faces, process=False)
            (staging / f"{label}.{ext}").write_bytes(mesh.export(file_type=ext))
        (staging / "transform.json").write_text(
            json.dumps(
                info,
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
                default=lambda a: a.tolist(),
            ),
            encoding="utf8",
        )
        for i in range(10000):
            result = directory / ("BiteResult" if i == 0 else f"BiteResult_{i:03}")
            if not result.exists():
                staging.rename(result)
                return result
    raise FileExistsError("다른 결과 저장 폴더를 선택하세요.")
