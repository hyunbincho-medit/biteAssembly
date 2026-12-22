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
    inputs: bool = False,
) -> Path:
    """Write the aligned pair and transform.json into a new BiteResult folder.

    With ``inputs`` and a random transform applied, also writes the randomly transformed
    input pair (maxilla_input, mandible_input) exactly as the AI received it.
    """
    if ext not in ("ply", "stl"):
        raise ValueError("저장 형식은 STL 또는 PLY입니다.")
    from version import APP_NAME, VERSION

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
    base = state.base()
    run = state.run
    info = {
        "app": {"name": APP_NAME, "version": VERSION},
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
        "refinement": None if state.refinement is None else state.refinement.record(),
        "refined": None
        if state.result("refined") is None
        else state.result("refined").tolist(),
        "selected": state.choice,
        "manual_base": base.tolist(),
        "manual": (pose @ np.linalg.inv(base)).tolist(),
        "alignment": pose.tolist(),
        "final": (pose @ upper.initial).tolist(),
        "mandible_final": lower_final.tolist(),
        "run": None if run is None else run.record(),
        "model": None if run is None else run.model,
    }
    meshes = [
        ("mandible", lower, lower_final),
        ("maxilla_aligned", upper, pose @ upper.initial),
    ]
    trial = state.trial
    if inputs and trial is not None:
        start = [trial.start.upper @ upper.initial, trial.start.lower @ lower.initial]
        meshes += [
            ("maxilla_input", upper, start[0]),
            ("mandible_input", lower, start[1]),
        ]
        info["random_input"] = {
            "saved": True,
            "maxilla_input": {"file": f"maxilla_input.{ext}", "final": start[0]},
            "mandible_input": {"file": f"mandible_input.{ext}", "final": start[1]},
        }
    else:
        info["random_input"] = {
            "saved": False,
            "reason": "not requested" if not inputs else "no random transform",
        }
    directory.mkdir(parents=True, exist_ok=True)
    # Publish only complete results, never overwrite an existing case.
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        staging = Path(tmp) / "pair"
        staging.mkdir()
        for label, m, t in meshes:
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
