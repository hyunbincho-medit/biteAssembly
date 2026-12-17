"""Check every deployed tensor against the approved Lightning state_dict."""

from pathlib import Path

import torch
from safetensors.torch import load_file

from inference.metadata import SHA
from tools.extract_weights import ROOT, SOURCE
from tools.extract_weights import SHA as SOURCE_SHA


def verify(weights: Path) -> None:
    if SOURCE_SHA != SHA:
        raise ValueError("The source hash does not match the export metadata")
    snapshot = torch.load(SOURCE, weights_only=True, map_location="cpu", mmap=True)[
        "state_dict"
    ]
    tensors = load_file(str(weights))
    if tensors.keys() != snapshot.keys():
        raise ValueError("Different state_dict keys")
    for key, value in snapshot.items():
        if value.dtype != tensors[key].dtype or not torch.equal(value, tensors[key]):
            raise ValueError(f"Weight mismatch at {key}")
    print(
        "Verified",
        len(tensors),
        "tensors,",
        sum(t.numel() for t in tensors.values()),
        "values",
    )


if __name__ == "__main__":
    verify(ROOT / "weights/bite_garf.safetensors")
