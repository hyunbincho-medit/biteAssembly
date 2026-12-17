"""Extract exactly the trusted local Lightning checkpoint's inference tensors."""

import hashlib
from pathlib import Path

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parent / "GARF/runs/saved_model/bite_garf_pub/last.ckpt"
SHA = "692cdc8c42ba5c4c1f4d3cb4e9ac4e18543d388cfe9b7c0c5c493fd967a9ff43"


def main() -> None:
    with SOURCE.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
            raise ValueError(
                "Unexpected checkpoint hash. Verify source before loading."
            )
        f.seek(0)
        state = torch.load(f, map_location="cpu", weights_only=False)["state_dict"]
    out = ROOT / "weights/bite_garf.safetensors"
    out.parent.mkdir(exist_ok=True)
    save_file(state, str(out), metadata={"sha256": SHA})
    print(
        out,
        len(state),
        out.stat().st_size,
        state["feature_extractor.encoder.embedding.stem.conv.weight"].shape,
    )


if __name__ == "__main__":
    main()
