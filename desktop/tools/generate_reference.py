"""Run from the repository root in the original CUDA environment. Stdout is base64 NPZ."""

import base64
import contextlib
import csv
import hashlib
import io
import sys
from pathlib import Path


def generate() -> bytes:
    sys.path.insert(0, str(Path("GARF").resolve()))
    import garf_common as garf
    import numpy as np
    import torch
    from bitedata.poses import pose_rng, sample_pair
    from eval_bite import load_model

    root = Path("GARF/runs/saved_model/bite_garf_pub")
    model, path = load_model("last", str(root))
    model.cuda().eval()
    with open(path, "rb") as f:
        arrays = {"sha": hashlib.file_digest(f, "sha256").hexdigest()}
    with open(garf.SPLIT_CSV, encoding="utf-8-sig") as f:
        names = [r["set"] for r in csv.DictReader(f) if r["split"] == "val"]

    for i, variant in enumerate(("full", "cut")):
        with np.load(Path(garf.POINTS_DIR) / (names[i] + ".npz")) as z:
            pair = sample_pair(z, pose_rng(names[i]), 2500, cut_prob=float(i))
        data = {
            k: pair[k]
            for k in (
                "src_points",
                "ref_points",
                "src_normals",
                "ref_normals",
                "N_src",
                "N_ref",
            )
        }
        data.update(garf.pair_to_sample(pair, with_gt=False))

        poses, preds = [], []

        def capture(name, data=data):
            def hook(module, args, output):
                data[name] = output.feat.detach().cpu().numpy().copy()

            return hook

        def record(module, args, kwargs, output, poses=poses, preds=preds):
            poses.append(kwargs["x"].cpu().numpy().copy())
            preds.append(output["pred"].float().cpu().numpy())

        enc = model.feature_extractor.encoder
        hooks = [
            m.register_forward_hook(capture(n))
            for n, m in (
                ("stem", enc.embedding),
                ("first", enc.enc.enc0),
                ("latent", enc.dec),
            )
        ]
        hooks.append(model.denoiser.register_forward_hook(record, with_kwargs=True))
        torch.manual_seed(0)
        data["T"] = garf.predict_pairs(model, [pair])[0][0]
        for h in hooks:
            h.remove()
        data.update(poses=np.stack(poses), preds=np.stack(preds))
        arrays.update({variant + "_" + k: v for k, v in data.items()})
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


if __name__ == "__main__":
    with contextlib.redirect_stdout(sys.stderr):
        payload = generate()
    print(base64.b64encode(payload).decode())
