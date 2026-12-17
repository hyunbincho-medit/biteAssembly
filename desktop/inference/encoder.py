"""Bite GARF PTv3 forward pass, eval only. See licenses/."""

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from .ops import Level, Weights, serialize


def block(
    w: Weights, level: Level, x: Tensor, sparse: Tensor, heads: int, i: int
) -> Tensor:
    pos = level.conv(sparse, w["cpe.0.weight"]) + w["cpe.0.bias"].to(x.dtype)
    x = x + w.norm("cpe.2", w.linear("cpe.1", pos))
    qkv = w.linear("attn.qkv", w.norm("norm1.0", x))
    x = x + w.linear("attn.proj", level.attend(qkv, heads, i))
    return x + w.linear(
        "mlp.0.fc2", F.gelu(w.linear("mlp.0.fc1", w.norm("norm2.0", x)))
    )


def encode(
    w: Weights, xyz: Tensor, normals: Tensor, trace: dict, seed: int = 0
) -> Tensor:
    rng = torch.Generator().manual_seed(seed)
    grid = (
        torch.div(xyz - xyz.amin(0), 0.02, rounding_mode="trunc").long().cpu().numpy()
    )
    batch = np.repeat(np.arange(2, dtype=np.int64), len(grid) // 2)
    level = Level(grid, batch, serialize(grid, batch), rng, xyz.device)
    stem = w.sub("embedding.stem")
    x = level.conv(torch.cat([xyz, normals], -1), stem["conv.weight"])
    x = F.gelu(stem.bn("norm", x))
    trace["stem"] = x
    parents = []
    for s, depth in enumerate((2, 2, 6, 2)):
        stage = w.sub(f"enc.enc{s}")
        if s:
            child, idx = level.down(rng)
            parents.append((level, x, idx))
            level = child
            proj = stage.linear("down.proj", x)
            pooled = proj.new_full((len(level.grid), proj.size(1)), -torch.inf)
            pooled.scatter_reduce_(0, idx[:, None].expand_as(proj), proj, "amax")
            x = F.gelu(stage.bn("down.norm.0", pooled))
        for i in range(depth):
            x = block(stage.sub(f"block{i}"), level, x, x, 2 << s, i)
        if not s:
            trace["first"] = x
    for s in (2, 1, 0):
        stage = w.sub(f"dec.dec{s}")
        level, parent, idx = parents.pop()
        skip = F.gelu(
            stage.bn("up.proj_skip.1", stage.linear("up.proj_skip.0", parent))
        )
        child = F.gelu(stage.bn("up.proj.1", stage.linear("up.proj.0", x)))
        x = skip + child[idx]
        # Upstream unpool updates parent.feat, leaving the sparse tensor at the skip projection.
        for i in range(2):
            x = block(
                stage.sub(f"block{i}"),
                level,
                x,
                skip if i == 0 else x,
                (4, 8, 16)[s],
                i,
            )
    trace["latent"] = x
    return x
