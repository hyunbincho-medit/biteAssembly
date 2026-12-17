"""Six-layer GARF denoiser, fixed two-part topology. Derived from GARF (GPL-3.0)."""

import math

import torch
import torch.nn.functional as F
from torch import Tensor

from .ops import Weights, attention


def embed(x: Tensor) -> Tensor:
    freq = 2.0 ** torch.arange(10, device=x.device)
    phase = x[:, None, :] * freq[:, None]
    return torch.cat((x, torch.stack((phase.sin(), phase.cos()), 2).flatten(1)), 1)


def rotate(q: Tensor, points: Tensor) -> Tensor:
    # Unit quaternions are scalar first.
    v = q[:, None, 1:]
    p = points.view(2, -1, 3)
    u = torch.linalg.cross(v, p)
    return (p + 2 * (q[:, None, :1] * u + torch.linalg.cross(v, u))).flatten(0, 1)


def adaptive(w: Weights, x: Tensor, t: Tensor) -> Tensor:
    emb = F.silu(w.linear("timestep_embbedder.linear_1", t))
    emb = F.silu(w.linear("timestep_embbedder.linear_2", emb))
    scale, shift = w.linear("linear", emb).chunk(2, dim=-1)
    return F.layer_norm(x, (512,)) * (1 + scale) + shift


def velocity(
    w: Weights,
    pose: Tensor,
    t: Tensor,
    xyz: Tensor,
    normals: Tensor,
    scale: Tensor,
    features: Tensor,
) -> Tensor:
    rot = pose[:, 3:]
    shape = torch.cat(
        (
            features,
            embed(rotate(rot, xyz)),
            embed(rotate(rot, normals)),
            embed(scale).repeat_interleave(len(xyz) // 2, 0),
        ),
        dim=-1,
    )
    cond = w.linear("param_fc", embed(pose)) + w["ref_part_emb.weight"].flip(0)
    x = cond.repeat_interleave(len(xyz) // 2, 0) + w.linear("shape_embedding", shape)
    phase = t * torch.exp(
        -math.log(10000.0) * torch.arange(128, device=t.device) / 128.0
    )
    time = torch.cat([phase.cos(), phase.sin()])[None, :].expand(2, -1)
    for i in range(6):
        layer = w.sub(f"transformer_layers.{i}")
        for j, name in enumerate(("self", "global")):
            norm = adaptive(
                layer.sub(f"norm{j + 1}"), x.view(2, -1, 512), time[:, None, :]
            )
            qkv = layer.linear(name + "_attn_to_qkv", norm.flatten(0, 1))
            x = x + layer.linear(name + "_attn_to_out.0", attention(qkv, 8, 2 - j))
        a, gate = layer.linear("ff.net.0.proj", layer.norm("norm3", x)).chunk(2, dim=-1)
        x = x + layer.linear("ff.net.2", a * F.gelu(gate))
    pooled = x.view(2, -1, 512).mean(1)

    def head(prefix: str) -> Tensor:
        m = w.sub(prefix)
        return m.linear("4", F.silu(m.linear("2", F.silu(m.linear("0", pooled)))))

    return torch.cat((head("mlp_out_trans"), head("mlp_out_rot")), dim=1)


def step(x: Tensor, v: Tensor, delta: float) -> Tensor:
    # Left multiply by exp(delta * angular velocity) and standardize sign.
    axis = delta * v[:, 3:]
    angle = axis.norm(dim=-1, keepdim=True)
    r = axis * (0.5 * torch.sinc(angle / (2 * math.pi)))
    s = (angle / 2).cos()
    q, p = x[:, 3:4], x[:, 4:]
    quat = torch.cat(
        [
            s * q - (r * p).sum(-1, keepdim=True),
            s * p + q * r + torch.linalg.cross(r, p),
        ],
        -1,
    )
    quat = F.normalize(quat)
    quat = torch.where(quat[:, :1] < 0, -quat, quat)
    upper = torch.cat([x[:, :3] + delta * v[:, :3], quat], 1)
    upper[0] = x[0]
    return upper
