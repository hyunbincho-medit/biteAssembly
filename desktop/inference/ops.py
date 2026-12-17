"""PTv3 serialization and submanifold kernels for two independent point sets.
Based on Pointcept's PTv3 (MIT), GARF adaptation (GPL-3.0)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor


class Weights:
    """Read the checkpoint's original module names, without training dependencies."""

    def __init__(self, state: dict[str, Tensor], prefix: str = ""):
        self.state, self.prefix = state, prefix

    def sub(self, key: str) -> Weights:
        return Weights(self.state, self.prefix + key + ".")

    def __getitem__(self, key: str) -> Tensor:
        return self.state[self.prefix + key]

    def linear(self, name: str, x: Tensor) -> Tensor:
        return F.linear(
            x, self[name + ".weight"], self.state.get(self.prefix + name + ".bias")
        )

    def norm(self, name: str, x: Tensor) -> Tensor:
        return F.layer_norm(
            x, (x.size(-1),), self[name + ".weight"], self[name + ".bias"]
        )

    def bn(self, name: str, x: Tensor) -> Tensor:
        return F.batch_norm(
            x,
            self[name + ".running_mean"],
            self[name + ".running_var"],
            self[name + ".weight"],
            self[name + ".bias"],
            eps=1e-3,
        )


def attention(qkv: Tensor, heads: int, groups: int = 1) -> Tensor:
    n, width = qkv.shape
    q, k, v = qkv.reshape(groups, n // groups, 3, heads, width // (3 * heads)).permute(
        2, 0, 3, 1, 4
    )
    out = F.scaled_dot_product_attention(q, k, v)
    return out.transpose(1, 2).reshape(n, width // 3)


def serialize(grid: np.ndarray, batch: np.ndarray) -> np.ndarray:
    depth = int(grid.max()).bit_length()

    def morton(x: np.ndarray) -> np.ndarray:
        z = np.zeros(len(x), np.int64)
        for bit in reversed(range(depth)):
            for col in x.T:
                z = (z << 1) | ((col >> bit) & 1)
        return z

    def hilbert(x: np.ndarray) -> np.ndarray:
        x = x.copy()
        for bit in reversed(range(depth)):
            mask = 1 << bit
            for d in range(3):
                active = (x[:, d] & mask) != 0
                delta = (x[:, 0] ^ x[:, d]) & (mask - 1)
                x[:, 0] ^= np.where(active, mask - 1, delta)
                x[:, d] ^= np.where(active, 0, delta)
        z = morton(x)
        for shift in (1, 2, 4, 8, 16, 32):
            z ^= z >> shift
        return z

    swapped = grid[:, [1, 0, 2]]
    return np.stack(
        [morton(grid), morton(swapped), hilbert(grid), hilbert(swapped)]
    ) | (batch << (3 * depth))


class Level:
    def __init__(
        self,
        grid: np.ndarray,
        batch: np.ndarray,
        code: np.ndarray,
        rng: torch.Generator,
        device: torch.device,
    ):
        self.grid, self.batch, self.device = grid, batch, device
        self.code = code[torch.randperm(4, generator=rng).numpy()]
        self.orders = torch.from_numpy(self.code).to(device).argsort(stable=True)
        self.counts = np.bincount(batch).tolist()
        self._pairs: dict[int, list] = {}

    def down(self, rng: torch.Generator) -> tuple[Level, Tensor]:
        codes = self.code >> 3
        _, head, index = np.unique(codes[0], return_index=True, return_inverse=True)
        level = Level(
            self.grid[head] >> 1, self.batch[head], codes[:, head], rng, self.device
        )
        return level, torch.from_numpy(index).long().to(self.device)

    def pairs(self, k: int) -> list:
        if k not in self._pairs:
            # One lookup per occupied voxel. Native SubM mirrors half of the stencil.
            base = 256
            strides = np.array([base**2, base, 1], np.int64)
            keys = (self.grid + 3) @ strides + self.batch * base**3
            order = keys.argsort(kind="stable")
            sorted_keys = keys[order]
            pairs = []
            for delta in np.ndindex(k, k, k):
                offset = (np.array(delta) - k // 2) @ strides
                if offset == 0:
                    break
                target = keys - offset
                match = np.searchsorted(sorted_keys, target, side="left").clip(
                    max=len(keys) - 1
                )
                dst = np.flatnonzero(sorted_keys[match] == target)
                src = order[match[dst]]
                pairs.append(
                    tuple(
                        torch.as_tensor(x, dtype=torch.long, device=self.device)
                        for x in (src, dst)
                    )
                )
            self._pairs[k] = pairs
        return self._pairs[k]

    def conv(self, x: Tensor, weight: Tensor) -> Tensor:
        # spconv v2 KRSC storage (out, z, y, x, in)
        k = weight.shape[1]
        kernels = weight.flatten(1, 3).transpose(0, 1)
        mid = len(kernels) // 2
        y = F.linear(x, kernels[mid])
        pairs = self.pairs(k)
        for i in range(len(kernels)):
            if i == mid:
                continue
            dst, src = pairs[i] if i < mid else reversed(pairs[2 * mid - i])
            if len(src):
                y.index_add_(0, dst, F.linear(x[src], kernels[i]))
        return y

    def attend(self, qkv: Tensor, heads: int, index: int) -> Tensor:
        # Preserve FlashAttention's variable-length patch boundaries and wrap padding.
        order = self.orders[index % 4]
        out = torch.empty_like(qkv[:, : qkv.shape[1] // 3])
        for ids in order.split(self.counts):
            n, k = len(ids), 1024
            if n > k and n % k:
                ids_pad = torch.cat([ids, ids[-k : -(n % k)]])
            else:
                ids_pad = ids
            out[ids] = attention(qkv[ids_pad], heads, max(1, len(ids_pad) // k))[:n]
        return out
