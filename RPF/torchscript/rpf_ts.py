"""RPF(Rectified Point Flow) 교합 추론을 TorchScript로 내보낼 수 있게 다시 쓴 구현.

원본(RPF/upstream, PTv3 인코더 + PointCloudDiT)과 같은 계산을 PyTorch 기본 연산만으로 합니다.
spconv, flash-attn, torch_scatter, addict, diffusers, lightning에 의존하지 않으므로
torch.jit.script → .pt → Windows C++ libtorch에서 불러 쓸 수 있습니다. 가중치는 학습된 체크포인트를 그대로 씁니다
(export_ts.py가 이름을 바꿔 옮김).

원본과 다른 점 (의도된 것):
- spconv SubMConv3d → submanifold 3D conv를 정렬·검색(searchsorted)으로 구현. 좌표가 겹치지 않으면 spconv와 같은 값.
  같은 voxel에 점이 여러 개면 spconv는 이웃 칸의 점 하나를 GPU 해시 경쟁으로 골라(실행마다 바뀜) 쓰는데,
  여기서는 '행 번호가 가장 작은 점'으로 고정합니다(결정적, 실제 입력에서 spconv가 가장 자주 고르는 쪽).
  자기 칸(중심)은 spconv처럼 자기 자신만 씁니다.
- flash-attn → torch.nn.functional.scaled_dot_product_attention (half_attention=True면 fp16으로 계산, 원본과 같음)
- PTv3의 직렬화 순서 무작위 섞기(shuffle_orders) 끔 → 블록마다 z, z-trans, hilbert, hilbert-trans 순서로 고정
- 한 번에 교합 한 쌍(B=1)만 처리. 답 여러 개(num_samples)는 DiT에서 한 batch로 같이 계산
- 계산은 float32 (원본은 fp16 autocast). attention만 half_attention 설정을 따름

입출력 (forward):
  lower_points, lower_normals: (n_l, 3) 하악 점·단위 법선 (mm)
  upper_points, upper_normals: (n_u, 3) 상악 점·단위 법선 (mm)  — 학습은 턱마다 2,500점
  num_samples: 답 개수 K, num_steps: 흐름 적분 단계 (학습 설정 50)
  noise: (K, n_l+n_u, 3) 시작 잡음 (없으면 torch.randn)
  반환: (K, 4, 4) float64 — 상악 좌표(mm) → 하악 좌표(mm)로 옮기는 강체 변환
"""
import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

SCALE_UNIT_MM = 50.0     # 학습 데이터 단위(mm/50). DiT의 크기 임베딩이 이 단위의 크기를 받습니다.
GRID_SIZE = 0.02         # PTv3 voxel 크기 (정규화 좌표)


# ----------------------------------------------------------------------------------------------
# 직렬화 (원본 serialization/z_order.py, hilbert.py와 같은 부호)
# ----------------------------------------------------------------------------------------------
def bit_length(v: int) -> int:
    n = 0
    while v > 0:
        v = v >> 1
        n += 1
    return n


def z_order_encode(g: Tensor, depth: int) -> Tensor:
    x, y, z = g[:, 0], g[:, 1], g[:, 2]
    key = torch.zeros_like(x)
    for i in range(depth):
        key = key | (((x >> i) & 1) << (3 * i + 2)) | (((y >> i) & 1) << (3 * i + 1)) | (((z >> i) & 1) << (3 * i))
    return key


def _right_shift(b: Tensor, k: int) -> Tensor:
    n = b.shape[-1]
    if n <= k:
        return torch.zeros_like(b)
    return torch.cat([torch.zeros_like(b[:, :k]), b[:, :n - k]], dim=-1)


def _gray2binary(gray: Tensor) -> Tensor:
    n = gray.shape[-1]
    p = 1
    while p < n:
        p = p * 2
    shift = p // 2
    while shift > 0:
        gray = torch.logical_xor(gray, _right_shift(gray, shift))
        shift = shift // 2
    return gray


def hilbert_encode(locs: Tensor, num_bits: int) -> Tensor:
    num_dims = 3
    shifts = torch.arange(num_bits - 1, -1, -1, device=locs.device)
    gray = ((locs.unsqueeze(-1) >> shifts) & 1).to(torch.uint8)            # (N, 3, bits) 큰 자리부터
    for bit in range(num_bits):
        for dim in range(num_dims):
            mask = gray[:, dim, bit]
            gray[:, 0, bit + 1:] = torch.logical_xor(gray[:, 0, bit + 1:], mask[:, None]).to(torch.uint8)
            to_flip = torch.logical_and(
                torch.logical_not(mask[:, None]).repeat(1, num_bits - bit - 1),
                torch.logical_xor(gray[:, 0, bit + 1:], gray[:, dim, bit + 1:]))
            gray[:, dim, bit + 1:] = torch.logical_xor(gray[:, dim, bit + 1:], to_flip).to(torch.uint8)
            gray[:, 0, bit + 1:] = torch.logical_xor(gray[:, 0, bit + 1:], to_flip).to(torch.uint8)
    gray = gray.transpose(1, 2).reshape(-1, num_bits * num_dims)
    hb = _gray2binary(gray).to(torch.int64)
    L = num_bits * num_dims
    w = torch.ones(L, dtype=torch.int64, device=locs.device) << torch.arange(L - 1, -1, -1, device=locs.device)
    return (hb * w).sum(-1)


def serialize(grid: Tensor, depth: int) -> Tuple[Tensor, Tensor, Tensor]:
    """grid (n,3) int64 → code, order, inverse (각 (4, n)); 순서: z, z-trans, hilbert, hilbert-trans."""
    gt = torch.stack([grid[:, 1], grid[:, 0], grid[:, 2]], 1)
    code = torch.stack([z_order_encode(grid, depth), z_order_encode(gt, depth),
                        hilbert_encode(grid, depth), hilbert_encode(gt, depth)])
    order = torch.sort(code, dim=1, stable=True)[1]
    return code, order, inverse_of(order)


def inverse_of(order: Tensor) -> Tensor:
    n = order.shape[1]
    src = torch.arange(n, device=order.device).repeat(order.shape[0], 1)
    return torch.zeros_like(order).scatter_(1, order, src)


def group_sorted(keys: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """keys (n,) → 정렬 순서, 정렬된 값, 정렬된 각 원소의 그룹 번호, 그룹 시작 표시."""
    sk, order = torch.sort(keys, stable=True)
    new = torch.ones_like(sk, dtype=torch.bool)
    if sk.shape[0] > 1:
        new[1:] = sk[1:] != sk[:-1]
    gid = torch.cumsum(new.to(torch.int64), 0) - 1
    return order, sk, gid, new


# ----------------------------------------------------------------------------------------------
# submanifold sparse conv (spconv SubMConv3d 대체)
# ----------------------------------------------------------------------------------------------
def subm_neighbors(grid: Tensor, ks: int, prefer_first: bool = True) -> Tensor:
    """grid (n,3) int64 → (n, ks^3) 이웃 행 번호. 없는 칸은 n (0 특징 행). 커널 순서는 spconv 가중치 [kx, ky, kz]와 같음.

    같은 칸에 점이 여럿이면 이웃으로는 그중 하나만 씀: prefer_first면 행 번호가 가장 작은 점(실제 입력에서 spconv가
    가장 자주 고르는 쪽, 약 58%), 아니면 가장 큰 점.
    """
    n = grid.shape[0]
    r = ks // 2
    g = grid + r
    S = int(g.max().item()) + r + 1
    key = (g[:, 0] * S + g[:, 1]) * S + g[:, 2]
    order, sk, gid, new = group_sorted(key)
    uk = sk[new]
    G = uk.shape[0]
    rep = torch.zeros(G, dtype=torch.int64, device=grid.device).scatter_reduce(
        0, gid, order, 'amin' if prefer_first else 'amax', include_self=False)
    kk = torch.arange(ks * ks * ks, device=grid.device)
    off = torch.stack([kk // (ks * ks), (kk // ks) % ks, kk % ks], 1) - r                        # (K, 3) [kx, ky, kz]
    q = g.unsqueeze(1) + off.unsqueeze(0)                                                        # (n, K, 3)
    qk = (q[:, :, 0] * S + q[:, :, 1]) * S + q[:, :, 2]
    pos = torch.searchsorted(uk, qk.reshape(-1)).clamp(max=G - 1).reshape(n, -1)
    hit = uk[pos] == qk
    nbr = torch.where(hit, rep[pos], torch.full_like(pos, n))
    center = (ks * ks * ks) // 2
    nbr[:, center] = torch.arange(n, device=grid.device)
    return nbr


class SubMConv(nn.Module):
    def __init__(self, cin: int, cout: int, ks: int, bias: bool):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(cout, ks, ks, ks, cin))       # spconv와 같은 배치
        if bias:
            self.bias = nn.Parameter(torch.zeros(cout))
        else:
            self.register_parameter('bias', None)

    def forward(self, feat: Tensor, nbr: Tensor) -> Tensor:
        n, cin = feat.shape[0], feat.shape[1]
        K = nbr.shape[1]
        x = torch.cat([feat, feat.new_zeros(1, cin)], 0)[nbr].reshape(n, K * cin)
        out = x @ self.weight.reshape(self.weight.shape[0], K * cin).t()
        b = self.bias
        if b is not None:
            out = out + b
        return out


# ----------------------------------------------------------------------------------------------
# PTv3 인코더 (object-level block, enable_flash 경로와 같은 patch 구성)
# ----------------------------------------------------------------------------------------------
class SerialAttention(nn.Module):
    def __init__(self, channels: int, heads: int, patch: int, half_attention: bool):
        super().__init__()
        self.qkv = nn.Linear(channels, channels * 3)
        self.proj = nn.Linear(channels, channels)
        self.channels = channels
        self.heads = heads
        self.patch = patch
        self.half_attention = half_attention

    def forward(self, feat: Tensor, order: Tensor, inverse: Tensor) -> Tensor:
        n = feat.shape[0]
        P = self.patch
        pad = torch.arange(n, device=feat.device)
        K = n
        if n > P:
            n_pad = (n + P - 1) // P * P
            pad = torch.arange(n_pad, device=feat.device)
            r = n % P
            if r != 0:
                pad[n_pad - P + r:] = pad[n_pad - 2 * P + r:n_pad - P].clone()
            K = P
        C, H = self.channels, self.heads
        qkv = self.qkv(feat)[order[pad]].reshape(-1, K, 3, H, C // H).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if self.half_attention and q.is_cuda:
            q, k, v = q.half(), k.half(), v.half()
        o = F.scaled_dot_product_attention(q, k, v)
        o = o.to(feat.dtype).transpose(1, 2).reshape(-1, C)
        return self.proj(o[inverse])


class Mlp(nn.Module):
    def __init__(self, c: int, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(c, hidden)
        self.fc2 = nn.Linear(hidden, c)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class PTBlock(nn.Module):
    def __init__(self, c: int, heads: int, patch: int, order_index: int, half_attention: bool):
        super().__init__()
        self.cpe_conv = SubMConv(c, c, 3, True)
        self.cpe_fc = nn.Linear(c, c)
        self.cpe_norm = nn.LayerNorm(c)
        self.norm1 = nn.LayerNorm(c)
        self.attn = SerialAttention(c, heads, patch, half_attention)
        self.norm2 = nn.LayerNorm(c)
        self.mlp = Mlp(c, c * 4)
        self.order_index = order_index

    def forward(self, feat: Tensor, nbr: Tensor, order: Tensor, inverse: Tensor, cpe_in: Tensor) -> Tensor:
        # cpe_in: 위치 conv 입력. 보통 feat와 같고, decoder 첫 블록만 skip 경로 특징 (원본 PTv3 동작, Unpool 참고)
        feat = feat + self.cpe_norm(self.cpe_fc(self.cpe_conv(cpe_in, nbr)))
        feat = feat + self.attn(self.norm1(feat), order[self.order_index], inverse[self.order_index])
        feat = feat + self.mlp(self.norm2(feat))
        return feat


class Pool(nn.Module):
    """SerializedPooling(stride 2, max)."""

    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.proj = nn.Linear(cin, cout)
        self.norm = nn.BatchNorm1d(cout, eps=1e-3, momentum=0.01)
        self.cout = cout

    def forward(self, feat: Tensor, grid: Tensor, code: Tensor, depth: int
                ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, int]:
        pd = 1 if depth >= 1 else 0
        code = code >> (pd * 3)
        order0, _, gid, new = group_sorted(code[0])
        G = int(gid[-1].item()) + 1
        cluster = torch.empty_like(gid).scatter_(0, order0, gid)          # 원래 점 → 묶음 번호 (code 오름차순)
        head = order0[new]
        code = code[:, head]
        order = torch.sort(code, dim=1, stable=True)[1]
        f = self.proj(feat)
        pooled = torch.zeros(G, self.cout, dtype=f.dtype, device=f.device).scatter_reduce(
            0, cluster.unsqueeze(1).expand(-1, self.cout), f, 'amax', include_self=False)
        pooled = F.gelu(self.norm(pooled))
        return pooled, grid[head] >> pd, code, order, inverse_of(order), cluster, depth - pd


class Unpool(nn.Module):
    def __init__(self, cin: int, cskip: int, cout: int):
        super().__init__()
        self.proj = nn.Linear(cin, cout)
        self.proj_norm = nn.BatchNorm1d(cout, eps=1e-3, momentum=0.01)
        self.skip = nn.Linear(cskip, cout)
        self.skip_norm = nn.BatchNorm1d(cout, eps=1e-3, momentum=0.01)

    def forward(self, feat: Tensor, skip: Tensor, cluster: Tensor) -> Tuple[Tensor, Tensor]:
        """반환: (합친 특징, skip 경로 특징).

        원본 SerializedUnpooling은 parent.feat에 위 레벨 특징을 더한 뒤 spconv 텐서는 갱신하지 않아서,
        다음 블록의 위치 conv(CPE)는 skip 경로 특징만 받습니다. 학습된 가중치가 이 동작에 맞춰져 있으므로 그대로 따릅니다.
        """
        p = F.gelu(self.proj_norm(self.proj(feat)))
        s = F.gelu(self.skip_norm(self.skip(skip)))
        return s + p[cluster], s


class EncStage(nn.Module):
    """stage 1~4: pooling + 블록들."""

    def __init__(self, cin: int, c: int, depth: int, heads: int, patch: int, half_attention: bool):
        super().__init__()
        self.down = Pool(cin, c)
        self.blocks = nn.ModuleList([PTBlock(c, heads, patch, i % 4, half_attention) for i in range(depth)])


class DecStage(nn.Module):
    def __init__(self, cin: int, cskip: int, c: int, depth: int, heads: int, patch: int, half_attention: bool):
        super().__init__()
        self.up = Unpool(cin, cskip, c)
        self.blocks = nn.ModuleList([PTBlock(c, heads, patch, i % 4, half_attention) for i in range(depth)])


class PTv3Encoder(nn.Module):
    def __init__(self, half_attention: bool = True):
        super().__init__()
        enc_ch, enc_depth, enc_heads = [32, 64, 128, 256, 512], [2, 2, 2, 6, 2], [2, 4, 8, 16, 32]
        dec_ch, dec_depth, dec_heads = [64, 64, 128, 256], [2, 2, 2, 2], [4, 4, 8, 16]
        patch = 1024
        self.stem_conv = SubMConv(6, enc_ch[0], 5, False)
        self.stem_norm = nn.BatchNorm1d(enc_ch[0], eps=1e-3, momentum=0.01)
        self.enc0 = nn.ModuleList([PTBlock(enc_ch[0], enc_heads[0], patch, i % 4, half_attention) for i in range(enc_depth[0])])
        self.enc = nn.ModuleList([
            EncStage(enc_ch[s - 1], enc_ch[s], enc_depth[s], enc_heads[s], patch, half_attention)
            for s in range(1, 5)])
        dch = dec_ch + [enc_ch[-1]]
        self.dec = nn.ModuleList([
            DecStage(dch[s + 1], enc_ch[s], dch[s], dec_depth[s], dec_heads[s], patch, half_attention)
            for s in (3, 2, 1, 0)])
        self.grid_size = GRID_SIZE
        self.prefer_first = True

    def forward(self, coord: Tensor, normal: Tensor) -> Tensor:
        """coord, normal (N, 3) 정규화 좌표 → 점마다 특징 (N, 64)."""
        g_size = torch.tensor(self.grid_size, dtype=coord.dtype, device=coord.device)
        grid = torch.div(coord - coord.min(0)[0], g_size, rounding_mode='trunc').to(torch.int64)
        depth = bit_length(int(grid.max().item()))
        code, order, inverse = serialize(grid, depth)
        nbr = subm_neighbors(grid, 3, self.prefer_first)
        feat = F.gelu(self.stem_norm(self.stem_conv(torch.cat([coord, normal], 1), subm_neighbors(grid, 5, self.prefer_first))))

        nbrs: List[Tensor] = []
        orders: List[Tensor] = []
        inverses: List[Tensor] = []
        clusters: List[Tensor] = []
        skips: List[Tensor] = []
        for blk in self.enc0:
            feat = blk(feat, nbr, order, inverse, feat)
        nbrs.append(nbr)
        orders.append(order)
        inverses.append(inverse)
        skips.append(feat)
        for stage in self.enc:
            feat, grid, code, order, inverse, cluster, depth = stage.down(feat, grid, code, depth)
            nbr = subm_neighbors(grid, 3, self.prefer_first)
            clusters.append(cluster)
            for blk in stage.blocks:
                feat = blk(feat, nbr, order, inverse, feat)
            nbrs.append(nbr)
            orders.append(order)
            inverses.append(inverse)
            skips.append(feat)
        for i, stage in enumerate(self.dec):
            s = 3 - i
            feat, cpe_in = stage.up(feat, skips[s], clusters[s])
            for j, blk in enumerate(stage.blocks):
                feat = blk(feat, nbrs[s], orders[s], inverses[s], cpe_in if j == 0 else feat)
        return feat


# ----------------------------------------------------------------------------------------------
# PointCloudDiT
# ----------------------------------------------------------------------------------------------
def freq_embed(x: Tensor, num_freqs: int) -> Tensor:
    """NeRF식 위치 부호: [x, sin(x·1), cos(x·1), sin(x·2), cos(x·2), …, sin(x·2^9), cos(x·2^9)]."""
    parts: List[Tensor] = [x]
    for i in range(num_freqs):
        f = float(2 ** i)
        parts.append(torch.sin(x * f))
        parts.append(torch.cos(x * f))
    return torch.cat(parts, -1)


class TimestepEmbedder(nn.Module):
    def __init__(self, cin: int, dim: int):
        super().__init__()
        self.linear_1 = nn.Linear(cin, dim)
        self.linear_2 = nn.Linear(dim, dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.linear_2(F.silu(self.linear_1(x)))


def timestep_proj(t: Tensor, num_channels: int) -> Tensor:
    """diffusers Timesteps(flip_sin_to_cos=True, downscale_freq_shift=0)."""
    half = num_channels // 2
    exponent = -math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=t.device) / half
    emb = t[:, None].float() * torch.exp(exponent)[None, :]
    return torch.cat([torch.cos(emb), torch.sin(emb)], -1)


class AdaptiveLayerNorm(nn.Module):
    def __init__(self, dim: int, num_channels: int = 256):
        super().__init__()
        self.num_channels = num_channels
        self.timestep_embedder = TimestepEmbedder(num_channels, dim)
        self.linear = nn.Linear(dim, dim * 2)
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)

    def forward(self, x: Tensor, t: Tensor) -> Tensor:
        emb = self.linear(F.silu(self.timestep_embedder(timestep_proj(t, self.num_channels))))
        scale, shift = emb.unsqueeze(1).chunk(2, dim=-1)
        return self.norm(x) * (1 + scale) + shift


class MultiHeadRMSNorm(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.scale = dim ** 0.5
        self.gamma = nn.Parameter(torch.ones(heads, dim))

    def forward(self, x: Tensor) -> Tensor:
        return (F.normalize(x.float(), dim=-1, eps=1e-6) * self.gamma * self.scale).to(x.dtype)


class GEGLU(nn.Module):
    def __init__(self, dim_in: int, dim_out: int):
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_out * 2)

    def forward(self, x: Tensor) -> Tensor:
        h, gate = self.proj(x).chunk(2, dim=-1)
        return h * F.gelu(gate)


class FeedForward(nn.Module):
    def __init__(self, dim: int, mult: int = 4):
        super().__init__()
        self.net = nn.ModuleList([GEGLU(dim, dim * mult), nn.Identity(), nn.Linear(dim * mult, dim)])

    def forward(self, x: Tensor) -> Tensor:
        for m in self.net:
            x = m(x)
        return x


class DiTLayer(nn.Module):
    def __init__(self, dim: int, heads: int, half_attention: bool):
        super().__init__()
        self.dim, self.heads, self.head_dim = dim, heads, dim // heads
        self.half_attention = half_attention
        self.self_prenorm = AdaptiveLayerNorm(dim)
        self.self_qkv_proj = nn.Linear(dim, dim * 3, bias=False)
        self.self_out_proj = nn.Linear(dim, dim)
        self.self_q_norm = MultiHeadRMSNorm(self.head_dim, heads)
        self.self_k_norm = MultiHeadRMSNorm(self.head_dim, heads)
        self.global_prenorm = AdaptiveLayerNorm(dim)
        self.global_qkv_proj = nn.Linear(dim, dim * 3, bias=False)
        self.global_out_proj = nn.Linear(dim, dim)
        self.global_q_norm = MultiHeadRMSNorm(self.head_dim, heads)
        self.global_k_norm = MultiHeadRMSNorm(self.head_dim, heads)
        self.ff_norm = nn.LayerNorm(dim)
        self.ff = FeedForward(dim)

    def _split(self, qkv: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        B, N = qkv.shape[0], qkv.shape[1]
        qkv = qkv.reshape(B, N, 3, self.heads, self.head_dim)
        return qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]

    def _heads(self, q: Tensor, k: Tensor, v: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        q, k, v = q.to(v.dtype).transpose(1, 2), k.to(v.dtype).transpose(1, 2), v.transpose(1, 2)   # (B, H, N, D)
        if self.half_attention and q.is_cuda:
            q, k, v = q.half(), k.half(), v.half()
        return q, k, v

    def forward(self, h: Tensor, t: Tensor, n_lower: int) -> Tensor:
        B, N = h.shape[0], h.shape[1]
        # 1. 턱별 attention (하악 n_lower점, 상악 나머지)
        q, k, v = self._split(self.self_qkv_proj(self.self_prenorm(h, t)))
        q, k, v = self._heads(self.self_q_norm(q), self.self_k_norm(k), v)
        o = torch.cat([F.scaled_dot_product_attention(q[:, :, :n_lower], k[:, :, :n_lower], v[:, :, :n_lower]),
                       F.scaled_dot_product_attention(q[:, :, n_lower:], k[:, :, n_lower:], v[:, :, n_lower:])], 2)
        h = h + self.self_out_proj(o.to(h.dtype).transpose(1, 2).reshape(B, N, self.dim))
        # 2. 전체 attention
        q, k, v = self._split(self.global_qkv_proj(self.global_prenorm(h, t)))
        q, k, v = self._heads(self.global_q_norm(q), self.global_k_norm(k), v)
        o = F.scaled_dot_product_attention(q, k, v)
        h = h + self.global_out_proj(o.to(h.dtype).transpose(1, 2).reshape(B, N, self.dim))
        # 3. feed-forward
        return h + self.ff(self.ff_norm(h))


class EncodingManager(nn.Module):
    def __init__(self, in_dim: int, embed_dim: int, multires: int = 10):
        super().__init__()
        self.multires = multires
        d3 = 3 + 3 * 2 * multires
        d1 = 1 + 1 * 2 * multires
        self.emb_proj = nn.Linear(in_dim + 3 * d3 + d1, embed_dim)


class PointCloudDiT(nn.Module):
    def __init__(self, in_dim: int = 64, out_dim: int = 3, embed_dim: int = 512, num_layers: int = 6,
                 num_heads: int = 8, half_attention: bool = True):
        super().__init__()
        self.anchor_part_emb = nn.Embedding(2, embed_dim)
        self.encoding_manager = EncodingManager(in_dim, embed_dim)
        self.transformer_layers = nn.ModuleList([DiTLayer(embed_dim, num_heads, half_attention) for _ in range(num_layers)])
        self.final_mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim), nn.SiLU(),
            nn.Linear(embed_dim, embed_dim // 2), nn.SiLU(),
            nn.Linear(embed_dim // 2, out_dim, bias=False))

    def condition(self, feat: Tensor, coord: Tensor, normal: Tensor, scale: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """잡음과 무관한 입력 부분을 한 번만 계산: (feat·좌표·법선 부호, 크기 부호)."""
        m = self.encoding_manager.multires
        c = torch.cat([feat, freq_embed(coord, m)], -1)
        nrm = freq_embed(normal, m)
        sc = freq_embed(scale.reshape(1, 1), m)
        return c, nrm, sc

    def forward(self, x: Tensor, t: Tensor, cond: Tensor, nrm: Tensor, sc: Tensor, n_lower: int) -> Tensor:
        B, N = x.shape[0], x.shape[1]
        m = self.encoding_manager.multires
        emb = torch.cat([cond.unsqueeze(0).expand(B, -1, -1), freq_embed(x, m),
                         nrm.unsqueeze(0).expand(B, -1, -1), sc.unsqueeze(0).expand(B, N, -1)], -1)
        h = self.encoding_manager.emb_proj(emb)
        anchor = torch.zeros(N, dtype=torch.int64, device=x.device)
        anchor[:n_lower] = 1
        h = h + self.anchor_part_emb(anchor).unsqueeze(0)
        for layer in self.transformer_layers:
            h = layer(h, t, n_lower)
        return self.final_mlp(h.float())


# ----------------------------------------------------------------------------------------------
# Procrustes + 전체 추론
# ----------------------------------------------------------------------------------------------
def procrustes(src: Tensor, tgt: Tensor) -> Tuple[Tensor, Tensor]:
    """min ||R src + t - tgt||, float64."""
    sm, tm = src.mean(0, keepdim=True), tgt.mean(0, keepdim=True)
    Hm = (src - sm).t() @ (tgt - tm)
    U, S, Vt = torch.linalg.svd(Hm)
    R = Vt.t() @ U.t()
    if bool(torch.det(R) < 0):
        Vt = Vt.clone()
        Vt[2] = -Vt[2]
        R = Vt.t() @ U.t()
    t = (tm - sm @ R.t()).squeeze(0)
    return R, t


class RPFBite(nn.Module):
    def __init__(self, half_attention: bool = True):
        super().__init__()
        self.encoder = PTv3Encoder(half_attention)
        self.dit = PointCloudDiT(half_attention=half_attention)
        self.scale_unit_mm = SCALE_UNIT_MM

    def forward(self, lower_points: Tensor, lower_normals: Tensor, upper_points: Tensor, upper_normals: Tensor,
                num_samples: int = 1, num_steps: int = 50, noise: Optional[Tensor] = None) -> Tensor:
        dev = lower_points.device
        lo, up = lower_points.double(), upper_points.double()
        c_l, c_u = lo.mean(0), up.mean(0)
        lo_c, up_c = lo - c_l, up - c_u
        s = torch.maximum(torch.linalg.norm(lo_c, dim=1).max(), torch.linalg.norm(up_c, dim=1).max())          # 턱 크기 (mm)
        pts = (torch.cat([lo_c, up_c], 0) / s).float()
        nrm = torch.cat([lower_normals, upper_normals], 0).float()
        n_l = lo.shape[0]
        N = pts.shape[0]

        feat = self.encoder(pts, nrm)
        cond, nrm_e, sc = self.dit.condition(feat, pts, nrm, (s / self.scale_unit_mm).float())

        if noise is None:
            x = torch.randn(num_samples, N, 3, device=dev)
        else:
            x = noise.to(dev).float()
        K = x.shape[0]
        dt = 1.0 / num_steps
        for step in range(num_steps):
            t = torch.full((K,), 1.0 - step * dt, device=dev)
            x = x - dt * self.dit(x, t, cond, nrm_e, sc, n_l)

        src = pts.double()
        out = torch.zeros(K, 4, 4, dtype=torch.float64, device=dev)
        for k in range(K):
            a = x[k].double()
            R_l, t_l = procrustes(src[:n_l], a[:n_l])
            R_u, t_u = procrustes(src[n_l:], a[n_l:])
            R = R_l.t() @ R_u
            t_rel = R_l.t() @ (t_u - t_l)
            out[k, :3, :3] = R
            out[k, :3, 3] = s * t_rel + c_l - R @ c_u
            out[k, 3, 3] = 1.0
        return out
