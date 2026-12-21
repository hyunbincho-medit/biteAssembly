"""GARF(T-015 bite) 교합 추론을 TorchScript로 내보낼 수 있게 다시 쓴 구현 (T-018).

원본(GARF/upstream, PTv3 인코더 + DenoiserTransformer + SE(3) flow matching Euler)과 같은 계산을 PyTorch 기본 연산만으로 합니다.
spconv, flash-attn, torch_scatter, pytorch3d, diffusers, lightning, hydra에 의존하지 않으므로
torch.jit.script → 단일 .pt → Windows C++ LibTorch에서 불러 쓸 수 있습니다. 가중치는 학습된 체크포인트를 그대로 씁니다
(export_ts.py가 이름을 바꿔 옮김). RPF 이식(RPF/torchscript/rpf_ts.py)의 직렬화 부호를 그대로 씁니다.

원본과 다른 점 (의도된 것, README '원본과 다르게 한 점' 참고)
- spconv SubMConv3d → 정렬·검색(searchsorted)으로 구현. spconv의 submanifold 규칙(커널 절반은 이웃을 모으고, 나머지 절반은
  거울 쌍으로 해시에서 고른 점에 더함)을 그대로 따릅니다. 같은 voxel에 점이 여럿이면 spconv는 해시 경쟁으로 한 점을 고르는데
  (실행마다 바뀔 수 있음), 여기서는 행 번호가 가장 작은 점으로 고정합니다(subm_mode=0). subm_mode=1은 RPF 이식과 같은 대칭 수집.
- flash-attn varlen → scaled_dot_product_attention. half_attention=True면 GPU에서 fp16(원본 flash와 같음).
- 원본은 fp16 autocast. 여기서는 attention만 half_attention을 따르고 나머지는 fp32입니다.
- PTv3 직렬화 순서 섞기(shuffle_orders): 원본은 CPU 전역 난수 torch.randperm(4)를 4번(직렬화 1 + pooling 3) 씁니다.
  여기서는 perms 버퍼(기본: torch.manual_seed(0) 직후 randperm 4번 = 원본을 seed 0으로 한 쌍만 실행할 때와 같음)로 고정합니다.
- 한 번에 교합 한 쌍만 받습니다(원본 batch 평가는 batch 전체 최솟값으로 voxel을 나누므로 batch 구성에 따라 값이 조금 달라짐).
  답 K개는 인코더를 한 번 돌리고 denoiser를 K batch로 함께 계산합니다(원본은 답마다 인코더를 다시 돌려 섞기 순서가 답마다 다름).

입출력 (forward)
  lower_points, lower_normals: (N, 3) float32 하악 점(mm)·단위 법선   — 기준 부품(정답 자세 고정)
  upper_points, upper_normals: (M, 3) float32 상악 점(mm)·단위 법선   — 학습은 턱마다 2,500점
  num_samples: 답 개수 K, num_steps: 본 추론 단계 수(학습·평가 20), one_step_init: OSI(1단계 초기화) 사용
  initial: (K, 2, 7) 시작 자세 [이동 3(정규화 조립 좌표, mm/50) + 사원수 wxyz]. 부품 0(하악)은 항등으로 덮어씀.
           None이면 원본과 같은 순서로 답마다 torch.randn(2,7) → randn(2,4) 정규화 사원수 (현재 장치의 전역 난수)
  반환: (K, 4, 4) float64 — 상악 좌표(mm) → 하악 좌표(mm) 강체 변환. 열벡터 기준 R p + t
"""
import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

SCALE_MM = 50.0     # bitedata 입력 단위(mm/50). 크기 임베딩이 이 단위의 턱 크기를 받습니다.
GRID_SIZE = 0.02    # PTv3 voxel 크기 (부품별 정규화 좌표)
NUM_TRAIN_TIMESTEPS = 1000


# ----------------------------------------------------------------------------------------------
# 직렬화 (원본 serialization/z_order.py, hilbert.py와 같은 부호; RPF 이식과 같음)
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


def inverse_of(order: Tensor) -> Tensor:
    n = order.shape[1]
    src = torch.arange(n, device=order.device).repeat(order.shape[0], 1)
    return torch.zeros_like(order).scatter_(1, order, src)


def serialize(grid: Tensor, batch: Tensor, depth: int, perm: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    """grid (n,3) int64, batch (n,) → code, order, inverse (각 (4, n)). 원래 순서 z, z-trans, hilbert, hilbert-trans를 perm으로 섞음."""
    gt = torch.stack([grid[:, 1], grid[:, 0], grid[:, 2]], 1)
    code = torch.stack([z_order_encode(grid, depth), z_order_encode(gt, depth),
                        hilbert_encode(grid, depth), hilbert_encode(gt, depth)])
    code = (batch << (depth * 3)).unsqueeze(0) | code
    order = torch.sort(code, dim=1, stable=True)[1]
    inverse = inverse_of(order)
    return code[perm], order[perm], inverse[perm]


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
def subm_neighbors(grid: Tensor, batch: Tensor, ks: int) -> Tuple[Tensor, Tensor, Tensor]:
    """submanifold 이웃 표 (결정적, atomic 덧셈 없음).

    반환
    - nbr (n, K): nbr[j, k] = 위치 L_j + d_k의 대표 점(같은 칸 중 행 번호 최소), 없으면 n. 중심은 j 자신.
    - vox (n, K): vox[j, k] = 위치 L_j + d_k의 칸 번호. j가 자기 칸의 대표 점이 아니거나 칸이 없으면 G.
    - members (G, D): 칸마다 속한 점 행 번호(빈 자리는 n). D = 한 칸의 최대 점 수.
    커널 순서는 spconv 가중치 [k0, k1, k2] ↔ 격자 열 (0, 1, 2), d_k = (k0, k1, k2) - ks//2.
    """
    n = grid.shape[0]
    r = ks // 2
    g = grid + r
    S = int(g.max().item()) + r + 1
    b = batch.to(torch.int64)
    key = ((b * S + g[:, 0]) * S + g[:, 1]) * S + g[:, 2]
    order, sk, gid, new = group_sorted(key)
    G = int(gid[-1].item()) + 1
    start = torch.nonzero(new).squeeze(1)                                                       # 칸마다 정렬상 첫 위치
    rank = torch.arange(n, device=grid.device) - start[gid]
    D = int(rank.max().item()) + 1
    members = torch.full((G, D), n, dtype=torch.int64, device=grid.device)
    members[gid, rank] = order
    vox_of = torch.empty_like(gid).scatter_(0, order, gid)                                       # 점 → 칸 번호
    is_rep = torch.zeros(n, dtype=torch.bool, device=grid.device)
    is_rep[order[new]] = True
    kk = torch.arange(ks * ks * ks, device=grid.device)
    off = torch.stack([kk // (ks * ks), (kk // ks) % ks, kk % ks], 1) - r                        # (K, 3)
    q = g.unsqueeze(1) + off.unsqueeze(0)                                                        # (n, K, 3)
    qk = ((b.unsqueeze(1) * S + q[:, :, 0]) * S + q[:, :, 1]) * S + q[:, :, 2]
    pos = torch.searchsorted(sk, qk.reshape(-1)).clamp(max=n - 1).reshape(n, -1)               # 같은 값 중 첫 원소
    hit = sk[pos] == qk
    nbr = torch.where(hit, order[pos], torch.full_like(pos, n))
    center = (ks * ks * ks) // 2
    nbr[:, center] = torch.arange(n, device=grid.device)
    vox = torch.where(hit & is_rep.unsqueeze(1), gid[pos], torch.full_like(pos, G))
    return nbr, vox, members


class SubMConv(nn.Module):
    def __init__(self, cin: int, cout: int, ks: int, bias: bool, mode: int = 0):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(cout, ks, ks, ks, cin))       # spconv와 같은 배치
        if bias:
            self.bias = nn.Parameter(torch.zeros(cout))
        else:
            self.register_parameter('bias', None)
        self.ks = ks
        self.mode = mode

    def forward(self, feat: Tensor, nb: Tuple[Tensor, Tensor, Tensor]) -> Tensor:
        nbr, vox, members = nb
        n, cin = feat.shape[0], feat.shape[1]
        K = nbr.shape[1]
        mid = K // 2
        cout = self.weight.shape[0]
        w = self.weight.reshape(cout, K, cin)
        xp = torch.cat([feat, feat.new_zeros(1, cin)], 0)
        if self.mode == 1:
            # 대칭 수집 (RPF 이식과 같음): y[j] += W_k x[nbr[j, k]]
            out = xp[nbr].reshape(n, K * cin) @ w.reshape(cout, K * cin).t()
        else:
            # spconv submanifold 규칙(커널 절반 + 거울 쌍):
            #   중심 k = mid: 자기 자신
            #   k > mid: 위치 L_j + d_k의 대표 점 하나를 모음
            #   k < mid: 거울 쌍으로 만들어진 몫. 대표 점만, 위치 L_j + d_k 칸의 모든 점 합을 받음 (다른 점은 0)
            out = feat @ w[:, mid].t()
            hi = nbr[:, mid + 1:]
            Kh = hi.shape[1]
            out = out + xp[hi].reshape(n, Kh * cin) @ w[:, mid + 1:].reshape(cout, Kh * cin).t()
            vsum = xp[members].sum(1)                                                 # (G, cin) 칸별 합, 결정적
            vsum = torch.cat([vsum, vsum.new_zeros(1, cin)], 0)
            out = out + vsum[vox[:, :mid]].reshape(n, mid * cin) @ w[:, :mid].reshape(cout, mid * cin).t()
        b = self.bias
        if b is not None:
            out = out + b
        return out


# ----------------------------------------------------------------------------------------------
# PTv3 인코더 (GARF ptv3.yaml: enc 32/64/128/256 × 2/2/6/2, dec 64/128/128 × 2/2/2, patch 1024, flash 경로)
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

    def forward(self, feat: Tensor, order: Tensor, inverse: Tensor, counts: List[int]) -> Tensor:
        P = self.patch
        C, H = self.channels, self.heads
        qkv = self.qkv(feat)
        outs: List[Tensor] = []
        start = 0
        for n in counts:
            ids = order[start:start + n]
            Kp = n
            if n > P:
                r = n % P
                if r != 0:
                    ids = torch.cat([ids, ids[n - P:n - r]])                     # 원본 flash 경로의 끝 patch 채우기
                Kp = P
            q, k, v = qkv[ids].reshape(-1, Kp, 3, H, C // H).permute(2, 0, 3, 1, 4).unbind(0)
            if self.half_attention and q.is_cuda:
                q, k, v = q.half(), k.half(), v.half()
            o = F.scaled_dot_product_attention(q, k, v)
            outs.append(o.to(feat.dtype).transpose(1, 2).reshape(-1, C)[:n])
            start += n
        return self.proj(torch.cat(outs, 0)[inverse])


class Mlp(nn.Module):
    def __init__(self, c: int, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(c, hidden)
        self.fc2 = nn.Linear(hidden, c)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class PTBlock(nn.Module):
    def __init__(self, c: int, heads: int, patch: int, order_index: int, half_attention: bool, subm_mode: int):
        super().__init__()
        self.cpe_conv = SubMConv(c, c, 3, True, subm_mode)
        self.cpe_fc = nn.Linear(c, c)
        self.cpe_norm = nn.LayerNorm(c)
        self.norm1 = nn.LayerNorm(c)
        self.attn = SerialAttention(c, heads, patch, half_attention)
        self.norm2 = nn.LayerNorm(c)
        self.mlp = Mlp(c, c * 4)
        self.order_index = order_index

    def forward(self, feat: Tensor, nbr: Tuple[Tensor, Tensor, Tensor], order: Tensor, inverse: Tensor,
                counts: List[int], cpe_in: Tensor) -> Tensor:
        # cpe_in: 위치 conv 입력. 보통 feat와 같고 decoder 첫 블록만 skip 경로 특징 (원본 SerializedUnpooling 동작)
        feat = feat + self.cpe_norm(self.cpe_fc(self.cpe_conv(cpe_in, nbr)))
        feat = feat + self.attn(self.norm1(feat), order[self.order_index], inverse[self.order_index], counts)
        feat = feat + self.mlp(self.norm2(feat))
        return feat


class Pool(nn.Module):
    """SerializedPooling(stride 2, max, shuffle_orders)."""

    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.proj = nn.Linear(cin, cout)
        self.norm = nn.BatchNorm1d(cout, eps=1e-3, momentum=0.01)
        self.cout = cout

    def forward(self, feat: Tensor, grid: Tensor, batch: Tensor, code: Tensor, depth: int, perm: Tensor
                ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, int]:
        pd = 1 if depth >= 1 else 0
        code = code >> (pd * 3)
        order0, _, gid, new = group_sorted(code[0])                              # torch.unique(sorted) + 안정 정렬과 같음
        G = int(gid[-1].item()) + 1
        cluster = torch.empty_like(gid).scatter_(0, order0, gid)                  # 원래 점 → 묶음 번호 (code[0] 오름차순)
        head = order0[new]                                                        # 묶음마다 행 번호가 가장 작은 점
        code = code[:, head]
        order = torch.sort(code, dim=1, stable=True)[1]
        inverse = inverse_of(order)
        f = self.proj(feat)
        pooled = torch.zeros(G, self.cout, dtype=f.dtype, device=f.device).scatter_reduce(
            0, cluster.unsqueeze(1).expand(-1, self.cout), f, 'amax', include_self=False)
        pooled = F.gelu(self.norm(pooled))
        return (pooled, grid[head] >> pd, batch[head], code[perm], order[perm], inverse[perm], cluster, depth - pd)


class Unpool(nn.Module):
    def __init__(self, cin: int, cskip: int, cout: int):
        super().__init__()
        self.proj = nn.Linear(cin, cout)
        self.proj_norm = nn.BatchNorm1d(cout, eps=1e-3, momentum=0.01)
        self.skip = nn.Linear(cskip, cout)
        self.skip_norm = nn.BatchNorm1d(cout, eps=1e-3, momentum=0.01)

    def forward(self, feat: Tensor, skip: Tensor, cluster: Tensor) -> Tuple[Tensor, Tensor]:
        """반환: (합친 특징, skip 경로 특징). 원본은 parent.feat만 갱신하고 spconv 텐서는 skip 특징으로 남겨 둠."""
        p = F.gelu(self.proj_norm(self.proj(feat)))
        s = F.gelu(self.skip_norm(self.skip(skip)))
        return s + p[cluster], s


class EncStage(nn.Module):
    def __init__(self, cin: int, c: int, depth: int, heads: int, patch: int, half_attention: bool, subm_mode: int):
        super().__init__()
        self.down = Pool(cin, c)
        self.blocks = nn.ModuleList([PTBlock(c, heads, patch, i % 4, half_attention, subm_mode) for i in range(depth)])


class DecStage(nn.Module):
    def __init__(self, cin: int, cskip: int, c: int, depth: int, heads: int, patch: int, half_attention: bool,
                 subm_mode: int):
        super().__init__()
        self.up = Unpool(cin, cskip, c)
        self.blocks = nn.ModuleList([PTBlock(c, heads, patch, i % 4, half_attention, subm_mode) for i in range(depth)])


class PTv3Encoder(nn.Module):
    def __init__(self, half_attention: bool = True, subm_mode: int = 0):
        super().__init__()
        enc_ch, enc_depth, enc_heads = [32, 64, 128, 256], [2, 2, 6, 2], [2, 4, 8, 16]
        dec_ch, dec_depth, dec_heads = [64, 128, 128], [2, 2, 2], [4, 8, 16]
        patch = 1024
        self.stem_conv = SubMConv(6, enc_ch[0], 5, False, subm_mode)
        self.stem_norm = nn.BatchNorm1d(enc_ch[0], eps=1e-3, momentum=0.01)
        self.enc0 = nn.ModuleList([PTBlock(enc_ch[0], enc_heads[0], patch, i % 4, half_attention, subm_mode)
                                   for i in range(enc_depth[0])])
        self.enc = nn.ModuleList([
            EncStage(enc_ch[s - 1], enc_ch[s], enc_depth[s], enc_heads[s], patch, half_attention, subm_mode)
            for s in range(1, 4)])
        dch = dec_ch + [enc_ch[-1]]
        self.dec = nn.ModuleList([
            DecStage(dch[s + 1], enc_ch[s], dch[s], dec_depth[s], dec_heads[s], patch, half_attention, subm_mode)
            for s in (2, 1, 0)])
        self.grid_size = GRID_SIZE

    def forward(self, coord: Tensor, normal: Tensor, batch: Tensor, perms: Tensor) -> Tensor:
        """coord, normal (n, 3) 부품별 정규화 좌표, batch (n,) 부품 번호, perms (4, 4) 섞기 순서 → 점마다 특징 (n, 64)."""
        g_size = torch.tensor(self.grid_size, dtype=coord.dtype, device=coord.device)
        grid = torch.div(coord - coord.min(0)[0], g_size, rounding_mode='trunc').to(torch.int32).to(torch.int64)
        depth = bit_length(int(grid.max().item()))
        code, order, inverse = serialize(grid, batch, depth, perms[0])
        counts: List[int] = torch.bincount(batch).tolist()
        nbr = subm_neighbors(grid, batch, 3)
        feat = F.gelu(self.stem_norm(self.stem_conv(torch.cat([coord, normal], 1), subm_neighbors(grid, batch, 5))))

        nbrs: List[Tuple[Tensor, Tensor, Tensor]] = []
        orders: List[Tensor] = []
        inverses: List[Tensor] = []
        countss: List[List[int]] = []
        clusters: List[Tensor] = []
        skips: List[Tensor] = []
        for blk in self.enc0:
            feat = blk(feat, nbr, order, inverse, counts, feat)
        nbrs.append(nbr)
        orders.append(order)
        inverses.append(inverse)
        countss.append(counts)
        skips.append(feat)
        s = 0
        for stage in self.enc:
            s += 1
            feat, grid, batch, code, order, inverse, cluster, depth = stage.down(feat, grid, batch, code, depth, perms[s])
            cl: List[int] = torch.bincount(batch).tolist()
            counts = cl
            nbr = subm_neighbors(grid, batch, 3)
            clusters.append(cluster)
            for blk in stage.blocks:
                feat = blk(feat, nbr, order, inverse, counts, feat)
            nbrs.append(nbr)
            orders.append(order)
            inverses.append(inverse)
            countss.append(counts)
            skips.append(feat)
        for i, stage in enumerate(self.dec):
            lv = 2 - i
            feat, cpe_in = stage.up(feat, skips[lv], clusters[lv])
            for j, blk in enumerate(stage.blocks):
                feat = blk(feat, nbrs[lv], orders[lv], inverses[lv], countss[lv], cpe_in if j == 0 else feat)
        return feat


# ----------------------------------------------------------------------------------------------
# 회전 (pytorch3d 0.7.8 rotation_conversions와 같은 식)
# ----------------------------------------------------------------------------------------------
def quaternion_to_matrix(q: Tensor) -> Tensor:
    r, i, j, k = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    two_s = 2.0 / (q * q).sum(-1)
    o = torch.stack((
        1 - two_s * (j * j + k * k), two_s * (i * j - k * r), two_s * (i * k + j * r),
        two_s * (i * j + k * r), 1 - two_s * (i * i + k * k), two_s * (j * k - i * r),
        two_s * (i * k - j * r), two_s * (j * k + i * r), 1 - two_s * (i * i + j * j)), -1)
    return o.reshape(q.shape[:-1] + (3, 3))


def _sqrt_positive_part(x: Tensor) -> Tensor:
    return torch.where(x > 0, torch.sqrt(x), torch.zeros_like(x))


def matrix_to_quaternion(m: Tensor) -> Tensor:
    batch_dim = m.shape[:-2]
    f = m.reshape(batch_dim + (9,))
    m00, m01, m02 = f[..., 0], f[..., 1], f[..., 2]
    m10, m11, m12 = f[..., 3], f[..., 4], f[..., 5]
    m20, m21, m22 = f[..., 6], f[..., 7], f[..., 8]
    q_abs = _sqrt_positive_part(torch.stack([
        1.0 + m00 + m11 + m22, 1.0 + m00 - m11 - m22, 1.0 - m00 + m11 - m22, 1.0 - m00 - m11 + m22], -1))
    quat_by_rijk = torch.stack([
        torch.stack([q_abs[..., 0] ** 2, m21 - m12, m02 - m20, m10 - m01], -1),
        torch.stack([m21 - m12, q_abs[..., 1] ** 2, m10 + m01, m02 + m20], -1),
        torch.stack([m02 - m20, m10 + m01, q_abs[..., 2] ** 2, m12 + m21], -1),
        torch.stack([m10 - m01, m20 + m02, m21 + m12, q_abs[..., 3] ** 2], -1)], -2)
    flr = torch.tensor(0.1, dtype=q_abs.dtype, device=q_abs.device)
    cand = quat_by_rijk / (2.0 * q_abs[..., None].max(flr))
    idx = q_abs.argmax(-1, keepdim=True)
    out = torch.gather(cand, -2, idx.unsqueeze(-1).expand(batch_dim + (1, 4))).squeeze(-2)
    return torch.where(out[..., 0:1] < 0, -out, out)


def axis_angle_to_quaternion(aa: Tensor) -> Tensor:
    angles = torch.linalg.vector_norm(aa, 2.0, [-1], True)
    s = 0.5 * torch.sinc(angles * 0.5 / math.pi)
    return torch.cat([torch.cos(angles * 0.5), aa * s], -1)


def quaternion_raw_multiply(a: Tensor, b: Tensor) -> Tensor:
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return torch.stack((aw * bw - ax * bx - ay * by - az * bz,
                        aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw), -1)


def quaternion_apply(q: Tensor, p: Tensor) -> Tensor:
    pq = torch.cat([p.new_zeros(p.shape[:-1] + (1,)), p], -1)
    inv = q * torch.tensor([1.0, -1.0, -1.0, -1.0], dtype=q.dtype, device=q.device)
    return quaternion_raw_multiply(quaternion_raw_multiply(q, pq), inv)[..., 1:]


# ----------------------------------------------------------------------------------------------
# DenoiserTransformer (puzzlefusion++ / GARF, flash 경로와 같은 attention 구간)
# ----------------------------------------------------------------------------------------------
def nerf_embed(x: Tensor, num_freqs: int) -> Tensor:
    """EmbedderNerf(include_input, log_sampling): [x, sin(x·1), cos(x·1), sin(x·2), cos(x·2), …, sin(x·2^9), cos(x·2^9)]."""
    parts: List[Tensor] = [x]
    for i in range(num_freqs):
        f = float(2 ** i)
        parts.append(torch.sin(x * f))
        parts.append(torch.cos(x * f))
    return torch.cat(parts, -1)


def timestep_proj(t: Tensor, num_channels: int) -> Tensor:
    """diffusers Timesteps(flip_sin_to_cos=True, downscale_freq_shift=0)."""
    half = num_channels // 2
    exponent = -math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=t.device) / half
    emb = t[:, None].float() * torch.exp(exponent)[None, :]
    return torch.cat([torch.cos(emb), torch.sin(emb)], -1)


class AdaLayerNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.ts_linear_1 = nn.Linear(256, dim)
        self.ts_linear_2 = nn.Linear(dim, dim)
        self.linear = nn.Linear(dim, dim * 2)
        self.dim = dim

    def modulation(self, t: Tensor) -> Tuple[Tensor, Tensor]:
        emb = self.ts_linear_2(F.silu(self.ts_linear_1(timestep_proj(t, 256))))
        emb = self.linear(F.silu(emb))
        scale, shift = emb.chunk(2, dim=-1)
        return scale, shift

    def forward(self, x: Tensor, scale: Tensor, shift: Tensor) -> Tensor:
        return F.layer_norm(x, [self.dim]) * (1 + scale) + shift


class GEGLU(nn.Module):
    def __init__(self, dim_in: int, dim_out: int):
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_out * 2)

    def forward(self, x: Tensor) -> Tensor:
        h, gate = self.proj(x).chunk(2, dim=-1)
        return h * F.gelu(gate)


class EncoderLayer(nn.Module):
    def __init__(self, dim: int, heads: int, half_attention: bool):
        super().__init__()
        self.dim, self.heads, self.head_dim = dim, heads, dim // heads
        self.half_attention = half_attention
        self.norm1 = AdaLayerNorm(dim)
        self.self_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.self_out = nn.Linear(dim, dim)
        self.norm2 = AdaLayerNorm(dim)
        self.global_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.global_out = nn.Linear(dim, dim)
        self.norm3 = nn.LayerNorm(dim)
        self.ff_geglu = GEGLU(dim, dim * 4)
        self.ff_out = nn.Linear(dim * 4, dim)

    def _qkv(self, x: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        B, N = x.shape[0], x.shape[1]
        q, k, v = x.reshape(B, N, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)   # (B, H, N, D)
        if self.half_attention and q.is_cuda:
            q, k, v = q.half(), k.half(), v.half()
        return q, k, v

    def forward(self, h: Tensor, mod: List[Tensor], n_lower: int) -> Tensor:
        B, N = h.shape[0], h.shape[1]
        # 1. 턱별 attention (원본 flash varlen: 부품마다 한 구간)
        q, k, v = self._qkv(self.self_qkv(self.norm1(h, mod[0], mod[1])))
        o = torch.cat([F.scaled_dot_product_attention(q[:, :, :n_lower], k[:, :, :n_lower], v[:, :, :n_lower]),
                       F.scaled_dot_product_attention(q[:, :, n_lower:], k[:, :, n_lower:], v[:, :, n_lower:])], 2)
        h = h + self.self_out(o.to(h.dtype).transpose(1, 2).reshape(B, N, self.dim))
        # 2. 교합 쌍 전체 attention
        q, k, v = self._qkv(self.global_qkv(self.norm2(h, mod[2], mod[3])))
        o = F.scaled_dot_product_attention(q, k, v)
        h = h + self.global_out(o.to(h.dtype).transpose(1, 2).reshape(B, N, self.dim))
        # 3. feed-forward (diffusers FeedForward geglu)
        return h + self.ff_out(self.ff_geglu(self.norm3(h)))


class MlpHead(nn.Module):
    def __init__(self, dim: int, out_dim: int):
        super().__init__()
        self.l0 = nn.Linear(dim, dim)
        self.l2 = nn.Linear(dim, dim // 2)
        self.l4 = nn.Linear(dim // 2, out_dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.l4(F.silu(self.l2(F.silu(self.l0(x)))))


class Denoiser(nn.Module):
    def __init__(self, in_dim: int = 64, embed_dim: int = 512, num_layers: int = 6, num_heads: int = 8,
                 half_attention: bool = True):
        super().__init__()
        self.multires = 10
        d7 = 7 * (1 + 2 * self.multires)
        d3 = 3 * (1 + 2 * self.multires)
        d1 = 1 + 2 * self.multires
        self.ref_part_emb = nn.Embedding(2, embed_dim)
        self.shape_embedding = nn.Linear(in_dim + d1 + d3 + d3, embed_dim)
        self.param_fc = nn.Linear(d7, embed_dim)
        self.layers = nn.ModuleList([EncoderLayer(embed_dim, num_heads, half_attention) for _ in range(num_layers)])
        self.mlp_out_trans = MlpHead(embed_dim, 3)
        self.mlp_out_rot = MlpHead(embed_dim, 3)

    def forward(self, x: Tensor, t: Tensor, latent: Tensor, coord: Tensor, normal: Tensor, scale_emb: Tensor,
                n_lower: int) -> Tensor:
        """x (K, 2, 7) 자세, t 0-d timestep, latent (N, 64), coord·normal (N, 3), scale_emb (2, 21) → (K, 2, 6)."""
        K = x.shape[0]
        N = coord.shape[0]
        m = self.multires
        part = torch.ones(N, dtype=torch.int64, device=coord.device)
        part[:n_lower] = 0
        rot = x[:, :, 3:][:, part]                                                      # (K, N, 4)
        xyz = quaternion_apply(rot, coord.unsqueeze(0).expand(K, -1, -1))
        nrm = quaternion_apply(rot, normal.unsqueeze(0).expand(K, -1, -1))
        cat = torch.cat([latent.unsqueeze(0).expand(K, -1, -1), nerf_embed(xyz, m), nerf_embed(nrm, m),
                         scale_emb[part].unsqueeze(0).expand(K, -1, -1)], -1)
        shape_emb = self.shape_embedding(cat)                                           # (K, N, D)
        x_emb = self.param_fc(nerf_embed(x, m))                                         # (K, 2, D)
        ref = torch.tensor([1, 0], dtype=torch.int64, device=x.device)                  # 부품 0 = 기준(하악) → weight[1]
        x_emb = x_emb + self.ref_part_emb(ref).unsqueeze(0)
        h = x_emb[:, part] + shape_emb
        ts = t.reshape(1)
        for layer in self.layers:
            s1, b1 = layer.norm1.modulation(ts)
            s2, b2 = layer.norm2.modulation(ts)
            h = layer(h, [s1, b1, s2, b2], n_lower)
        pooled = torch.stack([h[:, :n_lower].mean(1), h[:, n_lower:].mean(1)], 1)       # (K, 2, D) 부품별 평균
        return torch.cat([self.mlp_out_trans(pooled), self.mlp_out_rot(pooled)], -1)


# ----------------------------------------------------------------------------------------------
# 전체 추론
# ----------------------------------------------------------------------------------------------
def inference_sigmas(n: int, device: torch.device) -> Tensor:
    """SE3FlowMatchEulerDiscreteScheduler.set_timesteps(n, linear)와 같은 float32 값 + 끝의 0."""
    tt = torch.flip(torch.linspace(1.0, float(n), n), [0])
    s = tt * 1000 / n / 1000
    return torch.cat([s, torch.zeros(1)]).to(device)


class GarfBite(nn.Module):
    def __init__(self, half_attention: bool = True, subm_mode: int = 0):
        super().__init__()
        self.encoder = PTv3Encoder(half_attention, subm_mode)
        self.denoiser = Denoiser(half_attention=half_attention)
        self.register_buffer('perms', torch.stack([torch.arange(4) for _ in range(4)]))
        self.scale_mm = SCALE_MM

    @torch.jit.export
    def normalize(self, lower_points: Tensor, lower_normals: Tensor, upper_points: Tensor, upper_normals: Tensor
                  ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """mm 입력 → (부품별 정규화 좌표 (N,3) f32, 법선 (N,3) f32, 크기 (2,1) f32, 중심 (2,3) f64 mm)."""
        lo = lower_points.double() / self.scale_mm
        up = upper_points.double() / self.scale_mm
        c_l, c_u = lo.mean(0), up.mean(0)
        pl, pu = lo - c_l, up - c_u
        sl, su = pl.abs().max(), pu.abs().max()
        xyz = torch.cat([pl / sl, pu / su], 0).float()
        nrm = torch.cat([lower_normals, upper_normals], 0).float()
        scale = torch.stack([sl, su]).reshape(2, 1).float()
        centers = torch.stack([c_l, c_u]) * self.scale_mm
        return xyz, nrm, scale, centers

    @torch.jit.export
    def encode(self, xyz: Tensor, normals: Tensor, n_lower: int, perms: Optional[Tensor] = None) -> Tensor:
        batch = torch.ones(xyz.shape[0], dtype=torch.int64, device=xyz.device)
        batch[:n_lower] = 0
        p = self.perms if perms is None else perms.to(xyz.device)
        return self.encoder(xyz, normals, batch, p)

    @torch.jit.export
    def initial_poses(self, num_samples: int, device: torch.device) -> Tensor:
        """원본 garf_common.sample_poses와 같은 난수 순서: 답마다 randn(2,7), 그다음 randn(2,4) 정규화 사원수 (w ≥ 0)."""
        xs: List[Tensor] = []
        for _ in range(num_samples):
            x = torch.randn(2, 7, device=device)
            q = torch.randn(2, 4, device=device)
            q = q / torch.linalg.vector_norm(q, 2.0, [-1], True)
            x[:, 3:] = torch.where(q[:, :1] < 0, -q, q)
            xs.append(x)
        return torch.stack(xs)

    def _euler(self, x: Tensor, v: Tensor, delta: Tensor) -> Tensor:
        """SE3FlowMatchEulerDiscreteScheduler.step (확률 경로 없음)."""
        trans = x[..., :3] + delta * v[..., :3]
        R = quaternion_to_matrix(axis_angle_to_quaternion(delta * v[..., 3:])) @ quaternion_to_matrix(x[..., 3:])
        return torch.cat([trans, matrix_to_quaternion(R)], -1)

    @torch.jit.export
    def sample(self, latent: Tensor, xyz: Tensor, normals: Tensor, scale: Tensor, n_lower: int, initial: Tensor,
               num_steps: int, one_step_init: bool, record: bool) -> Tuple[Tensor, Tensor, Tensor]:
        """정규화 좌표계 생성 루프. 반환: (최종 자세 (K,2,7), 단계별 입력 자세 (S,K,2,7), 단계별 예측 (S,K,2,6)); record=False면 뒤 둘은 빈 텐서."""
        dev = xyz.device
        x = initial.to(dev).float().clone()
        ref_pose = torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], device=dev)
        x[:, 0] = ref_pose
        scale_emb = nerf_embed(scale, self.denoiser.multires)
        poses: List[Tensor] = []
        preds: List[Tensor] = []
        runs: List[int] = [1, num_steps] if one_step_init else [num_steps]
        for n in runs:
            sig = inference_sigmas(n, dev)
            for i in range(n):
                t = sig[i] * 1000.0      # num_train_timesteps
                v = self.denoiser(x, t, latent, xyz, normals, scale_emb, n_lower)
                if record:
                    poses.append(x.clone())
                    preds.append(v)
                x = self._euler(x, v, sig[i + 1] - sig[i])
                x[:, 0] = ref_pose
        if record:
            return x, torch.stack(poses), torch.stack(preds)
        return x, torch.empty(0, device=dev), torch.empty(0, device=dev)

    @torch.jit.export
    def to_matrix(self, x: Tensor, centers: Tensor) -> Tensor:
        """상악 자세 (K,7) 정규화 조립 좌표 → (K,4,4) float64 mm 변환 (garf_common.pose_to_T와 같은 식)."""
        p = x.double()
        q = p[:, 3:] / torch.linalg.vector_norm(p[:, 3:], 2.0, [-1], True)
        R = quaternion_to_matrix(q)
        t = p[:, :3] * self.scale_mm + centers[0].unsqueeze(0) - (R @ centers[1].unsqueeze(-1)).squeeze(-1)
        out = torch.zeros(x.shape[0], 4, 4, dtype=torch.float64, device=x.device)
        out[:, :3, :3] = R
        out[:, :3, 3] = t
        out[:, 3, 3] = 1.0
        return out

    def forward(self, lower_points: Tensor, lower_normals: Tensor, upper_points: Tensor, upper_normals: Tensor,
                num_samples: int = 1, num_steps: int = 20, initial: Optional[Tensor] = None,
                one_step_init: bool = True) -> Tensor:
        dev = lower_points.device
        xyz, nrm, scale, centers = self.normalize(lower_points, lower_normals, upper_points, upper_normals)
        n_l = lower_points.shape[0]
        # 원본처럼 시작 잡음을 인코더보다 먼저 뽑음 (CUDA SDPA가 난수 생성기 offset을 움직일 수 있음)
        x0 = self.initial_poses(num_samples, dev) if initial is None else initial
        latent = self.encode(xyz, nrm, n_l, None)
        x, _, _ = self.sample(latent, xyz, nrm, scale, n_l, x0, num_steps, one_step_init, False)
        return self.to_matrix(x[:, 1], centers)
