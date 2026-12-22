"""T-019: macOS(MPS·CPU)용 GARF TorchScript 모델.

T-018 `garf_ts.GarfBite`를 그대로 상속하고 float64를 쓰는 두 곳만 장치에 따라 나눈다.
MPS는 float64 텐서를 만들 수 없기 때문이다.

- CPU·CUDA: T-018과 같은 식(`normalize`, `to_matrix` float64). 결과가 T-018 `.pt`와 비트 단위로 같다.
- MPS: 같은 식을 장치 위 float32로 계산한다(순수 MPS 경로). `to_matrix` 결과는 MPS에서 float32로 만든 뒤
  CPU float64로 옮겨 반환한다. 반환 규약 "(K,4,4) float64"를 지키려면 CPU로 옮겨야 한다.

인코더·Denoiser·SE(3) 적분은 T-018 코드 그대로다.
"""
import os
import sys
from typing import Tuple

import torch
from torch import Tensor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from garf_ts import GarfBite, quaternion_to_matrix  # noqa: E402
from weights import load_ckpt  # noqa: E402


class GarfBiteMac(GarfBite):
    @torch.jit.export
    def normalize(self, lower_points: Tensor, lower_normals: Tensor, upper_points: Tensor, upper_normals: Tensor
                  ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """mm 입력 → (정규화 좌표 (N,3) f32, 법선 (N,3) f32, 크기 (2,1) f32, 중심 (2,3) mm).
        중심은 CPU·CUDA에서 f64, MPS에서 f32."""
        if lower_points.device.type == 'mps':
            lo = lower_points.float() / self.scale_mm
            up = upper_points.float() / self.scale_mm
        else:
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
    def to_matrix(self, x: Tensor, centers: Tensor) -> Tensor:
        """상악 자세 (K,7) → (K,4,4) float64 mm 변환. MPS 입력이면 f32로 계산하고 CPU f64로 반환."""
        if x.device.type == 'mps':
            p = x.float()
            c = centers.float()
        else:
            p = x.double()
            c = centers.double()
        q = p[:, 3:] / torch.linalg.vector_norm(p[:, 3:], 2.0, [-1], True)
        R = quaternion_to_matrix(q)
        t = p[:, :3] * self.scale_mm + c[0].unsqueeze(0) - (R @ c[1].unsqueeze(-1)).squeeze(-1)
        out = torch.zeros(x.shape[0], 4, 4, dtype=p.dtype, device=x.device)
        out[:, :3, :3] = R
        out[:, :3, 3] = t
        out[:, 3, 3] = 1.0
        if x.device.type == 'mps':
            return out.cpu().double()
        return out


def load_mac(path, half_attention=True):
    """체크포인트 → (GarfBiteMac eval, 보고 dict). 가중치 적재·점검은 T-018 `load_ckpt` 그대로."""
    base, rep = load_ckpt(path, half_attention=half_attention)
    model = GarfBiteMac(half_attention=half_attention)
    model.load_state_dict(base.state_dict(), strict=True)
    return model.eval(), rep
