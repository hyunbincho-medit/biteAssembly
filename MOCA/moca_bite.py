"""MOCA 래퍼 공통 (T-014): 경로, 교합 쌍 데이터셋, 대체 인코더(RPF PTv3), 모델 만들기, 예측.

원본(upstream/)은 고치지 않습니다. 원본과 다른 점은 모두 이 파일에 있습니다.

1. 인코더: 원본의 고정 Hunyuan3D-2 ShapeVAE는 한국에서 사용권이 없어 쓰지 않습니다(Territory 제외).
   대신 RPF 공개 가중치(Apache-2.0)의 PTv3 인코더(점마다 64차원)를 고정 인코더로 씁니다.
   토큰 i의 특징 = 그 토큰이 뽑힌 표면 점의 PTv3 특징. MOCA Flow의 local_feat_dim(64)과 모양이 같습니다.
2. 초기화: MOCA_base.ckpt의 Flow·구조 head를 모두 적재하고, emb_proj에서 Hunyuan 잠재 특징이 들어가던
   마지막 64열만 0으로 둡니다. 학습 시작 시점에는 특징을 무시하므로 공개 가중치와 같은 함수이고,
   PTv3 특징은 0에서부터 쓰기 시작합니다. (--no_zero_local로 끌 수 있음)
3. 한 세트 = 한 물체, 하악(부품 0)·상악(부품 1) = 두 조각. 세트를 섞거나 장면을 합성하지 않습니다.
4. 스케일: 원본(robust_part_bbox)은 정답 좌표의 축 정렬 박스로 정합니다. 추론 때 정답이 없으므로
   s = 2 × (턱마다 토큰 중심에서 가장 먼 표면 점까지의 거리 중 큰 값)으로 정합니다(회전 불변, 입력만 사용).
5. 학습 목표 자세: 원본은 '가장 안정한 받침면' 자세입니다. 교합은 정답 좌표계의 위쪽이 세트마다 달라서
   하악 중심 → 상악 중심 방향을 +y로 세우고 바닥(y=0)에 놓습니다. 원본처럼 yaw는 무작위·손실에서 용서합니다.
   정답은 학습 목표(pointclouds_gt)에만 쓰고 입력에는 들어가지 않습니다.
6. 토큰 수: 원본 규칙 그대로 K = clamp(round_8(10,000/m² × 면적), 192, 512). 악궁 면적이 약 0.002 m²라
   모든 턱이 하한 192에 걸립니다(data/moca/areas_v1.csv, make_areas.py).
7. 로거: wandb는 끕니다(치과 데이터). 검증은 bitedata.monitor(고정 자세, 공통 지표)로 합니다.

좌표 약속
- bitedata 쌍(poses.sample_pair): ref = 하악, src = 상악, 입력 단위 = mm / scale_mm(50).
- MOCA 입력: 턱마다 토큰 중심을 빼고 s로 나눈 값(정규화 단위). 모델은 토큰마다 조립 위치를 생성하고,
  부품마다 Procrustes로 입력 → 조립 변환 L(하악), U(상악)를 구합니다. 예측 = inv(L) @ U를 bitedata 단위로 되돌림.
"""
import os
import sys
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
UPSTREAM = os.path.join(HERE, 'upstream')                       # MOCA 5824a9c
RPF_UPSTREAM = os.path.join(REPO_ROOT, 'RPF', 'upstream')       # RPF 9f076be (PTv3 인코더 코드)
RUNS_DIR = os.path.join(HERE, 'runs')
WEIGHTS_DIR = os.path.join(RUNS_DIR, 'weights')
MOCA_CKPT = os.path.join(WEIGHTS_DIR, 'MOCA_base.ckpt')
RPF_CKPT = os.path.join(WEIGHTS_DIR, 'RPF_base_full_anchorfree_ep2000.ckpt')
AREAS_CSV = os.path.join(REPO_ROOT, 'data', 'moca', 'areas_v1.csv')
for p in (REPO_ROOT, UPSTREAM, RPF_UPSTREAM):
    if p not in sys.path:
        sys.path.insert(0, p)

# 치과 데이터: 외부 기록 서비스로 아무것도 보내지 않습니다.
os.environ['WANDB_MODE'] = 'disabled'

MAX_PARTS = 2               # 하악, 상악
LOWER, UPPER = 0, 1
JAWS = ('lower', 'upper')   # 부품 순서
LATENTS_PER_M2 = 10000.0    # 원본 data 설정
MIN_TOKENS, MAX_TOKENS, TOKEN_QUANTUM = 192, 512, 8
N_SURF = 2500               # 턱마다 인코더가 보는 표면 점 수(= 토큰 후보). RPF 학습과 같은 수
LOCAL_FEAT_DIM = 64
# 실험 옵션 (train/eval이 bite_config.json의 flags로 설정; 기본값 = E001~E003 동작)
ANCHOR = 'none'            # 'none' = 원본 anchor-free | 'lower' = 하악 고정(입력 자세 그대로가 목표 좌표계, E007~)
CANON = 'none'             # 'none' = 부품 입력을 무작위 회전 | 'normal' = 턱마다 자기 평균 법선을 하악 +y·상악 -y로 맞추고
                           #   y축 둘레만 무작위 회전 (정답 미사용; 정답 교합에서 평균 법선이 상대 턱을 향하는 비율 99.6% 이상)
JAW_SIGN = (1.0, -1.0)     # 하악 평균 법선 → +y, 상악 → -y
ENCODER_GRAD_CKPT = False  # 인코더 학습 시 기울기 체크포인트 (train_bite --encoder_grad_ckpt)


# ----------------------------------------------------------------------------- 공통 계산

def token_budget(area_m2, latents_per_m2=LATENTS_PER_M2, kmin=None, kmax=None, quantum=TOKEN_QUANTUM):
    """원본 PointCloudDataset._hunyuan_token_budget과 같은 식. 하한·상한은 호출 시점의 MIN_TOKENS·MAX_TOKENS."""
    kmin = MIN_TOKENS if kmin is None else kmin
    kmax = max(MAX_TOKENS, kmin) if kmax is None else kmax
    k = np.round(np.asarray(area_m2, np.float64) * latents_per_m2 / quantum) * quantum
    return np.clip(k, kmin, kmax).astype(np.int64)


def fps_indices(points, k, rng):
    """원본 _farthest_point_sample(시작점 무작위)과 같은 FPS. 번호만 돌려줍니다."""
    from moca.data.dataset import _farthest_point_sample
    _, idx = _farthest_point_sample(np.asarray(points, np.float32), int(k), rng, return_indices=True)
    return idx


def load_areas(path=AREAS_CSV):
    import pandas as pd
    df = pd.read_csv(path, encoding='utf-8-sig').set_index('set')
    bad = df[df['status'] != 'ok']
    if len(bad):
        raise RuntimeError(f'면적 계산 실패 세트 {len(bad)}개: {bad.index[:5].tolist()}')
    return df


def part_areas_m2(areas, name, ver):
    return np.array([areas.loc[name, f'{jaw}_{ver}_area_mm2'] for jaw in JAWS], np.float64) * 1e-6


def _rotation_to_y(v):
    """단위 벡터 v를 +y로 보내는 최소 회전 (Rodrigues)."""
    v = np.asarray(v, np.float64) / np.linalg.norm(v)
    y = np.array([0.0, 1.0, 0.0])
    c = float(v @ y)
    if c < -1 + 1e-9:
        return np.diag([1.0, -1.0, -1.0])     # x축으로 180°
    k = np.cross(v, y)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + K + K @ K / (1.0 + c)


def _random_rotation(rng):
    from scipy.spatial.transform import Rotation
    return Rotation.random(random_state=rng).as_matrix()


def _yaw(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def canon_rotation(normals, j, rng):
    """CANON='normal': 턱 j의 평균 법선을 ±y로 보내고 y축 둘레 무작위 회전. 'none': 무작위 SO(3)."""
    if CANON == 'normal':
        return _yaw(rng.uniform(0, 2 * np.pi)) @ _rotation_to_y(JAW_SIGN[j] * np.asarray(normals).mean(0))
    return _random_rotation(rng)


def _pad(values, fill=0):
    values = np.asarray(values)
    out = np.full((MAX_PARTS, *values.shape[1:]), fill, dtype=values.dtype)
    out[:len(values)] = values
    return out


def _sample_dict(name, index, tok_in, tok_gt, nrm_in, nrm_gt, surf_in, surf_nrm_in, tok_surf_idx,
                 rots, trans, counts, surf_counts, areas_m2, s_m, floor_dist):
    """원본 _transform 결과와 같은 키의 샘플 dict (varlen_collate_fn 입력)."""
    total_area = float(np.sum(areas_m2))
    n_tok = int(np.sum(counts))
    token_radius_m = np.sqrt(2.0 * total_area / (3.0 * np.sqrt(3.0) * max(n_tok, 1)))
    overlap_m = np.sqrt(2.0 * total_area / float(np.sum(surf_counts)) + 1e-4)
    anchor = np.zeros(MAX_PARTS, bool)
    anchor[LOWER] = True                    # anchor-free: 지표의 기준 부품만(모델에 숨김) | ANCHOR='lower': 하악 고정
    anchor_mask = np.zeros(n_tok, bool)
    anchor_mask[:counts[LOWER]] = True
    obj = np.full(MAX_PARTS, -1, np.int64)
    obj[:2] = 0
    return {
        'index': index, 'name': name, 'dataset_name': 'bite', 'num_parts': 2,
        'overlap_threshold': np.array(overlap_m / s_m, np.float32),
        'pointclouds': tok_in.astype(np.float32), 'pointclouds_gt': tok_gt.astype(np.float32),
        'pointclouds_normals': nrm_in.astype(np.float32), 'pointclouds_normals_gt': nrm_gt.astype(np.float32),
        'anchor_indices': anchor_mask, 'token_surface_indices': tok_surf_idx.astype(np.int64),
        'rotations': _pad(np.stack(rots)).astype(np.float32), 'translations': _pad(np.stack(trans)).astype(np.float32),
        'points_per_part': _pad(np.asarray(counts, np.int64)), 'anchor_parts': anchor,
        'init_rotation': np.eye(3, dtype=np.float32), 'scales': np.array(s_m, np.float32),
        'coordinate_scale_multiplier': np.array(1.0, np.float32), 'coord_unscale': np.array(s_m, np.float32),
        'object_parts': obj, 'support_floor_distance': _pad(np.asarray(floor_dist, np.float32), np.inf),
        'surface_points': surf_in.astype(np.float32), 'surface_normals': surf_nrm_in.astype(np.float32),
        'surface_sharp_flags': np.zeros((len(surf_in), 1), np.float32),
        'surface_points_per_part': _pad(np.asarray(surf_counts, np.int64)),
        'surface_area_per_part': _pad(np.asarray(areas_m2, np.float32)),
        'token_radius': np.array(token_radius_m / s_m, np.float32),
    }


def build_train_sample(name, index, surf_mm, nrm, areas_m2, rng, yaw=True, rotate_parts=True):
    """정답 교합 좌표(mm)의 턱별 표면 점·법선 → 학습 샘플.

    surf_mm, nrm: [하악 (n,3), 상악 (n,3)] (정답 좌표). 정답은 pointclouds_gt(목표)에만 들어갑니다.
    """
    K = np.minimum(token_budget(areas_m2), [len(p) for p in surf_mm])
    tok = [fps_indices(p, k, rng) for p, k in zip(surf_mm, K)]
    pivots = [p[t].mean(0) for p, t in zip(surf_mm, tok)]
    r = max(np.linalg.norm(p - c, axis=1).max() for p, c in zip(surf_mm, pivots))
    s_mm = 2.0 * r
    anchored = ANCHOR == 'lower'
    if anchored:
        # 하악 고정: 하악 입력(토큰 중심 기준, 무작위 회전) 좌표계가 곧 목표 좌표계. 상악만 옮겨야 함
        c = pivots[LOWER]
        R = canon_rotation(nrm[LOWER], LOWER, rng)
    else:
        # 정답 정규 좌표계: 토큰 전체 중심 → 하악→상악 방향을 +y → s로 나눔 → 바닥 y=0 → (학습) 무작위 yaw
        allt = np.concatenate([p[t] for p, t in zip(surf_mm, tok)])
        c = allt.mean(0)
        R = _rotation_to_y(surf_mm[UPPER].mean(0) - surf_mm[LOWER].mean(0))
        if yaw:
            R = _yaw(rng.uniform(0, 2 * np.pi)) @ R
    gt = [(p - c) @ R.T / s_mm for p in surf_mm]
    gtn = [n @ R.T for n in nrm]
    if not anchored:
        floor = min(g[t][:, 1].min() for g, t in zip(gt, tok))
        for g in gt:
            g[:, 1] -= floor
    tok_in, tok_gt, nin, ngt, s_in, sn_in, idx, rots, trans, floor_dist = [], [], [], [], [], [], [], [], [], []
    off = 0
    for j in range(2):
        piv = gt[j][tok[j]].mean(0)
        Rr = canon_rotation(gtn[j], j, rng) if rotate_parts and not (anchored and j == LOWER) else np.eye(3)
        part_in = (gt[j] - piv) @ Rr.T              # 입력: 토큰 중심을 빼고 무작위 회전
        order = rng.permutation(len(tok[j]))
        t_j = tok[j][order]
        tok_in.append(part_in[t_j])
        tok_gt.append(gt[j][t_j])
        nin.append(gtn[j][t_j] @ Rr.T)
        ngt.append(gtn[j][t_j])
        s_in.append(part_in)
        sn_in.append(gtn[j] @ Rr.T)
        idx.append(off + t_j)
        off += len(gt[j])
        rots.append(Rr.T)                           # gt = input @ rot.T + trans
        trans.append(piv)
        floor_dist.append(np.inf if anchored else gt[j][tok[j]][:, 1].min())   # 하악 고정: 바닥 없음
    return _sample_dict(name, index, np.concatenate(tok_in), np.concatenate(tok_gt), np.concatenate(nin),
                        np.concatenate(ngt), np.concatenate(s_in), np.concatenate(sn_in), np.concatenate(idx),
                        rots, trans, [len(t) for t in tok], [len(p) for p in surf_mm], areas_m2, s_mm / 1000.0,
                        floor_dist)


def build_infer_sample(pair, areas_m2, scale_mm, rng, index=0, rand_rot=False):
    """bitedata 쌍(입력 자세) → 추론 샘플과 되돌림 행렬 A_j (bitedata 입력 단위 → MOCA 정규화 단위, 4x4).

    정답은 쓰지 않습니다. pointclouds_gt는 모양만 맞춘 0이며, 원본 anchor-free 샘플링도 모양만 읽습니다.
    ANCHOR='lower'이면 하악 토큰의 목표 = 하악 입력 그대로(목표 좌표계의 정의)이고, 상악은 0입니다.
    rand_rot=True이면 턱마다 학습과 같은 방식(canon_rotation)으로 회전한 입력을 씁니다(추론 회전 앙상블, E014).
    회전은 A_j에 들어가므로 되돌림 결과는 같은 입력 좌표계입니다.
    """
    pts = [pair['ref_points'].astype(np.float64) * scale_mm, pair['src_points'].astype(np.float64) * scale_mm]
    nrm = [pair['ref_normals'].astype(np.float64), pair['src_normals'].astype(np.float64)]
    K = np.minimum(token_budget(areas_m2), [len(p) for p in pts])
    tok = [fps_indices(p, k, rng) for p, k in zip(pts, K)]
    pivots = [p[t].mean(0) for p, t in zip(pts, tok)]
    s_mm = 2.0 * max(np.linalg.norm(p - c, axis=1).max() for p, c in zip(pts, pivots))
    A = []
    s_in, tok_in, nin, idx = [], [], [], []
    off = 0
    for j in range(2):
        C = canon_rotation(nrm[j], j, rng) if (CANON == 'normal' or rand_rot) else np.eye(3)
        part = (pts[j] - pivots[j]) @ C.T / s_mm
        nrm[j] = nrm[j] @ C.T
        s_in.append(part)
        tok_in.append(part[tok[j]])
        nin.append(nrm[j][tok[j]])
        idx.append(off + tok[j])
        off += len(part)
        M = np.eye(4)
        M[:3, :3] = C * scale_mm / s_mm
        M[:3, 3] = -C @ pivots[j] / s_mm
        A.append(M)
    tok_in = np.concatenate(tok_in)
    tok_gt = np.zeros_like(tok_in)
    if ANCHOR == 'lower':
        tok_gt[:len(tok[LOWER])] = tok_in[:len(tok[LOWER])]
    sample = _sample_dict(pair.get('set', ''), index, tok_in, tok_gt, np.concatenate(nin),
                          np.zeros_like(tok_in), np.concatenate(s_in), np.concatenate(nrm), np.concatenate(idx),
                          [np.eye(3)] * 2, [np.zeros(3)] * 2, [len(t) for t in tok], [len(p) for p in pts],
                          areas_m2, s_mm / 1000.0, [np.inf, np.inf])
    return sample, A


def relative_transform(R, t, A_l, A_u):
    """부품별 Procrustes (조립 = 입력 @ R.T + t, 정규화 단위) → bitedata 예측 4x4 (상악 입력 → 하악 입력)."""
    L, U = np.eye(4), np.eye(4)
    L[:3, :3], L[:3, 3] = R[LOWER], t[LOWER]
    U[:3, :3], U[:3, 3] = R[UPPER], t[UPPER]
    T = np.linalg.inv(A_l) @ np.linalg.inv(L) @ U @ A_u
    T[3] = [0, 0, 0, 1]
    return T


# ----------------------------------------------------------------------------- 데이터셋

class BiteMocaDataset:
    """split_v1 세트 → MOCA 학습 샘플. 매번 새 버전(full/cut), 새 표면 점, 새 토큰, 새 자세."""

    def __init__(self, subset='train', points_dir=None, split_csv=None, areas_csv=AREAS_CSV, n_surf=N_SURF,
                 cut_prob=0.5, limit=0, names=None, yaw=True):
        import pandas as pd
        from bitedata import POINTS_DIR, SPLIT_CSV
        self.points_dir = points_dir or POINTS_DIR
        split = pd.read_csv(split_csv or SPLIT_CSV, encoding='utf-8-sig')
        self.sets = list(names) if names is not None else split.loc[split['split'] == subset, 'set'].tolist()
        if limit:
            self.sets = self.sets[:limit]
        self.areas = load_areas(areas_csv)
        self.n_surf, self.cut_prob, self.yaw = n_surf, cut_prob, yaw

    def __len__(self):
        return len(self.sets)

    def __getitem__(self, i):
        name = self.sets[i]
        rng = np.random.default_rng(np.random.randint(0, 2 ** 31 - 1))   # 전역 seed(worker별)에서 이어짐
        z = np.load(os.path.join(self.points_dir, name + '.npz'))
        ver = 'cut' if rng.random() < self.cut_prob else 'full'
        surf, nrm = [], []
        for jaw in JAWS:
            p, n = z[f'{jaw}_{ver}_p'], z[f'{jaw}_{ver}_n']
            sel = rng.choice(len(p), self.n_surf, replace=False)
            surf.append(p[sel].astype(np.float64))
            nrm.append(n[sel].astype(np.float64))
        return build_train_sample(name, i, surf, nrm, part_areas_m2(self.areas, name, ver), rng, yaw=self.yaw)


def make_collate(structural_targets_config):
    """원본 varlen_collate_fn. structural_targets_config는 MOCA.setup()이 채우는 dict(같은 객체)입니다."""
    from moca.data.datamodule import varlen_collate_fn

    def collate(batch):
        return varlen_collate_fn(batch, structural_targets_config=structural_targets_config)
    return collate


# ----------------------------------------------------------------------------- 대체 인코더

def make_ptv3_extractor(rpf_ckpt=RPF_CKPT, trainable=False):
    """RPF 공개 전체 가중치의 feature_extractor(PTv3, 64차원)를 MOCA의 online 특징 추출기 형식으로 감쌉니다.

    입력: 배치의 surface_points(턱마다 토큰 중심 기준, 정규화 단위), surface_normals, surface_points_per_part,
         token_surface_indices(샘플 안 표면 점 번호), cu_seqlens(토큰 경계).
    RPF 인코더는 '자기 중심 기준 최대 반지름'으로 나눈 좌표를 봤으므로(rpf_common.part_scale) 같은 정의로 다시 나눕니다.
    출력: {'features': (토큰 수, 64)} — 토큰 i = 그 토큰이 뽑힌 표면 점의 특징.
    """
    import torch
    from torch import nn
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate

    with initialize_config_dir(config_dir=os.path.join(RPF_UPSTREAM, 'config'), version_base='1.3'):
        cfg = compose(config_name='RPF_base_main', overrides=['+model.feature_extractor.build_overlap_head=false'])
    enc = instantiate(cfg.model.feature_extractor)
    grid_size = float(enc.grid_size)
    if rpf_ckpt:
        sd = torch.load(rpf_ckpt, map_location='cpu', weights_only=False)['state_dict']
        sub = {k[len('feature_extractor.'):]: v for k, v in sd.items() if k.startswith('feature_extractor.')}
        enc.load_state_dict(sub, strict=True)
        del sd
    backbone = enc.encoder          # PointTransformerV3Objcentric (LightningModule 껍데기는 버림)

    class _PTv3Features(nn.Module):
        requires_batch_context = True
        raw_descriptor_dim = None
        feature_dim = LOCAL_FEAT_DIM
        pc_feat_dim = LOCAL_FEAT_DIM

        def __init__(self):
            super().__init__()
            self.backbone = backbone
            self.trainable = bool(trainable)
            self.grid_size = grid_size

        def set_backbone_trainable(self, flag):
            # 학습할 때도 평가 모드(drop path 끔·정규화 통계 고정)를 유지하고 기울기만 켭니다 (GARF --encoder_lr_ratio와 같음, E027)
            flag = bool(flag) and self.trainable
            self.backbone.eval()
            for prm in self.backbone.parameters():
                prm.requires_grad = flag

        def forward(self, data_dict):
            if self.backbone.training:
                self.backbone.eval()                     # 고정·학습 모두: drop path·정규화 통계를 항상 평가 모드로
            sp = data_dict['surface_points']
            dev = data_dict['pointclouds'].device
            sp = sp.to(dev).float()
            sn = data_dict['surface_normals'].to(dev).float()
            spp = data_dict['surface_points_per_part'].to(dev).long()        # (B, P)
            B, S, _ = sp.shape
            tot = spp.sum(1)
            if not bool((tot == S).all()):
                raise ValueError(f'샘플마다 표면 점 수가 같아야 합니다: {tot.tolist()} vs {S}')
            r = sp.norm(dim=-1).amax(dim=1).clamp_min(1e-6)                    # 샘플별 최대 반지름 (턱 중심 기준)
            coord = (sp / r.view(B, 1, 1)).reshape(-1, 3)
            nrm = sn.reshape(-1, 3)
            valid = spp > 0
            offset = torch.cumsum(spp[valid], dim=0)
            obj_offset = torch.arange(1, B + 1, device=dev) * S
            grad = self.trainable and self.training and torch.is_grad_enabled()

            def run_backbone(coord, nrm):
                _, point = self.backbone({
                    'coord': coord, 'offset': offset, 'offset_level1': offset, 'offset_level0': obj_offset,
                    'feat': torch.cat([coord, nrm], dim=-1),
                    'grid_size': torch.tensor(self.grid_size, device=dev),
                })
                return point['feat']

            with torch.set_grad_enabled(grad), torch.autocast('cuda', dtype=torch.float16):
                if grad and ENCODER_GRAD_CKPT:
                    # 인코더 전체를 한 번에 재계산 (활성값을 역전파 때 다시 만듦, GPU 메모리 절약)
                    from torch.utils.checkpoint import checkpoint
                    feat = checkpoint(run_backbone, coord, nrm, use_reentrant=False)
                else:
                    feat = run_backbone(coord, nrm)
            feats = feat.float().view(B, S, -1)
            cu = data_dict['cu_seqlens'].tolist()
            tsi = data_dict['token_surface_indices'].to(dev).long()
            out = torch.cat([feats[b, tsi[cu[b]:cu[b + 1]]] for b in range(B)], dim=0)
            return {'features': out}

    m = _PTv3Features()
    m.set_backbone_trainable(trainable)
    return m


# ----------------------------------------------------------------------------- 모델

def compose_cfg(overrides=()):
    from hydra import compose, initialize_config_dir
    with initialize_config_dir(config_dir=os.path.join(UPSTREAM, 'config'), version_base='1.3'):
        cfg = compose(config_name='MOCA_main', overrides=['model.feature_extractor=null', *overrides])
    return cfg


ANCHOR_OVERRIDES = ['model.anchor_free=false', 'model.unified_training.hide_anchor_flags=false',
                    'model.unified_training.pose_invariance=none']


def build_model(init='moca', moca_ckpt=MOCA_CKPT, rpf_ckpt=RPF_CKPT, zero_local=True, encoder_trainable=False,
                overrides=(), same_object_weight=None):
    """MOCA(원본 설정) + 대체 인코더.

    init: 'moca' = 공개 MOCA_base.ckpt 적재(인코더 제외 전부), 'scratch' = Flow·head 무작위(같은 고정 인코더),
          파일 경로 = 우리 학습 체크포인트(Lightning) 적재.
    반환: (model, cfg, info)
    """
    import torch
    from hydra.utils import instantiate
    ov = list(overrides) + (ANCHOR_OVERRIDES if ANCHOR == 'lower' else [])
    if same_object_weight is not None:
        ov.append(f'model.structural_heads.same_object_loss_weight={same_object_weight}')
    cfg = compose_cfg(ov)
    model = instantiate(cfg.model)
    model.feature_extractor = make_ptv3_extractor(rpf_ckpt or RPF_CKPT, trainable=encoder_trainable)
    model.frozen_encoder = not encoder_trainable
    info = {'init': init, 'encoder_ckpt': rpf_ckpt or RPF_CKPT, 'anchor': ANCHOR, 'canon': CANON, 'min_tokens': MIN_TOKENS}
    if init != 'scratch':
        path = moca_ckpt if init == 'moca' else init
        sd = torch.load(path, map_location='cpu', weights_only=False)['state_dict']
        if init == 'moca':
            sd = {k: v for k, v in sd.items() if not k.startswith('feature_extractor.')}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        bad_missing = [k for k in missing if not k.startswith('feature_extractor.')]
        if bad_missing or unexpected:
            raise RuntimeError(f'체크포인트 키 불일치: missing {bad_missing[:6]}, unexpected {list(unexpected)[:6]}')
        info.update(ckpt=path, n_loaded=len(sd), n_missing_encoder=len(missing))
        if init == 'moca' and zero_local:
            W = model.flow_model.encoding_manager.emb_proj.weight
            with torch.no_grad():
                info['zeroed_local_norm'] = float(W[:, -LOCAL_FEAT_DIM:].norm())
                W[:, -LOCAL_FEAT_DIM:] = 0.0
    model._freeze_encoder()
    return model, cfg, info


def apply_flags(flags):
    """학습 flags(bite_config.json)의 실험 옵션을 모듈 설정에 반영합니다. 없는 키는 기본값(E001~E003 동작)."""
    global ANCHOR, MIN_TOKENS, CANON
    flags = flags or {}
    ANCHOR = flags.get('anchor') or 'none'
    CANON = flags.get('canon') or 'none'
    if CANON not in ('none', 'normal'):
        raise ValueError(f'canon은 none | normal: {CANON}')
    MIN_TOKENS = int(flags.get('min_tokens') or 192)
    if ANCHOR not in ('none', 'lower'):
        raise ValueError(f'anchor는 none | lower: {ANCHOR}')
    return {'anchor': ANCHOR, 'canon': CANON, 'min_tokens': MIN_TOKENS, 'encoder_ckpt': flags.get('encoder_ckpt') or RPF_CKPT}


# ----------------------------------------------------------------------------- 예측

def pairs_to_batch(pairs, areas, scale_mm, device='cuda', seed=0, rand_rot=False):
    """bitedata 쌍 목록 → MOCA 배치(장치로 옮김)와 되돌림 행렬 목록. 토큰 FPS 시작점은 세트 이름 + seed로 고정."""
    import torch
    from moca.data.datamodule import varlen_collate_fn
    samples, As = [], []
    for i, p in enumerate(pairs):
        rng = np.random.default_rng([int(seed), zlib.crc32(p.get('set', str(i)).encode('utf-8'))])
        s, A = build_infer_sample(p, part_areas_m2(areas, p['set'], p['ver']), scale_mm, rng, index=i, rand_rot=rand_rot)
        samples.append(s)
        As.append(A)
    batch = varlen_collate_fn(samples, structural_targets_config=None)
    batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
    return batch, As


GROUP_THRESHOLD = 0.7      # 원본 eval/benchmark.py: 같은 물체 확률의 평균 연결 군집을 자르는 값


def predict_pairs(model, pairs, areas, scale_mm, n_samples=1, steps=None, seed=0, return_extra=False, tta=False,
                  osi='none'):
    """쌍 목록 → [n_samples][B] 예측 변환(4x4, 상악 입력 → 하악 입력, bitedata 입력 단위).

    자세는 원본 평가의 R_raw, t_raw처럼 부품별 Procrustes 결과를 정렬 없이 씁니다.
    return_extra=True이면 첫 답의 마지막 샘플링 단계에서 읽은 같은 물체 확률(원본 그룹 판정과 같은 위치)도 돌려줍니다.
    두 조각이면 확률 < 0.7일 때 서로 다른 물체로 분리된 것입니다(그래도 자세는 평가 분모에 남김).
    tta=True이면 k>=1번째 답은 턱마다 무작위 회전한 입력과 다른 토큰 FPS 시작점(seed+k)으로 만듭니다. k=0은 기본과 같습니다.
    osi: 'none'(원본 샘플러) | 'restart' | 'renoise{t}' — sample_osi 참고 (E024, 정답 미사용).
    """
    import torch
    from moca.procrustes import fit_transformations
    batch, As = pairs_to_batch(pairs, areas, scale_mm, seed=seed)
    if steps is not None:
        model.inference_sampling_steps = int(steps)
    flow = model.flow_model
    tap = {}

    def tapped_flow(**kwargs):
        v, tap['hidden'] = flow(return_structure_hidden=True, **kwargs)
        return v

    out, probs = [], None
    try:
        if return_extra:
            model._flow_model_for_sampling = lambda: tapped_flow
        with torch.autocast('cuda', dtype=torch.float16):
            for k in range(n_samples):
                if tta and k > 0:
                    batch, As = pairs_to_batch(pairs, areas, scale_mm, seed=seed + k, rand_rot=True)
                pred = (model._sample_all_parts_rectified_flow(batch) if osi == 'none' else sample_osi(model, batch, osi))
                if return_extra and k == 0:
                    with torch.inference_mode():
                        lg = model._predict_structural_heads(
                            structure_hidden=tap.pop('hidden'), points_per_part=batch['points_per_part'],
                            cu_seqlens_batch=batch['cu_seqlens'].to(dtype=torch.int32))['same_object_logits']
                    probs = torch.sigmoid(lg[:, LOWER, UPPER].float()).cpu().numpy()
                    model._flow_model_for_sampling = lambda: flow
                R, t = fit_transformations(batch['pointclouds'].float(), pred.float(), batch['points_per_part'],
                                           cu_seqlens_batch=batch['cu_seqlens'])
                R, t = R.double().cpu().numpy(), t.double().cpu().numpy()
                out.append([relative_transform(R[b], t[b], *As[b]) for b in range(len(pairs))])
    finally:
        if 'MOCA' in type(model).__name__ and '_flow_model_for_sampling' in model.__dict__:
            del model._flow_model_for_sampling        # 인스턴스 덮어쓰기 제거 → 클래스 메서드로 복귀
    if return_extra:
        return out, [{'same_object_prob': float(p), 'split': bool(p < GROUP_THRESHOLD)} for p in probs]
    return out


def make_predict_batch(model, areas, scale_mm, steps=None):
    def predict_batch(pairs):
        return predict_pairs(model, pairs, areas, scale_mm, 1, steps=steps)[0]
    return predict_batch


# ----------------------------------------------------------------------------- 한 단계 초기화 (E024, GARF one-step init 참고)

def sample_osi(model, data_dict, osi):
    """원본 _sample_all_parts_rectified_flow와 같은 입력·흐름 호출로, 시작점만 한 단계 추정으로 바꿉니다 (정답 미사용).

    먼저 사전분포 잡음 x1에서 한 단계(dt=1)로 조립 추정 x0_hat = x1 - v(x1, t=1)을 만듭니다.
    - 'restart': GARF one_step_init과 같은 방식. x0_hat을 t=1의 상태로 놓고 원래 단계 수로 처음부터 다시 생성합니다.
    - 'renoise{t}' (예: renoise0.5): x_t = t·새 잡음 + (1-t)·x0_hat로 섞고 t에서 0까지 원래 단계 수로 생성합니다.
    잡음 크기는 model.prior_std(추론 잡음 배율 반영)를 그대로 씁니다. 반환은 원본과 같은 (토큰 수, 3) 조립 위치입니다.
    """
    import torch
    with torch.inference_mode():
        data_dict = model._ensure_online_features(data_dict)
        x_0 = data_dict['pointclouds_gt']
        cond = data_dict['pointclouds']
        cond_normals = data_dict['pointclouds_normals']
        local_features = data_dict.get('features', None)
        points_per_part = data_dict['points_per_part']
        cu_seqlens_batch = data_dict['cu_seqlens'].to(x_0.device, dtype=torch.int32)
        cu_seqlens_parts, max_seqlen_part, max_seqlen_batch = model._packed_all_parts_metadata(points_per_part, cu_seqlens_batch)
        sample_lengths = (cu_seqlens_batch[1:] - cu_seqlens_batch[:-1]).to(dtype=torch.long)
        point_scales = data_dict.get('point_scales', None)
        if point_scales is not None:
            scales_all = point_scales.to(device=x_0.device, dtype=x_0.dtype)
        else:
            scales = data_dict['scales'].view(-1).to(device=x_0.device, dtype=x_0.dtype)
            scales_all = torch.repeat_interleave(scales, sample_lengths)
        part_areas = data_dict.get('surface_area_per_part', None)
        part_extents_all = None
        if part_areas is not None:
            ppp = points_per_part.to(device=x_0.device, dtype=torch.long)
            valid = ppp > 0
            part_extents_all = torch.repeat_interleave(
                torch.sqrt(part_areas.to(device=x_0.device, dtype=x_0.dtype)[valid].clamp_min(0.0)), ppp[valid])
        anchor_indices = data_dict.get('anchor_indices', None)
        if anchor_indices is not None:
            anchor_indices = anchor_indices.to(device=x_0.device, dtype=torch.bool)
        fix_anchor = (not model.anchor_free) and anchor_indices is not None
        anchor_flags = None if model.unified_training['hide_anchor_flags'] else anchor_indices
        role_ids = torch.ones((x_0.shape[0],), device=x_0.device, dtype=torch.long)
        q_mask = torch.ones((x_0.shape[0],), device=x_0.device, dtype=torch.bool)
        flow = model._flow_model_for_sampling()

        def run(x, t0, n):
            dt = t0 / n
            for step in range(n):
                t_val = t0 - step * dt
                ts = torch.full((x_0.shape[0],), t_val, device=x_0.device, dtype=x_0.dtype)
                pred = flow(x_all=x, timesteps_all=ts, cond_coord_all=cond, cond_normals_all=cond_normals,
                            local_features_all=local_features, scales_all=scales_all, role_ids=role_ids,
                            cu_seqlens_parts=cu_seqlens_parts, cu_seqlens_batch=cu_seqlens_batch, q_mask=q_mask,
                            max_seqlen_part=max_seqlen_part, max_seqlen_batch=max_seqlen_batch,
                            anchor_indices_all=anchor_flags, part_extents_all=part_extents_all)
                x = x - dt * model._velocity_for_sampling(pred)
                if fix_anchor:
                    x[anchor_indices] = x_0[anchor_indices]
            return x

        x1 = model._sample_prior_like(x_0)
        if fix_anchor:
            x1[anchor_indices] = x_0[anchor_indices]
        x0_hat = run(x1, 1.0, 1)
        n = int(model.inference_sampling_steps)
        if osi == 'restart':
            return run(x0_hat, 1.0, n)
        if osi.startswith('renoise'):
            t0 = float(osi[len('renoise'):])
            if not 0.0 < t0 <= 1.0:
                raise ValueError(f'renoise t는 (0, 1]: {osi}')
            x = t0 * model._sample_prior_like(x_0) + (1.0 - t0) * x0_hat
            if fix_anchor:
                x[anchor_indices] = x_0[anchor_indices]
            return run(x, t0, n)
        raise ValueError(f'osi는 none | restart | renoise{{t}}: {osi}')


# ----------------------------------------------------------------------------- 맞물림 거리 손실 (E026)

def contact_distance_term(output_dict, data_dict, band_mm=3.0, knn=4):
    """정답 교합에서 서로 가까운 상악·하악 토큰 쌍의 거리를, 모델이 함의하는 조립 추정 x0_hat에서도 지키게 하는 항.

    x0_hat = x_t - t·v_pred (원본 _yaw_forgiving_targets와 같은 정의). 쌍 = 상악 토큰마다 정답 좌표에서 가장 가까운
    하악 토큰 knn개 중 거리 < band_mm인 것. 거리만 보므로 강체 변환(용서된 yaw 포함)에 영향받지 않습니다.
    세트마다 오차(mm)² 평균에 (1 - t)를 곱하고(잡음이 큰 단계는 약하게), 쌍이 있는 세트끼리 평균합니다.
    반환: (항, 쌍이 있는 세트 비율, 가중 전 오차 RMS mm)
    """
    import torch
    v = output_dict['v_pred'].float()
    xt = output_dict['x_t'].float()
    x0 = output_dict['x_0'].float()
    if v.shape[0] != xt.shape[0]:
        raise RuntimeError('맞물림 거리 손실은 모든 토큰이 질의인 all_parts 학습에서만 씁니다')
    t_all = data_dict['unified_timesteps_all'].to(v.device).float().view(-1, 1)
    x0_hat = xt - t_all * v
    cu = data_dict['unified_cu_seqlens_parts'].tolist()
    s_mm = data_dict['unified_scales'].to(v.device).float() * 1000.0
    t_b = data_dict['unified_query_timesteps'].to(v.device).float().view(-1)
    n_b = len(s_mm)
    if len(cu) - 1 != 2 * n_b:
        raise RuntimeError(f'세트마다 두 조각이어야 합니다: 조각 {len(cu) - 1}, 세트 {n_b}')
    terms, sq_all = [], []
    for b in range(n_b):
        lo = slice(cu[2 * b], cu[2 * b + 1])
        up = slice(cu[2 * b + 1], cu[2 * b + 2])
        with torch.no_grad():
            d, idx = torch.cdist(x0[up], x0[lo]).topk(min(knn, cu[2 * b + 1] - cu[2 * b]), dim=1, largest=False)
            m = d * s_mm[b] < band_mm
        if not bool(m.any()):
            continue
        ui = torch.arange(d.shape[0], device=v.device).view(-1, 1).expand_as(d)[m]
        dp = (x0_hat[up][ui] - x0_hat[lo][idx[m]]).norm(dim=1)
        sq = ((dp - d[m]) * s_mm[b]) ** 2
        terms.append(sq.mean() * (1.0 - t_b[b]))
        sq_all.append(sq.detach().mean())
    if not terms:
        z = v.sum() * 0.0
        return z, 0.0, float('nan')
    return torch.stack(terms).mean(), len(terms) / n_b, float(torch.stack(sq_all).mean().sqrt())


def install_contact_loss(model, weight, band_mm=3.0, knn=4):
    """학습 손실에 weight × 맞물림 거리 항을 더합니다(원본 training_step과 같은 순서, 원본 파일은 그대로)."""
    import torch
    from moca.utils.logging import log_metrics_on_step

    def training_step(data_dict, batch_idx, dataloader_idx=0):
        output_dict = model.forward(data_dict)
        loss_dict = model.loss(output_dict)
        term, frac, rms = contact_distance_term(output_dict, data_dict, band_mm, knn)
        loss_dict['loss_contact_dist'] = term.detach()
        loss_dict['contact_pair_frac'] = torch.tensor(frac, device=term.device)
        if rms == rms:
            loss_dict['contact_dist_rms_mm'] = torch.tensor(rms, device=term.device)
        loss = loss_dict['loss'] + weight * term
        loss_dict['loss'] = loss
        if not torch.isfinite(loss):
            return loss * 0.0
        log_metrics_on_step(model, loss_dict, prefix='train')
        return loss

    model.training_step = training_step
    return model
