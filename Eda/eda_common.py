"""Eda(등변 flow matching 조립)를 bite 데이터에 연결하는 공통 함수. upstream은 고치지 않고 import해서 씁니다.

원본: wzm2256/Eda (commit 1bcbebe, 라이선스 표기 없음 → 사내 연구용으로만 사용, 재배포·제품 포함 금지. T-013 STATUS 참조)

좌표 약속
- bitedata 쌍: ref = 하악, src = 상악. 입력 좌표 = 턱마다 독립 SO(3) 회전 + ±10mm 이동 후 SCALE_MM(50)으로 나눈 값.
- Eda 조각: 조각 0 = 하악, 조각 1 = 상악. upstream Match2와 같이 조각마다 자기 점 중심 m_j를 빼서 넣습니다.
- 정답 변환 A_j(4x4, 모델 단위 = mm / SCALE_MM): 중심 뺀 조각 j 좌표 → 조립 좌표(GT 교합 자세).
    A_j = S · inv(N_j) · Tr(m_j),  S = diag(1/s, 1/s, 1/s, 1)  (N_j: GT mm → 입력, bitedata.poses)
  그다음 upstream처럼 두 조각 이동의 평균을 뺍니다(조립 좌표 원점 = 두 턱 중심의 가운데).
- 예측 g_j(조각 → 조립)에서 bitedata 변환(src 입력 → ref 입력)으로:
    T = Tr(m_L) · inv(g_L) · g_U · Tr(-m_U)        (g = A이면 T = N_L · inv(N_U) = T_gt)

upstream과 다르게 하는 점
1. 데이터: Match2의 평면 자르기·jitter 대신 bitedata 증강(턱별 SO(3)·이동, base 컷 50%)을 씁니다.
2. 생성: 모델 forward만 fp16 autocast, 자세 상태와 SE(3) 연산은 float32로 유지합니다(upstream test는 전체 autocast).
3. 생성 초기 잡음 g0은 (seed, 세트 이름, 답 번호)로 정해지는 난수입니다. 배치 구성과 무관하게 같은 잡음이 나옵니다.
4. 공개 가중치는 DDP 'module.' 접두사를 떼고 strict=True로 적재합니다(upstream test는 strict=False).
"""
import os
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
UPSTREAM = os.path.join(HERE, 'upstream')
RUNS_DIR = os.path.join(HERE, 'runs')
WEIGHTS_DIR = os.path.join(RUNS_DIR, 'weights', 'LOG')
for p in (REPO_ROOT, UPSTREAM):
    if p not in sys.path:
        sys.path.insert(0, p)

import argparse  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from bitedata import POINTS_DIR, SCALE_MM, SPLIT_CSV  # noqa: E402
from bitedata.poses import pose_rng, sample_pair  # noqa: E402

from Dataset.base import Piece  # noqa: E402  (upstream)
from Dataset.functional import random_sample_rotation  # noqa: E402
from Utils import cpath, so3_utils  # noqa: E402
from model.module_util import get_graph_scale  # noqa: E402
from model.FastAssemblyNet import Eda  # noqa: E402
from torch_geometric.loader.dataloader import Collater  # noqa: E402

PUBLIC = ('Match2L', 'Match2Z', 'BB', 'kitti3', 'kitti4')
# a.txt 학습 명령의 noise_sigma (공개 파일에는 0.0으로 지워져 있음)
PUBLIC_TRAIN_SIGMA = {'Match2L': 0.11, 'Match2Z': 0.49, 'BB': 0.14, 'kitti3': 0.47, 'kitti4': 0.47}
DEFAULT_INPUT = {'points_dir': POINTS_DIR, 'split_csv': SPLIT_CSV, 'rot_mode': 'so3', 'max_deg': 15.0,
                 'trans_mm': 10.0, 'scale_mm': SCALE_MM, 'pose_seed': 0}
FOLLOW = ['x_cor', 'transform']


# ---------------------------------------------------------------- 설정과 모델
def build_args(**over):
    """upstream main.py와 같은 방식으로 config.yaml 기본값을 읽고 over로 덮어씁니다."""
    with open(os.path.join(UPSTREAM, 'config.yaml')) as f:
        cfg = yaml.safe_load(f)
    d = {}
    for k, v in cfg.items():
        if isinstance(v, str) and v.lower() in ('true', 'false'):
            v = v.lower() == 'true'
        elif isinstance(v, str) and ',' in v:
            v = [int(i) for i in v.split(',')]
        d[k] = v
    d.update(return_normals=1, pieces_num=2)
    d.update(over)
    a = argparse.Namespace(**d)
    a.input_channel = np.array([1 if a.return_normals else 0, 1])
    a.Max_len = (np.ones(a.n_scales + 1), np.ones(a.n_scales + 1))
    return a


def public_path(name):
    return os.path.join(WEIGHTS_DIR, name, 'last.pt')


def strip_module(sd):
    return {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}


def build_model(args, init=None):
    """init: None(무작위) | 공개 이름(Match2L 등) | 체크포인트 경로. 반환 (model, 출처 경로)."""
    model = Eda(args)
    if init in (None, 'none', 'scratch'):
        return model, None
    path = public_path(init) if init in PUBLIC else init
    ck = torch.load(path, map_location='cpu')
    sd = strip_module(ck['model_state_dict'] if 'model_state_dict' in ck else ck['model'])
    load_checked(model, sd)
    return model, path


# 공개 가중치에만 있고 v0.1 코드에는 없는 모듈. E001에서 LayerNorm 값이 초기값(1, 0) 그대로임을 확인 → 학습 forward에 쓰이지 않음.
UNUSED_PREFIXES = ('index_emb.', 'up_blocks.')


def load_checked(model, sd):
    """빠진 키·형상 불일치는 오류. 남는 키는 UNUSED_PREFIXES만 허용합니다. 반환 남은 키 수."""
    cur = model.state_dict()
    missing = [k for k in cur if k not in sd]
    bad = [k for k in cur if k in sd and sd[k].shape != cur[k].shape]
    extra = [k for k in sd if k not in cur]
    other = [k for k in extra if not k.startswith(UNUSED_PREFIXES)]
    if missing or bad or other:
        raise RuntimeError(f'가중치 불일치: 빠짐 {missing[:5]}, 형상 {bad[:5]}, 예상 밖 키 {other[:5]}')
    model.load_state_dict({k: sd[k] for k in cur}, strict=True)
    return len(extra)


# ---------------------------------------------------------------- 쌍 → Eda 조각
def piece_transforms(pair, scale=SCALE_MM):
    """GT 변환 A(2,4,4, float64)과 입력 중심 m(2,3)을 돌려줍니다."""
    S = np.diag([1.0 / scale] * 3 + [1.0])
    A, m = [], []
    for pts, N in ((pair['ref_points'], pair['N_ref']), (pair['src_points'], pair['N_src'])):
        mj = np.asarray(pts, np.float64).mean(0)
        Tm = np.eye(4)
        Tm[:3, 3] = mj
        Aj = S @ np.linalg.inv(N) @ Tm
        U, _, Vt = np.linalg.svd(Aj[:3, :3])          # 수치 오차만 정리 (원래 직교)
        Aj[:3, :3] = U @ Vt
        A.append(Aj)
        m.append(mj)
    A = np.stack(A)
    A[:, :3, 3] -= A[:, :3, 3].mean(0, keepdims=True)
    return A, np.stack(m)


def to_bite_T(g, m):
    """조각 예측 g(2,4,4) → bitedata 변환(src 입력 → ref 입력, 4x4 float64)."""
    g = np.asarray(g, np.float64)
    gL, gU = g[0], g[1]
    TL, TU = np.eye(4), np.eye(4)
    TL[:3, 3], TU[:3, 3] = m[0], -m[1]
    return TL @ np.linalg.inv(gL) @ gU @ TU


def pair_to_piece(pair, L, index=0, scale=SCALE_MM):
    """bitedata 쌍 → upstream Piece (Match2 MaDataset.__getitem__과 같은 필드). 반환 (Piece, m)."""
    A, m = piece_transforms(pair, scale)
    pcs = [np.asarray(pair['ref_points'], np.float32) - m[0].astype(np.float32),
           np.asarray(pair['src_points'], np.float32) - m[1].astype(np.float32)]
    nrm = np.concatenate([pair['ref_normals'], pair['src_normals']], 0).astype(np.float32)
    x = np.concatenate(pcs, 0)
    piece = np.concatenate([np.full(len(p), j, np.int64) for j, p in enumerate(pcs)])
    feat = torch.zeros((len(x), 1, L, 2 * L + 1))
    feat[:, 0:1, 0:1, L - 1:L + 2] = torch.from_numpy(nrm).reshape(-1, 1, 1, 3)
    PC = Piece(x_cor=torch.from_numpy(x), piece_index=torch.from_numpy(piece),
               transform=torch.from_numpy(A.astype(np.float32)), label=torch.tensor(0), index=torch.tensor(int(index)),
               x_f=feat, x_f_0=torch.ones(len(x), 1), piece_num=torch.tensor(2))
    return PC, m


def corrupt_piece(PC, args, t_sampler, seed):
    """학습 샘플: upstream MaDataset.__getitem__의 train 분기와 같은 절차 (시간, 잡음 g0, matching 회전 보정, 측지선 보간)."""
    time = t_sampler.get_t(batch_size=1, training=True)
    g0 = so3_utils.random_SE3(piece_num=2, zero_mean=args.center_noise, sigma=args.noise_sigma, seed=seed)
    g1 = PC.transform
    global_r = cpath.get_global_r(g0=g0, g1=g1, distance_weight=args.distance_weight, seed_noise=None,
                                  r_type=args.r_type, batch_index=torch.zeros(2, dtype=torch.long))
    g_t, gt_deg2, gt_deg1 = so3_utils.corrupt(g0, global_r @ g1, time, path_type=args.path_type)
    PC_t = so3_utils.SE3_action(g_t, PC)
    PC_t.gt_deg2, PC_t.gt_deg1, PC_t.time = gt_deg2, gt_deg1, time
    graphs, bi = get_graph_scale(PC_t, n_scales=args.n_scales, pool_ratio=args.pool_ratio, knn=args.knn,
                                 L=args.L, only_distance=False)
    return PC_t, graphs, bi


def eval_graphs(PC, args):
    return get_graph_scale(PC, n_scales=args.n_scales, pool_ratio=args.pool_ratio, knn=args.knn,
                           L=args.L, only_distance=True)


# ---------------------------------------------------------------- 데이터셋
class BiteEdaDataset(torch.utils.data.Dataset):
    """train: 매번 새 자세(torch seed에서 이어지는 난수, BiTr·GARF와 같은 방식) + flow matching 잡음.
    val/test(fixed_pose): 세트 이름 + pose_seed로 고정된 자세, 잡음 없이 (Piece, graphs, bi_graphs, m)."""

    def __init__(self, subset, args, num_points=5000, cfg=None, cut_prob=0.5, fixed_pose=None, limit=0, sets=None):
        self.cfg = dict(DEFAULT_INPUT, **(cfg or {}))
        self.args = args
        self.subset = subset
        self.num_points = num_points
        self.cut_prob = cut_prob
        self.fixed_pose = (subset != 'train') if fixed_pose is None else fixed_pose
        if sets is None:
            split = pd.read_csv(self.cfg['split_csv'], encoding='utf-8-sig')
            sets = split.loc[split['split'] == subset, 'set'].tolist()
        self.sets = sets[:limit] if limit else list(sets)
        self.t_sampler = cpath.t_Sampler(args)

    def __len__(self):
        return len(self.sets)

    def _train_rng(self, i):
        self._calls = getattr(self, '_calls', 0) + 1
        return np.random.default_rng([torch.initial_seed() % 2 ** 63, i, self._calls])

    def get_pair(self, i):
        name, c = self.sets[i], self.cfg
        rng = pose_rng(name, c['pose_seed']) if self.fixed_pose else self._train_rng(i)
        z = np.load(os.path.join(c['points_dir'], name + '.npz'))
        pair = sample_pair(z, rng, self.num_points, cut_prob=self.cut_prob, rot_mode=c['rot_mode'],
                           max_deg=c['max_deg'], trans_mm=c['trans_mm'], scale=c['scale_mm'])
        pair['set'] = name
        return pair, rng

    def __getitem__(self, i):
        pair, rng = self.get_pair(i)
        PC, m = pair_to_piece(pair, self.args.L, index=i, scale=self.cfg['scale_mm'])
        if self.fixed_pose:
            g, b = eval_graphs(PC, self.args)
            return PC, g, b
        return corrupt_piece(PC, self.args, self.t_sampler, seed=int(rng.integers(2 ** 31)))


def make_collate():
    return Collater(None, follow_batch=FOLLOW)


def to_device(batch, device):
    PC, g, b = batch
    return PC.to(device), [x.to(device) for x in g], [x.to(device) for x in b]


# ---------------------------------------------------------------- 생성 (추론)
class AmpModel(torch.nn.Module):
    """forward만 fp16 autocast, 출력은 float32 (자세 적분은 float32)."""

    def __init__(self, model, use_amp=True):
        super().__init__()
        self.model, self.use_amp = model, use_amp

    def forward(self, *a, **k):
        with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=self.use_amp):
            d1, d2 = self.model(*a, **k)
        return d1.float(), d2.float()


def init_noise(names, seed, k, sigma, center=True):
    """세트마다 (seed, 이름, 답 번호)로 정해지는 g0 (2조각). upstream random_SE3와 같은 분포."""
    gs = []
    for name in names:
        rs = np.random.RandomState(zlib.crc32(f'{seed}|{name}|{k}'.encode()) % (2 ** 32))
        r0 = random_sample_rotation(batch=2, rotation_deg=180., rng=rs)
        t0 = rs.randn(2, 3) * sigma
        if center:
            t0 = t0 - t0.mean(0, keepdims=True)
        g = np.tile(np.eye(4), (2, 1, 1))
        g[:, :3, :3], g[:, :3, 3] = r0, t0
        gs.append(g)
    return torch.tensor(np.concatenate(gs), dtype=torch.float32)


@torch.no_grad()
def generate(model, PC, graphs, bi, names, args, steps=10, order=1, sigma=0.0, seed=0, k=0, use_amp=True, g0=None):
    """upstream test_epoch의 적분 루프. 반환 g (B*2,4,4) float32, 조각 순서 = 배치 × (하악, 상악).
    g0를 주면 그 초기 자세에서 시작합니다(등변성 점검용)."""
    net = AmpModel(model, use_amp)
    dev = PC.x_cor.device
    g_t = (init_noise(names, seed, k, sigma, args.center_noise) if g0 is None else g0.float()).to(dev)
    bs = len(names)
    tol = 1e-5 if use_amp else 1e-7
    t_sampler = cpath.t_Sampler(argparse.Namespace(**dict(vars(args), test_step=steps)))
    for i in range(steps):
        t, h = t_sampler.get_t(training=False, step=i)
        t = t.repeat(bs).to(dev)
        g_t = cpath.Step(t, g_t, h, net, PC, order=order, alpha=args.sample_alpha, path_type=args.test_path_type,
                         path_coe=args.path_coe, graph_list=graphs, bi_graph_list=bi, tol=tol)
    return g_t


def predict_pairs(model, pairs, args, steps=10, order=1, sigma=0.0, seed=0, n_samples=1, device='cuda',
                  use_amp=True, g0=None):
    """bitedata 쌍 목록 → [K][B] 예측 변환(src 입력 → ref 입력)."""
    col = make_collate()
    items, ms = [], []
    for i, p in enumerate(pairs):
        PC, m = pair_to_piece(p, args.L, index=i)
        g, b = eval_graphs(PC, args)
        items.append((PC, g, b))
        ms.append(m)
    PC, g, b = to_device(col(items), device)
    names = [p.get('set', str(i)) for i, p in enumerate(pairs)]
    out = []
    for k in range(n_samples):
        G = generate(model, PC, g, b, names, args, steps, order, sigma, seed, k, use_amp, g0).double().cpu().numpy()
        out.append([to_bite_T(G[2 * i:2 * i + 2], ms[i]) for i in range(len(pairs))])
    return out


def make_predict_batch(model, args, steps=10, order=1, sigma=0.0, seed=0):
    def predict_batch(pairs):
        return predict_pairs(model, pairs, args, steps, order, sigma, seed)[0]
    return predict_batch
