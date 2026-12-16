"""GARF 래퍼 공통: 경로, bitedata 쌍 → GARF 입력, 데이터셋, 모델 만들기, 예측.

원본(upstream/, GPL-3.0)은 고치지 않고 import만 합니다. 원본과 다르게 하는 점은 README의 '원본과 다르게 하는 점'에 모았습니다.

좌표 약속 (GARF)
- 부품 0 = 하악(ref, 기준 부품: 정답 자세로 고정), 부품 1 = 상악(움직일 부품).
- 입력: 부품마다 자기 중심을 빼고 최대 좌표(|x|의 최댓값)로 나눈 점. 그 scale도 모델 입력입니다(원본과 같음).
- 자세(7): 이동 3 + 사원수 4(스칼라 먼저, pytorch3d 약속). 조립 좌표 = R (p · scale) + t.
- 조립 좌표계 = '중심을 뺀 하악 입력 좌표'. 그래서 하악 자세는 항등(이동 0)이고, 상악 정답은 bitedata 정답 T_gt에서 바로 나옵니다.
    R_u = R_gt,  t_u = R_gt c_u + t_gt - c_l      (c_l, c_u: 입력 점의 중심, bitedata 입력 단위 mm/50)
- 예측 → bitedata 변환(상악 입력 → 하악 입력):  R = R_u,  t = t_u + c_l - R_u c_u
- 하악 입력 자체가 턱마다 무작위 SO(3) 회전이므로 조립 좌표계의 방향은 매번 다릅니다(정답이 입력에 드러나지 않음).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
UPSTREAM = os.path.join(HERE, 'upstream')
RUNS_DIR = os.path.join(HERE, 'runs')
WEIGHTS_DIR = os.path.join(RUNS_DIR, 'weights')
CONTACT_DIR = os.path.join(REPO_ROOT, 'data', 'garf', 'contact_v1')
for p in (HERE, REPO_ROOT, UPSTREAM):
    if p not in sys.path:
        sys.path.insert(0, p)

# 치과 데이터: 외부 기록 서비스(wandb)로 아무것도 보내지 않습니다.
os.environ['WANDB_MODE'] = 'disabled'

from bitedata import N_STORED, POINTS_DIR, SCALE_MM, SPLIT_CSV  # noqa: E402
from bitedata.poses import pose_rng, sample_pair  # noqa: E402

N_PARTS = 2                     # 하악, 상악 (원본은 max_parts 20으로 패딩. 부품 수는 모델 가중치와 무관)
GRAPH = np.array([[False, True], [True, False]])
DEFAULT_INPUT = {'points_dir': POINTS_DIR, 'split_csv': SPLIT_CSV, 'rot_mode': 'so3', 'max_deg': 15.0,
                 'trans_mm': 10.0, 'scale_mm': SCALE_MM, 'pose_seed': 0}


# ---------------------------------------------------------------- 쌍 → GARF 입력
def _quat_wxyz(R):
    from scipy.spatial.transform import Rotation
    q = Rotation.from_matrix(R).as_quat()[[3, 0, 1, 2]]
    return q if q[0] >= 0 else -q


def pair_to_sample(pair, with_gt=True, contact=None):
    """bitedata 쌍 하나 → GARF 샘플 dict (numpy).

    with_gt=False면 상악 정답 자리를 항등으로 채웁니다(예측용: 정답이 입력에 들어가지 않음. 기준 부품인 하악만 씀).
    contact: (하악 라벨, 상악 라벨) bool 배열 또는 None(0으로 채움). 1단계 사전학습의 '파단면' 자리.
    """
    xl = pair['ref_points'].astype(np.float64)
    xu = pair['src_points'].astype(np.float64)
    cl, cu = xl.mean(0), xu.mean(0)
    pl, pu = xl - cl, xu - cu
    sl, su = np.abs(pl).max(), np.abs(pu).max()
    quats = np.zeros((N_PARTS, 4))
    quats[:, 0] = 1.0
    trans = np.zeros((N_PARTS, 3))
    if with_gt:
        T = pair['transform'].astype(np.float64)
        R = T[:3, :3]
        quats[1] = _quat_wxyz(R)
        trans[1] = R @ cu + T[:3, 3] - cl
    if contact is None:
        seg = np.zeros(len(xl) + len(xu), np.int8)
    else:
        seg = np.concatenate([contact[0], contact[1]]).astype(np.int8)
    return {
        'pointclouds': np.concatenate([pl / sl, pu / su]).astype(np.float32),
        'pointclouds_normals': np.concatenate([pair['ref_normals'], pair['src_normals']]).astype(np.float32),
        'fracture_surface_gt': seg,
        'quaternions': quats.astype(np.float32),
        'translations': trans.astype(np.float32),
        'points_per_part': np.array([len(xl), len(xu)], np.int64),
        'scale': np.array([[sl], [su]], np.float32),
        'ref_part': np.array([True, False]),
        'graph': GRAPH.copy(),
        'num_parts': N_PARTS,
        'centers': np.stack([cl, cu]),          # float64, 예측을 bitedata 변환으로 되돌릴 때
    }


def pose_to_T(pose_u, c_l, c_u):
    """상악 예측 자세(7: 이동 3 + 사원수 wxyz) → bitedata 4x4 변환 (상악 입력 → 하악 입력, 입력 단위)."""
    from scipy.spatial.transform import Rotation
    t, q = np.asarray(pose_u[:3], np.float64), np.asarray(pose_u[3:], np.float64)
    R = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t + c_l - R @ c_u
    return T


def load_contact(name, pair, contact_mm, contact_dir=CONTACT_DIR):
    z = np.load(os.path.join(contact_dir, name + '.npz'))
    v = pair['ver']
    return (z[f'lower_{v}_d'][pair['ref_idx']] < contact_mm, z[f'upper_{v}_d'][pair['src_idx']] < contact_mm)


# ---------------------------------------------------------------- 데이터셋
class BiteGarfDataset:
    """bitedata 점(data/points/v1) → GARF 샘플. torch Dataset 규약(__len__, __getitem__)만 따릅니다.

    train: 매번 새 자세(torch seed에서 이어지는 난수, BiTr와 같은 방식). val/test: 세트 이름 + pose_seed로 고정된 자세.
    contact_mm > 0이면 1단계용 접촉 라벨(GARF/make_contact_labels.py의 거리 < contact_mm)을 넣습니다.
    """

    def __init__(self, subset, num_points=2500, cfg=None, cut_prob=0.5, contact_mm=0.0, fixed_pose=None, limit=0):
        self.cfg = dict(DEFAULT_INPUT, **(cfg or {}))
        self.subset = subset
        self.num_points = num_points
        self.cut_prob = cut_prob
        self.contact_mm = contact_mm
        self.fixed_pose = (subset != 'train') if fixed_pose is None else fixed_pose
        import pandas as pd
        split = pd.read_csv(self.cfg['split_csv'], encoding='utf-8-sig')
        self.sets = split.loc[split['split'] == subset, 'set'].tolist()
        if limit:
            self.sets = self.sets[:limit]
        assert num_points <= N_STORED

    def __len__(self):
        return len(self.sets)

    def _train_rng(self, i):
        import torch
        self._calls = getattr(self, '_calls', 0) + 1
        return np.random.default_rng([torch.initial_seed() % 2 ** 63, i, self._calls])

    def __getitem__(self, i):
        name = self.sets[i]
        c = self.cfg
        rng = pose_rng(name, c['pose_seed']) if self.fixed_pose else self._train_rng(i)
        z = np.load(os.path.join(c['points_dir'], name + '.npz'))
        pair = sample_pair(z, rng, self.num_points, cut_prob=self.cut_prob, rot_mode=c['rot_mode'],
                           max_deg=c['max_deg'], trans_mm=c['trans_mm'], scale=c['scale_mm'])
        contact = load_contact(name, pair, self.contact_mm) if self.contact_mm > 0 else None
        s = pair_to_sample(pair, with_gt=True, contact=contact)
        s['index'] = i
        s['name'] = name
        s['cut'] = pair['cut']
        return s


def collate(samples):
    import torch
    out = {}
    for k in samples[0]:
        v = [s[k] for s in samples]
        out[k] = v if isinstance(v[0], str) else torch.as_tensor(np.stack(v))
    return out


def to_device(batch, device):
    return {k: (v.to(device, non_blocking=True) if hasattr(v, 'to') else v) for k, v in batch.items()}


# ---------------------------------------------------------------- 모델
def compose_cfg(model, overrides=()):
    """upstream Hydra 설정(configs/)에서 model 부분만 만듭니다."""
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    if not OmegaConf.has_resolver('getIndex'):
        OmegaConf.register_new_resolver('getIndex', lambda lst, idx: lst[idx])     # upstream train.py와 같음
    with initialize_config_dir(config_dir=os.path.join(UPSTREAM, 'configs'), version_base='1.3'):
        cfg = compose(config_name='train', overrides=[f'model={model}', *overrides])
    return cfg.model


def _state_dict(path):
    import torch
    ck = torch.load(path, map_location='cpu', weights_only=False)
    return ck.get('state_dict', ck)


def _sub(sd, prefix):
    return {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}


def load_encoder_weights(frac_seg, path):
    """FracSeg(인코더 + 접촉 분할 head)에 가중치를 넣습니다. 1단계 체크포인트 또는 공개 GARF 전체 체크포인트(feature_extractor.*)."""
    sd = _state_dict(path)
    if any(k.startswith('feature_extractor.') for k in sd):
        sd = _sub(sd, 'feature_extractor.')
    res = frac_seg.load_state_dict(sd, strict=True)
    return res


def build_frac_seg(encoder='ptv3', init_ckpt=None):
    """1단계 모델 (upstream FracSeg 그대로)."""
    from hydra.utils import instantiate
    cfg = compose_cfg('frac_seg', [f'model/encoder={encoder}'])
    model = instantiate(cfg)
    if init_ckpt:
        load_encoder_weights(model, init_ckpt)
    return model, cfg


def build_denoiser(encoder='ptv3', feature_ckpt=None, init_ckpt=None, use_flash_attn=True, overrides=()):
    """2단계 모델 (upstream DenoiserFlowMatching + 인코더 eval 고정, bite_models.BiteDenoiserFlowMatching).

    feature_ckpt: 인코더 가중치 (1단계 best 또는 공개 GARF). init_ckpt: denoiser 시작 가중치 (공개 GARF 전체, 또는 우리 체크포인트).
    init_ckpt가 우리 2단계 체크포인트면 인코더까지 그 안의 값으로 덮습니다.
    """
    from hydra.utils import instantiate
    cfg = compose_cfg('denoiser_flow_matching', [
        f'model/encoder@model.feature_extractor.encoder={encoder}',
        'model._target_=bite_models.BiteDenoiserFlowMatching',
        f'model.denoiser.use_flash_attn={use_flash_attn}', *overrides])
    model = instantiate(cfg)
    if feature_ckpt:
        load_encoder_weights(model.feature_extractor, feature_ckpt)
    if init_ckpt:
        sd = _state_dict(init_ckpt)
        res = model.denoiser.load_state_dict(_sub(sd, 'denoiser.'), strict=True)
        if any(k.startswith('feature_extractor.') for k in sd) and not feature_ckpt:
            model.feature_extractor.load_state_dict(_sub(sd, 'feature_extractor.'), strict=True)
    model.freeze_encoder()
    return model, cfg


# ---------------------------------------------------------------- 예측
def random_quaternions(n, device, generator=None):
    """SO(3) 균일 무작위 회전 (정규분포 4차원 → 정규화), 스칼라 먼저."""
    import torch
    q = torch.randn(n, 4, device=device, generator=generator)
    q = q / q.norm(dim=-1, keepdim=True)
    return torch.where(q[:, :1] < 0, -q, q)


def sample_poses(model, batch, num_steps=20, one_step_init=False):
    """upstream DenoiserBase.test_step의 생성 루프와 같은 순서 (기준 부품은 매 step 정답 자세로 되돌림).

    다른 점: 상태를 float32로 유지(원본 test는 half), 잡음은 torch 난수(seed 고정 가능).
    반환: (valid_P, 7) 최종 자세.
    """
    import torch
    pv = batch['points_per_part'] != 0
    ref = batch['ref_part'][pv]
    scale = batch['scale'][pv]
    ref_pose = torch.cat([batch['translations'][pv], batch['quaternions'][pv]], -1).float()
    dev = ref_pose.device
    x = torch.randn(ref_pose.shape, device=dev)
    x[:, 3:] = random_quaternions(len(x), dev)
    x[ref] = ref_pose[ref]
    sched = model.val_noise_scheduler
    with torch.autocast('cuda', dtype=torch.float16):
        latent = model._extract_features(batch)

    def run(n):
        nonlocal x
        sched.set_timesteps(num_inference_steps=n)
        for t in sched.timesteps:
            ts = t.reshape(-1).repeat(len(x)).to(dev)
            with torch.autocast('cuda', dtype=torch.float16):
                pred = model.denoiser(x=x, timesteps=ts, latent=latent, part_valids=pv, scale=scale, ref_part=ref)['pred']
            x = sched.step(pred.float(), t, x).prev_sample
            x[ref] = ref_pose[ref]

    if one_step_init:
        run(1)
    run(num_steps)
    return x


def predict_pairs(model, pairs, n_samples=1, num_steps=20, one_step_init=False, device='cuda'):
    """bitedata 쌍 목록 → [n_samples][B] 예측 변환 (상악 입력 → 하악 입력). 정답 자세는 입력에 넣지 않습니다."""
    import torch
    samples = [pair_to_sample(p, with_gt=False) for p in pairs]
    batch = to_device(collate(samples), device)
    out = []
    with torch.no_grad():
        for _ in range(n_samples):
            x = sample_poses(model, batch, num_steps, one_step_init).double().cpu().numpy().reshape(len(pairs), N_PARTS, 7)
            out.append([pose_to_T(x[b, 1], s['centers'][0], s['centers'][1]) for b, s in enumerate(samples)])
    return out


def make_predict_batch(model, num_steps=20, one_step_init=False):
    """bitedata.monitor용 예측 함수 (sample 1개)."""
    def predict_batch(pairs):
        return predict_pairs(model, pairs, 1, num_steps, one_step_init)[0]
    return predict_batch
