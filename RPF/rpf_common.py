"""RPF 래퍼 공통: 경로, 우리 데이터셋, 모델 만들기, bitedata 쌍 → RPF 입력, 예측.

원본(upstream/)은 고치지 않습니다. 원본과 다르게 하는 점은 두 가지이고 모두 이 파일에 있습니다.
1. 정규화 크기(scale): 원본은 '조립된 정답 점군'의 최대 좌표로 정합니다. 실제 사용할 때는 정답을 모르므로
   두 턱 각각(자기 중심 기준)의 최대 반지름 중 큰 값으로 정합니다. 학습과 추론에 같은 정의를 씁니다.
2. 점 고르기: 원본은 faces가 없는 점군에서 중복을 허용해 뽑습니다. 중복 없이 뽑습니다.

좌표 약속 (RPF)
- 부품 0 = 하악(ref, anchor), 부품 1 = 상악(src). anchor-free 모드: 하악도 중심만 빼고 방향은 입력 그대로.
- 모델은 입력 점마다 '조립된 위치'를 생성하고, 부품마다 Procrustes로 입력 → 조립 변환을 구합니다.
- bitedata 예측 변환 = (하악 변환)^-1 · (상악 변환), 다시 bitedata 입력 단위(mm/50)로 되돌림.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
UPSTREAM = os.path.join(HERE, 'upstream')
RUNS_DIR = os.path.join(HERE, 'runs')
H5_PATH = os.path.join(REPO_ROOT, 'data', 'rpf', 'bite.hdf5')
PRETRAINED = os.path.join(RUNS_DIR, 'weights', 'RPF_base_full_anchorfree_ep2000.ckpt')
PRETRAINED_ENC = os.path.join(RUNS_DIR, 'weights', 'RPF_base_pretrain_ep600.ckpt')   # 공개 1단계(겹침 예측) 인코더
CONTACT_DIR = os.path.join(REPO_ROOT, 'data', 'garf', 'contact_v1')   # GARF/make_contact_labels.py (점별 상대 턱 거리 mm)
for p in (HERE, REPO_ROOT, UPSTREAM):
    if p not in sys.path:
        sys.path.insert(0, p)

# 치과 데이터: 외부 기록 서비스(wandb)로 아무것도 보내지 않습니다.
os.environ['WANDB_MODE'] = 'disabled'

MAX_PARTS = 64      # 원본 기본값 (부품 배열 패딩 크기). 공개 가중치와 같게 둡니다.


def part_scale(parts):
    """턱마다 자기 중심에서 가장 먼 점까지의 거리 중 큰 값 (회전과 무관, 정답 불필요)."""
    return float(max(np.linalg.norm(p - p.mean(0), axis=1).max() for p in parts))


def make_dataset_class():
    """upstream PointCloudDataset을 상속한 학습용 데이터셋 (upstream import가 무거워 함수 안에서 만듭니다)."""
    from rectified_point_flow.data.dataset import PointCloudDataset
    from rectified_point_flow.data.transform import center_pcd, pad_data, rotate_pcd

    class BiteH5Dataset(PointCloudDataset):
        """contact_dir를 주면 점마다 정답 교합에서 상대 턱까지 거리(contact_dist, mm)와 라벨(contact_label, < contact_mm)을 붙입니다.
        fixed_seed를 주면 세트마다 난수를 고정하고 train처럼 전역 회전도 넣습니다(1단계 검증용: 매번 같은 자세)."""
        def __init__(self, split, data_path=H5_PATH, num_points_to_sample=5000, random_scale_range=None,
                     limit_sets=0, contact_dir=None, contact_mm=2.0, fixed_seed=None):
            self.contact_dir, self.contact_mm, self.fixed_seed = contact_dir, contact_mm, fixed_seed
            super().__init__(split=split, data_path=data_path, dataset_name='bite', anchor_free=True,
                             num_points_to_sample=num_points_to_sample, max_parts=MAX_PARTS,
                             random_scale_range=random_scale_range, multi_anchor=False)
            if limit_sets:
                self.fragments = self.fragments[:limit_sets * 2]     # 세트마다 full·cut 두 조각
            # 목록을 만들 때 연 HDF5는 닫아 둡니다. DataLoader worker마다 따로 엽니다(fork 후 공유 금지).
            if self._h5_file is not None:
                self._h5_file.close()
                self._h5_file = None

        def __getitem__(self, index):
            if self.fixed_seed is not None:
                np.random.seed(self.fixed_seed + index)
            return super().__getitem__(index)

        def _load_from_h5(self, name, index):
            data = super()._load_from_h5(name, index)
            data['sample_idx'] = self._sample_idx          # 저장된 8,192점 중 고른 점 번호 (부품별)
            return data

        def _sample_points(self, meshes):
            pcs, pns, self._sample_idx = [], [], []
            cnt = self.num_points_to_sample // len(meshes)
            for m in meshes:
                idx = np.random.choice(len(m.vertices), cnt, replace=False)
                pcs.append(np.asarray(m.vertices[idx]))
                pns.append(np.asarray(m.vertex_normals[idx]))
                self._sample_idx.append(idx)
            return pcs, pns, 0.05

        def _contact_dist(self, data):
            _, s, ver = data['name'].split('/')                 # bite/<세트>/<full|cut>
            z = np.load(os.path.join(self.contact_dir, s + '.npz'))
            return np.concatenate([z[f'{jaw}_{ver}_d'][idx].astype(np.float32)
                                   for jaw, idx in zip(('lower', 'upper'), data['sample_idx'])])

        def _transform(self, data):
            """upstream _transform(anchor-free)과 같고, scale만 part_scale로 정합니다."""
            pcs_gt, pns_gt, n_parts = data['pointclouds_gt'], data['pointclouds_normals_gt'], data['num_parts']
            counts = np.array([len(pc) for pc in pcs_gt])
            offsets = np.concatenate([[0], np.cumsum(counts)])
            scale = part_scale(pcs_gt)
            if self.random_scale_range is not None:
                scale *= np.random.uniform(*self.random_scale_range)
            pts_gt = np.concatenate(pcs_gt)
            normals_gt = np.concatenate(pns_gt)
            pts_gt, _ = center_pcd(pts_gt)
            pts_gt = pts_gt / scale
            if self.split == 'train' or self.fixed_seed is not None:
                pts_gt, normals_gt, init_rot = rotate_pcd(pts_gt, normals_gt)
            else:
                init_rot = np.eye(3)
            anchor = np.zeros(self.max_parts, bool)
            anchor[0] = True                                # 하악
            pts, normals = pts_gt.copy(), normals_gt.copy()
            dist = self._contact_dist(data) if self.contact_dir else None
            rots, trans = [], []
            for i in range(n_parts):
                st, ed = offsets[i], offsets[i + 1]
                part, t = center_pcd(pts_gt[st:ed])
                if i == 0:
                    rot, norms = np.eye(3), normals_gt[st:ed]
                else:
                    part, norms, rot = rotate_pcd(part, normals_gt[st:ed])
                order = np.random.permutation(len(part))
                pts[st:ed], normals[st:ed] = part[order], norms[order]
                pts_gt[st:ed], normals_gt[st:ed] = pts_gt[st:ed][order], normals_gt[st:ed][order]
                if dist is not None:
                    dist[st:ed] = dist[st:ed][order]
                rots.append(rot)
                trans.append(t)
            anchor_mask = np.zeros(self.num_points_to_sample, bool)
            anchor_mask[offsets[0]:offsets[1]] = True
            out = {
                'index': data['index'], 'name': data['name'], 'overlap_threshold': data['overlap_threshold'],
                'dataset_name': self.dataset_name, 'num_parts': n_parts,
                'pointclouds': pts.astype(np.float32), 'pointclouds_gt': pts_gt.astype(np.float32),
                'pointclouds_normals': normals.astype(np.float32),
                'pointclouds_normals_gt': normals_gt.astype(np.float32),
                'rotations': pad_data(np.stack(rots), self.max_parts).astype(np.float32),
                'translations': pad_data(np.stack(trans), self.max_parts).astype(np.float32),
                'points_per_part': pad_data(counts, self.max_parts).astype(np.int64),
                'scales': np.array(scale, dtype=np.float32),
                'anchor_parts': anchor, 'anchor_indices': anchor_mask,
                'init_rotation': init_rot.astype(np.float32),
            }
            if dist is not None:
                out['contact_dist'] = dist
                out['contact_label'] = (dist < self.contact_mm).astype(np.float32)
            return out

    return BiteH5Dataset


def worker_init_fn(_):
    import h5py
    import torch
    ds = torch.utils.data.get_worker_info().dataset
    ds._h5_file = h5py.File(ds.data_path, 'r', libver='latest', swmr=True)


def build_model(ckpt=PRETRAINED):
    """upstream 설정(RPF_base_main: PTv3 인코더 + DiT)으로 모델을 만들고 체크포인트(Lightning 형식)를 읽습니다."""
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    from rectified_point_flow.utils.checkpoint import load_checkpoint_for_module
    with initialize_config_dir(config_dir=os.path.join(UPSTREAM, 'config'), version_base='1.3'):
        # 겹침 예측 head는 인코더 사전학습에만 쓰고 공개 전체 가중치에도 없어서 만들지 않습니다.
        cfg = compose(config_name='RPF_base_main', overrides=[f'data_root={os.path.dirname(H5_PATH)}',
                                                               '+model.feature_extractor.build_overlap_head=false'])
    model = instantiate(cfg.model)
    if ckpt:
        res = load_checkpoint_for_module(model, ckpt)
        if res.missing_keys or res.unexpected_keys:
            raise RuntimeError(f'체크포인트 키 불일치: missing {res.missing_keys[:5]}, unexpected {res.unexpected_keys[:5]}')
    return model, cfg


def build_encoder(ckpt=PRETRAINED_ENC):
    """1단계 모델: upstream 설정(RPF_base_pretrain) 그대로의 PTv3 인코더 + 겹침 예측 head.
    정답 라벨만 바꿉니다. 원본은 조립 점군에서 다른 부품까지 거리 ≤ overlap_threshold(정규화 단위)로 그때그때 계산하고,
    여기서는 데이터셋이 붙인 contact_label(정답 교합에서 상대 턱 full 점까지 < contact_mm, mm 단위)을 씁니다."""
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    from rectified_point_flow.utils.checkpoint import load_checkpoint_for_module
    with initialize_config_dir(config_dir=os.path.join(UPSTREAM, 'config'), version_base='1.3'):
        cfg = compose(config_name='RPF_base_pretrain', overrides=[f'data_root={os.path.dirname(H5_PATH)}'])
    model = instantiate(cfg.model)
    # upstream forward가 부르는 라벨 계산을 바꿔 끼움 (출력 순서 = batch의 (B, N) 점 순서, 원본 계산과 같음)
    model._compute_overlap_points = lambda batch, point_data: batch['contact_label'].reshape(-1).long()
    if ckpt:
        res = load_checkpoint_for_module(model, ckpt)
        if res.missing_keys or res.unexpected_keys:
            raise RuntimeError(f'체크포인트 키 불일치: missing {res.missing_keys[:5]}, unexpected {res.unexpected_keys[:5]}')
    return model, cfg


def load_stage1_encoder(model, ckpt):
    """1단계 체크포인트(Lightning)의 인코더 가중치를 2단계 모델(model.feature_extractor)에 넣습니다. 겹침 head는 버립니다."""
    import torch
    sd = torch.load(ckpt, map_location='cpu', weights_only=False)['state_dict']
    enc = {k: v for k, v in sd.items() if k.startswith('encoder.')}
    target = model.feature_extractor.state_dict()
    if set(enc) != set(target):
        raise RuntimeError(f'1단계 인코더 키 불일치: 빠짐 {sorted(set(target) - set(enc))[:5]}, 남음 {sorted(set(enc) - set(target))[:5]}')
    model.feature_extractor.load_state_dict(enc, strict=True)
    return len(enc)


def pairs_to_batch(pairs, device='cuda'):
    """bitedata 쌍 목록 → RPF 입력 dict와 되돌림 정보(턱별 중심, scale)."""
    import torch
    B = len(pairs)
    n_l, n_u = len(pairs[0]['ref_points']), len(pairs[0]['src_points'])
    N = n_l + n_u
    pts = np.zeros((B, N, 3), np.float32)
    nrm = np.zeros((B, N, 3), np.float32)
    c_l, c_u, sc = np.zeros((B, 3)), np.zeros((B, 3)), np.zeros(B)
    for b, p in enumerate(pairs):
        lo, up = p['ref_points'].astype(np.float64), p['src_points'].astype(np.float64)
        c_l[b], c_u[b] = lo.mean(0), up.mean(0)
        sc[b] = part_scale([lo, up])
        pts[b] = np.concatenate([lo - c_l[b], up - c_u[b]]) / sc[b]
        nrm[b] = np.concatenate([p['ref_normals'], p['src_normals']])
    ppp = np.zeros((B, MAX_PARTS), np.int64)
    ppp[:, 0], ppp[:, 1] = n_l, n_u
    anchor_parts = np.zeros((B, MAX_PARTS), bool)
    anchor_parts[:, 0] = True
    anchor_idx = np.zeros((B, N), bool)
    anchor_idx[:, :n_l] = True
    t = lambda a: torch.from_numpy(a).to(device)
    batch = {
        'pointclouds': t(pts), 'pointclouds_normals': t(nrm),
        'pointclouds_gt': torch.zeros(B, N, 3, device=device),     # anchor-free 추론에서는 모양만 씀 (정답 아님)
        'points_per_part': t(ppp), 'scales': t(sc.astype(np.float32)),
        'anchor_parts': t(anchor_parts), 'anchor_indices': t(anchor_idx),
    }
    return batch, {'c_l': c_l, 'c_u': c_u, 'scale': sc}


def assembled_to_T(batch, info, assembled):
    """조립 좌표 점군(B,N,3) → bitedata 예측 변환 목록 (4x4, 상악 입력 → 하악 입력, 입력 단위)."""
    import torch
    from rectified_point_flow.procrustes import fit_transformations
    R, t = fit_transformations(batch['pointclouds'], assembled.float(), batch['points_per_part'])
    R, t = R[:, :2].double().cpu().numpy(), t[:, :2].double().cpu().numpy()
    Ts = []
    for b in range(len(R)):
        T_l, T_u = np.eye(4), np.eye(4)
        T_l[:3, :3], T_l[:3, 3] = R[b, 0], t[b, 0]
        T_u[:3, :3], T_u[:3, 3] = R[b, 1], t[b, 1]
        rel = np.linalg.inv(T_l) @ T_u                   # 상악(중심·scale 정규화) → 하악(정규화)
        s, cl, cu = info['scale'][b], info['c_l'][b], info['c_u'][b]
        T = np.eye(4)
        T[:3, :3] = rel[:3, :3]
        T[:3, 3] = s * rel[:3, 3] + cl - rel[:3, :3] @ cu
        Ts.append(T)
    return Ts


def predict_pairs(model, pairs, n_samples=1):
    """쌍 목록 → [n_samples][B] 예측 변환. 생성 모델이라 sample마다 다른 잡음에서 시작합니다."""
    import torch
    batch, info = pairs_to_batch(pairs)
    out = []
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
        latent = model._encode(batch)
        for _ in range(n_samples):
            out.append(assembled_to_T(batch, info, model.sample_rectified_flow(batch, latent)))
    return out


def make_predict_batch(model):
    """bitedata.monitor용 예측 함수 (sample 1개)."""
    def predict_batch(pairs):
        return predict_pairs(model, pairs, 1)[0]
    return predict_batch
