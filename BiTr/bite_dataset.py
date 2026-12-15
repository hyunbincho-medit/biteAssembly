"""우리 bite 데이터를 BiTr 입력 형식으로 바꾸는 데이터셋.

BiTr 데이터셋 약속 (upstream/ModelNet40/BBGraphDataset.py 참고)
  한 쌍 = dict(ref_points, src_points, ref_normals, src_normals: (N,3) float32,
               transform: (4,4) float32, src → ref 변환. ref = src @ R.T + t)
  BasePCGraph가 쌍 하나를 kNN 그래프 두 개(g_ref, g_src)로 바꿔 (g_ref, g_src, transform)으로 돌려줌.

우리 데이터
  bitedata.extract_points가 저장한 data/points/v1/{set}.npz에서
  ref = 하악, src = 상악. 턱마다 중심 빼기 + 독립 무작위 자세 + SCALE_MM으로 나누기 (bitedata.poses).
  train: 매번 새 자세(torch seed에서 이어지는 난수). val/test: 세트 이름 + pose_seed로 고정된 자세 (모든 모델에서 같은 입력).
"""
import os
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
UPSTREAM = os.path.join(HERE, 'upstream')
for p in (REPO_ROOT, UPSTREAM):
    if p not in sys.path:
        sys.path.insert(0, p)

from bitedata import N_STORED, POINTS_DIR, SCALE_MM, SPLIT_CSV  # noqa: E402
from bitedata.poses import pose_rng, sample_pair  # noqa: E402
from ModelNet40.BasePCGraphData import BasePCGraph  # noqa: E402  (upstream)

# train_bite.py가 실행 설정으로 덮어씁니다. BiTr의 train.py는 데이터셋에 정해진 인자만 넘기므로 나머지는 여기로 받습니다.
CONFIG = {
    'points_dir': POINTS_DIR,
    'split_csv': SPLIT_CSV,
    'cut_prob': 0.5,        # base 컷 버전을 쓸 확률 (증강)
    'rot_mode': 'so3',      # so3 | small | none
    'max_deg': 15.0,        # rot_mode=small일 때 최대 각도
    'trans_mm': 10.0,       # 턱마다 줄 무작위 이동 범위 (±mm, 중심을 뺀 뒤)
    'scale_mm': SCALE_MM,
    'pose_seed': 0,         # val/test 고정 자세 seed
    'eval_subset': 'val',   # train.py가 'test'로 요청하는 학습 중 평가에 쓸 분할
    'limit': 0,             # 분할마다 앞에서 몇 세트만 (시험용)
}


class BitePairDataset(torch.utils.data.Dataset):
    def __init__(self, subset, num_points=1024, return_normals=True, fixed_pose=None, cfg=None):
        cfg = dict(CONFIG, **(cfg or {}))
        self.cfg = cfg
        self.subset = subset
        self.num_points = num_points
        self.return_normals = return_normals
        self.fixed_pose = (subset != 'train') if fixed_pose is None else fixed_pose
        split = pd.read_csv(cfg['split_csv'], encoding='utf-8-sig')
        self.sets = split.loc[split['split'] == subset, 'set'].tolist()
        if cfg['limit']:
            self.sets = self.sets[:cfg['limit']]
        assert num_points <= N_STORED

    def __len__(self):
        return len(self.sets)

    def _train_rng(self, i):
        """학습용 난수. torch seed(train_bite --seed)에서 이어지도록 만들어 같은 seed면 같은 증강이 나옵니다.

        DataLoader worker 안에서는 torch.initial_seed()가 (epoch마다 바뀌는 base seed + worker 번호)이고,
        worker가 없을 때를 위해 호출 횟수도 섞습니다.
        """
        self._calls = getattr(self, '_calls', 0) + 1
        return np.random.default_rng([torch.initial_seed() % 2 ** 63, i, self._calls])

    def get_pair(self, i):
        """BiTr 형식 dict와 함께 평가용 정보(N_ref, N_src, set, ver, cut)를 돌려줍니다."""
        name = self.sets[i]
        c = self.cfg
        rng = pose_rng(name, c['pose_seed']) if self.fixed_pose else self._train_rng(i)
        z = np.load(os.path.join(c['points_dir'], name + '.npz'))
        pair = sample_pair(z, rng, self.num_points, cut_prob=c['cut_prob'], rot_mode=c['rot_mode'],
                           max_deg=c['max_deg'], trans_mm=c['trans_mm'], scale=c['scale_mm'])
        pair['set'] = name
        return pair

    def __getitem__(self, i):
        pair = self.get_pair(i)
        out = {k: pair[k] for k in ('ref_points', 'src_points', 'transform')}
        out['index'] = int(i)
        if self.return_normals:
            out['ref_normals'] = pair['ref_normals']
            out['src_normals'] = pair['src_normals']
        return out


class BiteGraph(BasePCGraph):
    """BiTr train.py의 GraphDataSet 자리에 들어가는 클래스. 그래프는 매번 즉석에서 만듭니다(on_the_fly='simple')."""

    def __init__(self, subset='train', num_points=1024, return_normals=True, k_neighbor=24, **kwargs):
        if subset == 'test':           # train.py의 학습 중 평가 → 검증 분할
            subset = CONFIG['eval_subset']
        self.bite = BitePairDataset(subset, num_points=num_points, return_normals=return_normals)
        param_str = f'bite_{subset}_{num_points}_{k_neighbor}'
        super().__init__(pc_dataset=self.bite, dataset_root=os.path.join(HERE, 'runs'),
                         dataset_name='bite', param_str=param_str, k_neighbor=k_neighbor)
