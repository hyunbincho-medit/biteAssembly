"""RPF 1단계(교합 접촉면 사전학습) 검증 (학습 전에 한 번, GPU 필요).

  python RPF/check_contact.py

1. 데이터셋 라벨: contact_dist가 점 순서를 섞은 뒤에도 같은 점을 가리키는지.
   조립 점군(pointclouds_gt)에서 직접 잰 상대 턱 거리와 비교합니다. 상대 턱을 2,500점만 쓰므로 조금 크게 나오지만,
   점 순서가 어긋나면 일치율이 크게 떨어집니다. 검증 세트는 두 번 읽어도 같은지도 봅니다.
2. 모델: 공개 1단계 가중치가 빠짐없이 들어가는지, 모델 안의 라벨이 원본 방식(조립 점군 거리 ≤ 기준)으로 잰 라벨과 맞는지
   (모델 출력 순서와 라벨 순서가 같은지), 공개 가중치 그대로의 F1.
3. 1단계 → 2단계: 1단계 체크포인트의 인코더가 2단계 모델에 그대로 들어가는지.
"""
import os
import tempfile

from rpf_common import CONTACT_DIR, H5_PATH, PRETRAINED, PRETRAINED_ENC, build_encoder, build_model, load_stage1_encoder, \
    make_dataset_class

import numpy as np
import torch
from scipy.spatial import cKDTree
from bitedata import SCALE_MM


def check_dataset(n=8):
    DS = make_dataset_class()
    kw = dict(num_points_to_sample=5000, contact_dir=CONTACT_DIR, contact_mm=2.0, limit_sets=n)
    for split, extra in (('train', dict(random_scale_range=(0.75, 1.25))), ('val', dict(fixed_seed=1_000_000))):
        ds = DS(split, H5_PATH, **kw, **extra)
        agree, frac = [], []
        for i in range(len(ds)):
            d = ds[i]
            k = int(d['points_per_part'][0])
            g = d['pointclouds_gt'].astype(np.float64) * float(d['scales']) * SCALE_MM     # 조립 좌표, mm
            meas = np.concatenate([cKDTree(g[k:]).query(g[:k])[0], cKDTree(g[:k]).query(g[k:])[0]])
            assert (d['contact_label'] == (d['contact_dist'] < 2.0)).all()
            agree.append(((meas < 2.0) == (d['contact_dist'] < 2.0)).mean())
            frac.append(d['contact_label'].mean())
            # 저장된 거리(상대 턱 full 8,192점)는 2,500점으로 잰 거리보다 대체로 작거나 같음
            assert np.median(meas - d['contact_dist']) > -0.05, np.median(meas - d['contact_dist'])
        print(f'  {split}: 조각 {len(ds)}개, 라벨 1 비율 {np.mean(frac) * 100:.1f}%, '
              f'직접 잰 라벨과 일치 {np.mean(agree) * 100:.1f}% (최소 {np.min(agree) * 100:.1f}%)')
        assert np.min(agree) > 0.9
        if split == 'val':
            a, b = ds[3], ds[3]
            assert np.array_equal(a['pointclouds'], b['pointclouds']) and np.array_equal(a['contact_label'], b['contact_label'])
            print('  val: 같은 조각을 두 번 읽으면 같은 점·자세·라벨')
    print('1. 데이터셋 라벨 OK')


def check_model(n=16):
    from rectified_point_flow.encoder.point_cloud_encoder import PointCloudEncoder
    model, _ = build_encoder(PRETRAINED_ENC)
    model = model.cuda().eval()
    DS = make_dataset_class()
    ds = DS('val', H5_PATH, num_points_to_sample=5000, contact_dir=CONTACT_DIR, contact_mm=2.0, limit_sets=n // 2,
            fixed_seed=1_000_000)
    batch = torch.utils.data.default_collate([ds[i] for i in range(len(ds))])
    batch = {k: v.cuda() if torch.is_tensor(v) else v for k, v in batch.items()}
    # 원본 방식 라벨: 조립 점군에서 다른 부품까지 거리 ≤ 기준. 기준 2mm를 정규화 단위로 바꿔 넣음
    batch['overlap_threshold'] = (2.0 / (batch['scales'] * SCALE_MM)).float()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
        out = model(batch)
        ref = PointCloudEncoder._compute_overlap_points(model, batch, out['point'])
        loss, m = model.loss(out, batch)
    ours = out['overlap_mask']
    assert ours.shape == out['overlap_logits'].shape == (len(ds) * 5000,)
    agree = (ours == ref).float().mean().item()
    print(f'  공개 1단계 가중치 적재 OK. 모델 라벨 vs 원본 방식 라벨 일치 {agree * 100:.1f}%')
    assert agree > 0.9
    print(f'  공개 가중치 그대로: BCE {loss.item():.4f}, F1 {m["f1"].item():.3f}, 정밀도 {m["precision"].item():.3f}, '
          f'재현율 {m["recall"].item():.3f}, 라벨 1 비율 {ours.float().mean().item() * 100:.1f}%')
    print('2. 모델 OK')
    return model


def check_transfer(enc_model):
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, 'stage1.ckpt')
        torch.save({'state_dict': {k: v.cpu() for k, v in enc_model.state_dict().items()}}, p)
        full, _ = build_model(PRETRAINED)
        n = load_stage1_encoder(full, p)
    src = enc_model.state_dict()
    for k, v in full.feature_extractor.state_dict().items():
        assert torch.equal(v.cpu(), src[k].cpu()), k
    print(f'3. 1단계 → 2단계 인코더 옮김 OK ({n}개 텐서, 겹침 head 제외)')


if __name__ == '__main__':
    check_dataset()
    m = check_model()
    check_transfer(m)
