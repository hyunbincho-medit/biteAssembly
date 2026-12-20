"""T-014-E005 점검: 단일 교합 쌍에서 같은 물체(소속) 분류 손실이 학습에 영향을 주는지.

원본 _compute_structural_targets_numpy는 한 샘플 안에 물체가 2개 이상일 때만 소속 대상(유효 마스크)을 만듭니다.
한 세트 = 한 물체이면 마스크가 비어 손실이 0이고, 가중치(원본 0.01)와 무관하게 기울기도 같아야 합니다.
같은 배치(같은 잡음·시간·자세)에서 가중치 0.01과 0인 두 모델의 손실·기울기를 비교합니다.

실행 (레포 루트, moca 환경): python MOCA/check_same_object.py [--init PATH|moca] [--n 4]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import moca_bite as mb  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--init', default='moca')
    ap.add_argument('--n', type=int, default=4, help='비교할 배치 수 (배치 16)')
    ap.add_argument('--out', default=os.path.join(mb.RUNS_DIR, 'check', 'e005_same_object.json'))
    a = ap.parse_args()
    import torch
    torch.manual_seed(0)
    np.random.seed(0)
    ds = mb.BiteMocaDataset('train', limit=16 * a.n)
    stc = {'target_source': 'token_radius', 'radius_factor': 1.0,
           'unified_preparation': {'prior_std': 0.5, 'timestep_sampling': 'u_shaped', 'clamp_anchor': False,
                                   'emit_point_indices': True}}
    collate = mb.make_collate(stc)
    batches = [collate([ds[i * 16 + j] for j in range(16)]) for i in range(a.n)]
    models = {}
    for w in (0.01, 0.0):
        m, _, _ = mb.build_model(a.init, same_object_weight=w)
        models[w] = m.cuda().train()
        models[w]._freeze_encoder()
    rep = {'init': a.init, 'batches': []}
    for b in batches:
        b = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in b.items()}
        row = {'same_object_valid_pairs': int(b['unified_structural_same_object_valid_mask'].sum())}
        grads = {}
        for w, m in models.items():
            m.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.float16):
                ld = m.loss(m(b))
            ld['loss'].backward()
            row[f'loss_w{w}'] = float(ld['loss'])
            row[f'loss_same_object_w{w}'] = float(ld.get('loss_same_object', torch.tensor(float('nan'))))
            grads[w] = {n: p.grad.detach().float().clone() for n, p in m.named_parameters() if p.grad is not None}
            row[f'so_head_grad_norm_w{w}'] = float(sum(g.norm() ** 2 for n, g in grads[w].items()
                                                        if n.startswith('same_object')) ** 0.5)
        # 기준: 같은 모델(0.01)·같은 배치를 한 번 더 계산했을 때의 차 (flash-attn 역전파 등 GPU 비결정성 크기)
        m = models[0.01]
        m.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.float16):
            m.loss(m(b))['loss'].backward()
        rep_g = {n: p.grad.detach().float() for n, p in m.named_parameters() if p.grad is not None}
        row['max_abs_grad_diff_repeat_w0.01'] = float(max((rep_g[n] - grads[0.01][n]).abs().max() for n in rep_g))
        common = set(grads[0.01]) & set(grads[0.0])
        row['n_grad_tensors'] = [len(grads[0.01]), len(grads[0.0])]
        row['max_abs_grad_diff'] = float(max((grads[0.01][n] - grads[0.0][n]).abs().max() for n in common))
        row['max_abs_grad'] = float(max(grads[0.01][n].abs().max() for n in common))
        rep['batches'].append(row)
        print(row, flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(rep, open(a.out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('저장', a.out)


if __name__ == '__main__':
    main()
