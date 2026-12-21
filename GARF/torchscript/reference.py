"""원본 GARF 추론을 돌려 비교 기준(입력·섞기 순서·시작 자세·인코더 특징·단계별 자세와 예측·최종 행렬)을 저장합니다 (T-018).

원본 환경(spconv, flash-attn, pytorch3d …: 로컬 ~/envs/garf_ref 또는 GARF env)에서 저장소 최상위에서 실행합니다.
원본 코드는 고치지 않고 garf_common.sample_poses를 그대로 부르며, hook과 torch.randperm 기록만 붙입니다.

  python GARF/torchscript/reference.py --ckpt GARF/runs/saved_model/bite_garf_pub/last.ckpt --subset val --limit 4 \
      --variants full,cut --osi 1 --seed 0 --out GARF/runs/torchscript/ref/pub_last_val4.npz
  # 원본 반복 편차: 같은 명령을 --out만 바꿔 한 번 더

- 세트마다 torch.manual_seed(seed) 후 한 쌍(batch 1)만 예측합니다. 그래서 섞기 순서는 seed 0이면 매번 같고(TorchScript 기본값과 같음),
  voxel 격자도 한 쌍 기준입니다. 원본 batch 평가(t015_eval, batch 16)와는 격자·섞기·잡음 순서가 다릅니다.
- 입력 자세는 bitedata.monitor.evaluate_sets와 같습니다(pose_rng(세트, pose_seed), cut_prob 1/0).
"""
import argparse
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
GARF_DIR = os.path.dirname(HERE)
sys.path.insert(0, GARF_DIR)
import garf_common as garf  # noqa: E402
from eval_bite import load_model  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from bitedata.poses import pose_rng, sample_pair  # noqa: E402

LOCAL_POINTS = os.path.join(GARF_DIR, 'runs', 'torchscript', 'points_v1_local')   # extract_val_points.py 결과


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def resolve_ckpt(ckpt):
    if os.path.isfile(ckpt):
        return ckpt
    raise FileNotFoundError(ckpt)


def run_case(model, pair, seed, osi, num_steps, record_features=True):
    """한 쌍 → dict(입력, 섞기 순서, 자세·예측 궤적, 특징, 최종 행렬). garf_common.predict_pairs와 같은 계산."""
    sample = garf.pair_to_sample(pair, with_gt=False)
    batch = garf.to_device(garf.collate([sample]), 'cuda')
    out = {'pointclouds': sample['pointclouds'], 'normals': sample['pointclouds_normals'], 'scale': sample['scale'],
           'centers': sample['centers'], 'ref_points': pair['ref_points'], 'src_points': pair['src_points'],
           'ref_normals': pair['ref_normals'], 'src_normals': pair['src_normals']}
    poses, preds, perms = [], [], []
    feats = {}

    def rec(module, args, kwargs, output):
        poses.append(kwargs['x'].detach().float().cpu().numpy().copy())
        preds.append(output['pred'].detach().float().cpu().numpy().copy())

    def cap(name):
        def hook(module, args, output):
            feats[name] = output.feat.detach().float().cpu().numpy().copy()
        return hook

    orig_randperm = torch.randperm

    def randperm(*a, **k):
        p = orig_randperm(*a, **k)
        perms.append(p.cpu().numpy().copy())
        return p

    enc = model.feature_extractor.encoder
    hooks = [model.denoiser.register_forward_hook(rec, with_kwargs=True)]
    if record_features:
        hooks += [enc.embedding.register_forward_hook(cap('stem')), enc.enc.enc0.register_forward_hook(cap('first')),
                  enc.dec.register_forward_hook(cap('latent'))]
    torch.randperm = randperm
    try:
        torch.manual_seed(seed)
        with torch.no_grad():
            x = garf.sample_poses(model, batch, num_steps, osi)
    finally:
        torch.randperm = orig_randperm
        for h in hooks:
            h.remove()
    xf = x.double().cpu().numpy().reshape(garf.N_PARTS, 7)
    T = garf.pose_to_T(xf[1], sample['centers'][0], sample['centers'][1])
    out.update(poses=np.stack(poses), preds=np.stack(preds), perms=np.stack(perms), final=xf, T=T, **feats)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--subset', default='val')
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--limit', type=int, default=4)
    ap.add_argument('--names', default='', help='쉼표로 구분한 세트 이름 (주면 start/limit 무시)')
    ap.add_argument('--variants', default='full,cut')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--osi', type=int, default=1)
    ap.add_argument('--num_steps', type=int, default=20)
    ap.add_argument('--num_points', type=int, default=2500)
    ap.add_argument('--no_features', action='store_true')
    ap.add_argument('--points_dir', default=LOCAL_POINTS if os.path.isdir(LOCAL_POINTS) and not os.path.isdir(garf.POINTS_DIR) else garf.POINTS_DIR)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    ckpt = resolve_ckpt(a.ckpt)
    model, _ = load_model(ckpt, os.path.dirname(ckpt))
    model = model.cuda().eval()
    inp = dict(garf.DEFAULT_INPUT, points_dir=a.points_dir)
    split = pd.read_csv(inp['split_csv'], encoding='utf-8-sig')
    names = a.names.split(',') if a.names else \
        split.loc[split['split'] == a.subset, 'set'].tolist()[a.start:a.start + a.limit]
    arrays = {}
    t0 = time.time()
    for name in names:
        z = np.load(os.path.join(inp['points_dir'], name + '.npz'))
        for v in a.variants.split(','):
            pair = sample_pair(z, pose_rng(name, inp['pose_seed']), a.num_points, cut_prob=1.0 if v == 'cut' else 0.0,
                               rot_mode=inp['rot_mode'], max_deg=inp['max_deg'], trans_mm=inp['trans_mm'],
                               scale=inp['scale_mm'])
            r = run_case(model, pair, a.seed, bool(a.osi), a.num_steps, not a.no_features)
            for k, val in r.items():
                arrays[f'{name}|{v}|{k}'] = np.asarray(val)
            print(f'{name} {v} 완료 ({time.time() - t0:.1f}s)', flush=True)
    meta = {'ckpt': os.path.abspath(ckpt), 'ckpt_sha256': file_sha256(ckpt), 'subset': a.subset, 'names': names,
            'variants': a.variants.split(','), 'seed': a.seed, 'osi': bool(a.osi), 'num_steps': a.num_steps,
            'num_points': a.num_points, 'input': inp, 'torch': torch.__version__, 'device': torch.cuda.get_device_name(0),
            'created': time.strftime('%Y-%m-%d %H:%M:%S')}
    arrays['meta'] = np.array(json.dumps(meta, ensure_ascii=False, default=str))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out, **arrays)
    print('저장', a.out)


if __name__ == '__main__':
    main()
