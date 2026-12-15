"""학습 중 검증 모니터링과 테스트 평가 (모델 공통).

모델 쪽은 예측 함수 하나만 넘기면 됩니다.
    predict_batch(pairs) -> [T_pred (4x4, src 입력 → ref 입력), ...]
    pairs: bitedata.poses.sample_pair 결과 dict 목록 (ref_points, src_points, ref_normals, src_normals, ...)

ValMonitor.run(epoch)
- 검증 분할 전체를 고정 자세로 한 번 예측합니다. 세트마다 원본/컷은 자세와 같은 난수로 정해져 반씩 섞입니다(cut_prob 0.5).
- tensorboard(writer가 있으면): Test_epoch/*(원본 BiTr와 같은 이름), val_mm/*, val_success/*, val_occlusion/*,
  val_full/*, val_cut/*, sys/val_sec
- {log_dir}/pred/val_epoch_XXXX.csv: 세트별 지표와 예측 행렬(p00..p15, 행 우선). 3D 뷰어의 '학습 결과' 모드가 읽습니다.
- {log_dir}/monitor_history.csv: 검증마다 요약 한 줄
- {log_dir}/monitor_config.json: 입력 설정과 대표 세트(n_vis개) 목록
"""
import json
import os
import time

import numpy as np
import pandas as pd

from . import SCALE_MM
from .metrics import evaluate_pair, summarize
from .poses import pose_rng, sample_pair, stored_in_pose

INPUT_KEYS = ('points_dir', 'split_csv', 'rot_mode', 'max_deg', 'trans_mm', 'scale_mm', 'pose_seed')


def pose_loss(T_pred, T_gt):
    """BiTr loss_4(coe=1)와 같은 식: mean((R_gt R^T - I)^2) + mean((t_gt - t)^2), 입력 단위."""
    R, Rg = T_pred[:3, :3], T_gt[:3, :3]
    return float(((Rg @ R.T - np.eye(3)) ** 2).mean() + ((T_gt[:3, 3] - T_pred[:3, 3]) ** 2).mean())


def evaluate_sets(names, predict_batch, cfg, num_points, cut_prob, batch_size=8):
    """세트 목록을 고정 자세로 예측하고 세트별 지표 행 목록을 돌려줍니다.

    cut_prob: 1.0 = 모두 컷, 0.0 = 모두 원본, 0.5 = 세트마다 자세 난수로 정함(검증용).
    """
    sc = cfg.get('scale_mm', SCALE_MM)
    rows = []
    for i in range(0, len(names), batch_size):
        chunk = names[i:i + batch_size]
        pairs, zs = [], []
        for name in chunk:
            z = np.load(os.path.join(cfg['points_dir'], name + '.npz'))
            pair = sample_pair(z, pose_rng(name, cfg['pose_seed']), num_points, cut_prob=cut_prob,
                               rot_mode=cfg['rot_mode'], max_deg=cfg['max_deg'], trans_mm=cfg['trans_mm'], scale=sc)
            pair['set'] = name
            pairs.append(pair)
            zs.append(z)
        Ts = predict_batch(pairs)
        for pair, z, T in zip(pairs, zs, Ts):
            T = np.asarray(T, np.float64)
            row = {'set': pair['set'], 'variant': pair['ver']}
            if np.isfinite(T).all():
                row.update(evaluate_pair(stored_in_pose(z, pair, sc), T, sc))
                row['loss'] = pose_loss(T, pair['transform'].astype(np.float64))
            else:
                row['nan'] = True
            for k, v in enumerate(T.ravel()):
                row[f'p{k:02d}'] = v
            rows.append(row)
    return rows


def _summ(df):
    ok = df[df['rmse_mm'].notna()] if 'rmse_mm' in df else df.iloc[:0]
    if not len(ok):
        return None
    s = summarize(ok.to_dict('records'))
    s['loss_mean'] = ok['loss'].mean()
    s['trans_norm_mean'] = ok['trans_err_mm'].mean()
    return s


class ValMonitor:
    def __init__(self, predict_batch, log_dir, cfg, num_points, subset='val', n_vis=12, batch_size=8,
                 writer=None, logger=None):
        self.predict_batch = predict_batch
        self.log_dir = log_dir
        self.cfg = {k: cfg[k] for k in INPUT_KEYS}
        self.num_points = num_points
        self.batch_size = batch_size
        self.writer = writer
        self.logger = logger
        split = pd.read_csv(cfg['split_csv'], encoding='utf-8-sig')
        sub = split[split['split'] == subset].reset_index(drop=True)
        if cfg.get('limit'):
            sub = sub.iloc[:cfg['limit']]
        self.sets = sub['set'].tolist()
        # 대표 세트: 방향 뒤집힘 2개 + 나머지 무작위 (seed 고정)
        rng = np.random.default_rng(0)
        flip = sub.loc[sub['orientation_flipped'], 'set'].tolist()
        vis = list(rng.choice(flip, min(2, len(flip)), replace=False)) if flip else []
        rest = [s for s in self.sets if s not in vis]
        vis += list(rng.choice(rest, min(n_vis - len(vis), len(rest)), replace=False))
        self.vis = sorted(vis)
        os.makedirs(os.path.join(log_dir, 'pred'), exist_ok=True)
        with open(os.path.join(log_dir, 'monitor_config.json'), 'w', encoding='utf-8') as fp:
            json.dump({'subset': subset, 'num_points': num_points, 'input': self.cfg, 'val_cut_prob': 0.5,
                       'vis_sets': self.vis}, fp, ensure_ascii=False, indent=1)

    def _scalar(self, tag, v, step):
        if self.writer is not None and v is not None and np.isfinite(v):
            self.writer.add_scalar(tag, float(v), step)

    def run(self, epoch):
        t0 = time.time()
        rows = evaluate_sets(self.sets, self.predict_batch, self.cfg, self.num_points, cut_prob=0.5,
                             batch_size=self.batch_size)
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(self.log_dir, 'pred', f'val_epoch_{epoch:04d}.csv'), index=False, encoding='utf-8-sig')
        n_nan = int(df['nan'].fillna(False).sum()) if 'nan' in df else 0
        s_all = _summ(df)
        sec = time.time() - t0
        sc = self.cfg['scale_mm']
        out = {'epoch': epoch, 'n': len(df), 'n_nan': n_nan, 'val_sec': sec}
        if s_all is None:
            if self.logger:
                self.logger.warning(f'[val] epoch {epoch}: 모든 예측이 NaN입니다')
            out.update(rot_mean=float('nan'), t_norm_mean=float('nan'), loss_mean=float('nan'), rmse_median=float('nan'))
            return out
        w = self._scalar
        # 원본 BiTr와 같은 이름 (평균 회전°, 평균 이동(입력 단위), 평균 손실)
        w('Test_epoch/R', s_all['rot_err_deg_mean'], epoch)
        w('Test_epoch/t', s_all['trans_norm_mean'] / sc, epoch)
        w('Test_epoch/L', s_all['loss_mean'], epoch)
        for k in ('rot_err_deg', 'trans_err_mm', 'rmse_mm'):
            w(f'val_mm/{k}_median', s_all[f'{k}_median'], epoch)
            w(f'val_mm/{k}_mean', s_all[f'{k}_mean'], epoch)
        for th in (0.5, 1.0, 2.0, 5.0):
            w(f'val_success/rmse<{th}mm', s_all[f'rmse<{th}mm'], epoch)
        for k in ('pen_frac', 'contact_frac', 'signed_p01'):
            w(f'val_occlusion/pred_{k}_median', s_all[f'pred_{k}_median'], epoch)
            w(f'val_occlusion/gt_{k}_median', s_all[f'gt_{k}_median'], epoch)
        for var in ('full', 'cut'):
            s = _summ(df[df['variant'] == var])
            if s:
                w(f'val_{var}/rot_err_deg_median', s['rot_err_deg_median'], epoch)
                w(f'val_{var}/rmse_mm_median', s['rmse_mm_median'], epoch)
                w(f'val_{var}/rmse<2.0mm', s['rmse<2.0mm'], epoch)
        w('sys/val_sec', sec, epoch)
        w('sys/val_nan', n_nan, epoch)
        if self.writer is not None:
            self.writer.flush()

        out.update(rot_mean=s_all['rot_err_deg_mean'], rot_median=s_all['rot_err_deg_median'],
                   t_norm_mean=s_all['trans_norm_mean'] / sc, trans_mm_median=s_all['trans_err_mm_median'],
                   rmse_median=s_all['rmse_mm_median'], rmse_mean=s_all['rmse_mm_mean'],
                   **{f'rmse<{th}mm': s_all[f'rmse<{th}mm'] for th in (1.0, 2.0, 5.0)},
                   pen_median=s_all['pred_pen_frac_median'], loss_mean=s_all['loss_mean'])
        hist = os.path.join(self.log_dir, 'monitor_history.csv')
        pd.DataFrame([out]).to_csv(hist, mode='a', header=not os.path.exists(hist), index=False, encoding='utf-8-sig')
        if self.logger:
            self.logger.info(
                f'[val] epoch {epoch}: 회전 중앙값 {out["rot_median"]:.2f}° (평균 {out["rot_mean"]:.2f}°), '
                f'이동 중앙값 {out["trans_mm_median"]:.2f}mm, RMSE 중앙값 {out["rmse_median"]:.2f}mm, '
                f'RMSE<2mm {out["rmse<2.0mm"] * 100:.1f}%, NaN {n_nan}, {sec:.0f}s')
            if n_nan:
                self.logger.warning(f'[val] epoch {epoch}: 예측 NaN {n_nan}세트')
        return out
