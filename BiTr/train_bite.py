"""BiTr 학습 래퍼. upstream/train.py를 고치지 않고 데이터셋과 검증 함수만 우리 것으로 바꿔 끼웁니다.

실행 (레포 루트에서, bitr 환경):
  python BiTr/train_bite.py --exp_name bite_n1024 --num_points 1024 --batch_size 8 --num_workers 8 \
      --num_epochs 300 --save_model 1 --save_freq 20

- BiTr 인자(upstream/args.py)는 그대로 씁니다. --return_normals는 기본 1로 넣습니다.
- 데이터 인자: --cut_prob, --rot_mode, --max_deg, --trans_mm, --scale_mm, --pose_seed, --limit, --points_dir, --split_csv
- 모니터링 인자
    --best_metric rmse|rot   best 모델 기준: 검증 RMSE 중앙값(mm, 기본) | 검증 평균 회전 오차(원본 BiTr 기준)
    --seed 0                 torch·numpy·random seed (모델 초기값, 섞는 순서, 증강, 점 선택). -1이면 고정 안 함.
                             GPU 연산(scatter 등)의 비결정성 때문에 완전히 같은 숫자까지는 보장되지 않습니다.
    --n_vis 12               3D 뷰어 '학습 결과' 모드의 대표 세트 수
    --step_log_every 50      step 로그를 몇 step마다 남길지 (원본은 매 step)
- 검증(5 epoch마다, upstream 주기)은 bitedata.monitor.ValMonitor로 합니다: mm 지표·성공률·교합 지표를 tensorboard에,
  세트별 예측을 runs/LOG/{exp}/pred/val_epoch_XXXX.csv에 남깁니다.
- epoch마다 tensorboard train_epoch/*(평균 손실·회전°·이동 mm), sys/*(epoch 시간, GPU 최대 메모리, 학습률).
- 로그·tensorboard: runs/LOG/{exp}/, 설정: runs/LOG/{exp}/bite_config.json, 체크포인트: runs/saved_model/
- 테스트 평가는 eval_bite.py로 따로 합니다.
"""
import argparse
import json
import logging
import os
import re
import sys
import time

from bitr_common import RUNS_DIR, make_predict_batch

import bite_dataset
from bitedata.monitor import ValMonitor


class StepFilter(logging.Filter):
    """upstream의 'Epoch e Step i ...' 로그를 every step마다 하나만 남깁니다."""

    def __init__(self, every):
        super().__init__()
        self.every = max(1, every)

    def filter(self, rec):
        m = re.match(r'Epoch \d+ Step (\d+) ', str(rec.msg))
        return m is None or int(m.group(1)) % self.every == 0


def main():
    ap = argparse.ArgumentParser(add_help=False)
    for k in ('points_dir', 'split_csv', 'rot_mode', 'eval_subset'):
        ap.add_argument('--' + k, default=bite_dataset.CONFIG[k])
    for k in ('cut_prob', 'max_deg', 'trans_mm', 'scale_mm'):
        ap.add_argument('--' + k, type=float, default=bite_dataset.CONFIG[k])
    for k in ('pose_seed', 'limit'):
        ap.add_argument('--' + k, type=int, default=bite_dataset.CONFIG[k])
    ap.add_argument('--runs_dir', default=RUNS_DIR)
    ap.add_argument('--best_metric', default='rmse', choices=['rmse', 'rot'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n_vis', type=int, default=12)
    ap.add_argument('--step_log_every', type=int, default=50)
    bite, rest = ap.parse_known_args()
    bite_dataset.CONFIG.update({k: v for k, v in vars(bite).items() if k in bite_dataset.CONFIG})
    if not any(a.startswith('--return_normals') for a in rest):
        rest = ['--return_normals', '1'] + rest

    runs = os.path.abspath(bite.runs_dir)
    os.makedirs(runs, exist_ok=True)
    os.chdir(runs)                        # upstream이 상대 경로로 쓰는 파일이 runs/ 아래로 가도록
    sys.argv = [sys.argv[0]] + rest

    import args as up_args               # upstream/args.py
    import numpy as np
    import torch
    from torch.utils.tensorboard import SummaryWriter
    FLAGS = up_args.get_flags()
    if FLAGS.save_dir == 'saved_model':
        FLAGS.save_dir = os.path.join(runs, 'saved_model')
    os.makedirs(FLAGS.save_dir, exist_ok=True)

    tf_log = os.path.join(runs, 'LOG', FLAGS.exp_name)
    os.makedirs(tf_log, exist_ok=True)
    with open(os.path.join(tf_log, 'bite_config.json'), 'w', encoding='utf-8') as fp:
        flags = {k: v for k, v in vars(FLAGS).items() if isinstance(v, (int, float, str, bool, type(None)))}
        mon = {k: getattr(bite, k) for k in ('best_metric', 'n_vis', 'step_log_every', 'seed')}
        json.dump({'bite': bite_dataset.CONFIG, 'flags': flags, 'monitor': mon}, fp, ensure_ascii=False, indent=1)

    FLAGS.writer = writer = SummaryWriter(tf_log)
    handlers = [logging.FileHandler(os.path.join(tf_log, 'log.txt')), logging.StreamHandler()]
    for h in handlers:
        h.addFilter(StepFilter(bite.step_log_every))
    logging.basicConfig(level=logging.INFO, handlers=handlers, format='%(asctime)s %(levelname)s %(name)s: %(message)s')
    FLAGS.train_logger = log = logging.getLogger('training')
    FLAGS.test_logger = logging.getLogger('test')
    log.info(FLAGS)
    log.info(f'bite config: {bite_dataset.CONFIG}, monitor: {mon}')

    if bite.seed >= 0:
        import random
        random.seed(bite.seed)
        np.random.seed(bite.seed)
        torch.manual_seed(bite.seed)
        torch.cuda.manual_seed_all(bite.seed)

    import train as up_train             # upstream/train.py (main 블록은 실행되지 않음)
    up_train.GraphDataSet = bite_dataset.BiteGraph
    sc = bite_dataset.CONFIG['scale_mm']

    # --- epoch 평균 학습 지표: upstream이 부르는 utils.loss_4 / compute_metrics 결과를 모아 둠
    stats = {'loss': [], 'rot': [], 'trans': []}
    orig_loss4, orig_metrics = up_train.utils.loss_4, up_train.utils.compute_metrics

    def loss4_rec(*a, **k):
        L = orig_loss4(*a, **k)
        stats['loss'].append(float(L.detach()))
        return L

    def metrics_rec(*a, **k):
        out = orig_metrics(*a, **k)
        stats['rot'].append(float(out[0].mean()))
        stats['trans'].append(float(out[1].mean()) * sc)
        return out

    up_train.utils.loss_4, up_train.utils.compute_metrics = loss4_rec, metrics_rec

    orig_train_epoch = up_train.train_epoch

    def train_epoch(epoch, dataloader, optimizer, FLAGS, model_all=None):
        for v in stats.values():
            v.clear()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        orig_train_epoch(epoch, dataloader, optimizer, FLAGS, model_all=model_all)
        sec = time.time() - t0
        m = {k: float(np.mean(v)) if v else float('nan') for k, v in stats.items()}
        writer.add_scalar('train_epoch/pose_loss', m['loss'], epoch)
        writer.add_scalar('train_epoch/rot_err_deg', m['rot'], epoch)
        writer.add_scalar('train_epoch/trans_err_mm', m['trans'], epoch)
        writer.add_scalar('sys/epoch_sec', sec, epoch)
        writer.add_scalar('sys/gpu_peak_gb', torch.cuda.max_memory_allocated() / 2 ** 30, epoch)
        writer.add_scalar('sys/lr', optimizer.param_groups[0]['lr'], epoch)
        log.info(f'[train] epoch {epoch}: 손실 {m["loss"]:.4f}, 회전 {m["rot"]:.2f}°, 이동 {m["trans"]:.2f}mm, {sec:.0f}s')
        if not np.isfinite(m['loss']) or any(not torch.isfinite(p).all() for p in model_all.parameters()):
            log.warning(f'[train] epoch {epoch}: 손실 또는 모델 파라미터에 NaN/Inf가 있습니다')

    up_train.train_epoch = train_epoch

    # --- 검증: upstream test_epoch 대신 ValMonitor (한 번 예측으로 원래 지표 + mm 지표 + 세트별 예측 저장)
    monitor = {}

    def test_epoch(epoch, dataloader, FLAGS, vis=0, model_all=None, **kw):
        if 'm' not in monitor:
            monitor['m'] = ValMonitor(make_predict_batch(model_all, FLAGS), tf_log,
                                      dict(bite_dataset.CONFIG), FLAGS.num_points,
                                      subset=bite_dataset.CONFIG['eval_subset'], n_vis=bite.n_vis,
                                      batch_size=max(FLAGS.batch_size, 1), writer=writer,
                                      logger=FLAGS.test_logger)
        r = monitor['m'].run(epoch)
        first = r['rot_mean'] if bite.best_metric == 'rot' else r['rmse_median']
        return float(first), float(r['t_norm_mean']), float(r['loss_mean'])

    up_train.test_epoch = test_epoch
    up_train.main(FLAGS)


if __name__ == '__main__':
    main()
