"""RPF 학습 래퍼 (공개 가중치에서 이어 학습). upstream을 고치지 않고 Lightning Trainer에 우리 데이터셋·검증·로그를 끼웁니다.

실행 (저장소 최상위에서, rpf 환경):
  python RPF/train_bite.py --exp_name bite_rpf --epochs 100 --batch_size 8
  python RPF/train_bite.py --exp_name bite_rpf --resume          # 끊긴 학습 이어서 (last.ckpt)
  python RPF/train_bite.py --exp_name smoke --epochs 2 --limit 40 --val_limit 16   # 짧은 시험

- 데이터: data/rpf/bite.hdf5 (RPF/make_bite_h5.py). 한 epoch = train 세트 × full·cut (6,838조각).
  턱당 --num_points점, 매번 무작위 전역 회전 + 상악만 추가 무작위 회전(anchor-free), 정규화 크기 ×U(0.75,1.25).
- 시작 가중치: 공개 anchor-free 가중치 전체(인코더 + flow). 인코더도 같이 학습합니다.
  --encoder_ckpt를 주면 인코더만 1단계(train_contact.py) 체크포인트로 바꿔서 시작합니다.
- 최적화: AdamW(betas 0.95/0.999, weight decay 1e-6, upstream과 같음), 학습률 --lr에서 cosine으로 5%까지 감소,
  gradient clip 0.5, 16-bit 혼합 정밀도(--precision).
- 검증: upstream 검증(Chamfer 등) 대신 bitedata.monitor.ValMonitor를 씁니다. BiTr와 같은 고정 자세·지표·텐서보드 이름이고
  3D 뷰어 '학습 결과' 모드에서 볼 수 있습니다. epoch 0, 그 뒤 --val_every마다, 마지막 epoch.
  검증 잡음은 --seed로 고정하고, 학습 난수 상태는 검증 전후로 되돌립니다.
- 체크포인트(runs/saved_model/{exp}/): last.ckpt(매 epoch, 이어 학습용), best.ckpt(검증 RMSE 중앙값 최소),
  epoch_XXXX.ckpt(--save_every마다). Lightning 형식이라 eval_bite.py --ckpt로 바로 읽습니다.
- 로그: runs/LOG/{exp}/ (tensorboard, log.txt, bite_config.json, pred/, monitor_history.csv). wandb는 쓰지 않습니다.
- 조기 종료는 없습니다. 정한 epoch를 끝까지 돌고 best.ckpt를 따로 남깁니다.
"""
import argparse
import json
import logging
import math
import os
import random
import sys
import time
from functools import partial

from rpf_common import (H5_PATH, PRETRAINED, RUNS_DIR, build_model, load_stage1_encoder, make_dataset_class,
                        make_predict_batch, worker_init_fn)

import numpy as np
import torch
from bitedata import POINTS_DIR, SCALE_MM, SPLIT_CSV
from bitedata.monitor import ValMonitor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp_name', required=True)
    ap.add_argument('--runs_dir', default=RUNS_DIR)
    ap.add_argument('--h5', default=H5_PATH)
    ap.add_argument('--init_ckpt', default=PRETRAINED, help="시작 가중치 ('none'이면 무작위 초기화)")
    ap.add_argument('--encoder_ckpt', default='', help='1단계(train_contact.py) 체크포인트: 인코더만 이것으로 시작')
    ap.add_argument('--resume', action='store_true', help='runs/saved_model/{exp}/last.ckpt에서 이어서')
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--batch_size', type=int, default=8)
    ap.add_argument('--accumulate', type=int, default=1, help='몇 batch마다 한 번 업데이트')
    ap.add_argument('--lr', type=float, default=5e-5)
    ap.add_argument('--lr_min_ratio', type=float, default=0.05)
    ap.add_argument('--num_points', type=int, default=2500, help='턱당 점 수 (공개 가중치는 두 부품 합 5,000점으로 학습)')
    ap.add_argument('--scale_jitter', type=float, default=0.25, help='정규화 크기 ×U(1-x, 1+x), 0이면 끔')
    ap.add_argument('--precision', default='16-mixed')
    ap.add_argument('--num_workers', type=int, default=8)
    ap.add_argument('--val_every', type=int, default=5)
    ap.add_argument('--save_every', type=int, default=25)
    ap.add_argument('--val_batch_size', type=int, default=8)
    ap.add_argument('--limit', type=int, default=0, help='train 세트 수 제한 (시험용)')
    ap.add_argument('--val_limit', type=int, default=0, help='val 세트 수 제한 (시험용)')
    ap.add_argument('--n_vis', type=int, default=12)
    ap.add_argument('--step_log_every', type=int, default=50)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()

    import lightning as L
    from lightning.pytorch.loggers import CSVLogger, TensorBoardLogger

    log_dir = os.path.join(a.runs_dir, 'LOG', a.exp_name)
    ck_dir = os.path.join(a.runs_dir, 'saved_model', a.exp_name)
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(ck_dir, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s',
                        handlers=[logging.FileHandler(os.path.join(log_dir, 'log.txt')), logging.StreamHandler()])
    log = logging.getLogger('training')
    last_ck = os.path.join(ck_dir, 'last.ckpt')
    if a.resume and not os.path.exists(last_ck):
        sys.exit(f'이어 학습할 체크포인트가 없습니다: {last_ck}')

    L.seed_everything(a.seed, workers=True, verbose=False)
    model, _ = build_model(None if (a.resume or a.init_ckpt == 'none') else a.init_ckpt)
    if a.encoder_ckpt and not a.resume:
        n = load_stage1_encoder(model, a.encoder_ckpt)
        log.info(f'인코더를 1단계 체크포인트로 바꿈: {a.encoder_ckpt} ({n}개 텐서)')
    model.optimizer = partial(torch.optim.AdamW, lr=a.lr, betas=(0.95, 0.999), weight_decay=1e-6, eps=1e-8)
    model.lr_scheduler = partial(torch.optim.lr_scheduler.CosineAnnealingLR, T_max=a.epochs, eta_min=a.lr * a.lr_min_ratio)
    n_param = sum(p.numel() for p in model.parameters())

    DS = make_dataset_class()
    jit = (1 - a.scale_jitter, 1 + a.scale_jitter) if a.scale_jitter > 0 else None
    train_ds = DS('train', a.h5, num_points_to_sample=2 * a.num_points, random_scale_range=jit, limit_sets=a.limit)
    dl = torch.utils.data.DataLoader(train_ds, batch_size=a.batch_size, shuffle=True, num_workers=a.num_workers,
                                     worker_init_fn=worker_init_fn, pin_memory=True, drop_last=True,
                                     persistent_workers=a.num_workers > 0)

    bite = {'points_dir': POINTS_DIR, 'split_csv': SPLIT_CSV, 'rot_mode': 'so3', 'max_deg': 15.0, 'trans_mm': 10.0,
            'scale_mm': SCALE_MM, 'pose_seed': 0, 'limit': a.val_limit, 'h5': a.h5}
    tb = TensorBoardLogger(os.path.join(a.runs_dir, 'LOG'), name=a.exp_name, version='', default_hp_metric=False)
    monitor = ValMonitor(make_predict_batch(model), log_dir, bite, a.num_points, subset='val', n_vis=a.n_vis,
                         batch_size=a.val_batch_size, writer=tb.experiment, logger=logging.getLogger('test'))
    conf = {'bite': bite, 'flags': dict(vars(a), num_points=a.num_points, model='RPF', n_param=n_param,
                                        train_fragments=len(train_ds), steps_per_epoch=len(dl))}
    with open(os.path.join(log_dir, 'bite_config.json'), 'w', encoding='utf-8') as fp:
        json.dump(conf, fp, ensure_ascii=False, indent=1)
    log.info(f'RPF 파라미터 {n_param / 1e6:.1f}M, train 조각 {len(train_ds)}, epoch당 {len(dl)} step, '
             f'val {len(monitor.sets)}세트, 시작 가중치 {"이어 학습 " + last_ck if a.resume else a.init_ckpt}'
             f'{" + 인코더 " + a.encoder_ckpt if a.encoder_ckpt and not a.resume else ""}')

    best_path = os.path.join(ck_dir, 'best.json')

    class BiteCallback(L.Callback):
        def __init__(self):
            self.best = json.load(open(best_path))['rmse_median'] if os.path.exists(best_path) else math.inf

        def on_train_epoch_start(self, trainer, pl):
            self.t0, self.losses, self.n_nan = time.time(), [], 0
            torch.cuda.reset_peak_memory_stats()

        def on_train_batch_end(self, trainer, pl, outputs, batch, batch_idx):
            loss = float(outputs['loss']) if isinstance(outputs, dict) else float(outputs)
            if math.isfinite(loss):
                self.losses.append(loss)
            else:
                self.n_nan += 1
            if batch_idx % a.step_log_every == 0:
                log.info(f'Epoch {trainer.current_epoch} Step {batch_idx} Loss: {loss:.4f}')

        def _validate(self, trainer, pl, epoch):
            state = (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all())
            torch.manual_seed(a.seed)
            pl.eval()
            try:
                out = monitor.run(epoch)
            finally:
                pl.train()
                random.setstate(state[0]); np.random.set_state(state[1])
                torch.set_rng_state(state[2]); torch.cuda.set_rng_state_all(state[3])
            r = out.get('rmse_median', math.nan)
            if math.isfinite(r) and r < self.best:
                self.best = r
                trainer.save_checkpoint(os.path.join(ck_dir, 'best.ckpt'))
                json.dump({'epoch': epoch, 'rmse_median': r, 'rot_median': out.get('rot_median')}, open(best_path, 'w'))
                log.info(f'best 갱신: epoch {epoch}, 검증 RMSE 중앙값 {r:.3f}mm → best.ckpt')

        def on_train_epoch_end(self, trainer, pl):
            e = trainer.current_epoch
            sec = time.time() - self.t0
            mean = float(np.mean(self.losses)) if self.losses else math.nan
            lr = trainer.optimizers[0].param_groups[0]['lr']
            peak = torch.cuda.max_memory_allocated() / 1e9
            w = tb.experiment
            w.add_scalar('train_epoch/loss', mean, e)
            w.add_scalar('sys/epoch_sec', sec, e)
            w.add_scalar('sys/gpu_peak_gb', peak, e)
            w.add_scalar('sys/lr', lr, e)
            w.add_scalar('sys/train_nan', self.n_nan, e)
            log.info(f'[train] epoch {e}: 손실 {mean:.4f}, lr {lr:.2e}, {sec:.0f}s, GPU 최대 {peak:.1f}GB')
            if self.n_nan:
                log.warning(f'[train] epoch {e}: NaN 손실 {self.n_nan} step')
            if e == 0 or (e + 1) % a.val_every == 0 or e + 1 == a.epochs:
                self._validate(trainer, pl, e)
            trainer.save_checkpoint(last_ck)
            if (e + 1) % a.save_every == 0:
                trainer.save_checkpoint(os.path.join(ck_dir, f'epoch_{e:04d}.ckpt'))

    cb = BiteCallback()
    trainer = L.Trainer(
        accelerator='gpu', devices=1, max_epochs=a.epochs, precision=a.precision, gradient_clip_val=0.5,
        accumulate_grad_batches=a.accumulate, logger=[tb, CSVLogger(os.path.join(a.runs_dir, 'LOG'), name=a.exp_name, version='csv')],
        callbacks=[cb], enable_checkpointing=False, limit_val_batches=0, num_sanity_val_steps=0,
        log_every_n_steps=a.step_log_every, enable_progress_bar=False, default_root_dir=log_dir)
    trainer.fit(model, train_dataloaders=dl, ckpt_path=last_ck if a.resume else None)
    log.info(f'학습 끝. best 검증 RMSE 중앙값 {cb.best:.3f}mm')


if __name__ == '__main__':
    main()
