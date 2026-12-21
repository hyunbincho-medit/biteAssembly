"""GARF 2단계: SE(3) flow matching 학습. upstream을 고치지 않고 Lightning Trainer에 우리 데이터셋·검증·로그를 끼웁니다.

실행 (저장소 최상위에서, garf 환경):
  python GARF/train_bite.py --exp_name bite_garf_pub --feature_ckpt runs/saved_model/contact_pub/best.ckpt --init_ckpt public
  python GARF/train_bite.py --exp_name bite_garf_scratch --feature_ckpt runs/saved_model/contact_scratch/best.ckpt --init_ckpt none
  python GARF/train_bite.py --exp_name bite_garf_pub_enc --feature_ckpt runs/saved_model/contact_pub/best.ckpt --init_ckpt public \
      --epochs 150 --batch_size 8 --encoder_lr_ratio 0.1                          # 인코더도 학습 (학습률 0.1배)
  python GARF/train_bite.py --exp_name bite_garf_pub_ft --init_ckpt runs/saved_model/bite_garf_pub/best.ckpt \
      --epochs 150 --batch_size 8 --lr 5e-5 --encoder_lr_ratio 0.1                # 우리 2단계 best에서 이어서 새 학습 (인코더는 그 안의 값)
  python GARF/train_bite.py --exp_name bite_garf_pub --resume                      # 끊긴 학습 이어서 (last.ckpt)
  python GARF/train_bite.py --exp_name smoke --epochs 2 --limit 64 --val_limit 16   # 짧은 시험
  (--feature_ckpt, --init_ckpt의 상대 경로는 GARF/ 기준)

- 모델: upstream DenoiserFlowMatching(PTv3 인코더 고정 + 6층 transformer denoiser, 원본 손실 vec_mse_loss).
  인코더는 1단계(train_contact.py) best 가중치. 인코더는 학습 중에도 eval로 고정합니다(bite_models.py).
  --feature_ckpt 없이 --init_ckpt에 2단계 체크포인트를 주면 인코더도 그 안의 값으로 시작합니다.
  --encoder_lr_ratio r을 주면 인코더 가중치도 학습합니다(학습률 lr × r, eval 모드는 그대로). 이어 학습하면 저장된 값을 씁니다.
- 데이터: 매 epoch train 세트마다 새 자세(턱마다 SO(3) 회전, ±10mm 이동), base 컷 50%, 턱당 --num_points점.
- 최적화: AdamW(betas 0.95/0.999, weight decay 1e-6, upstream과 같음), 학습률 --lr에서 cosine으로 5%까지, 16-bit 혼합 정밀도.
- 검증: bitedata.monitor.ValMonitor (BiTr·RPF와 같은 고정 자세·지표·텐서보드 이름, 3D 뷰어 '학습 결과' 모드).
  epoch 0, 그 뒤 --val_every마다, 마지막 epoch. 생성 잡음은 --seed로 고정하고 학습 난수 상태는 검증 전후로 되돌립니다.
- 체크포인트(runs/saved_model/{exp}/): last.ckpt(매 epoch), best.ckpt(검증 RMSE 중앙값 최소), epoch_XXXX.ckpt(--save_every마다).
- 로그: runs/LOG/{exp}/ (tensorboard, log.txt, bite_config.json, pred/, monitor_history.csv). wandb는 쓰지 않습니다.
- 조기 종료는 없습니다. 정한 epoch를 끝까지 돌고 best.ckpt를 따로 남깁니다.

T-015 선택 (모두 기본 꺼짐. 끄면 이전과 같은 학습):
  --drop_gap_mm 0.5         train에서 GT 상하악 최소 거리(refine/runs/gt_audit.csv gap_min)가 이 값보다 큰 세트 제외
  --w_point, --w_pen        최종 자세 추정(x0) 기반 보조 손실 계수 (bite_models.geo_terms). --geo_monitor는 계수 0으로 크기만 기록
  --aug_mirror p, --aug_partial p   두 턱 좌우 반사, 교합평면 치열 구간 잘라내기 (garf_common.augment_jaws)
  --ema 0.999               가중치 EMA. EMA로 검증·best.ckpt 선택, 원 가중치는 LOG/{exp}/raw/와 best_raw.ckpt에 따로
  --val_subset, --val_seed  과적합 검사용 검증 분할, 학습 seed와 다른 검증 잡음 seed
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from garf_common import (GT_AUDIT_CSV, HERE, RUNS_DIR, WEIGHTS_DIR, BiteGarfDataset, build_denoiser,  # noqa: E402
                         collate, gt_floating_sets, make_predict_batch)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from bitedata import POINTS_DIR, SCALE_MM, SPLIT_CSV  # noqa: E402
from bitedata.monitor import ValMonitor  # noqa: E402


def resolve(path):
    if path in (None, 'none'):
        return None
    if path == 'public':
        return os.path.join(WEIGHTS_DIR, 'GARF.ckpt')
    if path == 'public_mini':
        return os.path.join(WEIGHTS_DIR, 'GARF_mini.ckpt')
    return path if os.path.isabs(path) else os.path.join(HERE, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp_name', required=True)
    ap.add_argument('--runs_dir', default=RUNS_DIR)
    ap.add_argument('--feature_ckpt', default=None, help='인코더 가중치: 1단계 best.ckpt | public | public_mini')
    ap.add_argument('--init_ckpt', default='public', help='denoiser 시작 가중치: public | public_mini | none | 파일')
    ap.add_argument('--resume', action='store_true', help='runs/saved_model/{exp}/last.ckpt에서 이어서')
    ap.add_argument('--epochs', type=int, default=300)
    ap.add_argument('--batch_size', type=int, default=32)
    ap.add_argument('--accumulate', type=int, default=1)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--lr_min_ratio', type=float, default=0.05)
    ap.add_argument('--encoder_lr_ratio', type=float, default=None,
                    help='주면 인코더도 학습 (인코더 학습률 = lr × 이 값). 안 주면 원본처럼 인코더 고정')
    ap.add_argument('--clip', type=float, default=0.0, help='gradient clip (0이면 끔, upstream과 같음)')
    ap.add_argument('--num_points', type=int, default=2500, help='턱당 점 수')
    ap.add_argument('--cut_prob', type=float, default=0.5)
    ap.add_argument('--num_steps', type=int, default=20, help='검증 생성 step 수 (upstream 20)')
    ap.add_argument('--precision', default='16-mixed')
    ap.add_argument('--num_workers', type=int, default=8)
    ap.add_argument('--val_every', type=int, default=5)
    ap.add_argument('--save_every', type=int, default=50)
    ap.add_argument('--val_batch_size', type=int, default=32)
    ap.add_argument('--limit', type=int, default=0, help='train 세트 수 제한 (시험용)')
    ap.add_argument('--val_limit', type=int, default=0, help='val 세트 수 제한 (시험용)')
    ap.add_argument('--n_vis', type=int, default=12)
    ap.add_argument('--step_log_every', type=int, default=50)
    ap.add_argument('--seed', type=int, default=0)
    # T-015 (기본 꺼짐)
    ap.add_argument('--drop_gap_mm', type=float, default=0.0, help='>0이면 train에서 GT gap_min > 이 값(mm)인 세트 제외')
    ap.add_argument('--gt_audit', default=GT_AUDIT_CSV)
    ap.add_argument('--w_point', type=float, default=0.0)
    ap.add_argument('--w_pen', type=float, default=0.0)
    ap.add_argument('--geo_monitor', action='store_true', help='기하 손실 항을 계수 0으로 계산해 크기만 기록')
    ap.add_argument('--pen_margin_mm', type=float, default=0.0)
    ap.add_argument('--pen_band_mm', type=float, default=3.0)
    ap.add_argument('--geo_tweight', default='t', choices=['t', 'none'])
    ap.add_argument('--aug_mirror', type=float, default=0.0)
    ap.add_argument('--aug_partial', type=float, default=0.0)
    ap.add_argument('--aug_keep', default='0.4,0.8')
    ap.add_argument('--aug_partial_mode', default='both', choices=['both', 'one'])
    ap.add_argument('--ema', type=float, default=0.0, help='>0이면 가중치 EMA decay')
    ap.add_argument('--val_subset', default='val')
    ap.add_argument('--val_seed', type=int, default=None, help='검증 잡음 seed (기본: --seed)')
    ap.add_argument('--clean_v1', action='store_true', help='T-020 정제 train 사용, val/test 유지')
    a = ap.parse_args()
    from bitedata.quality import training_split
    train_split = training_split(a)
    val_seed = a.seed if a.val_seed is None else a.val_seed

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
    feature_ckpt, init_ckpt = resolve(a.feature_ckpt), resolve(a.init_ckpt)
    conf_path = os.path.join(log_dir, 'bite_config.json')
    if a.resume and a.encoder_lr_ratio is None and os.path.exists(conf_path):
        a.encoder_lr_ratio = json.load(open(conf_path, encoding='utf-8'))['flags'].get('encoder_lr_ratio')
    if not a.resume and feature_ckpt is None and init_ckpt is None:
        sys.exit('--feature_ckpt(1단계 best.ckpt 또는 public) 또는 인코더가 든 --init_ckpt를 정하세요.')
    enc_src = feature_ckpt or f'{init_ckpt} 안의 인코더'

    L.seed_everything(a.seed, workers=True, verbose=False)
    if a.resume:
        model, _ = build_denoiser()          # 가중치는 Lightning이 last.ckpt에서 모두 읽음
    else:
        model, _ = build_denoiser(feature_ckpt=feature_ckpt, init_ckpt=init_ckpt)
    model.optimizer = partial(torch.optim.AdamW, lr=a.lr, betas=(0.95, 0.999), weight_decay=1e-6, eps=1e-8)
    if a.encoder_lr_ratio is None:
        model.lr_scheduler = partial(torch.optim.lr_scheduler.CosineAnnealingLR, T_max=a.epochs, eta_min=a.lr * a.lr_min_ratio)
    else:
        # 학습률 그룹이 둘(denoiser, 인코더)이라 비율로 줄입니다: 두 그룹 모두 자기 시작값의 lr_min_ratio까지 cosine.
        model.unfreeze_encoder(a.encoder_lr_ratio)
        r = a.lr_min_ratio
        model.lr_scheduler = partial(torch.optim.lr_scheduler.LambdaLR,
                                     lr_lambda=lambda e: r + (1 - r) * 0.5 * (1 + math.cos(math.pi * e / a.epochs)))
    geo_on = a.w_point > 0 or a.w_pen > 0 or a.geo_monitor
    if geo_on:
        model.set_geo(w_point=a.w_point, w_pen=a.w_pen, monitor=a.geo_monitor, pen_margin_mm=a.pen_margin_mm,
                      pen_band_mm=a.pen_band_mm, tweight=a.geo_tweight)
    n_param = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)

    exclude = gt_floating_sets(a.drop_gap_mm, 'train', a.gt_audit) if a.drop_gap_mm > 0 else None
    aug = {'mirror': a.aug_mirror, 'partial': a.aug_partial, 'keep': tuple(float(x) for x in a.aug_keep.split(',')),
           'partial_mode': a.aug_partial_mode}
    train_ds = BiteGarfDataset('train', a.num_points, cfg={'split_csv': train_split}, cut_prob=a.cut_prob, limit=a.limit, exclude=exclude, aug=aug)
    if a.clean_v1:
        from bitedata.quality import GAPS
        train_ds.n_excluded = GAPS["train"]
    dl = torch.utils.data.DataLoader(train_ds, batch_size=a.batch_size, shuffle=True, num_workers=a.num_workers,
                                     collate_fn=collate, pin_memory=True, drop_last=True,
                                     persistent_workers=a.num_workers > 0)

    bite = {'points_dir': POINTS_DIR, 'split_csv': SPLIT_CSV, 'rot_mode': 'so3', 'max_deg': 15.0, 'trans_mm': 10.0,
            'scale_mm': SCALE_MM, 'pose_seed': 0, 'limit': a.val_limit}
    tb = TensorBoardLogger(os.path.join(a.runs_dir, 'LOG'), name=a.exp_name, version='', default_hp_metric=False)
    monitor = ValMonitor(make_predict_batch(model, a.num_steps), log_dir, bite, a.num_points, subset=a.val_subset,
                         n_vis=a.n_vis, batch_size=a.val_batch_size, writer=tb.experiment, logger=logging.getLogger('test'))
    monitor_raw = None
    if a.ema > 0:
        raw_dir = os.path.join(log_dir, 'raw')
        os.makedirs(raw_dir, exist_ok=True)
        monitor_raw = ValMonitor(make_predict_batch(model, a.num_steps), raw_dir, bite, a.num_points, subset=a.val_subset,
                                 n_vis=2, batch_size=a.val_batch_size, writer=None, logger=logging.getLogger('test_raw'))
        # bitedata.monitor.ValMonitor는 방향이 뒤집힌 대표 세트를 최대 2개 먼저 고르므로 n_vis가 2보다 작으면 음수 크기 오류
    conf = {'bite': bite, 'flags': dict(vars(a), model='GARF', n_param=n_param, n_trainable=n_train,
                                        feature_path=feature_ckpt or enc_src, init_path=init_ckpt,
                                        train_sets=len(train_ds), steps_per_epoch=len(dl),
                                        train_excluded=train_ds.n_excluded, val_seed_used=val_seed)}
    with open(conf_path, 'w', encoding='utf-8') as fp:
        json.dump(conf, fp, ensure_ascii=False, indent=1)
    log.info(f'GARF 파라미터 {n_param / 1e6:.1f}M (학습 {n_train / 1e6:.1f}M), train {len(train_ds)}세트, epoch당 {len(dl)} step, '
             f'val {len(monitor.sets)}세트, 인코더 {"이어 학습" if a.resume else enc_src}'
             f'{"" if a.encoder_lr_ratio is None else f" (학습함, 학습률 ×{a.encoder_lr_ratio})"}, denoiser 시작 {"이어 학습 " + last_ck if a.resume else init_ckpt}')
    if a.clean_v1 or exclude is not None or train_ds.aug or geo_on or a.ema > 0:
        log.info(f'T-015 선택: train 제외 {train_ds.n_excluded}세트(gap>{0.5 if a.clean_v1 else a.drop_gap_mm}mm), 증강 {train_ds.aug}, '
                 f'기하 손실 {model.geo}, EMA {a.ema or "끔"}, 검증 seed {val_seed}')

    best_path = os.path.join(ck_dir, 'best.json')
    best_raw_path = os.path.join(ck_dir, 'best_raw.json')

    class BiteCallback(L.Callback):
        def __init__(self):
            self.best = json.load(open(best_path))['rmse_median'] if os.path.exists(best_path) else math.inf
            self.best_raw = json.load(open(best_raw_path))['rmse_median'] if os.path.exists(best_raw_path) else math.inf
            self.ema = None             # EMA 가중치 (float32, model.parameters() 순서)
            self.ema_loaded = None

        # ---- EMA (T-015)
        def state_dict(self):
            return {'ema': [t.cpu() for t in self.ema]} if self.ema is not None else {}

        def load_state_dict(self, state):
            self.ema_loaded = state.get('ema')

        def on_train_start(self, trainer, pl):
            if a.ema > 0:
                params = list(pl.parameters())
                if self.ema_loaded is not None:
                    self.ema = [t.to(p.device, torch.float32) for t, p in zip(self.ema_loaded, params)]
                else:
                    self.ema = [p.detach().float().clone() for p in params]

        def _swap(self, pl):
            with torch.no_grad():
                for p, e in zip(pl.parameters(), self.ema):
                    tmp = p.detach().float().clone()
                    p.copy_(e)
                    e.copy_(tmp)

        def on_train_epoch_start(self, trainer, pl):
            self.t0, self.losses, self.n_nan = time.time(), [], 0
            torch.cuda.reset_peak_memory_stats()

        def on_train_batch_end(self, trainer, pl, outputs, batch, batch_idx):
            if self.ema is not None:
                with torch.no_grad():
                    params = [p.detach().float() for p in pl.parameters()]
                    torch._foreach_lerp_(self.ema, params, 1.0 - a.ema)
            loss = float(outputs['loss']) if isinstance(outputs, dict) else float(outputs)
            if math.isfinite(loss):
                self.losses.append(loss)
            else:
                self.n_nan += 1
            if batch_idx % a.step_log_every == 0:
                log.info(f'Epoch {trainer.current_epoch} Step {batch_idx} Loss: {loss:.4f}')

        def _run_monitor(self, mon, pl, epoch):
            state = (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all())
            torch.manual_seed(val_seed)
            pl.eval()
            try:
                return mon.run(epoch)
            finally:
                pl.train()
                random.setstate(state[0]); np.random.set_state(state[1])
                torch.set_rng_state(state[2]); torch.cuda.set_rng_state_all(state[3])

        def _validate(self, trainer, pl, epoch):
            if self.ema is not None:            # 원 가중치 먼저 (best_raw), 그 뒤 EMA로 바꿔 검증·best 선택
                out = self._run_monitor(monitor_raw, pl, epoch)
                r = out.get('rmse_median', math.nan)
                if math.isfinite(r) and r < self.best_raw:
                    self.best_raw = r
                    trainer.save_checkpoint(os.path.join(ck_dir, 'best_raw.ckpt'))
                    json.dump({'epoch': epoch, 'rmse_median': r, 'rot_median': out.get('rot_median')},
                              open(best_raw_path, 'w'))
                    log.info(f'best_raw 갱신: epoch {epoch}, 원 가중치 검증 RMSE 중앙값 {r:.3f}mm → best_raw.ckpt')
                self._swap(pl)
            try:
                out = self._run_monitor(monitor, pl, epoch)
                r = out.get('rmse_median', math.nan)
                if math.isfinite(r) and r < self.best:
                    self.best = r
                    trainer.save_checkpoint(os.path.join(ck_dir, 'best.ckpt'))
                    json.dump({'epoch': epoch, 'rmse_median': r, 'rot_median': out.get('rot_median'),
                               'weights': 'ema' if self.ema is not None else 'raw'}, open(best_path, 'w'))
                    log.info(f'best 갱신: epoch {epoch}, 검증 RMSE 중앙값 {r:.3f}mm → best.ckpt'
                             f'{" (EMA 가중치)" if self.ema is not None else ""}')
            finally:
                if self.ema is not None:
                    self._swap(pl)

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
            if pl.geo_log:
                g = {k: float(np.mean([x[k] for x in pl.geo_log])) for k in pl.geo_log[0]}
                pl.geo_log.clear()
                for k, v in g.items():
                    w.add_scalar(f'train_geo/{k}', v, e)
                log.info('[geo] epoch {}: '.format(e) + ', '.join(f'{k} {v:.4g}' for k, v in g.items()))
            if e == 0 or (e + 1) % a.val_every == 0 or e + 1 == a.epochs:
                self._validate(trainer, pl, e)
            trainer.save_checkpoint(last_ck)
            if a.save_every and (e + 1) % a.save_every == 0:
                trainer.save_checkpoint(os.path.join(ck_dir, f'epoch_{e:04d}.ckpt'))

    cb = BiteCallback()
    trainer = L.Trainer(
        accelerator='gpu', devices=1, max_epochs=a.epochs, precision=a.precision,
        gradient_clip_val=a.clip if a.clip > 0 else None, accumulate_grad_batches=a.accumulate,
        logger=[tb, CSVLogger(os.path.join(a.runs_dir, 'LOG'), name=a.exp_name, version='csv')],
        callbacks=[cb], enable_checkpointing=False, limit_val_batches=0, num_sanity_val_steps=0,
        log_every_n_steps=a.step_log_every, enable_progress_bar=False, default_root_dir=log_dir)
    trainer.fit(model, train_dataloaders=dl, ckpt_path=last_ck if a.resume else None)
    log.info(f'학습 끝. best 검증 RMSE 중앙값 {cb.best:.3f}mm')


if __name__ == '__main__':
    main()
