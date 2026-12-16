"""RPF 1단계: 교합 접촉면 인식 사전학습 (원본의 overlap-aware encoder pretraining 자리).

인코더(PTv3) + 겹침 예측 head가 점마다 '정답 교합에서 상대 턱과 맞닿을 점'(상대 턱까지 < --contact_mm)인지 맞힙니다.
모델·손실(BCE)·지표(정확도·재현율·정밀도·F1)는 upstream PointCloudEncoder 그대로이고, 데이터와 정답 라벨만 bite로 바꿉니다.
라벨은 GARF 1단계와 같은 정의(data/garf/contact_v1, GARF/make_contact_labels.py)입니다.

실행 (저장소 최상위에서, rpf 환경):
  python RPF/train_contact.py --exp_name contact_rpf --epochs 200 --batch_size 32   # 공개 1단계 가중치에서 시작
  python RPF/train_contact.py --exp_name smoke_c --epochs 2 --limit 40 --val_limit 16   # 짧은 시험
  끊겼을 때: 같은 명령에 --resume
그다음 2단계: python RPF/train_bite.py --exp_name ... --encoder_ckpt runs/saved_model/contact_rpf/best.ckpt

- 데이터: 2단계와 같은 HDF5·증강 (train 세트 × full·cut, 턱당 --num_points점, 전역 회전 + 상악 추가 회전, 크기 ×U(0.75,1.25)).
  검증은 val 세트 × full·cut, 세트마다 난수를 고정해 매번 같은 자세·같은 점.
- 시작 가중치: 공개 RPF_base_pretrain_ep600.ckpt (인코더 + head, 일반 물체의 겹침 예측으로 학습됨).
- 최적화: AdamW(weight decay 1e-5, upstream과 같음) lr --lr → cosine 5%, gradient clip 1.0, 16-bit 혼합 정밀도.
- 체크포인트(runs/saved_model/{exp}/): last.ckpt(매 epoch), best.ckpt(검증 F1 최대).
- 로그: runs/LOG/{exp}/ (tensorboard: train/*, val/*, sys/*; log.txt, contact_config.json).
  설정 파일 이름을 bite_config.json으로 하지 않는 이유: 3D 뷰어가 그 파일이 있는 폴더를 2단계 실험으로 읽습니다.
"""
import argparse
import json
import logging
import math
import os
import sys
import time
from functools import partial

from rpf_common import CONTACT_DIR, H5_PATH, PRETRAINED_ENC, RUNS_DIR, build_encoder, make_dataset_class, worker_init_fn

import numpy as np
import torch

VAL_SEED = 1_000_000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp_name', required=True)
    ap.add_argument('--runs_dir', default=RUNS_DIR)
    ap.add_argument('--h5', default=H5_PATH)
    ap.add_argument('--contact_dir', default=CONTACT_DIR)
    ap.add_argument('--init_ckpt', default=PRETRAINED_ENC, help="시작 가중치 ('none'이면 무작위 초기화)")
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--batch_size', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1e-4, help='upstream 1단계와 같음')
    ap.add_argument('--lr_min_ratio', type=float, default=0.05)
    ap.add_argument('--num_points', type=int, default=2500)
    ap.add_argument('--contact_mm', type=float, default=2.0)
    ap.add_argument('--scale_jitter', type=float, default=0.25)
    ap.add_argument('--precision', default='16-mixed')
    ap.add_argument('--num_workers', type=int, default=8)
    ap.add_argument('--val_every', type=int, default=5)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--val_limit', type=int, default=0)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()

    import lightning as L
    from lightning.pytorch.callbacks import ModelCheckpoint
    from lightning.pytorch.loggers import TensorBoardLogger

    log_dir = os.path.join(a.runs_dir, 'LOG', a.exp_name)
    ck_dir = os.path.join(a.runs_dir, 'saved_model', a.exp_name)
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(ck_dir, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s',
                        handlers=[logging.FileHandler(os.path.join(log_dir, 'log.txt')), logging.StreamHandler()])
    log = logging.getLogger('contact')
    last_ck = os.path.join(ck_dir, 'last.ckpt')
    if a.resume and not os.path.exists(last_ck):
        sys.exit(f'이어 학습할 체크포인트가 없습니다: {last_ck}')

    L.seed_everything(a.seed, workers=True, verbose=False)
    model, _ = build_encoder(None if (a.resume or a.init_ckpt == 'none') else a.init_ckpt)
    model.optimizer = partial(torch.optim.AdamW, lr=a.lr, weight_decay=1e-5)
    model.lr_scheduler = partial(torch.optim.lr_scheduler.CosineAnnealingLR, T_max=a.epochs, eta_min=a.lr * a.lr_min_ratio)
    n_param = sum(p.numel() for p in model.parameters())

    DS = make_dataset_class()
    jit = (1 - a.scale_jitter, 1 + a.scale_jitter) if a.scale_jitter > 0 else None
    kw = dict(num_points_to_sample=2 * a.num_points, contact_dir=a.contact_dir, contact_mm=a.contact_mm)
    train_ds = DS('train', a.h5, random_scale_range=jit, limit_sets=a.limit, **kw)
    val_ds = DS('val', a.h5, limit_sets=a.val_limit, fixed_seed=VAL_SEED, **kw)
    dl_kw = dict(num_workers=a.num_workers, worker_init_fn=worker_init_fn, pin_memory=True,
                 persistent_workers=a.num_workers > 0)
    train_dl = torch.utils.data.DataLoader(train_ds, batch_size=a.batch_size, shuffle=True, drop_last=True, **dl_kw)
    val_dl = torch.utils.data.DataLoader(val_ds, batch_size=a.batch_size, shuffle=False, **dl_kw)

    with open(os.path.join(log_dir, 'contact_config.json'), 'w', encoding='utf-8') as fp:
        json.dump(dict(vars(a), n_param=n_param, train_fragments=len(train_ds), val_fragments=len(val_ds),
                       steps_per_epoch=len(train_dl)), fp, ensure_ascii=False, indent=1)
    log.info(f'1단계 인코더 {n_param / 1e6:.1f}M, train 조각 {len(train_ds)}, val 조각 {len(val_ds)}, '
             f'epoch당 {len(train_dl)} step, 접촉 기준 {a.contact_mm}mm, 시작 {"이어 학습 " + last_ck if a.resume else a.init_ckpt}')

    tb = TensorBoardLogger(os.path.join(a.runs_dir, 'LOG'), name=a.exp_name, version='', default_hp_metric=False)

    class EpochLog(L.Callback):
        def on_train_epoch_start(self, trainer, pl):
            self.t0, self.losses, self.n_bad = time.time(), [], 0
            torch.cuda.reset_peak_memory_stats()

        def on_train_batch_end(self, trainer, pl, outputs, batch, batch_idx):
            loss = outputs['loss'] if isinstance(outputs, dict) else outputs
            loss = float(loss) if loss is not None else math.nan    # upstream training_step은 오류가 나면 None
            if math.isfinite(loss):
                self.losses.append(loss)
            else:
                self.n_bad += 1

        def on_train_epoch_end(self, trainer, pl):
            e = trainer.current_epoch
            sec, peak = time.time() - self.t0, torch.cuda.max_memory_allocated() / 1e9
            lr = trainer.optimizers[0].param_groups[0]['lr']
            mean = float(np.mean(self.losses)) if self.losses else math.nan
            w = tb.experiment
            w.add_scalar('train_epoch/loss', mean, e)
            w.add_scalar('sys/epoch_sec', sec, e)
            w.add_scalar('sys/gpu_peak_gb', peak, e)
            w.add_scalar('sys/lr', lr, e)
            w.add_scalar('sys/train_bad_steps', self.n_bad, e)
            log.info(f'[train] epoch {e}: 손실 {mean:.4f}, lr {lr:.2e}, {sec:.0f}s, GPU 최대 {peak:.1f}GB')
            if self.n_bad:
                log.warning(f'[train] epoch {e}: 손실이 없거나 NaN인 step {self.n_bad}개')

        def on_validation_epoch_end(self, trainer, pl):
            if trainer.sanity_checking or trainer.state.fn != 'fit':
                return
            m = trainer.callback_metrics
            g = lambda k: float(m.get(k, math.nan))  # noqa: E731
            log.info(f'[val] epoch {trainer.current_epoch}: F1 {g("val/f1"):.4f}, 정밀도 {g("val/precision"):.4f}, '
                     f'재현율 {g("val/recall"):.4f}, 정확도 {g("val/accuracy"):.4f}')

    best = ModelCheckpoint(dirpath=ck_dir, filename='best', monitor='val/f1', mode='max', save_top_k=1,
                           save_last=True, enable_version_counter=False)
    trainer = L.Trainer(accelerator='gpu', devices=1, max_epochs=a.epochs, precision=a.precision, logger=tb,
                        gradient_clip_val=1.0, callbacks=[best, EpochLog()], check_val_every_n_epoch=a.val_every,
                        num_sanity_val_steps=0, log_every_n_steps=20, enable_progress_bar=False, default_root_dir=log_dir)
    if not a.resume:
        r = trainer.validate(model, val_dl, verbose=False)[0]    # 출발점 (학습 전)
        log.info(f'[val] 학습 전: F1 {r.get("val/f1", math.nan):.4f}, 정밀도 {r.get("val/precision", math.nan):.4f}, '
                 f'재현율 {r.get("val/recall", math.nan):.4f}')
    trainer.fit(model, train_dataloaders=train_dl, val_dataloaders=val_dl, ckpt_path=last_ck if a.resume else None)
    log.info(f'학습 끝. best 검증 F1 {float(best.best_model_score or math.nan):.4f} → {best.best_model_path}')


if __name__ == '__main__':
    main()
