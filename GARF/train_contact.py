"""GARF 1단계: 교합 접촉면 인식 사전학습 (원본의 fracture-aware pretraining 자리).

인코더(PTv3)가 턱 하나만 보고 '상대 턱과 맞닿을 점'(정답 교합에서 상대 턱까지 < --contact_mm)을 찾도록 학습합니다.
모델·손실·지표는 upstream FracSeg 그대로(dice loss, 정확도·재현율·정밀도·F1)이고 데이터만 bite로 바꿉니다.

실행 (저장소 최상위에서, garf 환경):
  python GARF/train_contact.py --exp_name contact_pub --epochs 100 --init_ckpt public    # 공개 GARF 인코더에서 시작
  python GARF/train_contact.py --exp_name contact_scratch --epochs 100 --init_ckpt none  # 처음부터
  python GARF/train_contact.py --exp_name smoke_c --epochs 2 --limit 40 --val_limit 16   # 짧은 시험
  끊겼을 때: 같은 명령에 --resume

- 데이터: train 세트마다 매번 새 자세(턱마다 SO(3) 회전, ±10mm 이동), base 컷 50%, 턱당 --num_points점. 검증은 고정 자세.
- 체크포인트(runs/saved_model/{exp}/): last.ckpt, best.ckpt(검증 F1 최대). 2단계 train_bite.py --feature_ckpt로 넘깁니다.
- 로그: runs/LOG/{exp}/ (tensorboard: train/*, val/*, sys/*; log.txt, contact_config.json)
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from garf_common import RUNS_DIR, WEIGHTS_DIR, BiteGarfDataset, build_frac_seg, collate  # noqa: E402

import torch  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp_name', required=True)
    ap.add_argument('--runs_dir', default=RUNS_DIR)
    ap.add_argument('--init_ckpt', default='public', help="public(공개 GARF.ckpt의 인코더) | none | 파일 경로")
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--batch_size', type=int, default=32)
    ap.add_argument('--lr', type=float, default=1e-4, help='upstream frac_seg와 같음')
    ap.add_argument('--lr_min_ratio', type=float, default=0.05)
    ap.add_argument('--num_points', type=int, default=2500)
    ap.add_argument('--contact_mm', type=float, default=2.0)
    ap.add_argument('--cut_prob', type=float, default=0.5)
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
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s: %(message)s',
                        handlers=[logging.FileHandler(os.path.join(log_dir, 'log.txt')), logging.StreamHandler()])
    log = logging.getLogger('contact')
    last_ck = os.path.join(ck_dir, 'last.ckpt')
    if a.resume and not os.path.exists(last_ck):
        sys.exit(f'이어 학습할 체크포인트가 없습니다: {last_ck}')

    L.seed_everything(a.seed, workers=True, verbose=False)
    init = {'public': os.path.join(WEIGHTS_DIR, 'GARF.ckpt'), 'none': None}.get(a.init_ckpt, a.init_ckpt)
    model, _ = build_frac_seg(init_ckpt=None if a.resume else init)
    model.optimizer = partial(torch.optim.AdamW, lr=a.lr, weight_decay=1e-5)
    model.lr_scheduler = partial(torch.optim.lr_scheduler.CosineAnnealingLR, T_max=a.epochs, eta_min=a.lr * a.lr_min_ratio)

    train_ds = BiteGarfDataset('train', a.num_points, cut_prob=a.cut_prob, contact_mm=a.contact_mm, limit=a.limit)
    val_ds = BiteGarfDataset('val', a.num_points, cut_prob=0.5, contact_mm=a.contact_mm, limit=a.val_limit)
    dl_kw = dict(num_workers=a.num_workers, collate_fn=collate, pin_memory=True, persistent_workers=a.num_workers > 0)
    train_dl = torch.utils.data.DataLoader(train_ds, batch_size=a.batch_size, shuffle=True, drop_last=True, **dl_kw)
    val_dl = torch.utils.data.DataLoader(val_ds, batch_size=a.batch_size, shuffle=False, **dl_kw)

    n_param = sum(p.numel() for p in model.parameters())
    with open(os.path.join(log_dir, 'contact_config.json'), 'w', encoding='utf-8') as fp:
        json.dump(dict(vars(a), init_path=init, n_param=n_param, train_sets=len(train_ds), val_sets=len(val_ds),
                       steps_per_epoch=len(train_dl)), fp, ensure_ascii=False, indent=1)
    log.info(f'1단계 FracSeg {n_param / 1e6:.1f}M, train {len(train_ds)}세트, val {len(val_ds)}세트, '
             f'epoch당 {len(train_dl)} step, 접촉 기준 {a.contact_mm}mm, 시작 {"이어 학습" if a.resume else init}')

    tb = TensorBoardLogger(os.path.join(a.runs_dir, 'LOG'), name=a.exp_name, version='', default_hp_metric=False)

    class EpochLog(L.Callback):
        def on_train_epoch_start(self, trainer, pl):
            self.t0 = time.time()
            torch.cuda.reset_peak_memory_stats()

        def on_train_epoch_end(self, trainer, pl):
            e, m = trainer.current_epoch, trainer.callback_metrics
            sec, peak = time.time() - self.t0, torch.cuda.max_memory_allocated() / 1e9
            lr = trainer.optimizers[0].param_groups[0]['lr']
            tb.experiment.add_scalar('sys/epoch_sec', sec, e)
            tb.experiment.add_scalar('sys/gpu_peak_gb', peak, e)
            tb.experiment.add_scalar('sys/lr', lr, e)
            loss = float(m.get('train/loss', math.nan))
            log.info(f'[train] epoch {e}: 손실(마지막 step) {loss:.4f}, lr {lr:.2e}, {sec:.0f}s, GPU 최대 {peak:.1f}GB')

        def on_validation_epoch_end(self, trainer, pl):
            if trainer.sanity_checking:
                return
            m = trainer.callback_metrics
            g = lambda k: float(m.get(k, math.nan))  # noqa: E731
            log.info(f'[val] epoch {trainer.current_epoch}: dice 손실 {g("val/loss_epoch"):.4f}, F1 {g("val/coarse_seg_f1"):.4f}, '
                     f'정밀도 {g("val/coarse_seg_precision"):.4f}, 재현율 {g("val/coarse_seg_recall"):.4f}')

    best = ModelCheckpoint(dirpath=ck_dir, filename='best', monitor='val/coarse_seg_f1', mode='max', save_top_k=1,
                           save_last=True, enable_version_counter=False)
    trainer = L.Trainer(accelerator='gpu', devices=1, max_epochs=a.epochs, precision=a.precision, logger=tb,
                        callbacks=[best, EpochLog()], check_val_every_n_epoch=a.val_every, num_sanity_val_steps=0,
                        log_every_n_steps=20, enable_progress_bar=False, default_root_dir=log_dir)
    trainer.fit(model, train_dataloaders=train_dl, val_dataloaders=val_dl, ckpt_path=last_ck if a.resume else None)
    log.info(f'학습 끝. best 검증 F1 {float(best.best_model_score or math.nan):.4f} → {best.best_model_path}')


if __name__ == '__main__':
    main()
