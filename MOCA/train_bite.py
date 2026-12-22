"""MOCA(대체 인코더) 교합 학습 래퍼 (T-014). 원본 Lightning 모듈(moca.modeling.MOCA)과 원본 collate를 그대로 씁니다.

실행 (레포 루트, moca 환경):
  python MOCA/train_bite.py --exp_name e003_ft --init moca --epochs 150 --batch_size 64 --lr 1e-4
  python MOCA/train_bite.py --exp_name e004_scratch --init scratch ...       # 같은 고정 인코더, Flow 무작위
  끊겼을 때: 같은 명령에 --resume (last.ckpt에서 optimizer·epoch까지 이어감)

- 데이터: split_v1 train, 세트마다 매 epoch 새 버전(full/cut 반반)·표면 점·토큰·자세(moca_bite.BiteMocaDataset).
- 검증: bitedata.monitor.ValMonitor (val 고정 자세 pose_seed 0, full/cut 반씩, 공통 지표). 잡음 seed 0 고정.
  best.ckpt = 검증 RMSE 중앙값 최소. RPF·BiTr 래퍼와 같은 선택 규칙입니다.
- 저장: runs/saved_model/{exp}/last.ckpt(매 epoch), best.ckpt, epoch_XXXX.ckpt(--save_every마다)
- 로거: CSV + TensorBoard(runs/LOG/{exp}). wandb는 쓰지 않습니다.
"""
import argparse
import datetime
import json
import logging
import os
import subprocess
import sys
import time
from functools import partial

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import moca_bite as mb  # noqa: E402

KST = datetime.timezone(datetime.timedelta(hours=9))


def now():
    return datetime.datetime.now(KST).strftime('%Y-%m-%d %H:%M:%S KST')


def git_info():
    def run(*cmd, cwd=mb.REPO_ROOT):
        try:
            return subprocess.check_output(cmd, cwd=cwd, stderr=subprocess.DEVNULL).decode().strip()
        except Exception:
            return 'UNKNOWN'
    return {'repo_head': run('git', 'rev-parse', 'HEAD'), 'repo_dirty': run('git', 'status', '--short', 'MOCA'),
            'moca_upstream': run('git', 'rev-parse', 'HEAD', cwd=mb.UPSTREAM),
            'rpf_upstream': run('git', 'rev-parse', 'HEAD', cwd=mb.RPF_UPSTREAM)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp_name', required=True)
    ap.add_argument('--init', default='moca', help='moca | scratch | 체크포인트 경로(가중치만)')
    ap.add_argument('--epochs', type=int, default=150)
    ap.add_argument('--batch_size', type=int, default=64)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--sched', default='cosine', help='cosine | const')
    ap.add_argument('--warmup_epochs', type=int, default=2)
    ap.add_argument('--min_lr_frac', type=float, default=0.05)
    ap.add_argument('--weight_decay', type=float, default=1e-6)
    ap.add_argument('--same_object_weight', type=float, default=None, help='None이면 원본 0.01')
    ap.add_argument('--encoder_trainable', action='store_true')
    ap.add_argument('--no_zero_local', action='store_true')
    ap.add_argument('--encoder_ckpt', default='', help='PTv3 가중치를 읽을 RPF 체크포인트 (기본: 공개 RPF_base_full_anchorfree)')
    ap.add_argument('--anchor', default='none', help='none(원본 anchor-free) | lower(하악 고정)')
    ap.add_argument('--min_tokens', type=int, default=192, help='턱당 토큰 하한 (원본 192)')
    ap.add_argument('--canon', default='none', help='none(부품 무작위 회전) | normal(턱 평균 법선을 ±y로, y축 둘레만 무작위)')
    ap.add_argument('--limit', type=int, default=0, help='train 앞에서 몇 세트만')
    ap.add_argument('--val_limit', type=int, default=0, help='val 앞에서 몇 세트만 (파일럿)')
    ap.add_argument('--val_subset', default='val', help='val | train (과적합 검사: 학습 세트를 고정 자세로 평가)')
    ap.add_argument('--val_every', type=int, default=5)
    ap.add_argument('--val_steps', type=int, default=20)
    ap.add_argument('--val_batch', type=int, default=32)
    ap.add_argument('--save_every', type=int, default=25)
    ap.add_argument('--last_every', type=int, default=1, help='last.ckpt 저장 간격 (epoch)')
    ap.add_argument('--num_workers', type=int, default=8)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--runs_dir', default=mb.RUNS_DIR)
    ap.add_argument('--repeat', type=int, default=1, help='작은 train 부분집합을 epoch 안에서 반복 (과적합 검사)')
    ap.add_argument('--clean_v1', action='store_true', help='T-020 정제 train 사용, val/test 유지')
    ap.add_argument('--contact_w', type=float, default=0.0, help='맞물림 거리 손실 가중 (0 = 끔, E026)')
    ap.add_argument('--contact_band', type=float, default=3.0, help='맞물림 쌍: 정답 거리 < 이 값(mm)')
    ap.add_argument('--contact_knn', type=int, default=4, help='맞물림 쌍: 상악 토큰마다 가까운 하악 토큰 수')
    ap.add_argument('--encoder_lr_ratio', type=float, default=0.1, help='--encoder_trainable일 때 인코더 학습률 배율 (GARF와 같음)')
    ap.add_argument('--encoder_grad_ckpt', action='store_true', help='인코더 학습 시 기울기 체크포인트 (메모리 절약)')
    ap.add_argument('--accum', type=int, default=1, help='기울기 누적 배치 수 (배치를 줄일 때 실효 배치 유지)')
    a = ap.parse_args()
    from bitedata.quality import training_split
    train_split = training_split(a)

    import lightning as L
    import torch
    from lightning.pytorch.loggers import CSVLogger, TensorBoardLogger
    from bitedata import POINTS_DIR, SCALE_MM, SPLIT_CSV
    from bitedata.monitor import ValMonitor

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    log_dir = os.path.join(a.runs_dir, 'LOG', a.exp_name)
    ck_dir = os.path.join(a.runs_dir, 'saved_model', a.exp_name)
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(ck_dir, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
                        handlers=[logging.FileHandler(os.path.join(log_dir, 'train.log')), logging.StreamHandler()])
    log = logging.getLogger('bite')
    last = os.path.join(ck_dir, 'last.ckpt')
    resume = a.resume and os.path.exists(last)
    if not resume:
        L.seed_everything(a.seed, workers=True, verbose=False)

    opt = mb.apply_flags(vars(a))
    log.info(f'실험 옵션: {opt}')
    model, cfg, info = mb.build_model('scratch' if resume else a.init, zero_local=not a.no_zero_local,
                                      rpf_ckpt=a.encoder_ckpt or None, encoder_trainable=a.encoder_trainable,
                                      same_object_weight=a.same_object_weight)
    mb.ENCODER_GRAD_CKPT = bool(a.encoder_grad_ckpt)
    if a.contact_w > 0:
        mb.install_contact_loss(model, a.contact_w, a.contact_band, a.contact_knn)
    adamw = partial(torch.optim.AdamW, lr=a.lr, betas=(0.95, 0.999), weight_decay=a.weight_decay, eps=1e-8)
    if a.encoder_trainable:
        def make_opt(params):          # 인코더만 학습률 × encoder_lr_ratio (LambdaLR은 묶음별 비율을 유지)
            enc = [p for n, p in model.named_parameters() if n.startswith('feature_extractor.')]
            ids = {id(p) for p in enc}
            rest = [p for p in model.parameters() if id(p) not in ids]
            return adamw([{'params': rest}, {'params': enc, 'lr': a.lr * a.encoder_lr_ratio}])
        model.optimizer = make_opt
    else:
        model.optimizer = adamw
    if a.sched == 'cosine':
        def lr_lambda(ep):
            if ep < a.warmup_epochs:
                return (ep + 1) / (a.warmup_epochs + 1)
            prog = (ep - a.warmup_epochs) / max(1, a.epochs - a.warmup_epochs)
            return a.min_lr_frac + (1 - a.min_lr_frac) * 0.5 * (1 + np.cos(np.pi * min(prog, 1.0)))
        model.lr_scheduler = partial(torch.optim.lr_scheduler.LambdaLR, lr_lambda=lr_lambda)
    else:
        model.lr_scheduler = None
    n_train_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    bite_cfg = {'points_dir': POINTS_DIR, 'split_csv': SPLIT_CSV, 'rot_mode': 'so3', 'max_deg': 15.0,
                'trans_mm': 10.0, 'scale_mm': SCALE_MM, 'pose_seed': 0, 'limit': a.val_limit}
    run_info = {'flags': vars(a), 'bite': bite_cfg, 'init_info': info, 'n_train_params': n_train_params,
                'n_surf': mb.N_SURF, 'token_rule': [mb.LATENTS_PER_M2, mb.MIN_TOKENS, mb.MAX_TOKENS],
                'model_overrides': {'structural_heads': dict(cfg.model.structural_heads),
                                    'unified_training': dict(cfg.model.unified_training),
                                    'prior_std': cfg.model.prior_std, 'timestep_sampling': cfg.model.timestep_sampling},
                'git': git_info(), 'gpu': torch.cuda.get_device_name(0), 'start': now(), 'resume': resume}
    cfg_path = os.path.join(log_dir, 'bite_config.json')
    if not resume or not os.path.exists(cfg_path):
        json.dump(run_info, open(cfg_path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)
    else:
        with open(os.path.join(log_dir, 'resume_history.jsonl'), 'a', encoding='utf-8') as fp:
            fp.write(json.dumps({'time': now(), 'flags': vars(a)}, ensure_ascii=False, default=str) + '\n')
    log.info(f'[{a.exp_name}] {info} 학습 파라미터 {n_train_params / 1e6:.1f}M, resume={resume}')

    class DM(L.LightningDataModule):
        def __init__(self):
            super().__init__()
            self.structural_targets_config = {}

        def train_dataloader(self):
            ds = mb.BiteMocaDataset('train', split_csv=train_split, limit=a.limit)
            if a.repeat > 1:
                ds.sets = ds.sets * a.repeat
            return torch.utils.data.DataLoader(
                ds, batch_size=a.batch_size, shuffle=True, drop_last=len(ds) >= a.batch_size,
                num_workers=a.num_workers, persistent_workers=a.num_workers > 0,
                collate_fn=mb.make_collate(self.structural_targets_config))

    areas = mb.load_areas()

    class BiteCallback(L.Callback):
        def __init__(self):
            self.monitor = None
            self.best = float('inf')
            bj = os.path.join(ck_dir, 'best.json')
            if resume and os.path.exists(bj):
                self.best = json.load(open(bj))['rmse_median']
            self.t_epoch = None

        def on_train_start(self, trainer, pl_module):
            tb = trainer.loggers[1].experiment
            self.monitor = ValMonitor(mb.make_predict_batch(pl_module, areas, SCALE_MM, steps=a.val_steps),
                                      log_dir, bite_cfg, mb.N_SURF, subset=a.val_subset, batch_size=a.val_batch,
                                      writer=tb, logger=log)

        def on_train_epoch_start(self, trainer, pl_module):
            self.t_epoch = time.time()
            torch.cuda.reset_peak_memory_stats()

        def on_train_epoch_end(self, trainer, pl_module):
            ep = trainer.current_epoch + 1        # 끝낸 epoch 수
            sec = time.time() - self.t_epoch
            peak = torch.cuda.max_memory_allocated() / 2 ** 30
            m = trainer.callback_metrics
            log.info(f'epoch {ep}/{a.epochs}: loss {float(m.get("train/loss", float("nan"))):.4f} '
                     f'flow {float(m.get("train/loss_flow", float("nan"))):.4f} lr {trainer.optimizers[0].param_groups[0]["lr"]:.2e} '
                     f'{sec:.0f}s peak {peak:.1f}GB')
            tb = trainer.loggers[1].experiment
            tb.add_scalar('sys/epoch_sec', sec, ep)
            tb.add_scalar('sys/peak_gb', peak, ep)
            if ep % a.last_every == 0 or ep == a.epochs:
                trainer.save_checkpoint(last)
            if a.save_every and ep % a.save_every == 0:
                trainer.save_checkpoint(os.path.join(ck_dir, f'epoch_{ep:04d}.ckpt'))
            if ep % a.val_every == 0 or ep == a.epochs:
                pl_module.eval()
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    torch.manual_seed(0)
                    out = self.monitor.run(ep)
                pl_module.train()
                pl_module._freeze_encoder()
                r = out.get('rmse_median', float('nan'))
                if np.isfinite(r) and r < self.best:
                    self.best = r
                    trainer.save_checkpoint(os.path.join(ck_dir, 'best.ckpt'))
                    json.dump({'epoch': ep, **{k: float(v) for k, v in out.items()}, 'time': now()},
                              open(os.path.join(ck_dir, 'best.json'), 'w'), indent=1)
                    log.info(f'best 갱신: epoch {ep} RMSE 중앙값 {r:.3f}mm')

        def on_train_end(self, trainer, pl_module):
            done = {'end': now(), 'best_rmse_median': self.best, 'epochs_done': trainer.current_epoch}
            json.dump(done, open(os.path.join(log_dir, 'run_end.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

    loggers = [CSVLogger(log_dir, name='', version=''), TensorBoardLogger(log_dir, name='', version='')]
    trainer = L.Trainer(accelerator='gpu', devices=1, precision='16-mixed', max_epochs=a.epochs,
                        gradient_clip_val=0.5, logger=loggers, callbacks=[BiteCallback()], accumulate_grad_batches=a.accum,
                        enable_checkpointing=False, limit_val_batches=0, num_sanity_val_steps=0,
                        log_every_n_steps=10, enable_progress_bar=False, deterministic=False)
    dm = DM()
    trainer.fit(model, datamodule=dm, ckpt_path=last if resume else None)


if __name__ == '__main__':
    main()
