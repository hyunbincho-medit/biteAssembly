"""Eda flow matching 학습 (공개 가중치 미세조정 또는 무작위 초기화). upstream main.py의 train_epoch을 따르고 데이터·검증만 바꿉니다.

실행 (저장소 최상위에서, eda 환경):
  python Eda/train_bite.py --exp_name e003_ft_match2l --init Match2L --epochs 200                # 공개 가중치 미세조정
  python Eda/train_bite.py --exp_name e004_scratch --init none --epochs 200                      # Scratch 대조
  python Eda/train_bite.py --exp_name e003_ft_match2l --resume                                   # last.pt에서 이어서
  python Eda/train_bite.py --exp_name e009_cool --init_ckpt runs/saved_model/e003_ft_bb/last.pt --epochs 20 \
         --lr_sched cosine --val_first 0                                                          # 학습률 냉각 이어 학습 (새 실험)
  python Eda/train_bite.py --exp_name of1 --init Match2L --limit 1 --repeat 200 --val_subset train --val_limit 1   # 과적합 검사

- 모델: upstream Eda(v0.1 기본 구조, 법선 입력). --init: Match2L | Match2Z | BB | kitti3 | kitti4 | none | 파일.
- 학습: upstream과 같음 — fp16 autocast + GradScaler, regress_loss(회전·이동 벡터장 MSE), 학습률 고정(스케줄 없음),
  EMA(decay 0.9999, 각 epoch 안의 step 번호가 ema_step의 배수일 때 갱신), 시간 logitnorm(0,1), 측지선 경로, matching 회전 보정.
  최적화기 기본은 upstream optim=2(AdamW, weight decay 0.01).
- 데이터: train 세트마다 매번 새 자세(턱별 SO(3), ±10mm), base 컷 --cut_prob, 턱당 --num_points점 (bitedata 공통).
  noise_sigma 기본 0.085 = upstream get_data_std 방식으로 우리 train에서 잰 값(E001, full 0.096·cut 0.073의 혼합).
- 검증: 고정 자세(pose_seed 0) full val(--val_variant)을 생성 --val_steps단계(upstream 학습 중 기본 10, Euler)·잡음 0·seed 고정으로
  모델과 EMA 각각 평가합니다. 지표는 bitedata.metrics(mm). 원본은 'test' 분할로 고르지만 여기서는 val만 씁니다.
- 선택: --select(model | ema)의 full val 상악 RMSE 중앙값 최소. 차이 1e-3mm 이하이면 회전 중앙값이 작은 쪽, 그래도 같으면 앞 epoch.
- 체크포인트(runs/saved_model/{exp}/): last.pt(매 epoch), best.pt, epoch_XXXX.pt(--save_every).
  키: model, ema, optimizer, scaler, epoch, noise_sigma, flags. 공개 가중치에서 시작하면 EMA도 그 값에서 시작합니다.
- --init_ckpt: 다른 실험의 학습 체크포인트에서 model·EMA(--init_opt 1이면 optimizer·GradScaler도)를 가져와 새 실험으로 시작.
- --lr_sched cosine: step마다 lr → lr_min 코사인 감소(이 실험의 epochs 기준). 기본 const는 upstream과 같음.
- 로그: runs/LOG/{exp}/ (tensorboard, log.txt, bite_config.json, pred/val_XXXX_{model|ema}.csv, val_history.csv)
"""
import argparse
import hashlib
import json
import logging
import math
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eda_common import (DEFAULT_INPUT, HERE, RUNS_DIR, BiteEdaDataset, build_args, build_model,  # noqa: E402
                        make_collate, predict_pairs, to_device)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from bitedata.metrics import summarize  # noqa: E402
from bitedata.monitor import evaluate_sets  # noqa: E402
from model.loss import regress_loss  # noqa: E402  (upstream)
from torch.utils.tensorboard import SummaryWriter  # noqa: E402
from torch_ema import ExponentialMovingAverage  # noqa: E402

torch.multiprocessing.set_sharing_strategy('file_system')   # upstream main.py와 같음 (그래프 텐서가 많아 fd 한도 초과 방지)


def git_sha(path):
    try:
        return subprocess.check_output(['git', '-C', path, 'rev-parse', 'HEAD'], text=True).strip()
    except Exception:
        return None


def file_sha(path):
    if not path or not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def prefetch(dl, device='cuda', depth=2):
    """다음 batch를 백그라운드 스레드에서 받아 GPU로 올려 둡니다 (데이터 수신·전송과 GPU 계산을 겹침, 결과는 같음)."""
    import queue
    import threading
    q, end = queue.Queue(depth), object()

    def run():
        try:
            for b in dl:
                q.put(to_device(b, device))
        except Exception as e:      # 주 스레드에서 다시 올림
            q.put(e)
        q.put(end)

    threading.Thread(target=run, daemon=True).start()
    while True:
        b = q.get()
        if b is end:
            return
        if isinstance(b, Exception):
            raise b
        yield b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp_name', required=True)
    ap.add_argument('--runs_dir', default=RUNS_DIR)
    ap.add_argument('--init', default='Match2L')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--init_ckpt', default='', help='학습 체크포인트(.pt)에서 model·EMA를 가져와 새 실험 시작')
    ap.add_argument('--init_opt', type=int, default=1, help='--init_ckpt일 때 optimizer·GradScaler 상태도 가져옴')
    ap.add_argument('--lr_sched', default='const', help='const(upstream) | cosine')
    ap.add_argument('--lr_min', type=float, default=0.0)
    ap.add_argument('--epochs', type=int, default=200)
    ap.add_argument('--bs', type=int, default=10)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--weight_decay', type=float, default=0.01)
    ap.add_argument('--clip', type=float, default=0.0, help='0이면 끔 (upstream 기본 끔, 켜면 5)')
    ap.add_argument('--noise_sigma', type=float, default=0.085)
    ap.add_argument('--ema_decay', type=float, default=0.9999)
    ap.add_argument('--ema_step', type=int, default=100)
    ap.add_argument('--no_amp', action='store_true')
    ap.add_argument('--num_points', type=int, default=5000, help='턱당 점 수 (upstream 기본 5000)')
    ap.add_argument('--cut_prob', type=float, default=0.5)
    ap.add_argument('--limit', type=int, default=0, help='train 세트 수 제한 (파일럿·과적합 검사)')
    ap.add_argument('--repeat', type=int, default=1, help='train 세트 목록 반복 (과적합 검사에서 epoch를 늘릴 때)')
    ap.add_argument('--num_workers', type=int, default=8)
    ap.add_argument('--worker_threads', type=int, default=0, help='>0이면 DataLoader worker마다 torch 스레드 수 제한 (속도만 바뀜)')
    ap.add_argument('--max_steps', type=int, default=0, help='>0이면 epoch마다 이 step까지만 (처리량 측정용)')
    ap.add_argument('--val_subset', default='val')
    ap.add_argument('--val_limit', type=int, default=0)
    ap.add_argument('--val_variant', default='full', help='full | cut | mixed')
    ap.add_argument('--val_every', type=int, default=5)
    ap.add_argument('--val_first', type=int, default=1, help='1이면 학습 전(epoch -1)에도 검증')
    ap.add_argument('--val_steps', type=int, default=10)
    ap.add_argument('--val_order', type=int, default=1)
    ap.add_argument('--val_batch_size', type=int, default=8)
    ap.add_argument('--val_ema', type=int, default=1, help='1이면 EMA도 평가')
    ap.add_argument('--select', default='ema', help='best 선택 기준 가중치: model | ema')
    ap.add_argument('--save_every', type=int, default=50)
    ap.add_argument('--step_log_every', type=int, default=50)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--clean_v1', action='store_true', help='T-020 정제 train 사용, val/test 유지')
    a = ap.parse_args()
    from bitedata.quality import training_split
    train_split = training_split(a)

    log_dir = os.path.join(a.runs_dir, 'LOG', a.exp_name)
    ck_dir = os.path.join(a.runs_dir, 'saved_model', a.exp_name)
    last_path, best_path = os.path.join(ck_dir, 'last.pt'), os.path.join(ck_dir, 'best.pt')
    if not a.resume and os.path.exists(last_path):
        sys.exit(f'이미 있는 실험입니다(덮어쓰지 않음): {ck_dir}. 이어 하려면 --resume')
    os.makedirs(os.path.join(log_dir, 'pred'), exist_ok=True)
    os.makedirs(ck_dir, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s',
                        handlers=[logging.FileHandler(os.path.join(log_dir, 'log.txt')), logging.StreamHandler()])
    log = logging.getLogger('training')

    ck = None
    if a.resume:
        ck = torch.load(last_path, map_location='cpu')
        if ck['flags'].get('train_split_sha256') != getattr(a, 'train_split_sha256', None):
            raise ValueError('checkpoint training split mismatch')
        keep = {k: v for k, v in vars(a).items() if k in ('exp_name', 'runs_dir', 'resume', 'epochs', 'num_workers')}
        a = argparse.Namespace(**dict(ck['flags'], **keep))
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    args = build_args(noise_sigma=a.noise_sigma, ema_decay=a.ema_decay, ema_step=a.ema_step, use_amp=not a.no_amp,
                      lr=a.lr, num_points=a.num_points)
    init_ck = getattr(a, 'init_ckpt', '') if not a.resume else ''
    model, init_path = build_model(args, None if (a.resume or init_ck) else a.init)
    model = model.cuda()
    ema = ExponentialMovingAverage(model.parameters(), decay=a.ema_decay)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=not a.no_amp)
    start_epoch, best = 0, {'score': math.inf, 'rot': math.inf, 'epoch': None}
    if ck is not None:
        model.load_state_dict(ck['model'])
        ema.load_state_dict(ck['ema'])
        opt.load_state_dict(ck['optimizer'])
        scaler.load_state_dict(ck['scaler'])
        start_epoch, best = ck['epoch'] + 1, ck['best']
        init_path = ck['flags'].get('init_path')
        log.info(f'이어 학습: {last_path} (epoch {ck["epoch"]} 다음부터)')
    elif init_ck:
        ick = torch.load(init_ck, map_location='cpu')
        model.load_state_dict(ick['model'])
        ema.load_state_dict(ick['ema'])
        if a.init_opt:
            opt.load_state_dict(ick['optimizer'])
            scaler.load_state_dict(ick['scaler'])
        init_path = os.path.abspath(init_ck)
        log.info(f'체크포인트에서 새 실험 시작: {init_path} (epoch {ick["epoch"]}, optimizer {"포함" if a.init_opt else "새로"})')
        del ick
    n_param = sum(p.numel() for p in model.parameters())

    train_ds = BiteEdaDataset('train', args, cfg={'split_csv': train_split}, num_points=a.num_points, cut_prob=a.cut_prob, limit=a.limit)
    if a.repeat > 1:
        train_ds.sets = train_ds.sets * a.repeat
    g = torch.Generator()
    g.manual_seed(a.seed)
    wt = getattr(a, 'worker_threads', 0)
    dl = torch.utils.data.DataLoader(train_ds, batch_size=a.bs, shuffle=True, drop_last=True, num_workers=a.num_workers,
                                     collate_fn=make_collate(), persistent_workers=a.num_workers > 0, generator=g,
                                     pin_memory=False, worker_init_fn=(lambda _: torch.set_num_threads(wt)) if wt > 0 else None)
    split = pd.read_csv(DEFAULT_INPUT['split_csv'], encoding='utf-8-sig')
    val_sets = split.loc[split['split'] == a.val_subset, 'set'].tolist()
    if a.val_limit:
        val_sets = val_sets[:a.val_limit]
    cut_prob_val = {'full': 0.0, 'cut': 1.0, 'mixed': 0.5}[a.val_variant]

    flags = dict(vars(a), init_path=init_path, init_sha256=file_sha(init_path) if init_path else None,
                 model='Eda', n_param=n_param, train_sets=len(set(train_ds.sets)), steps_per_epoch=len(dl),
                 val_sets=len(val_sets), upstream_sha=git_sha(os.path.join(HERE, 'upstream')),
                 repo_sha=git_sha(os.path.dirname(HERE)), torch=torch.__version__, gpu=torch.cuda.get_device_name(0))
    with open(os.path.join(log_dir, 'bite_config.json'), 'w', encoding='utf-8') as fp:
        json.dump({'bite': DEFAULT_INPUT, 'flags': flags, 'upstream_args': {k: v for k, v in vars(args).items()
                                                                            if isinstance(v, (int, float, str, bool, list))}},
                  fp, ensure_ascii=False, indent=1, default=str)
    w = SummaryWriter(log_dir)
    log.info(f'Eda 파라미터 {n_param / 1e6:.2f}M, 시작 {init_path or ("이어 학습" if ck else "무작위")}, train {len(train_ds)}개'
             f'({flags["train_sets"]}세트), epoch당 {len(dl)} step, val {len(val_sets)}세트({a.val_variant}), '
             f'noise_sigma {a.noise_sigma}, lr {a.lr}, bs {a.bs}, 점 {a.num_points}')

    def validate(epoch):
        res = {}
        model.eval()
        kinds = ['model', 'ema'] if a.val_ema else ['model']
        for kind in kinds:
            t0 = time.time()
            pb = (lambda ps: predict_pairs(model, ps, args, a.val_steps, a.val_order, 0.0, a.seed)[0])
            if kind == 'ema':
                with ema.average_parameters():
                    rows = evaluate_sets(val_sets, pb, DEFAULT_INPUT, a.num_points, cut_prob_val, a.val_batch_size)
            else:
                rows = evaluate_sets(val_sets, pb, DEFAULT_INPUT, a.num_points, cut_prob_val, a.val_batch_size)
            df = pd.DataFrame(rows)
            df.to_csv(os.path.join(log_dir, 'pred', f'val_{epoch:04d}_{kind}.csv'), index=False, encoding='utf-8-sig')
            ok = [r for r in rows if not r.get('nan')]
            s = summarize(ok) if ok else {}
            s['n_nan'] = len(rows) - len(ok)
            s['rot>90'] = float(np.mean([r['rot_err_deg'] > 90 for r in ok])) if ok else math.nan
            s['val_sec'] = time.time() - t0
            res[kind] = s
            for k in ('rmse_mm_median', 'rmse_mm_mean', 'rot_err_deg_median', 'trans_err_mm_median', 'rmse<2.0mm',
                      'rmse<5.0mm', 'rot>90', 'pred_pen_frac_median'):
                if k in s and np.isfinite(s[k]):
                    w.add_scalar(f'val_{a.val_variant}_{kind}/{k}', s[k], epoch + 1)
            log.info(f'[val {kind}] epoch {epoch}: RMSE 중앙값 {s.get("rmse_mm_median", math.nan):.2f}mm '
                     f'(평균 {s.get("rmse_mm_mean", math.nan):.2f}), 회전 중앙값 {s.get("rot_err_deg_median", math.nan):.2f}°, '
                     f'이동 중앙값 {s.get("trans_err_mm_median", math.nan):.2f}mm, <2mm {s.get("rmse<2.0mm", math.nan) * 100:.1f}%, '
                     f'<5mm {s.get("rmse<5.0mm", math.nan) * 100:.1f}%, >90° {s["rot>90"] * 100:.1f}%, NaN {s["n_nan"]}, '
                     f'{s["val_sec"]:.0f}s')
        model.train()
        hist = os.path.join(log_dir, 'val_history.csv')
        row = {'epoch': epoch, **{f'{k}_{m}': v for k, s in res.items() for m, v in s.items()}}
        pd.DataFrame([row]).to_csv(hist, mode='a', header=not os.path.exists(hist), index=False, encoding='utf-8-sig')
        return res

    def state(epoch):
        return {'model': model.state_dict(), 'ema': ema.state_dict(), 'optimizer': opt.state_dict(),
                'scaler': scaler.state_dict(), 'epoch': epoch, 'noise_sigma': a.noise_sigma, 'best': best,
                'flags': flags}

    def maybe_best(res, epoch):
        s = res.get(a.select) or res['model']
        r, rot = s.get('rmse_mm_median', math.nan), s.get('rot_err_deg_median', math.nan)
        if not math.isfinite(r):
            return
        better = r < best['score'] - 1e-3 or (abs(r - best['score']) <= 1e-3 and rot < best['rot'])
        if better:
            best.update(score=r, rot=rot, epoch=epoch)
            torch.save(state(epoch), best_path)
            json.dump(best, open(os.path.join(ck_dir, 'best.json'), 'w'))
            log.info(f'best 갱신: epoch {epoch}, {a.select} full val RMSE 중앙값 {r:.3f}mm → best.pt')

    if start_epoch == 0 and a.val_first:
        maybe_best(validate(-1), -1)

    model.train()
    for epoch in range(start_epoch, a.epochs):
        t0, losses, n_nan = time.time(), [], 0
        torch.cuda.reset_peak_memory_stats()
        for step, batch in enumerate(prefetch(dl)):
            if getattr(a, 'max_steps', 0) and step >= a.max_steps:
                break
            PC, gl, bl = batch
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=not a.no_amp):
                d1, d2 = model(PC, PC.time, graph_list=gl, bi_graph_list=bl)
                loss, r_loss, t_loss = regress_loss(deg2=d2, deg1=d1, gt_deg2=PC.gt_deg2, gt_deg1=PC.gt_deg1,
                                                    distance_weight=args.distance_weight)
            if getattr(a, 'lr_sched', 'const') == 'cosine':
                frac = (step + epoch * len(dl)) / max(a.epochs * len(dl), 1)
                for pg in opt.param_groups:
                    pg['lr'] = a.lr_min + (a.lr - a.lr_min) * 0.5 * (1 + math.cos(math.pi * frac))
            opt.zero_grad()
            scaler.scale(loss).backward()
            if a.clip > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
            scaler.step(opt)
            scaler.update()
            if step % a.ema_step == 0:
                ema.update()
            lv = float(loss)
            gs = step + epoch * len(dl)
            if math.isfinite(lv):
                losses.append(lv)
            else:
                n_nan += 1
            if step % a.step_log_every == 0:
                w.add_scalar('train/loss', lv, gs)
                w.add_scalar('train/r_loss', float(r_loss), gs)
                w.add_scalar('train/t_loss', float(t_loss), gs)
                log.info(f'Epoch {epoch} Step {step} loss {lv:.4f} (r {float(r_loss):.4f}, t {float(t_loss):.4f})')
        sec = time.time() - t0
        peak = torch.cuda.max_memory_allocated() / 1e9
        mean = float(np.mean(losses)) if losses else math.nan
        w.add_scalar('train_epoch/loss', mean, epoch)
        w.add_scalar('sys/epoch_sec', sec, epoch)
        w.add_scalar('sys/gpu_peak_gb', peak, epoch)
        w.add_scalar('sys/train_nan', n_nan, epoch)
        w.add_scalar('sys/loss_scale', scaler.get_scale(), epoch)
        w.add_scalar('train_epoch/lr', opt.param_groups[0]['lr'], epoch)
        log.info(f'[train] epoch {epoch}: 손실 {mean:.4f}, {sec:.0f}s, GPU 최대 {peak:.1f}GB, NaN {n_nan}, '
                 f'scale {scaler.get_scale():.0f}')
        if (epoch + 1) % a.val_every == 0 or epoch + 1 == a.epochs:
            maybe_best(validate(epoch), epoch)
        torch.save(state(epoch), last_path)
        if a.save_every and (epoch + 1) % a.save_every == 0:
            torch.save(state(epoch), os.path.join(ck_dir, f'epoch_{epoch:04d}.pt'))
        w.flush()
    log.info(f'학습 끝. best epoch {best["epoch"]}, {a.select} full val RMSE 중앙값 {best["score"]:.3f}mm')


if __name__ == '__main__':
    main()
