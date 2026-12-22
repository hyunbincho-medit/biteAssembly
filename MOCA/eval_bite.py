"""MOCA(대체 인코더) 모델을 고정 자세의 검증/테스트 분할로 평가합니다 (bitedata 공통 지표, mm).
RPF/eval_bite.py와 같은 결과 형식입니다.

실행 (레포 루트, moca 환경):
  python MOCA/eval_bite.py --exp_name e001_pretrained --ckpt moca --subset val             # 공개 가중치 그대로
  python MOCA/eval_bite.py --exp_name e003_ft --subset val                                  # best 체크포인트
  python MOCA/eval_bite.py --exp_name e003_ft --subset val --steps 10,20,50 --tag steps      # 추론 단계 비교
결과: runs/eval/{exp}{tag}_{subset}_{variant}[_s{steps}].csv, runs/eval/{exp}{tag}_{subset}_summary.json

- 입력 자세는 세트 이름 + pose_seed로 고정(모든 모델 공통). 지표는 저장된 8,192점 전체로 계산.
- 턱마다 표면 점 2,500개(bitedata 고정 선택) → 면적 규칙의 토큰 수만큼 FPS(시작점은 세트 이름으로 고정).
- 생성 모델이라 잡음에 따라 결과가 다릅니다. --seed로 잡음을 고정합니다. --n_samples K>1이면 첫 답을 기본 지표로 쓰고
  rmse_best_mm(정답으로 고른 상한, 실사용 성능 아님)과 spread_mm(답끼리 차이)를 추가로 기록합니다.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import moca_bite as mb  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp_name', required=True)
    ap.add_argument('--runs_dir', default=mb.RUNS_DIR)
    ap.add_argument('--subset', default='val')
    ap.add_argument('--variants', default='full,cut')
    ap.add_argument('--ckpt', default='best', help='best | last | moca(공개 가중치) | scratch | 파일 경로')
    ap.add_argument('--steps', default='50', help='추론 Euler 단계 (쉼표로 여러 개)')
    ap.add_argument('--n_samples', type=int, default=1)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--batch_size', type=int, default=32)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--tag', default='')
    ap.add_argument('--no_zero_local', action='store_true')
    ap.add_argument('--prior_temp', type=float, default=1.0,
                    help='추론 시작 잡음 표준편차 배율 (1 = 원본 prior_std 0.5, 정답 미사용)')
    ap.add_argument('--save_samples', action='store_true',
                    help='K개 답을 refine/apply_garf.py 형식(names, Ts, D, err)으로 runs/refine_src/에 저장 (cut은 이름 끝에 _cut)')
    ap.add_argument('--tta', default='none', help='none | rot (k>=1번째 답을 턱별 무작위 회전 입력과 다른 토큰으로, 정답 미사용)')
    ap.add_argument('--osi', default='none', help='none | restart | renoise{t} (한 단계 초기화, 정답 미사용, E024)')
    ap.add_argument('--consensus', default='first', help='first(첫 답) | medoid(K개 답 중 다른 답들과 가장 가까운 답, 정답 미사용)')
    a = ap.parse_args()

    import pandas as pd
    import torch
    from bitedata.metrics import point_rmse_mm, summarize
    from bitedata.monitor import INPUT_KEYS, evaluate_sets
    from bitedata import POINTS_DIR, SCALE_MM, SPLIT_CSV

    log_dir = os.path.join(a.runs_dir, 'LOG', a.exp_name)
    cfg_path = os.path.join(log_dir, 'bite_config.json')
    conf = json.load(open(cfg_path, encoding='utf-8')) if os.path.exists(cfg_path) else None
    inp = ({k: conf['bite'][k] for k in INPUT_KEYS} if conf else
           {'points_dir': POINTS_DIR, 'split_csv': SPLIT_CSV, 'rot_mode': 'so3', 'max_deg': 15.0,
            'trans_mm': 10.0, 'scale_mm': SCALE_MM, 'pose_seed': 0})
    ck_dir = os.path.join(a.runs_dir, 'saved_model', a.exp_name)
    ck = {'best': os.path.join(ck_dir, 'best.ckpt'), 'last': os.path.join(ck_dir, 'last.ckpt')}.get(a.ckpt, a.ckpt)
    flags = conf['flags'] if conf else {}
    opt = mb.apply_flags(flags)
    enc_trainable = bool(flags.get('encoder_trainable'))
    model, _, info = mb.build_model(ck, zero_local=not a.no_zero_local, rpf_ckpt=flags.get('encoder_ckpt') or None,
                                    encoder_trainable=enc_trainable)
    model = model.cuda().eval()
    model.prior_std = float(model.prior_std) * a.prior_temp
    print(f'체크포인트: {ck} {info}')
    areas = mb.load_areas()

    split = pd.read_csv(inp['split_csv'], encoding='utf-8-sig')
    names = split.loc[split['split'] == a.subset, 'set'].tolist()
    if a.limit:
        names = names[:a.limit]
    out_dir = os.path.join(a.runs_dir, 'eval')
    os.makedirs(out_dir, exist_ok=True)
    steps_list = [int(s) for s in a.steps.split(',')]
    summary = {'exp_name': a.exp_name, 'ckpt': ck, 'init_info': info, 'options': opt, 'consensus': a.consensus, 'prior_temp': a.prior_temp, 'tta': a.tta, 'osi': a.osi,
               'subset': a.subset, 'n_surf': mb.N_SURF, 'n_samples': a.n_samples, 'seed': a.seed, 'input': inp, 'steps': steps_list,
               'gpu': torch.cuda.get_device_name(0)}
    sc = inp['scale_mm']
    for steps in steps_list:
        for variant in a.variants.split(','):
            torch.manual_seed(a.seed)
            extra = {}
            saved = {'names': [], 'Ts': [], 'D': [], 'err': []}

            def predict_batch(pairs):
                Ts, ex = mb.predict_pairs(model, pairs, areas, sc, a.n_samples, steps=steps, return_extra=True,
                                          tta=(a.tta == 'rot'), osi=a.osi)
                for p, e in zip(pairs, ex):
                    extra.setdefault(p['set'], {}).update(e)
                if a.n_samples > 1:
                    for b, p in enumerate(pairs):
                        Tk = [np.asarray(Ts[k][b]) for k in range(a.n_samples)]
                        T_gt = p['transform'].astype(np.float64)
                        errs = [point_rmse_mm(p['src_points'], T, T_gt, sc) for T in Tk]
                        spread = [point_rmse_mm(p['src_points'], Tk[i], Tk[j], sc)
                                  for i in range(len(Tk)) for j in range(i + 1, len(Tk))]
                        extra[p['set']].update({'rmse_best_mm': min(errs), 'best_k': int(np.argmin(errs)),
                                                'spread_mm': float(np.mean(spread))})
                        if a.save_samples:
                            K = len(Tk)
                            D = np.zeros((K, K))
                            for i in range(K):
                                for j in range(i + 1, K):
                                    D[i, j] = D[j, i] = point_rmse_mm(p['src_points'], Tk[i], Tk[j], sc)
                            saved['names'].append(p['set'])
                            saved['Ts'].append(np.stack(Tk))
                            saved['D'].append(D)
                            saved['err'].append(np.array(errs))
                if a.consensus == 'medoid' and a.n_samples > 1:
                    out = []
                    for b, p in enumerate(pairs):
                        Tk = [np.asarray(Ts[k][b]) for k in range(a.n_samples)]
                        D = np.array([[point_rmse_mm(p['src_points'], Ti, Tj, sc) for Tj in Tk] for Ti in Tk])
                        m = int(np.argmin(D.sum(1)))
                        extra[p['set']]['medoid_k'] = m
                        out.append(Tk[m])
                    return out
                return Ts[0]

            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            rows = evaluate_sets(names, predict_batch, inp, mb.N_SURF, cut_prob=1.0 if variant == 'cut' else 0.0,
                                 batch_size=a.batch_size)
            torch.cuda.synchronize()
            sec = (time.time() - t0) / max(len(rows), 1)
            for r in rows:
                r.update(extra.get(r['set'], {}))
            df = pd.DataFrame(rows)
            suffix = '' if len(steps_list) == 1 else f'_s{steps}'
            df.to_csv(os.path.join(out_dir, f'{a.exp_name}{a.tag}_{a.subset}_{variant}{suffix}.csv'),
                      index=False, encoding='utf-8-sig')
            ok = [r for r in rows if not r.get('nan')]
            s = summarize(ok)
            s['n_nan'] = len(rows) - len(ok)
            s['sec_per_pair'] = sec
            s['peak_gb'] = torch.cuda.max_memory_allocated() / 2 ** 30
            okdf = pd.DataFrame(ok)
            s['rmse_mm_p95'] = float(okdf['rmse_mm'].quantile(0.95))
            s['rot>90deg'] = float((okdf['rot_err_deg'] > 90).mean())
            s['split_rate'] = float(df['split'].mean())             # 두 턱을 다른 물체로 예측한 비율 (분모 = 전체)
            s['same_object_prob_median'] = float(df['same_object_prob'].median())
            if a.n_samples > 1:
                best = df['rmse_best_mm']
                s.update({'rmse_best_median': float(best.median()), 'rmse_best<2.0mm': float((best < 2).mean()),
                          'spread_median': float(df['spread_mm'].median())})
            summary[f'{variant}{suffix}'] = s
            if saved['names']:
                vt = '' if variant == 'full' else f'_{variant}'      # refine_moca.py --exp_name {exp}{tag}{vt}
                sd = os.path.join(a.runs_dir, 'refine_src', 'eval', 'infer_study', f'{a.exp_name}{a.tag}{vt}_{a.subset}')
                os.makedirs(sd, exist_ok=True)
                np.savez(os.path.join(sd, f's{steps}_samples.npz'), names=np.array(saved['names']),
                         Ts=np.stack(saved['Ts']), D=np.stack(saved['D']), err=np.stack(saved['err']))
            print(f'[{variant} steps={steps}] ' + ', '.join(
                f'{k}={v:.3f}' if isinstance(v, float) else f'{k}={v}' for k, v in s.items()), flush=True)
    with open(os.path.join(out_dir, f'{a.exp_name}{a.tag}_{a.subset}_summary.json'), 'w', encoding='utf-8') as fp:
        json.dump(summary, fp, ensure_ascii=False, indent=1, default=float)


if __name__ == '__main__':
    main()
