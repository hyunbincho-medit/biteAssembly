"""T-015 자동 실행: E002~E008을 순서대로 돌리고, 미리 정한 규칙으로 E006 구성·E007 모델·E008 대상을 고릅니다.

실행 (저장소 최상위에서, 46번):
  nohup env PYTHONPATH=. /data1/hbcho/envs/garf/bin/python GARF/t015_pipeline.py > GARF/runs/t015/pipeline.out 2>&1 &
- 설정: GARF/runs/t015/pipeline_config.json (단계 시작 때마다 다시 읽음. 없으면 기본값)
- 상태: GARF/runs/t015/state/{단계}.done(JSON). 다시 실행하면 끝난 단계는 건너뜀. 학습이 실패하면 last.ckpt에서 한 번 이어 학습.
- 기록: GARF/runs/t015/pipeline.log, logs/{run}.out, eval/{run}_{subset}/, compare/*.json, report.md
- 다른 프로세스가 GPU를 쓰고 있으면 비워질 때까지 5분 간격으로 기다림(기록함).
- test는 E007에서만 씁니다(ft 기준 test 재평가와 E006 선택 모델 1개).

규칙 (TASK.md 성공 기준)
- 채택: full·후처리 전 중앙값 차이(변경 − 비교 대상)의 짝지은 bootstrap 95% 상한 < 0, full 5 mm 초과 건수 비증가,
  full 후처리(w07_a15_lp) 후 중앙값 차이 ≤ 0.  E003 vs E002, E004 vs E003, E005 vs E003.
- E006 = 채택된 변경의 합 + 300 epoch + EMA 0.999. E006 안에서 EMA(best.ckpt)와 원 가중치(best_raw.ckpt) 중
  val full 후처리 후 중앙값이 낮은 쪽(같으면 EMA)을 E007 모델로 고정.
- E008 = 학습 seed 변동: E002 설정과 '단일 변경 중 full·후처리 전 중앙값 차이가 가장 작은(가장 좋아진) run' 설정을
  seed 1, 2로 다시 학습(검증 잡음 seed는 0으로 고정). val만 씀.
"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from t015_compare import compare  # noqa: E402

PY = sys.executable
D = os.environ.get('T015_DIR', os.path.join(HERE, 'runs', 't015'))
SAVED = os.environ.get('T015_SAVED', os.path.join(HERE, 'runs', 'saved_model'))
DRY = os.environ.get('T015_DRY')          # 건식 실행(점검용): 명령 대신 가짜 결과를 만듦
STATE = os.path.join(D, 'state')
LOGS = os.path.join(D, 'logs')
EVAL = os.path.join(D, 'eval')
CMP = os.path.join(D, 'compare')
CFG_PATH = os.path.join(D, 'pipeline_config.json')
DEFAULT_CFG = {
    'init_ckpt': 'runs/saved_model/bite_garf_pub_ft/best.ckpt',
    'common': ['--batch_size', '8', '--lr', '2e-5', '--encoder_lr_ratio', '0.1', '--lr_min_ratio', '0.05'],
    'epochs': 150,
    'epochs_e006': 300,
    'ema': 0.999,
    'drop': ['--drop_gap_mm', '0.5'],
    'geo': ['--w_point', '0.005', '--w_pen', '1.0'],           # E001: 시작 시 vec 손실의 약 1/3씩
    'aug': ['--aug_mirror', '0.5', '--aug_partial', '0.2', '--aug_keep', '0.4,0.8', '--aug_partial_mode', 'both'],
    'e008_seeds': [1, 2],
}
for p in (STATE, LOGS, EVAL, CMP):
    os.makedirs(p, exist_ok=True)


def now():
    return time.strftime('%Y-%m-%d %H:%M:%S')


def log(msg):
    line = f'{now()} {msg}'
    print(line, flush=True)
    with open(os.path.join(D, 'pipeline.log'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def cfg():
    c = dict(DEFAULT_CFG)
    if os.path.exists(CFG_PATH):
        c.update(json.load(open(CFG_PATH, encoding='utf-8')))
    return c


def done(stage):
    p = os.path.join(STATE, stage + '.done')
    return json.load(open(p, encoding='utf-8')) if os.path.exists(p) else None


def mark(stage, info):
    info = dict(info, finished=now())
    json.dump(info, open(os.path.join(STATE, stage + '.done'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


def gpu_others():
    try:
        out = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], capture_output=True,
                             text=True, timeout=60).stdout
        return [x.strip() for x in out.splitlines() if x.strip()]
    except Exception as e:     # noqa: BLE001
        log(f'nvidia-smi 실패: {e}')
        return []


def wait_gpu():
    waited = 0
    while True:
        pids = gpu_others()
        if not pids:
            if waited:
                log(f'GPU 비워짐 (대기 {waited // 60}분)')
            return
        if waited % 3600 == 0:
            log(f'GPU 사용 중인 다른 프로세스 {pids}: 대기')
        time.sleep(300)
        waited += 300


def dry_run(cmd):
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(abs(hash(' '.join(cmd))) % 2 ** 32)
    arg = {cmd[i]: cmd[i + 1] for i in range(len(cmd) - 1) if cmd[i].startswith('--')}
    if 'GARF/train_bite.py' in cmd:
        d = os.path.join(SAVED, arg['--exp_name'])
        os.makedirs(d, exist_ok=True)
        json.dump({'epoch': 1, 'rmse_median': float(rng.uniform(1.6, 1.8))}, open(os.path.join(d, 'best.json'), 'w'))
        if '--ema' in arg:
            json.dump({'epoch': 1, 'rmse_median': 1.7}, open(os.path.join(d, 'best_raw.json'), 'w'))
        return 0
    out = os.path.join(EVAL, f'{arg["--out_name"]}_{arg["--subset"]}')
    os.makedirs(out, exist_ok=True)
    base = np.random.default_rng(0).lognormal(0.5, 0.6, 428)
    summ = []
    for v in ('full', 'cut'):
        rows = []
        for st, f in (('none', 1.0), ('w07_a15_lp', 0.6)):
            r = base * f * rng.uniform(0.9, 1.05) + rng.normal(0, 0.05, 428)
            rows += [{'set': f's{i}', 'setting': st, 'rmse_mm': x} for i, x in enumerate(r)]
            summ.append({'variant': v, 'setting': st, 'rmse_median': float(np.median(r)), **{k: 0.0 for k in (
                'rmse_mean', 'rmse_p90', 'rmse_p95', 'lt1', 'lt2', 'lt5', 'n_gt5', 'rot_median', 'trans_median', 'rot_gt90',
                'pen_frac_median', 'signed_p01_median', 'deep_p01_frac_succ', 'rmse_median_nofloat')}})
        pd.DataFrame(rows).to_csv(os.path.join(out, f'rows_{v}.csv'), index=False, encoding='utf-8-sig')
    pd.DataFrame(summ).to_csv(os.path.join(out, 'summary.csv'), index=False, encoding='utf-8-sig')
    return 0


def run(cmd, out_path):
    if DRY:
        log('건식: ' + ' '.join(cmd[1:4]))
        return dry_run(cmd)
    wait_gpu()
    log('실행: ' + ' '.join(cmd))
    t0 = time.time()
    env = dict(os.environ, PYTHONPATH=ROOT, WANDB_MODE='disabled')
    with open(out_path, 'a', encoding='utf-8') as f:
        f.write(f'\n===== {now()} {" ".join(cmd)}\n')
        f.flush()
        r = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=env)
    log(f'종료 코드 {r.returncode}, {(time.time() - t0) / 3600:.2f}시간')
    return r.returncode


def code_hashes():
    import hashlib
    files = ['garf_common.py', 'bite_models.py', 'train_bite.py', 't015_eval.py', 't015_compare.py', 't015_pipeline.py']
    return {f: hashlib.sha256(open(os.path.join(HERE, f), 'rb').read()).hexdigest()[:16] for f in files}


def train(stage, exp, flags, epochs, seed=0, val_seed=None):
    if done(stage):
        return done(stage)
    c = cfg()
    cmd = [PY, 'GARF/train_bite.py', '--exp_name', exp, '--init_ckpt', c['init_ckpt'], '--epochs', str(epochs),
           '--seed', str(seed), *c['common'], *flags]
    if val_seed is not None:
        cmd += ['--val_seed', str(val_seed)]
    last = os.path.join(SAVED, exp, 'last.ckpt')
    if os.path.exists(last):
        log(f'{exp}: last.ckpt가 있어 이어 학습')
        cmd.append('--resume')
    info = {'exp': exp, 'cmd': cmd, 'code': code_hashes(), 'started': now()}
    rc = run(cmd, os.path.join(LOGS, exp + '.out'))
    if rc != 0 and os.path.exists(last):
        log(f'{exp}: 실패, last.ckpt에서 한 번 더 이어 학습')
        rc = run(cmd + ([] if '--resume' in cmd else ['--resume']), os.path.join(LOGS, exp + '.out'))
    info['returncode'] = rc
    bj = os.path.join(SAVED, exp, 'best.json')
    info['best'] = json.load(open(bj)) if os.path.exists(bj) else None
    bjr = os.path.join(SAVED, exp, 'best_raw.json')
    info['best_raw'] = json.load(open(bjr)) if os.path.exists(bjr) else None
    info['ok'] = rc == 0 and info['best'] is not None
    mark(stage, info)
    return info


def evaluate(stage, exp, subset='val', ckpt='best', out_name=None):
    if done(stage):
        return done(stage)
    out_name = out_name or exp
    cmd = [PY, 'GARF/t015_eval.py', '--exp_name', exp, '--subset', subset, '--ckpt', ckpt, '--out_name', out_name]
    rc = run(cmd, os.path.join(LOGS, f'eval_{out_name}_{subset}.out'))
    d = os.path.join(EVAL, f'{out_name}_{subset}')
    info = {'exp': exp, 'ckpt': ckpt, 'subset': subset, 'dir': d, 'returncode': rc,
            'ok': rc == 0 and os.path.exists(os.path.join(d, 'summary.csv'))}
    mark(stage, info)
    return info


def cmp(stage, da, db):
    if done(stage):
        return done(stage)
    if not (os.path.exists(os.path.join(da, 'rows_full.csv')) and os.path.exists(os.path.join(db, 'rows_full.csv'))):
        log(f'{stage}: 비교할 결과 없음 ({da}, {db})')
        mark(stage, {'ok': False, 'adopt': False})
        return done(stage)
    r = compare(da, db)
    json.dump(r, open(os.path.join(CMP, stage + '.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    f0, f1 = r['full/none'], r['full/w07_a15_lp']
    log(f'{stage}: full 후처리 전 {f0["median_a"]:.3f} → {f0["median_b"]:.3f} mm (차이 {f0["d_median"]:+.3f}, '
        f'95% [{f0["d_median_ci"][0]:+.3f}, {f0["d_median_ci"][1]:+.3f}]), >5mm {f0["gt5_a"]} → {f0["gt5_b"]}, '
        f'후처리 후 {f1["median_a"]:.3f} → {f1["median_b"]:.3f} mm, 채택 {r["adopt"]}')
    mark(stage, {'ok': True, 'adopt': r['adopt'], 'd_median_none': f0['d_median'], 'ci': f0['d_median_ci'],
                 'd_median_post': f1['d_median']})
    return done(stage)


def ev_dir(name, subset='val'):
    return os.path.join(EVAL, f'{name}_{subset}')


def write_report():
    import pandas as pd
    lines = [f'# T-015 자동 실행 요약 ({now()})', '', '## 단계', '']
    for f in sorted(os.listdir(STATE)):
        s = json.load(open(os.path.join(STATE, f), encoding='utf-8'))
        brief = {k: s.get(k) for k in ('ok', 'adopt', 'best', 'best_raw', 'd_median_none', 'ci', 'd_median_post',
                                        'flags', 'choice', 'finished') if k in s}
        lines.append(f'- {f[:-5]}: {json.dumps(brief, ensure_ascii=False)}')
    lines += ['', '## 평가 요약 (full·cut × 후처리)', '']
    for d in sorted(os.listdir(EVAL)):
        p = os.path.join(EVAL, d, 'summary.csv')
        if os.path.exists(p):
            sm = pd.read_csv(p, encoding='utf-8-sig')
            cols = ['variant', 'setting', 'rmse_median', 'rmse_mean', 'rmse_p90', 'rmse_p95', 'lt1', 'lt2', 'lt5', 'n_gt5',
                    'rot_median', 'trans_median', 'rot_gt90', 'pen_frac_median', 'signed_p01_median',
                    'deep_p01_frac_succ', 'rmse_median_nofloat']
            lines += [f'### {d}', '', '```', sm[cols].round(4).to_string(index=False), '```', '']
    open(os.path.join(D, 'report.md'), 'w', encoding='utf-8').write('\n'.join(lines))


def main():
    log(f'파이프라인 시작 (PID {os.getpid()}), 코드 {code_hashes()}')
    c = cfg()
    json.dump(c, open(os.path.join(D, 'pipeline_config_used_start.json'), 'w'), indent=1)
    E = c['epochs']
    base = 'ft_base'
    evaluate('e001_ft_base_val', 'bite_garf_pub_ft', 'val', out_name=base)
    write_report()

    # E002 대조군
    train('e002_train', 't015_e002', [], E)
    evaluate('e002_eval', 't015_e002')
    cmp('e002_vs_ft', ev_dir(base), ev_dir('t015_e002'))
    write_report()
    # E003 데이터 정리
    train('e003_train', 't015_e003', cfg()['drop'], E)
    evaluate('e003_eval', 't015_e003')
    r3 = cmp('e003_vs_e002', ev_dir('t015_e002'), ev_dir('t015_e003'))
    write_report()
    # E004 기하 손실 (E003 + 보조 손실)
    train('e004_train', 't015_e004', cfg()['drop'] + cfg()['geo'], E)
    evaluate('e004_eval', 't015_e004')
    r4 = cmp('e004_vs_e003', ev_dir('t015_e003'), ev_dir('t015_e004'))
    write_report()
    # E005 증강 (E003 + 증강)
    train('e005_train', 't015_e005', cfg()['drop'] + cfg()['aug'], E)
    evaluate('e005_eval', 't015_e005')
    r5 = cmp('e005_vs_e003', ev_dir('t015_e003'), ev_dir('t015_e005'))
    write_report()

    # E006 종합
    c = cfg()
    if not done('e006_config'):
        flags, parts = [], []
        if r3.get('adopt'):
            flags += c['drop']; parts.append('drop')
        if r4.get('adopt'):
            flags += c['geo']; parts.append('geo')
            if not r3.get('adopt'):
                flags += c['drop']; parts.append('drop(E004 기반)')
        if r5.get('adopt'):
            flags += c['aug']; parts.append('aug')
            if not r3.get('adopt') and 'drop(E004 기반)' not in parts:
                flags += c['drop']; parts.append('drop(E005 기반)')
        flags += ['--ema', str(c['ema'])]
        log(f'E006 구성: {parts or ["채택된 변경 없음 → 대조군 설정"]} + {c["epochs_e006"]} epoch + EMA {c["ema"]}')
        mark('e006_config', {'flags': flags, 'parts': parts})
    flags = done('e006_config')['flags']
    train('e006_train', 't015_e006', flags, c['epochs_e006'])
    evaluate('e006_eval_ema', 't015_e006', ckpt='best', out_name='t015_e006_ema')
    evaluate('e006_eval_raw', 't015_e006', ckpt='best_raw', out_name='t015_e006_raw')
    cmp('e006raw_vs_e006ema', ev_dir('t015_e006_ema'), ev_dir('t015_e006_raw'))
    cmp('e006ema_vs_e002', ev_dir('t015_e002'), ev_dir('t015_e006_ema'))
    cmp('e006ema_vs_ft', ev_dir(base), ev_dir('t015_e006_ema'))
    write_report()

    # E007 test 1회 (모델은 val로 고정)
    if not done('e007_choice'):
        import pandas as pd

        def post_median(name):
            p = os.path.join(ev_dir(name), 'summary.csv')
            if not os.path.exists(p):
                return float('inf')
            sm = pd.read_csv(p, encoding='utf-8-sig')
            return float(sm[(sm['variant'] == 'full') & (sm['setting'] == 'w07_a15_lp')]['rmse_median'].iloc[0])
        me, mr = post_median('t015_e006_ema'), post_median('t015_e006_raw')
        choice = 'best' if me <= mr else 'best_raw'
        log(f'E007 모델: E006 {"EMA" if choice == "best" else "원 가중치"} (val full 후처리 후 EMA {me:.4f}, 원 {mr:.4f} mm)')
        mark('e007_choice', {'choice': choice, 'val_post_ema': me, 'val_post_raw': mr})
    choice = done('e007_choice')['choice']
    evaluate('e007_ft_base_test', 'bite_garf_pub_ft', 'test', out_name=base)
    evaluate('e007_test', 't015_e006', 'test', ckpt=choice, out_name='t015_e007')
    cmp('e007_vs_ft_test', ev_dir(base, 'test'), ev_dir('t015_e007', 'test'))
    write_report()
    log('E007 끝. 이후 E008(val 전용, 학습 seed 변동)')

    # E008 seed 변동
    if not done('e008_config'):
        cands = [('t015_e003', r3, cfg()['drop']), ('t015_e004', r4, cfg()['drop'] + cfg()['geo']),
                 ('t015_e005', r5, cfg()['drop'] + cfg()['aug'])]
        cands = [x for x in cands if x[1].get('ok')]
        best = min(cands, key=lambda x: x[1]['d_median_none']) if cands else ('t015_e003', {}, cfg()['drop'])
        log(f'E008 대상: E002 설정과 {best[0]} 설정, seed {cfg()["e008_seeds"]}')
        mark('e008_config', {'target': best[0], 'flags': best[2]})
    e8 = done('e008_config')
    for s in cfg()['e008_seeds']:
        for tag, flags in (('e002', []), (e8['target'].replace('t015_', ''), e8['flags'])):
            exp = f't015_e008_{tag}_s{s}'
            train(f'e008_{tag}_s{s}_train', exp, flags, E, seed=s, val_seed=0)
            evaluate(f'e008_{tag}_s{s}_eval', exp)
            write_report()
        cmp(f'e008_s{s}_{e8["target"][5:]}_vs_e002', ev_dir(f't015_e008_e002_s{s}'),
            ev_dir(f't015_e008_{e8["target"][5:]}_s{s}'))
        write_report()
    log('파이프라인 끝')


if __name__ == '__main__':
    main()
