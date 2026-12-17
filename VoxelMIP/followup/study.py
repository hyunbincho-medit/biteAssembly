"""Independent per-server worker. Consume only finished and verified base experiments."""
import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

from .protocol import STAGES,END,FACTORS,diagnosis,history,read,write

ROOT = Path('VoxelMIP')
RESERVE = 6*3600


def now():
    return datetime.now(END.tzinfo).isoformat(timespec='seconds')


def active():
    jobs = subprocess.check_output(['nvidia-smi','--query-compute-apps=pid',
                                    '--format=csv,noheader,nounits'],text=True,timeout=20)
    return [p for p in jobs.split() if p != str(os.getpid())]


def progress(run):
    status = {}
    for f in run.glob('*/full/progress.json'):
        curve = f.with_name('curve.json')
        if not curve.exists():
            continue
        rows = read(curve)
        checks = [(r['epoch'],r['val']) for r in rows if 'val' in r]
        if not checks:
            continue
        key = 'score' if f.parent.parent.name=='pre' else 'rmse_mm'
        epoch,v = checks[-1]
        best = min(checks,key=lambda p:p[1][key])
        status[f.parent.parent.name] = dict(epoch=rows[-1]['epoch'],loss=rows[-1]['loss'],
            val_epoch=epoch,latest=v,best_epoch=best[0],best=best[1][key],
            regression=all(p[1][key]>1.05*best[1][key] for p in checks[-3:]))
    return status


def plan(run,root):
    base = run/'flow/full'
    stats = {k:read(base/k/'metrics.json') for k in STAGES}
    verified = read(base/'verified.json')
    curve = read(base/'curve.json')
    parent = base/'best_combined.pt'
    yaw = verified['yaw_residual']
    records = history(root)
    used = set()
    for r in records:
        used.add(r['factor'])
        if r['accepted']:
            parent = root/r['round']/'candidate/full/final.pt'
            stats = r['trial']
            curve = read(parent.with_name('curve.json'))
            yaw = r.get('yaw_residual')
    flags = diagnosis(stats,yaw,curve)
    options = [(key,msg) for key,msg in flags if key not in used]
    if not options and not records:
        options = [('endpoint','Test endpoint accuracy with the same optimization budget.')]
    # Replicate a close result once with a new train seed if time remains.
    if not options:
        prior = [r for r in records if r['parent']==str(parent) and not r['accepted']
                 and r.get('versus_control',{}).get('delta_mm',1)<0
                 and sum(p['factor']==r['factor'] for p in records)==1]
        if prior:
            pick = min(prior,key=lambda row:row['versus_control']['delta_mm'])
            options = [(pick['factor'],'Check the direction of the previous inconclusive gain on a fresh seed.')]
    return parent,stats,flags,options


def render(run,root,message):
    state = dict(checked=now(),deadline=END.isoformat(),run=str(run),state=message,
                 progress=progress(run),rounds=len(history(root)))
    write(root/'status.json',state)
    lines = [f'# {run.name} · 검증 및 후속 실험', '', now(), '',message,'',
             '단계 | 완료 회차 | 검증 회차 | 최저 점수 회차 | 최근 검증 | 3회 연속 최저 대비 5% 초과',
             '---|---:|---:|---:|---|---']
    for stage,s in state['progress'].items():
        val = s['latest']
        value = f"회전 {val['rot_deg']:.2f}°"
        if 'f1' in val:
            value += f", F1 {val['f1']:.3f}"
        else:
            value += f", RMSE {val['rmse_mm']:.3f} mm"
        lines.append(f"{stage} | {s['epoch']} | {s['val_epoch']} | {s['best_epoch']} | {value} | {s['regression']}")
    if (run/'flow/full/verified.json').exists():
        parent,scores,flags,options = plan(run,root)
        lines += ['',f'현재 선택 가중치 `{parent}`','',
                  '조건 | 평균 회전 ° | 상악 RMSE mm | 하악 표면 mm | 90° 초과',
                  '---|---:|---:|---:|---:']
        for k,label in zip(STAGES,['기본','양악 독립','0~15°','15~45°','45~90°','90~180°']):
            v = scores[k]
            lines.append(f"{label} | {v['rot_deg']:.2f} | {v['rmse_mm']:.3f} | {v['lower_mm']:.3f} | {v['rot_gt90']:.2%}")
        lines += ['','## 검증 결과로 제기된 가설','']+[f'- {a} · {b}' for a,b in flags]
        if options:
            lines += ['',f'다음 후보 · {FACTORS[options[0][0]]}']
    for r in history(root):
        lines += ['',f"## {r['round']} · {r['factor']}",'',r['reason'],'',
                  '채택' if r['accepted'] else '기존 모델 유지']
        for k in ['versus_control','versus_parent']:
            if k in r:
                v = r[k]
                lines.append(f"- {k} · Δ RMSE {v['delta_mm']:.3f} mm (95% CI {v['ci95'][0]:.3f}, {v['ci95'][1]:.3f})")
    tmp = root/'report.tmp'
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace(root/'REPORT.md')


def audit(run,root,record):
    title = record['round']
    tag = f'<!-- {run.name} {title} -->'
    parts = {'EXPERIMENT_LOG':record['reason'],'HYPOTHESES':record['hypothesis'],
             'EVALUATION_REPORT':str(record.get('versus_control',record['reason'])),
             'NEXT_STEPS':'Inspect [current report]('+str(root.relative_to(ROOT))+'/REPORT.md).'}
    for name,msg in parts.items():
        p = ROOT/(name+'.md')
        if not p.exists() or tag not in p.read_text():
            with p.open('a') as f:
                f.write(f'\n{tag}\n### {run.name} · {title} · {record["factor"]}\n\n{msg}\n')


def worker(run,root):
    from .trial import budget,conduct,Limit
    from VoxelMIP.flow.data import Data
    from VoxelMIP.flow.cache import sha
    import torch
    parent,stats,flags,options = plan(run,root)
    if not options:
        return
    key,hypothesis = options[0]
    round_name = f'round-{len(history(root))+1:02d}-{key}'
    folder = root/round_name
    folder.mkdir(exist_ok=True)
    seed = 7900+len(history(root))
    epochs = 40
    cfg = dict(hypothesis=hypothesis,change=FACTORS[key],factor=key,started=now(),
               comparison='matched continuation from identical parent',parent=str(parent),
               seed=seed,epochs=epochs,batch=4,base=stats,signals=flags,definition='upper to lower',
               command=sys.argv,git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
               torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),
               parent_sha=sha(parent),input_manifest=read(run/'flow/meta.json'),
               hashes={str(p):sha(p) for p in sorted((ROOT/'followup').glob('*.py'))})
    if (folder/'config.json').exists():
        previous = read(folder/'config.json')
        for field in ('parent_sha','seed','epochs','hashes','factor'):
            if cfg[field]!=previous[field]:
                raise RuntimeError('Mismatched saved round '+field)
    else:
        for p,digest in cfg['input_manifest']['files'].items():
            if sha(p)!=digest:
                raise RuntimeError('Changed input or code '+p)
        for sub in ['flow','followup']:
            shutil.copytree(ROOT/sub,folder/'src'/sub,ignore=shutil.ignore_patterns('__pycache__'))
        write(folder/'config.json',cfg)
    print('Study',round_name,now(),flush=True)
    render(run,root,f'{round_name} · {hypothesis}')
    budget(root,RESERVE)
    data = Data(False)
    if active():
        print('GPU became busy, defer',flush=True)
        return
    try:
        record = conduct(data,folder,parent,key,seed,epochs)
    except Limit as ex:
        print(str(ex),flush=True)
        return
    record.update(round=round_name,hypothesis=hypothesis,finished=now())
    write(folder/'decision.json',record)
    audit(run,root,record)
    render(run,root,f'{round_name} · '+record['reason'])
    print(round_name,record['reason'],flush=True)


def supervise(run,root):
    delay = 180
    errors = 0
    while time.time()<END.timestamp():
        try:
            ready = (run/'flow/full/verified.json').exists()
            remaining = END.timestamp()-time.time()
            if not ready:
                msg = '기존 학습 및 검증 대기 중'
                if (run/'launch.log').exists() and 'exit=0 ' not in (run/'launch.log').read_text():
                    if not Path('/proc/'+(run/'launch.pid').read_text().strip()).exists():
                        msg = '기존 학습 프로세스 중단 확인 필요'
            elif remaining < RESERVE+1200:
                msg = '남은 시간 안에 학습과 재검증을 마치기 어려워 결과 보존'
            elif not plan(run,root)[3]:
                msg = '검증에서 확인한 후속 가설 평가 완료'
            elif shutil.disk_usage(root).free < 18*2**30:
                msg = '디스크 여유 공간 부족으로 신규 실행 보류'
            elif active():
                msg = '다른 GPU 작업이 끝날 때까지 대기'
            elif errors>=3:
                msg = '반복 오류로 후속 실행 중지. worker.log 검토 필요'
            else:
                render(run,root,'후속 실험 시작')
                with (root/'worker.log').open('a') as stream:
                    proc = subprocess.Popen([sys.executable,'-Bu','-m','VoxelMIP.followup.study',str(run),'--worker'],
                                            stdout=stream,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
                    write(root/'worker.json',dict(pid=proc.pid,started=now()))
                    try:
                        rc = proc.wait(timeout=max(1,END.timestamp()-time.time()-180))
                    except subprocess.TimeoutExpired:
                        proc.terminate()
                        try:
                            proc.wait(timeout=60)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait()
                        rc = 124
                errors = 0 if rc==0 else errors+1
                msg = f'후속 작업 종료 코드 {rc}'
            render(run,root,msg)
        except Exception:
            traceback.print_exc()
        time.sleep(max(0,min(delay,END.timestamp()-time.time())))
    render(run,root,'월요일 오전 7시 종료. 추가 실행 없음')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    parser.add_argument('--worker',action='store_true')
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    run = args.run
    assert run.name in ('c4_261217_v1','c5_261217_v1') and run.parent==ROOT/'runs'
    root = run/'study'
    root.mkdir(exist_ok=True)
    if args.check:
        print(progress(run),END)
        return
    with (root/('worker.lock' if args.worker else 'study.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.worker:
            worker(run,root)
        else:
            supervise(run,root)


if __name__=='__main__':
    main()
