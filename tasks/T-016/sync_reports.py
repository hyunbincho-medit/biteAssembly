"""Mirror only the 45 VoxelMIP aggregate. No training control or case data."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import fcntl
import json
import os
import re
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ZONE = timezone(timedelta(hours=9))
CUT = datetime(2026,12,21,7,tzinfo=ZONE)
NAMES = dict(A0='CNN', A1='Small', A2='Base', A3='Large', A4='양악 간 차단',
             A5='CNN Large', A6='다중 스케일')
STATES = dict(cutoff='신규 배정 종료', integrity='무결성 오류', repeated_failures='연속 오류',
              hold='배정 보류',disk='공간 부족',source_drift='코드 변경',exhausted='후속 조건 소진')


def stamp(t):
    return datetime.fromisoformat(t).astimezone(ZONE).strftime('%m-%d %H:%M:%S')


def get():
    args = ['ssh','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes',
            '-o','UpdateHostKeys=no','-o','ForwardAgent=no','-o','ClearAllForwardings=yes',
            '-o','ConnectTimeout=8']
    if os.environ.get('VOXELMIP_SSH_IDENTITY'):
        args += ['-i',os.environ['VOXELMIP_SSH_IDENTITY'],'-o','IdentitiesOnly=yes']
    args += ['-p','8790','agent@10.100.1.45','cd /workspace/biteAssembly && cat VoxelMIP/runs/T-016/public.json']
    data = subprocess.run(args, capture_output=True,check=True,timeout=22)
    d = json.loads(data.stdout)
    assert datetime.fromisoformat(d['stop'])==CUT
    for r in d['results']+d['active']:
        assert re.fullmatch(r'T-016-E[0-9]{3}|T-012-E008',r['id']) and r['key'] in NAMES
        assert r['n'] in (512,3419) and r['gpu'] in (0,1)
        assert re.fullmatch('[a-zA-Z0-9_]+',r.get('error','ok'))
        if 'sha' in r:
            assert re.fullmatch('[0-9a-f]{64}',r['sha'])
    return d


def label(r):
    return f"{r['id']} {r['key']} {NAMES[r['key']]} · {int(r['n']):,}건 · seed {int(r['seed'])} · GPU {int(r['gpu'])}"


def delta(c):
    lo,hi = c['ci95']
    return f"Δ {c['delta_mm']:+.3f} mm (95% CI {lo:+.3f}~{hi:+.3f}), 90° 초과 {c['fail_delta']:+d}건"


def outcome(r):
    if 'error' in r:
        return f"실패 {r['error']} (종료 코드 {int(r['exit'])}). 해당 실험의 failure.json 및 worker.log 확인 필요."
    line = (f"평균 {r['mean']:.3f} mm, 중앙값 {r['median']:.3f} mm, 90° 초과 {r['fail']}/{r['count']}건, "
            f"경과 {r['duration']/60:.1f}분.")
    if r['key']=='A0':
        return line+' CNN 기준군.'
    c = r.get('cnn')
    if not c:
        return line+' 동일 seed 기준군 대기.'
    line += ' CNN 대비 '+delta(c)+'.'
    if r['n']==3419:
        line += ' 본 학습 기준 충족.' if c['pass_full'] else ' 본 학습 기준 미충족.'
    elif c['delta_mm']<0 or c['fail_delta']<0:
        line += ' 일부 지표 개선. 세 seed 판정 참조.'
    else:
        line += ' 이번 seed에서 두 지표 개선 없음.'
    return line


def render(d,unknown=False):
    state = 'UNKNOWN · 연결 또는 갱신 확인 필요' if unknown else STATES.get(d['state'],'배정 중')
    rows = d['results']
    lines=['# T-016 · 실험별 진행 및 결과', '',
           f"45번 집계 {stamp(d['at'])} KST · {state} · 신규 배정 마감 12-21 07:00 KST",
           '', '평가 범위는 검증 자료다. 수치는 예비 결과이며 Δ는 후보에서 기준군을 뺀 값이다. 음수면 오차 또는 실패가 감소했다.',
           '', '## 진행 중','']
    if not d['active']:
        lines.append('실행 중인 작업 없음')
    for r in d['active']:
        stage = r['stage']
        step = '입력 및 고정 자세 검사' if stage!='train' else f"{r['epoch']}/{60 if r['n']==512 else 200} epoch"
        if 'last_val' in r:
            e,v = r['last_val']
            step += f" · {e} epoch 검증 평균 {v:.3f} mm"
        lines.append(f"- {label(r)} · {step} · {stamp(r['start'])} 시작")
    lines.extend(['','## 종료 순서',''])
    for r in rows[:0:-1]:
        lines += [f"**{stamp(r['end'])} · {label(r)}**", '',outcome(r),'']
        if 'mean' not in r:
            continue
        lines += [f"- 이동 {r['trans']:.3f} mm · 회전 {r['rot']:.2f}° · RMSE p95 {r['rmse95']:.3f} mm · 하악 p95 {r['tail']:.3f} mm · 5 mm 초과 {r['gt5']}건",
                  f"- 매 20 epoch RMSE (mm) "+' → '.join(f'{x:.2f}' for x in r['curve']),
                  f"- 순학습 {r['train_s']/60:.1f}분 · 최대 할당 {r['peak']:.0f} MiB · AMP 재시도 {r['retries']}회"]
        for key in ('A4','A5'):
            if key in r:
                lines.append(f"- A2의 {key} 대비 "+delta(r[key]))
        if r['n']==3419 and 'cnn' in r:
            lines.append('- 2026·3026·4026 자세별 Δ (mm) '+' / '.join(f'{v:+.3f}' for v in r['cnn']['poses_delta_mm']))
        lines.append('')
    if len(rows)==1:
        lines.append('신규 완료 실험 없음')
    lines.extend(['','## 3개 학습 seed 합산 판정',''])
    for k,g in sorted(d['gates'].items()):
        rating = '우선 확대' if g['priority'] else '통과' if g['passed'] else '보류'
        lines.append(f"- {k} {rating} · 개선 {g['votes']}/3 · 평균 Δ {g['delta']:+.3f} mm · 90° 초과 {g['fail_pp']:+.2f}%p · 하악 p95 {g['tail_pct']:+.2f}%")
    if not d['gates']:
        lines.append('3개 seed 대조 결과 대기')
    lines.extend(['','## 기준 및 근거','',label(rows[0]),'',outcome(rows[0]),'',
                  '512건 파일럿은 128건 1자세, 3,419건 본 학습은 428건 3자세다. 본 학습 실패 수는 1,284개 자세를 기준으로 세고 신뢰구간은 사례별 자세 평균 차이를 10,000회 복원추출한다. 학습 seed 변동과 다중 비교는 이 구간에 포함하지 않는다.',
                  '', '45번 VoxelMIP/runs/T-016 아래 각 실험의 train/final.pt 및 train/validation, reports 디렉터리를 참조한다. [설계](TASK.md) · [검토 기록](RESULTS.md)'])
    return '\n'.join(lines)+'\n'


def record(d):
    status,results = HERE/'STATUS.md',HERE/'RESULTS.md'
    done = results.read_text()
    for r in d['results'][1:]:
        mark = '### '+r['id']+' · '
        if mark not in done:
            with results.open('a') as f:
                print(f"\n{mark}{stamp(r['end'])} KST · 자동 집계 · Unverified\n\n{label(r)} · {stamp(r['start'])} 시작. {outcome(r)}",file=f)
                if 'sha' in r:
                    print(f"\n최종 SHA-256 `{r['sha']}`. 후발 대조군 비교와 3개 seed 판정은 [실험별 보고](REPORTS.md)에 갱신한다.",file=f)
    event = ', '.join(r['id'] for r in d['active']) or '배정 없음'
    marker = f"집계 {len(d['results'])-1}건 · {event} · {STATES.get(d['state'],'배정 중')}"
    if marker not in status.read_text():
        state = 'IN_PROGRESS' if d['active'] else 'REVIEW' if d['state']=='cutoff' else 'BLOCKED'
        with status.open('a') as f:
            print(f"\n## 2026-{stamp(d['at'])} KST · {state} · 담당 Codex 자동 기록\n\n{marker}. 45번 public.json 기준. 오류와 다음 배정은 [보고](REPORTS.md) 참조. 신규 승인은 기존 범위를 넘을 때 필요하다.",file=f)


def main():
    lock = open(__file__,'r')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    old = None
    target = HERE/'REPORTS.md'
    while datetime.now(ZONE)<CUT+timedelta(days=2):
        try:
            d = get()
            stale = not d['closed'] and (datetime.now(ZONE)-datetime.fromisoformat(d['at'])).total_seconds()>120
            report = render(d, stale)
            record(d)
            old = d
        except Exception as exc:
            print(datetime.now(ZONE).isoformat(),type(exc).__name__,flush=True)
            if old is None:
                time.sleep(30)
                continue
            report = render(old,True)
        tmp = target.with_suffix('.partial')
        tmp.write_text(report)
        tmp.replace(target)
        if old and old['closed']:
            return
        time.sleep(30)


if __name__=='__main__':
    main()
