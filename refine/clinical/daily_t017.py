"""One local, standalone morning edition per KST date. No model invocation."""
from datetime import datetime,timedelta
from html import escape
from pathlib import Path
import json
import subprocess
import fcntl
from .heartbeat import PROBE,KST,HOST,END
from .morning_report import table,save,stamp,pair,change

CACHE=HOST/'daily-cache.json'
DEST=Path('tasks/T-017')

def collect():
    script=PROBE+'\n'+Path(__file__).with_name('daily_snapshot_t017.py').read_text()
    call=['ssh','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=8',
          '-p','22','hbcho@10.100.16.160','cd /data1/hbcho/biteAssembly/refine/runs/T-017/work && python3 -IB -']
    lines=subprocess.check_output(call,input=script,text=True,timeout=40,stderr=subprocess.PIPE)
    status,data=map(json.loads,lines.splitlines())
    if status['stop'] or data['stop']:
        raise SystemExit(0)
    data['jobs']=status['jobs']
    data['queues']=status['queues']
    return data

def penetration_section(results):
    names={'screen':'설계 표본 A','repeat':'설계 표본 B',
           'extra_screen':'추가 표본 A','extra_repeat':'추가 표본 B'}
    cohorts={}
    for run in results:
        for tag,s in run.get('penetration',{}).items():
            group=cohorts.setdefault(tag,{'GT':s['gt']})
            for level in ('L0','L4','L6'):
                for arm,z in s[level].items():
                    key={'base':'T-007','prior':'E098','trial':run['name'].split('/')[0]}[arm]
                    group[level,key]=z
    if not cohorts:
        return ''
    parts=['<section><h2>관통 깊이와 접촉 보존</h2><p>각 표본은 학습용 스캔 64쌍입니다. '
           '최대 관통 깊이의 목표 범위는 0.05~0.20 mm입니다. 관통점 비율은 전체 상악 점 중 하악 2 mm 이내에서 0.5 mm보다 깊이 파고든 점의 비율입니다. '
           '점 기반 근사치이며, 수치가 작아도 접촉이 사라지거나 자세가 틀릴 수 있습니다.</p>']
    for tag,group in cohorts.items():
        gt=group['GT']
        parts.append(f'<h3>{names[tag]}</h3><p>기록 교합의 최대 관통 중앙값은 {gt["median"]:.3f} mm이며 '
                     f'범위 안 {gt["in_range"]}건, 초과 {gt["over"]}건, 틈 {gt["gap"]}건입니다.</p>')
        rows=[]
        for k in ('L0','L4','L6'):
            for label in ('T-007','E098','E103','E104'):
                z=group.get((k,label))
                if z is None:
                    continue
                rows.append([k,label,f"{z['median']:.3f}",z['in_range'],z['over'],
                             f"{z['pen_frac']:.4%}",f"{z['rmse_median']:.3f}",f"{z['rmse_p95']:.3f}",
                             z['over2'],z['over5'],f"{z['recall']:.1%}" if z['recall'] is not None else '—'])
        parts.append(table(['교란','후처리','최대 깊이 중앙값','범위 안','초과','관통점 비율',
                           'RMSE 중앙값','P95','>2 mm','>5 mm','접촉 재현율'],rows))
    parts.append('<p class="sub">L0은 교란 없음, L4는 1 mm·1°, L6는 5 mm·5°입니다. '
                 '깊이와 오차는 mm 단위입니다.</p>')
    if ('L6','E103') in cohorts.get('repeat',{}):
        parts.append('<p>E103은 접촉 소실이 늘어 기각했습니다.</p>')
    if 'extra_repeat' in cohorts and ('L6','E104') in cohorts['extra_repeat']:
        parts.append('<p>E104는 기존 접촉점을 보존했지만 최대 깊이 0.20 mm 초과 건수가 줄지 않아 채택을 보류했습니다.</p>')
    parts.append('</section>')
    return ''.join(parts)


def build(data,now,online):
    date=now.strftime('%Y-%m-%d')
    header=Path(__file__).with_name('morning_template.html').read_text().split('<header>')[0]
    parts=[header.replace('2026.12.22',date),f'<header><strong>T-017　/　{date}　07시 아침 보고</strong>'
           '<h1>교합 후처리 연구</h1><p>160번 서버 · 한국시간 기준　/　'+
           (stamp(data['time'])+' 집계' if data else '자료 확인 불가')+'</p></header>']
    if not online:
        parts.append('<aside>서버 조회에 실패했습니다. 현재 상태는 확인할 수 없습니다. 아래 수치는 마지막으로 저장한 시점 기준입니다.</aside>')
    if data:
        start=(now.replace(hour=7,minute=0,second=0,microsecond=0)-timedelta(days=1)).timestamp()
        recent=[r for r in data['results'] if r['end']>=start]
        parts.append('<section><h2>전날 오전 7시 이후 실행 결과</h2>')
        if recent:
            parts.append(table(['실험','종료 시각','처리 건수','사전 기준'],[
                [r['name'],stamp(r['end']),r.get('n','—'),r['state']] for r in recent]))
        else:
            parts.append('<p>집계 시점까지 새로 종료된 실험이 없습니다.</p>')
        parts.append('<h3>집계 시점의 진행 상황</h3>')
        if data['jobs']:
            parts.append(table(['실험','상태','완료 건수','계획 건수'],[
                [j['stage'],'확인 필요' if not j['live'] else
                 '기록 지연' if data['time']-j['updated']>=900 else '진행 중',
                 j.get('completed','—'),j.get('n','—')] for j in data['jobs']]))
        else:
            parts.append('<p>실행 중으로 확인된 실험이 없습니다.</p>')
        if data['queues']:
            parts.append('<p>선행 실험 종료 또는 검산을 기다리는 후속 작업　'+escape(', '.join(data['queues']))+'</p>')
        if data['issues']:
            parts.append('<aside>완료 기록 또는 형식을 확인할 수 없어 비교에서 제외한 항목　'+escape(', '.join(data['issues']))+'</aside>')
        parts.append('</section>')
        parts.append(penetration_section(data['results']))
        for tag,name in [('repeat','반복 검증'),('screen','1차 탐색')]:
            rows=[(r['name'],r['stages'][tag]) for r in data['results'] if tag in r.get('stages',{})]
            if not rows:
                continue
            key,(a,b,c)=rows[-1]
            parts.append(f'<section><div class="label">T-007 대비 · {name} · 각 1,200건</div><h2>{escape(key)}의 큰 교란 조건</h2>'
                         f'<p>5 mm 이동과 5° 회전에서 평균 오차가 {pair(c)} mm로 바뀌었습니다. '
                         f'5 mm 초과는 {c["base5"]}건에서 {c["new5"]}건이 됐고 새로 초과한 사례는 {c["new_over"]}건입니다.</p>')
            parts.append(table(['실험','교란 없음','1 mm · 1°','5 mm · 5°','5 mm 초과¹','1 mm 이상 악화¹','접촉 소실 증가 / 감소²'],
                [[k,pair(x),pair(y),pair(z),f"{z['base5']} → {z['new5']}",z['worse'],
                  f"{y['loss']} / {y['gain']}" if y['loss'] is not None and y['gain'] is not None else '미확인'] for k,(x,y,z) in rows]))
            parts.append('<p class="sub">평균 상악 표본점 RMSE(mm)를 기존 → 후보 순으로 표시했습니다. '
                         '¹ 큰 교란 조건의 건수이며 악화는 T-007과 비교합니다. ² 1 mm·1°에서 기록된 교합 접촉을 더 잃거나 덜 잃은 건수입니다.</p></section>')
    parts.append('<section><h2>해석 범위</h2><p>학습용 스캔에 인위적으로 오차를 준 결과입니다. 같은 표본을 여러 알고리즘에 사용했으므로 행을 합산할 수 없습니다. '
                 '사전 기준 통과만으로 실제 모델 예측의 성능이나 임상적 유효성을 확정할 수 없습니다.</p></section>'
                 '<footer>내부 연구용 · T-017 · 비식별 집계</footer></main></body></html>')
    return ''.join(parts)

def main():
    now=datetime.now(KST)
    if not (datetime(2026,12,23,7,tzinfo=KST)<=now<END and now.hour>=7):
        return
    if (HOST/'STOP').exists() or (HOST.parent/'STOP').exists():
        return
    out=DEST/f"REPORT_{now:%Y-%m-%d}_0700.html"
    with (HOST/'daily.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if out.exists():
            return
        try:
            data=collect()
            save(CACHE,json.dumps(data,ensure_ascii=False))
            online=True
        except (subprocess.SubprocessError,OSError,ValueError,KeyError):
            data=json.loads(CACHE.read_text()) if CACHE.exists() else None
            online=False
        save(out,build(data,now,online))
        print(out,'online' if online else 'offline',flush=True)

if __name__=='__main__':
    main()
