"""Standalone Korean morning report. All case data stays on the experiment host."""
from datetime import datetime, timezone, timedelta
from html import escape
from pathlib import Path
import json
import os
import subprocess
import sys

KST = timezone(timedelta(hours=9))
HOST = Path('refine/runs/T-017/host')
CACHE = HOST/'morning-cache.json'
EDITOR = HOST/'morning-editor.json'
DEST = Path('tasks/T-017/REPORT_2026-12-22_0700.html')
SCREEN = 'E014/anchor1/screen'
FRESH = 'E014/anchor1'
NAMES = {'E012/support1':'E012 · 초기 자세 보존','E013/gate1':'E013 · 접촉 조건 강화',
         SCREEN:'E014 · 탐색',FRESH:'E014 · 별도 평가',
         'E015/recapture1/screen':'E015 · 탐색','E015/recapture1/repeat':'E015 · 재검증',
         'E015/recapture1/holdout':'E015 · 별도 평가','E016/screen1':'E016 · 폐구 완화 탐색'}


def stamp(t):
    return datetime.fromtimestamp(t,KST).strftime('%m월 %d일 %H시 %M분')


def save(p,s):
    tmp = p.with_name('.'+p.name+f'.{os.getpid()}.tmp')
    tmp.write_text(s,encoding='utf-8')
    tmp.replace(p)


def collect():
    remote = Path(__file__).with_name('morning_snapshot.py').read_text()
    call = ['ssh','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=8',
            '-p','22','hbcho@10.100.16.160','cd /data1/hbcho/biteAssembly/refine/runs/T-017/work && python3 -B -']
    raw = subprocess.run(call,input=remote,text=True,capture_output=True,check=True,timeout=35)
    data = json.loads(raw.stdout)
    if not all(t in data['rows'] for t in (SCREEN,'E012/support1','E013/gate1')):
        raise ValueError('reference missing')
    return data


def table(headers, rows):
    return ('<div class="scroll"><table><thead><tr>'+''.join('<th>'+escape(t)+'</th>' for t in headers)+
            '</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+escape(str(c))+'</td>' for c in row)+
            '</tr>' for row in rows)+'</tbody></table></div>')


def change(r):
    if not r['base']:
        return '기준 0'
    pct=(r['new']/r['base']-1)*100
    return f'{abs(pct):.2f}% '+('감소' if pct<0 else '증가' if pct>0 else '동일')


def pair(r):
    return f"{r['base']:.3f} → {r['new']:.3f}"


def comparison(rows, keys):
    return table(['후보 및 표본','건수','교란 없음','1 mm · 1°','5 mm · 5°','5 mm 초과¹'],[
        [NAMES.get(key,key),f"{rows[key][0]['n']:,}",*[pair(r) for r in rows[key]],
         f"{rows[key][2]['base5']} → {rows[key][2]['new5']}"] for key in keys])


def activity(stages):
    state = dict(live='진행 중',stale='갱신 지연',unknown='확인 필요',failed='실행 오류',ended='종료')
    items = []
    for tag,(status,n,total) in stages.items():
        if tag=='E014/anchor1' and total==2400 and n>=1200:
            tag='E014 · 별도 표본'
            n,total=n-1200,1200
        if tag=='E014/quality2':
            tag='E014 · 품질 검산'
        if tag=='E014/quality1' and 'E014/quality2' in stages:
            continue
        if status=='ended' and tag not in ('E014 · 별도 표본','E014 · 품질 검산'):
            continue
        items.append([tag,state[status],f'{n:,} / {total:,}',f'{n/total:.1%}' if total else '—'])
    return table(['작업','상태','저장 건수','진행률'],items) if items else '<p>집계 가능한 진행 기록이 없습니다.</p>'


def build(data, online=True):
    now = datetime.now(KST)
    day = now.strftime('%Y%m%d')
    when = stamp(data['time'])
    rows = data['rows']
    key = FRESH if FRESH in rows else SCREEN
    title = '별도 표본 평가' if key==FRESH else '탐색 결과 · 별도 평가 미완료'
    a,b,c = rows[key]
    delta = c['new5']-c['base5']
    shift = ('동일' if delta==0 else f'{abs(delta)}건 '+('증가' if delta>0 else '감소'))
    trend = ('평균 오차가 줄었습니다.' if b['new']<b['base'] else
             '평균 오차가 늘었습니다.' if b['new']>b['base'] else '평균 오차가 같았습니다.')
    note = ''
    if day=='20261221':
        note = ('<section><div class="label">연구 해설 · 사전 열람</div><h2>작은 오차는 줄었지만 큰 오차를 복구하는 능력은 더 확인해야 합니다</h2>'
                '<p>탐색 1,200건에서 E014는 1 mm·1° 조건의 평균 오차를 기존보다 7.2% 낮췄습니다. '
                '5 mm·5°에서는 최종 오차가 5 mm를 넘은 사례가 364건에서 365건으로 늘었습니다.</p>'
                '<p>별도 표본에서 이 차이가 재현되는지 확인하고, 대응점을 찾기 어려운 경우와 상·하악을 지나치게 가까이 붙이는 경우를 나눠 분석합니다.</p></section>')
    if EDITOR.exists() and day=='20261222':
        try:
            comments = json.loads(EDITOR.read_text())
            edited = EDITOR.stat().st_mtime
            if datetime.fromtimestamp(edited,KST).strftime('%Y%m%d')==day:
                note = '<section><div class="label">연구 해설 · '+stamp(edited)+' 기준</div><h2>'+escape(comments['headline'])+'</h2>'
                for label,name in [('새 결과','development'),('주의할 점','limitation'),('다음 연구','next')]:
                    note += '<p><b>'+label+'</b>　'+escape(comments[name])+'</p>'
                note += '</section>'
        except (ValueError,KeyError,TypeError):
            note=''
    plots = ''
    for label,r in zip(('교란 없음','1 mm · 1°','5 mm · 5°'),(a,b,c)):
        plots += '<div class="plot"><b>'+label+'</b>'
        for field,cls in [('base','base'),('new','new')]:
            plots += f'<div class="bar"><i class="{cls}" style="width:{r[field]/max(4,r["base"],r["new"])*100:.2f}%"></i><span>{r[field]:.3f}</span></div>'
        plots += '</div>'
    q = data.get('quality',[])
    quality = ''
    if q:
        quality = table(['기록 교합의 최소 표본 거리','건수','기존 평균 mm','E014 평균 mm'],
                        [['0.5 mm 이하' if g=='le05' else '0.5 mm 초과',f'{n:,}',f'{old:.3f}',f'{new:.3f}'] for g,n,old,new in q])
        quality += '<p>기록 교합에서 상·하악 표본 사이의 최소 거리로 나눈 결과입니다. 1 mm·1° 교란에서 보정 전보다 오차가 1 mm 이상 커진 사례는 0.5 mm 이하 군에서 1,164건 중 20건(1.7%), 초과 군에서 36건 중 24건(66.7%)이었습니다. 거리가 큰 군은 표본이 적습니다. 이 수치만으로 임상 오류를 판정할 수 없습니다.</p>'
    other = [k for k in rows if k not in ('E012/support1','E013/gate1',SCREEN)]
    extra = comparison(rows,other) if other else '<p>추가 평가가 진행 중입니다. 완료 표식과 해시가 확인된 구간부터 이 표에 반영합니다.</p>'
    if other:
        extra += '<h3>추가 평가의 이득과 손실</h3>'
        extra += table(['후보','1 mm · 1° 평균 변화','접촉 소실 증가 / 감소²','초기 정렬 1 mm 이상 악화³'],
                       [[NAMES.get(k,k),change(rows[k][1]),
                         (str(rows[k][1]['loss'])+' / '+str(rows[k][1]['gain']))
                         if rows[k][1]['loss'] is not None and rows[k][1]['gain'] is not None else '미확인',
                         str(rows[k][0]['severe'])+'건'] for k in other])
        extra += '<p class="sub">² 1 mm · 1° 조건에서 기존 대비 접촉을 더 잃거나 덜 잃은 건수입니다. ³ 정답 위치에서 시작한 뒤 1 mm 이상 움직인 건수입니다.</p>'
    disclaimer = '' if online else '<aside>서버 갱신 실패로 마지막으로 확인된 집계를 표시합니다. 진행 상태도 아래 자료 시점 기준입니다.</aside>'
    if data.get('issues'):
        disclaimer += '<aside>형식 또는 완료 검증이 되지 않아 비교표에서 제외한 항목　'+escape(', '.join(data['issues']))+'</aside>'
    contact = ('접촉 소실이 늘어난 사례는 '+str(b['loss'])+'건, 줄어든 사례는 '+str(b['gain'])+'건입니다.'
               if b['loss'] is not None and b['gain'] is not None else '')
    fields = dict(EDITION='아침 보고' if day=='20261222' else '사전 열람본',
        GENERATED=stamp(now.timestamp()),STAMP=when,WARNING=disclaimer,NOTES=note,POP=title,
        TREND=trend,SHIFT=shift,CHANGE=change(b),MILD=pair(b),SEVERE=f"{c['base5']} → {c['new5']}",
        BASE0=pair(a),N=f"{a['n']:,}",GE1=str(a['severe']),CONTACT=contact,PLOTS=plots,
        COMMON=comparison(rows,['E012/support1','E013/gate1',SCREEN]),EXTRA=extra,
        QUALITY=quality,ACTIVITY=activity(data['stages']))
    html = Path(__file__).with_name('morning_template.html').read_text()
    for name,val in fields.items():
        html = html.replace('@@'+name+'@@',val)
    if '@@' in html or '</html>' not in html or 'E014' not in html:
        raise ValueError('incomplete template')
    return html


def main():
    if (HOST/'STOP').exists() or (HOST.parent/'STOP').exists():
        return
    try:
        if '--cached' in sys.argv:
            raise OSError
        data = collect()
        online = True
    except (OSError,ValueError,KeyError,subprocess.SubprocessError):
        data = json.loads(CACHE.read_text())
        online = False
    html = build(data,online)
    if online:
        save(CACHE,json.dumps(data,ensure_ascii=False))
    save(DEST,html)
    print(stamp(data['time']),DEST,len(html),'live' if online else 'cached',len(data['rows']))


if __name__=='__main__':
    main()
