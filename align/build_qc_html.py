"""base 컷 점검 결과 HTML 뷰어 (sap 환경). 이미지가 들어 있는 단일 HTML 파일을 만듭니다.

입력: qc_render/pick.csv (set, group), qc_render/tooth_lost_check.csv, 디코딩 캐시
세트마다 [정면 | 측면] 렌더(저장된 base_cut_params.csv를 로더 함수로 적용), 수치, 육안 판정.
색: 남김 상악 파랑/하악 빨강(치아 라벨은 밝게), 제거 회색, 제거된 치아 라벨 노랑.

실행:
    /home/hbcho/miniconda3/envs/sap/bin/python -I build_qc_html.py                       # 1차 결과
    /home/hbcho/miniconda3/envs/sap/bin/python -I build_qc_html.py --v2                  # 보완 재시험 결과
    /home/hbcho/miniconda3/envs/sap/bin/python -I build_qc_html.py --full                # 보완판 전체 결과 점검
    /home/hbcho/miniconda3/envs/sap/bin/python -I build_qc_html.py --tooth               # 치아끼리 파고듦 재측정 점검
"""
import argparse
import base64
import html
import json
import os
import struct
import sys
import zlib
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import base_cut_pilot as bcp  # noqa: E402

bcp.W, bcp.H = 520, 400  # 렌더 크기 (render()가 모듈 전역을 참조)
import base_cut_qc_render as qr  # noqa: E402

BASE = bcp.BASE
QDIR = os.path.join(BASE, 'docs', 'eda_out', 'base_cut_all', 'qc_render')
CACHE = os.path.join(BASE, 'align', 'cache_all')

GROUPS = {
    'random': '무작위 40세트',
    'upside_down': '정렬 뒤집힘',
    'keep_lt30': '남는 비율 30% 미만',
    'd_lt6': 'd < 6mm',
    'seg_fail': '분할 실패 표본',
    'fallback': '수평면 대체 표본',
    'd_gt16': 'd > 16mm 표본',
    'bite': '교합 어긋남 후보',
    'review': '교합 확인 필요',
    'pen_small': '소량 파고듦 표본 (1~999)',
    'flipfix': '방향 보정',
    't_bad': '치아 기준 걸림 (학습 세트)',
    't_border': '치아 기준선 근처 (학습 세트)',
    't_na': '치아 측정 불가 + 메쉬 기준 초과 (학습 세트)',
    't_restore': '제외됨 → 되돌릴 후보 (치아 파고듦 거의 없음)',
    't_excl_ok': '제외됨 → 제외 유지 (치아도 파고듦)',
}
# 렌더 육안 판정 (2026-12-11). 나머지 세트: 실제 치아 손상 보이지 않음.
VERDICT = {
    'set_0910': '치아 잘림 (하악)', 'set_1004': '치아 잘림 (하악)', 'set_4114': '치아 잘림 (하악)',
    'set_0250': '치아 잘림 (하악)', 'set_1171': '치아 잘림 (정렬 뒤집힘)', 'set_3347': '치아 잘림 (총의치, 정렬 뒤집힘)',
    'set_2380': '치아 잘림 (총의치, 정렬 뒤집힘)', 'set_3826': '치아 잘림 (총의치, 정렬 뒤집힘)',
    'set_3548': '치아 잘림 (총의치, 정렬 뒤집힘)', 'set_0554': '애매 (하악 분할 실패)',
}


def png_bytes(img):
    h, w, _ = img.shape
    raw = b''.join(b'\x00' + img[y].tobytes() for y in range(h))
    ch = lambda t, d: struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d) & 0xffffffff)
    return (b'\x89PNG\r\n\x1a\n' + ch(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0))
            + ch(b'IDAT', zlib.compress(raw, 6)) + ch(b'IEND', b''))


def job(args):
    s, img = qr.one(args)
    return s, base64.b64encode(png_bytes(img)).decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--v2', action='store_true', help='보완 재시험 결과(qc_render/v2) 사용')
    ap.add_argument('--tooth', action='store_true', help='치아끼리 파고듦 재측정 결과 점검 (base_cut_all_v2/tooth_pen)')
    ap.add_argument('--full', action='store_true', help='보완판 전체 결과(base_cut_all_v2) 사용, 점검 대상은 base_cut_all_v2/qc_render/pick.csv')
    a = ap.parse_args()
    global CACHE, QDIR
    title = '보완 재시험 (방향 보정 + 교합 어긋남 지표)' if a.v2 else '1차 결과'
    tp = None
    if a.tooth:
        a.v2 = True
        CACHE = os.path.join(BASE, 'align', 'cache_qc')
        W2 = os.path.join(BASE, 'data', 'eda_out', 'base_cut_all_v2')
        QDIR = os.path.join(W2, 'tooth_pen')
        p_csv, q_csv = os.path.join(W2, 'base_cut_params.csv'), os.path.join(W2, 'base_cut_qc.csv')
        out = os.path.join(QDIR, 'tooth_pen_viewer.html')
        title = '치아끼리 파고듦 재측정'
        tp = pd.read_csv(os.path.join(QDIR, 'tooth_pen_all.csv'), encoding='utf-8-sig').set_index('set')
    elif a.full:
        a.v2 = True
        CACHE = os.path.join(BASE, 'align', 'cache_qc')
        W2 = os.path.join(BASE, 'data', 'eda_out', 'base_cut_all_v2')
        QDIR = os.path.join(W2, 'qc_render')
        p_csv, q_csv = os.path.join(W2, 'base_cut_params.csv'), os.path.join(W2, 'base_cut_qc.csv')
        out = os.path.join(QDIR, 'base_cut_qc_viewer_full.html')
        title = '보완판 전체 4,314세트: 교합 어긋남 점검'
    elif a.v2:
        CACHE = os.path.join(BASE, 'align', 'cache_qc')
        p_csv, q_csv = os.path.join(QDIR, 'v2', 'params.csv'), os.path.join(QDIR, 'v2', 'qc.csv')
        out = os.path.join(QDIR, 'base_cut_qc_viewer_v2.html')
    else:
        p_csv = os.path.join(BASE, 'data', 'eda_out', 'clean_all', 'base_cut_params.csv')
        q_csv = os.path.join(BASE, 'data', 'eda_out', 'clean_all', 'base_cut_qc.csv')
        out = os.path.join(QDIR, 'base_cut_qc_viewer.html')
    pick = pd.read_csv(os.path.join(QDIR, 'pick.csv'), encoding='utf-8-sig')
    tl = os.path.join(QDIR, 'tooth_lost_check.csv')
    lost = pd.read_csv(tl, encoding='utf-8-sig').set_index('set') if os.path.exists(tl) else \
        pd.DataFrame(index=list(dict.fromkeys(pick['set'])), columns=['upper_tooth_lost', 'lower_tooth_lost'], dtype=float)
    if a.v2:  # 잘린 치아 라벨 비율을 보완판 컷으로 다시 계산
        from base_cut_apply import cut_mask
        P0 = pd.read_csv(p_csv, encoding='utf-8-sig').set_index('set')
        for s in lost.index:
            z = np.load(os.path.join(CACHE, s + '.npz')); sg = np.load(os.path.join(CACHE, 'seg', s + '.npz'))
            for pose in ('upper', 'lower'):
                t = sg[pose + '_fdi'] > 0
                k = cut_mask(z[pose + '_v'].astype(np.float64), P0.loc[s].to_dict(), pose)
                lost.loc[s, pose + '_tooth_lost'] = float((~k[t]).mean()) if t.any() else np.nan
    P = pd.read_csv(p_csv, encoding='utf-8-sig').set_index('set')
    Q = pd.read_csv(q_csv, encoding='utf-8-sig').set_index('set')
    # clean_all 쪽은 제외 세트가 빠져 있으므로, 전체 4,314세트가 있는 백업본을 사용
    T = pd.read_csv(os.path.join(BASE, 'docs', 'eda_out', 'clean_all', 'backup_20261211', 'align_transforms_all.csv'),
                    encoding='utf-8-sig').set_index('set')
    sets = list(dict.fromkeys(pick['set']))
    jobs = []
    for s in sets:
        M = T.loc[s, bcp.MC].to_numpy(float).reshape(4, 4) if T.loc[s, 'status'] in ('ok', '확인 필요') else np.eye(4)
        if bool(Q.loc[s].get('flip_mismatch', False)):  # 보완판: 방향 불일치 세트는 180° 보정한 정렬로 보여줌
            M = np.diag([1.0, -1.0, -1.0, 1.0]) @ M
        jobs.append((s, P.loc[s].to_dict(), M, CACHE))
    with Pool(6) as p:
        imgs = dict(p.map(job, jobs))

    items = []
    for s in sets:
        p, q, l = P.loc[s], Q.loc[s], lost.loc[s]
        f = lambda x: None if pd.isna(x) else float(x)
        items.append({
            'set': s, 'img': imgs[s], 'groups': list(pick.loc[pick.set == s, 'group']),
            'verdict': VERDICT.get(s[:8], ''),
            'align': str(q['align_status']), 'upside': bool(q.get('upside_down', False)),
            'fallback': bool(q['normal_fallback']), 'tilt': f(q['pca_tilt_deg']),
            'flipfix': bool(q.get('flip_mismatch', False)), 'pen': f(q.get('bite_pen_n')), 'p01': f(q.get('bite_pen_p01')),
            'bite': bool(q.get('bite_misaligned', False)),
            'tpen': None if tp is None or s not in tp.index else f(tp.loc[s, 'tooth_pen_n']),
            'tp01': None if tp is None or s not in tp.index else f(tp.loc[s, 'tooth_pen_p01']),
            'u': {'m': p['upper_method'], 'd': f(p['upper_d']), 'keep': f(q['upper_keep']), 'lost': f(l['upper_tooth_lost'])},
            'l': {'m': p['lower_method'], 'd': f(p['lower_d']), 'keep': f(q['lower_keep']), 'lost': f(l['lower_tooth_lost'])},
        })
    counts = {g: int((pick.group == g).sum()) for g in GROUPS}
    page = TEMPLATE.replace('__DATA__', json.dumps(items, ensure_ascii=False)) \
                   .replace('__GROUPS__', json.dumps(GROUPS, ensure_ascii=False)) \
                   .replace('__COUNTS__', json.dumps(counts))
    page = page.replace('__TITLE__', title)
    open(out, 'w', encoding='utf-8').write(page)
    print(out, '%.1f MB' % (os.path.getsize(out) / 1e6))


TEMPLATE = r"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><title>base 컷 점검 결과</title>
<style>
body{margin:0;font-family:system-ui,'Malgun Gothic',sans-serif;background:#16171b;color:#ddd}
header{position:sticky;top:0;background:#1f2026;padding:10px 16px;border-bottom:1px solid #333;z-index:2}
h1{font-size:17px;margin:0 0 6px}
.legend span{display:inline-block;margin-right:14px;font-size:13px}
.sw{display:inline-block;width:12px;height:12px;border-radius:2px;margin-right:4px;vertical-align:-1px}
.btns{margin-top:8px}
button{background:#2b2d35;color:#ddd;border:1px solid #444;border-radius:4px;padding:4px 10px;margin:2px;cursor:pointer;font-size:13px}
button.on{background:#3b6fd8;border-color:#3b6fd8;color:#fff}
main{padding:12px 16px}
.card{display:flex;gap:14px;background:#1f2026;border:1px solid #2e3038;border-radius:6px;margin-bottom:10px;padding:8px}
.card.bad{border-color:#d84040}
.card.warn{border-color:#d8a840}
.card img{height:260px;cursor:zoom-in;border-radius:4px}
.info{font-size:13px;line-height:1.6;min-width:300px}
.info b{font-size:14px;color:#fff}
.tag{display:inline-block;background:#2b2d35;border-radius:3px;padding:0 6px;margin:1px 3px 1px 0;font-size:12px}
.v{font-weight:600}.v.bad{color:#ff7070}.v.warn{color:#f0c060}.v.ok{color:#7c7}
table{border-collapse:collapse;margin-top:4px}td,th{padding:1px 8px;border-bottom:1px solid #2e3038;text-align:right}
th{color:#999;font-weight:normal}td:first-child,th:first-child{text-align:left}
.hi{color:#ff7070;font-weight:600}
#zoom{display:none;position:fixed;inset:0;background:rgba(0,0,0,.9);z-index:9;align-items:center;justify-content:center;cursor:zoom-out}
#zoom img{max-width:96vw;max-height:94vh}
</style></head><body>
<header>
<h1>base 컷 점검 결과 — __TITLE__ — <span id="n"></span></h1>
<div class="legend">
<span><i class="sw" style="background:#2f7fd0"></i>상악 남김</span>
<span><i class="sw" style="background:#d84040"></i>하악 남김</span>
<span><i class="sw" style="background:#82bef5"></i><i class="sw" style="background:#f58c8c"></i>치아 라벨(남김)</span>
<span><i class="sw" style="background:#5f5f5f"></i>제거</span>
<span><i class="sw" style="background:#ffdc00"></i>제거된 치아 라벨</span>
<span style="color:#999">왼쪽: 정면, 오른쪽: 측면 · 이미지 클릭 시 확대</span>
</div>
<div style="font-size:12px;color:#999;margin-top:4px">노랑이 받침대·핀 위에만 있으면 잘못 붙은 치아 라벨이라 잘리는 것이 맞습니다. 실제 치아(밝은색이어야 할 부분)가 회색·노랑이면 문제입니다.</div>
<div class="btns" id="btns"></div>
</header>
<main id="list"></main>
<div id="zoom" onclick="this.style.display='none'"><img id="zimg"></div>
<script>
const D=__DATA__, G=__GROUPS__, C=__COUNTS__;
let cur='all';
const pct=x=>x==null?'-':(100*x).toFixed(1)+'%', mm=x=>x==null?'-':x.toFixed(1);
function btn(key,label,n){const b=document.createElement('button');b.textContent=label+' ('+n+')';b.dataset.k=key;
 b.onclick=()=>{cur=key;draw()};document.getElementById('btns').appendChild(b)}
btn('all','전체',D.length);
btn('verdict','1차 육안 판정: 문제',D.filter(d=>d.verdict).length);
if(D.some(d=>d.pen!=null)){
 btn('bite','교합 어긋남 후보',D.filter(d=>d.bite).length);
 btn('review','교합 확인 필요',D.filter(d=>!d.bite&&d.pen>=1000).length);
 btn('flipfix','방향 보정',D.filter(d=>d.flipfix).length);}
for(const k in G) btn(k,G[k],C[k]);
function draw(){
 document.querySelectorAll('button').forEach(b=>b.classList.toggle('on',b.dataset.k===cur));
 const F={all:d=>true,verdict:d=>d.verdict,bite:d=>d.bite,review:d=>!d.bite&&d.pen>=1000,flipfix:d=>d.flipfix};
 const L=D.filter(d=>(F[cur]||(d=>d.groups.includes(cur)))(d));
 document.getElementById('n').textContent=L.length+'세트';
 document.getElementById('list').innerHTML=L.map(d=>{
  const cls=d.verdict.startsWith('치아')?'bad':(d.verdict?'warn':'');
  const row=(name,j)=>`<tr><td>${name}</td><td>${j.m}</td><td>${mm(j.d)}</td><td>${pct(j.keep)}</td><td class="${j.lost>0.05?'hi':''}">${pct(j.lost)}</td></tr>`;
  return `<div class="card ${cls}"><img src="data:image/png;base64,${d.img}" onclick="zoom(this)">
  <div class="info"><b>${d.set}</b><br>
  ${d.groups.map(g=>`<span class="tag">${G[g]}</span>`).join('')}<br>
  1차 육안 판정: <span class="v ${cls||'ok'}">${d.verdict||'문제 없음'}</span><br>
  정렬: ${d.align}${d.flipfix?' · <span class="hi">방향 불일치 → 180° 보정</span>':''}${d.upside?' · <span class="hi">위아래 뒤집힘 → 자르지 않음</span>':''}${d.fallback?' · 수평면 대체':''} · 기울기 ${mm(d.tilt)}°
  ${d.tpen===undefined?'':`<br><b style="font-size:13px">치아끼리 파고듦: <span class="${d.tpen>=1000&&d.tp01<=-2?'hi':''}">${d.tpen==null?'측정 불가 (치아 분할 부족)':d.tpen.toLocaleString()+'개 · 1분위 깊이 '+mm(d.tp01)+'mm'}</span></b>`}
  ${d.pen==null?'':`<br>교합 어긋남(메쉬 전체): 1mm 넘게 파고든 정점 <span class="${d.pen>=1000?'hi':''}">${d.pen.toLocaleString()}</span>개 · 1분위 깊이 ${mm(d.p01)}mm${d.bite?' · <span class="hi">제외 후보</span>':(d.pen>=1000?' · <span class="v warn">확인 필요</span>':'')}`}
  <table><tr><th></th><th>방법</th><th>d(mm)</th><th>남는 비율</th><th>잘린 치아 라벨</th></tr>
  ${row('상악',d.u)}${row('하악',d.l)}</table>
  <div style="color:#888;font-size:11px;margin-top:4px">방법 B1: 치아 깊이+3mm 평면 + 치아 범위 상자 · A13: 분할 실패로 13mm 고정 평면 · NONE: 자르지 않음</div>
  </div></div>`}).join('');
}
function zoom(i){document.getElementById('zimg').src=i.src;document.getElementById('zoom').style.display='flex'}
draw();
</script></body></html>"""

if __name__ == '__main__':
    main()
