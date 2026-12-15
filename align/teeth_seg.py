"""치아 분할 마스크 만들기 (teethseg venv에서 실행)

ai-modules/modules/teethseg3d 의 predict_teeth_segment_3d로 정점별 FDI 번호를 구하고,
치아 여부(fdi>0)와 FDI를 cache/seg/{set}.npz 에 저장합니다. (메쉬는 저장하지 않음)

주의:
- 하악은 FDI 후처리(used_post_process_fdi=True)에서 assert로 실패하는 경우가 있어 후처리를 끕니다.
  base 제거에는 치아/비치아 구분만 필요해서 FDI 번호 보정은 필요 없습니다.
- 모델 객체가 첫 호출의 후처리 설정을 기억하므로, 이 프로세스에서는 항상 False로만 호출합니다.

환경 (torch_280 위에 만든 venv, 바인딩 wheel 설치):
    /home/hbcho/venvs/teethseg/bin/python teeth_seg.py --sets-csv <set 열이 있는 CSV>
"""
import argparse
import contextlib
import io
import json
import logging
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ai-modules', default='/mnt/d/repo_AI/ai-modules')
    ap.add_argument('--sets-csv', required=True)
    ap.add_argument('--cache-dir', default=os.path.join(HERE, 'cache'))
    a = ap.parse_args()

    sys.path.insert(0, a.ai_modules)
    sys.path.insert(0, os.path.join(a.ai_modules, 'modules', 'teethseg3d'))
    logging.disable(logging.WARNING)
    with contextlib.redirect_stdout(io.StringIO()):
        from modules.teethseg3d import predict_main
    P = predict_main.predictor

    out_dir = os.path.join(a.cache_dir, 'seg')
    os.makedirs(out_dir, exist_ok=True)
    sets = pd.read_csv(a.sets_csv, encoding='utf-8-sig')['set'].tolist()
    for i, s in enumerate(sets):
        out = os.path.join(out_dir, s + '.npz')
        files = json.load(open(os.path.join(a.cache_dir, s + '.files.json'), encoding='utf-8'))
        if os.path.exists(out) and json.loads(str(np.load(out)['files'])) == files:
            print('[%d/%d] %s cached' % (i + 1, len(sets), s), flush=True)
            continue
        z = np.load(os.path.join(a.cache_dir, s + '.npz'))
        res, msg = {}, []
        for pose in ('upper', 'lower'):
            t = time.time()
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    r = P.predict_teeth_segment_3d((z[pose + '_v'].astype(np.float64), z[pose + '_f'].astype(np.int64)),
                                                   pose, used_post_process_fdi=False)
                fdi = np.asarray(r.fdi_per_vertex).astype(np.uint8)
                msg.append('%s %.0f%% %d개 %.1fs' % (pose, 100 * (fdi > 0).mean(), len(set(np.unique(fdi)) - {0}), time.time() - t))
            except Exception as ex:
                fdi = np.zeros(len(z[pose + '_v']), np.uint8)
                msg.append('%s 실패 %s' % (pose, type(ex).__name__))
            res[pose + '_fdi'] = fdi
        np.savez_compressed(out, files=json.dumps(files), **res)
        print('[%d/%d] %s %s' % (i + 1, len(sets), s, ' / '.join(msg)), flush=True)


if __name__ == '__main__':
    main()
