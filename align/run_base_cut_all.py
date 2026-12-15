"""전체 세트 base 컷 드라이버: 청크(기본 200세트)마다 디코딩 → 정렬 → 치아 분할 → 컷 숫자 계산 → 디코딩 캐시 삭제.

- 단계마다 환경이 달라서 하위 프로세스로 실행합니다.
- GPU 단계(정렬, 분할)는 한 스레드에서 차례로, CPU 단계(디코딩, 계산)는 별도 스레드에서 겹쳐 실행합니다.
- 청크 폴더에 '{단계}.done' 파일을 남겨, 다시 실행하면 끝난 단계는 건너뜁니다.
- 디코딩 캐시는 최대 2청크 앞까지만 만들어 디스크 사용량을 제한합니다(세트당 약 16MB).
- 마지막에 청크 결과를 eda_out/clean_all/ 의 CSV 3개로 합칩니다.
- --params-only <정렬 행렬 CSV>: 정렬·분할은 건너뛰고(저장된 결과 재사용) 디코딩 → 컷 숫자 계산만 다시 합니다.

실행 (sap 환경):
    /home/hbcho/miniconda3/envs/sap/bin/python -I run_base_cut_all.py
"""
import argparse
import csv
import os
import queue
import subprocess
import threading
import time

# 병렬 프로세스마다 수치 연산 스레드를 여럿 띄우면 CPU를 서로 다퉈 매우 느려짐 → 하위 프로세스는 스레드 1개
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_k] = '1'

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
PY = {
    'meditmesh': '/home/hbcho/miniconda3/envs/meditmesh/bin/python',
    'align': '/home/hbcho/miniconda3/envs/align/bin/python',
    'teethseg': '/home/hbcho/venvs/teethseg/bin/python',
    'sap': '/home/hbcho/miniconda3/envs/sap/bin/python',
}
COLS = ['set', 'swap_upper_lower', 'orientation_flipped', 'upper_file', 'lower_file', 'occlusion_file']
LOCK = threading.Lock()


def log(msg, path):
    line = '%s %s' % (time.strftime('%H:%M:%S'), msg)
    with LOCK:
        print(line, flush=True)
        with open(path, 'a', encoding='utf-8') as f:
            f.write(line + '\n')


def run_stage(cdir, name, cmd, main_log):
    done = os.path.join(cdir, name + '.done')
    if os.path.exists(done):
        return True
    t0 = time.time()
    with open(os.path.join(cdir, name + '.log'), 'w', encoding='utf-8') as lf:
        r = subprocess.run(cmd, cwd=HERE, stdout=lf, stderr=subprocess.STDOUT)
    ok = r.returncode == 0
    if ok:
        open(done, 'w').write('%.0f\n' % (time.time() - t0))
    log('%s %s %s (%.0fs)' % (os.path.basename(cdir), name, 'ok' if ok else 'FAIL rc=%d' % r.returncode,
                              time.time() - t0), main_log)
    return ok


def merge(chunk_dirs, name, out):
    rows, cols = [], None
    for c in chunk_dirs:
        p = os.path.join(c, name)
        if not os.path.exists(p):
            continue
        with open(p, encoding='utf-8-sig', newline='') as f:
            r = csv.DictReader(f)
            cols = cols or r.fieldnames
            for x in r:
                cols += [k for k in x if k not in cols]
                rows.append(x)
    with open(out, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--training-csv', default=os.path.join(BASE, 'data', 'eda_out', 'clean_all', 'training_sets.csv'))
    ap.add_argument('--work-dir', default=os.path.join(BASE, 'docs', 'eda_out', 'base_cut_all'))
    ap.add_argument('--cache-dir', default=os.path.join(HERE, 'cache_all'))
    ap.add_argument('--chunk', type=int, default=200)
    ap.add_argument('--limit', type=int, default=0, help='앞에서부터 이 수의 세트만 (시험용)')
    ap.add_argument('--params-only', default='', help='정렬·분할을 건너뛰고 이 정렬 행렬 CSV로 컷 숫자만 다시 계산')
    ap.add_argument('--out-dir', default=os.path.join(BASE, 'data', 'eda_out', 'clean_all'), help='합친 CSV를 둘 폴더')
    a = ap.parse_args()
    os.makedirs(a.cache_dir, exist_ok=True)
    os.makedirs(os.path.join(a.work_dir, 'chunks'), exist_ok=True)
    main_log = os.path.join(a.work_dir, 'run.log')

    with open(a.training_csv, encoding='utf-8-sig', newline='') as f:
        rows = [{k: r.get(k, '') for k in COLS} for r in csv.DictReader(f)]
    rows.sort(key=lambda r: r['set'])
    if a.limit:
        rows = rows[:a.limit]
    chunks = []
    for i in range(0, len(rows), a.chunk):
        cdir = os.path.join(a.work_dir, 'chunks', 'c%03d' % (i // a.chunk))
        os.makedirs(cdir, exist_ok=True)
        with open(os.path.join(cdir, 'sets.csv'), 'w', encoding='utf-8-sig', newline='') as f:
            w = csv.DictWriter(f, fieldnames=COLS)
            w.writeheader()
            w.writerows(rows[i:i + a.chunk])
        chunks.append((cdir, [r['set'] for r in rows[i:i + a.chunk]]))
    log('시작: %d세트, %d청크' % (len(rows), len(chunks)), main_log)

    q_gpu, q_cpu = queue.Queue(), queue.Queue()
    slots = threading.Semaphore(2)  # 디코딩 캐시가 남아 있는 청크 수 제한

    def decoder():
        for cdir, sets in chunks:
            if os.path.exists(os.path.join(cdir, 'cleanup.done')):
                continue
            slots.acquire()
            ok = run_stage(cdir, 'decode', [PY['meditmesh'], 'decode_sample.py', '--sets-csv',
                                            os.path.join(cdir, 'sets.csv'), '--cache-dir', a.cache_dir,
                                            '--workers', '4'], main_log)
            q_gpu.put((cdir, sets) if ok else None)
        q_gpu.put('END')

    def gpu():
        while True:
            it = q_gpu.get()
            if it == 'END':
                break
            if it is None:
                continue
            cdir, sets = it
            sc = os.path.join(cdir, 'sets.csv')
            if a.params_only:
                q_cpu.put((cdir, sets))
                continue
            ok = run_stage(cdir, 'align', [PY['align'], 'align_sample.py', '--sample-csv', sc, '--out-dir', cdir,
                                           '--cache-dir', a.cache_dir], main_log)
            ok = ok and run_stage(cdir, 'seg', [PY['teethseg'], 'teeth_seg.py', '--sets-csv', sc,
                                                '--cache-dir', a.cache_dir], main_log)
            q_cpu.put((cdir, sets) if ok else None)
            if not ok:
                slots.release()
        q_cpu.put('END')

    def cpu():
        while True:
            it = q_cpu.get()
            if it == 'END':
                break
            if it is None:
                continue
            cdir, sets = it
            ok = run_stage(cdir, 'params', [PY['sap'], '-I', 'base_cut_params.py', '--sets-csv',
                                            os.path.join(cdir, 'sets.csv'), '--transforms',
                                            a.params_only or os.path.join(cdir, 'align_transforms.csv'),
                                            '--cache-dir', a.cache_dir, '--workers', '8',
                                            '--out-params', os.path.join(cdir, 'params.csv'),
                                            '--out-qc', os.path.join(cdir, 'qc.csv')], main_log)
            if ok:
                for s in sets:
                    p = os.path.join(a.cache_dir, s + '.npz')
                    if os.path.exists(p):
                        os.remove(p)
                open(os.path.join(cdir, 'cleanup.done'), 'w').write('ok\n')
            slots.release()

    th = [threading.Thread(target=f) for f in (decoder, gpu, cpu)]
    for t in th:
        t.start()
    for t in th:
        t.join()

    cdirs = [c for c, _ in chunks]
    out = a.out_dir if not a.limit else a.work_dir
    n1 = merge(cdirs, 'params.csv', os.path.join(out, 'base_cut_params.csv'))
    n2 = merge(cdirs, 'qc.csv', os.path.join(out, 'base_cut_qc.csv'))
    n3 = 0 if a.params_only else merge(cdirs, 'align_transforms.csv', os.path.join(out, 'align_transforms_all.csv'))
    pending = [os.path.basename(c) for c in cdirs if not os.path.exists(os.path.join(c, 'cleanup.done'))]
    log('끝: params %d, qc %d, align %d행 → %s / 미완료 청크 %s' % (n1, n2, n3, out, pending or '없음'), main_log)


if __name__ == '__main__':
    main()
