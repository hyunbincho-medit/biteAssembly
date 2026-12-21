"""T-014: MOCA와 GARF의 한 세트 추론 시간과 GPU 메모리를 같은 장비에서 잽니다 (val, 정답 미사용 경로만 시간 측정).

실행 (레포 루트):
  /data1/hbcho/envs/moca/bin/python MOCA/bench_infer.py --model moca --exp_name e016_long800 --out MOCA/runs/bench/moca.json
  /data1/hbcho/envs/garf/bin/python MOCA/bench_infer.py --model garf --exp_name bite_garf_pub --out MOCA/runs/bench/garf.json

측정 항목 (세트마다, batch 1, 앞 warmup 세트는 버림):
  prep_s    점 표본·입력 자세 만들기(sample_pair, CPU)
  gpu_s     모델 추론 전체(predict_pairs: 입력 묶기, 인코더, 생성 단계, 변환 복원). 앞뒤 cuda.synchronize
  select_s  MOCA 최종 절차의 답 10개 medoid 고르기(CPU)
  refine_s  고른 답 하나의 접촉 후처리(CPU, 한 프로세스)
메모리: 설정마다 torch 최대 할당·예약량, nvidia-smi가 본 이 프로세스의 사용량(CUDA 기본 점유 포함).
처리량: batch 16으로 같은 세트를 다시 돌려 세트당 평균 시간도 기록합니다(기존 평가 기록과 비교용).
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

REFINE_KW = {  # 각 모델의 val에서 정한 후처리 설정 (MOCA: refine_moca.EXTRA_SETTINGS, GARF: apply_garf.SETTINGS와 같은 값)
    'moca': ('w05_a15_l0', {'sigma': 0.5, 'sigma0': 1.5, 'band': 3.0, 'lam_t': 0.0, 'lam_r': 0.0}),
    'garf': ('w07_a15_lp', None),
}


def smi_used_mib():
    try:
        out = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, timeout=20).stdout
        for line in out.strip().splitlines():
            pid, mem = [x.strip() for x in line.split(',')]
            if int(pid) == os.getpid():
                return int(mem)
    except Exception:
        pass
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, help='moca | garf')
    ap.add_argument('--exp_name', required=True)
    ap.add_argument('--subset', default='val')
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--warmup', type=int, default=5)
    ap.add_argument('--variant', default='full')
    ap.add_argument('--tput_batch', type=int, default=16)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    import pandas as pd
    import torch
    from bitedata import refine as rf
    from bitedata.metrics import point_rmse_mm
    from bitedata.poses import pose_rng, sample_pair
    from scipy.spatial import cKDTree

    cut_prob = 1.0 if a.variant == 'cut' else 0.0
    torch.manual_seed(0)
    if a.model == 'moca':
        sys.path.insert(0, os.path.join(ROOT, 'MOCA'))
        import moca_bite as mb
        conf = json.load(open(os.path.join(mb.RUNS_DIR, 'LOG', a.exp_name, 'bite_config.json'), encoding='utf-8'))
        flags = conf['flags']
        mb.apply_flags(flags)
        ck = os.path.join(mb.RUNS_DIR, 'saved_model', a.exp_name, 'best.ckpt')
        model, _, _ = mb.build_model(ck, zero_local=True, rpf_ckpt=flags.get('encoder_ckpt') or None,
                                     encoder_trainable=bool(flags.get('encoder_trainable')))
        model = model.cuda().eval()
        model.prior_std = float(model.prior_std) * 0.5
        areas = mb.load_areas()
        num_points = mb.N_SURF
        inp = conf['bite']

        def run(pairs, cfg):
            n, tta = (1, False) if cfg == 'one_answer' else (10, True)
            Ts = mb.predict_pairs(model, pairs, areas, inp['scale_mm'], n, steps=5, tta=tta)
            return [[np.asarray(Ts[k][b]) for k in range(n)] for b in range(len(pairs))]
        configs = ['one_answer', 'final_k10']
        desc = {'one_answer': '답 1개, 5단계, 잡음 ×0.5', 'final_k10': '답 10개, 5단계, 잡음 ×0.5, 회전 앙상블 (최종 절차)'}
        refine_kw = REFINE_KW['moca'][1]
    else:
        sys.path.insert(0, os.path.join(ROOT, 'GARF'))
        from garf_common import predict_pairs
        from eval_bite import load_model
        import refine.apply_garf as ag
        runs = os.path.join(ROOT, 'GARF', 'runs')
        conf = json.load(open(os.path.join(runs, 'LOG', a.exp_name, 'bite_config.json'), encoding='utf-8'))
        model, ck = load_model('best', os.path.join(runs, 'saved_model', a.exp_name))
        model = model.cuda().eval()
        num_points = conf['flags']['num_points']
        inp = conf['bite']

        def run(pairs, cfg):
            Ts = predict_pairs(model, pairs, 1, 20, True)
            return [[np.asarray(Ts[0][b])] for b in range(len(pairs))]
        configs = ['one_answer']
        desc = {'one_answer': '답 1개, 20단계, one-step 초기화 (T-004·T-007·T-015 평가 설정)'}
        refine_kw = ag.SETTINGS[REFINE_KW['garf'][0]]

    sc = inp['scale_mm']
    split = pd.read_csv(inp['split_csv'], encoding='utf-8-sig')
    names = split.loc[split['split'] == a.subset, 'set'].tolist()[:a.n + a.warmup]
    static_mb = torch.cuda.memory_allocated() / 2**20
    n_params = sum(p.numel() for p in model.parameters())
    res = {'model': a.model, 'exp_name': a.exp_name, 'ckpt': ck, 'gpu': torch.cuda.get_device_name(0),
           'torch': torch.__version__, 'subset': a.subset, 'variant': a.variant, 'n_timed': a.n, 'warmup': a.warmup,
           'num_points_per_jaw': num_points, 'n_params_m': n_params / 1e6, 'weights_alloc_mib': static_mb,
           'torch_threads': torch.get_num_threads(), 'refine_setting': REFINE_KW[a.model][0],
           'started': time.strftime('%Y-%m-%d %H:%M:%S'), 'configs': {}}

    def make_pair(name):
        z = np.load(os.path.join(inp['points_dir'], name + '.npz'))
        p = sample_pair(z, pose_rng(name, inp['pose_seed']), num_points, cut_prob=cut_prob, rot_mode=inp['rot_mode'],
                        max_deg=inp['max_deg'], trans_mm=inp['trans_mm'], scale=sc)
        p['set'] = name
        return z, p

    # 준비: 점 파일을 한 번씩 읽어 디스크 캐시 영향을 없애고, 설정마다 2세트로 첫 호출(커널 준비)을 끝낸다.
    for n in names:
        make_pair(n)
    torch.cuda.reset_peak_memory_stats()
    for cfg in configs:
        for n in names[:2]:
            run([make_pair(n)[1]], cfg)
    torch.cuda.synchronize()
    res['first_call_peak_alloc_mib'] = torch.cuda.max_memory_allocated() / 2**20
    res['first_call_peak_reserved_mib'] = torch.cuda.max_memory_reserved() / 2**20
    res['first_call_nvidia_smi_process_mib'] = smi_used_mib()

    for cfg in configs:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        rec = []
        smi_peak = 0
        for i, name in enumerate(names):
            t0 = time.perf_counter()
            z, pair = make_pair(name)
            t1 = time.perf_counter()
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            Tk = run([pair], cfg)[0]
            torch.cuda.synchronize()
            t3 = time.perf_counter()
            K = len(Tk)
            if K > 1:
                D = np.zeros((K, K))
                for x in range(K):
                    for y in range(x + 1, K):
                        D[x, y] = D[y, x] = point_rmse_mm(pair['src_points'], Tk[x], Tk[y], sc)
                T = Tk[int(D.sum(1).argmin())]
            else:
                T = Tk[0]
            t4 = time.perf_counter()
            up, lp, ln = (np.asarray(z[k], np.float64) for k in
                          (f'upper_{a.variant}_p', f'lower_{a.variant}_p', f'lower_{a.variant}_n'))
            ln = ln / np.linalg.norm(ln, axis=1, keepdims=True)
            tree = cKDTree(lp)
            A0 = rf.to_world(T, pair['N_ref'], pair['N_src'])
            rf.refine(up, lp, ln, A0, tree=tree, **refine_kw)
            t5 = time.perf_counter()
            if i % 20 == 0:
                smi_peak = max(smi_peak, smi_used_mib() or 0)
            if i >= a.warmup:
                rec.append({'set': name, 'prep_s': t1 - t0, 'gpu_s': t3 - t2, 'select_s': t4 - t3, 'refine_s': t5 - t4})
        df = pd.DataFrame(rec)
        smi_peak = max(smi_peak, smi_used_mib() or 0)
        c = {'desc': desc[cfg],
             'peak_alloc_mib': torch.cuda.max_memory_allocated() / 2**20,
             'peak_reserved_mib': torch.cuda.max_memory_reserved() / 2**20,
             'nvidia_smi_process_mib': smi_peak}
        for col in ['prep_s', 'gpu_s', 'select_s', 'refine_s']:
            c[col] = {'median': float(df[col].median()), 'mean': float(df[col].mean()), 'p95': float(df[col].quantile(0.95))}
        c['total_median_s'] = float((df.prep_s + df.gpu_s + df.select_s + df.refine_s).median())
        # 처리량 (batch tput_batch): 입력 준비 제외, 추론만
        torch.cuda.reset_peak_memory_stats()
        pairs = [make_pair(n)[1] for n in names[a.warmup:]]
        run(pairs[:a.tput_batch], cfg)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for j in range(0, len(pairs), a.tput_batch):
            run(pairs[j:j + a.tput_batch], cfg)
        torch.cuda.synchronize()
        c['batch'] = {'batch_size': a.tput_batch, 'gpu_s_per_set': (time.perf_counter() - t0) / len(pairs),
                      'peak_alloc_mib': torch.cuda.max_memory_allocated() / 2**20,
                      'peak_reserved_mib': torch.cuda.max_memory_reserved() / 2**20,
                      'nvidia_smi_process_mib': smi_used_mib()}
        res['configs'][cfg] = c
        df.to_csv(a.out.replace('.json', f'_{cfg}_sets.csv'), index=False, encoding='utf-8-sig')
        print(cfg, json.dumps(c, ensure_ascii=False), flush=True)
    res['ended'] = time.strftime('%Y-%m-%d %H:%M:%S')
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
