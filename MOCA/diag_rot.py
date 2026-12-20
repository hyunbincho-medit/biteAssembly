"""T-014: 큰 회전 실패(>90°)가 180° 근처(뒤집힘)에 몰리는지 세트별 평가 CSV로 확인합니다.

사용: python MOCA/diag_rot.py 이름=CSV경로 [이름=CSV경로 ...]
"""
import sys

import numpy as np
import pandas as pd

BINS = [0, 5, 15, 30, 60, 90, 120, 150, 170, 180.1]


def main():
    rows = []
    for arg in sys.argv[1:]:
        name, path = arg.split('=', 1)
        d = pd.read_csv(path, encoding='utf-8-sig')
        r = d['rot_err_deg'].to_numpy()
        h, _ = np.histogram(r, BINS)
        big = r[r > 90]
        rows.append({'name': name, 'n': len(r), 'rot>90': (r > 90).mean(), 'rot>150|>90': (big > 150).mean() if len(big) else np.nan,
                     'rot>170|>90': (big > 170).mean() if len(big) else np.nan,
                     'rmse_med(rot<=30)': d.loc[r <= 30, 'rmse_mm'].median(),
                     **{f'{BINS[i]:g}-{BINS[i + 1]:g}': h[i] / len(r) for i in range(len(h))}})
    out = pd.DataFrame(rows).set_index('name')
    with pd.option_context('display.width', 250, 'display.max_columns', 30, 'display.float_format', '{:.3f}'.format):
        print(out)


if __name__ == '__main__':
    main()
