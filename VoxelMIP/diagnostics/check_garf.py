"""Read aggregate GARF validation statistics from the GARF host."""
import hashlib
import numpy as np
import pandas as pd
from bitedata.poses import sample_pair, pose_rng
from bitedata.metrics import rot_err_deg


def main():
    table = pd.read_csv('data/eda_out/clean_all/align_transforms_all.csv', index_col='set')
    fields = [f'lower_m{i}{j}' for i in range(3) for j in range(3)]
    for model, epoch in [('pub', 144), ('scratch', 69), ('pub', 149), ('scratch', 149)]:
        path = f'GARF/runs/LOG/bite_garf_{model}/pred/val_epoch_{epoch:04d}.csv'
        d = pd.read_csv(path).query("variant=='full'").sort_values('set')
        rotations, axes = [], []
        for _, row in d.iterrows():
            name = row['set']
            with np.load('data/points/v1/' + name + '.npz') as points:
                p = sample_pair(points, pose_rng(name, 0), 2500, 0.5)
            assert p['ver'] == 'full'
            rotations.append(p['transform'][:3, :3])
            pred = row[[f'p{k:02d}' for k in range(16)]].to_numpy(dtype=float).reshape(4, 4)[:3, :3]
            assert abs(rot_err_deg(pred, rotations[-1]) - row['rot_err_deg']) < 1e-6
            q = table.loc[name, fields].to_numpy(dtype=float).reshape(3, 3)
            residual = (50 * p['N_ref'][:3, :3]).T @ pred @ (50 * p['N_src'][:3, :3])
            axes.append(np.rad2deg(np.arccos(np.diag(q @ residual @ q.T).clip(-1, 1))))
        print(model, epoch, len(d), hashlib.sha256(np.stack(rotations).tobytes()).hexdigest())
        print('rotation mean, median, count>90', d.rot_err_deg.mean(), d.rot_err_deg.median(),
              (d.rot_err_deg > 90).sum(), 'xyz mean', np.mean(axes, 0))
        print('upper RMSE mean, median', d.rmse_mm.mean(), d.rmse_mm.median())


if __name__ == '__main__':
    main()
