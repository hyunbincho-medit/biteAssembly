"""Read-only diagnostics. Run from the repository root on the VoxelMIP host."""
import hashlib
import json

import numpy as np
import pandas as pd
import torch

from bitedata.poses import pose_rng, sample_pair
from VoxelMIP.model_a import apply, voxelize
from VoxelMIP.prepare import COUNT, HERE, SEED, digest, subset
from VoxelMIP.train_a import Cases, build_model


def degrees(r):
    return torch.rad2deg(torch.acos(((r.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)))


def common_poses(names):
    # Match the sampling RNG without copying point clouds between hosts.
    dummy = {jaw + '_full_' + key: np.zeros((8192, 3))
             for jaw in ('upper', 'lower') for key in ('p', 'n')}
    matched, poses, rotations = [], [], []
    for i in sorted(range(len(names)), key=names.__getitem__):
        rng = pose_rng(names[i], 0)
        if rng.random() < 0.5:
            continue
        pair = sample_pair(dummy, pose_rng(names[i], 0), 2500, cut_prob=0.5)
        matched.append(i)
        poses.append(np.stack([pair['N_ref'], pair['N_src']]))
        rotations.append(pair['transform'][:3, :3])
    signature = hashlib.sha256(np.stack(rotations).tobytes()).hexdigest()
    assert signature == 'df25b30aa06c903bcc4ac08fc6a8f1eb1b684855f783aca663d3ef89548e2054'
    a = torch.tensor(np.stack(poses), device='cuda')
    a[:, :, :3, :] *= 50
    return matched, a


def paired_ci(values):
    rng = np.random.default_rng(2026)
    means = rng.choice(values, (10000, len(values))).mean(1)
    return np.round([values.mean(), *np.quantile(means, [.025, .975])], 3)


@torch.inference_mode()
def main():
    rows = subset(3419, 428).query("split=='val'")
    cases = Cases(rows, 'cuda')
    ids = list(range(len(rows)))
    garf_ids, garf_pose = common_poses(cases.names)
    fields = [f'lower_m{i}{j}' for i in range(3) for j in range(3)]
    table = pd.read_csv(HERE.parent / 'data/eda_out/clean_all/align_transforms_all.csv', index_col='set')
    # Diagnostic only. Never supplied to either model.
    q = torch.tensor(table.loc[cases.names, fields].to_numpy().reshape(-1, 3, 3), device='cuda')
    assert torch.isfinite(q).all()
    a = cases.poses(ids, SEED)[0].double()
    fixed = a.clone()
    fixed[:, 1, :3, :3] = a[:, 1, :3, :3] @ a[:, 0, :3, :3].mT
    fixed[:, 0, :3, :3] = torch.eye(3, device='cuda')
    lower = fixed.clone()
    lower[:, 0, :3, 3] = 0
    centered = a.clone()
    centered[:, :, :3, 3] = 0
    both = fixed.clone()
    both[:, :, :3, 3] = 0
    # torch.rot90 in (y,x) maps physical (x,y,z) to (y,-x,z).
    z = a.new_tensor([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
    for run in ('a_e200', 'b32_e200'):
        root = HERE / 'runs' / run
        folder = root / 'pilot3419'
        cfg = json.loads((root / 'config.json').read_text())
        assert digest(root / 'cases.csv') == cfg['subset_hash']
        model = build_model(cfg).cuda().eval()
        model.load_state_dict(torch.load(folder / 'last.pt', map_location='cpu', weights_only=True)['model'])
        with np.load(folder / 'poses.npz') as saved:
            assert cases.names == saved['names'].tolist()
            original = torch.tensor(saved['pred'], device='cuda')
        baseline = None
        print(run, digest(folder / 'last.pt'))
        for tag, idx, transforms in [('base', ids, a), ('fixed_R', ids, fixed),
                                    ('fixed_Rt', ids, lower), ('centered', ids, centered),
                                    ('fixed_R_centered', ids, both), ('garf_full', garf_ids, garf_pose)]:
            results, tracking = [], []
            clipped = []
            for start in range(0, len(idx), 4):
                batch = idx[start:start+4]
                t = transforms[start:start+4]
                r = t[:, :, :3, :3]
                world = t.clone()
                world[:, :, :3, 3] -= (r @ cases.centers[batch].unsqueeze(-1)).squeeze(-1)
                gt = world[:, 1] @ torch.linalg.inv(world[:, 0])
                pts = apply(t.float(), cases.points[batch])
                x, clip = voxelize(pts[:, :, :COUNT], 96)
                clipped.append(clip.sum(1))
                pred, bad = model(x)
                assert not bad.item() and torch.isfinite(pred).all()
                if tag == 'base':
                    assert (original[batch] - pred).abs().max() < .01
                    rp = pred[:, :3, :3].double()
                    consistency = []
                    for jaw, expected in enumerate((rp @ z.mT, z @ rp)):
                        xx = x.clone()
                        xx[:, jaw] = torch.rot90(x[:, jaw], 1, (-2, -1))
                        rotated, failed = model(xx)
                        assert not failed.item()
                        consistency.append(degrees(rotated[:, :3, :3].double() @ expected.mT))
                    tracking.append(torch.stack(consistency, 1))
                pred = pred.double()
                residual = r[:, 1].mT @ pred[:, :3, :3] @ r[:, 0]
                axes = q[batch] @ residual @ q[batch].mT
                axis_errors = torch.rad2deg(axes.diagonal(dim1=-2, dim2=-1).clamp(-1, 1).acos())
                lo, up = pts[:, 0, COUNT:].double(), pts[:, 1, COUNT:].double()
                err = (apply(pred, lo) - apply(gt, lo)).norm(dim=-1).mean(1)
                inv_err = apply(torch.linalg.inv(pred), up) - apply(torch.linalg.inv(gt), up)
                rmse = inv_err.square().sum(-1).mean(-1).sqrt()
                results.append(torch.column_stack([degrees(residual), err, rmse, axis_errors]))
            data = torch.cat(results).cpu().numpy()
            print(tag, len(idx), 'clipped cases', (torch.cat(clipped)>0).sum().item(), 'rot lower_mean upper_RMSE x y z; means', data.mean(0).round(3),
                  'medians', np.median(data, 0).round(3), 'rot>90', sum(data[:, 0] > 90))
            if tag == 'base':
                baseline = data
                track = torch.cat(tracking).cpu().numpy()
                print('rot90 inconsistency L U median', np.median(track, 0), 'mean', track.mean(0))
                print('rotation bins 0:30:180', np.histogram(data[:, 0], np.arange(0, 181, 30))[0])
            elif tag != 'garf_full':
                print('paired delta rot and lower_mean', *[paired_ci(data[:, j]-baseline[:, j]) for j in (0, 1)])
        # Rotate the upper alone around its center, using an approximate jaw frame.
        # Check whether the output rotation follows that known action.
        eye = torch.eye(3, device='cuda', dtype=q.dtype)
        assert (q @ q.mT - eye).abs().max() < 1e-4
        for axis in range(3):
            g = z.roll((axis+1, axis+1), dims=(0, 1))
            action = q.mT @ g @ q
            values = []
            for start in range(0, len(ids), 4):
                batch = ids[start:start+4]
                t = a[batch].clone()
                ru = t[:, 1, :3, :3]
                expected = ru @ action[batch] @ ru.mT @ original[batch, :3, :3].double()
                t[:, 1, :3, :3] = ru @ action[batch]
                pts = apply(t.float(), cases.points[batch])
                x, clip = voxelize(pts[:, :, :COUNT], 96)
                pred, failed = model(x)
                assert not failed.item()
                pred = pred[:, :3, :3].double()
                before = original[batch, :3, :3].double()
                values.append(torch.column_stack([degrees(pred @ before.mT), degrees(pred @ expected.mT),
                                                  (clip.sum(1) > 0).double()]))
            values = torch.cat(values).cpu().numpy()
            print('upper 90 around', 'XYZ'[axis], 'response, residual medians',
                  np.median(values[:, :2], 0), 'clipped', values[:, 2].sum())
    print('peak MiB', torch.cuda.max_memory_allocated() / 2**20)


if __name__ == '__main__':
    main()
