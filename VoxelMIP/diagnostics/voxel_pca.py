"""Exploratory voxel-only PCA correction and read-only validation on saved poses."""
import numpy as np


def arch_frame(volume, fov_mm=160.0):
    """ZYX binary occupancy -> right-handed XYZ frame and occupied centroid."""
    if volume.ndim != 3 or len(set(volume.shape)) != 1:
        raise ValueError("Expected cubic ZYX occupancy")
    xyz = np.argwhere(volume)[:, ::-1].astype(float)
    if len(xyz) < 4:
        raise ValueError("Insufficient occupied cells")
    center = xyz.mean(0)
    xyz -= center
    _, vec = np.linalg.eigh(xyz.T @ xyz)
    width, normal = vec[:, 2], vec[:, 0]
    depth = np.cross(width, normal)
    # Resolve the in-plane sign using the side with larger transverse spread.
    if np.mean((xyz @ width)**2 * (xyz @ depth)) < 0:
        depth, width = -depth, -width
    return np.column_stack([width, normal, depth]), (center + 0.5) * (fov_mm / volume.shape[0]) - fov_mm / 2


def correct_pose(lower, upper, pred):
    """Return lower-to-upper pose in mm. Inputs are two arch_frame outputs and a model pose."""
    low, c = lower
    up, _ = upper
    normal_sign = 1 if up[:, 1] @ pred[:3, :3] @ low[:, 1] >= 0 else -1
    r = up @ np.diag([normal_sign, normal_sign, 1]) @ low.T
    pose = np.eye(4)
    pose[:3, :3] = r
    pose[:3, 3] = pred[:3, 3] + (pred[:3, :3] - r) @ c
    return pose


def metrics(pose, truth, points):
    diff = points @ (pose[:3, :3] - truth[:3, :3]).T + pose[:3, 3] - truth[:3, 3]
    cosine = (np.sum(pose[:3, :3] * truth[:3, :3]) - 1) / 2
    return np.rad2deg(np.arccos(np.clip(cosine, -1, 1))), np.linalg.norm(diff, axis=1).mean()


def validate(angles=False):
    from VoxelMIP.angles import AngleCases
    from VoxelMIP.prepare import HERE, SEED, subset
    from VoxelMIP.train_a import Cases

    case_type = AngleCases if angles else Cases
    cases = case_type(subset(3419, 428).query("split=='val'"), 'cuda')
    for run in ('a_e200', 'b32_e200'):
        folder = HERE / 'runs' / run / 'pilot3419'
        results = []
        for key in (('0-15', '15-45', '45-90', '90-180') if angles else (SEED, 3026, 4026)):
            if angles:
                cases.bounds = tuple(map(int, key.split('-')))
                seed = SEED
                path = folder / 'angle_sensitivity' / key
            else:
                seed = key
                path = folder if seed == SEED else folder / f'val-{seed}'
            with np.load(path / 'poses.npz') as saved:
                assert cases.names == saved['names'].tolist()
                preds = saved['pred']
                truths = saved['gt']
            rows = []
            for start in range(0, len(cases.names), 4):
                x, gt, pts, *_ = cases.batch(list(range(start, start+4)), seed, 96)
                np.testing.assert_allclose(gt.cpu().numpy(), truths[start:start+4], atol=1e-5)
                for i, (vx, points) in enumerate(zip(x.cpu().numpy(), pts[:, 0].cpu().numpy())):
                    low, up = map(arch_frame, vx)
                    pred, truth = preds[start+i].astype(float), truths[start+i].astype(float)
                    corrected = correct_pose(low, up, pred)
                    np.testing.assert_allclose(np.linalg.det(corrected[:3, :3]), 1., atol=1e-7)
                    c = np.r_[low[1], 1.]
                    np.testing.assert_allclose(pred @ c, corrected @ c, atol=1e-6)
                    rows.append([metrics(pose, truth, points) for pose in (pred, corrected)])
            result = np.array(rows)
            results.append(result)
            print(run, key, 'base, corrected mean (deg, mm)', result.mean(0),
                  'rot>90', (result[:, :, 0] > 90).sum(0), 'mm<5', (result[:, :, 1] < 5).sum(0))
        if angles:
            continue
        data = np.stack(results)
        per_case = data.mean(0)
        delta = per_case[:, 1, 1] - per_case[:, 0, 1]
        rng = np.random.default_rng(2026)
        means = rng.choice(delta, (10000, len(delta))).mean(1)
        print('3 poses mean', per_case.mean(0), 'case p95 mm', np.percentile(per_case[:, :, 1], 95, axis=0),
              'delta mm', delta.mean(), np.quantile(means, [.025, .975]), 'improved', (delta < 0).sum(),
              'rot>90', (data[:, :, :, 0] > 90).sum((0, 1)), 'mm<5', (data[:, :, :, 1] < 5).sum((0, 1)))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--angles', action='store_true')
    validate(parser.parse_args().angles)
