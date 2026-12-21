"""T-020: build a train-only split or stratify frozen predictions, never modify split_v1."""
import argparse
import hashlib
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from bitedata import REPO_ROOT, SPLIT_CSV

ROOT = Path(REPO_ROOT) / 'refine/runs/T-020'
CLEAN = ROOT / 'split_v1_clean.csv'
EXPECTED = {'train': 3419, 'val': 428, 'test': 428}
GAPS = {'train': 104, 'val': 13, 'test': 13}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def measure(path):
    from scipy.spatial import cKDTree
    with np.load(path) as data:
        upper, lower = (data[j + '_full_p'].astype(float) for j in ('upper', 'lower'))
    if upper.shape != (8192, 3) or lower.shape != (8192, 3):
        raise ValueError('unexpected point shape')
    tree = cKDTree(lower)
    # A sampled pair supplies an upper bound. Keep it if no pair is closer.
    bound = tree.query(upper[::128])[0].min()
    return min(bound, tree.query(upper, distance_upper_bound=bound)[0].min())


def indexed(path):
    df = pd.read_csv(path, encoding='utf-8-sig', dtype={'set': str})
    if df['set'].isna().any():
        raise ValueError('missing ID')
    return df.set_index('set', verify_integrity=True)


def groups(base, audit):
    if not base.index.sort_values().equals(audit.index.sort_values()):
        raise ValueError('ID mismatch')
    audit = audit.loc[base.index]
    if not base.split.equals(audit.split):
        raise ValueError('split mismatch')
    gap = audit.gap_min.astype(float)
    if not np.isfinite(gap).all() or (gap < 0).any():
        raise ValueError('invalid distance')
    return gap > 0.5


def build(base, audit):
    floating = groups(base, audit)
    if (base.split.value_counts().to_dict() != EXPECTED or
            base.split[floating].value_counts().to_dict() != GAPS):
        raise ValueError('unexpected split or gap counts, review before release')
    clean = base.loc[~(floating & (base.split == 'train'))]
    files = {'split_v1_clean.csv': clean, 'gap_audit.csv': audit.loc[base.index, ['split', 'gap_min']],
             'excluded_train.csv': base.loc[floating & (base.split == 'train')]}
    hashes = {'split_v1.csv': digest(SPLIT_CSV)}
    for name, table in files.items():
        path = ROOT / name
        data = table.to_csv(lineterminator='\n').encode('utf-8-sig')
        if path.exists() and path.read_bytes() != data:
            raise ValueError('existing version differs: ' + name)
        if not path.exists():
            path.write_bytes(data)
        hashes[name] = digest(path)
    if not indexed(CLEAN).equals(clean):
        raise ValueError('roundtrip mismatch')
    meta = dict(sha256=hashes, counts=clean.split.value_counts().to_dict(), gap_gt_mm=0.5)
    (ROOT / 'manifest.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(meta)


def clean_path():
    hashes = json.loads((ROOT / 'manifest.json').read_text())['sha256']
    if digest(SPLIT_CSV) != hashes['split_v1.csv'] or digest(CLEAN) != hashes[CLEAN.name]:
        raise ValueError('T-020 split checksum mismatch')
    return str(CLEAN)


def training_split(args):
    """Only opt-in training commands use the clean split. Keep resume cohorts fixed."""
    config = Path(args.runs_dir) / 'LOG' / args.exp_name / 'bite_config.json'
    if args.resume and config.exists():
        flags = json.loads(config.read_text(encoding='utf-8'))['flags']
        if flags.get('clean_v1', False) != args.clean_v1:
            raise ValueError('cannot change training split on resume')
    elif args.resume and args.clean_v1:
        raise ValueError('cannot verify training split on resume')
    if not args.clean_v1:
        return SPLIT_CSV
    if getattr(args, 'drop_gap_mm', 0) > 0:
        raise ValueError('choose --clean_v1 or --drop_gap_mm')
    path = clean_path()
    args.train_split_sha256 = digest(path)
    if args.resume and args.train_split_sha256 != flags.get('train_split_sha256'):
        raise ValueError('clean split changed on resume')
    return path


def report(pred, floating, metric, before=None, contact_loss=None):
    if pred.empty or not pred.index.isin(floating.index).all():
        raise ValueError('empty predictions or unexpected IDs')
    columns = [metric] + ([before] if before else []) + ([contact_loss] if contact_loss else [])
    if len(set(columns)) != len(columns):
        raise ValueError('metrics must have distinct columns')
    values = pred[columns].astype(float)
    if contact_loss and not values[contact_loss].isin([0, 1]).all():
        raise ValueError('expected binary contact loss')
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError('invalid metric')
    gap = floating.loc[pred.index]
    result = {}
    for key, frame in [('all', values), ('clean', values[~gap]), ('gap', values[gap])]:
        x = frame[metric]
        stats = result[key] = {'n': len(x)}
        if len(x):
            stats.update(median=float(x.median()), p95=float(x.quantile(.95)), gt5=int((x > 5).sum()))
            if contact_loss:
                stats['contact_loss_rate'] = float(frame[contact_loss].mean())
            if before:
                delta = x - frame[before]
                stats.update(before_median=float(frame[before].median()), delta_median=float(delta.median()),
                             worse_rate=float((delta > 0).mean()), worse_ge1=int((delta >= 1).sum()))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    b = sub.add_parser('build')
    source = b.add_mutually_exclusive_group(required=True)
    source.add_argument('--audit', type=Path)
    source.add_argument('--points', type=Path)
    b.add_argument('--val-points', type=Path)
    b.add_argument('--workers', type=int, default=3)
    r = sub.add_parser('report')
    r.add_argument('predictions', type=Path)
    r.add_argument('--split', required=True, choices=EXPECTED)
    r.add_argument('--metric', default='rmse_mm')
    r.add_argument('--before')
    r.add_argument('--contact-loss')
    args = parser.parse_args()
    base = indexed(SPLIT_CSV)
    if args.command == 'report':
        clean_path()
        path = ROOT / 'gap_audit.csv'
        if digest(path) != json.loads((ROOT / 'manifest.json').read_text())['sha256'][path.name]:
            raise ValueError('audit checksum mismatch')
        mask = groups(base, indexed(path))
        result = report(indexed(args.predictions), mask[base.split == args.split], args.metric, args.before, args.contact_loss)
        print(json.dumps(result, indent=2))
        return
    ROOT.mkdir(exist_ok=True, parents=True)
    if args.audit:
        audit = indexed(args.audit)
    else:
        audit = base[['split']].copy()
        files = [(args.val_points if part == 'val' and args.val_points else args.points)
                 / (name + '.npz') for name, part in base.split.items()]
        with Pool(args.workers) as pool:
            audit['gap_min'] = pool.map(measure, files, chunksize=8)
    build(base, audit)


if __name__ == '__main__':
    main()
