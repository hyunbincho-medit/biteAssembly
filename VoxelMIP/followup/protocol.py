"""Decision criteria and paired validation for the December C4/C5 study."""
from datetime import datetime
import json
from pathlib import Path
import numpy as np

END = datetime.fromisoformat('2026-12-21T07:00:00+09:00')
STAGES = ['mix','independent','0','1','2','3']
SEEDS = (2026,3026,4026)
FACTORS = {
    'frame': 'Switch half the minibatches to independent rotations of both jaws.',
    'yaw': 'Add consistency of left angular and translation velocities under reorientation of the upper input.',
    'endpoint': 'Add corresponding upper surface point loss at the predicted endpoint.',
    'translation': 'Increase translation MSE weight from 1 to 3.',
    'small': 'Sample the 0-15 degree input bin for half the minibatches, retain the default mixture for the rest.',
    'large': 'Sample the 90-180 degree input bin for half the minibatches, retain the default mixture for the rest.',
    'rotation': 'Add geodesic error of the predicted rotation endpoint.',
    'late': 'Bias training time towards the last part of the integration path.',
    'freeze': 'Freeze the current encoder for the matched continuation.',
}


def read(path):
    return json.loads(Path(path).read_text())


def write(path,obj):
    path = Path(path)
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False))
    tmp.replace(path)


def diagnosis(scores,yaw=None,curve=None):
    mix = scores['mix']
    gap = scores['independent']['rmse_mm']-mix['rmse_mm']
    bins = [scores[str(j)]['rmse_mm'] for j in range(4)]
    angles = bins[3]-bins[0]
    flags = []
    if curve:
        vals = [row['val']['rmse_mm'] for row in curve if 'val' in row]
        best = min(vals)
        if len(vals)>=4 and min(vals[-3:]) > best*1.05:
            flags.append(('freeze',f'Last three RMSE values exceed best {best:.2f} mm by >5%. Check encoder drift.'))
    if gap > max(.5,.1*mix['rmse_mm']):
        flags.append(('frame',f'Independent inputs cost {gap:.2f} mm. Check reference-frame dependence.'))
    if yaw is not None and yaw > 15:
        flags.append(('yaw',f'Compensated 90-degree residual {yaw:.2f} deg. Test rotation consistency.'))
    if abs(angles) > max(.5,.1*mix['rmse_mm']):
        flags.append(('large' if angles>0 else 'small',f'Large minus small input RMSE {angles:+.2f} mm. Check angle coverage.'))
    if mix['rot_gt90']>.01 or mix['rot_deg']>10:
        flags.append(('rotation',f"Mean rotation {mix['rot_deg']:.2f} deg, >90 deg {mix['rot_gt90']:.2%}."))
    if mix['trans_mm']>2:
        flags.append(('translation',f"Mean translation error {mix['trans_mm']:.2f} mm."))
    if mix['rmse_mm']>2 or mix['rmse_lt5']<.95:
        flags.append(('endpoint',f"RMSE {mix['rmse_mm']:.2f} mm, <5 mm {mix['rmse_lt5']:.2%}."))
    if mix['rmse_mm']>2:
        flags.append(('late','Test late-time refinement after more specific hypotheses.'))
    return flags


def paired(candidate,baseline):
    """Axis 0 = independent validation cases. Average repeated poses before resampling."""
    assert candidate.shape==baseline.shape and candidate.ndim==3
    d = (candidate[:,:,2]-baseline[:,:,2]).mean(1)
    rng = np.random.default_rng(2026)
    ci = np.quantile(rng.choice(d,(10000,len(d))).mean(1),[.025,.975])
    return dict(delta_mm=float(d.mean()),ci95=ci.tolist(),improved=int((d<0).sum()),
                poses_delta_mm=(candidate[:,:,2]-baseline[:,:,2]).mean(0).tolist())


def accept(compare,previous,trial):
    return (compare['ci95'][1]<0 and max(compare['poses_delta_mm'])<0
            and trial['mix']['rot_gt90']<=previous['mix']['rot_gt90']+.01
            and trial['mix']['p95_lower']<=previous['mix']['p95_lower']*1.05
            and all(trial[key]['rmse_mm']<=previous[key]['rmse_mm']*1.05+.1 for key in STAGES))


def history(directory):
    root = Path(directory)
    results = []
    for p in sorted(root.glob('round-*/decision.json')):
        results.append(read(p))
    return results
