"""GARF 체크포인트(Lightning state_dict) → garf_ts.GarfBite 가중치 이름 바꾸기와 적재 점검 (T-018).

원본 이름 563개 중 추론에 쓰지 않는 1단계 분할 head(feature_extractor.batch_norm.*, coarse_segmenter.*) 9개만 뺍니다.
나머지는 하나도 빠지거나 남지 않아야 합니다(load_ckpt가 확인).
"""
import hashlib
import os
import re
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from garf_ts import GarfBite  # noqa: E402

UNUSED_PREFIXES = ('feature_extractor.batch_norm.', 'feature_extractor.coarse_segmenter.')
BLOCK_MAP = [('cpe.0.', 'cpe_conv.'), ('cpe.1.', 'cpe_fc.'), ('cpe.2.', 'cpe_norm.'), ('norm1.0.', 'norm1.'),
             ('attn.qkv.', 'attn.qkv.'), ('attn.proj.', 'attn.proj.'), ('norm2.0.', 'norm2.'),
             ('mlp.0.fc1.', 'mlp.fc1.'), ('mlp.0.fc2.', 'mlp.fc2.')]
LAYER_MAP = [('norm1.timestep_embbedder.linear_1.', 'norm1.ts_linear_1.'),
             ('norm1.timestep_embbedder.linear_2.', 'norm1.ts_linear_2.'), ('norm1.linear.', 'norm1.linear.'),
             ('norm2.timestep_embbedder.linear_1.', 'norm2.ts_linear_1.'),
             ('norm2.timestep_embbedder.linear_2.', 'norm2.ts_linear_2.'), ('norm2.linear.', 'norm2.linear.'),
             ('self_attn_to_qkv.', 'self_qkv.'), ('self_attn_to_out.0.', 'self_out.'),
             ('global_attn_to_qkv.', 'global_qkv.'), ('global_attn_to_out.0.', 'global_out.'), ('norm3.', 'norm3.'),
             ('ff.net.0.proj.', 'ff_geglu.proj.'), ('ff.net.2.', 'ff_out.')]


def _sub(rest, table):
    for a, b in table:
        if rest.startswith(a):
            return b + rest[len(a):]
    raise KeyError(rest)


def map_key(k):
    """원본 키 → GarfBite 키. 추론에 쓰지 않는 키는 None."""
    if k.startswith(UNUSED_PREFIXES):
        return None
    e = 'feature_extractor.encoder.'
    if k.startswith(e):
        r = k[len(e):]
        if r.startswith('embedding.stem.conv.'):
            return 'encoder.stem_conv.' + r[len('embedding.stem.conv.'):]
        if r.startswith('embedding.stem.norm.'):
            return 'encoder.stem_norm.' + r[len('embedding.stem.norm.'):]
        m = re.match(r'enc\.enc(\d)\.block(\d+)\.(.*)', r)
        if m:
            s, i, rest = int(m[1]), int(m[2]), m[3]
            base = f'encoder.enc0.{i}.' if s == 0 else f'encoder.enc.{s - 1}.blocks.{i}.'
            return base + _sub(rest, BLOCK_MAP)
        m = re.match(r'enc\.enc(\d)\.down\.(.*)', r)
        if m:
            s, rest = int(m[1]), m[2]
            return f'encoder.enc.{s - 1}.down.' + _sub(rest, [('proj.', 'proj.'), ('norm.0.', 'norm.')])
        m = re.match(r'dec\.dec(\d)\.up\.(.*)', r)
        if m:
            s, rest = int(m[1]), m[2]
            return f'encoder.dec.{2 - s}.up.' + _sub(rest, [('proj.0.', 'proj.'), ('proj.1.', 'proj_norm.'),
                                                            ('proj_skip.0.', 'skip.'), ('proj_skip.1.', 'skip_norm.')])
        m = re.match(r'dec\.dec(\d)\.block(\d+)\.(.*)', r)
        if m:
            s, i, rest = int(m[1]), int(m[2]), m[3]
            return f'encoder.dec.{2 - s}.blocks.{i}.' + _sub(rest, BLOCK_MAP)
        raise KeyError(k)
    d = 'denoiser.'
    if k.startswith(d):
        r = k[len(d):]
        if r.split('.')[0] in ('ref_part_emb', 'shape_embedding', 'param_fc'):
            return k
        m = re.match(r'transformer_layers\.(\d+)\.(.*)', r)
        if m:
            return f'denoiser.layers.{m[1]}.' + _sub(m[2], LAYER_MAP)
        m = re.match(r'(mlp_out_trans|mlp_out_rot)\.(\d)\.(.*)', r)
        if m:
            return f'denoiser.{m[1]}.l{m[2]}.{m[3]}'
    raise KeyError(k)


def read_state_dict(path):
    try:
        ck = torch.load(path, map_location='cpu', weights_only=True)
    except Exception:
        ck = torch.load(path, map_location='cpu', weights_only=False)
    return ck.get('state_dict', ck), {k: ck[k] for k in ('epoch', 'global_step') if k in ck}


def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def default_perms(seed=0):
    """원본을 torch.manual_seed(seed)로 한 쌍만 실행할 때 PTv3가 쓰는 CPU randperm(4) 4번."""
    g = torch.Generator().manual_seed(seed)
    return torch.stack([torch.randperm(4, generator=g) for _ in range(4)])


def load_ckpt(path, half_attention=True, subm_mode=0, perms_seed=0):
    """체크포인트 → (GarfBite eval, 보고 dict). 빠진 키·남는 키·모양 불일치가 있으면 실패."""
    sd, meta = read_state_dict(path)
    model = GarfBite(half_attention=half_attention, subm_mode=subm_mode)
    target = model.state_dict()
    new, unused = {}, []
    for k, v in sd.items():
        nk = map_key(k)
        if nk is None:
            unused.append(k)
            continue
        assert nk not in new, f'중복 대상 {nk}'
        assert nk in target, f'대상 없음 {k} → {nk}'
        assert tuple(target[nk].shape) == tuple(v.shape), f'모양 다름 {k} {tuple(v.shape)} → {tuple(target[nk].shape)}'
        new[nk] = v
    new['perms'] = default_perms(perms_seed)
    missing = sorted(set(target) - set(new))
    assert not missing, f'빠진 키 {missing}'
    model.load_state_dict(new, strict=True)
    model.eval()
    n_val = sum(v.numel() for k, v in sd.items() if not k.startswith(UNUSED_PREFIXES))
    report = {'ckpt': os.path.abspath(path), 'n_src_tensors': len(sd), 'n_loaded': len(new) - 1,
              'n_unused': len(unused), 'unused': unused, 'n_values_loaded': n_val, 'perms': new['perms'].tolist(),
              **meta}
    return model, report
