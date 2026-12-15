"""BiTr 래퍼 공통: 경로 설정, 모델 만들기, 한 쌍 예측.

모델 구성 코드는 upstream/train.py의 main()과 같습니다(원본을 고치지 않으려고 옮겨 적음).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
UPSTREAM = os.path.join(HERE, 'upstream')
RUNS_DIR = os.path.join(HERE, 'runs')
for p in (HERE, REPO_ROOT, UPSTREAM):
    if p not in sys.path:
        sys.path.insert(0, p)


def _patch_dgl():
    """upstream(Model/KeyExtraction.py)이 GPU 그래프에 CPU 텐서로 set_batch_num_nodes/edges를 부르는데,
    dgl 2.x는 장치가 다르면 오류를 냅니다. 원본을 고치지 않으려고 값을 그래프 장치로 옮겨 주는 래퍼를 씌웁니다."""
    import dgl
    import torch
    G = dgl.DGLGraph
    if getattr(G, '_bite_patched', False):
        return
    for name in ('set_batch_num_nodes', 'set_batch_num_edges'):
        orig = getattr(G, name)

        def wrapped(self, val, _orig=orig):
            if torch.is_tensor(val) and val.device != self.device:
                val = val.to(self.device)
            return _orig(self, val)
        setattr(G, name, wrapped)
    G._bite_patched = True


_patch_dgl()

# BiTr가 넣는 법선 축 순서 (escnn 기저 순서에 맞춤, upstream/train.py와 같음)
_NORMAL_PERM = [[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]]


def build_model(FLAGS):
    import numpy as np
    from Model.BiNet import BiSE3TransformerDown as BiSE3Transformer
    from Model.fiber_new import Fiber, fiber_merge, generate_fiber

    max_degree_side = (np.inf, 0)
    fiber_hidden = generate_fiber(FLAGS.feature_max_deg, max_degree_side, FLAGS.feature_num_channels)
    fiber_out = Fiber(fiber={(1, 0): FLAGS.feature_num_channels, (0, 0): FLAGS.feature_num_channels})
    fiber_in_dict = {}
    if FLAGS.return_normals:
        fiber_in_dict[(1, 0)] = 1
    fiber_in_dict[(0, 0)] = 3 if FLAGS.get_color else 1
    fiber_feature = {'in': Fiber(fiber=fiber_in_dict), 'mid': Fiber(fiber=fiber_hidden), 'out': fiber_out}

    max_degree_side = (1, 1)
    fiber_binet_in = fiber_merge(fiber_feature['out'], fiber_feature['out'], type=FLAGS.merge_type)
    fiber_binet_hidden = generate_fiber(FLAGS.max_deg, max_degree_side, FLAGS.num_channels)
    fiber_binet = {'in': fiber_binet_in, 'mid': Fiber(fiber=fiber_binet_hidden),
                   'out': Fiber(fiber={(1, 1): FLAGS.predict_head, (0, 1): FLAGS.predict_head,
                                       (1, 0): FLAGS.predict_head, (0, 0): 4 * FLAGS.predict_head})}
    return BiSE3Transformer(fiber_feature, FLAGS.feature_num_layers, fiber_binet, FLAGS.num_layers,
                            div=FLAGS.div, n_heads=FLAGS.head, max_deg_total=FLAGS.max_deg, max_degree_side=max_degree_side,
                            feature_max_deg_total=FLAGS.feature_max_deg, merge_type=FLAGS.merge_type,
                            num_head=FLAGS.predict_head, re_convert_k=FLAGS.re_convert_k, num_key_points=FLAGS.num_key_points,
                            key_mean_num=FLAGS.key_mean_num, key_global_merge_coe=FLAGS.key_global_merge_coe)


def predict(model, g_ref, g_src, FLAGS):
    """그래프 한 쌍(배치 가능) → r (B,3,3), t (B,3). src 입력 → ref 입력 변환."""
    import dgl
    import torch
    g1 = g_src.to('cuda')
    g2 = g_ref.to('cuda')
    g_batch = dgl.batch([g1, g2])
    fd = {}
    if FLAGS.return_normals:
        fd[(1, 0)] = torch.einsum('ji,bcj->bci', torch.tensor(_NORMAL_PERM, device='cuda'),
                                  g_batch.ndata['norm_vec'].unsqueeze(1))
    fd[(0, 0)] = g_batch.ndata['c'].reshape((g_batch.ndata['c'].shape[0], -1, 1)) * 0.5
    r, t = model(feature_dict=fd, g=g_batch)[:2]
    return r, t.reshape(r.shape[0], 3)


def make_predict_batch(model, FLAGS):
    """bitedata.monitor용 예측 함수: sample_pair 결과 목록 → 4x4 예측 변환 목록 (src 입력 → ref 입력)."""
    import dgl
    import numpy as np
    import torch
    from ModelNet40.data_utils import convert_to_graph

    def predict_batch(pairs):
        gs = [convert_to_graph(p, k_neighbor=FLAGS.k_neighbor, use_knn=True, type='simple') for p in pairs]
        with torch.no_grad():
            r, t = predict(model, dgl.batch([g[0] for g in gs]), dgl.batch([g[1] for g in gs]), FLAGS)
        T = np.tile(np.eye(4), (len(pairs), 1, 1))
        T[:, :3, :3] = r.double().cpu().numpy()
        T[:, :3, 3] = t.double().cpu().numpy()
        return list(T)

    return predict_batch
