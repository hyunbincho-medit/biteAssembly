"""upstream 모델에 bite용으로 덧댄 클래스 (원본 파일은 고치지 않음). Hydra `_target_`으로 만들 수 있게 따로 둡니다.

BiteDenoiserFlowMatching
  원본 DenoiserBase는 __init__에서 인코더를 eval로 두고 파라미터를 고정하지만, Lightning fit이 model.train()을 부르면
  인코더도 다시 학습 모드가 됩니다(BatchNorm 통계가 바뀌고 drop_path 0.3이 켜짐). 인코더를 '고정'한다는 원본 의도대로
  train(mode)를 부를 때마다 인코더를 eval로 되돌립니다. 학습 손실·생성 루프는 원본 그대로입니다.

  unfreeze_encoder(lr_ratio): 인코더 가중치도 학습합니다(원본에 없는 선택). 인코더는 계속 eval 모드라서 BatchNorm 통계와
  drop_path는 고정일 때와 같고, 가중치만 학습률 lr × lr_ratio로 갱신됩니다. 고정 학습과 다른 점을 이것 하나로 둡니다.
"""
import garf_common  # noqa: F401  (sys.path에 upstream 추가)
from assembly.models.denoiser import DenoiserFlowMatching

GEO_DEFAULTS = {'w_point': 0.0, 'w_pen': 0.0, 'monitor': False, 'pen_margin_mm': 0.0, 'pen_band_mm': 3.0,
                'tweight': 't', 'scale_mm': 50.0}


def geo_terms(data_dict, output_dict, sigmas, p):
    """T-015 보조 손실 항 (세트별 값, 가중치 적용 전). 손실은 float32로 계산합니다.

    upstream forward가 이미 계산하는 최종 자세 추정(model_pred_trans, model_pred_rots = 현재 잡음 자세에서 한 번에 간 x0)을 씁니다.
    - point: 추정 자세와 정답 자세로 옮긴 상악 입력점 사이 평균 거리(mm)
    - pen:   추정 자세로 옮긴 상악 점 → 하악 최근접점 접평면 부호 거리 s(mm, +는 하악 바깥).
             하악까지 거리 < pen_band_mm인 점에서 relu(-s - margin)²의 평균 (mm²)
    - pen_gt: 같은 식을 정답 자세에 적용한 값(기록용, 라벨 잡음 정도)
    - w: 시점 가중치. tweight='t'면 1 - σ (σ = 1 순수 잡음, 0 정답), 'none'이면 1.
    """
    import torch
    from pytorch3d import transforms as p3dt
    from pytorch3d.ops import knn_points

    with torch.autocast('cuda', enabled=False):
        pv = data_dict['points_per_part'] != 0
        npp = data_dict['points_per_part']
        assert pv.all() and pv.shape[1] == 2 and (npp[:, 0] == npp[:, 1]).all() and (npp == npp[0, 0]).all(), \
            '기하 손실은 하악·상악 2부품, 같은 점 수일 때만 지원'
        n = int(npp[0, 0])
        pts = data_dict['pointclouds'].float()
        nrm = data_dict['pointclouds_normals'].float()
        sc = data_dict['scale'].float()                               # (B, 2, 1)
        pl = pts[:, :n] * sc[:, 0:1]                                  # 하악: 자세 항등 → 조립 좌표 그대로
        pu = pts[:, n:] * sc[:, 1:2]
        nl = nrm[:, :n] / nrm[:, :n].norm(dim=-1, keepdim=True).clamp_min(1e-8)
        up = slice(1, None, 2)                                        # valid_P 순서: [b0 하악, b0 상악, b1 하악, ...]
        R_pred = p3dt.quaternion_to_matrix(output_dict['model_pred_rots'][up].float())
        t_pred = output_dict['model_pred_trans'][up].float()
        R_gt = p3dt.quaternion_to_matrix(output_dict['gt_rots'][up].float())
        t_gt = output_dict['gt_trans'][up].float()
        x_pred = pu @ R_pred.transpose(1, 2) + t_pred[:, None]
        x_gt = pu @ R_gt.transpose(1, 2) + t_gt[:, None]
        mm = p['scale_mm']
        point = (x_pred - x_gt).norm(dim=-1).mean(1) * mm

        def pen_of(x):
            knn = knn_points(x, pl, K=1)
            idx = knn.idx[..., 0]
            y = torch.gather(pl, 1, idx[..., None].expand(-1, -1, 3))
            ny = torch.gather(nl, 1, idx[..., None].expand(-1, -1, 3))
            s = ((x - y) * ny).sum(-1) * mm
            d = knn.dists[..., 0].clamp_min(0).sqrt() * mm
            depth = torch.relu(-s - p['pen_margin_mm']) * (d < p['pen_band_mm'])
            return (depth ** 2).mean(1), (s < -0.5).float().mean(1)

        pen, pen_frac = pen_of(x_pred)
        with torch.no_grad():
            pen_gt, pen_gt_frac = pen_of(x_gt)
        sig = sigmas.reshape(-1)[up].float().to(point.device)      # upstream get_sigmas는 CPU 텐서를 돌려줌
        w = (1.0 - sig) if p['tweight'] == 't' else torch.ones_like(sig)
    return {'point': point, 'pen': pen, 'pen_gt': pen_gt, 'pen_frac': pen_frac, 'pen_gt_frac': pen_gt_frac, 'w': w}


class BiteDenoiserFlowMatching(DenoiserFlowMatching):
    encoder_lr_ratio = None     # None: 인코더 고정(원본). 숫자: 인코더도 학습, 학습률 = lr × 이 값
    geo = None                  # T-015 기하 손실 설정 (None이면 원본 손실 그대로). set_geo로 켬
    geo_log = None              # 최근 step들의 기하 손실 항 기록 (학습 스크립트가 epoch마다 비움)

    def set_geo(self, **kw):
        self.geo = dict(GEO_DEFAULTS, **kw)
        self.geo_log = []

    def get_sigmas(self, timesteps, ndim, dtype):
        s = super().get_sigmas(timesteps, ndim, dtype)
        self._last_sigmas = s                                         # 기록만 함 (값·난수 소비 변화 없음)
        return s

    def _loss(self, data_dict, output_dict):
        losses, counted = super()._loss(data_dict, output_dict)
        g = self.geo
        if g is None or not (g['w_point'] > 0 or g['w_pen'] > 0 or g['monitor']) or not self.training:
            return losses, counted
        t = geo_terms(data_dict, output_dict, self._last_sigmas, g)
        w = t['w']
        point_loss = (w * t['point']).mean()
        pen_loss = (w * t['pen']).mean()
        losses['geo_point'] = point_loss
        losses['geo_pen'] = pen_loss
        counted = set(counted)
        if g['w_point'] > 0:
            losses['geo_point_w'] = g['w_point'] * point_loss
            counted.add('geo_point_w')
        if g['w_pen'] > 0:
            losses['geo_pen_w'] = g['w_pen'] * pen_loss
            counted.add('geo_pen_w')
        self.geo_log.append({'vec': float(losses['vec_mse_loss'].detach()), 'point': float(point_loss.detach()),
                             'pen': float(pen_loss.detach()), 'pen_gt': float((w * t['pen_gt']).mean()),
                             'point_raw': float(t['point'].mean().detach()), 'pen_frac': float(t['pen_frac'].mean()),
                             'pen_gt_frac': float(t['pen_gt_frac'].mean()), 'w': float(w.mean())})
        return losses, counted

    def freeze_encoder(self):
        for p in self.feature_extractor.parameters():
            p.requires_grad = False
        self.feature_extractor.eval()
        self.encoder_lr_ratio = None

    def unfreeze_encoder(self, lr_ratio=0.1):
        for p in self.feature_extractor.parameters():
            p.requires_grad = True
        self.feature_extractor.eval()
        self.encoder_lr_ratio = lr_ratio

    def train(self, mode=True):
        super().train(mode)
        self.feature_extractor.eval()
        return self

    def configure_optimizers(self):
        if self.encoder_lr_ratio is None:
            return super().configure_optimizers()
        enc = list(self.feature_extractor.parameters())
        enc_ids = {id(p) for p in enc}
        rest = [p for p in self.parameters() if id(p) not in enc_ids]
        opt = self.optimizer([{'params': rest},
                              {'params': enc, 'lr': self.optimizer.keywords['lr'] * self.encoder_lr_ratio}])
        if self.lr_scheduler is None:
            return {'optimizer': opt}
        return {'optimizer': opt, 'lr_scheduler': self.lr_scheduler(opt)}
