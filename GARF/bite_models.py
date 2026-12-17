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


class BiteDenoiserFlowMatching(DenoiserFlowMatching):
    encoder_lr_ratio = None     # None: 인코더 고정(원본). 숫자: 인코더도 학습, 학습률 = lr × 이 값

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
