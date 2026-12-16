"""upstream 모델에 bite용으로 덧댄 클래스 (원본 파일은 고치지 않음). Hydra `_target_`으로 만들 수 있게 따로 둡니다.

BiteDenoiserFlowMatching
  원본 DenoiserBase는 __init__에서 인코더를 eval로 두고 파라미터를 고정하지만, Lightning fit이 model.train()을 부르면
  인코더도 다시 학습 모드가 됩니다(BatchNorm 통계가 바뀌고 drop_path 0.3이 켜짐). 인코더를 '고정'한다는 원본 의도대로
  train(mode)를 부를 때마다 인코더를 eval로 되돌립니다. 학습 손실·생성 루프는 원본 그대로입니다.
"""
import garf_common  # noqa: F401  (sys.path에 upstream 추가)
from assembly.models.denoiser import DenoiserFlowMatching


class BiteDenoiserFlowMatching(DenoiserFlowMatching):
    def freeze_encoder(self):
        for p in self.feature_extractor.parameters():
            p.requires_grad = False
        self.feature_extractor.eval()

    def train(self, mode=True):
        super().train(mode)
        self.feature_extractor.eval()
        return self
