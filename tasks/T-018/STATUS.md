# T-018 · GARF TorchScript 이식 진행 상태

- 상태 `TODO` · 2026-12-21 10:03 KST · 총괄 등록
- 보조 P1 · Host RTX 3060 Ti · 담당 역할 GARF Deployment Agent · 작업자 미가동
- 현재 실험 없음. [D-026](../../management/DECISIONS.md)에 따라 로컬 전용으로 등록했다.
- 실행 오류 없음. E006 best_raw.ckpt는 표준 경로에서 미확인이다. Windows SDK 설치 여부도 확인이 필요하다.
- 다음 단계는 [E001](TASK.md#실험-계획)이다. 기존 로컬 가중치로 개발을 시작할 수 있다. 최종 변환에는 E006 원본이 필요하다. SSH 금지, test와 커밋은 별도 승인한다.
