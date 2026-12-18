# T-010 · RPF TorchScript 이식 검토 기록

2026-12-18 09:32 KST · [지시서와 출처](TASK.md) · [실험 인덱스](../../management/EXPERIMENTS.md)

RPF/runs/torchscript/rpf_bite.pt와 export_report.json은 문서상 경로다. 로컬 원본 산출물 미확인. 모델 성능 개선 실험과 분리한다.

**공통 기록**　장비와 실행 범위는 [업무 지시서](TASK.md)에 기록했다. [GPU 정보](../../management/MACHINES.md) 참조. 데이터 관련 실험은 별도 표기가 없으면 split_v1(학습 3,419 / 검증 428 / 시험 428)을 참조하며 실제 사용 범위는 아래 기록을 따른다. 과거 실행 Git SHA·작업 트리·시작/종료 KST와 미기재 설정·시드·경로는 UNKNOWN이다. 등록 기준 SHA로 대체하지 않는다.

## T-010-E001

**RPF .pt seed 0** · Preliminary

RTX 4090, 50단계, Python .pt 0.79초. 기존 test full 4.11 mm, cut 3.65 mm, 원본 대비 −0.12/+0.12 mm. cut 회전 10° 미만 62.1% 대 원본 68.2%. 잡음 영향 미분리.

### 12월 18일 원격 확인

46번 RPF/runs/eval/ts_test_summary.json의 각 428건 full/cut 중앙값 4.1101/3.6458 mm와 seed 1·2의 cut 3.6060/3.6648 mm를 확인했다.

## 다음 검토

원본 대조·cut 저하 검토. 동일 잡음 및 여러 seed 결과를 분리하고 cut 회전 지표 저하와 허용 기준을 확인한다.
