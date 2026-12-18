# T-009 · Windows GARF 추론·평가 도구 검토 기록

2026-12-18 09:32 KST · [지시서와 출처](TASK.md) · [실험 인덱스](../../management/EXPERIMENTS.md)

로컬 desktop 변경 22개와 1.1.1 포터블 실행 파일 존재 확인. 버전별 검증은 분리한다. 배포용 원본 경로는 GARF/runs/saved_model/bite_garf_pub/last.ckpt다. 로컬 SHA-256 `692cdc8c42ba5c4c1f4d3cb4e9ac4e18543d388cfe9b7c0c5c493fd967a9ff43`가 검증 문서와 일치했다. A best 및 ft의 성능을 대입하지 않는다.

**공통 기록**　장비와 실행 범위는 [업무 지시서](TASK.md)에 기록했다. [GPU 정보](../../management/MACHINES.md) 참조. 데이터 관련 실험은 별도 표기가 없으면 split_v1(학습 3,419 / 검증 428 / 시험 428)을 참조하며 실제 사용 범위는 아래 기록을 따른다. 과거 실행 Git SHA·작업 트리·시작/종료 KST와 미기재 설정·시드·경로는 UNKNOWN이다. 등록 기준 SHA로 대체하지 않는다.

## T-009-E001

**원본 이식 대조** · Preliminary

val full/cut 각 한 입력, CPU/CUDA 4비교. 최대 점 RMSE 0.02727 mm, 최대 이동 0.02232 mm, 최대 회전 0.04275°. 전체 validation 동등성 미확인.

## T-009-E002

**1.1.0 앱 검증** · Preliminary

Windows RTX 3060 Ti, 기존 pytest 35개 통과와 설치 검사 보고. 별도 PC·1.1.1 통과 여부는 UNKNOWN.

## 다음 검토

1.1.1 검증 기록과 가중치 대응 확인. 원본 대비 회전 0.1°, 이동 0.05 mm, 점 RMSE 0.1 mm 이내인지 확인한다. 모델 정확도와 이식 차이를 구분한다.
