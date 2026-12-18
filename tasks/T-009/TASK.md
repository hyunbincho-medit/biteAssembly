# T-009 · Windows GARF 추론·평가 도구

보조 · P2 · 선행 T-004 · [등록부](../../management/TASKS.md)

## 배경과 목적

연구용 Windows 이식의 동일성과 좌표계·패키지 버전을 추적한다.

**가설**　같은 가중치와 입력에서 원본 대비 이식 오차가 기존 허용치 안에 든다.

## 수행과 평가

1. 1.1.1 검증 기록과 가중치 대응 확인. 기존 기록을 먼저 대조하고 누락 근거와 충돌을 표시한다.
2. 기존 검증 기록과 버전 메타데이터로 가중치·CPU/CUDA 차이·배포본별 시험 범위를 출력한다.
3. **성공 기준과 평가 방법**　원본 대비 회전 0.1°, 이동 0.05 mm, 점 RMSE 0.1 mm 이내인지 확인한다. 모델 정확도와 이식 차이를 구분한다.
4. 실패·반례와 판단 한계를 [RESULTS.md](RESULTS.md)에, 진행과 다음 단계를 [STATUS.md](STATUS.md)에 남긴다.

참고 자료는 [desktop/README.md](../../desktop/README.md), [desktop/VALIDATION.md](../../desktop/VALIDATION.md) 참조.

## 작업 범위

- 과거 장비 또는 문서상 대상은 Host. 실제 담당자와 현재 자원은 UNKNOWN. 이번에는 Host 저장소 루트에서 desktop/ 관련 로컬 기록과 위 참고 자료만 검토한다. [장비 경로](../../management/MACHINES.md)를 참고한다.
- 등록 기준은 main `55bdcce859d04e864be13a8bd43c6339590040ff`. 과거 실행 SHA와 구분한다. 코드 수정 범위는 없음. 보고는 `tasks/T-009/STATUS.md`, `tasks/T-009/RESULTS.md` 두 파일에 한한다.
- [공통 규칙](../../management/HARNESS_RULES.md)을 따른다. 기존 작업·원본·test를 보존한다. 원격 조회, 새 실행, 공통 기준 변경은 현 지시 범위 밖이며 사용자 승인 후 별도 반영한다.

## Worker Agent Prompt

T-009 업무를 수행해주세요. AGENTS.md와 management/HARNESS_RULES.md, tasks/T-009/TASK.md를 읽고 다음 항목을 로컬 기록으로 점검해주세요.

- 1.1.1 검증 기록과 가중치 대응 확인

기존 학습과 코드를 보존하고 tasks/T-009/STATUS.md와 RESULTS.md를 갱신해주세요. 확인할 수 없는 항목은 UNKNOWN으로 남겨주세요.
