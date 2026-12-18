# T-002 · BiTr 기준 모델

핵심 · P2 · 선행 T-001 · [등록부](../../management/TASKS.md)

## 배경과 목적

등변 모델 기준선을 보존하고 비교표 간 차이를 설명한다.

**가설**　독립 회전 입력에서도 등변 표현이 큰 방향 오류를 줄일 수 있다.

## 수행과 평가

1. 비교표의 6.65와 6.84 mm 설정 대조. 기존 기록을 먼저 대조하고 누락 근거와 충돌을 표시한다.
2. 기존 BiTr 집계와 평가 설정을 입력으로 run별 점 수·가중치·자세·오차표를 출력한다.
3. **성공 기준과 평가 방법**　동일 조건의 상악 RMSE 중앙값·평균과 회전 실패율을 재집계하고 차이가 설명되어야 한다.
4. 실패·반례와 판단 한계를 [RESULTS.md](RESULTS.md)에, 진행과 다음 단계를 [STATUS.md](STATUS.md)에 남긴다.

참고 자료는 [BiTr/README.md](../../BiTr/README.md), [GARF/README.md](../../GARF/README.md), [VoxelMIP/diagnostics/README.md](../../VoxelMIP/diagnostics/README.md) 참조. 관련 논문과 구현의 차이를 확인한다.

## 작업 범위

- 과거 장비 또는 문서상 대상은 47. 실제 담당자와 현재 자원은 UNKNOWN. 이번에는 Host 저장소 루트에서 BiTr/ 관련 로컬 기록과 위 참고 자료만 검토한다. [장비 경로](../../management/MACHINES.md)를 참고한다.
- 등록 기준은 main `55bdcce859d04e864be13a8bd43c6339590040ff`. 과거 실행 SHA와 구분한다. 코드 수정 범위는 없음. 보고는 `tasks/T-002/STATUS.md`, `tasks/T-002/RESULTS.md` 두 파일에 한한다.
- [공통 규칙](../../management/HARNESS_RULES.md)을 따른다. 기존 작업·원본·test를 보존한다. 원격 조회, 새 실행, 공통 기준 변경은 현 지시 범위 밖이며 사용자 승인 후 별도 반영한다.

## Worker Agent Prompt

T-002 업무를 수행해주세요. AGENTS.md와 management/HARNESS_RULES.md, tasks/T-002/TASK.md를 읽고 다음 항목을 로컬 기록으로 점검해주세요.

- 비교표의 6.65와 6.84 mm 설정 대조

기존 학습과 코드를 보존하고 tasks/T-002/STATUS.md와 RESULTS.md를 갱신해주세요. 확인할 수 없는 항목은 UNKNOWN으로 남겨주세요.
