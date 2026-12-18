# T-003 · RPF 접촉 사전학습과 정렬

핵심 · P2 · 선행 T-001 · [등록부](../../management/TASKS.md)

## 배경과 목적

생성형 정렬의 정밀도와 뒤집힘 위험을 나눠 평가한다.

**가설**　접촉 인코더를 먼저 학습하면 방향 실패와 위치 오차가 줄어들 수 있다.

## 수행과 평가

1. 접촉 사전학습 run과 기본 run 식별. 기존 기록을 먼저 대조하고 누락 근거와 충돌을 표시한다.
2. 기존 학습·평가 표를 입력으로 공개 초기화와 접촉 사전학습별 중앙값·평균·뒤집힘 표를 출력한다.
3. **성공 기준과 평가 방법**　같은 입력과 학습량의 대조군으로 RMSE와 90° 초과율을 확인한다. 학습량이 다르면 독립 효과 판정을 유보한다.
4. 실패·반례와 판단 한계를 [RESULTS.md](RESULTS.md)에, 진행과 다음 단계를 [STATUS.md](STATUS.md)에 남긴다.

참고 자료는 [RPF/README.md](../../RPF/README.md), [GARF/README.md](../../GARF/README.md), [RPF/torchscript/README.md](../../RPF/torchscript/README.md) 참조. 관련 논문과 구현의 차이를 확인한다.

## 작업 범위

- 과거 장비 또는 문서상 대상은 46. 실제 담당자와 현재 자원은 UNKNOWN. 이번에는 Host 저장소 루트에서 RPF/ 관련 로컬 기록과 위 참고 자료만 검토한다. [장비 경로](../../management/MACHINES.md)를 참고한다.
- 등록 기준은 main `55bdcce859d04e864be13a8bd43c6339590040ff`. 과거 실행 SHA와 구분한다. 코드 수정 범위는 없음. 보고는 `tasks/T-003/STATUS.md`, `tasks/T-003/RESULTS.md` 두 파일에 한한다.
- [공통 규칙](../../management/HARNESS_RULES.md)을 따른다. 기존 작업·원본·test를 보존한다. 원격 조회, 새 실행, 공통 기준 변경은 현 지시 범위 밖이며 사용자 승인 후 별도 반영한다.

## Worker Agent Prompt

T-003 업무를 수행해주세요. AGENTS.md와 management/HARNESS_RULES.md, tasks/T-003/TASK.md를 읽고 다음 항목을 로컬 기록으로 점검해주세요.

- 접촉 사전학습 run과 기본 run 식별

기존 학습과 코드를 보존하고 tasks/T-003/STATUS.md와 RESULTS.md를 갱신해주세요. 확인할 수 없는 항목은 UNKNOWN으로 남겨주세요.
