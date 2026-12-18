# T-005 · VoxelMIP 방향·Flow 대조

핵심 · P1 · 선행 T-001 · [등록부](../../management/TASKS.md)

## 배경과 목적

추정 방향과 입력 좌표계에 따른 큰 오차를 분리하고 기존 후속 실험 중복을 막는다.

**가설**　단일 악궁 방향 사전학습과 입력 정규화가 독립 자세의 실패를 줄일 수 있다.

## 수행과 평가

1. 두 회전 손실 실험의 종료 판정과 기존 matched 결과 점검. 기존 기록을 먼저 대조하고 누락 근거와 충돌을 표시한다.
2. 기존 A/B·C4/C5 검증 표와 채택 기록을 입력으로 조건별 대조와 후속 미확인 목록을 출력한다.
3. **성공 기준과 평가 방법**　후속 채택에는 세 자세 seed 모두 개선, 대조군·기존 모델 각각에 대한 사례별 paired bootstrap 95% 상한 < 0 및 followup의 실패율·p95 제한 충족이 필요하다.
4. 실패·반례와 판단 한계를 [RESULTS.md](RESULTS.md)에, 진행과 다음 단계를 [STATUS.md](STATUS.md)에 남긴다.

참고 자료는 [VoxelMIP/diagnostics/README.md](../../VoxelMIP/diagnostics/README.md), [VoxelMIP/flow/README.md](../../VoxelMIP/flow/README.md), [VoxelMIP/reports/C4_C5_COMPARISON.md](../../VoxelMIP/reports/C4_C5_COMPARISON.md), [VoxelMIP/followup/README.md](../../VoxelMIP/followup/README.md) 참조. 관련 논문과 구현의 차이를 확인한다.

## 작업 범위

- 과거 장비 또는 문서상 대상은 160·47. 실제 담당자와 현재 자원은 UNKNOWN. 이번에는 Host 저장소 루트에서 VoxelMIP/ 관련 로컬 기록과 위 참고 자료만 검토한다. [장비 경로](../../management/MACHINES.md)를 참고한다.
- 등록 기준은 main `55bdcce859d04e864be13a8bd43c6339590040ff`. 과거 실행 SHA와 구분한다. 코드 수정 범위는 없음. 보고는 `tasks/T-005/STATUS.md`, `tasks/T-005/RESULTS.md` 두 파일에 한한다.
- [공통 규칙](../../management/HARNESS_RULES.md)을 따른다. 기존 작업·원본·test를 보존한다. 원격 조회, 새 실행, 공통 기준 변경은 현 지시 범위 밖이며 사용자 승인 후 별도 반영한다.

## Worker Agent Prompt

T-005 업무를 수행해주세요. AGENTS.md와 management/HARNESS_RULES.md, tasks/T-005/TASK.md를 읽고 다음 항목을 로컬 기록으로 점검해주세요.

- 두 회전 손실 실험의 종료 판정과 기존 matched 결과 점검

기존 학습과 코드를 보존하고 tasks/T-005/STATUS.md와 RESULTS.md를 갱신해주세요. 확인할 수 없는 항목은 UNKNOWN으로 남겨주세요.
