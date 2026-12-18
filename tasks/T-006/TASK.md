# T-006 · VoxelMIP 해상도 대조

핵심 · P2 · 선행 T-005 · [등록부](../../management/TASKS.md)

## 배경과 목적

방향 오류와 격자 간격 영향을 구별한다.

**가설**　160 mm 시야를 유지하고 격자를 세분하면 하악 고정 정렬 오차가 줄어들 수 있다.

## 수행과 평가

1. 기존 후속 실험 종료·해상도 결과 유무 확인. 기존 기록을 먼저 대조하고 누락 근거와 충돌을 표시한다.
2. 해상도 계획과 기존 resolution_v1 집계가 있으면 96³ 대 128³·160³의 오차·실행 시간·메모리 표를 출력한다.
3. **성공 기준과 평가 방법**　동일 갱신 수와 3개 자세, 무작위·항등 시작을 분리하고 RESOLUTION의 파일럿 한계와 짝지은 95% 구간 및 실패율을 확인한다.
4. 실패·반례와 판단 한계를 [RESULTS.md](RESULTS.md)에, 진행과 다음 단계를 [STATUS.md](STATUS.md)에 남긴다.

참고 자료는 [VoxelMIP/diagnostics/RESOLUTION.md](../../VoxelMIP/diagnostics/RESOLUTION.md), [VoxelMIP/diagnostics/resolution.py](../../VoxelMIP/diagnostics/resolution.py) 참조.

## 작업 범위

- 과거 장비 또는 문서상 대상은 160·47. 실제 담당자와 현재 자원은 UNKNOWN. 이번에는 Host 저장소 루트에서 VoxelMIP/diagnostics/ 관련 로컬 기록과 위 참고 자료만 검토한다. [장비 경로](../../management/MACHINES.md)를 참고한다.
- 등록 기준은 main `55bdcce859d04e864be13a8bd43c6339590040ff`. 과거 실행 SHA와 구분한다. 코드 수정 범위는 없음. 보고는 `tasks/T-006/STATUS.md`, `tasks/T-006/RESULTS.md` 두 파일에 한한다.
- [공통 규칙](../../management/HARNESS_RULES.md)을 따른다. 기존 작업·원본·test를 보존한다. 원격 조회, 새 실행, 공통 기준 변경은 현 지시 범위 밖이며 사용자 승인 후 별도 반영한다.

## Worker Agent Prompt

T-006 업무를 수행해주세요. AGENTS.md와 management/HARNESS_RULES.md, tasks/T-006/TASK.md를 읽고 다음 항목을 로컬 기록으로 점검해주세요.

- 기존 후속 실험 종료·해상도 결과 유무 확인

기존 학습과 코드를 보존하고 tasks/T-006/STATUS.md와 RESULTS.md를 갱신해주세요. 확인할 수 없는 항목은 UNKNOWN으로 남겨주세요.
