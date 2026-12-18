# T-007 · GARF 접촉 기반 후처리

핵심 · P2 · 선행 T-004 · [등록부](../../management/TASKS.md)

## 배경과 목적

기존 예측의 작은 위치 오차를 접촉 정보로 줄일 수 있는지 검토한다.

**가설**　정답을 사용하지 않는 국소 보정이 작은 오차의 예측을 개선할 수 있다.

## 수행과 평가

1. 후처리 후 5 mm 초과 증가와 GT 의존 여부 확인. 기존 기록을 먼저 대조하고 누락 근거와 충돌을 표시한다.
2. train 교란 검사와 val의 기존 GARF 후보 기록에서 보정 전후 RMSE·관통·실패율 표를 구성한다.
3. **성공 기준과 평가 방법**　동일한 입력과 K에서 none 대비 사례별 개선과 악화 꼬리를 확인한다. 좌표 변환에 GT 의존성이 없는지 점검하고 oracle은 제외한다.
4. 실패·반례와 판단 한계를 [RESULTS.md](RESULTS.md)에, 진행과 다음 단계를 [STATUS.md](STATUS.md)에 남긴다.

초기 조사 시 Host에서 확인한 미추적 파일은 `refine/gt_check.py`, `refine/apply_garf.py`, `bitedata/refine.py`이다. 다른 작업 사본에는 없을 수 있다.

## 작업 범위

- 원격 집계가 확인된 장비는 46번. 실제 담당자와 현재 자원은 UNKNOWN. 이번에는 Host 저장소 루트에서 refine/, bitedata/refine.py 관련 로컬 기록과 위 참고 자료만 검토한다. [장비 경로](../../management/MACHINES.md)를 참고한다.
- 등록 기준은 main `55bdcce859d04e864be13a8bd43c6339590040ff`. 과거 실행 SHA와 구분한다. 코드 수정 범위는 없음. 보고는 `tasks/T-007/STATUS.md`, `tasks/T-007/RESULTS.md` 두 파일에 한한다.
- [공통 규칙](../../management/HARNESS_RULES.md)을 따른다. 기존 작업·원본·test를 보존한다. 원격 조회, 새 실행, 공통 기준 변경은 현 지시 범위 밖이며 사용자 승인 후 별도 반영한다.

## Worker Agent Prompt

T-007 업무를 수행해주세요. AGENTS.md와 management/HARNESS_RULES.md, tasks/T-007/TASK.md를 읽고 다음 항목을 로컬 기록으로 점검해주세요.

- 후처리 후 5 mm 초과 증가와 GT 의존 여부 확인

기존 학습과 코드를 보존하고 tasks/T-007/STATUS.md와 RESULTS.md를 갱신해주세요. 확인할 수 없는 항목은 UNKNOWN으로 남겨주세요.
