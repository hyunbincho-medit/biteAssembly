# T-010 · RPF TorchScript 이식

보조 · P3 · 선행 T-003 · [등록부](../../management/TASKS.md)

## 배경과 목적

Windows C++ 추론을 위한 기본 연산 이식의 동등성을 검토한다.

**가설**　같은 잡음 조건에서 이식 오차가 원본 비결정성에 비해 작을 수 있다.

## 수행과 평가

1. 원본 대조·cut 저하 검토. 기존 기록을 먼저 대조하고 누락 근거와 충돌을 표시한다.
2. 원본과 .pt의 동일 잡음 대조 기록에서 각도 차이·뒤집힘·속도·장치 표를 출력한다.
3. **성공 기준과 평가 방법**　동일 잡음 및 여러 seed 결과를 분리하고 cut 회전 지표 저하와 허용 기준을 확인한다.
4. 실패·반례와 판단 한계를 [RESULTS.md](RESULTS.md)에, 진행과 다음 단계를 [STATUS.md](STATUS.md)에 남긴다.

참고 자료는 [RPF/torchscript/README.md](../../RPF/torchscript/README.md) 참조.

## 작업 범위

- 과거 장비 또는 문서상 대상은 46. 실제 담당자와 현재 자원은 UNKNOWN. 이번에는 Host 저장소 루트에서 RPF/torchscript/ 관련 로컬 기록과 위 참고 자료만 검토한다. [장비 경로](../../management/MACHINES.md)를 참고한다.
- 등록 기준은 main `55bdcce859d04e864be13a8bd43c6339590040ff`. 과거 실행 SHA와 구분한다. 코드 수정 범위는 없음. 보고는 `tasks/T-010/STATUS.md`, `tasks/T-010/RESULTS.md` 두 파일에 한한다.
- [공통 규칙](../../management/HARNESS_RULES.md)을 따른다. 기존 작업·원본·test를 보존한다. 원격 조회, 새 실행, 공통 기준 변경은 현 지시 범위 밖이며 사용자 승인 후 별도 반영한다.

## Worker Agent Prompt

T-010 업무를 수행해주세요. AGENTS.md와 management/HARNESS_RULES.md, tasks/T-010/TASK.md를 읽고 다음 항목을 로컬 기록으로 점검해주세요.

- 원본 대조·cut 저하 검토

기존 학습과 코드를 보존하고 tasks/T-010/STATUS.md와 RESULTS.md를 갱신해주세요. 확인할 수 없는 항목은 UNKNOWN으로 남겨주세요.
