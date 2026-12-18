# T-004 · GARF 사전학습·미세조정·추론

핵심 · P1 · 선행 T-001 · [등록부](../../management/TASKS.md)

## 배경과 목적

비교 기준 후보를 정리하고 공개 초기화·인코더 갱신·추론 초기화 효과를 분리한다.

**가설**　공개 가중치에서 이어 학습하고 one-step 초기화를 적용하면 위치 오차를 줄일 수 있다.

## 수행과 평가

1. ft 가중치·val 근거와 test 사용 이력 확인. 기존 기록을 먼저 대조하고 누락 근거와 충돌을 표시한다.
2. 기존 설정·집계 파일을 입력으로 A/B/ft별 validation과 test, full/cut, K, 추론 단계 표를 출력한다.
3. **성공 기준과 평가 방법**　고정 validation에서 같은 가중치·잡음·입력의 쌍별 변화와 실패율을 확인한다. ft 자체의 one-step 검증과 선택 이력이 필요하다.
4. 실패·반례와 판단 한계를 [RESULTS.md](RESULTS.md)에, 진행과 다음 단계를 [STATUS.md](STATUS.md)에 남긴다.

참고 자료는 [GARF/README.md](../../GARF/README.md), [GARF/eval_bite.py](../../GARF/eval_bite.py), [GARF/infer_study.py](../../GARF/infer_study.py) 참조. 관련 논문과 구현의 차이를 확인한다.

## 작업 범위

- 과거 장비 또는 문서상 대상은 47·46. 실제 담당자와 현재 자원은 UNKNOWN. 이번에는 Host 저장소 루트에서 GARF/ 관련 로컬 기록과 위 참고 자료만 검토한다. [장비 경로](../../management/MACHINES.md)를 참고한다.
- 등록 기준은 main `55bdcce859d04e864be13a8bd43c6339590040ff`. 과거 실행 SHA와 구분한다. 코드 수정 범위는 없음. 보고는 `tasks/T-004/STATUS.md`, `tasks/T-004/RESULTS.md` 두 파일에 한한다.
- [공통 규칙](../../management/HARNESS_RULES.md)을 따른다. 기존 작업·원본·test를 보존한다. 원격 조회, 새 실행, 공통 기준 변경은 현 지시 범위 밖이며 사용자 승인 후 별도 반영한다.

## Worker Agent Prompt

T-004 업무를 수행해주세요. AGENTS.md와 management/HARNESS_RULES.md, tasks/T-004/TASK.md를 읽고 다음 항목을 로컬 기록으로 점검해주세요.

- ft 가중치·val 근거와 test 사용 이력 확인

기존 학습과 코드를 보존하고 tasks/T-004/STATUS.md와 RESULTS.md를 갱신해주세요. 확인할 수 없는 항목은 UNKNOWN으로 남겨주세요.
