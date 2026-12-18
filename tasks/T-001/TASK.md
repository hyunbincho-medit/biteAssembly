# T-001 · 학습 데이터·분할 QC

보조 · P1 · 선행 없음 · [등록부](../../management/TASKS.md)

## 배경과 목적

모든 모델이 공유하는 기준과 교합 품질 미결정 사례를 추적한다.

**가설**　세트 단위 분리와 독립 자세 생성으로 동일 세트 중복과 정답 자세 노출을 줄일 수 있다.

## 수행과 평가

1. 후보 29건 처리와 환자 단위 중복 확인 범위 검토. 기존 기록을 먼저 대조하고 누락 근거와 충돌을 표시한다.
2. 학습 목록과 split_v1 메타데이터를 입력으로 분할별 수, 중복, 후보 분포와 누수 점검표를 출력한다.
3. **성공 기준과 평가 방법**　목록이 일치하고 세트 중복·test 후보가 0인지 확인한다. 환자 단위 중복 여부는 별도 근거가 필요하다.
4. 실패·반례와 판단 한계를 [RESULTS.md](RESULTS.md)에, 진행과 다음 단계를 [STATUS.md](STATUS.md)에 남긴다.

참고 자료는 [README.md](../../README.md), [bitedata/make_split.py](../../bitedata/make_split.py), [bitedata/metrics.py](../../bitedata/metrics.py) 참조.

## 작업 범위

- 과거 장비 또는 문서상 대상은 Host. 실제 담당자와 현재 자원은 UNKNOWN. 이번에는 Host 저장소 루트에서 README.md, align/, bitedata/ 관련 로컬 기록과 위 참고 자료만 검토한다. [장비 경로](../../management/MACHINES.md)를 참고한다.
- 등록 기준은 main `55bdcce859d04e864be13a8bd43c6339590040ff`. 과거 실행 SHA와 구분한다. 코드 수정 범위는 없음. 보고는 `tasks/T-001/STATUS.md`, `tasks/T-001/RESULTS.md` 두 파일에 한한다.
- [공통 규칙](../../management/HARNESS_RULES.md)을 따른다. 기존 작업·원본·test를 보존한다. 원격 조회, 새 실행, 공통 기준 변경은 현 지시 범위 밖이며 사용자 승인 후 별도 반영한다.

## Worker Agent Prompt

T-001 업무를 수행해주세요. AGENTS.md와 management/HARNESS_RULES.md, tasks/T-001/TASK.md를 읽고 다음 항목을 로컬 기록으로 점검해주세요.

- 후보 29건 처리와 환자 단위 중복 확인 범위 검토

기존 학습과 코드를 보존하고 tasks/T-001/STATUS.md와 RESULTS.md를 갱신해주세요. 확인할 수 없는 항목은 UNKNOWN으로 남겨주세요.
