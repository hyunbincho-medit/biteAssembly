# T-011 · 공용 VoxelMIP 컨테이너

보조 · P3 · 선행 없음 · [등록부](../../management/TASKS.md)

## 배경과 목적

45번 VoxelMIP 학습 예정 컨테이너의 문서상 범위와 실제 가용성을 분리한다.

**가설**　읽기 전용 데이터와 제한된 GPU로 기존 실험과 격리할 수 있다.

## 수행과 평가

1. 배포 확인 근거와 사용 승인 범위 검토. 기존 기록을 먼저 대조하고 누락 근거와 충돌을 표시한다.
2. 저장소의 배치 문서에서 작업 경로·권한·할당 GPU와 미확인 항목을 출력한다.
3. **성공 기준과 평가 방법**　배포 및 격리 검증 근거가 확보돼야 가용 자원으로 등록한다. 호스트 접근·Docker 조작·키 열람을 하지 않는다.
4. 실패·반례와 판단 한계를 [RESULTS.md](RESULTS.md)에, 진행과 다음 단계를 [STATUS.md](STATUS.md)에 남긴다.

참고 자료는 [docker/voxelmip/README.md](../../docker/voxelmip/README.md) 참조.

## 작업 범위

- 대상은 45번 VoxelMIP 컨테이너다. 총괄의 읽기 전용 모니터링 결과는 [관측 기록](RESULTS.md) 참조. 실제 학습 담당자는 미정이다. 이번에는 Host 저장소 루트에서 docker/voxelmip/ 관련 로컬 기록과 위 참고 자료만 검토한다. [장비 경로](../../management/MACHINES.md)를 참고한다.
- 등록 기준은 main `55bdcce859d04e864be13a8bd43c6339590040ff`. 과거 실행 SHA와 구분한다. 코드 수정 범위는 없음. 보고는 `tasks/T-011/STATUS.md`, `tasks/T-011/RESULTS.md` 두 파일에 한한다.
- [공통 규칙](../../management/HARNESS_RULES.md)을 따른다. 기존 작업·원본·test를 보존한다. D-010의 총괄 모니터링 외 접근과 학습 실행, 공통 기준 변경은 별도 승인이 필요하다.

## Worker Agent Prompt

T-011 업무를 수행해주세요. AGENTS.md와 management/HARNESS_RULES.md, tasks/T-011/TASK.md를 읽고 다음 항목을 로컬 기록으로 점검해주세요.

- 배포 확인 근거와 사용 승인 범위 검토

기존 학습과 코드를 보존하고 tasks/T-011/STATUS.md와 RESULTS.md를 갱신해주세요. 확인할 수 없는 항목은 UNKNOWN으로 남겨주세요.
