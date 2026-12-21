# T-017 교합 보정 연구

75번 저장소 루트에서 실행한다. [업무](../../tasks/T-017/TASK.md), [평가 규약](../../tasks/T-017/BENCHMARK.md), [실험별 입력과 판정](../../tasks/T-017/RESULTS.md)을 먼저 확인한다.

## 입력과 판단 경계

- 상악을 하악에 맞추는 4×4 강체변환을 mm 단위로 쓴다. 점에는 `x @ R.T + t`를 적용한다. 기존 보정의 회전 중심은 이동된 상악 점들의 중심이다. 원본에서 `apply_xform=False`로 읽은 두 표면을 독립 좌표계에서 표본화한다.
- `baseline.predict`와 `guard.decide`는 사례 ID, GT, 교합 파일 및 절단 파라미터를 받지 않는다. 초기 자세와 독립 표면만 쓴다. 기하 기반 원복 규칙은 연구 후보이며 임상용으로 검증되지 않았다. 유효하지 않은 입력이 반환되면 재추론해야 한다.
- `pilot.py`와 `stress.py`는 평가용이다. L0 및 교란 생성을 위해 GT를 계산한다. legacy와 수치 동등성은 같은 점에 한해 확인한다. GARF 저장 예측을 이용한 T-007 전체 수치 재현은 별도 검증이다.
- `surface.py`는 삼각형 중심과 최대 반경을 이용해 후보를 제한하고 실제 삼각형 거리를 계산한다. 2 mm 밖은 판정에서 제외한다. `closest`가 반환한 2 mm 밖의 값으로 원거리 분포를 계산하면 안 된다. 경계·비다양체·와인딩 불일치 면과 대향하지 않는 법선은 판정에서 뺀다. 관통 의심은 국소 접평면 기준으로, 열린 표면 내부 여부나 접촉력은 판정하지 않는다.
- `relations.py`의 기록 교합 평면 축은 평가에서만 참조한다. 세 방향 변위는 GT 접촉 표본의 RMS이다. 전치·견치·구치 각각의 관계는 치아별 표지와 전문가 검증이 필요하다. `NONE` 또는 비직교 평면은 해당 방향 측정을 생략한다.

## 환경과 재현

75번 Python 3.12.3 독립 환경에서 numpy 2.2.6, scipy 1.15.3, lz4 4.4.4, trimesh 4.7.4, rtree 1.4.1을 사용한다. 실행마다 아래 환경을 적용한다. 로그와 개별 결과는 75번의 Git 제외 경로에만 둔다.

```bash
D=refine/runs/T-017
P="$D/E001/env/bin/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$P" -B -m unittest refine.clinical.test_clinical
```

아래는 단계별 Python 모듈과 인수다. 호출 형식은 `"$P" -Bu -m refine.clinical.<모듈> [인수]`다. 기존 결과가 있는 경우 먼저 완료 표식, 프로세스와 잠금을 대조한다. 실행 전에 해당 출력 디렉터리를 만들고 PID, worker.log, 종료 코드를 보존한다. 완료된 단계를 재실행하지 않는다.

| 모듈과 인수 | 입력과 결과 |
|---|---|
| pilot | train 8세트의 좌표·GT 격리 검사, E001/audit1 |
| surface | 같은 8세트의 기록 교합 실측, E003/surface1 |
| stress | 위 두 단계 종료 코드 0 확인 후 E004/random1, directions1 순차 실행 |
| batch directions1 train100 | 이번 재개에 사용한 명령. 기존 directions1 manifest와 이전 queue.json의 surface 해시가 있어야 한다. 완료된 단계는 인수에서 제외한다. |
| replay guard1 또는 replay guard2 | 각각 random1 또는 directions1의 저장 변환과 동일 입력을 사용한다. 원복 여부에 GT를 사용하지 않는다. 경계값 검산은 guard1·2의 summary.json을 사용한다. |
| batch train100, batch train500, batch remaining | 각기 100, 400, 2911세트를 추가한다. 파일럿 8세트와 합해 train 전체다. 각 단계 완료 및 자원 점검 후 다음 단계로 넘어간다. |
| statistics_mesh train100, train500 또는 remaining | 완료된 단계에 대해 순서대로 100, 500, 3419세트의 누적 통계를 만든다. |
| relations | E003/train100 해시와 전체 완료 확인 후 L0·L4·L6의 3개 방법을 비교한다. E004/guard3에 기록한다. |

## 보존과 중지

`STOP`은 `$D` 바로 아래에서 확인한다. 실행 중 중지 요청이 있으면 표식을 만들고 재호출을 일시 정지한다. 처리 경계에서 종료 코드 75를 확인하고 자원 부족은 76으로 구분한다. 완료한 사례는 숫자 파일과 done.json의 manifest 해시로 검증한다. 재개 시 중지 표식과 기존 종료 기록을 보관하고 미완료 단계만 새 로그로 시작한다. E004/resume1과 E003/expand1은 실행 로그 경로다. WSL 재가동 이전의 E004/exit와 queue.json은 이력으로만 보존한다.

파일럿의 수치와 진행 기록은 [RESULTS](../../tasks/T-017/RESULTS.md), [STATUS](../../tasks/T-017/STATUS.md), [REPORTS](../../tasks/T-017/REPORTS.md)에 남긴다.

## 추가 검산과 대조군

- `legacy`는 `PYTHONPATH=refine/runs/T-017/E001/compat`를 별도로 지정한다. 원형 T-007 전처리로 감사용 train 8쌍의 점을 E001/legacy1/points에 재생성하고, 합성 초기 자세로 기존 적용 코드와 지표를 비교한다. GARF 예측을 생성하지 않는다.
- `gap`은 E004/guard3 완료 후 원본·평면·대조군 해시와 이전 변환의 RMSE를 확인하고 0.2 mm 목표 간격 대조군을 E004/gap02에 기록한다. guard3/manifest.json은 당시 파일 목록을 담고 있어 후속 파일을 추가한 상태에서 이 단계를 다시 실행하면 안 된다.
- E003/expand2는 `batch remaining`이 성공한 뒤 `statistics_mesh remaining`을 호출한다. 2911쌍의 해시를 먼저 검사하므로 첫 진행 로그 전에 시간이 걸린다. PID와 프로세스 상태를 우선 확인한다.
- `distance`는 E006/distance1에서 guard3의 고정 변환을 사용한다. 원본 삼각형 마스크가 유효한 지점에서 희소점까지의 거리 오차·접촉 불일치·관통 의심 차이를 구한다. 두 방법이 모두 2 mm 이내일 때만 부호 거리의 절대차를 집계한다. 메쉬 거리와 평면 거리의 정의 차이가 포함된 contact_flip과 같은 평면 기준을 쓴 plane_flip을 구별한다.

## 국소 부호와 접촉 지지 검사

- `study_support`는 E007/support1에서 시작 자세의 음수 부호 거리와 접촉점 분포를 분석한다. `support.inspect_pose`는 독립 좌표의 표면과 현재 자세만 받는다.
- `study_release release1`은 train, `study_release release_val1`은 고정한 별도 val 100세트에서 기존 보정과 새 방법을 비교한다. 두 실행은 같은 E008/release.lock을 사용한다. 재개 시 중복 실행을 피하고 E008/release_val1/wait.sh가 이미 대기 중인지 확인한다. 0.25 mm 상한은 추가 완화 단계의 상악 표본 이동에만 적용한다.
- `check_release release1` 또는 `check_release release_val1`로 각 단계의 종료 코드·해시·행 수·평균·중앙값·경계·악화·유지 규칙을 독립 재집계한다. new5와 rescued5는 비교한 대조군마다 다르다. 기록 교합의 점 위치와 대향 법선으로 정의한 접촉은 임상 접촉력이나 개별 치아 관계를 직접 검증하지 않는다.

## E009 접촉 유지 및 진행 확인

- 75번 `study_retain`은 E008 train 100건의 저장 자세에서 판정만 재계산한다. `study_fresh`는 E009/fresh1에서 val 순열 100~199번의 E008 결과를 reference에 보존하고 E009 실시간 출력과 재구성한 변환의 일치를 확인한다. 이 단계의 파일 번호는 0100~0199다. 재개 시 manifest, PID와 종료 코드 및 worker.lock을 확인한다.
- Host에서 `python3 -B -m refine.clinical.heartbeat --dry-run`은 SSH로 상태를 읽고 화면에만 표시한다. `python3 -B -m unittest refine.clinical.test_heartbeat`는 외부 연결 없이 중복 방지와 중지 조건을 검사한다. 자동 실행은 T-017 전용 Host 사용자 서비스에 등록했다.

## E010 후처리 대기열

75번의 queue_motion.sh는 E010/queue1 아래 단일 잠금으로 motion1과 motion400을 순서대로 실행한다. 기존 단계 폴더를 덮어쓰지 않는다. 재개 시 supervisor.pid, stages.log, 각 단계의 pid·exit·done.json·manifest 및 STOP부터 확인한다. 각 단계는 study_motion.py에서 입력·코드 해시를 대조하고 세트별 저장 결과를 재사용한다. Host의 heartbeat --audit는 새 연구 호출 없이 상태를 기록한다. 10분 점검과 매시 연구 종료 후 점검 결과는 Host latest.json, heartbeat.jsonl에 남는다.

## E012 및 유휴 시 복구

E012/support1에서 study_supported는 pilot 400건의 기준을 통과해야 별도 train 세 구간을 순차 진행한다. progress.json의 completed는 탐색을 포함한 합계이며 마지막 summary는 별도 1200건만 포함한다. 분석용 결과와 전체 원본·모델은 분리한다. Host 점검기와 recall.sh는 한국시간 10분 구간별로 중복 호출을 방지한다. 유휴 복구 규칙과 제한은 tasks/T-017/REPORTS.md의 13:48 기록을 확인한다.
