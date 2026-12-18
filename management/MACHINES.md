# 장비 및 관측 기록

2026-12-18 KST. 원격 GPU 관측은 14:30:03~05 KST다. [D-008](DECISIONS.md)에서 사용자 지정 46·47·160번의 GPU·프로세스와 프로젝트 내 학습 상태 및 집계 보고서 조회를 승인했다. 기존 호스트 키를 검증하고 IP로 직접 조회했다. SSH 별칭이나 서버 설정은 변경하지 않았다.

## Resources

| 장비 | GPU 또는 문서 기본값 | 연결 | GPU 사용률 · 메모리 | 실제 학습 · 가용성 | 이력·계획 |
|---|---|---|---|---|---|
| Host | RTX 3060 Ti | 로컬 | 10% · 3,737/8,192 MiB | 조회된 연산 PID 없음 · 배정 여유 UNKNOWN | T-001·008·009 |
| 46 | RTX 4090 | SSH 성공 | 0% · 14,015/24,564 MiB | GARF 기하 손실 과적합 검사 | T-015-E001 |
| 47 | RTX 3090 | SSH 성공 | 79% · 23,020/24,576 MiB | MOCA 변형 77/200회 완료 | T-014-E003 |
| 160 | TITAN RTX | SSH 성공 | 86% · 17,083/24,576 MiB | Eda BB 재개 · 20회 학습 완료 | T-013-E003 |
| 45 · GPU 0 | RTX A6000 | SSH 성공 | 96% · 3,654/49,140 MiB | A1 Small | T-016-E001 |
| 45 · GPU 1 | RTX A6000 | SSH 성공 | 96% · 3,718/49,140 MiB | A2 Base | T-016-E002 |

Host 수치는 09:28 무렵의 관측이다. GPU 사용률만으로 배정 가능 여부를 판단하지 않는다.

## 14:30 관측 근거

46번 PID 1594720은 GARF t015_e001_fit_geo, 47번 PID 344799와 160번 PID 833239는 각각 MOCA와 Eda의 E003 로그에 대응한다. 45번은 컨테이너 내부에서 두 실험의 manifest.json과 train/curve.json을 확인했다.

## 13:40~13:42 관측 근거

- 45번 전용 컨테이너에서 두 pilot/train/curve.json의 60회 기록과 pilot/done.json을 확인했다. E009 마지막 검증은 13:42:06이다.
- 46번 PID 1580558과 Eda/runs/e003_ft_bb.out을 대조했다. 13:41:22에 0부터 세는 epoch 12, step 250이었다. 47번 PID 344799와 MOCA/runs/e003_ft.out은 13:41:24에 epoch 1을 마쳤다.
- 47·160번 과거 VoxelMIP 곡선은 중단 이력이다.

## 12:29~12:30 관측 근거

- 45번 HEAD d1aa08e. VoxelMIP PID 1460·1461·1465와 VoxelMIP/runs/T-012/ 아래 pilot 기록을 대조했다. E008 train/curve.json은 12:30:31에 9회, E009는 12:30:08에 fit16 검사 완료까지 확인했다. 최종 성능 미확정.
- 46·47·160번 HEAD 51dc3a6. 46번 Eda/runs/e002_pilot_match2l.out은 12:11:21 종료, e002_pilot_bb.out은 12:30:43에 인덱스 23 완료, NaN 0. 20회차 EMA 기준 5 mm 미만은 각각 31.2%와 53.9%, 90° 초과는 6.2%와 3.1%다.
- 기본 점검 스크립트가 새 실험의 회차를 자동으로 인식하지 않아 위 두 경로의 집계와 프로세스를 추가 대조했다.

## 서버 식별 정보

사용자가 09:41에 46·47·160번을, 09:48에 45번 전용 컨테이너를 지정했다.

| 장비 | 주소 | 계정명 |
|---|---|---|
| 45 · 전용 컨테이너 | `10.100.1.45:8790` | `agent` |
| 46 | `10.100.16.46` | `hbcho` |
| 47 | `10.100.16.47` | `hbcho` |
| 160 | `10.100.16.160` | `hbcho` |

## 경로와 근거

| 장비 | SSH 조회 범위 | 문서상 루트 | 보고 확인 위치 |
|---|---|---|---|
| Host | 해당 없음 | `/mnt/d/repo_AI/biteAssembly` | management, tasks와 기존 로컬 집계 |
| 46 | IP 직접 · 읽기 전용 | `/data1/hbcho/biteAssembly` | RPF/runs, GARF/runs, refine/runs의 집계 및 로그 |
| 47 | IP 직접 · 읽기 전용 | `/data1/hbcho/biteAssembly` | BiTr/runs, GARF/runs, VoxelMIP/runs/c5_261217_v1/study |
| 160 | IP 직접 · 읽기 전용 | `/data1/hbcho/biteAssembly` | VoxelMIP/runs/c4_261217_v1/study |
| 45 | 컨테이너 전용 · 읽기 전용 | `/workspace/biteAssembly` | 내부 GPU와 VoxelMIP/runs 작업 상태만 확인 |

로컬 파일 수정 시각(KST)은 GARF A 평가 요약 12/17 08:42, compare3 보고 12/17 10:49, 블라인드 판정지 12/17 15:32, C4·C5 문서 12/18 07:21이다. 복사본의 시각과 실제 실험 종료 시각은 다를 수 있다.

## 종료 전 관측 근거

- 45번 HEAD d1aa08e. [D-010](DECISIONS.md) 승인 범위에서 09:48:48 및 09:49:29 두 번 조회했다. GPU 2장 모두 0%, 컨테이너 내 VoxelMIP 학습 PID와 캐시 외 실행 디렉터리 0개. 호스트 자원 배정과 학습 준비 상태는 미확인이다.
- 46번 HEAD cf50503. 09:43과 09:46 모두 GPU 연산 PID 없음. GARF/runs/infer_jobs.log의 마지막 종료 08:43:24, exit 0. 이전 RPF 기준군의 CUDA 오류와 사용자 중지 이력은 T-003-E003 참조.
- 47번 HEAD d1aa08e. VoxelMIP.followup.study 관리 PID 152158, GPU 작업 PID 293375. 상태 보고 07:59:41, 후보 curve와 worker.log 09:46:11. 별도 대기 PID 292106.
- 160번 HEAD d1aa08e. 같은 모듈의 관리 PID 750065, GPU 작업 PID 817428. 상태 보고 09:03:36, 대조군 curve와 worker.log 09:43:56. 별도 대기 PID 804611.
- 양쪽 worker.log와 watch.log의 마지막 16 KiB에서 Traceback, RuntimeError, out of memory, Error: 문자열은 검출되지 않았다. 현재 HEAD와 실험 시작 SHA는 별개다. 담당 에이전트는 미확인이다.
- 필요 시 Host에서 `python3 -B management/monitor.py`로 다시 조회한다. Host 자동 예약이나 상주 모니터는 없다.

## 47·160번 종료 확인

12월 18일 09:53 KST에 위 두 서버의 관리자·작업자·대기 PID 6개가 모두 종료됐다. GPU 연산 PID가 없고 두 서버 모두 `study/status.json` 및 `queue/events.log`에 사용자 요청에 따른 종료가 기록됐다. [인계 문서](../tasks/T-005/RESULTS.md)에 마지막 체크포인트의 위치와 해시를 남겼다.
