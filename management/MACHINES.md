# 장비 및 관측 기록

2026-12-18 KST. GPU 관측 시각은 46번 09:46, 45번 09:49, 47·160번 09:54다. [D-008](DECISIONS.md)에서 사용자 지정 46·47·160번의 GPU·프로세스와 프로젝트 내 학습 상태 및 집계 보고서 조회를 승인했다. 기존 호스트 키를 검증하고 IP로 직접 조회했다. SSH 별칭이나 서버 설정은 변경하지 않았다.

## Resources

| 장비 | GPU 또는 문서 기본값 | 연결 | GPU 사용률 · 메모리 | 실제 학습 · 가용성 | 이력·계획 |
|---|---|---|---|---|---|
| Host | RTX 3060 Ti | 로컬 | 10% · 3,737/8,192 MiB | 조회된 연산 PID 없음 · 배정 여유 UNKNOWN | T-001·008·009 |
| 46 | RTX 4090 | SSH 성공 | 0% · 15/24,564 MiB | 연산 PID 없음 · 예약 여부 미확인 | T-004·007 검토 대기 · T-013 예정 |
| 47 | RTX 3090 | SSH 성공 | 0% · 41/24,576 MiB | C5 회전 후보 23/40에서 중단 | T-005-E013 중단 · T-014 후보(미예약) |
| 160 | TITAN RTX | SSH 성공 | 0% · 19/24,576 MiB | C4 회전 대조군 10/40에서 중단 | T-005-E014 |
| 45 · VoxelMIP 컨테이너 | RTX A6000 × 2 | SSH 성공 | 각 0% · 1/49,140 MiB | VoxelMIP 실행 미관측 · 예약 여부 미확인 | T-011 환경 · T-012 예정 |

Host는 12월 18일 09:28 무렵 nvidia-smi 단일 관측이다. 현재 WSL 사용자 프로세스 목록에서도 학습을 식별하지 못했다. Windows 전체 또는 원격의 유휴 상태를 뜻하지 않는다. [서버 이력](../README.md)은 12월 15일 기록이고 [컨테이너 구성](../docker/voxelmip/README.md)은 배포 명세다.

45번은 컨테이너 내부 GPU 0·1만 확인했다. 문서상 호스트 기본값은 2·3이며 실제 대응은 미확인이다. 47·160번은 사용자 요청으로 09:53에 학습·관리·대기 작업을 종료했다. GPU 수치는 관측 시점이며 새 작업 배정은 미확정이다. 46번은 마지막 후처리 작업이 08:43에 종료됐다.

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
