# biteAssembly 연구 대시보드

업무 최근 갱신 2026-12-23 08:36 KST · [등록부](TASKS.md) · [계획](ROADMAP.md) · [장비](MACHINES.md) · [실험](EXPERIMENTS.md) · [결정](DECISIONS.md)

## Executive Summary

**업무 23건 · 실험·검토 기록 528건**　DONE 3 · IN_PROGRESS 4 · PAUSED 2 · REVIEW 10 · TODO 1 · UNKNOWN 3

진행 확인 핵심 2건 · 보조 2건 · 동시 작업 수 제한 없음

**12월 23일 07:54 KST 현황**　47번은 [T-014](../tasks/T-014/STATUS.md) E028 학습 중이다(07:53 기준 633/800 epoch). E027은 후처리 전 큰 오차를 줄였지만 후처리 후 중앙값은 개선되지 않았다. 46번 [T-015](../tasks/T-015/STATUS.md) E011은 04:35에 끝났다. 후처리 전 val full 중앙값은 1.272 mm로 줄었고, 후처리 후에는 0.872 mm로 사실상 같다. [T-017](../tasks/T-017/STATUS.md)은 담당 세션의 160번 SSH가 승인되지 않아 06:02부터 BLOCKED다. [T-022](../tasks/T-022/STATUS.md)의 45번 빌드 결과는 아직 기록되지 않았다. 46·160번은 유휴다. [장비별 관측](MACHINES.md#12월-23일-수요일-관측)

**12월 22일 08:56 KST 75번 복구**　75번 SSH가 다시 응답했다. 08:54:52에 T-017 `refine.clinical` 프로세스(PID 1142·1145)가 새로 시작됐고 GPU는 0%다. 12/21 18:22에 관측한 E026·E029·E033의 PID는 보이지 않는다. 장비 재시작 여부와 새 프로세스의 실험 ID는 [T-017](../tasks/T-017/STATUS.md) 담당 검산으로 확인한다. Host 합성 검산 E086~E094에서도 채택 후보는 없다.

**12월 22일 08:49 KST 총괄 인계 점검**　Claude Code가 총괄을 인수했다([인계 메모](HANDOFF-2026-12-22.md)). 47번은 [T-014](../tasks/T-014/STATUS.md) E027 학습으로 GPU 100%이고 E028이 이어진다. 46번 [T-015](../tasks/T-015/STATUS.md)는 E010까지 끝나 GPU가 비어 검토로 옮겼다. [T-021](../tasks/T-021/STATUS.md) Desktop v1.2.0은 E001~E010 완료 보고로 검토 대기다. 75번은 SSH 응답이 없어 [T-017](../tasks/T-017/STATUS.md) 원격 실행은 UNKNOWN이다. 160번과 45번은 유휴다. [장비별 관측](MACHINES.md#12월-22일-화요일-관측)

**12월 21일 15:25 KST 교합 보정**　[T-017](../tasks/T-017/STATUS.md)은 [75번](MACHINES.md)에서 E014 별도 train 평가와 품질 검산을 진행 중이다. 탐색 1,200건에서 1 mm·1° 평균 오차는 기존보다 7.2% 낮지만 5 mm·5°에서 5 mm 초과가 364 → 365건으로 늘어 채택을 보류했다. [Test 사용 기록](../tasks/T-017/RESULTS.md)은 0회다.

**12월 21일 08:17 KST**　45번 VoxelMIP는 07:13에 마지막 실험까지 마쳤다. 46번 GARF는 마지막 seed 학습 중이다. 47번 MOCA와 160번 Eda는 주말 대기열이 끝나 검토로 이관했다. [장비별 관측 근거](MACHINES.md#12월-21일-월요일-관측)

**주말 테스트 결과**　동일한 크기의 full 테스트 428건에서 접촉 후처리까지 적용한 결과다. RMSE 중앙값은 MOCA가 가장 낮았고, 평균과 5 mm 초과 건수는 GARF가 가장 낮았다.

| 모델과 실험 | 생성한 답 수 | 중앙값 | 평균 | 5 mm 초과 |
|---|---:|---:|---:|---:|
| [MOCA 변형 E016](../tasks/T-014/RESULTS.md#t-014-최종-test-평가) | 10 | 0.816 mm | 1.947 mm | 43건 (10.0%) |
| [GARF E007](../tasks/T-015/RESULTS.md#t-015-e007) | 1 | 0.914 mm | 1.456 mm | 12건 (2.8%) |
| [Eda E008](../tasks/T-013/RESULTS.md#t-013-e008) | 10 | 1.077 mm | 1.685 mm | 22건 (5.1%) |

모델별 입력, 추론 단계, 답 선택 및 후처리 조건이 다르다. 표는 각 구성의 관측 결과이며 동일한 연산 예산으로 비교한 순위는 아니다.

- **MOCA**　회전 앙상블과 medoid10을 사용했다. 후처리로 중앙값은 1.70 → 0.816 mm로 낮아졌지만 5 mm 초과율은 4.9% → 10.0%로 높아졌다. [E020](../tasks/T-014/RESULTS.md#t-014-e020) 선택 규칙은 검증 데이터에서만 평가했다. 세 번째 test 사용은 미승인이다.
- **GARF**　같은 설정으로 재평가한 기존 모델 대비 5 mm 초과가 20 → 12건으로 줄었다. 후처리 후 중앙값 차이의 95% 신뢰구간은 −0.109~+0.032 mm다. [E008](../tasks/T-015/RESULTS.md#t-015-e008) seed 2는 12/21 11:06에 끝났다. 3 seed 종합에서 후처리 전 평균 −0.116 mm(2/3 채택)이며, 후처리 후 이득은 seed 변동 범위다.
- **Eda**　단일 답의 full 중앙값은 공개 가중치 미세조정 2.442 mm, 무작위 초기화 2.968 mm였다. 추가 실험의 목표 틈 0.2 mm는 검증 중앙값을 낮췄으나 큰 오차는 줄지 않았다.
- **VoxelMIP**　[최종 보고서](../tasks/T-016/FINAL_REPORT.md)를 작성하고 실험 352건을 완료 처리했다. 사전 지정한 학습 seed 3개에서 A1~A6 모두 본 학습 기준을 통과하지 못했다. 추가 47개 seed의 전체 구조 비교와 마지막 seed의 일부 구조 비교는 탐색 결과로 분리했다.

## Active Tasks

PC는 관측 또는 문서상 대상이다. —는 조회 범위에서 활성 실험이 확인되지 않은 경우다. ID·상태·결과에서 상세 기록을 연다.

| ID | 연구명 | 우선 | PC | 상태 | 현재 실험 | 최근 결과 | 다음 작업 | 갱신 KST |
|---|---|---|---|---|---|---|---|---|
| [T-001](../tasks/T-001/TASK.md) | 학습 데이터·분할 QC | P1 | Host | [REVIEW](../tasks/T-001/STATUS.md) | UNKNOWN | [4,275개 고유 ID 일치](../tasks/T-001/RESULTS.md) | 후보 29건 처리와 환자 단위 중복 확인 범위 검토 | 2026-12-18 09:32 |
| [T-004](../tasks/T-004/TASK.md) | GARF 사전학습·미세조정·추론 | P1 | 47·46 | [REVIEW](../tasks/T-004/STATUS.md) | — | [ft + OSI full 1.5672 mm 확인](../tasks/T-004/RESULTS.md) | OSI off val 대조와 선택 순서 확인 | 2026-12-18 09:46 |
| [T-005](../tasks/T-005/TASK.md) | VoxelMIP 방향·Flow 대조 | P1 | 160·47 | [PAUSED](../tasks/T-005/STATUS.md) | — | [C5 E010 5.139 mm · 회전 실험 중단](../tasks/T-005/RESULTS.md) | 새 실험 기준과 재개 파일 구분 | 2026-12-18 10:03 |
| [T-008](../tasks/T-008/TASK.md) | GT 품질과 블라인드 검토 | P1 | 46·Host | [UNKNOWN](../tasks/T-008/STATUS.md) | — | [46번 판정지도 양쪽 62행 공란](../tasks/T-008/RESULTS.md) | 별도 판정 완료본 확인 | 2026-12-18 09:46 |
| [T-012](../tasks/T-012/TASK.md) | VoxelMIP 고해상도 및 Adaptive Voxel Spacing 연구 | P1 | 45 | [REVIEW](../tasks/T-012/STATUS.md) | — | [C4 96³·160³ 완료 · 평균 21.70 / 21.21 mm](../tasks/T-012/RESULTS.md) | 중앙값 악화와 회전 실패 감소 검토 | 2026-12-18 13:42 |
| [T-013](../tasks/T-013/TASK.md) | Eda 교합 정렬 모델 학습 및 성능 비교 | P1 | 160 | [REVIEW](../tasks/T-013/STATUS.md) | — | [test full 후처리 1.077 mm · 5 mm 초과 22건](../tasks/T-013/RESULTS.md) | 목표 틈 0.2 mm를 다른 자세 seed로 검증 | 2026-12-21 07:00 |
| [T-018](../tasks/T-018/TASK.md) | GARF TorchScript 변환 및 C++ LibTorch 2.8.0 이식 | P1 | Host | [REVIEW](../tasks/T-018/STATUS.md) | — | [E007 완료 보고 · val full 1.346 / cut 1.233 mm](../tasks/T-018/RESULTS.md) | 최종 산출물 및 C++ 단일 샘플 검증 범위 검토 | 2026-12-21 13:54 |
| [T-019](../tasks/T-019/TASK.md) | GARF TorchScript macOS 이식 및 MPS·CPU 검증 | P1 | Mac M2 Pro | [IN_PROGRESS](../tasks/T-019/STATUS.md) | — | [E007·E008 완료 · val full 1.359 / cut 1.232 mm · MPS 2.9.0 10.8초, 2.14.0 5.2초](../tasks/T-019/RESULTS.md) | 2.14.0 전환과 val 428 재검증 여부 결정 · E009 README | 2026-12-23 07:54 |
| [T-020](../tasks/T-020/TASK.md) | 교합 GT 품질 검증 및 정제 학습 분할 | P1 | Host | [TODO](../tasks/T-020/STATUS.md) | — | [train 3315건 검증 · val/test 428건씩 유지](../tasks/T-020/RESULTS.md) | 원본 면 거리 및 T-017 품질군 교차 분석 | 2026-12-21 12:32 |
| [T-021](../tasks/T-021/TASK.md) | Desktop v1.2.0 · GARF TorchScript와 교합 후처리 통합 | P1 | Host | [REVIEW](../tasks/T-021/STATUS.md) | — | [v1.2.0 설치 파일 생성 · E001~E017 완료 · pytest 56건 통과 보고](../tasks/T-021/RESULTS.md) | 보정 기본값(cut 5 mm 초과 10→16)·주색 결정 · 설치 시험 | 2026-12-23 07:54 |
| [T-023](../tasks/T-023/TASK.md) | GARF 오차 진단과 정밀 보정 모델 (Coarse-to-Fine) | P1 | 45·46 | [IN_PROGRESS](../tasks/T-023/STATUS.md) | T-023-E001 | [46번 E006 train 평가 실행 중 · 판정 기준 사전 고정](../tasks/T-023/RESULTS.md) | E001 판정 보고 → E004 필요 여부와 학습 승인 요청 | 2026-12-23 08:32 |
| [T-002](../tasks/T-002/TASK.md) | BiTr 기준 모델 | P2 | 47 | [REVIEW](../tasks/T-002/STATUS.md) | — | [full 중앙값 6.6482 mm 확인](../tasks/T-002/RESULTS.md) | compare3의 점 추출·입력 조건 대조 | 2026-12-18 09:46 |
| [T-003](../tasks/T-003/TASK.md) | RPF 접촉 사전학습과 정렬 | P2 | 46 | [REVIEW](../tasks/T-003/STATUS.md) | — | [기본 4.2342 / 접촉 3.5267 mm](../tasks/T-003/RESULTS.md) | 학습량 차이와 중단 이력 검토 | 2026-12-18 09:46 |
| [T-006](../tasks/T-006/TASK.md) | VoxelMIP 해상도 대조 | P2 | 160·47 | [PAUSED](../tasks/T-006/STATUS.md) | — | [격자 단위 검사 통과 · 대조 학습 미실행](../tasks/T-006/RESULTS.md) | 기준 가중치·장비·실행 승인 확인 | 2026-12-18 10:03 |
| [T-007](../tasks/T-007/TASK.md) | GARF 접촉 기반 후처리 | P2 | 46 | [REVIEW](../tasks/T-007/STATUS.md) | — | [후처리 test 1.559 → 0.944 mm](../tasks/T-007/RESULTS.md) | 5 mm 초과 증가 및 GT 의존 검토 | 2026-12-18 09:46 |
| [T-009](../tasks/T-009/TASK.md) | Windows GARF 추론·평가 도구 | P2 | Host | [UNKNOWN](../tasks/T-009/STATUS.md) | UNKNOWN | [1.1.0 검증 기록, 1.1.1 로컬](../tasks/T-009/RESULTS.md) | 1.1.1 검증 기록과 가중치 대응 확인 | 2026-12-18 09:32 |
| [T-014](../tasks/T-014/TASK.md) | MOCA 교합 정렬 학습 및 RPF 비교 | P2 | 47 | [IN_PROGRESS](../tasks/T-014/STATUS.md) | UNKNOWN | [E027 인코더 학습 · 후처리 전 full 5 mm 초과 9.6 → 7.0%, 후처리 후 중앙값 개선 없음](../tasks/T-014/RESULTS.md) | E028(토큰 384) 633/800 · 10시 30분 전후 후처리 완료 예상 · 이후 ④ 조합 학습 승인 검토 | 2026-12-23 07:54 |
| [T-022](../tasks/T-022/TASK.md) | GARF 학습용 Docker 컨테이너 (45번) | P2 | 45 | [IN_PROGRESS](../tasks/T-022/STATUS.md) | T-022-E003 | [E002 통과 · 가중치·upstream 복사 해시 일치 · 점 데이터 생성 중](../tasks/T-022/RESULTS.md) | 접촉 라벨 → 동작 검사 → GPU당 동시 학습 1·2·3개 측정 → E006 val 재현 | 2026-12-23 08:32 |
| [T-010](../tasks/T-010/TASK.md) | RPF TorchScript 이식 | P3 | 46 | [REVIEW](../tasks/T-010/STATUS.md) | — | [full 중앙값 4.1101 mm 확인](../tasks/T-010/RESULTS.md) | cut 저하와 원본 대조 검토 | 2026-12-18 09:46 |
| [T-011](../tasks/T-011/TASK.md) | 공용 VoxelMIP 컨테이너 | P3 | 45 | [UNKNOWN](../tasks/T-011/STATUS.md) | — | [T-012 학습 관측 · 격리 검증 미확인](../tasks/T-011/RESULTS.md) | 격리 검증 근거 확인 | 2026-12-18 09:49 |

## Resource Status

| 장비 | GPU 또는 문서 기본값 | 연결 | GPU 사용률 · 메모리 | 실제 학습 · 가용성 | 이력·계획 |
|---|---|---|---|---|---|
| Host | RTX 3060 Ti | 로컬 | 1% · 3,370/8,192 MiB | 12/23 07:53 · 연산 부하 낮음 · 배정 여유 UNKNOWN | T-018·020·021 검토 |
| 46 | RTX 4090 | SSH 성공 | 0% · 15/24,564 MiB | 12/23 08:23 · 학습 없음 | T-023 배정 · 실행 승인 대기 |
| 47 | RTX 3090 | SSH 성공 | 68% · 16,508/24,576 MiB | 12/23 07:53 · PID 49727 · E028 633/800 epoch | T-014 E028 |
| 75 | RTX 3050 | SSH 성공 | UNKNOWN | 12/23 07:53 · refine 프로세스 없음 | T-017 기록 보존 전용 |
| 160 | TITAN RTX | SSH 성공 | 0% · 16/24,576 MiB | 12/23 08:25 · refine 프로세스 없음 | T-017 종료 · 08:34 기한 감시 종료 확인 |
| 45 · GPU 0 | RTX A6000 | SSH 성공(8791) | 0% · 1/49,140 MiB | 12/23 08:23 · 학습 없음 | T-022 자료 준비 → T-023 |
| 45 · GPU 1 | RTX A6000 | SSH 성공(8791) | 0% · 1/49,140 MiB | 12/23 08:23 · 학습 없음 | T-022 자료 준비 → T-023 |

Host 수치는 12월 18일 09:28 관측이다. GPU 사용률은 순간값이며 연산 PID 부재만으로 신규 배정 가능 여부를 확정하지 않는다.

## Experiment Leaderboard

아래는 조건별 대표 결과다. OSI는 one-step 초기화, 수치는 상악 RMSE(mm)다. test는 428건, full/cut 순서의 중앙값이다. VoxelMIP는 하악 고정 val 428건 평균이다. Δ는 각각 같은 행에 표시한 기준과의 차이로 음수가 개선이다. 서로 다른 표본·초기화·GPU의 단일 순위는 산출하지 않는다.

| 모델 | 실험 | 조건 | RMSE mm | Δ mm / 기준 | 쌍당 시간 | 검증 |
|---|---|---|---|---|---|---|
| BiTr | T-002-E001 | test | 6.65 / 6.29 | 기준 | UNKNOWN | Preliminary |
| RPF | T-003-E001 | test | 4.23 / 3.53 | −2.42 / −2.76 vs BiTr | UNKNOWN | Preliminary |
| GARF A | T-004-E004 | test K1 | 2.01 / 1.84 | −4.64 / −4.45 vs BiTr | UNKNOWN | Preliminary |
| GARF A + OSI | T-004-E006 | test K1 | 1.73 / 1.57 | −0.29 / −0.27 vs A¹ | UNKNOWN | Preliminary |
| GARF ft | T-004-E008 | test | 1.80 / 1.56 | −0.21 / −0.28 vs A | UNKNOWN | Preliminary |
| GARF ft + OSI | T-004-E009 | test | 1.57 / 1.45 | −0.23 / −0.11 vs ft | UNKNOWN | Preliminary |
| GARF ft + OSI 별도 실행 | T-004-E011 | test full | 1.559 | 후처리 기준 | 생성 204 ms | Preliminary |
| 위 실행 + 후처리 | T-007-E002 | test full | 0.944 | −0.615 vs E011 | UNKNOWN | Preliminary |
| Eda BB | T-013-E008 | test K1 · BB | 2.442 / 2.136 | Scratch 2.968 / 2.679 | 660 / 630 ms | Preliminary |
| Eda BB + 후처리 | T-013-E008 | test full K10 | 1.077 | 첫 답과 단계·답 수 다름 | UNKNOWN | Preliminary |
| MOCA 변형 + 회전 앙상블·후처리 | T-014-E016 | test 2차 K10 | 0.816 / 0.780 | full 5 mm 초과 43건 | UNKNOWN | Preliminary |
| GARF 종합 | T-015-E007 | test K1 | 1.330 / 1.227 | ft 재평가 1.561 / 1.452 | UNKNOWN | Preliminary |
| GARF 종합 + 후처리 | T-015-E007 | test K1 | 0.914 / 0.772 | ft 재평가 0.949 / 0.820 | UNKNOWN | Preliminary |
| Voxel C4 | T-005-E004 | val 고정 | 7.00 | 기준 | 138 ms, 160 | Preliminary |
| Voxel C5 | T-005-E005 | val 고정 | 5.51 | −1.49 vs C4 | 101 ms, 47 | Preliminary |
| Voxel C5 이동 손실 | T-005-E009 | val 고정 | 5.33 | −0.18 vs E005 | 101 ms, 47 | Preliminary |
| Voxel C5 표면 손실 | T-005-E010 | val 고정 | 5.14 | −0.19 vs E009 | 101 ms, 47 | Preliminary |

T-007에서 후처리 적용 시 5 mm 초과는 18 → 19건이다. E011 시간은 해당 실행의 생성 시간만 포함한다. ¹ A + OSI는 CSV 원값 차이를 반올림했다. 그 외 표의 차이는 문서의 표시값 기준이다. Voxel 시간은 20단계 배치 4 기준이다. GARF 문서의 3090 약 0.5~0.6초는 20단계 참고치로, 각 실행별 시간은 미확인이다. A/B/ft 결과 근거는 [GARF 비교표](../GARF/README.md), C4·C5는 [검증 비교](../VoxelMIP/reports/C4_C5_COMPARISON.md)다. 이전 compare3 보고서의 다른 학습·생성 조건은 T-002~004 상세 기록에 분리했다.

## Review Required

사용자 검토 2/3 · 총괄 검토 대기 T-001, T-002, T-003, T-004, T-010, T-012, T-013, T-018

| 대상 | 판단 이유 | 선택지와 비용 | 추천과 근거 |
|---|---|---|---|
| T-021 | v1.2.0 설치 파일까지 생성, 보정 후 cut 5 mm 초과 10 → 16건, gap군 13건 중 9건 악화 | 보정 기본 켜기는 중앙값 개선, 기본 끄기는 큰 악화 회피. 주색 #004FF0 미대조, 설치 시험·배포는 별도 승인 | 보정은 기본 끄기 또는 경고 표시. 설치 시험 후 배포 검토 |
| T-007 | 후처리 후 중앙값 개선과 큰 오차 증가 | 적용 시 중앙값 감소, 보류 시 실패 검토 가능 | T-017 결과와 함께 val 악화 사례와 GT 의존성 확인 |

## Backlog

등록 업무의 후속 제안과 별도로 등록한 BACKLOG 업무를 함께 표시한다.

| 후속 후보 | 우선 | 기대 효과 | 선행 조건 |
|---|---|---|---|
| T-004 ft의 OSI 유무를 val에서 대조 | P1 | 추론 초기화 효과 분리 | 기존 결과 중복 확인, 가중치·K·seed·step 고정, 실행 승인 |
| T-005 E012 정규화 후 큰 회전 실패 분석 | P2 | 90° 초과 14건의 원인 분리 | 검증 사례만 사용 · 실행 승인 |
| T-007 보정 전후 실패 분석 | P1 | 정밀도 개선과 악화 동시 파악 | 기존 담당 확인, train/val 전용 계획, 승인 |

생성 원본은 [업무 등록부](TASKS.md)와 연결된 관리 표다. [갱신 방법](HARNESS_RULES.md).
