# biteAssembly 연구 대시보드

업무 최근 갱신 2026-12-18 14:30 KST · [등록부](TASKS.md) · [계획](ROADMAP.md) · [장비](MACHINES.md) · [실험](EXPERIMENTS.md) · [결정](DECISIONS.md)

## Executive Summary

**업무 16건 · 실험·검토 기록 52건**　IN_PROGRESS 4 · PAUSED 2 · REVIEW 7 · UNKNOWN 3

진행 확인 핵심 4건 · 보조 0건 · 동시 작업 수 제한 없음

- **진행**　12월 18일 14:30 KST 기준 핵심 업무 4건을 병행한다. Eda는 46번에서 160번으로 옮겨 재개했다. 46번은 [GARF 학습 전략 검사](../tasks/T-015/STATUS.md), 45번은 [VoxelMIP Stage 2](../tasks/T-016/STATUS.md) 두 조건을 실행 중이다.
- **[VoxelMIP](../tasks/T-012/RESULTS.md#t-012-e009)**　C4 검증 128건에서 96³ → 160³로 바꾸면 평균 RMSE는 21.70 → 21.21 mm, 90° 초과는 33 → 26건으로 줄었지만 중앙값은 17.67 → 18.32 mm로 악화됐다. C5 미세조정도 96³ 고정·160³ 고정·160³ 가변 순서로 평균 5.107·8.338·11.688 mm였다. C4 평균 차이의 신뢰구간은 −1.439~+0.417 mm로 0을 포함한다. 해상도 확대만으로 일관된 개선을 확인하기 어렵다.
- **[Eda](../tasks/T-013/RESULTS.md#t-013-e003)**　파일럿에서 BB가 Match2L보다 중앙값이 낮아 BB를 선택했다. 본 학습 EMA 검증 428건의 full RMSE 중앙값은 5회 4.680 → 10회 4.044 → 15회 3.76 mm다. 재개 시 GPU와 데이터 순서 난수 상태가 달라졌다.
- **[MOCA 변형](../tasks/T-014/RESULTS.md#t-014-e002)**　고정 RPF PTv3 인코더를 사용했다. 60회 파일럿 검증 128건에서 학습률 3e-4의 RMSE 중앙값은 공개 초기화 5.75 mm, 무작위 초기화 36.37 mm다. 47번 본 학습 75회 검증 중앙값은 3.71 mm다. 모델별 검증 조건이 달라 이번 결과는 test 순위에 반영하지 않았다.

## Active Tasks

PC는 관측 또는 문서상 대상이다. —는 조회 범위에서 활성 실험이 확인되지 않은 경우다. ID·상태·결과에서 상세 기록을 연다.

| ID | 연구명 | 우선 | PC | 상태 | 현재 실험 | 최근 결과 | 다음 작업 | 갱신 KST |
|---|---|---|---|---|---|---|---|---|
| [T-001](../tasks/T-001/TASK.md) | 학습 데이터·분할 QC | P1 | Host | [REVIEW](../tasks/T-001/STATUS.md) | UNKNOWN | [4,275개 고유 ID 일치](../tasks/T-001/RESULTS.md) | 후보 29건 처리와 환자 단위 중복 확인 범위 검토 | 2026-12-18 09:32 |
| [T-004](../tasks/T-004/TASK.md) | GARF 사전학습·미세조정·추론 | P1 | 47·46 | [REVIEW](../tasks/T-004/STATUS.md) | — | [ft + OSI full 1.5672 mm 확인](../tasks/T-004/RESULTS.md) | OSI off val 대조와 선택 순서 확인 | 2026-12-18 09:46 |
| [T-005](../tasks/T-005/TASK.md) | VoxelMIP 방향·Flow 대조 | P1 | 160·47 | [PAUSED](../tasks/T-005/STATUS.md) | — | [C5 E010 5.139 mm · 회전 실험 중단](../tasks/T-005/RESULTS.md) | 새 실험 기준과 재개 파일 구분 | 2026-12-18 10:03 |
| [T-008](../tasks/T-008/TASK.md) | GT 품질과 블라인드 검토 | P1 | 46·Host | [UNKNOWN](../tasks/T-008/STATUS.md) | — | [46번 판정지도 양쪽 62행 공란](../tasks/T-008/RESULTS.md) | 별도 판정 완료본 확인 | 2026-12-18 09:46 |
| [T-012](../tasks/T-012/TASK.md) | VoxelMIP 고해상도 및 Adaptive Voxel Spacing 연구 | P1 | 45 | [REVIEW](../tasks/T-012/STATUS.md) | — | [C4 96³·160³ 완료 · 평균 21.70 / 21.21 mm](../tasks/T-012/RESULTS.md) | 중앙값 악화와 회전 실패 감소 검토 | 2026-12-18 13:42 |
| [T-013](../tasks/T-013/TASK.md) | Eda 교합 정렬 모델 학습 및 성능 비교 | P1 | 160 | [IN_PROGRESS](../tasks/T-013/STATUS.md) | T-013-E003 | [BB 20회 학습 · 15회 EMA 중앙값 3.76 mm](../tasks/T-013/RESULTS.md) | 재개 이후 검증과 데이터 순서 영향 확인 | 2026-12-18 14:30 |
| [T-016](../tasks/T-016/TASK.md) | VoxelMIP Stage 2 구조 개선과 양악 Attention 효과 | P1 | 45 | [IN_PROGRESS](../tasks/T-016/STATUS.md) | T-016-E001, T-016-E002 | [A1 Small·A2 Base 파일럿 진행](../tasks/T-016/RESULTS.md) | 동일 seed의 CNN 및 Attention 차단 조건 대조 | 2026-12-18 14:30 |
| [T-002](../tasks/T-002/TASK.md) | BiTr 기준 모델 | P2 | 47 | [REVIEW](../tasks/T-002/STATUS.md) | — | [full 중앙값 6.6482 mm 확인](../tasks/T-002/RESULTS.md) | compare3의 점 추출·입력 조건 대조 | 2026-12-18 09:46 |
| [T-003](../tasks/T-003/TASK.md) | RPF 접촉 사전학습과 정렬 | P2 | 46 | [REVIEW](../tasks/T-003/STATUS.md) | — | [기본 4.2342 / 접촉 3.5267 mm](../tasks/T-003/RESULTS.md) | 학습량 차이와 중단 이력 검토 | 2026-12-18 09:46 |
| [T-006](../tasks/T-006/TASK.md) | VoxelMIP 해상도 대조 | P2 | 160·47 | [PAUSED](../tasks/T-006/STATUS.md) | — | [격자 단위 검사 통과 · 대조 학습 미실행](../tasks/T-006/RESULTS.md) | 기준 가중치·장비·실행 승인 확인 | 2026-12-18 10:03 |
| [T-007](../tasks/T-007/TASK.md) | GARF 접촉 기반 후처리 | P2 | 46 | [REVIEW](../tasks/T-007/STATUS.md) | — | [후처리 test 1.559 → 0.944 mm](../tasks/T-007/RESULTS.md) | 5 mm 초과 증가 및 GT 의존 검토 | 2026-12-18 09:46 |
| [T-009](../tasks/T-009/TASK.md) | Windows GARF 추론·평가 도구 | P2 | Host | [UNKNOWN](../tasks/T-009/STATUS.md) | UNKNOWN | [1.1.0 검증 기록, 1.1.1 로컬](../tasks/T-009/RESULTS.md) | 1.1.1 검증 기록과 가중치 대응 확인 | 2026-12-18 09:32 |
| [T-014](../tasks/T-014/TASK.md) | MOCA 교합 정렬 학습 및 RPF 비교 | P2 | 47 | [IN_PROGRESS](../tasks/T-014/STATUS.md) | T-014-E003 | [PTv3 변형 77/200회 · 75회 중앙값 3.71 mm](../tasks/T-014/RESULTS.md) | 최적·최종 가중치 검증 후 무작위 초기화 대조 | 2026-12-18 14:30 |
| [T-015](../tasks/T-015/TASK.md) | GARF 학습 전략 개선 | P2 | 46 | [IN_PROGRESS](../tasks/T-015/STATUS.md) | T-015-E001 | [ft 재평가 · 16세트 과적합 검사 진행](../tasks/T-015/RESULTS.md) | 기본 설정과 EMA 재개 검증 | 2026-12-18 14:30 |
| [T-010](../tasks/T-010/TASK.md) | RPF TorchScript 이식 | P3 | 46 | [REVIEW](../tasks/T-010/STATUS.md) | — | [full 중앙값 4.1101 mm 확인](../tasks/T-010/RESULTS.md) | cut 저하와 원본 대조 검토 | 2026-12-18 09:46 |
| [T-011](../tasks/T-011/TASK.md) | 공용 VoxelMIP 컨테이너 | P3 | 45 | [UNKNOWN](../tasks/T-011/STATUS.md) | — | [T-012 학습 관측 · 격리 검증 미확인](../tasks/T-011/RESULTS.md) | 격리 검증 근거 확인 | 2026-12-18 09:49 |

## Resource Status

| 장비 | GPU 또는 문서 기본값 | 연결 | GPU 사용률 · 메모리 | 실제 학습 · 가용성 | 이력·계획 |
|---|---|---|---|---|---|
| Host | RTX 3060 Ti | 로컬 | 10% · 3,737/8,192 MiB | 조회된 연산 PID 없음 · 배정 여유 UNKNOWN | T-001·008·009 |
| 46 | RTX 4090 | SSH 성공 | 0% · 14,015/24,564 MiB | GARF 기하 손실 과적합 검사 | T-015-E001 |
| 47 | RTX 3090 | SSH 성공 | 79% · 23,020/24,576 MiB | MOCA 변형 77/200회 완료 | T-014-E003 |
| 160 | TITAN RTX | SSH 성공 | 86% · 17,083/24,576 MiB | Eda BB 재개 · 20회 학습 완료 | T-013-E003 |
| 45 · GPU 0 | RTX A6000 | SSH 성공 | 96% · 3,654/49,140 MiB | A1 Small | T-016-E001 |
| 45 · GPU 1 | RTX A6000 | SSH 성공 | 96% · 3,718/49,140 MiB | A2 Base | T-016-E002 |

Host 수치는 09:28 무렵의 관측이다. GPU 사용률만으로 배정 가능 여부를 판단하지 않는다.

## Experiment Leaderboard

아래는 조건별 대표 결과다. OSI는 one-step 초기화, 수치는 상악 RMSE(mm)다. test는 428건, pose_seed 0, full/cut 순서의 중앙값이다. VoxelMIP는 하악 고정 val 428건 평균이다. Δ는 각각 같은 행에 표시한 기준과의 차이로 음수가 개선이다. 서로 다른 표본·초기화·GPU의 단일 순위는 산출하지 않는다.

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
| Voxel C4 | T-005-E004 | val 고정 | 7.00 | 기준 | 138 ms, 160 | Preliminary |
| Voxel C5 | T-005-E005 | val 고정 | 5.51 | −1.49 vs C4 | 101 ms, 47 | Preliminary |
| Voxel C5 이동 손실 | T-005-E009 | val 고정 | 5.33 | −0.18 vs E005 | 101 ms, 47 | Preliminary |
| Voxel C5 표면 손실 | T-005-E010 | val 고정 | 5.14 | −0.19 vs E009 | 101 ms, 47 | Preliminary |

후처리 적용 시 5 mm 초과는 18 → 19건이다. E011 시간은 해당 실행의 생성 시간만 포함한다. ¹ A + OSI는 CSV 원값 차이를 반올림했다. 그 외 표의 차이는 문서의 표시값 기준이다. Voxel 시간은 20단계 배치 4 기준이다. GARF 문서의 3090 약 0.5~0.6초는 20단계 참고치로, 각 실행별 시간은 미확인이다. A/B/ft 결과 근거는 [GARF 비교표](../GARF/README.md), C4·C5는 [검증 비교](../VoxelMIP/reports/C4_C5_COMPARISON.md)다. 이전 compare3 보고서의 다른 학습·생성 조건은 T-002~004 상세 기록에 분리했다.

## Review Required

사용자 검토 3/3 · 총괄 검토 대기 T-002, T-003, T-010, T-012

| 대상 | 판단 이유 | 선택지와 비용 | 추천과 근거 |
|---|---|---|---|
| T-004 | ft의 OSI on/off val 대조 미확인 | OSI 적용 기록 활용 또는 대조 검증 후 확정 | 추론 단계 대조만 확인돼 인과 판단 보류 |
| T-001 | 품질 후보 29건 | v1 유지 시 비교 연속성, 제외 시 재분할·재평가 비용 | v1 보존, 품질 판정 후 별도 버전 검토 |
| T-007 | 후처리 후 중앙값 개선과 큰 오차 증가 | 적용 시 중앙값 감소, 보류 시 실패 검토 가능 | val에서 악화 사례와 GT 의존성부터 확인 |

## Backlog

등록 업무의 후속 제안과 별도로 등록한 BACKLOG 업무를 함께 표시한다.

| 후속 후보 | 우선 | 기대 효과 | 선행 조건 |
|---|---|---|---|
| T-004 ft의 OSI 유무를 val에서 대조 | P1 | 추론 초기화 효과 분리 | 기존 결과 중복 확인, 가중치·K·seed·step 고정, 실행 승인 |
| T-005 E012 정규화 후 큰 회전 실패 분석 | P2 | 90° 초과 14건의 원인 분리 | 검증 사례만 사용 · 실행 승인 |
| T-007 보정 전후 실패 분석 | P1 | 정밀도 개선과 악화 동시 파악 | 기존 담당 확인, train/val 전용 계획, 승인 |

생성 원본은 [업무 등록부](TASKS.md)와 연결된 관리 표다. [갱신 방법](HARNESS_RULES.md).
