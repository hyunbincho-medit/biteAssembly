# T-019 · GARF TorchScript macOS 이식 및 MPS·CPU 검증

보조 P1 · Apple Silicon Mac 미배정 · GARF macOS Deployment Agent · [D-028](../../management/DECISIONS.md) · [상태](STATUS.md) · [실험](RESULTS.md)

## 목적과 근거

[T-010 RPF](../T-010/TASK.md)의 C++ 입출력과 [T-018 GARF](../T-018/TASK.md)의 검증 절차를 이어받아 macOS arm64에서 Python 없이 LibTorch 2.8.0으로 추론한다. CPU와 MPS 각각 독립 실행이 목표다. 같은 가중치·입력·초기 자세에서 장치별 정밀도와 연산 차이를 제어하면 Windows 기준 성능을 유지할 수 있다는 가설을 검증한다.

- T-015-E006 비 EMA 모델의 Host 기준 파일은 `GARF/runs/torchscript/t015_e006/garf_ts.pt`다. 등록 시 SHA-256은 `39d289cfb332b109b2f039c6124cb6ac1cfc45724bc706044d7a1990231ced07`이다. [T-018-E006](../T-018/RESULTS.md#t-018-e006) val 428건 full/cut 중앙값은 1.346/1.233 mm다. T-018 E007 배포본이 바뀌면 해시와 기준 출력을 다시 고정한다.
- 우선 동일 .pt를 양쪽 장치에 로드한다. 호환성 문제를 재현한 경우에만 공통 코드에서 macOS용 별도 export를 비교한다. 가중치·설정·해시와 Windows 회귀 검증을 기록한다.
- [구현](../../GARF/torchscript/garf_ts.py)의 좌표 정규화와 행렬 복원에 double 연산이 있다. MPS FP32 경로를 우선 검증하고 필요시 명시적인 CPU FP64 전후처리를 별도 비교한다. CPU 혼합 결과는 순수 MPS 합격으로 처리하지 않는다.

## 입출력

하악 점·법선, 상악 점·법선 순서로 FP32 [N,3] 네 개를 받는다. 기본 악당 2500점, 좌표 mm, 단위 법선이다. K=1, OSI 1회 후 20단계, 평가 seed 0, 비교 시 동일 initial [K,2,7]과 점 순서·perms를 사용한다. 출력은 상악 → 하악 [K,4,4], 열벡터 R p + t, 이동 mm다. C++ 호출자에게 CPU FP64로 반환하며 장치 내 연산 정밀도는 별도로 기록한다.

## 실험 계획

| 순서 | 수행 | 확인할 근거 |
|---|---|---|
| E001 | 장비와 환경 | 배정·작업 경로 확인 후 칩, 메모리, macOS, Xcode, CMake, arm64 LibTorch 2.8.0 및 MPS 가용성 검증 |
| E002 | CPU 기준선 | T-018 원본 .pt와 고정 입력·기대 출력으로 로드 및 반복 추론 |
| E003 | MPS 연산 검사 | 자동 CPU fallback을 끄고 실제 장치 추적. searchsorted, scatter_reduce, Int64, 정렬, attention, 노름 연산별 오류·복사 기록 |
| E004 | 호환성 개선 | FP32와 혼합 경로 비교, 미지원 연산 대체 후 CPU·Windows 회귀 확인 |
| E005 | 수치 대조 | Windows CPU/CUDA와 Mac CPU/MPS 간 정규화, 특징, OSI, 단계별 자세, 최종 행렬 비교 |
| E006 | C++ 실행 | CMake Release 예제에서 cpu/mps 명시 선택, torch::jit::load 및 독립 추론. 요청 장치 사용 불가 시 명확히 실패 |
| E007 | 정확도 | split_v1 val 428건 full/cut 동일 사례 비교. T-020 품질군은 예측 고정 후 보조 집계 |
| E008 | 성능 | 장치별 100회 반복, 첫 실행과 워밍업 이후 동기화한 p50/p95, 최대 메모리, 전송·변환 포함 시간 |
| E009 | 배포 | 모델 해시, C++ 예제·빌드 방법, 호환성 표, 재현 명령, 결과와 한계 정리 |

## 판정 기준

두 장치 모두 Python 없이 100회 연속 성공해야 한다. T-018 대비 회전·이동 차이 중앙값은 각각 0.2°·0.1 mm 이하, full/cut별 오차 중앙값 증가는 각 0.05 mm 이하, 신규 뒤집힘과 NaN/Inf는 0건으로 한다. 직교성·행렬식, p95 및 5 mm 초과 건수도 보고한다. 같은 Mac CPU 대비 MPS 1.5배 가속은 최적화 목표다. T-018 최종 배포본 대조와 두 장치의 실측 없이 DONE으로 전환하지 않는다.

## 범위와 보고

등록 기준 Host main `a966c9a96faede541c65dd5936ce0cdc041cf8de`. Mac 경로·접근 방식·사용 가능 자료는 미정이다. 배정 후 실제 SHA와 작업 트리를 기록한다. 구현은 `GARF/torchscript/macos/`, C++ 예제는 그 아래 cpp/, 결과는 Git 제외 `GARF/runs/torchscript/macos/`로 분리한다. T-018 공통 코드 변경은 담당자와 조율한다. 신규 학습, test 실행, SSH, 장비 간 파일 전송, 기존 작업 변경은 등록 범위에 포함하지 않는다. [공통 규칙](../../management/HARNESS_RULES.md)에 따라 실행 전 RESULTS.md에 실험을 등록하고 STATUS.md에 시각·근거·오류·다음 단계·필요 승인을 남긴다.
