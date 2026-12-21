# T-018 · GARF TorchScript 이식 실험 기록

test 사용 0회. 공통: Host(WSL2, RTX 3060 Ti 8 GB, 드라이버 610.88), 작업 HEAD `693c637`(미커밋 신규 `GARF/torchscript/`), Python 2.8.0+cu128(torch_280), 원본 환경 `~/envs/garf_ref`(spconv-cu126 2.3.8, flash-attn 2.8.3, pytorch3d 0.7.8, torch-scatter 2.1.2), Windows Python 3.11 torch 2.8.0+cu128. 산출물은 `GARF/runs/torchscript/`(Git 제외). 실행 전에 아래 양식을 복사하고 실패·중단도 기록한다.

## 실험 양식

```text
Experiment ID / 가설 / 대조군
Git SHA / 작업 트리 변경과 재현 방법 / upstream 버전
Dataset 버전·해시 / train·val·test와 실제 사용 범위
Config 경로 / 하이퍼파라미터 / 학습·자세·추론 seed
PC / GPU / 환경 / 시작·종료 KST / checkpoint 경로·해시
평가 조건 / 결과 / 기준 대비 변화 / 시간 / 근거 경로
실패 원인·한계 / 검증 등급·검토자 / 후속 제안
```

## T-018-E001

### 환경·SDK·가중치 확인 (2026-12-21 10:16~10:40 KST · Verified, 확인 범위)

- **가설/대조군**: 로컬에서 원본 대조 자료와 빌드 도구를 확보하면 이후 단계를 Host만으로 검증할 수 있다. / 해당 없음.
- **가중치**: E006 `best_raw.ckpt`는 착수 시 로컬에 없었다. 사용자 지시(10:33)로 46번에서 해당 파일만 복사했다. SHA-256 `3c067f6ed6b129b1cc9ff52d5bb26409316a3d90e329cc92584276d907e0066b`(원격·로컬 일치), epoch 259, 원 가중치(비 EMA), `best_raw.json` val RMSE 중앙값 1.3617 mm(T-015 기록 일치). 개발용: `bite_garf_pub/last.ckpt` `692cdc8c…`(desktop 대조 자료와 일치), `best.ckpt` `d2cf791e…`.
- **텐서 점검**: 원본 563개 중 554개(값 56,232,912개)를 이름 바꿔 적재, 빠짐·남음·모양 불일치 0. 미사용 9개는 1단계 분할 head(`feature_extractor.batch_norm.*`, `coarse_segmenter.*`)로 추론 경로(`_extract_features`→`denoiser`)에서 쓰이지 않는다. E006과 dev 가중치의 구조가 같다.
- **원본 실행**: `~/envs/garf_ref`(torch_280 위 venv, GARF env 버전 그대로)에서 원본 `load_model`·`sample_poses` 실행 확인. `reference.py`로 입력·섞기 순서(randperm)·시작 자세·인코더 특징·단계별 자세·예측·최종 행렬 저장.
- **데이터**: 표준 `data/points/v1` 없음. `extract_val_points.py`로 `bitedata.extract_points`(수정 없음)를 val 428세트에 적용해 `GARF/runs/torchscript/points_v1_local/` 생성(426 ok + 시험 2). desktop 원본 대조 자료(`.garf-validation/reference.npz`, 서버 RTX 3090 원본 실행)의 val 첫 2세트 입력과 점·법선이 비트 단위로 같다. 나머지 세트는 같은 결정적 절차로 만들었으나 개별 비교는 하지 않았다.
- **SDK**: VS2022 Professional MSVC 14.39, CMake 3.28.3, CUDA 12.8 툴킷, LibTorch는 Windows torch 2.8.0+cu128 wheel(`git a1cb3cc`, 헤더·CMake 설정·DLL 포함). 공식 libtorch zip은 받지 않았다(동일 빌드의 공유 라이브러리).
- **한계**: 원본 대조는 로컬 RTX 3060 Ti·batch 1 기준이다. 학습 서버의 batch 16 평가와는 voxel 격자(배치 최솟값)·섞기 순서·잡음 순서가 다르다.

## T-018-E002

### 기본 Torch 연산 구현 (2026-12-21 10:20~11:00 KST · Verified, 구현 점검 범위)

- **가설**: spconv·flash-attn·torch_scatter·pytorch3d를 기본 연산으로 바꾸고 입력·초기 자세·OSI·좌표 복원을 보존하면 원본과 같은 정렬을 낸다. **대조군**: 원본 GARF(`garf_common.sample_poses`).
- **구현**: `GARF/torchscript/garf_ts.py`(RPF 직렬화 재사용), `weights.py`. 원본 동작 그대로 따른 점: 부품별 batch 직렬화 + 4가지 순서 섞기(perms 버퍼, 기본 seed 0 순서 `[[0,1,3,2],[0,2,3,1],[3,2,0,1],[3,0,2,1]]`), spconv submanifold 반쪽 커널 + 거울 쌍 규칙(같은 칸 대표 점 = 행 번호 최소), flash 경로 patch 1024 끝 채우기, decoder 첫 블록 CPE가 skip 특징을 받는 동작, AdaLN·GEGLU·부품별 평균, pytorch3d 0.7.8 회전 변환 식, scheduler float32 sigma, OSI 1단계 후 20단계, 기준 부품 매 단계 항등.
- **원본과 다른 점**: fp32 계산(attention만 GPU fp16), 한 쌍 단위, K개 답은 인코더 1회 + denoiser batch(원본은 답마다 인코더 재실행·섞기 순서 변화), 해시 경쟁 대신 최소 행 번호.
- **결정성 수정**: 거울 쌍 몫을 `index_add_`로 더하던 1차 구현은 CUDA 반복 편차 0.001~0.003°를 냈다. 칸별 합(`members`) + 수집으로 바꿔 CUDA·CPU 반복 차이 0을 확인했다.
- **1차 대조(dev 가중치)**: desktop 대조 자료 2건(OSI 없음) 최종 0.036°/0.022 mm, 0.038°/0.016 mm. 희소 합성곱 규칙별 인코더 특징 상대 MAE: spconv 규칙 2.5%/2.0%, RPF식 대칭 3.7%/3.9%로 spconv 규칙을 채택. 차이는 같은 칸에 점이 여럿인 점(23~25%)에 몰린다.

## T-018-E003

### torch.jit.script 변환 (2026-12-21 10:30~11:20 KST · Verified, 변환 점검 범위)

- **결과**: `GARF/runs/torchscript/t015_e006/garf_ts.pt` 225,219,859 B, SHA-256 `39d289cfb332b109b2f039c6124cb6ac1cfc45724bc706044d7a1990231ced07`(다시 내보내면 코드가 같아도 해시가 바뀜, 최종 해시는 E007에서 고정). `export_opnames` 122개, 이름공간 aten·prim만(외부 확장 0, `opnames.txt`). 보고서 `export_report.json`.
- **재로드·장치**: eager·script·재로드 출력 max|ΔT| 0(CUDA·CPU), 내부 잡음(manual_seed 0)과 명시 시작 자세 결과 동일, float64 [K,4,4], det 1, 직교 오차 ≤ 3e-16. 같은 시작 자세 CPU vs CUDA 0.0029°/0.0015 mm.
- **오류와 수정**: `tolist` 타입 표기, `Tensor.norm` → `linalg.vector_norm`, 전역 상수 참조. TorchScript TensorExpr 융합이 켜지면 CUDA 두 번째 호출부터 결과가 0.003° 달라져(이후 고정) 기본값을 끔으로 정했다(속도 1.44 → 1.56 s, 약 8%).

## T-018-E004

### 단계별 수치 대조 (2026-12-21 11:20~12:10 KST · Verified, val 16세트×full/cut = 32건)

- **가설/대조군**: 같은 입력·섞기 순서·시작 자세를 주면 이식 결과와 원본의 차이는 원본끼리 반복 편차 수준이다. / 원본 GARF(`~/envs/garf_ref`, RTX 3060 Ti, batch 1, fp16 autocast, OSI+20단계, 세트마다 `manual_seed(seed)`).
- **방법**: `reference.py`가 원본의 입력·섞기 순서·시작 자세·인코더 특징·단계별 자세와 예측·최종 행렬을 저장한다. `compare.py`는 같은 입력·순서·시작 자세로 이식 모델을 돌린다. 항목은 다음과 같다. 원본 궤적을 넣은 단계별 예측 차이(teacher forcing), 자체 궤적 최대 차이, 최종 회전·이동·점 RMSE. 또 mm 입력 forward 경로와 정규화 경로의 차이를 잰다. 같은 seed 0 원본을 두 번(a, b) 돌려 원본 자체 편차를 따로 쟀다. 회전 차이는 소각에서 정확한 atan2 식이다. 근거는 `GARF/runs/torchscript/t015_e006/e004/*.csv`, `compare_log.txt`, 원본 결과는 `GARF/runs/torchscript/ref/e006_val16_osi_*.npz`.
- **dev 가중치 1차(8세트×2)**: 이식-원본 회전 중앙값 0.068°(최대 0.198°), 이동 0.033 mm(최대 0.118 mm). 원본끼리 0.065°(최대 0.216°), 0.027 mm(최대 0.091 mm).
- **E006 가중치 결과(최종 회전, 이동)**:

| 비교 | 회전 중앙값 / 최대 | 이동 중앙값 / 최대 |
|---|---|---|
| 원본 a vs 원본 b (seed 0, 원본 자체 편차) | 0.062° / 0.252° | 0.024 / 0.134 mm |
| eager CUDA vs 원본 a (seed 0) | 0.0512° / 0.411° | 0.0258 / 0.243 mm |
| `garf_ts.pt` CUDA vs 원본 a | eager와 동일(차이 0) | 동일 |
| eager CUDA vs 원본 b (seed 0) | 0.0510° / 0.576° | 0.0206 / 0.318 mm |
| eager CUDA vs 원본 seed 1 | 0.0495° / 0.377° | 0.0236 / 0.190 mm |
| eager CUDA vs 원본 seed 2 | 0.0527° / 4.123° | 0.0286 / 1.525 mm |

- **중간 단계(seed 0, vs a)**: 인코더 특징 상대 MAE 중앙값 2.7%(최대 4.5%), teacher forcing 예측 최대 차이 중앙값 0.017(최대 0.088), 궤적 최대 차이 중앙값 0.0008. mm 입력 forward와 정규화 경로 차이는 0.0012°(최대 0.054°)다. 32건 모두 det 1, 직교 오차 ≤ 2.2e-16, NaN/Inf 0.
- **seed 2 이상치 해석**: `set_0099_case126486173` full이 4.12°/1.52 mm로 컸다. 같은 seed 2로 원본만 2회 더 실행했다. 원본 세 번끼리 2.32°/0.91 mm, 6.40°/1.95 mm, 4.12°/1.06 mm 차이가 났다(`ref/e006_0099_full_s2_{c,d}.npz`). 이 경우는 원본 자체가 실행마다 크게 갈라지는 분기 사례다. 이식 차이(4.12°)는 원본 자체 편차 범위(2.3~6.4°) 안에 있어 이식 오류로 보지 않는다. 다음으로 큰 차이는 `set_0146` full이다(seed 0 0.41°, 원본끼리 0.22°).
- **기타 관찰**: seed 1·2는 원본 섞기 순서가 내장 기본 순서(seed 0)와 다르다(`perms_equal_default=False`). 그래서 이 두 seed의 mm forward 차이(중앙값 0.20°)는 섞기 순서가 다른 탓이다. 이식 오차가 아니다. seed 1 `set_0099` cut은 궤적 최대 차이가 1.55인데 최종 회전 차이는 0.20°다. 중간 단계 쿼터니언 부호 반전(q ≡ −q, w≈0 근처 표준화)으로 해석한다(가설, 최종 결과에는 영향 없음).
- **목표 대비**: 회전 중앙값 0.05°(≤ 0.2°), 이동 중앙값 0.021~0.029 mm(≤ 0.1 mm)로 세 seed 모두 충족. 원본 자체 편차(0.062°/0.024 mm)와 같은 수준이다.
- **한계**: 원본은 로컬 RTX 3060 Ti·batch 1 실행이다. 학습 서버 batch 16 평가와 다르며 그 차이는 E006에서 따로 본다. 32건 표본이다.
- **`.pt` CPU vs 원본 a(재부팅 후 재실행, 12:49~13:42)**: 회전 중앙값 0.0505°(최대 0.416°), 이동 0.026 mm(최대 0.245 mm)로 CUDA(0.0512°/0.026 mm)와 같은 수준이다. 32건 모두 유한값, det 1(`e004/pt_cpu_vs_orig_a.csv`).

## T-018-E005

### Windows C++ 실행 (2026-12-21 11:05~11:25 KST · Verified, 샘플 1세트·K=2)

- **빌드**: `GARF/torchscript/cpp/build_win.bat` → MSVC Release x64, CMake, LibTorch 2.8.0(+cu128) 성공(경고만). `garf_infer.exe`가 `LibTorch 2.8.0`, CUDA 사용 가능을 출력. Python 없이 `torch::jit::load`.
- **입력**: val `set_0020_case131838846` full, 2,500+2,500점, K=2, OSI+20단계, `sample/initial.f32` 같은 시작 자세, 융합 끔. 실행 시 사용한 .pt는 같은 코드로 직전에 내보낸 판(`f34911d5…`)이다.
- **결과(같은 장치 Windows)**: C++ vs Windows Python TorchScript CUDA·CPU 모두 max|ΔT| 0(목표 ≤ 0.001°·0.001 mm 충족). 반복 5회 차이 0, det 1, 직교 오차 ≤ 2.2e-16. 플랫폼 간(WSL Linux Python vs Windows C++): CUDA 0.00096°/0.00027 mm, CPU 0.00002°/0.000005 mm.
- **시간(Windows, K=2)**: CUDA 첫 호출 11.4 s(로드 0.68 s 별도), 안정 2.85 s. CPU 약 67 s. 측정 기준 차이로 WSL(K=1 1.44 s)과 직접 비교하지 않는다.
- **최종 .pt 재확인(12:05~12:15 KST)**: 최종 `garf_ts.pt`(`39d289cf…`, E006 평가 파일과 동일)로 같은 샘플을 다시 실행했다. C++ vs Windows Python TorchScript는 CUDA·CPU 모두 max|ΔT| 0.0이다. 반복(CUDA 5회, CPU 2회) 차이 0, det 1, 직교 오차 ≤ 2.2e-16. WSL Python 기대값 대비 CUDA 0.00096°/0.00027 mm, CPU 0.000022°/0.000005 mm로 이전 판과 같다. 근거 `GARF/runs/torchscript/t015_e006/cpp_out/*_final.txt`. 이때 시간(CUDA 안정 7.2 s, CPU 68~69 s)은 E006 평가와 GPU·CPU를 같이 쓴 값이라 속도 근거로 쓰지 않는다.
- **한계**: 샘플 1세트. 여러 세트 반복은 E007에서 한다.

## T-018-E006

### val 정확도 대조 (2026-12-21 11:27~12:50 KST, 재부팅으로 12:00~12:03 중단 후 재개 · Verified, val 428세트×full/cut)

- **가설/대조군**: 이식 모델의 val 지표는 같은 조건의 원본과 같다(중앙값 증가 ≤ 0.05 mm, 새 뒤집힘 0, NaN/Inf 0). / 원본 GARF 로컬 실행 두 가지. `orig_b1`은 세트마다 `manual_seed(0)`, batch 1로 이식 모델과 시작 자세가 같다. `orig_b16`은 `t015_eval.py`와 같은 batch 16 생성으로, variant마다 seed 0을 한 번 준다.
- **조건**: `eval_val.py`, 답 1개(K=1), seed 0, OSI 1회 + 20단계. 입력 자세는 `bitedata.monitor.evaluate_sets`와 같다(`pose_rng(세트, 0)`). 지표는 `bitedata.metrics.evaluate_pair`(정답 위치 저장 점 8,192개, 후처리 전). 점 자료는 `GARF/runs/torchscript/points_v1_local`. 이식 모델은 `garf_ts.pt`(`39d289cf…`)를 CUDA에서 mm 입력 forward로 실행했다. RTX 3060 Ti 1대. test 미사용.
- **근거**: `GARF/runs/torchscript/t015_e006/e006_val/{ts_cuda,orig_b1,orig_b16}_{full,cut}.csv`·`_summary.json`, 사례별 비교 `ts_vs_orig_summary.csv`, `run_log.txt`.

| 지표 (후처리 전) | 이식 `ts_cuda` | 원본 `orig_b1` | 원본 `orig_b16` | T-015 기록(서버, E006 원 가중치) |
|---|---|---|---|---|
| full 중앙값 / 평균 / p95 (mm) | 1.346 / 1.813 / 4.78 | 1.347 / 1.811 / 4.75 | 1.356 / 1.808 / 4.73 | 1.347 / 1.811 / – |
| full <2 mm / >5 mm / 뒤집힘 / NaN | 69.2% / 20 / 0 / 0 | 69.2% / 20 / 0 / 0 | 68.5% / 18 / 0 / 0 | – / 18 / – / – |
| cut 중앙값 / 평균 / p95 (mm) | 1.233 / 1.645 / 4.28 | 1.238 / 1.646 / 4.29 | 1.210 / 1.640 / 4.23 | 1.216 / – / – |
| cut <2 mm / >5 mm / 뒤집힘 / NaN | 72.7% / 10 / 0 / 0 | 72.4% / 11 / 0 / 0 | 73.4% / 13 / 0 / 0 | – |
| 회전 오차 중앙값 full / cut | 2.79° / 2.40° | 2.80° / 2.42° | 2.68° / 2.45° | – |

- **사례별 비교(같은 428세트)**:

| 비교 | variant | 중앙값 변화 | 세트별 RMSE 차이 \|중앙값\| / p95 | +0.5 mm 이상 악화 / 개선 | 새 >5 mm / 사라진 >5 mm | 예측 자세 차이 회전 중앙값 / p95 / 최대 | 이동 중앙값 / p95 / 최대 |
|---|---|---|---|---|---|---|---|
| 이식 vs 원본 b1 | full | −0.001 mm | 0.012 / 0.059 mm | 0 / 0 | 0 / 0 | 0.061° / 0.21° / 1.29° | 0.026 / 0.077 / 0.28 mm |
| 원본 b16 vs 원본 b1 | full | +0.009 mm | 0.126 / 0.576 mm | 18 / 15 | 1 / 3 | 0.65° / 2.15° / 7.14° | 0.24 / 0.82 / 1.73 mm |
| 이식 vs 원본 b1 | cut | −0.004 mm | 0.012 / 0.064 mm | 0 / 0 | 0 / 1 | 0.062° / 0.23° / 1.06° | 0.027 / 0.080 / 0.38 mm |
| 원본 b16 vs 원본 b1 | cut | −0.028 mm | 0.101 / 0.463 mm | 7 / 12 | 3 / 1 | 0.58° / 1.89° / 7.18° | 0.22 / 0.68 / 3.31 mm |

- **판정**: 목표를 충족한다. 원본 b1 대비 중앙값 변화는 full −0.001 mm, cut −0.004 mm(목표 ≤ +0.05 mm). 새 뒤집힘 0, 새 >5 mm 0, NaN/Inf 0, det·직교 오차 ≤ 1.1e-15. 세트별 최대 악화는 full 0.23 mm(`set_4878`), cut 0.40 mm(`set_4119`)이고 0.5 mm 이상 악화는 0건이다. 예측 자세 차이(회전 중앙값 0.06°, 이동 0.026 mm)는 E004 32건 결과와 같은 수준이다.
- **원본 자체 편차와 구분**: 원본을 batch 16으로 돌리면 voxel 격자 기준(배치 최솟값)·섞기 순서·잡음 순서가 바뀐다. 이것만으로 batch 1 대비 세트별 RMSE 차이 중앙값 0.10~0.13 mm, 자세 회전 차이 중앙값 0.6°가 생긴다. 이식 차이는 이 원본 실행 방식 차이의 약 1/10이다. 해석: 이식 오차는 원본의 실행 조건 민감도보다 훨씬 작다.
- **T-015 기록 재현**: 로컬 `orig_b16` full 1.356 mm(기록 1.347), cut 1.210 mm(기록 1.216), full >5 mm 18건(기록 18), 평균 1.808(기록 1.811). GPU(RTX 3060 Ti vs 학습 서버)와 점 자료(로컬 재생성) 차이 안의 근접 재현으로 본다. 개별 사례 비교는 하지 않았다.
- **한계**: 원본·이식 모두 seed 0 한 번 실행이다. 로컬 점 자료는 서버 입력과 처음 2세트만 비트 일치를 확인했다. 후처리(w07_a15_lp) 후 지표는 이 업무 범위 밖이라 재지 않았다.

## T-018-E007

### 속도·메모리, 재현 문서, 최종 해시 (2026-12-21 13:45~14:10 KST · Verified, 샘플 1세트)

- **조건**: `garf_ts.pt`(`39d289cf…`), val `set_0020_case131838846` full(2,500+2,500점), OSI + 20단계, 융합 끔, 다른 GPU 작업 없음. RTX 3060 Ti 8 GB, i9-11900K. `bench.py`는 예열 2회 뒤 5회(CPU 3회) 중앙값을 낸다. C++은 `garf_infer.exe` 7회 반복이다.
- **결과**:

| 실행 | 장치 | K | TF32 | 반복 호출 중앙값 | 첫 호출 | 인코더 / 생성 | 최대 메모리 |
|---|---|---|---|---|---|---|---|
| WSL Python TS | CUDA | 1 | 끔 / 켬 | 1.56 / 1.20 s | – | 0.05 / 1.53 s | 395 MB |
| WSL Python TS | CUDA | 5 | 끔 / 켬 | 6.53 / 5.02 s | – | 0.04 / 6.52 s | 1,059 MB |
| Windows C++ | CUDA | 1 | 끔 | 1.65 s | 9.8 s(로드 0.6 s 별도) | – | – |
| Windows C++ | CUDA | 5 | 끔 | 6.92 s | 8.3 s | – | – |
| WSL Python TS | CPU 8스레드 | 1 | – | 33.1 s | – | 0.33 / 33 s | – |

- **해석**: 시간의 97% 이상이 Denoiser 21회 호출이다(K=1 한 단계 약 73 ms). K에 거의 비례해서 늘어난다(K=5/K=1 = 4.2배). TF32를 켜면 약 23% 빨라지고 결과 차이는 0.005~0.008°/0.001~0.003 mm지만, 검증은 TF32 끔 기준이다. C++과 Python의 CUDA 속도는 같은 수준이다(1.65 vs 1.56 s, OS 차이 포함).
- **문서·해시**: `GARF/torchscript/README.md`에 파일, 입출력 규약, 원본과 다른 점, 검증 표, 재현 명령, Windows 빌드·실행·코드 예시, 속도 표, GPL-3.0 주의를 정리했다. 최종 파일은 `garf_ts.pt` 225,219,859 B, SHA-256 `39d289cfb332b109b2f039c6124cb6ac1cfc45724bc706044d7a1990231ced07`이다. E004 일부, E005 최종 재확인, E006, E007 모두 이 파일로 했다. 근거: `GARF/runs/torchscript/t015_e006/bench_wsl_cuda.json`, `bench_wsl_cpu.json`, `bench_win_cpp_cuda.txt`.
- **한계**: 샘플 1세트, 단일 장비다. Windows C++ CPU 시간(K=2 68 s)은 E006 평가와 동시에 잰 값이라 참고용이다. C++ 메모리는 따로 재지 않았다. C++ 여러 세트 반복은 하지 않았고, C++ = Python TS(같은 장치 차이 0)와 Python TS의 val 428세트 결과로 갈음했다.

### 합성 입력 대조 (2026-12-21 14:40~15:05 KST · Verified, 보완: 다른 장비와 수치 비교용)

- **목적**: 실제 스캔 `sample/`은 환자 유래 자료라 Git으로 공유할 수 없다. 대신 같은 입력을 어느 장비에서나 만들 수 있는 합성 입력 생성기를 둔다(T-019 등 다른 장비 대조용).
- **구현**: `GARF/torchscript/make_synth_sample.py`(numpy만 필요). U자 아치 띠 높이장 표면과 유리함수 둔덕을 쓴다. 상악은 뒤집은 뒤 임의 강체 변환을 한다. 2,500+2,500점, K=2 시작 자세. 사칙연산·sqrt·PCG64 균등 난수만 쓰고 점은 1/1024 mm 격자로 반올림한다. 파일별 SHA-256을 `sample.json`에 기록한다.
- **결정성**: 같은 명령을 WSL에서 두 번, garf_ref 환경에서 한 번, Windows Python에서 한 번 실행했다. 모두 `sha256_all` `58fce133f8d79ca28ba01c2983b28d558544e735a152ea8196301c200066c6a2`로 같았다(numpy 2.1.2 등). 파일별 값은 lower_points `b45d1e39…`, lower_normals `ddd5dbcf…`, upper_points `f6b7a445…`, upper_normals `759638b1…`, initial `4caaa886…`.
- **모델 결과**(`garf_ts.pt` `39d289cf…`, initial.f32, OSI+20, 융합 끔): 두 답 모두 상악을 하악 아치 위로 옮겼다(정렬 후 상악 중심 xy가 하악 중심과 2 mm 안). det 1, 반복 차이 0. CUDA vs CPU(WSL) 0.0048°/0.0022 mm. Windows C++ vs WSL Python은 CUDA 0.0021°/0.0008 mm, CPU 0.000017°/0.000007 mm로 실제 샘플(E005)과 같은 수준이다.
- **기준 출력**(합성 입력의 모델 출력이며 환자 자료가 아니다. WSL Python CPU, 행 우선 4×4 두 개, 상악 mm → 하악 mm). 다른 장비의 CPU 결과는 이 값과 1e-4° 수준, GPU 결과는 0.01° 수준 안에 들 것으로 예상한다(가설).

```text
K0  0.76222630776566591 -0.58877318934346023 -0.26899291302978623  1.3038917509177299
   -0.044252256274192436 0.36718638897243239 -0.92909412524675272 23.767110127396364
    0.64579624771638577  0.7200835279769392   0.25382458346606429 14.643109000535121
K1  0.75047381192418472 -0.61562644949257672 -0.24040202224845661  0.62112306219839675
   -0.031531484858217884 0.32998286108607955 -0.94346016177265335 23.37531263400712
    0.66014757674221569  0.71562237672854334  0.22823187955842517 15.264268207199649
```

- **근거**: `GARF/runs/torchscript/synth_sample/`(Git 제외) `expected_T_mm_{cpu,cuda}.txt`, `T_cpp_win_{cpu,cuda}.txt`. Windows 생성본은 `synth_sample_win/`.
