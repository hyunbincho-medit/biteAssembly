# T-019 · macOS 이식 실험 기록

test 사용 0회. 공통: Apple M2 Pro(CPU 12코어(성능 8·효율 4), GPU 19코어, RAM 32 GB), macOS 15.2 arm64, Xcode 16.2, CMake 3.31.6. 저장소 `/Users/medit_ai/repo/biteAssembly`, 착수 HEAD `165c496`. 가중치 T-015-E006 `best_raw.ckpt` SHA-256 `3c067f6e…0066b`(46번에서 복사). 산출물은 `GARF/runs/torchscript/macos/`(Git 제외). 실행 전에 아래 양식을 복사하고 실패와 중단도 기록한다.

```text
Experiment ID / 가설 / 대조군
Git SHA / 작업 트리 변경과 재현 방법 / upstream 버전
Dataset 버전·해시 / train·val·test와 실제 사용 범위
Config 경로 / 하이퍼파라미터 / 학습·자세·추론 seed
PC / GPU / 환경 / 시작·종료 KST / checkpoint 경로·해시
평가 조건 / 결과 / 기준 대비 변화 / 시간 / 근거 경로
실패 원인·한계 / 검증 등급·검토자 / 후속 제안
```

## T-019-E001

### 장비·환경·가중치·val 자료 확인 (2026-12-21 14:05~14:16 KST · Verified, 확인 범위)

- **가설/대조군**: 이 Mac에서 torch 2.8.0 arm64(CPU·MPS)와 LibTorch 2.8.0 CMake 설정을 쓸 수 있고, 같은 가중치로 T-018과 같은 연산 구성의 `.pt`를 만들 수 있다. / T-018-E003 기록(연산 122개, aten·prim만).
- **환경**: conda `sap_py39`(Python 3.9.23, torch 2.8.0 git `a1cb3cc`, T-018 Windows wheel과 같은 빌드 번호, numpy 2.0.2, scipy 1.13.1, pandas 2.3.1). 이 환경에는 six·python-dateutil·packaging 등의 메타데이터만 있고 파일이 빠져 있어 pandas를 불러올 수 없다. 원 환경은 건드리지 않았다. 대신 `~/envs/garf_mac`(`--system-site-packages` venv)에 python-dateutil 2.9.0.post0·six 1.17.0만 설치했다. MPS 빌드·사용 가능. CPU 스레드 기본 8개. LibTorch CMake 설정은 `site-packages/torch/share/cmake`에 있다.
- **가중치**: 46번 `/data1/hbcho/biteAssembly/GARF/runs/saved_model/t015_e006/best_raw.ckpt`·`best_raw.json`을 읽기 전용으로 복사했다(사용자 지시). SHA-256 `3c067f6ed6b129b1cc9ff52d5bb26409316a3d90e329cc92584276d907e0066b`(원격·로컬·T-018 일치), epoch 259, val RMSE 중앙값 1.3617 mm.
- **val 자료**: 46번 `data/points/v1`에서 split_v1 val 428세트와 `manifest.csv`를 로컬 `data/points/v1/`(Git 제외, 323 MB)로 복사했다(사용자 승인). `split_v1.csv` SHA-256 `8b5ae2a1…`(원격·로컬 일치). 429개 파일 모두 원격과 SHA-256 일치(목록 해시 `d34a891e…`). T-018의 로컬 재생성 자료와 달리 학습 서버 입력과 같은 파일이다. test는 복사하지 않았다.
- **변환(Mac CPU)**: T-018 `export_ts.py`를 수정 없이 실행했다. 가중치 554개 적재, 미사용 9개, perms `[[0,1,3,2],[0,2,3,1],[3,2,0,1],[3,0,2,1]]`(T-018과 같음). `GARF/runs/torchscript/macos/t015_e006/garf_ts.pt` 225,220,115 B, SHA-256 `6f4365ff86081703ce6a9cfb6e9baa2b1faff29fc4100b97e3073e8554599484`, 연산 122개, aten·prim만. T-018 파일(225,219,859 B, `39d289cf…`)과는 zip 메타데이터만큼 크기·해시가 다르다(T-018 README에 기록된 현상). CPU eager·script·재로드·내부 난수 경로 차이 0, det 1, 직교 오차 2.2e-16. 시험 입력 `sample/`은 T-018과 같은 `set_0020_case131838846` full이다. 다만 시작 자세는 CPU `manual_seed(0)`으로 뽑았다(T-018은 CUDA).
- **한계**: T-018 원본 `.pt`, Windows 기대 출력, 사례별 CSV는 Host에만 있다(Git 제외). 그래서 파일 단위 대조 대신 같은 가중치·같은 코드·같은 연산 목록으로 동일성을 판단했다.

## T-019-E002

### CPU 기준선 (2026-12-21 14:13~14:24 KST · Verified, 샘플 1세트·K=2)

- 같은 입력·시작 자세에서 `garf_ts.pt`를 CPU로 3회 실행한 결과가 비트 단위로 같다. 시간은 35.3~36.0 s(K=2, 8스레드, 다른 작업과 겹치지 않음)다. E004 `cpu_base`이며 근거는 `e004_report.json`이다.

## T-019-E003

### MPS 연산 검사 (2026-12-21 14:17~14:18 KST · Verified, 연산 단위·샘플 1세트)

- **조건**: `PYTORCH_ENABLE_MPS_FALLBACK=0`(자동 CPU 대체 끔). `GARF/torchscript/macos/probe_mps.py`로 원본 `garf_ts.GarfBite` eager를 MPS로 옮겨 단계별로 실행했다. 근거 `GARF/runs/torchscript/macos/t015_e006/e003_probe.json`.
- **연산 단위(CPU 대비)**: int64 비트 연산, 안정 정렬(1차원·dim 1), `searchsorted`(int64, 2^40 범위), `cumsum`, `nonzero`, 2차원 index_put, int64 큰 값 수집, `scatter_reduce` amax는 모두 정확히 같다. SDPA FP32 최대 3.0e-6, LayerNorm 7.2e-7, GELU 4.8e-7, 노름 9.5e-7이다.
- **실패**: float64 텐서를 만들 수 없다(`normalize` 614행, `to_matrix` 679행).
- **주의(가설 아님, 재현됨)**: MPS의 int64 `scatter_`는 값이 2^31 이상이면 하위 32비트로 잘린다(5000/5000 불일치). 2^31 미만 값, 음수, 인덱싱 대입은 정확하다. `garf_ts.py`는 `scatter_`에 행·칸 번호(< 5,000)만 넣고, 큰 z-order·Hilbert 부호는 정렬·수집에만 쓴다. 그래서 이 모델에는 영향이 없다. 모델 코드를 바꿀 때 주의해야 한다.
- **단계 단위(CPU float64 정규화 결과를 넣어 비교)**: FP32 정규화 좌표 최대 차이 1.2e-7, 중심 3.3e-7 mm. 인코더 특징 최대 1.8e-5(상대 MAE 4.7e-7). 생성(OSI + 20단계, K=2) 최종 자세 최대 1.5e-7. 인코더·생성 모두 CPU fallback 없이 MPS에서 실행된다.

## T-019-E004

### MPS 호환성 개선 (2026-12-21 14:18~14:24 KST · Verified, 샘플 1세트·K=2)

- **변경**: `GARF/torchscript/macos/garf_mac.py`의 `GarfBiteMac`이 `GarfBite`를 상속한다. `normalize`·`to_matrix`만 장치를 보고 나눈다. CPU·CUDA는 T-018과 같은 float64 식이다. MPS는 같은 식을 float32로 계산하고, 결과 행렬은 CPU float64로 옮겨 반환한다. T-018 공통 코드(`garf_ts.py`)는 바꾸지 않았다.
- **산출물**: `GARF/runs/torchscript/macos/t015_e006/garf_ts_mac.pt` 225,226,541 B, SHA-256 `7e35902d462c6dedb63b8b116f808766ee4dbb3e40127fe7180b7de84c9e3190`. 연산 125개로 T-018 대비 `aten::cpu`, `aten::eq.str`, `prim::type`이 추가됐고 aten·prim 외 연산은 0이다. 근거 `e004_report.json`, `opnames_mac.txt`, `GARF/torchscript/macos/export_mac.py`.
- **결과(같은 입력·시작 자세, K=2, 3회 반복)**:

| 경로 | 대비 | 회전 최대 | 이동 최대 | 직교 오차 / \|det−1\| | 반복 동일 | 1회 시간 |
|---|---|---|---|---|---|---|
| macOS `.pt` CPU | T-018 코드 `.pt` CPU | 1.1e-15° | 0 (max\|ΔT\| 0) | 2.2e-16 / 4.4e-16 | 예 | 34.9~38.2 s |
| 순수 MPS(FP32) | 같은 CPU | 9.5e-6° | 2.6e-6 mm | 1.0e-7 / 8.5e-8 | 예 | 13.1~14.4 s |
| 혼합(전후처리 CPU FP64, 인코더·생성 MPS) | 같은 CPU | 1.3e-5° | 3.7e-6 mm | 2.2e-16 / 2.2e-16 | 예 | 13.0~13.4 s |

- **판정**: CPU 회귀 없음(비트 단위 같음). 순수 MPS와 혼합 경로의 정확도·속도 차이는 무시할 수준이다. 순수 MPS를 기본으로 정한다. 순수 MPS는 행렬을 FP32로 만들어 직교 오차가 1e-7이다. 내부 난수 경로(시작 자세 없음)도 MPS에서 실행된다. 단 장치 생성기가 달라 CPU와 시작 자세가 다르다.
- **한계**: 샘플 1세트다. CUDA·Windows에서 `garf_ts_mac.pt` 회귀(같은 float64 분기)는 실행해 보지 않았다(UNKNOWN). 시간은 정식 측정이 아니다(E008).

## T-019-E005

### CPU·MPS 단계별 수치 대조와 플랫폼 대조 (2026-12-21 14:26~14:50 KST · Verified, val 16세트×full/cut + 합성 입력)

- **가설/대조군**: 같은 입력·시작 자세에서 MPS 결과는 Mac CPU와 회전 0.2°·이동 0.1 mm보다 훨씬 작게 다르고, Mac 결과는 T-018 Windows·Linux 결과와 같은 수준이다. / Mac CPU `garf_ts_mac.pt`(T-018 CPU와 같은 계산), T-018 합성 입력 기준 행렬(WSL Python CPU).
- **(1) val 16세트×full/cut, MPS vs Mac CPU**: `eval_mac.py --record`, K=1, seed 0, OSI + 20단계. 시작 자세는 세트마다 CPU `manual_seed(0)`으로 뽑아 두 장치에 같은 값을 넣었다(32건 모두 확인). 자동 fallback 끔. 근거 `GARF/runs/torchscript/macos/t015_e006/e005/`(`cmp_mac_mps_vs_mac_cpu.csv`, `_summary.json`), 분석 `GARF/torchscript/macos/compare_dev.py`.

| 항목 | full 중앙값 / 최대 | cut 중앙값 / 최대 |
|---|---|---|
| 최종 회전 차이 | 1.2e-5° / 0.0022° | 1.2e-5° / 0.027° |
| 최종 이동 차이 | 4.5e-6 / 0.0013 mm | 5.0e-6 / 0.012 mm |
| 세트별 RMSE 차이 \|Δ\| | 2.5e-6 / 0.0005 mm | 3.0e-6 / 0.012 mm |
| RMSE 중앙값 MPS / CPU | 1.7094 / 1.7094 mm | 1.9103 / 1.9103 mm |
| 정규화 좌표 최대 / 중심 최대 | 1.8e-7 / 1.0e-6 mm | 1.8e-7 / 1.1e-6 mm |
| 인코더 특징 상대 MAE | 4.6e-7 / 3.7e-4 | 4.8e-7 / 2.3e-3 |
| 단계별 자세 최대 / 예측 최대 | 3.0e-7 / 0.0010 | 3.7e-7 / 0.0036 |

- 새 뒤집힘·새 >5 mm·NaN·0.5 mm 이상 악화는 모두 0이다.
- **큰 특징 차이의 원인**: 5건(set_0031 full, set_0075·0131·0150·0099 cut)은 인코더 특징 최대 차이가 0.98~3.05로 크다. 나머지 27건은 1e-3 미만이다. 이 5건은 모두 voxel 격자(0.02) 칸이 다른 점이 정확히 1개다. FP32 정규화의 1e-7 차이로 칸 경계 점이 이웃 칸으로 넘어간 것이다. 최종 자세 영향은 최대 0.027°/0.012 mm다. T-018의 CPU vs CUDA 차이(격자 경계·부동소수점)와 같은 종류로 해석한다.
- **(2) 합성 입력 플랫폼 대조**: T-018 `b5c98a4`의 `make_synth_sample.py`를 Mac(numpy 2.0.2)에서 실행했다. `sha256_all` `58fce133…6a2`가 Windows·Linux와 같아 입력이 비트 단위로 같다. K=2, `initial.f32`, OSI + 20, 융합 끔. 기준은 T-018 RESULTS의 WSL Python CPU 행렬이다. 근거 `GARF/runs/torchscript/macos/synth_sample/`.

| Mac 실행 | 대비 T-018 WSL CPU 기준 회전 / 이동 | 직교 오차 | Mac Python 같은 장치 대비 |
|---|---|---|---|
| Python 2.8.0 CPU, T-018 코드 `.pt` | 7.9e-5° / 4.8e-5 mm | 4.4e-16 | – |
| Python 2.8.0 CPU, `garf_ts_mac.pt` | 7.9e-5° / 4.8e-5 mm | 4.4e-16 | 기준 |
| Python 2.8.0 MPS, `garf_ts_mac.pt` | 4.6e-5° / 4.0e-5 mm | 1.1e-7 | 기준 |
| C++ LibTorch 2.8.0 CPU / MPS | 위와 같음 | 같음 | max\|ΔT\| 0 / 0 |
| C++ LibTorch 2.9.0 CPU / MPS | 위와 같음 | 같음 | max\|ΔT\| 0 / 0 |

- Mac MPS vs Mac CPU(합성): 6.0e-5°/1.4e-5 mm. T-018 예상(다른 장비 CPU 1e-4° 수준)과 맞는다. Windows C++ CPU(T-018 기록 0.000017°)와 비교해도 같은 자릿수다.
- **한계**: Windows·Linux 대조는 합성 입력 1건(K=2)이다. 실제 스캔 사례별 대조(T-018 `ts_cuda` CSV)는 시작 자세 생성기가 달라 하지 않았다.

## T-019-E006

### macOS C++ 실행 (2026-12-21 14:27~14:52 KST · Verified, 실제 샘플 1세트·합성 입력, K=2)

- **코드**: `GARF/torchscript/macos/cpp/garf_infer_mac.cpp`, `CMakeLists.txt`(Release, arm64, LibTorch rpath), `build_mac.sh`. T-018 Windows 예제는 그대로 두었다. 장치는 `cpu|mps` 필수 인자다. 출력은 항상 CPU float64이고 TensorExpr 융합은 항상 끈다. MPS 반복 시간에는 결과를 CPU로 옮기는 시간까지 포함한다. 최대 RSS와 MPS 드라이버 할당량을 출력한다.
- **빌드**: Xcode 16.2 clang, CMake 3.31.6. (a) LibTorch 2.8.0: torch 2.8.0 arm64 wheel의 `share/cmake`. kineto 정적 라이브러리 없음 경고만 났다. (b) LibTorch 2.9.0: 공식 `libtorch-macos-arm64-2.9.0.zip`(72,294,188 B, SHA-256 `6d6af87cab301fa25cb4909697a03c65ed234e784cd96c8743a9ad6586238d0e`, build-hash `0fabc3ba`). 실행 파일은 libc10·libtorch·libtorch_cpu에만 링크되고 libtorch_python은 쓰지 않는다(Python 불필요).
- **LibTorch 2.9.0 공식 패키지 문제**: `libtorch_cpu.dylib`가 `/opt/homebrew/opt/libomp/lib/libomp.dylib`(Homebrew 절대 경로)를 참조한다. 그래서 Homebrew libomp가 없는 Mac에서는 `Library not loaded`로 실행 전에 실패한다. 함께 든 `lib/libomp.dylib`는 쓰이지 않는다(2.8.0 wheel은 `@rpath/libomp.dylib`). 해결 두 가지를 확인했다. ① `DYLD_LIBRARY_PATH=<libtorch>/lib`. ② 복사본에서 `install_name_tool -change … @rpath/libomp.dylib libtorch_cpu.dylib`, `-id @rpath/libomp.dylib libomp.dylib`, `codesign --force -s -`(ad-hoc 서명 검증 통과). ②로 빌드한 실행 파일은 환경 변수 없이 실행되고 결과도 같다. 배포에는 ②(또는 Homebrew libomp 의존 명시)가 필요하다.
- **결과**:

| 확인 | 결과 |
|---|---|
| 실제 샘플(`set_0020` full, K=2) C++ 2.8.0 MPS / CPU vs Python 2.8.0 같은 장치 | max\|ΔT\| 0 / 0, 반복 3·2회 차이 0, det·직교 정상 |
| 같은 샘플 C++ 2.9.0 MPS vs Python 2.8.0 MPS | max\|ΔT\| 0, 반복 3회 차이 0 |
| 합성 입력 C++ 2.8.0·2.9.0 × CPU·MPS | 4개 모두 Mac Python 같은 장치와 max\|ΔT\| 0 |
| 2.8.0 torch로 저장한 `.pt`를 LibTorch 2.9.0에서 로드 | 성공(경고 없음) |
| `PYTORCH_ENABLE_MPS_FALLBACK=1`로 mps 요청 | 거부, 종료 코드 4 |
| 지원하지 않는 장치(`cuda`) | 거부, 종료 코드 1 |
| T-018 `garf_ts.pt`를 MPS로 실행 | TorchScript 해석기 float64 오류(예상대로) |

- **시간(참고)**: 이 실행들은 E005·E007 평가와 동시에 돌렸다. 그래서 시간(MPS K=2 24~43 s, CPU 62~80 s)과 메모리는 성능 근거로 쓰지 않는다. MPS 드라이버 할당량이 4.8 GB(2.8.0), 6.7 GB(2.9.0)로 컸다. E008에서 단독 조건으로 다시 잰다.
- **한계**: 100회 연속 실행은 E008에서 한다. Windows에서 `garf_ts_mac.pt` 회귀는 확인하지 않았다(UNKNOWN). 2.9.0 Python(torch 2.9.0)으로 다시 내보낸 `.pt`는 만들지 않았다. 2.8.0 저장본이 2.9.0에서 비트 단위로 같게 동작해 필요하지 않다고 판단했다.

## T-019-E007

### val 428세트 정확도 (2026-12-21 14:26 ~ 12-22 14:15 KST · Verified, val 428세트×full/cut)

- **가설/대조군**: MPS·CPU의 val full/cut 지표가 서로, 그리고 T-018 `ts_cuda`(full 1.346 / cut 1.233 mm)와 같은 수준이다. / Mac CPU 사례별 비교, T-018 E006 요약 수치.
- **조건**: `eval_mac.py`(record 없음, `forward`), val 428 × full/cut, K=1, seed 0, OSI + 20단계. 시작 자세는 CPU `manual_seed(0)`이다. T-018 `ts_cuda`는 CUDA 생성기 시작 자세를 썼으므로 T-018과는 요약 수치만 비교한다. 점 자료는 46번 `data/points/v1` val(학습 서버 입력과 같음), 지표는 `bitedata.metrics.evaluate_pair`(후처리 전)다. test 미사용. 근거 `GARF/runs/torchscript/macos/t015_e006/e007_val/`.
- **MPS 결과 (2026-12-21 14:26 ~ 12-22 08:12 KST, 완료)**: 아래 표. 세트당 계산은 full 9.9 s, cut 11.1 s다. 실제 소요(17.8시간)가 긴 것은 Mac이 밤새 시스템 잠자기를 반복했기 때문이다(pmset 로그에 "Dark Wake Thermal Emergency" 포함). 세트별로 독립 계산하고 NaN이 0이므로 값에는 영향이 없다고 본다. CPU는 2026-12-22 14:15에 끝났다. E008·2.14.0·2.15.0 측정 동안 SIGSTOP으로 일시정지했다가 재개했으므로 CPU 소요 시간은 속도 근거로 쓰지 않는다.

| 지표 | Mac MPS | Mac CPU | T-018 `ts_cuda` | T-018 원본 batch 1 |
|---|---|---|---|---|
| full 중앙값 / 평균 / p95 | 1.359 / 1.808 / 4.66 mm | 1.359 / 1.808 / 4.66 mm | 1.346 / – / 4.78 mm | 1.347 / – / 4.75 mm |
| full <2 mm / >5 mm / 뒤집힘 / NaN | 69.2% / 19 / 0 / 0 | 69.2% / 19 / 0 / 0 | – / 20 / 0 / 0 | – / 20 / 0 / 0 |
| cut 중앙값 / 평균 / p95 | 1.232 / 1.648 / 4.30 mm | 1.232 / 1.648 / 4.30 mm | 1.233 / – / 4.28 mm | 1.238 / – / 4.29 mm |
| cut <2 mm / >5 mm / 뒤집힘 / NaN | 73.1% / 10 / 0 / 0 | 73.1% / 10 / 0 / 0 | – / 10 / 0 / 0 | – / 11 / 0 / 0 |

- full 중앙값 증가는 +0.013 mm로 기준(≤ 0.05 mm) 안이다. 시작 자세 생성기와 점 자료 출처가 T-018과 달라 요약 수준 비교만 유효하다.
- **MPS↔CPU 사례별 비교 (`compare_dev.py`, 같은 시작 자세)**:

| 비교 | 회전 차이 중앙값 / p95 / 최대 | 이동 차이 중앙값 / 최대 | 최대 \|ΔRMSE\| | 0.5 mm 이상 악화·개선 | 새 >5 mm·뒤집힘·NaN |
|---|---|---|---|---|---|
| full 428 | 1.1e-5° / 2.9e-5° / 0.0135° | 4.1e-6 / 0.0100 mm | 0.0045 mm | 0 / 0 | 0 / 0 / 0 |
| cut 428 | 1.1e-5° / 2.9e-5° / 0.0266° | 3.6e-6 / 0.0125 mm | 0.0120 mm | 0 / 0 | 0 / 0 / 0 |

  - 중앙값 RMSE 차이는 full +2.5e-6 mm, cut −2.5e-6 mm다. 최대 차이(0.027°·0.012 mm)도 기준(0.2°·0.1 mm) 안이다. E005와 같이 voxel 경계 점의 칸 변화로 생기는 소수 세트의 차이로 본다(사례별 원인 분석은 하지 않음).
- **판정**: Mac MPS와 CPU는 val 428 전체에서 같은 정확도를 낸다. T-018 CUDA와의 차이는 요약 수치 수준에서 기준 안이다. 이 결과는 torch 2.8.0 eager·`garf_ts_mac.pt` 기준이며, LibTorch 2.14.0 전환 시 val 428 재확인은 사용자 선택에 따라 진행한다.

## T-019-E008

### 성능, LibTorch 2.9.0 MPS 저하 원인과 attention 개선 (2026-12-22 08:12~10:45 KST · Verified, 샘플 1세트·val 16세트×full/cut)

- **가설/대조군**: 배포 LibTorch 2.9.0 C++에서 MPS가 같은 Mac CPU보다 1.5배 이상 빠르고 100회 연속 성공한다. / 같은 `.pt`·입력의 CPU, LibTorch 2.8.0, Python torch 2.8.0.
- **조건**: `bench_mac.sh`(C++ `cpp_build_290r` = LibTorch 2.9.0 rpath 수정본). `garf_ts_mac.pt`(`7e35902d…`), `sample_k1`(set_0020 full, K=1, CPU 시작 자세 1개)과 `sample`(K=2), OSI + 20단계, `PYTORCH_ENABLE_MPS_FALLBACK=0`, TensorExpr 융합 끔. MPS 시간은 동기화와 결과 CPU 복사를 포함한다. 다른 연산 작업은 SIGSTOP으로 멈추고 AC 전원·`caffeinate`로 측정했다. 근거 `GARF/runs/torchscript/macos/t015_e006/e008/`.
- **기본 측정 (C++ LibTorch 2.9.0)**:

| 실행 | 반복 | 실패 / 비유한 | 첫 호출 | 이후 p50 / p95 | 최대 RSS | MPS 드라이버 할당 |
|---|---|---|---|---|---|---|
| MPS K=1 | 101 | 0 / 0 | 12.57 s | 10.76 / 10.79 s | 419 MB | 4.0 GB |
| CPU K=1 | 101 | 0 / 0 | 16.97 s | 21.70 / 24.93 s | 1.63 GB | – |
| MPS K=2 | 11 | 0 / 0 | 22.32 s | 21.20 / 21.48 s | 381 MB | 6.7 GB |
| CPU K=2 | 11 | 0 / 0 | 35.19 s | 41.52 / 42.93 s | 1.49 GB | – |

- 모델 로드 MPS 0.26 s, CPU 0.13 s. 모든 반복의 결과가 첫 호출과 비트 단위로 같다. K=2는 MPS·CPU 모두 기대 출력(`expected_T_mm_{mps,cpu}.txt`)과 max|ΔT| 0이다. **두 장치 모두 100회 연속 성공(기준 충족), MPS/CPU 속도비 2.0배(목표 1.5배 충족).** CPU는 첫 호출이 이후보다 빠르고 17~26 s로 흔들린다(연속 부하에 따른 클럭 저하로 추정). MPS K=2는 K=1의 약 2배라 묶음 이득이 없다.
- **LibTorch 2.8.0 대비 저하 (같은 `.pt`, 번갈아 3라운드 × 11회)**: 2.9.0 p50 11.25 / 11.41 / 11.16 s, 2.8.0 6.66 / 6.66 / 6.38 s다(별도 21회 6.58 s). 2.9.0이 약 1.7배 느리고 MPS 드라이버 할당도 4.0 GB 대 3.1 GB로 크다. 출력은 두 버전이 비트 단위로 같다.
- **원인 (`profile_mps.py`, Python 3.11 venv torch 2.9.0 `0fabc3ba`·2.8.0 `a1cb3cc0`, LibTorch와 같은 빌드)**: Denoiser 1회(K=1, 5,000점)를 구간별로 나눴다(구간 합 출력은 원래 호출과 차이 0).

| 구간 (6층 합) | torch 2.9.0 | torch 2.8.0 |
|---|---|---|
| 턱별 attention | 136.9 ms | 68.8 ms |
| 전체 attention | 275.3 ms | 139.7 ms |
| norm+qkv / attention 출력 / feed-forward | 28.6 / 14.4 / 49.2 ms | 28.6 / 14.4 / 49.2 ms |
| Denoiser 1회 | 499 ms | 295 ms |
| 단계별: 정규화 / 인코더 / 생성 / 행렬 | 0.006 / 0.20 / 10.47 / 0.001 s | 0.007 / 0.18 / 6.19 / 0.001 s |

  - 저하는 MPS SDPA(`aten::_scaled_dot_product_attention_math_for_mps`) 하나에서만 생긴다. `.pt` 없이 같은 모양의 텐서로 SDPA만 호출해도 2.9.0 45.9 ms, 2.8.0 23.3 ms다(1×8×5000×64 fp32). 2.9.0에서는 이 연산의 CPU 쪽 시간도 3.5 ms에서 73 ms로 늘었다. 따라서 `.pt`를 torch 2.9.0으로 다시 내보내도 빨라지지 않는다(아래에서 확인).
  - MPS SDPA는 attention 행렬을 통째로 만든다(1×8×5000×5000 fp32 1회 764 MB). 추론 뒤 남는 텐서는 두 버전 모두 220 MB이고, 드라이버 할당 차이는 캐시 크기 차이다.
  - 단일 연산에서 fp16은 Linear를 빠르게 하지 않았다(M2 Pro). SDPA fp16은 2.9.0 35.9 ms, 2.8.0 18.4 ms다.
- **속도 후보 (`speed_variants.py`, eager, val 앞 16세트 × full/cut, 같은 시작 자세; Δ는 같은 버전 fp32 기준)**:

| torch | 후보 | 샘플 p50 | full RMSE 중앙값 | cut RMSE 중앙값 | 최대 Δ회전 / Δ이동 | 판정 |
|---|---|---|---|---|---|---|
| 2.8.0 | fp32 기준 | 6.39 s | 1.709 | 1.910 | – | |
| 2.8.0 | attention q·k·v fp16 | 5.94 s | 1.709 | 1.909 | 0.03° / 0.01 mm | 이득 7% |
| 2.8.0 | Denoiser fp16 autocast | 5.90 s | 1.708 | 1.910 | 0.04° / 0.01 mm | 이득 8% |
| 2.8.0 | 20 → 10단계 | 3.56 s | **2.065** | 1.993 | 1.67° / 0.91 mm | 기준 초과, 제외 |
| 2.8.0 | fp16 autocast + 10단계 | 3.18 s | 2.063 | 1.995 | 1.68° / 0.90 mm | 제외 |
| 2.9.0 | fp32 기준 (SDPA) | 10.89 s | 1.709 | 1.910 | – | |
| 2.9.0 | **attention 직접 계산** softmax(QKᵀ/√d)V | **8.83 s** | 1.709 | 1.910 | **0 / 0** | **채택** |
| 2.9.0 | 직접 계산 + q·k·v fp16 | 8.93 s | 1.708 | 1.910 | 0.011° / 0.006 mm | 이득 없음 |
| 2.9.0 | SDPA를 query 1,250개씩 | 10.81 s | 1.709 | 1.910 | 0 / 0 | 메모리만 3.5 GB |
| 2.9.0 | 직접 계산을 query 1,250개씩 | 8.91 s | 1.709 | 1.910 | 0 / 0 | 이득 없음 |

  - 2.8.0 행의 Δ회전 값(0.03~0.04°)은 당시 arccos 식의 float32 수치 바닥이다(fp32 자기 자신과도 0.04°). 이후 2·asin(‖ΔR‖/√8)로 바꿨다. MPS에서 직접 계산은 SDPA와 출력이 비트 단위로 같다(2.9.0 단일 연산·16세트·샘플 모두 차이 0).
- **attention 직접 계산 `.pt` (`export_mac_attn.py`, `garf_mac.EncoderLayerMac`)**: Denoiser 층만 MPS에서 직접 계산하고 CPU·CUDA는 SDPA 그대로다. 인코더 attention은 바꾸지 않았다. torch 2.9.0으로 내보냈다. 연산은 130개로 `aten::softmax.int`, `aten::pow.float`, `aten::ne.str`, `aten::__range_length`, `aten::__derive_index`가 추가됐다(모두 aten).

| `.pt` (torch 2.9.0 내보냄) | SHA-256 | C++ 2.9.0 MPS K=1 p50 / p95 (21회) | MPS 드라이버 | 기존 `.pt` 대비 출력 |
|---|---|---|---|---|
| `garf_ts_mac_t290_sdpa.pt` (방식 그대로) | `bd14200d…` | 10.79 / 11.25 s | 4.0 GB | MPS·CPU max\|ΔT\| 0 |
| `garf_ts_mac_t290_explicit.pt` | `b8900cda…` | **8.77 / 8.77 s** | **2.9 GB** | MPS·CPU max\|ΔT\| 0 |

  - C++ 2.9.0 직접 계산 `.pt`: K=2 MPS 18.12 s(기존 21.20 s), Python 2.9.0 출력과 max|ΔT| 0. K=2 CPU 기대 출력과 max|ΔT| 0. 첫 호출 9.90 s.
- **판정**: E008 기준(100회 연속, MPS ≥ CPU×1.5)을 2.9.0에서 충족한다. 2.9.0 MPS는 2.8.0보다 1.7배 느리며 원인은 MPS SDPA다. attention 직접 계산으로 출력 변화 없이 19% 줄였다(10.79 → 8.77 s). 2.8.0 수준(6.6 s)에는 못 미친다.
- **CUDA 수준과의 거리**: 2.8.0에서도 Denoiser 시간의 약 70%가 attention이다. attention 외 연산(약 100 ms/단계 × 21)만으로 약 2.1 s가 든다. M2 Pro에서 RTX 3060 Ti(1.2~1.6 s)에 가까워지려면 attention 커널 개선(Metal flash attention, 외부 공개 사례 2~3배)에 더해 계산량 감소가 필요하다. 단계 수 축소는 정확도 기준을 넘어 제외했다.
- **한계**: 샘플 1세트(점 2,500+2,500) 기준 시간이다. 정확도 후보 비교는 val 16세트다. `garf_ts_mac_t290_explicit.pt`의 val 428 전체 검증과 Windows·CUDA 회귀는 하지 않았다(CPU·CUDA 경로는 코드상 기존과 같다). Python eager 후보 시험은 연구용이며 배포 `.pt`를 바꾸지 않았다.

### LibTorch 2.15.0 적용 검증 (2026-12-22 10:46~11:03 KST · Verified, 샘플 1세트·val 16세트×full/cut)

- **가설/대조군**: 사용자 제시: 2.15.0에서 MPS가 최적화됐다. / 같은 `.pt`·입력의 LibTorch 2.9.0·2.8.0.
- **조건**: 공식 `libtorch-macos-arm64-2.15.0.zip`(114,005,686 B, SHA-256 `9fb883c4defb251733a068c6776bc9937e5a20543ed9d5d9c88a395c287a6b70`, build-hash `d0f2af8b`)과 PyPI `torch-2.15.0-cp311-cp311-macosx_14_0_arm64.whl`(SHA-256 `e808b63d…`). 실행 파일 `cpp_build_2150/garf_infer_mac`. `libtorch_cpu.dylib`가 `@loader_path/libomp.dylib`를 참조하므로 **2.9.0의 libomp 절대 경로 문제가 없다**(수정 없이 빌드·실행). 기존 `garf_ts_mac.pt`(torch 2.8.0 저장)를 그대로 불러온다. 근거 `GARF/runs/torchscript/macos/t015_e006/e008/v2150/`.
- **결과 (C++)**:

| C++ MPS, `garf_ts_mac.pt` | K=1 첫 호출 | K=1 p50 / p95 (21회) | K=2 p50 | MPS 드라이버 |
|---|---|---|---|---|
| LibTorch 2.9.0 | 12.57 s | 10.79 / 11.25 s | 21.20 s | 4.0 GB |
| LibTorch 2.8.0 | 7.83 s | 6.58 / 6.70 s | – | 3.1 GB |
| **LibTorch 2.15.0** | **5.82 s** | **5.23 / 5.42 s** | **10.28 s** | **1.3 GB** |
| LibTorch 2.15.0 + 직접 계산 `.pt` | 8.90 s | 7.91 / 8.29 s | 16.73 s | 2.9 GB |

  - 2.15.0 MPS는 2.9.0보다 2.1배, 2.8.0보다 1.26배 빠르다. 같은 Mac CPU(2.9.0 21.7 s)보다 약 4배 빠르다. CPU K=2도 41.5 s에서 33.7 s로 줄었다. 실패와 비유한 값은 0이다.
  - 출력: 2.15.0은 연산 구현이 바뀌어 2.8.0·2.9.0과 비트 단위로 같지 않다. MPS K=2는 기대 출력 대비 최대 1.4e-5°·6.6e-6 mm, MPS K=1은 1.7e-5°·3.6e-6 mm, CPU K=2는 2.0e-5°·7.2e-6 mm다. 직교 1.3e-7. 기준(0.2°·0.1 mm)보다 4자릿수 이상 작다.
  - 직접 계산 `.pt`는 2.15.0에서 더 느리다. 2.9.0 저하 회피용이므로 2.15.0에는 쓰지 않는다.
- **원인 (Python torch 2.15.0 `d0f2af8b` 프로파일)**: Denoiser 1회는 239 ms다(2.9.0 499, 2.8.0 295). 턱별/전체 attention은 51.9 / 98.2 ms(2.8.0 68.8 / 139.7)다. SDPA 단일 연산(1×8×5000×64)은 fp32 16.3 ms(2.8.0 23.3, 2.9.0 45.9)이고 드라이버 할당 증가가 0이다. attention 행렬을 통째로 만들지 않는 구현으로 바뀐 것으로 보이며, 메모리 감소(1.3 GB)와 맞는다. fp16 SDPA는 11.7 ms다. 단계별로 정규화 0.4 ms, 인코더 0.12 s, 생성 5.03 s다. Python 출력은 2.8.0과 max|ΔT| 2.4e-6이다.
- **정확도 (val 16세트×full/cut, Python torch 2.15.0)**: full RMSE 중앙값/평균 1.7094/2.3551 mm, cut 1.9103/2.1646 mm다. E005(torch 2.8.0)와 4자리까지 같고, 5 mm 초과 2/0, 뒤집힘 0, NaN 0이다. 직접 계산도 같은 값이다.
- **판정**: LibTorch 2.15.0은 기존 `.pt`를 수정 없이 실행한다. MPS 5.2 s, 메모리 1.3 GB로 2.9.0 대비 가장 큰 개선이고, 정확도 차이는 반올림 수준이다. 배포 버전 변경은 Windows(CUDA·CPU) 재검증이 필요한 총괄·배포 담당 결정 사항이다.
- **한계**: 2.15.0은 val 428 전체·CUDA·Windows를 검증하지 않았다. Python 정확도 비교는 eager 실행(TorchScript와 같은 연산)이다.
- **2.15.0 + attention fp16 (11:03~11:13 KST)**: `EncoderLayerMac(attn_half_mps=True)`로 Denoiser attention의 q·k·v만 MPS에서 fp16으로 바꿨다(CUDA `half_attention`과 같은 정책, SDPA 유지, CPU 경로 불변). torch 2.15.0으로 `garf_ts_mac_t2150_sdpa16.pt`(SHA-256 `7010157b…`, 연산 130개, 모두 aten·prim)를 내보냈다.

| 2.15.0 MPS K=1 | Python p50 | C++ p50 / p95 (21회) | C++ K=2 p50 | MPS 드라이버 |
|---|---|---|---|---|
| `garf_ts_mac.pt` (fp32 attention) | 5.21 s | 5.23 / 5.42 s | 10.28 s | 1.3 GB |
| **`garf_ts_mac_t2150_sdpa16.pt`** | 4.28 s | **4.30 / 4.31 s** | **8.60 s** | 1.6 GB |

  - 정확도(val 16세트 × full/cut, 같은 버전 fp32 대비): Δ회전 중앙값/최대 0.0019/0.0046°(full), 0.0017/0.0036°(cut). Δ이동 최대 0.0026/0.0014 mm. RMSE 중앙값/평균 1.7094/2.3551, 1.9103/2.1646 mm로 4자리까지 같다. 5 mm 초과 2/0, 뒤집힘·NaN 0.
  - C++ K=2 출력은 Python 2.15.0과 max|ΔT| 0, 기존 기대 출력(2.8.0 fp32) 대비 4.5e-3°·2.6e-3 mm다. CPU 출력은 기존 `.pt`와 같다. 첫 호출 5.06 s. 21회 모두 비유한 값이 없다.
- **선택지 요약 (C++ MPS K=1 p50, 기준 2.9.0 10.79 s)**: ① 2.9.0 유지 + 직접 계산 `.pt` 8.77 s(출력 동일). ② 2.15.0 + 기존 `.pt` 5.23 s(반올림 수준 차이). ③ 2.15.0 + attention fp16 `.pt` 4.30 s(최대 0.005°). CUDA RTX 3060 Ti(1.2~1.6 s)와는 ③에서도 약 3배 차이가 남는다. 2.15.0 SDPA는 이미 행렬을 통째로 만들지 않는 구현이라, Metal 커널을 따로 만들어도 얻을 수 있는 몫은 2.9.0 때보다 작다(추정).

### LibTorch 2.14.0 적용 검증 (2026-12-22 11:51~12:06 KST · Verified, 샘플 1세트·val 16세트×full/cut)

- **가설/대조군**: 사용자 알림: 배포 환경(Xcode)이 지원하는 LibTorch 최대 버전은 2.14.0이다. 2.14.0도 2.15.0처럼 MPS attention이 개선됐는지 확인한다. / 대조군은 같은 `.pt`와 입력으로 실행한 LibTorch 2.9.0·2.15.0이다.
- **조건**:
  - 공식 `libtorch-macos-arm64-2.14.0.zip`(SHA-256 `2985d3e27e7c8509e17862a0aac140556f944e22a7a53bea7d753d3acc3236ce`, build-hash `08187d9e`)과 PyPI `torch-2.14.0-cp311-cp311-macosx_14_0_arm64.whl`(SHA-256 `ae530ddd3f3b…`)를 썼다. 공개 패키지를 내려받기만 했고 외부 전송은 없다.
  - libomp는 `@loader_path/libomp.dylib`로 참조돼 수정 없이 실행된다.
  - **빌드 요건**: 2.14.0과 2.15.0 모두 C++20 컴파일러와 최소 macOS 14.0이 필요하다(2.9.0은 C++17, macOS 11.0).
  - 기존 `CMakeLists.txt`가 C++17로 고정돼 있어 2.14.0 빌드가 "C++20 or later compatible compiler is required to use ATen"으로 실패했다. 그래서 LibTorch 2.10 이상이면 C++20을 쓰도록 고쳤다(`GARF_CXX_STANDARD`로 지정 가능). 2.15.0 빌드는 패키지 설정의 `cxx_std_20` 요구 덕분에 이전에도 통과했다.
  - 빌드 환경은 이 Mac의 Xcode 16.2(Apple clang 16.0.0)다. 실행 파일은 `cpp_build_2140/garf_infer_mac`이다.
  - 근거 `GARF/runs/torchscript/macos/t015_e006/e008/v2140/`.
- **결과 (C++ MPS)**:

| C++ MPS | K=1 첫 호출 | K=1 p50 / p95 (21회) | K=2 p50 | MPS 드라이버 |
|---|---|---|---|---|
| LibTorch 2.9.0, `garf_ts_mac.pt` | 12.57 s | 10.79 / 11.25 s | 21.20 s | 4.0 GB |
| LibTorch 2.9.0, 직접 계산 `.pt` | 9.90 s | 8.77 / 8.77 s | 18.12 s | 2.9 GB |
| **LibTorch 2.14.0, `garf_ts_mac.pt`** | 5.92 s | **5.21 / 5.22 s** | 10.38 s | 1.3 GB |
| **LibTorch 2.14.0, `garf_ts_mac_t2140_sdpa16.pt`** | 5.24 s | **4.43 / 4.44 s** | 8.93 s | 1.6 GB |
| LibTorch 2.15.0, `garf_ts_mac.pt` | 5.82 s | 5.23 / 5.42 s | 10.28 s | 1.3 GB |
| LibTorch 2.15.0, `garf_ts_mac_t2150_sdpa16.pt` | 5.06 s | 4.30 / 4.31 s | 8.60 s | 1.6 GB |

  - 2.14.0의 속도와 메모리는 2.15.0과 측정 오차 수준에서 같다. 기존 `.pt` 기준으로 2.9.0보다 2.1배 빠르다. 실패와 비유한 값은 0이다.
  - CPU K=2는 33.0 s다(2.9.0 41.5 s, 2.15.0 33.7 s).
- **출력 (기존 `garf_ts_mac.pt`)**: 기준은 0.2°와 0.1 mm다. 차이는 모두 기준보다 4자릿수 이상 작다. 직교 오차는 1.3e-7 이하다.

| 비교 | 최대 회전 차이 | 최대 이동 차이 |
|---|---|---|
| MPS K=2 vs 기대 출력 | 8.3e-6° | 5.7e-6 mm |
| CPU K=2 vs 기대 출력 | 5.7e-6° | 4.6e-6 mm |
| MPS K=1 vs 2.9.0 | 9.9e-6° | 2.7e-6 mm |
| MPS K=2 vs 2.15.0 | 9.9e-6° | 4.7e-6 mm |

- **attention fp16 `.pt` (torch 2.14.0으로 내보냄)**: `garf_ts_mac_t2140_sdpa16.pt`(SHA-256 `e94b7083c1c3891d…`)는 연산 130개이고 모두 aten·prim이다. 추가 연산은 2.15.0판과 같다.
  - C++ K=2 출력은 Python 2.14.0과 max|ΔT| 0이다.
  - 기존 fp32 기대 출력 대비 차이는 5.1e-3°·2.5e-3 mm다.
  - 2.15.0 fp16판 대비 차이는 1.3e-3°·3.2e-4 mm다(fp16 반올림 차이).
  - CPU 경로는 기존 `.pt`와 비트 단위로 같다.
- **원인 (Python torch 2.14.0 `08187d9e` 프로파일)**:
  - Denoiser 1회는 241 ms다(2.15.0 239 ms, 2.9.0 499 ms).
  - 턱별/전체 attention은 51.8 / 98.1 ms로 2.15.0과 같다.
  - SDPA 단일 연산(1×8×5000×64)은 fp32 16.3 ms, fp16 11.3 ms다. 드라이버 할당 증가는 0이다.
  - 따라서 attention 행렬을 통째로 만들지 않는 MPS SDPA 구현은 2.14.0에 이미 들어가 있다.
  - 단계별로 정규화 0.5 ms, 인코더 0.14 s, 생성 5.07 s다.
- **정확도 (val 16세트×full/cut, Python torch 2.14.0)**:

| 2.14.0 | 생성 p50 | full RMSE 중앙/평균 | cut RMSE 중앙/평균 | Δ회전 중앙/최대 (full, cut) | Δ이동 최대 (full, cut) |
|---|---|---|---|---|---|
| fp32 | 5.21 s | 1.7094 / 2.3551 mm | 1.9103 / 2.1646 mm | – | – |
| attention fp16 | 4.41 s | 1.7095 / 2.3552 mm | 1.9105 / 2.1646 mm | 0.0025/0.0051°, 0.0019/0.0038° | 0.0025, 0.0017 mm |

  - fp32는 torch 2.8.0(E005)·2.15.0과 4자리까지 같다.
  - 두 경우 모두 5 mm 초과 2/0, 뒤집힘 0, NaN 0이다.
- **판정**: LibTorch 2.14.0은 MPS 속도, 메모리와 정확도가 2.15.0과 같다. 배포 상한이 2.14.0이어도 2.15.0에서 얻은 개선을 모두 얻는다.
  - 2.14.0 배포에는 기존 `garf_ts_mac.pt`(5.21 s)를 쓰거나 torch 2.14.0으로 내보낸 `garf_ts_mac_t2140_sdpa16.pt`(4.43 s, 최대 0.005°)를 쓴다.
  - torch 2.15.0으로 저장한 `.pt`를 LibTorch 2.14.0에서 불러오는 것은 확인하지 않았다. 배포 버전 이하의 torch로 내보낸다.
- **한계**: 배포 환경의 Xcode 버전과 최소 macOS 설정은 확인하지 않았다. val 428 전체, Windows(CUDA·CPU) 2.14.0은 검증하지 않았다.
- **선택지 갱신 (C++ MPS K=1 p50, 기준 2.9.0 10.79 s)**:
  - ① 2.9.0 유지 + 직접 계산 `.pt`: 8.77 s, 출력 동일.
  - ②' 2.14.0 + 기존 `.pt`: 5.21 s, 반올림 수준 차이.
  - ③' 2.14.0 + attention fp16 `.pt`: 4.43 s, 최대 0.005°.
  - ②·③(2.15.0)과 차이가 없으므로 배포 상한 안에서는 2.14.0이 적합하다.

### 배포 환경(Xcode 16.2) 적합성 조사 (2026-12-22 14:20~15:10 KST · 정적 분석 + 예제 빌드, 앱 전체 빌드는 하지 않음)

- **배경**: 사용자 요청으로 배포 프로젝트(로컬 `application` 저장소, 읽기만 함)를 참고해 Xcode 16.2에서 LibTorch 2.14.0을 배포할 수 있는지 조사했다.
- **배포 프로젝트 설정(확인 값)**:
  - 빌드 도구(marc, CMake)가 Xcode 프로젝트를 만든다. C++ 표준은 `CMAKE_CXX_STANDARD 20`, 최소 macOS는 `deploy-target 13.4`다.
  - LibTorch는 Medit 패키지(`pytorch-darwin-<버전>`)로 받는다. 같은 패키지에 `libtorchvision.dylib`가 들어 있고 `SNX3_TORCH_VISION`으로 `torchvision/csrc/vision.h`를 include한다(연산자 등록용).
  - 로컬 `application`은 1.0.0.1(torch 2.0.0, SDK 12.3, minos 12.3)이다. kernel `develop`은 2026-12-16 커밋(MAI-445)에서 1.0.0.5(LibTorch 2.9.0)로 올렸다. 로컬에 있는 1.0.0.3(torch 2.8.0)은 SDK 15.2, minos 15.0으로 빌드돼 있다. Medit이 Xcode 16.2로 소스 빌드한 것으로 보인다.
- **Xcode 16.2 + 공식 LibTorch 2.14.0 바이너리**:
  - 예제 `garf_infer_mac`를 배포와 같은 조건으로 빌드했다. 조건은 CMake Xcode 생성기, C++20, 배포 프로젝트의 경고 옵션, 최소 macOS 13.4다. 결과는 BUILD SUCCEEDED이고 경고는 없다(실행 파일 minos 13.4, SDK 15.2).
  - MPS K=2 출력은 앞 절의 2.14.0 결과와 max|ΔT| 0이다(기존 `.pt`는 기대 출력 대비 8.3e-6°).
  - 배포 프로젝트 `pytorch` 타깃의 C++ 소스 25개를 실제 include 경로와 정의로 문법 검사했다(`-fsyntax-only`). 1.0.0.1과 1.0.0.3 헤더는 25/25 통과했다. 2.14.0 헤더는 24/25였고, 실패 1건은 공식 패키지에 없는 `torchvision` 헤더다. torchvision을 빼면 25/25다. API 비호환은 발견되지 않았다.
- **2.14.0을 Xcode 16.2로 소스 빌드할 수 있는지(정적 분석)**: 공개 소스 v2.9.0·v2.14.0·v2.15.0의 CMake와 MPS 코드를 비교했다.
  - Xcode 16.2(SDK 15.2)는 Metal 3.1을 컴파일하지만 Metal 4.0은 지원하지 않는다. 2.14.0은 Metal 4.0 지원 여부를 먼저 확인하고, 지원하지 않으면 Metal 4.0 셰이더(macOS 26.2 이상용) 빌드를 건너뛴다. 이때 Metal 3.1 셰이더만 만든다.
  - SDK 15.2에 없는 macOS 26 API는 `MPSGraphSequoiaOps.h`에서 직접 선언한다. `MetalPerformancePrimitives`는 셰이더에서 `__has_include`로만 쓰고, Objective-C++ 코드는 실행 시점에 OS 버전을 확인한다. AppleClang 버전 하한은 없다(Clang 16 하한은 non-Apple Clang에만 적용).
  - 공식 문서(RELEASE.md)의 MPS 지원 범위는 2.14.0이 macOS 14 이상, 2.15.0이 macOS 15 이상이다.
  - 따라서 소스 빌드에 막히는 요소는 보이지 않는다. 실제 소스 빌드는 하지 않았다(UNKNOWN).
- **배포 시 필요 사항**:
  - ① torchvision: torch 2.14.0과 짝인 torchvision 0.29.x(PyPI 메타데이터 `torch==2.14.0`, `>=2.14.0`) C++ 라이브러리를 함께 빌드해야 한다.
  - ② 최소 macOS: 공식 바이너리는 minos 14.0이고, Medit 소스 빌드 관례는 15.0이다. 앱 `deploy-target 13.4`보다 높으므로, macOS 13 사용자에게 AI 기능을 어떻게 처리할지 정해야 한다. 현재 1.0.0.3도 15.0이라 새 문제는 아니다.
  - ③ 공식 바이너리를 쓰면 `libomp.dylib`(@loader_path)도 앱 `Contents/Frameworks`에 넣고 서명해야 한다. 현재 패키지 규칙(`lib/*.dylib` 내보내기)이면 포함된다.
  - ④ `.pt`는 torch 2.14.0 이하로 내보낸다.
- **판정**: Xcode 16.2 + C++20 + 공식 LibTorch 2.14.0 바이너리 조합은 빌드, 실행, 출력이 모두 확인됐다. Medit 방식의 소스 빌드도 정적 분석상 가능하다. 남은 확인은 실제 소스 빌드(torchvision 0.29 포함)와 그 바이너리의 MPS 속도 재측정이다.
