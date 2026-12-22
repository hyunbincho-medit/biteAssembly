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

### val 428세트 정확도 (2026-12-21 KST · 진행 중)

- **가설/대조군**: MPS·CPU의 val full/cut 지표가 서로, 그리고 T-018 `ts_cuda`(full 1.346 / cut 1.233 mm)와 같은 수준이다. / Mac CPU 사례별 비교, T-018 E006 요약 수치.
- **조건**: `eval_mac.py`(record 없음, `forward`), val 428 × full/cut, K=1, seed 0, OSI + 20단계. 시작 자세는 CPU `manual_seed(0)`이다. T-018 `ts_cuda`는 CUDA 생성기 시작 자세를 썼으므로 T-018과는 요약 수치만 비교한다. 점 자료는 46번 `data/points/v1` val(학습 서버 입력과 같음), 지표는 `bitedata.metrics.evaluate_pair`(후처리 전)다. test 미사용. 근거 `GARF/runs/torchscript/macos/t015_e006/e007_val/`.
