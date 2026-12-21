# GARF TorchScript (.pt) — C++ LibTorch 2.8.0용 (T-018)

T-015-E006 GARF 교합 모델(epoch 259, 원 가중치 `best_raw.ckpt`)을 `torch.jit.script`로 내보낸 단일 `.pt` 파일과, 이를 C++ LibTorch에서 쓰는 방법을 정리한 문서입니다.

원본 GARF는 spconv·flash-attn·torch_scatter·pytorch3d 확장에 의존해서 TorchScript로 바로 바꿀 수 없습니다.
여기서는 **같은 계산을 PyTorch 기본 연산만으로 다시 구현**했고([garf_ts.py](garf_ts.py)), **학습된 가중치는 그대로** 옮겼습니다.
`.pt`에는 aten/prim 연산 122개만 들어 있어서 LibTorch만으로 Windows·Linux, CUDA·CPU에서 불러 쓸 수 있습니다.
검증 기록은 [T-018 RESULTS](../../tasks/T-018/RESULTS.md)에 있습니다.

> 라이선스: GARF upstream(`GARF/upstream`, commit 8c123c5)은 GPL-3.0입니다. `garf_ts.py`는 그 구조와 계산을 옮긴 파생 구현이므로, 이 코드와 `.pt`를 배포할 때는 GPL-3.0 조건을 따로 검토해야 합니다.

## 파일

| 파일 | 내용 | 필요한 환경 |
|---|---|---|
| `garf_ts.py` | TorchScript로 바꿀 수 있는 GARF 구현(PTv3 인코더, 희소 합성곱, Denoiser, SE(3) Euler 적분, mm 변환까지 한 모듈) | torch |
| `weights.py` | 체크포인트 이름 매핑·적재 점검(빠짐·남음·모양), SHA-256, 섞기 순서 기본값 | torch |
| `export_ts.py` | 체크포인트 → `.pt`. 재로드·장치 점검, `opnames.txt`, C++ 시험 입력과 기대 출력(`sample/`) | torch |
| `run_pt.py` | `.pt`를 Python TorchScript로 실행해 C++과 같은 형식으로 저장 | torch, numpy |
| `bench.py` | 지연시간·최대 메모리(답 개수, TF32 켬·끔, 인코더·생성 단계 분리) | torch, numpy |
| `reference.py` | 원본 GARF를 실행해 입력·섞기 순서·시작 자세·인코더 특징·단계별 자세·최종 행렬 저장 | 원본 환경 |
| `compare.py` | 원본 기준과 이식 모델(eager 또는 `.pt`)의 단계별 비교, 원본끼리 반복 편차 | torch (+ 원본 기준 npz) |
| `eval_val.py` | val 정확도: 원본(batch 1·batch 16)과 `.pt`를 같은 입력·지표로 평가. test 사용 금지 | torch(`ts`), 원본 환경(`orig*`) |
| `extract_val_points.py` | 표준 점 자료가 없을 때 원시 스캔에서 val 점 자료 재생성(`bitedata.extract_points` 그대로) | 원본 환경 |
| `make_synth_sample.py` | 환자 자료가 아닌 합성 입력(sample 형식)을 플랫폼과 무관하게 비트 단위로 같게 생성. 장치·플랫폼 간 대조용 | numpy |
| `cpp/garf_infer.cpp`, `cpp/CMakeLists.txt`, `cpp/build_win.bat` | C++ 예제와 Windows 빌드 | LibTorch 2.8.0, MSVC, CMake |

결과물(Git 제외)은 `GARF/runs/torchscript/t015_e006/`에 있습니다. `garf_ts.pt`, `export_report.json`, `opnames.txt`, `sample/`, `e004/`, `e006_val/`, `cpp_out/`, `bench_*.json`이 들어 있습니다.

**최종 모델 파일**

| 항목 | 값 |
|---|---|
| 원본 가중치 | `GARF/runs/saved_model/t015_e006/best_raw.ckpt`, SHA-256 `3c067f6ed6b129b1cc9ff52d5bb26409316a3d90e329cc92584276d907e0066b`, epoch 259 |
| `.pt` | `GARF/runs/torchscript/t015_e006/garf_ts.pt`, 225,219,859 B, SHA-256 `39d289cfb332b109b2f039c6124cb6ac1cfc45724bc706044d7a1990231ced07` |
| 연산 | 122개, 이름공간 aten·prim만 사용(외부 확장 0) |

같은 코드로 다시 내보내도 `.pt` 해시는 바뀝니다(zip 메타데이터 차이). 검증은 모두 위 해시의 파일로 했습니다.

## 만들기와 재현 (Host WSL2, 저장소 최상위)

```bash
P=~/miniconda3/envs/torch_280/bin/python      # torch 2.8.0+cu128
G=~/envs/garf_ref/bin/python                  # 원본 환경(spconv-cu126 2.3.8, flash-attn 2.8.3, pytorch3d 0.7.8, torch-scatter 2.1.2)
C=GARF/runs/saved_model/t015_e006/best_raw.ckpt
O=GARF/runs/torchscript/t015_e006

# E003 변환 (+ sample/, export_report.json, opnames.txt)
$P GARF/torchscript/export_ts.py --ckpt $C --out $O/garf_ts.pt

# E004 원본 기준 저장(val 16세트×full/cut, OSI) → 단계별 비교
$G -W ignore GARF/torchscript/reference.py --ckpt $C --subset val --limit 16 --variants full,cut --osi 1 --seed 0 \
    --out GARF/runs/torchscript/ref/e006_val16_osi_s0_a.npz
$P GARF/torchscript/compare.py --ref GARF/runs/torchscript/ref/e006_val16_osi_s0_a.npz --model $O/garf_ts.pt --device cuda

# E006 val 정확도 (원본 batch 1, 원본 batch 16, 이식)
$G -W ignore GARF/torchscript/eval_val.py --backend orig --ckpt $C --tag orig_b1
$G -W ignore GARF/torchscript/eval_val.py --backend orig_batch --ckpt $C --tag orig_b16
$P GARF/torchscript/eval_val.py --backend ts --pt $O/garf_ts.pt --tag ts_cuda

# E007 속도·메모리
$P GARF/torchscript/bench.py $O/garf_ts.pt $O/sample --device cuda --K 1,5 --tf32 0,1 --out $O/bench_wsl_cuda.json
```

표준 점 자료(`data/points/v1`)가 없으면 `$G GARF/torchscript/extract_val_points.py`로 `GARF/runs/torchscript/points_v1_local/`을 만들 수 있습니다. `eval_val.py`와 `reference.py`는 표준 경로가 없을 때 이 폴더를 씁니다.

## 모델 입출력

`forward(lower_points, lower_normals, upper_points, upper_normals, num_samples=1, num_steps=20, initial=None, one_step_init=True)`

| 인자 | 모양 | 설명 |
|---|---|---|
| `lower_points`, `upper_points` | (n, 3) float32 | 하악·상악 표면 점, **mm**. 학습은 턱마다 2,500점 |
| `lower_normals`, `upper_normals` | (n, 3) float32 | 점마다 단위 법선 |
| `num_samples` | int | 답 개수 K. 인코더는 1회, Denoiser는 K개를 batch로 처리 |
| `num_steps` | int | 본 추론 단계 수. T-015 평가 설정은 20 |
| `initial` | (K, 2, 7) float32 또는 None | 시작 자세 `[이동 3, 사원수 wxyz]`. 부품 0(하악)은 모델이 항등으로 덮어씁니다. None이면 원본과 같은 순서로 `torch.randn`을 씁니다(답마다 randn(2,7), randn(2,4)). |
| `one_step_init` | bool | OSI. True면 1단계 추론 결과에서 다시 `num_steps`단계를 돕니다(T-015 평가 설정) |
| **반환** | (K, 4, 4) float64 | **상악 좌표(mm) → 하악 좌표(mm)** 강체 변환. 상악 점 p에 대해 `R·p + t`가 교합 위치 |

모델 안에서 다음을 처리합니다. 단위 변환(mm ÷ 50), 턱마다 중심 빼기와 최대 절댓값으로 크기 맞추기, 출력 복원 `T = [R, t·50 + C_lower − R·C_upper]`.
단계별 확인용으로 `normalize`, `encode`, `initial_poses`, `sample`, `to_matrix` 메서드도 내보냈습니다(`bench.py`, `compare.py` 참고).

## 원본과 다르게 한 점

| 항목 | 원본 | 이식 | 영향 |
|---|---|---|---|
| 희소 합성곱 | spconv SubMConv3d(해시 경쟁) | 반쪽 커널 + 거울 쌍 규칙을 기본 연산으로 재현. 같은 칸 대표 점은 행 번호 최소 점 | 같은 칸에 점이 여럿일 때만 원본 fp16·해시 순서 수준의 차이 |
| 거울 쌍 합산 | atomic 덧셈 | 칸별 합 + 수집(결정적). `index_add_` 1차 구현은 CUDA 반복 편차 0.001~0.003°를 냈음 | 반복 실행 결과가 비트 단위로 같음 |
| 정밀도 | fp16 autocast | fp32 계산, attention만 CUDA fp16 SDPA | 차이는 원본끼리 반복 편차 수준 |
| attention | flash-attn varlen | SDPA, patch 1024 끝 채우기 규칙은 원본 그대로 | – |
| 섞기 순서 | 매 호출 `torch.randperm(4)` 4회 | seed 0 기본 순서를 `perms` 버퍼에 고정 `[[0,1,3,2],[0,2,3,1],[3,2,0,1],[3,0,2,1]]` | 원본 seed 0 실행과 같음 |
| 답 여러 개 | 답마다 인코더 재실행 | 인코더 1회 + Denoiser batch | K>1일 때 빠름 |
| 처리 단위 | batch 16(voxel 격자 기준 = 배치 최솟값) | 한 쌍씩 | 원본 batch 1과 같은 조건. batch 16과는 원본 자체가 다름(아래 표) |
| TensorExpr 융합 | – | 끔(C++ `setTensorExprFuserEnabled(false)`, Python `torch._C._jit_set_texpr_fuser_enabled(False)`) | 켜면 CUDA 두 번째 호출부터 약 0.003° 달라짐. 끄면 속도 약 8% 손해 |

## 검증 결과 (RTX 3060 Ti, E006 가중치)

| 확인 | 결과 |
|---|---|
| 가중치 적재 | 554개(값 56,232,912개) 모두 옮김. 빠짐·남음·모양 불일치 0. 미사용 9개는 추론에서 쓰지 않는 분할 head |
| eager·script·재로드 | max\|ΔT\| 0 (CUDA·CPU) |
| 반복 실행 | CUDA·CPU 모두 비트 단위로 같음 |
| CPU vs CUDA(같은 시작 자세) | 0.0029° / 0.0015 mm |
| 원본 대조(val 16세트×full/cut, seed 0·1·2) | 회전 중앙값 0.050~0.053°, 이동 0.021~0.029 mm. 원본을 두 번 돌린 차이 0.062° / 0.024 mm |
| 원본 분기 사례 | seed 2 `set_0099` full: 이식 4.12°. 원본 3회끼리도 2.3~6.4° 차이 |
| C++ vs Python TorchScript(Windows, 같은 장치·시작 자세) | CUDA·CPU 모두 max\|ΔT\| 0.0 |
| WSL Python vs Windows C++ | CUDA 0.00096° / 0.00027 mm, CPU 0.00002° / 0.000005 mm |
| 출력 행렬 | det 1, 직교 오차 ≤ 1.1e-15, NaN/Inf 0 |

### val 428세트 지표 (답 1개, seed 0, OSI + 20단계, 후처리 전)

| | 이식 `.pt` | 원본 batch 1 | 원본 batch 16 | T-015 기록 |
|---|---|---|---|---|
| full RMSE 중앙값 / p95 | 1.346 / 4.78 mm | 1.347 / 4.75 mm | 1.356 / 4.73 mm | 1.347 mm |
| full >5 mm / 뒤집힘 | 20 / 0 | 20 / 0 | 18 / 0 | 18 |
| cut RMSE 중앙값 / p95 | 1.233 / 4.28 mm | 1.238 / 4.29 mm | 1.210 / 4.23 mm | 1.216 mm |
| cut >5 mm / 뒤집힘 | 10 / 0 | 11 / 0 | 13 / 0 | – |

세트별로 보면 이식 모델과 원본 batch 1의 RMSE 차이는 중앙값 0.012 mm, p95 0.06 mm입니다. 0.5 mm 이상 나빠진 세트와 새로 생긴 5 mm 초과는 0건입니다.
원본을 batch 16으로 바꾸기만 해도 세트별 차이 중앙값이 0.10~0.13 mm 생깁니다.

## 속도와 메모리

측정 조건: 하악 2,500점 + 상악 2,500점, OSI + 20단계(Denoiser 21회 호출), 융합 끔, 다른 GPU 작업 없음. 장비는 Host(RTX 3060 Ti 8 GB, i9-11900K)이고 2026-12-21 13:45~14:05 KST에 측정했습니다. 예열 뒤 반복 실행의 중앙값입니다.

| 실행 | 장치 | 답 K | TF32 | 반복 호출 | 첫 호출 | 인코더 / 생성 | 최대 메모리(PyTorch 할당) |
|---|---|---|---|---|---|---|---|
| WSL Python TorchScript | CUDA | 1 | 끔 | 1.56 s | – | 0.05 / 1.53 s | 395 MB |
| WSL Python TorchScript | CUDA | 1 | 켬 | 1.20 s | – | 0.06 / 1.18 s | 395 MB |
| WSL Python TorchScript | CUDA | 5 | 끔 | 6.53 s | – | 0.04 / 6.52 s | 1,059 MB |
| WSL Python TorchScript | CUDA | 5 | 켬 | 5.02 s | – | 0.04 / 5.01 s | 1,059 MB |
| Windows C++ `garf_infer.exe` | CUDA | 1 | 끔 | 1.65 s | 9.8 s | – | – |
| Windows C++ `garf_infer.exe` | CUDA | 5 | 끔 | 6.92 s | 8.3 s | – | – |
| WSL Python TorchScript | CPU 8스레드 | 1 | – | 33.1 s | – | 0.33 / 33 s | – |
| Windows C++ `garf_infer.exe` | CPU | 2 | – | 68 s (참고: E006 평가와 동시 실행) | – | – | – |

- 모델 로드는 0.3~1.2 s 걸립니다. 첫 호출은 TorchScript 프로파일링 때문에 8~10 s 걸리고, 두 번째 호출부터 안정됩니다.
- 시간은 거의 모두 생성 단계(Denoiser 21회)에 듭니다. 한 단계가 약 73 ms(K=1)입니다. 답 개수에 거의 비례해서 늘어납니다(K=5는 K=1의 약 4.2배).
- TF32를 켜면 CUDA가 약 23% 빨라집니다. TF32 끔과의 차이는 회전 0.005~0.008°, 이동 0.001~0.003 mm입니다. 검증(E004~E006)은 모두 TF32 끔 기준이라, 켜려면 C++에서 `at::globalContext().setAllowTF32CuBLAS(true)`를 설정하고 결과를 다시 확인하세요.
- 메모리는 `torch.cuda.max_memory_allocated` 기준입니다. CUDA 컨텍스트와 캐시를 포함한 실제 GPU 사용량은 이보다 큽니다.
- 근거: `GARF/runs/torchscript/t015_e006/bench_wsl_cuda.json`, `bench_wsl_cpu.json`, `bench_win_cpp_cuda.txt`.

## 합성 입력으로 장치·플랫폼 대조

실제 스캔에서 뽑은 `sample/`은 환자 유래 자료라 Git으로 공유하지 않습니다. 다른 장비(macOS 등)와 결과를 맞춰 볼 때는 `make_synth_sample.py`로 같은 합성 입력을 각자 만듭니다.
입력은 턱 크기의 U자 아치 띠 위 둔덕 표면이고, 상악은 임의 강체 변환으로 옮겨 놓은 상태입니다. 교합 정확도 평가용이 아닙니다.
사칙연산·sqrt와 균등 난수만 쓰므로 numpy만 있으면 어느 플랫폼에서나 같은 파일이 나옵니다(WSL Linux, Windows에서 확인).

```bash
python GARF/torchscript/make_synth_sample.py                       # → GARF/runs/torchscript/synth_sample/ (Git 제외)
# 출력 끝의 sha256_all이 아래 값과 같아야 같은 입력입니다(version 1, seed 0, n 2500, K 2)
#   58fce133f8d79ca28ba01c2983b28d558544e735a152ea8196301c200066c6a2
python GARF/torchscript/run_pt.py <garf_ts.pt> GARF/runs/torchscript/synth_sample cpu <out.txt> 1 1 2   # 같은 시작 자세(initial.f32), K=2
```

T-018 `garf_ts.pt`(`39d289cf…`)의 기준 출력과 장치·플랫폼 간 차이는 [T-018 RESULTS](../../tasks/T-018/RESULTS.md)의 "합성 입력 대조"에 있습니다.

## Windows C++에서 쓰기

### 빌드

LibTorch 2.8.0(+cu128)이 필요합니다. 공식 `libtorch-win-shared-with-deps-2.8.0+cu128` 압축을 푼 폴더를 써도 되고, torch 2.8.0+cu128 wheel의 `site-packages\torch` 폴더를 써도 됩니다(검증에는 wheel을 썼습니다). 그 밖에 VS2022(MSVC 14.39), CMake ≥ 3.18, CUDA 12.8 런타임이 필요합니다.

```bat
GARF\torchscript\cpp\build_win.bat <LibTorch 폴더> [빌드 폴더]
rem → <빌드 폴더>\Release\garf_infer.exe (LibTorch DLL이 옆에 복사됨)
```

MSVC에서 `torch_cuda.dll`이 링크에서 빠지면 CUDA가 안 보입니다. `CMakeLists.txt`는 이를 막으려고 `/INCLUDE:?warp_size@cuda@at@@YAHXZ`를 넣습니다(`GARF_FORCE_TORCH_CUDA`, 기본 ON).

### 실행

```bat
garf_infer.exe <garf_ts.pt> <sample_dir> [cuda|cpu] [K=1] [steps=20] [initial=1] [repeat=3] [fuser=0] [osi=1] [out.txt]
```

`sample_dir`의 파일 형식은 float32 little-endian입니다. `lower_points.f32`, `lower_normals.f32`, `upper_points.f32`, `upper_normals.f32`가 각각 (n,3)이고, 선택으로 `initial.f32`(K,2,7)과 `expected_T_mm_{cuda|cpu}.txt`를 둘 수 있습니다. 기대 출력 파일이 있으면 차이를 출력합니다.

### 코드에서 쓰기

```cpp
#include <torch/script.h>
#include <torch/csrc/jit/passes/tensorexpr_fuser.h>

torch::jit::setTensorExprFuserEnabled(false);          // Python 검증과 같은 수치
c10::InferenceMode guard;
auto model = torch::jit::load("garf_ts.pt", torch::kCUDA);
model.eval();
// lp, ln, up, un: (n,3) float32, mm, 같은 장치
std::vector<torch::jit::IValue> args{lp, ln, up, un, /*K*/ 1, /*steps*/ 20, /*initial*/ torch::jit::IValue(), /*osi*/ true};
torch::Tensor T = model.forward(args).toTensor().cpu();    // (K,4,4) float64, 상악 mm → 하악 mm
```

시작 자세를 넘기지 않으면 모델 안에서 `torch.randn`을 씁니다. `torch::manual_seed(0)`으로 고정하면 같은 장치의 Python `torch.manual_seed(0)`과 같은 잡음이 나옵니다.

## 알아 둘 점

- **첫 호출이 느립니다.** TorchScript 프로파일링 실행 때문입니다. 프로그램 시작 때 한 번 예열 호출을 해 두는 것을 권합니다.
- **입력 점 개수**: 학습은 턱마다 2,500점입니다. 다른 개수도 돌지만 정확도는 검증하지 않았습니다.
- **분기 사례**: 일부 입력에서는 원본도 잡음·실행 조건에 따라 답이 크게 갈라집니다. 이런 입력에서는 답 여러 개(K>1)를 뽑아 고르는 방법을 고려할 수 있습니다(이 업무에서는 평가하지 않았습니다).
- **원본과 같은 섞기 순서**는 seed 0 기본값뿐입니다. `encode(..., perms)`로 다른 순서를 줄 수 있지만 mm 입력 `forward`는 기본값만 씁니다.
- 후처리(T-015 w07_a15_lp)는 `.pt`에 들어 있지 않습니다.
