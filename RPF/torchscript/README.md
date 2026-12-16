# RPF TorchScript (.pt) — Windows C++ libtorch용

학습된 RPF 교합 모델을 `torch.jit.script`로 내보낸 `.pt` 파일과, 그것을 C++ libtorch에서 쓰는 방법입니다.

원본 RPF 코드는 spconv, flash-attn, torch_scatter 같은 확장 라이브러리에 의존합니다. 그래서 TorchScript로 바로 바꿀 수 없습니다.
여기서는 **같은 계산을 PyTorch 기본 연산만으로 다시 구현**하고([rpf_ts.py](rpf_ts.py)), **학습된 가중치를 그대로** 옮겼습니다.
`.pt` 안에는 PyTorch 기본 연산만 있으므로, libtorch만 있으면 Windows·Linux, GPU·CPU 어디서나 불러 쓸 수 있습니다.

## 파일

| 파일 | 내용 |
|---|---|
| `rpf_ts.py` | TorchScript로 바꿀 수 있는 RPF 구현 (PTv3 인코더, DiT, 50단계 흐름 적분, Procrustes까지 한 모듈) |
| `export_ts.py` | 체크포인트 → `.pt`. 원본과 부분별·전체 비교, 저장·다시 불러오기·CPU 실행 확인, C++ 시험 입력 생성 |
| `eval_ts.py` | `.pt`만으로 고정 자세 test/val 평가 (원본 `eval_bite.py`와 같은 입력·지표) |
| `cpp/rpf_infer.cpp`, `cpp/CMakeLists.txt` | C++ 예제 |

결과물(git 제외)은 `RPF/runs/torchscript/`에 있습니다: `rpf_bite.pt`(341 MB), `export_report.json`, `compare_real.csv`, `sample/`(C++ 시험 입력과 기대 출력).

## 만들기 (46번, rpf 환경)

```bash
cd /data1/hbcho/biteAssembly
/data1/hbcho/envs/rpf/bin/python RPF/torchscript/export_ts.py --ckpt best            # → RPF/runs/torchscript/rpf_bite.pt
/data1/hbcho/envs/rpf/bin/python RPF/torchscript/eval_ts.py --subset test            # .pt로 test 평가
```

## 모델 입출력

`forward(lower_points, lower_normals, upper_points, upper_normals, num_samples=1, num_steps=50, noise=None)`

| 인자 | 모양 | 설명 |
|---|---|---|
| `lower_points`, `upper_points` | (n, 3) float32 | 하악·상악 표면 점, **mm**. 학습은 턱마다 2,500점 (메쉬 표면에서 고르게 뽑은 점) |
| `lower_normals`, `upper_normals` | (n, 3) float32 | 점마다 단위 법선 |
| `num_samples` | int | 답 개수 K. 생성 모델이라 잡음마다 답이 조금씩 다름 |
| `num_steps` | int | 흐름 적분 단계. 학습 설정 50 |
| `noise` | (K, n_l+n_u, 3) 또는 None | 시작 잡음. None이면 내부에서 `torch.randn` (C++에서 `torch::manual_seed`로 고정 가능) |
| **반환** | (K, 4, 4) float64 | **상악 좌표(mm) → 하악 좌표(mm)** 강체 변환. 상악 점 p에 대해 `R·p + t`가 교합 위치 |

입력 자세는 자유입니다. 학습할 때 두 턱 모두 모든 방향 무작위 회전을 넣었고, 턱마다 중심을 빼고 크기를 맞추는 일은 모델 안에서 합니다.

## 원본과 같은지 확인한 결과 (46번, RTX 4090)

| 확인 | 결과 |
|---|---|
| 가중치 | 662개 모두 옮김 (빠짐·남음 없음) |
| 직렬화 부호(z-order, Hilbert) | 원본과 완전히 같음 |
| 인코더, 점이 겹치지 않는 입력 | 상대차 0.2% (원본 fp16 반올림 수준) |
| DiT 한 단계 | 상대차 0.03% |
| 전체 추론, 점 겹침 없는 입력, 같은 잡음 | 회전차 0.000°, 이동차 0.003 mm |
| 전체 추론, 실제 입력, 같은 잡음 (20세트) | 원본과 회전차 중앙값 0.14°, 최대 0.33°, 이동차 0.06 / 0.21 mm (원본을 두 번 돌린 차이 0.05°, 최대 0.31°) |
| 저장한 `.pt`를 다시 불러옴 | eager와 같음 (3e-6°) |
| C++ (Linux g++, libtorch 2.5.1) | 같은 잡음에서 Python과 소수 넷째 자리까지 같음 |
| test 428세트 (아래 표) | 원본과 비슷 (cut의 `회전<10°`만 조금 낮음) |

### test 세트 지표 (답 1개, 고정 자세)

| | 회전 오차 중앙값 | RMSE 중앙값 | RMSE<2mm | RMSE<5mm | 회전<10° | 회전>90° (뒤집힘) |
|---|---|---|---|---|---|---|
| full, `.pt` seed 0 | 8.08° | 4.11 mm | 12.9% | 61.7% | 59.8% | 18.9% |
| full, 원본 RPF | 8.42° | 4.23 mm | 14.3% | 59.3% | 57.5% | 18.5% |
| cut, `.pt` seed 0 | 7.57° | 3.65 mm | 16.1% | 66.1% | 62.1% | 18.5% |
| cut, `.pt` seed 1 | 7.36° | 3.61 mm | 14.7% | 67.8% | 61.4% | 16.4% |
| cut, `.pt` seed 2 | 7.32° | 3.66 mm | 16.1% | 66.6% | 64.3% | 17.1% |
| cut, 원본 RPF | 7.21° | 3.53 mm | 15.4% | 69.9% | 68.2% | 15.7% |

원본 RPF 줄은 답 5개 중 첫 번째 답입니다. full은 원본과 같거나 조금 낫고,
cut은 `회전<10°`가 원본보다 4~7%p 낮습니다. 같은 잡음으로 비교하면 세트마다 차이가 0.6° 이하라서,
이 차이는 대부분 잡음(seed)에 따른 흔들림으로 봅니다(seed 0~2 사이에서도 ±1.5~3%p 흔들림). 다만 원본보다 조금 낮을 가능성은 남아 있습니다.

## 원본과 다르게 한 점

1. **spconv `SubMConv3d` → 직접 구현.** 점이 있는 칸마다 3×3×3(입력부는 5×5×5) 이웃 칸을 정렬·검색으로 찾고 가중치와 곱합니다.
   같은 칸에 점이 하나씩이면 spconv와 값이 같습니다(1e-5).
   같은 칸(0.02 크기 voxel)에 점이 여럿이면 spconv는 이웃으로 그중 하나만 쓰는데, 어느 점인지 GPU 해시 경쟁으로 정해져 **실행마다 바뀝니다**
   (원본 RPF도 같은 입력에 매번 조금씩 다른 답을 내는 이유 중 하나). 실제 입력에서 점의 약 31%가 이런 칸에 있습니다.
   여기서는 행 번호가 가장 작은 점으로 고정했습니다. 실제 입력에서 spconv가 가장 자주(약 58%) 고르는 쪽입니다.
2. **flash-attn → `scaled_dot_product_attention`.** GPU에서는 원본처럼 fp16으로 계산합니다(`half_attention=True`). CPU에서는 fp32.
3. **직렬화 순서 섞기 끔.** 원본 PTv3는 블록마다 4가지 점 순서(z, z-trans, hilbert, hilbert-trans)를 무작위로 섞어 씁니다.
   여기서는 z, z-trans, hilbert, hilbert-trans 순서로 고정했습니다(학습 때 나올 수 있는 경우 중 하나).
4. **원본 PTv3 동작 하나를 그대로 따름.** decoder 각 단계의 첫 블록에서 위치 conv(CPE)는 위 레벨 특징을 더하기 전 skip 경로 특징만 받습니다.
   원본 코드가 특징을 더한 뒤 spconv 텐서를 갱신하지 않아서인데, 학습된 가중치가 이 동작에 맞춰져 있어 그대로 구현했습니다.
5. **float32 계산.** 원본은 fp16 autocast입니다. attention만 fp16(GPU)이고, 나머지는 fp32라 원본보다 느립니다(아래).
6. 한 번에 교합 한 쌍만 받습니다. 답 여러 개(`num_samples`)는 DiT에서 한 batch로 같이 계산합니다.

## 속도와 메모리 (RTX 4090, 하악 2,500 + 상악 2,500점, 50단계)

| 실행 | 답 1개 (K=1) | 답 5개 (K=5) | 메모리 |
|---|---|---|---|
| 원본 RPF (Python, fp16 autocast, 참고) | 0.43 초 | 2.04 초 | GPU 약 0.9 GB |
| `.pt`, Python | 0.79 초 | – | GPU 최대 527 MB |
| `.pt`, C++ (TF32 끔, 기본) | 0.67 초 | 3.01 초 | |
| `.pt`, C++ (TF32 켬, `tf32=1`) | 0.53 초 | 2.23 초 | |
| `.pt`, CPU (i9-13900, 24스레드, Python·C++) | 48~49 초 | – | |

C++ 값은 미리 2번 돌린 뒤의 안정 시간입니다. 처음 1~2번은 TorchScript 최적화 때문에 1.4~2.8초 걸립니다.
TF32를 켜면 같은 잡음에서 결과가 이동 약 0.005 mm, 회전 행렬 원소 약 1e-4만큼 달라집니다(모델 오차보다 훨씬 작음).

## Windows C++에서 쓰기

1. **libtorch 받기.** `.pt`를 만든 PyTorch 2.5.1과 같은 버전을 권장합니다.
   GPU용은 CUDA 12.4 빌드(`libtorch-win-shared-with-deps-2.5.1+cu124.zip`), CPU만이면 CPU 빌드입니다.
   새 버전 libtorch도 보통 읽지만, 버전을 바꾸면 아래 4번으로 결과를 확인하세요.
2. **빌드** (`cpp/` 폴더, Visual Studio 2019/2022 x64):
   ```bat
   cmake -S . -B build -A x64 -DCMAKE_PREFIX_PATH=C:/libtorch
   cmake --build build --config Release
   ```
   CPU용 libtorch면 `-DRPF_FORCE_TORCH_CUDA=OFF`를 붙이세요.
   (GPU용에서 이 옵션이 있어야 `torch_cuda.dll`이 링크에서 빠지지 않아 CUDA를 찾습니다.)
3. **실행**:
   ```bat
   build\Release\rpf_infer.exe rpf_bite.pt sample cuda 1 50 1
   ```
   인자: `<pt> <입력 폴더> [cuda|cpu] [답 개수] [단계 수] [noise.f32 사용 0|1] [반복 횟수] [tf32 0|1]`.
4. **확인**: `sample/`에는 Python에서 만든 입력과 `expected_T_mm.txt`(같은 잡음일 때의 기대 출력)가 있습니다.
   `noise=1`로 실행한 결과가 기대 출력과 소수 셋째 자리까지 같으면 정상입니다.
5. **자기 코드에 넣을 때**: `torch::jit::load(path, device)`로 한 번 불러 두고,
   `module.forward({lower_pts, lower_nrm, upper_pts, upper_nrm, K, 50, torch::jit::IValue()})`를 부릅니다.
   `c10::InferenceMode`를 켜고, 처음 2번은 TorchScript 최적화 때문에 느리니 프로그램 시작할 때 한두 번 미리 돌려 두세요.
   입력 파일 형식(`*.f32`)은 예제용입니다. 실제로는 메쉬에서 뽑은 점·법선을 `torch::from_blob` 등으로 바로 넘기면 됩니다.

## 알아 둘 점

- 점 겹침 처리(위 1번) 때문에 원본 RPF와 비트 단위로 같지는 않습니다. 다만 같은 잡음에서 원본과의 차이(0.1° 수준)는 원본 자체의 실행마다 차이와 같은 크기이고,
  모델 오차(회전 중앙값 약 8°)보다 훨씬 작습니다.
- 생성 모델이라 잡음(seed)에 따라 답이 달라지고, 일부 세트는 상악이 위아래로 뒤집힌 답이 나옵니다(test 약 18%).
  `num_samples`로 답을 여러 개 받아 고르는 방법은 별도로 정해야 합니다.
- CPU 실행은 50단계에 약 48초(46번 서버 CPU)라 실시간 용도로는 GPU가 필요합니다.
