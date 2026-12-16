#!/bin/bash
# GARF 학습용 conda 환경 `garf` 만들기 (47번 서버, RTX 3090, 드라이버 575 / CUDA 12.9)
#
# 사용: bash GARF/env/setup_garf_env.sh [환경 경로]      기본 /data1/hbcho/envs/garf
# 정확한 버전: 같은 폴더의 pip_freeze.txt, conda_list.txt
#
# 기준: upstream pyproject.toml과 uv.lock (commit 8c123c5). Python 3.12, torch 2.8.0 + CUDA 12.8.
# upstream은 uv를 권하지만 pyproject가 레포에 없는 third_party/craftsman을 가리켜서 uv sync가 되지 않습니다.
# 그래서 uv.lock의 버전을 그대로 pip로 설치합니다.
# 빼는 것: wandb(치과 데이터라 외부 기록 서비스를 쓰지 않음), mitsuba(렌더링 전용).
set -ex

P=${1:-/data1/hbcho/envs/garf}
C=${CONDA:-~/miniconda3/bin/conda}
# 캐시와 임시 폴더를 /data1로 돌림 (47번 홈 디스크 여유가 적음)
W=${WORK:-/data1/hbcho/tmp}
export CONDA_PKGS_DIRS=$W/conda_pkgs PIP_CACHE_DIR=$W/pip_cache TMPDIR=$W
mkdir -p "$W"

# 1) Python 3.12 (flash-attn, pytorch3d wheel이 cp312용)
[ -x "$P/bin/python" ] || $C create -y -p "$P" -c conda-forge --override-channels python=3.12
PIP="$P/bin/pip"

# 2) torch 2.8.0 + CUDA 12.8
$PIP install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128

# 3) PyG 확장 (PTv3, denoiser가 씀)
$PIP install torch-scatter==2.1.2+pt28cu128 torch-cluster==1.6.3+pt28cu128 -f https://data.pyg.org/whl/torch-2.8.0+cu128.html

# 4) 미리 빌드된 wheel: flash-attn 2.8.3, pytorch3d 0.7.8 (upstream pyproject의 주소 그대로)
$PIP install "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
$PIP install "https://github.com/MiroPsota/torch_packages_builder/releases/download/pytorch3d-0.7.8%2B5043d15/pytorch3d-0.7.8+5043d15pt2.8.0cu128-cp312-cp312-linux_x86_64.whl"

# 5) 나머지 (uv.lock과 같은 버전)
$PIP install spconv-cu126==2.3.8 accelerate==1.12.0 addict==2.4.0 diffusers==0.36.0 h5py==3.15.1 \
    hydra-core==1.3.2 omegaconf==2.3.0 lightning==2.6.0 torchmetrics==1.8.2 matplotlib==3.10.8 peft==0.18.0 \
    rich==13.9.4 scipy==1.16.3 timm==1.0.22 transformers==4.57.3 trimesh==4.10.1 typeguard==4.4.4 \
    huggingface-hub==0.36.0 einops==0.8.1

# 6) 우리 쪽 코드(bitedata, 기록, 공개 가중치 받기)용
$PIP install tensorboard pandas lz4 gdown

# 7) 확인 (GPU에서 flash-attn, spconv, pytorch3d, torch_scatter가 실제로 도는지)
"$P/bin/python" -W ignore - <<'EOF2'
import torch, torch_scatter, spconv.pytorch, pytorch3d, flash_attn, lightning, hydra, peft, diffusers
from pytorch3d.ops import knn_points
assert torch.cuda.is_available()
x = torch.randn(1, 64, 3, device='cuda')
knn_points(x, x, K=4)
from flash_attn import flash_attn_func
q = torch.randn(1, 128, 4, 64, device='cuda', dtype=torch.float16)
flash_attn_func(q, q, q)
torch_scatter.segment_csr(torch.randn(10, 4, device='cuda'), torch.tensor([0, 4, 10], device='cuda'), reduce='mean')
print('OK torch', torch.__version__, '| cuda', torch.version.cuda, '|', torch.cuda.get_device_name(0),
      '| flash_attn', flash_attn.__version__, '| pytorch3d', pytorch3d.__version__)
EOF2

# 8) 버전 기록
$PIP freeze > "$(dirname "$0")/pip_freeze.txt"
$C list -p "$P" > "$(dirname "$0")/conda_list.txt"
