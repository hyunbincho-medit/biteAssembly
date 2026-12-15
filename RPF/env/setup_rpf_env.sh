#!/bin/bash
# RPF(Rectified Point Flow) 학습용 conda 환경 `rpf` 만들기 (46번 서버에서 2026-12-15에 성공한 순서)
#
# 사용: bash RPF/env/setup_rpf_env.sh [환경 경로]      기본 /data1/hbcho/envs/rpf
# 정확한 버전: 같은 폴더의 pip_freeze.txt, conda_list.txt
#
# 기준: upstream의 install.sh와 pyproject.toml (torch 2.5.1 + CUDA 12.4).
# BiTr의 bitr 환경(torch 2.4 + dgl)과는 torch 버전이 달라 따로 만듭니다.
set -ex

P=${1:-/data1/hbcho/envs/rpf}
C=${CONDA:-~/miniconda3/bin/conda}
# 캐시와 임시 폴더를 /data1로 돌림 (홈 디스크 절약)
W=${WORK:-/data1/hbcho/tmp}
export CONDA_PKGS_DIRS=$W/conda_pkgs PIP_CACHE_DIR=$W/pip_cache TMPDIR=$W
mkdir -p "$W"

# 1) Python 3.10 (flash-attn, pytorch3d wheel이 cp310용)
[ -x "$P/bin/python" ] || $C create -y -p "$P" -c conda-forge --override-channels python=3.10
PIP="$P/bin/pip"

# 2) torch 2.5.1 + CUDA 12.4, xformers
$PIP install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
$PIP install xformers==0.0.29 --index-url https://download.pytorch.org/whl/cu124

# 3) PyG 확장 (Point Transformer V3용)
$PIP install ninja
$PIP install torch-scatter torch-sparse torch-cluster torch-spline-conv -f https://data.pyg.org/whl/torch-2.5.1+cu124.html

# 4) 미리 빌드된 wheel: pytorch3d 0.7.8, flash-attn 2.7.4, spconv
$PIP install https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py310_cu121_pyt251/pytorch3d-0.7.8-cp310-cp310-linux_x86_64.whl
$PIP install "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.5cxx11abiFALSE-cp310-cp310-linux_x86_64.whl"
$PIP install spconv-cu120==2.3.6

# 5) 나머지 (upstream requirements_other.txt와 같은 버전)
#    단, huggingface-hub==0.26.2 고정은 뺍니다. diffusers 0.33.0이 >=0.27을 요구해서 한 번에 설치하면 충돌합니다.
#    (upstream install.sh는 나중에 --ignore-installed로 0.26.2를 덮어써서 이 충돌을 넘깁니다.)
$PIP install diffusers==0.33.0 lightning==2.5.2 torchmetrics==1.6.3 \
    trimesh==4.6.4 addict==2.4.0 scipy==1.15.2 h5py==3.13.0 tqdm==4.67.1 hydra-core==1.3.2 \
    wandb==0.20.1 mitsuba==3.6.4 matplotlib==3.10.3 rich==14.0.0 huggingface-hub

# 6) 우리 쪽 코드(bitedata, 기록)용
$PIP install tensorboard pandas

# 7) 확인 (GPU에서 flash-attn, spconv, pytorch3d가 실제로 도는지)
"$P/bin/python" -W ignore - <<'EOF2'
import torch, torch_scatter, spconv.pytorch, pytorch3d, flash_attn, lightning, hydra, h5py
from pytorch3d.ops import knn_points
assert torch.cuda.is_available()
x = torch.randn(1, 64, 3, device='cuda')
knn_points(x, x, K=4)
from flash_attn import flash_attn_func
q = torch.randn(1, 128, 4, 64, device='cuda', dtype=torch.float16)
flash_attn_func(q, q, q)
print('OK torch', torch.__version__, '| cuda', torch.version.cuda, '|', torch.cuda.get_device_name(0),
      '| flash_attn', flash_attn.__version__, '| pytorch3d', pytorch3d.__version__)
EOF2

# 8) 버전 기록
$PIP freeze > "$(dirname "$0")/pip_freeze.txt"
$C list -p "$P" > "$(dirname "$0")/conda_list.txt"
