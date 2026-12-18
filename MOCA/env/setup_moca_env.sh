#!/bin/bash
# MOCA(+ RPF PTv3 인코더) 학습용 conda 환경 `moca` 만들기 (T-014, 47번 서버)
#
# 사용: bash MOCA/env/setup_moca_env.sh [환경 경로]      기본 /data1/hbcho/envs/moca
#
# 기준: MOCA upstream install.sh·requirements.txt와 RPF/env/setup_rpf_env.sh (46번에서 성공한 순서).
# 두 원본 모두 torch 2.5.1 + CUDA 12.4, flash-attn 2.7.4, pytorch3d 0.7.8, lightning 2.5.2를 씁니다.
# 대체 인코더(RPF PTv3)에 spconv·torch-scatter가 필요해서 RPF 순서를 따르고 MOCA 추가 패키지를 더합니다.
# Hunyuan3D-2 ShapeVAE(diffusers 기반 원본 인코더)는 설치하지 않습니다. 한국에서 사용권이 없습니다.
set -ex

P=${1:-/data1/hbcho/envs/moca}
C=${CONDA:-~/miniconda3/bin/conda}
W=${WORK:-/data1/hbcho/tmp}
export CONDA_PKGS_DIRS=$W/conda_pkgs PIP_CACHE_DIR=$W/pip_cache TMPDIR=$W
mkdir -p "$W"

# 1) Python 3.10 (flash-attn, pytorch3d wheel이 cp310용)
[ -x "$P/bin/python" ] || $C create -y -p "$P" -c conda-forge --override-channels python=3.10
PIP="$P/bin/pip"

# 2) torch 2.5.1 + CUDA 12.4
$PIP install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
$PIP install xformers==0.0.29 --index-url https://download.pytorch.org/whl/cu124

# 3) PyG 확장 (PTv3와 MOCA FPS용 torch-cluster)
$PIP install ninja
$PIP install torch-scatter torch-sparse torch-cluster torch-spline-conv -f https://data.pyg.org/whl/torch-2.5.1+cu124.html

# 4) 미리 빌드된 wheel: pytorch3d 0.7.8, flash-attn 2.7.4, spconv
$PIP install https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py310_cu121_pyt251/pytorch3d-0.7.8-cp310-cp310-linux_x86_64.whl
$PIP install "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.5cxx11abiFALSE-cp310-cp310-linux_x86_64.whl"
$PIP install spconv-cu120==2.3.6

# 5) 공통 (RPF 목록) + MOCA requirements.txt 추가분. huggingface-hub는 diffusers와 충돌하지 않게 고정하지 않음.
$PIP install diffusers==0.33.0 lightning==2.5.2 torchmetrics==1.6.3 \
    trimesh==4.6.4 addict==2.4.0 scipy==1.15.2 h5py==3.13.0 tqdm==4.67.1 hydra-core==1.3.2 \
    wandb==0.20.1 matplotlib==3.10.3 rich==14.0.0 huggingface-hub \
    scikit-learn==1.7.2 einops==0.8.2 scikit-image==0.25.2 safetensors pyyaml numba

# 6) 우리 쪽 코드(bitedata, 기록)용
$PIP install tensorboard pandas

# 7) 확인 (GPU에서 flash-attn varlen, spconv, pytorch3d가 실제로 도는지)
"$P/bin/python" -W ignore - <<'EOF2'
import torch, torch_scatter, torch_cluster, spconv.pytorch, pytorch3d, flash_attn, lightning, hydra, h5py
from pytorch3d.ops import knn_points
from flash_attn import flash_attn_varlen_func
assert torch.cuda.is_available()
x = torch.randn(1, 64, 3, device='cuda')
knn_points(x, x, K=4)
q = torch.randn(256, 4, 64, device='cuda', dtype=torch.float16)
cu = torch.tensor([0, 100, 256], device='cuda', dtype=torch.int32)
flash_attn_varlen_func(q, q, q, cu, cu, 156, 156)
print('OK torch', torch.__version__, '| cuda', torch.version.cuda, '|', torch.cuda.get_device_name(0),
      '| flash_attn', flash_attn.__version__, '| pytorch3d', pytorch3d.__version__)
EOF2

# 8) 버전 기록
$PIP freeze > "$(dirname "$0")/pip_freeze.txt"
$C list -p "$P" > "$(dirname "$0")/conda_list.txt"
