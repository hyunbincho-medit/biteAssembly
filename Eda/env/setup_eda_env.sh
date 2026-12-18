#!/bin/bash
# Eda 학습용 conda 환경 `eda` 만들기 (46번 서버, RTX 4090)
#
# 사용: bash Eda/env/setup_eda_env.sh [환경 경로]      기본 /data1/hbcho/envs/eda
# 정확한 버전: 같은 폴더의 pip_freeze.txt, conda_list.txt
#
# 기준: upstream README (commit 1bcbebe). 버전 고정 파일이 없고, PyG wheel 주소가 torch-2.2.0+cu118이라
# torch 2.2.0 + CUDA 11.8, Python 3.10으로 맞춥니다. numpy는 torch 2.2 빌드에 맞춰 1.x로 둡니다.
# 원본은 사내 연구용으로만 씁니다(라이선스 없음, 재배포·제품 포함 금지, T-013 STATUS 참조).
set -ex

P=${1:-/data1/hbcho/envs/eda}
C=${CONDA:-~/miniconda3/bin/conda}
W=${WORK:-/data1/hbcho/tmp}
export CONDA_PKGS_DIRS=$W/conda_pkgs PIP_CACHE_DIR=$W/pip_cache TMPDIR=$W
mkdir -p "$W"

# 1) Python 3.10
[ -x "$P/bin/python" ] || $C create -y -p "$P" -c conda-forge --override-channels python=3.10
PIP="$P/bin/pip"

# 2) torch 2.2.0 + CUDA 11.8
$PIP install torch==2.2.0 --index-url https://download.pytorch.org/whl/cu118
$PIP install "numpy<2"

# 3) PyG (README 그대로, 버전만 고정)
$PIP install torch_geometric==2.5.3
$PIP install torch_scatter==2.1.2+pt22cu118 torch_cluster==1.6.3+pt22cu118 -f https://data.pyg.org/whl/torch-2.2.0+cu118.html

# 4) README의 나머지
$PIP install einops scipy matplotlib tensorboard torch_ema pyyaml tqdm

# 5) 우리 쪽 코드(bitedata, 기록, 공개 가중치 받기)용
$PIP install pandas gdown

# 6) 확인
"$P/bin/python" -W ignore - <<'EOF2'
import torch, torch_scatter, torch_cluster, torch_geometric, torch_ema, einops
from torch_geometric.nn import knn_graph, fps
assert torch.cuda.is_available()
x = torch.randn(100, 3, device='cuda')
knn_graph(x, k=5); fps(x, ratio=0.25)
print('OK torch', torch.__version__, '| cuda', torch.version.cuda, '|', torch.cuda.get_device_name(0),
      '| pyg', torch_geometric.__version__)
EOF2

# 7) 버전 기록
$PIP freeze > "$(dirname "$0")/pip_freeze.txt"
$C list -p "$P" > "$(dirname "$0")/conda_list.txt"
