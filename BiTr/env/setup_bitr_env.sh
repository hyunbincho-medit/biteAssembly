#!/bin/bash
# BiTr 학습용 conda 환경 `bitr` 만들기 (47번 서버에서 2026-12-15에 성공한 순서)
#
# 사용: bash BiTr/env/setup_bitr_env.sh [환경 경로]      기본 /data1/hbcho/envs/bitr
# 정확한 버전: 같은 폴더의 pip_freeze.txt, conda_list.txt
#
# 기존 bite 환경(torch 2.14)을 쓰지 않는 이유: dgl GPU 빌드는 2.4.0이 마지막이고 torch 2.4까지만 지원합니다.
set -ex

P=${1:-/data1/hbcho/envs/bitr}
C=${CONDA:-~/miniconda3/bin/conda}
# 홈 디스크가 작은 서버(47번 여유 12GB)를 위해 캐시와 임시 폴더를 /data1로 돌림
W=${WORK:-/data1/hbcho/tmp}
export CONDA_PKGS_DIRS=$W/conda_pkgs PIP_CACHE_DIR=$W/pip_cache TMPDIR=$W
mkdir -p "$W"

# 1) Python 3.10 + gfortran (py3nj 빌드용).
#    py3nj는 conda-forge에 없어서 pip로 빌드해야 합니다.
[ -x "$P/bin/python" ] || $C create -y -p "$P" -c conda-forge --override-channels python=3.10 gfortran

# 2) torch 2.4.1 + CUDA 12.4
"$P/bin/pip" install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu124

# 3) dgl 2.4.0 GPU (torch 2.4, CUDA 12.4)
#    - pip wheel 서버(data.dgl.ai)는 서버에서 접속되지 않습니다.
#    - conda 버전 이름이 '2.4.0.th24.cu124'라서 'dgl=2.4.0'으로는 찾지 못합니다.
#      conda 의존성 계산도 실패하므로 파일을 직접 받아 --no-deps로 설치합니다.
#    - anaconda.org의 웹 다운로드 주소는 HTML이 내려오므로 conda.anaconda.org 주소를 써야 합니다.
F=$W/dgl-2.4.0.th24.cu124-py310_0.tar.bz2
[ -f "$F" ] || curl -sSL -o "$F" https://conda.anaconda.org/dglteam/label/th24_cu124/linux-64/dgl-2.4.0.th24.cu124-py310_0.tar.bz2
echo "e8868e704c4464a37ca7524ce5a6baa5  $F" | md5sum -c -
$C install -y -p "$P" --offline --no-deps "$F"

# 4) PyG 확장 (torch 2.4 + cu124 wheel)
"$P/bin/pip" install torch_scatter torch_cluster -f https://data.pyg.org/whl/torch-2.4.0+cu124.html

# 5) 나머지 (numpy는 1.x: torch 2.4 빌드와 맞춤)
"$P/bin/pip" install "numpy<2" scipy networkx requests tqdm psutil pydantic pyyaml pandas \
    einops tensorboard open3d scikit-learn lz4

# 6) py3nj: conda의 gfortran은 오래된 sysroot(glibc)로 링크해서 실패합니다.
#    '--sysroot=/'로 시스템 glibc(2.35)를 쓰게 하는 래퍼를 만들어 빌드합니다.
#    (conda로 sysroot_linux-64를 새로 받는 방법은 의존성 계산이 10분 넘게 끝나지 않아 쓰지 않았습니다.)
#    py3nj가 없으면 escnn이 수치 계산으로 대신하는데, 이 경로는 scikit-learn 1.2 이상과 맞지 않아 오류가 납니다.
#    그래서 py3nj는 반드시 있어야 합니다.
cat > "$W/gfortran_sys" <<EOF2
#!/bin/sh
exec $P/bin/gfortran --sysroot=/ "\$@"
EOF2
chmod +x "$W/gfortran_sys"
FC=$W/gfortran_sys CC=/usr/bin/gcc "$P/bin/pip" install --no-cache-dir py3nj

# 7) escnn과 의존성. lie_learn은 C 확장이라 시스템 gcc로 빌드합니다.
CC=/usr/bin/gcc CXX=/usr/bin/g++ LDSHARED="/usr/bin/gcc -shared" "$P/bin/pip" install lie_learn pymanopt autograd
"$P/bin/pip" install --no-deps escnn==1.0.11

# 8) 확인
"$P/bin/python" -W ignore - <<'EOF2'
import torch, dgl, escnn, py3nj, torch_scatter, torch_cluster, open3d, sklearn
assert torch.cuda.is_available()
g = dgl.knn_graph(torch.rand(1024, 3).cuda(), 24)
assert abs(py3nj.clebsch_gordan(2, 2, 4, 0, 0, 0) - (2 / 3) ** 0.5) < 1e-9
print('bitr env ok:', torch.__version__, dgl.__version__, torch.cuda.get_device_name(0))
EOF2
