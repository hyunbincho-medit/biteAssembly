# VoxelMIP 컨테이너 로그인 환경
export PATH="$HOME/.local/bin:$PATH"
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export PYTHONDONTWRITEBYTECODE=1
cd /workspace/biteAssembly 2>/dev/null || true
