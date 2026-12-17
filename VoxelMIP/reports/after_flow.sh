#!/bin/bash
set -euo pipefail
umask 077
run=$1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
exec 9>"$run/verify.lock"
flock -n 9 || exit 9
while ! test -f "$run/flow/full/finished.json"; do
    if ! kill -0 "$(cat "$run/launch.pid")" 2>/dev/null; then
        echo "Training stopped. Check the training log before validation."
        exit 2
    fi
    sleep 60
done
"$HOME/miniconda3/envs/bite/bin/python" -Bu -m VoxelMIP.reports.verify_flow "$run"
