#!/bin/bash
set -euo pipefail
umask 077
run=$1
py="$HOME/miniconda3/envs/bite/bin/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
exec 9>"$run/matched.lock"
flock -n 9 || exit 9
while [ "$(date +%s)" -lt "$(date -d '2026-12-21 05:30:00 +0900' +%s)" ]; do
    if [ -s "$run/study/round-03-endpoint/decision.json" ] && [ ! -s "$run/matched.done" ]; then
        jobs=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader || echo unavailable)
        if [ -z "$jobs" ]; then
            sleep 5
            if [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader || echo unavailable)" ]; then
                echo "start $(date -Is)"
                PYTHONPATH="$PWD" "$py" -Bu VoxelMIP/diagnostics/matched.py "$run"
                date -Is > "$run/matched.done"
                echo "finished $(date -Is)"
                exit 0
            fi
        fi
    fi
    sleep 25
done
