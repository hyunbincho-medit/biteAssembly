#!/bin/bash
set -euo pipefail
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
py="$HOME/miniconda3/envs/bite/bin/python"
run="$1"
arm="$2"
exec 9>"$run/launch.lock"
flock -n 9 || exit 9
trap 'echo "exit=$? $(date -Is)"' EXIT
echo "start $arm $(date -Is)"
case "$arm" in
    c4|c5) ;;
    *) exit 2 ;;
esac
while ! test -f "$run/cache.json"; do
    kill -0 "$(cat "$run/cache.pid")" 2>/dev/null || { test -f "$run/cache.json" || exit 4; }
    sleep 10
done
"$py" -Bu -m VoxelMIP.flow.tests > "$run/tests.log" 2>&1
echo "tests passed $(date -Is)"
if [[ "$arm" == "c5" ]]; then
    "$py" -Bu -m VoxelMIP.flow.train "$run" --stage pre
    "$py" -Bu -m VoxelMIP.flow.train "$run" --stage flow --init "$run/pre/full/encoder_combined.pt"
else
    "$py" -Bu -m VoxelMIP.flow.train "$run" --stage flow
fi
