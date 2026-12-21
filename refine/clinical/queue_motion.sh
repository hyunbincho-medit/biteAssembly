#!/bin/bash
# Run from the approved 75 project root. Never replace an existing stage.
set -eu
umask 077
export TZ=Asia/Seoul OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
root=refine/runs/T-017
q="$root/E010/queue1"
exec 8>"$q/queue.lock"
flock -n 8 || exit 73
echo "$$" > "$q/supervisor.pid"
trap 'echo "$?" > "$q/exit"' EXIT
for stage in motion1 motion400; do
    test ! -e "$root/STOP" || exit 75
    test "$(date +%s)" -lt "$(date -d '2026-12-28 09:00' +%s)" || exit 75
    awk '/MemAvailable/ {exit !($2 > 12000000)}' /proc/meminfo || exit 76
    awk '{exit !($1 < 8)}' /proc/loadavg || exit 76
    out="$root/E010/$stage"
    mkdir "$out"
    echo "$(date -Is) $stage" >> "$q/stages.log"
    "$root/E001/env/bin/python" -Bu -m refine.clinical.study_motion "$stage" > "$out/worker.log" 2>&1 &
    child=$!
    echo "$child" > "$out/pid"
    rc=0
    wait "$child" || rc=$?
    echo "$rc" > "$out/exit"
    test "$rc" -eq 0 || exit "$rc"
    test -s "$out/done.json" && test -s "$out/summary.json" || exit 77
done
echo "$(date -Is) complete" >> "$q/stages.log"
