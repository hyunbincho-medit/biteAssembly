#!/bin/bash
# Only guard our own CPU loader before it first opens a GPU context.
set -eu
pid=$1
run=$2
owner=$(cat "$run/launch.pid")
mine() {
    test "$(ps -p "$pid" -o ppid= | tr -d ' ')" = "$owner" &&
    ps -p "$pid" -o args= | grep -Fq "VoxelMIP.flow.train $run --stage pre"
}
paused=0
free_since=0
while mine; do
    jobs=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits || echo unavailable)
    if [ "$paused" = 0 ] && echo "$jobs" | grep -qx "$pid"; then
        echo "C5 acquired GPU $(date -Is)"
        exit 0
    fi
    if [ -n "$jobs" ]; then
        free_since=0
        if [ "$paused" = 0 ] && mine; then
            kill -STOP "$pid"
            paused=1
            echo "C5 waiting for idle GPU $(date -Is)"
        fi
    elif [ "$paused" = 1 ]; then
        if [ "$free_since" = 0 ]; then free_since=$SECONDS; fi
        if (( SECONDS-free_since >= 60 )) && mine; then
            kill -CONT "$pid"
            paused=0
            echo "C5 resumed $(date -Is)"
        fi
    fi
    sleep 3
done
