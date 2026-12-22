#!/bin/sh
# T-019 E008: macOS 성능 측정 (다른 연산 작업이 없을 때 실행)
#   bench_mac.sh <garf_infer_mac> <garf_ts_mac.pt> <sample_K1 폴더> <sample_K2 폴더> <출력 폴더> [python] [garf_infer_mac 2.8.0]
# 순서: C++ MPS K=1 101회(첫 호출 + 100회) → C++ CPU K=1 101회 → C++ MPS·CPU K=2 각 11회
#       → (선택) C++ 2.8.0 MPS K=1 21회 → Python 단계별 MPS·CPU K=1 각 11회
# 자동 CPU 대체는 끈다. 각 측정은 따로 프로세스를 띄워 최대 RSS를 분리한다.
set -u
X="$1"; PT="$2"; S1="$3"; S2="$4"; OUT="$5"; PY="${6:-}"; X28="${7:-}"
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$OUT"
export PYTORCH_ENABLE_MPS_FALLBACK=0
log() { echo "[$(TZ=Asia/Seoul date '+%F %T') KST] $*"; }
run() {  # name, binary, sample, device, repeat
    log "start $1"
    "$2" "$PT" "$3" "$4" 1 20 1 "$5" 1 "$OUT/$1_T.txt" > "$OUT/$1.log" 2>&1
    rc=$?
    grep -E "^LibTorch|^load|^runs|^peak|^run 0:|^vs " "$OUT/$1.log"
    log "end $1 exit=$rc"
}
log "env: $(sysctl -n machdep.cpu.brand_string), $(sw_vers -productVersion), power: $(pmset -g batt | head -1)"
run cpp_mps_k1 "$X" "$S1" mps 101
run cpp_cpu_k1 "$X" "$S1" cpu 101
run cpp_mps_k2 "$X" "$S2" mps 11
run cpp_cpu_k2 "$X" "$S2" cpu 11
if [ -n "$X28" ]; then run cpp280_mps_k1 "$X28" "$S1" mps 21; fi
if [ -n "$PY" ]; then
    for d in mps cpu; do
        log "start py_stages_$d"
        "$PY" -B "$HERE/bench_stages.py" "$PT" "$S1" "$d" 10 "$OUT/py_stages_${d}_k1.json" 2>&1 | grep -v Warning
        log "end py_stages_$d"
    done
fi
log "all done"
