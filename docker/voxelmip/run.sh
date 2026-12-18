#!/usr/bin/env bash
# VoxelMIP Agent 컨테이너 실행 (공용 서버 10.100.1.45 기준 기본값)
# 보안: privileged 아님, docker.sock 미마운트, 비root 사용자, 모든 capability 제거,
#       no-new-privileges, 읽기 전용 루트, 원본 데이터 읽기 전용, 자원 상한,
#       다른 컨테이너와 통신이 막힌 전용 네트워크.
# Docker 데몬 설정은 바꾸지 않는다 (다른 팀원 컨테이너에 영향).
# 이 스크립트와 키는 Agent가 쓸 수 없는 위치(~/voxelmip-docker)에 둔다.
set -euo pipefail
NAME=${NAME:-voxelmip-agent}
IMAGE=${IMAGE:-voxelmip-agent:1}
HOST_IP=${HOST_IP:-10.100.1.45}
PORT=${PORT:-8790}
GPUS=${GPUS:-2,3}
CPUS=${CPUS:-32}
MEMORY=${MEMORY:-256g}
SHM=${SHM:-16g}
NET=${NET:-voxelmip-net}
WS=${WS:-/data1/hyunbincho/CODES/biteAssembly}
# 읽기 전용 원본: $REF/data (스캔, eda_out), $REF/VoxelMIP_runs/<캐시>
REF=${REF:-/data1/hyunbincho/DATA/biteAssembly}
CACHES=${CACHES:-"surface-v1 contact-flow-v1"}
KEYS=${KEYS:-$HOME/voxelmip-docker/keys/authorized_keys}
HOME_VOL=${HOME_VOL:-voxelmip-agent-home}
AGENT_UID=${AGENT_UID:-$(id -u)}
AGENT_GID=${AGENT_GID:-$(id -g)}

for p in "$WS" "$REF/data" "$KEYS"; do
    [ -e "$p" ] || { echo "없음: $p" >&2; exit 1; }
done
cache_mounts=()
for c in $CACHES; do
    [ -d "$REF/VoxelMIP_runs/$c" ] || { echo "없음: $REF/VoxelMIP_runs/$c" >&2; exit 1; }
    mkdir -p "$WS/VoxelMIP/runs/$c"
    cache_mounts+=(-v "$REF/VoxelMIP_runs/$c:/workspace/biteAssembly/VoxelMIP/runs/$c:ro")
done

# 같은 네트워크 안에서도 컨테이너끼리 통신하지 못하게 한 전용 브리지
if ! docker network inspect "$NET" >/dev/null 2>&1; then
    docker network create --driver bridge \
        -o com.docker.network.bridge.enable_icc=false "$NET" >/dev/null
fi

docker run -d \
    --name "$NAME" --hostname "$NAME" \
    --restart unless-stopped \
    --init \
    --user "${AGENT_UID}:${AGENT_GID}" \
    --cap-drop ALL \
    --security-opt no-new-privileges:true \
    --read-only \
    --tmpfs /tmp:rw,exec,nosuid,nodev,size=16g \
    --tmpfs /run:rw,nosuid,nodev,noexec,size=16m \
    --gpus "\"device=${GPUS}\"" \
    --shm-size "$SHM" \
    --memory "$MEMORY" --memory-swap "$MEMORY" \
    --cpus "$CPUS" \
    --pids-limit 8192 \
    --ulimit nofile=65536:65536 \
    --log-opt max-size=50m --log-opt max-file=3 \
    --network "$NET" \
    -p "${HOST_IP}:${PORT}:2222" \
    -v "${HOME_VOL}:/home/agent" \
    -v "${WS}:/workspace/biteAssembly" \
    -v "${REF}/data:/workspace/biteAssembly/data:ro" \
    "${cache_mounts[@]}" \
    -v "${KEYS}:/etc/agent/authorized_keys:ro" \
    "$IMAGE"

docker ps --filter "name=^${NAME}$"
