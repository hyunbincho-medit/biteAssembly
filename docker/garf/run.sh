#!/usr/bin/env bash
# GARF Agent 컨테이너 실행 (T-022, 공용 서버 10.100.1.45 기준 기본값)
# 보안은 docker/voxelmip/run.sh와 같다: privileged 아님, docker.sock 미마운트, 비root 사용자,
#   모든 capability 제거, no-new-privileges, 읽기 전용 루트, 원본 데이터 읽기 전용, 자원 상한,
#   다른 컨테이너와 통신이 막힌 전용 네트워크.
# Docker 데몬 설정은 바꾸지 않는다 (다른 팀원 컨테이너에 영향).
# 이 스크립트와 키는 Agent가 쓸 수 없는 위치(~/garf-docker)에 둔다.
#
# 데이터 연결 방식 (VoxelMIP와 다른 점)
#   GARF 코드는 점 데이터를 data/points/v1, 접촉 라벨을 data/garf/contact_v1에 쓴다.
#   그래서 data/ 전체를 읽기 전용으로 덮지 않고, 원본 $REF/data의 최상위 항목(스캔 폴더, eda_out 등)을
#   하나씩 읽기 전용으로 연결한다. data/points, data/garf는 작업 공간에 생긴다(Git 제외 경로 data/*).
set -euo pipefail
NAME=${NAME:-garf-agent}
IMAGE=${IMAGE:-garf-agent:1}
HOST_IP=${HOST_IP:-10.100.1.45}
PORT=${PORT:-8791}
GPUS=${GPUS:-2,3}
CPUS=${CPUS:-32}
MEMORY=${MEMORY:-256g}
SHM=${SHM:-16g}
NET=${NET:-garf-net}
WS=${WS:-/data1/hyunbincho/CODES/biteAssembly}
# 읽기 전용 원본: $REF/data (스캔, eda_out)
REF=${REF:-/data1/hyunbincho/DATA/biteAssembly}
KEYS=${KEYS:-$HOME/garf-docker/keys/authorized_keys}
HOME_VOL=${HOME_VOL:-garf-agent-home}
AGENT_UID=${AGENT_UID:-$(id -u)}
AGENT_GID=${AGENT_GID:-$(id -g)}
# 시험용 추가 docker run 인자 (예: 사전 시험 장비에서 EXTRA_ARGS="-e NVIDIA_DISABLE_REQUIRE=1")
EXTRA_ARGS=${EXTRA_ARGS:-}

for p in "$WS" "$REF/data" "$KEYS"; do
    [ -e "$p" ] || { echo "없음: $p" >&2; exit 1; }
done
if docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
    echo "이미 '$NAME' 컨테이너가 있습니다. 다시 만들려면: docker rm -f $NAME && bash $0" >&2
    exit 1
fi

# 원본 data의 최상위 항목을 하나씩 읽기 전용으로 연결
data_mounts=()
shopt -s nullglob dotglob
for src in "$REF/data"/*; do
    entry=$(basename "$src")
    case "$entry" in
        points|garf) echo "원본 data에 '$entry'가 있어 GARF 산출물 경로와 겹칩니다. 확인 후 다시 실행하세요." >&2; exit 1 ;;
        *,*) echo "이름에 쉼표가 있어 연결할 수 없습니다: $src" >&2; exit 1 ;;
    esac
    mkdir -p "$WS/data/$entry"    # 연결 지점 (작업 공간 안, Git 제외)
    data_mounts+=(--mount "type=bind,src=$src,dst=/workspace/biteAssembly/data/$entry,readonly")
done
shopt -u nullglob dotglob
[ ${#data_mounts[@]} -gt 0 ] || { echo "원본 data가 비어 있습니다: $REF/data" >&2; exit 1; }

# 같은 GPU를 쓰는 다른 작업 경고 (VoxelMIP와 동시 학습 금지). 호스트 nvidia-smi만 읽는다.
if command -v nvidia-smi >/dev/null; then
    busy=$(nvidia-smi -i "$GPUS" --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null || true)
    if [ -n "$busy" ]; then
        echo "경고: GPU $GPUS 에서 실행 중인 작업이 있습니다. 두 컨테이너가 동시에 학습하지 않도록 확인하세요." >&2
        echo "$busy" >&2
    fi
fi

# 같은 네트워크 안에서도 컨테이너끼리 통신하지 못하게 한 전용 브리지
if ! docker network inspect "$NET" >/dev/null 2>&1; then
    docker network create --driver bridge \
        -o com.docker.network.bridge.enable_icc=false "$NET" >/dev/null
fi

# shellcheck disable=SC2086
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
    "${data_mounts[@]}" \
    -v "${KEYS}:/etc/agent/authorized_keys:ro" \
    $EXTRA_ARGS \
    "$IMAGE"

docker ps --filter "name=^${NAME}$"
