#!/usr/bin/env bash
# 실행 중인 Agent 컨테이너의 보안 설정과 동작 점검 (호스트에서 실행)
set -uo pipefail
NAME=${NAME:-voxelmip-agent}
fail=0
ok()  { echo "  [OK]   $*"; }
bad() { echo "  [FAIL] $*"; fail=1; }
chk() { local msg=$1; shift; if "$@" >/dev/null 2>&1; then ok "$msg"; else bad "$msg"; fi; }

if [ "$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null)" != true ]; then
    echo "컨테이너 '$NAME'가 없거나 실행 중이 아닙니다. 먼저 run.sh로 실행하세요." >&2
    docker ps -a --filter "name=^${NAME}$" >&2
    exit 2
fi

echo "== 호스트에서 본 컨테이너 설정"
fmt='{{.HostConfig.Privileged}}|{{.HostConfig.CapAdd}}|{{.HostConfig.CapDrop}}|{{.HostConfig.ReadonlyRootfs}}|{{.HostConfig.SecurityOpt}}|{{.Config.User}}|{{.HostConfig.PidsLimit}}|{{.HostConfig.Memory}}|{{.HostConfig.NetworkMode}}|{{.HostConfig.PidMode}}|{{.HostConfig.IpcMode}}'
IFS='|' read -r priv capadd capdrop ro secopt user pids mem net pidmode ipc < <(docker inspect -f "$fmt" "$NAME")
[ "$priv" = false ] && ok "Privileged=false" || bad "Privileged=$priv"
[ "$capadd" = "[]" ] && ok "CapAdd 없음" || bad "CapAdd=$capadd"
[[ "$capdrop" == *ALL* ]] && ok "CapDrop=ALL" || bad "CapDrop=$capdrop"
[ "$ro" = true ] && ok "루트 파일시스템 읽기 전용" || bad "ReadonlyRootfs=$ro"
[[ "$secopt" == *no-new-privileges* ]] && ok "no-new-privileges" || bad "SecurityOpt=$secopt"
[ "$user" = "$(id -u):$(id -g)" ] && ok "User=$user (root 아님)" || bad "User=$user"
[ "$pids" -gt 0 ] 2>/dev/null && ok "PidsLimit=$pids" || bad "PidsLimit 없음"
[ "$mem" -gt 0 ] 2>/dev/null && ok "Memory=$((mem/1024/1024/1024))GiB" || bad "메모리 제한 없음"
[ "$net" != host ] && ok "Network=$net (host 아님)" || bad "Network=host"
[ "$pidmode" != host ] && ok "PID 네임스페이스 분리" || bad "PidMode=host"
[ "$ipc" != host ] && ok "IPC 네임스페이스 분리" || bad "IpcMode=host"
[ "$net" != bridge ] && ok "전용 네트워크 사용" || bad "기본 bridge 사용"
icc=$(docker network inspect -f '{{index .Options "com.docker.network.bridge.enable_icc"}}' "$net" 2>/dev/null)
[ "$icc" = false ] && ok "컨테이너 간 통신 차단 (icc=false)" || bad "icc=$icc"
mounts=$(docker inspect -f '{{range .Mounts}}{{.Source}}|{{.Destination}}|{{.RW}}{{"\n"}}{{end}}' "$NAME")
echo "$mounts" | grep -q 'docker.sock' && bad "docker.sock 마운트됨" || ok "docker.sock 마운트 없음"
echo "$mounts" | awk -F'|' 'NF==3{printf "         %-55s -> %-50s rw=%s\n",$1,$2,$3}'

echo "== 컨테이너 내부"
inside() { docker exec "$NAME" bash -lc "$1"; }
chk "root가 아님 (uid≠0)"             inside 'test "$(id -u)" != 0'
chk "유효 capability 0개"             inside 'grep -q "^CapEff:[[:space:]]*0000000000000000" /proc/self/status'
chk "NoNewPrivs=1"                    inside 'grep -q "^NoNewPrivs:[[:space:]]*1" /proc/self/status'
chk "docker.sock 없음"                inside '! test -e /var/run/docker.sock && ! test -e /run/docker.sock'
chk "sudo 없음"                       inside '! command -v sudo'
chk "su로 root 전환 불가"             inside '! su -c true root </dev/null'
chk "setuid 파일 없음"                inside 'test -z "$(find / -xdev -perm /6000 -type f 2>/dev/null)"'
chk "시스템 폴더 쓰기 불가"           inside '! touch /usr/local/x'
chk "원본 데이터 쓰기 불가"           inside '! touch /workspace/biteAssembly/data/x'
chk "VoxelMIP 캐시 쓰기 불가"         inside '! touch /workspace/biteAssembly/VoxelMIP/runs/surface-v1/x'
chk "mount 불가"                      inside '! mount -t tmpfs none /mnt'
chk "작업 폴더 쓰기 가능"             inside 'touch /workspace/biteAssembly/.w && rm /workspace/biteAssembly/.w'
chk "홈 폴더 쓰기 가능"               inside 'touch ~/.w && rm ~/.w'
chk "시스템 torch 수정 불가"          inside '! touch "$(python -c "import torch,os;print(os.path.dirname(torch.__file__))")/x"'
chk "GPU 보임 (nvidia-smi)"           inside 'nvidia-smi -L'
chk "할당 GPU만 보임 (${GPUS:-2,3})"    inside "test \$(nvidia-smi -L | wc -l) = $(tr ',' '\n' <<<"${GPUS:-2,3}" | wc -l)"
chk "torch CUDA 연산"                 inside 'python -c "import torch;x=torch.randn(512,512,device=\"cuda\");assert torch.isfinite(x@x).all()"'
chk "/tmp 실행 가능 (pip 소스 빌드용)"  inside 'f=$(mktemp) && printf "#!/bin/sh\nexit 0\n" > $f && chmod +x $f && $f; r=$?; rm -f $f; exit $r'
chk "인터넷 (PyPI) 접속"              inside 'curl -fsSI --max-time 10 https://pypi.org/simple/ -o /dev/null'

[ $fail -eq 0 ] && echo "모든 점검 통과" || { echo "실패 항목이 있습니다"; exit 1; }
