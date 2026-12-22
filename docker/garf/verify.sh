#!/usr/bin/env bash
# 실행 중인 GARF Agent 컨테이너의 보안 설정과 동작 점검 (호스트에서 실행, T-022)
# 보안 항목은 docker/voxelmip/verify.sh와 같고, GARF 의존성 import와 GPU별 연산 검사를 더했다.
#   GPUS=2,3 bash verify.sh          기본 (run.sh와 같은 값)
#   CHECK_NET=1 bash verify.sh       인터넷(PyPI) 접속도 확인 (컨테이너 인터넷 사용 승인 후)
set -uo pipefail
NAME=${NAME:-garf-agent}
GPUS=${GPUS:-2,3}
CHECK_NET=${CHECK_NET:-0}
fail=0
ok()   { echo "  [OK]   $*"; }
bad()  { echo "  [FAIL] $*"; fail=1; }
skip() { echo "  [SKIP] $*"; }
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
ndata=$(echo "$mounts" | awk -F'|' '$2 ~ "^/workspace/biteAssembly/data/"' | wc -l)
nrw=$(echo "$mounts" | awk -F'|' '$2 ~ "^/workspace/biteAssembly/data/" && $3 != "false"' | wc -l)
[ "$ndata" -gt 0 ] && [ "$nrw" -eq 0 ] && ok "원본 data 연결 ${ndata}개 모두 읽기 전용" || bad "원본 data 연결 ${ndata}개 중 쓰기 가능 ${nrw}개"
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
chk "원본 데이터 쓰기 불가 (연결된 항목 전부)" inside 'n=0; for d in /workspace/biteAssembly/data/*/; do case "$d" in */points/|*/garf/) continue;; esac; n=$((n+1)); touch "$d.x" 2>/dev/null && { rm -f "$d.x"; exit 1; }; done; test $n -gt 0'
chk "mount 불가"                      inside '! mount -t tmpfs none /mnt'
chk "작업 폴더 쓰기 가능"             inside 'touch /workspace/biteAssembly/.w && rm /workspace/biteAssembly/.w'
chk "산출물 경로 쓰기 가능 (data/points, data/garf)" inside 'for d in points garf; do mkdir -p /workspace/biteAssembly/data/$d && touch /workspace/biteAssembly/data/$d/.w && rm /workspace/biteAssembly/data/$d/.w || exit 1; done'
chk "홈 폴더 쓰기 가능"               inside 'touch ~/.w && rm ~/.w'
chk "시스템 torch 수정 불가"          inside '! touch "$(python -c "import torch,os;print(os.path.dirname(torch.__file__))")/x"'
chk "시스템 flash_attn 수정 불가"     inside '! touch "$(python -c "import flash_attn,os;print(os.path.dirname(flash_attn.__file__))")/x"'
chk "GPU 보임 (nvidia-smi)"           inside 'nvidia-smi -L'
chk "할당 GPU만 보임 (${GPUS})"       inside "test \$(nvidia-smi -L | wc -l) = $(tr ',' '\n' <<<"${GPUS}" | wc -l)"
chk "/tmp 실행 가능 (pip 소스 빌드용)"  inside 'f=$(mktemp) && printf "#!/bin/sh\nexit 0\n" > $f && chmod +x $f && $f; r=$?; rm -f $f; exit $r'
if [ "$CHECK_NET" = 1 ]; then
    chk "인터넷 (PyPI) 접속"          inside 'curl -fsSI --max-time 10 https://pypi.org/simple/ -o /dev/null'
else
    skip "인터넷 접속 (CHECK_NET=1로 확인)"
fi

echo "== GARF 의존성 버전"
docker exec "$NAME" python -W ignore -c "
import torch, torch_scatter, torch_cluster, spconv, pytorch3d, flash_attn, lightning
print('  torch', torch.__version__, '| cuda', torch.version.cuda, '| flash_attn', flash_attn.__version__,
      '| pytorch3d', pytorch3d.__version__, '| spconv', spconv.__version__,
      '| torch_scatter', torch_scatter.__version__, '| torch_cluster', torch_cluster.__version__, '| lightning', lightning.__version__)
" || bad "GARF 의존성 import"

echo "== GPU별 연산 (컨테이너에 보이는 GPU 각각)"
ngpu=$(docker exec "$NAME" nvidia-smi -L 2>/dev/null | wc -l)
for ((i = 0; i < ngpu; i++)); do
    out=$(docker exec -i -e CUDA_VISIBLE_DEVICES=$i "$NAME" python -W ignore - 2>&1 <<'PY'
import torch, torch.nn.functional as F
assert torch.cuda.is_available()
name = torch.cuda.get_device_name(0); cc = torch.cuda.get_device_capability(0)
res = []
def run(label, fn):
    try:
        fn(); res.append(f'OK   {label}')
    except Exception as e:
        res.append(f'FAIL {label}: {type(e).__name__}: {e}')
def matmul():
    x = torch.randn(512, 512, device='cuda'); assert torch.isfinite(x @ x).all()
def knn():
    from pytorch3d.ops import knn_points
    x = torch.randn(1, 256, 3, device='cuda'); d = knn_points(x, x, K=4).dists
    assert torch.allclose(d[..., 0], torch.zeros_like(d[..., 0]), atol=1e-6)
def scatter():
    import torch_scatter
    y = torch_scatter.segment_csr(torch.ones(10, 4, device='cuda'), torch.tensor([0, 4, 10], device='cuda'), reduce='mean')
    assert torch.allclose(y, torch.ones_like(y))
def cluster():
    import torch_cluster
    x = torch.randn(128, 3, device='cuda'); e = torch_cluster.knn(x, x, 4); assert e.shape[0] == 2 and e.shape[1] == 512
def spconv_():
    import spconv.pytorch as spconv
    c = torch.unique(torch.randint(0, 16, (300, 3), device='cuda', dtype=torch.int32), dim=0)
    idx = torch.cat([torch.zeros(len(c), 1, dtype=torch.int32, device='cuda'), c], 1)
    x = spconv.SparseConvTensor(torch.randn(len(c), 8, device='cuda'), idx, [16, 16, 16], 1)
    y = spconv.SubMConv3d(8, 16, 3, indice_key='s').cuda()(x); assert torch.isfinite(y.features).all()
def flash():
    from flash_attn import flash_attn_func
    q, k, v = (torch.randn(1, 128, 4, 64, device='cuda', dtype=torch.float16) for _ in range(3))
    o = flash_attn_func(q, k, v)
    ref = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
    err = (o - ref).abs().max().item(); assert err < 1e-2, f'flash-SDPA 최대 차이 {err}'
for label, fn in [('matmul', matmul), ('pytorch3d knn', knn), ('torch_scatter', scatter),
                  ('torch_cluster knn', cluster), ('spconv SubMConv3d', spconv_)]:
    run(label, fn)
if cc >= (8, 0):
    run('flash_attn (SDPA와 비교)', flash)
else:
    res.append(f'SKIP flash_attn: compute capability {cc[0]}.{cc[1]} < 8.0 (flash-attn 2는 Ampere 이상) · 판정 불가')
print(f'GPU {name} (cc {cc[0]}.{cc[1]})')
for r in res: print(r)
PY
)
    echo "  -- 컨테이너 GPU $i: $(head -1 <<<"$out")"
    while IFS= read -r line; do
        case "$line" in
            OK*)   ok "${line#OK   }" ;;
            SKIP*) skip "${line#SKIP }" ;;
            FAIL*) bad "${line#FAIL }" ;;
        esac
    done < <(tail -n +2 <<<"$out")
    grep -qE '^(OK|FAIL|SKIP)' <<<"$out" || { bad "GPU $i 검사 실행 실패"; echo "$out" | tail -5 | sed 's/^/         /'; }
done

[ $fail -eq 0 ] && echo "모든 점검 통과 (SKIP 항목은 판정 보류)" || { echo "실패 항목이 있습니다"; exit 1; }
