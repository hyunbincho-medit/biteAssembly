# VoxelMIP Agent 컨테이너

팀 공용 딥러닝 서버(10.100.1.45)에서 Agent가 SSH로 접속해 VoxelMIP 학습·실험을 하도록 만든 컨테이너다. Agent는 컨테이너 안에서만 일하며 호스트, 원본 데이터, 다른 팀원의 컨테이너에 영향을 주지 못하게 제한한다.

## 구성

| 파일 | 역할 |
|---|---|
| `Dockerfile` | CUDA 12.6 기반 Ubuntu 22.04 이미지. 시스템 Python 3.10에 160번 `bite` 환경과 같은 버전을 설치한다 |
| `requirements.txt` | 고정 버전 목록 (torch 2.14.1+cu126 등) |
| `sshd_config`, `entrypoint.sh` | agent 권한으로 sshd를 컨테이너 2222번에서 실행한다. 키 인증만 허용한다 |
| `profile.sh` | 로그인 환경 (스레드 수, `~/.local/bin`, 시작 폴더) |
| `run.sh` | 보안 옵션을 적용해 컨테이너를 실행한다 |
| `verify.sh` | 보안 설정, GPU, 데이터 권한을 점검한다 |

## 서버 배치 (10.100.1.45, 계정 hyunbincho)

| 경로 | 내용 | 컨테이너에서 |
|---|---|---|
| `~/voxelmip-docker/` | 이 폴더의 파일과 `keys/authorized_keys` | 마운트하지 않음 |
| `/data1/hyunbincho/CODES/biteAssembly` | Agent 작업 공간 (코드) | `/workspace/biteAssembly` 읽기·쓰기 |
| `/data1/hyunbincho/DATA/biteAssembly/data` | 스캔 원본, `eda_out` | `.../data` 읽기 전용 |
| `/data1/hyunbincho/DATA/biteAssembly/VoxelMIP_runs/{surface-v1,contact-flow-v1}` | 160번에서 검증된 표면·라벨 캐시 | `.../VoxelMIP/runs/...` 읽기 전용 |
| Docker 볼륨 `voxelmip-agent-home` | Agent 홈 (`pip --user` 패키지, 셸 기록, SSH 호스트 키) | `/home/agent` |

실행 스크립트와 키는 반드시 `~/voxelmip-docker`처럼 Agent가 쓸 수 없는 곳에 둔다. 작업 공간 안에 두면 Agent가 `run.sh`에 `--privileged`를 넣어 두고, 사람이 그것을 그대로 실행하는 경로가 생긴다.

## 자원

| 항목 | 값 | 변수 |
|---|---|---|
| GPU | 2, 3번 | `GPUS` |
| CPU | 32 | `CPUS` |
| 메모리 | 256 GiB (swap 없음) | `MEMORY` |
| 공유 메모리 | 16 GiB | `SHM` |
| SSH 포트 | 10.100.1.45:8790 | `HOST_IP`, `PORT` |

## 보안 설계

공용 서버라서 Docker 데몬 설정은 바꾸지 않는다. 이 서버는 live-restore가 꺼져 있어서, 데몬을 재시작하면 팀원 컨테이너가 모두 멈춘다. 보안 설정은 모두 컨테이너 단위로 적용한다.

| 위험 | 대응 |
|---|---|
| 컨테이너에서 호스트 장악 | `--privileged` 미사용, `docker.sock` 미마운트, root가 아닌 호스트 계정 UID로 실행, `--cap-drop ALL`, `no-new-privileges`, setuid 파일 제거, sudo 미설치, 기본 seccomp/AppArmor 유지 |
| 시스템 파일 변조 | 루트 파일시스템 읽기 전용(`--read-only`). 쓰기는 작업 공간, 홈 볼륨, `/tmp`(tmpfs)만 가능. `/tmp`는 pip 소스 빌드와 `torch.compile`을 위해 실행을 허용하되 `nosuid`는 유지 |
| 원본 데이터 훼손 | 데이터와 캐시는 별도 폴더에 두고 읽기 전용으로 마운트 |
| 다른 팀원 컨테이너 접근 | 전용 네트워크 `voxelmip-net`의 컨테이너 간 통신(ICC) 차단 |
| 공용 자원 독점 | GPU 2장, CPU 32, 메모리 256 GiB, 프로세스 8192개 상한, 로그 50 MB×3 |
| SSH 계정 탈취·우회 | Agent 전용 키만 허용, `from=` IP 제한, 키 파일은 읽기 전용 마운트(Agent가 키 추가 불가), 비밀번호와 root 로그인 금지, 포트 포워딩과 터널 금지 |
| 자격 증명 유출 | 작업 공간 `.git/config`에 토큰을 두지 않는다. Agent는 push할 수 없다 |

### Agent가 할 수 있는 것과 없는 것

- 가능
  - GPU 2장으로 학습, 원본 데이터 읽기, 작업 공간 코드 수정과 git commit
  - `pip install` (자동으로 `~/.local`에 설치되며 홈 볼륨에 남는다)
  - venv와 conda 환경 생성, 인터넷 접속
- 불가능
  - root 권한, `apt-get install`, 원본 데이터와 캐시 수정
  - git push, Docker 조작, 다른 GPU 사용, 다른 컨테이너 접근

시스템 패키지가 필요하면 Dockerfile에 추가해 다시 빌드한다. pip 설치로 환경이 꼬이면 `rm -rf ~/.local`을 실행하면 이미지 기본 상태로 돌아간다.

## 빌드와 실행 (호스트에서 hyunbincho로)

```bash
cd ~/voxelmip-docker
docker build --build-arg AGENT_UID=$(id -u) --build-arg AGENT_GID=$(id -g) -t voxelmip-agent:1 .
bash run.sh       # 전용 네트워크가 없으면 만들고 컨테이너를 실행한다
bash verify.sh    # 보안·동작 점검
```

`keys/authorized_keys`에는 Agent 공개키를 접속 IP 제한과 함께 한 줄로 넣는다.

```
from="10.100.16.45",no-port-forwarding,no-agent-forwarding,no-X11-forwarding,no-user-rc ssh-ed25519 AAAA... voxelmip-agent
```

## 접속

```bash
ssh -i ~/.ssh/voxelmip_agent_ed25519 -p 8790 agent@10.100.1.45
```

로그인하면 `/workspace/biteAssembly`에서 시작한다. VoxelMIP는 이 폴더에서 모듈로 실행한다. 컨테이너에는 conda가 없으므로 `flow/launch.sh`의 `py` 경로 대신 시스템 `python`을 쓴다.

```bash
python -Bu -m VoxelMIP.flow.tests
tmux new -s train    # SSH가 끊겨도 학습이 계속되게 실행
```

## Docker 사용법

모든 명령은 10.100.1.45에 hyunbincho로 로그인해서 실행한다. sudo는 필요 없다. 이 서버에는 팀원 컨테이너가 함께 돌고 있으므로, **명령에는 항상 이름(`voxelmip-agent`)을 지정한다.**

### 상태 확인

| 목적 | 명령 |
|---|---|
| 실행 여부 | `docker ps -f name=voxelmip-agent` |
| 정지된 것 포함 | `docker ps -a -f name=voxelmip-agent` |
| CPU·메모리 사용량 | `docker stats voxelmip-agent` (Ctrl+C로 종료) |
| GPU 사용량 | `docker exec voxelmip-agent nvidia-smi` |
| sshd 접속 기록 | `docker logs -f voxelmip-agent` (Ctrl+C로 종료, 컨테이너 영향 없음) |
| 설정 점검 | `bash ~/voxelmip-docker/verify.sh` |

### 컨테이너 안에 들어가기

| 방법 | 명령 | 나오기 |
|---|---|---|
| 호스트에서 셸 열기 | `docker exec -it voxelmip-agent bash -l` | `exit` |
| Agent와 같은 방식 (SSH) | `ssh -i ~/.ssh/voxelmip_agent_ed25519 -p 8790 agent@10.100.1.45` | `exit` |

두 방법 모두 agent 사용자(root 아님)로 들어가며 Agent와 같은 제한이 적용된다.

**`docker attach`는 쓰지 않는다.** attach는 셸이 아니라 주 프로세스(sshd)의 로그 출력에 연결한다. 이 상태에서 Ctrl+C를 누르면 sshd가 종료되어 컨테이너가 재시작된다. 실수로 attach했으면 다른 터미널에서 attach 프로세스만 강제 종료한다.

```bash
pkill -9 -f "docker attach voxelmip-agent"   # SIGKILL은 컨테이너로 전달되지 않는다
```

### 시작, 정지, 재시작

| 목적 | 명령 | 홈 볼륨·작업 공간 |
|---|---|---|
| 재시작 (열린 SSH 세션과 실행 중인 학습이 끊김) | `docker restart voxelmip-agent` | 유지 |
| 정지 | `docker stop voxelmip-agent` | 유지 |
| 다시 시작 | `docker start voxelmip-agent` | 유지 |
| 설정을 바꿔 다시 만들기 | `docker rm -f voxelmip-agent && bash ~/voxelmip-docker/run.sh` | 유지 |

`run.sh`의 GPU, 포트, 자원 같은 설정은 컨테이너를 만들 때 정해진다. `run.sh`를 고쳤거나 환경 변수로 바꾸려면 다시 만들어야 한다. 예: `docker rm -f voxelmip-agent && GPUS=6,7 bash ~/voxelmip-docker/run.sh`

`docker stop`으로 정지하면 서버가 재부팅되어도 자동으로 시작되지 않는다. 그 외에는 `--restart unless-stopped` 설정으로 자동 시작된다.

### 이미지

| 목적 | 명령 |
|---|---|
| 이미지 확인 | `docker images voxelmip-agent` |
| 레이어별 크기 | `docker history voxelmip-agent:1` |
| 다시 빌드 | `cd ~/voxelmip-docker && docker build --build-arg AGENT_UID=$(id -u) --build-arg AGENT_GID=$(id -g) -t voxelmip-agent:1 . > build.log 2>&1` |
| 빌드 진행 확인 | `tail -f ~/voxelmip-docker/build.log` |
| 파일로 저장 (백업·다른 서버로 이동) | `docker save voxelmip-agent:1 \| gzip > voxelmip-agent_1.tar.gz` |
| 파일에서 불러오기 | `docker load < voxelmip-agent_1.tar.gz` |

빌드만으로는 실행 중인 컨테이너가 바뀌지 않는다. 빌드 후 "설정을 바꿔 다시 만들기"를 실행한다.

다시 빌드하면 이전 이미지는 이름 없는 이미지(`<none>`)로 남는다. 그러면 `docker images voxelmip-agent`로는 찾을 수 없으므로, 빌드 전에 ID를 기록해 두었다가 지운다.

```bash
old=$(docker images -q voxelmip-agent:1)    # 빌드 전에 이전 이미지 ID 기록
# ... 빌드, 컨테이너 다시 만들기 ...
docker image rm "$old"
```

`docker image prune`, `docker system prune`은 쓰지 않는다. 팀원의 이미지와 캐시까지 지워진다.

### Agent 홈 볼륨

`pip --user` 패키지, 셸 기록, SSH 호스트 키는 Docker 볼륨 `voxelmip-agent-home`에 있다.

| 목적 | 명령 |
|---|---|
| 볼륨 확인 | `docker volume inspect voxelmip-agent-home` |
| pip 패키지만 초기화 | `docker exec voxelmip-agent rm -rf /home/agent/.local` |
| 홈 전체 초기화 | `docker rm -f voxelmip-agent && docker volume rm voxelmip-agent-home && bash ~/voxelmip-docker/run.sh` |

홈 전체를 초기화하면 SSH 호스트 키가 새로 만들어진다. 이후 접속하는 PC에서 `ssh-keygen -R "[10.100.1.45]:8790"`으로 이전 호스트 키를 지워야 한다.

### 파일 주고받기

| 목적 | 명령 |
|---|---|
| 컨테이너 → 호스트 | `docker cp voxelmip-agent:/workspace/biteAssembly/<경로> <호스트 경로>` |
| 호스트 → 컨테이너 | 작업 공간 `/data1/hyunbincho/CODES/biteAssembly`에 바로 넣으면 컨테이너의 `/workspace/biteAssembly`에 보인다 |

### Agent 접속 관리

- 접속 차단: `~/voxelmip-docker/keys/authorized_keys`에서 해당 줄을 지우면 다음 접속부터 막힌다. 이미 열린 세션은 `docker restart voxelmip-agent`로 끊는다.
- 키 추가: 같은 파일에 한 줄씩 추가한다. `from="IP"`로 접속 PC를 제한한다.

### Agent 결과 가져오기

**호스트에서 작업 공간 안의 git 명령을 직접 실행하지 않는다.** 그 폴더의 `.git/config`(`core.fsmonitor`, hooks 등)는 Agent가 고칠 수 있어서, 실행하면 호스트 계정 권한으로 명령이 실행될 수 있다. 에디터로 그 폴더를 여는 것도 같은 이유로 피한다. 대신 git bundle 파일로 받는다.

```bash
# 1) 컨테이너 안에서 bundle을 만든다
docker exec voxelmip-agent git -C /workspace/biteAssembly bundle create /tmp/agent.bundle --all
# 2) bundle 파일만 호스트로 꺼낸다
docker cp voxelmip-agent:/tmp/agent.bundle ~/agent.bundle
# 3) 사람이 쓰는 별도 clone에서 fetch한다. bundle은 데이터 파일이라 Agent 설정이 실행되지 않는다
git fetch ~/agent.bundle 'refs/heads/*:refs/remotes/agent/*'
```

### 하지 말 것

| 명령 | 이유 |
|---|---|
| `sudo systemctl restart docker` | live-restore가 꺼져 있어 팀원 컨테이너가 모두 멈춘다 |
| `/etc/docker/daemon.json` 수정 | 서버의 모든 컨테이너에 적용된다 |
| 이름 없이 `docker stop $(docker ps -q)` 같은 일괄 명령 | 팀원 컨테이너까지 대상이 된다 |
| `docker image prune`, `docker system prune` | 팀원 이미지와 캐시가 지워진다 |
| `docker attach voxelmip-agent` | 위 "컨테이너 안에 들어가기" 참조 |
| `run.sh`에 `--privileged`, `-v /var/run/docker.sock:...` 추가 | 컨테이너에서 호스트 root를 얻을 수 있게 된다 |

## 주의

- 호스트의 `docker` 그룹 구성원은 호스트 root와 같은 권한을 가진다. Agent 키로는 호스트에 로그인할 수 없다.
- Docker가 연 포트는 ufw 규칙을 거치지 않는다. 접근 제한은 `authorized_keys`의 `from=`으로 한다.
- 이 서버의 `/`(Docker 이미지 저장 위치)는 사용률이 높다. 이미지를 다시 빌드한 뒤에는 이전 이미지를 ID로 지정해 지운다.
- 컨테이너는 인터넷과 사내망으로 나가는 연결이 허용되어 있다.
