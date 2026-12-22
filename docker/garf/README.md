# GARF Agent 컨테이너 (T-022)

팀 공용 딥러닝 서버(10.100.1.45)에서 Agent가 SSH로 접속해 GARF 학습·평가를 하도록 만든 컨테이너다. 보안 구조는 [VoxelMIP 컨테이너](../voxelmip/README.md)와 같다. 이 문서는 GARF에서 달라진 점과 45번 설치 절차를 적는다. Docker 일상 명령(상태 확인, 재시작, 이미지 정리, 결과 가져오기, 하지 말 것)은 VoxelMIP README의 해당 절을 따르되 이름을 `garf-agent`, 폴더를 `~/garf-docker`, 포트를 8791로 바꿔 읽는다.

업무 기록: [TASK](../../tasks/T-022/TASK.md) · [STATUS](../../tasks/T-022/STATUS.md) · [RESULTS](../../tasks/T-022/RESULTS.md)

## 구성

| 파일 | 역할 |
|---|---|
| `Dockerfile` | `nvidia/cuda:12.8.1-base-ubuntu24.04`. 시스템 Python 3.12에 GARF 고정 버전을 설치한다. 빌드 중 import와 버전을 확인한다 |
| `requirements.txt` | `GARF/env/pip_freeze.txt`(47번 conda `garf`)와 같은 버전. packaging·setuptools·wheel만 뺐다 |
| `sshd_config`, `entrypoint.sh` | VoxelMIP와 같다. agent 권한 sshd, 키 인증만 허용 |
| `profile.sh` | 로그인 환경. `WANDB_MODE=disabled`, `MPLBACKEND=Agg` 추가 |
| `run.sh` | 보안 옵션을 적용해 컨테이너를 실행한다 |
| `verify.sh` | 보안 설정, 데이터 권한, GARF 의존성, GPU별 연산을 점검한다 |
| `.dockerignore` | `keys/`와 로그가 빌드 컨텍스트에 들어가지 않게 한다 |

주요 버전: torch 2.8.0+cu128, torchvision 0.23.0, flash-attn 2.8.3, pytorch3d 0.7.8, spconv-cu126 2.3.8, torch-scatter 2.1.2, torch-cluster 1.6.3, lightning 2.6.0. wandb와 mitsuba는 설치하지 않는다.

## VoxelMIP 컨테이너와 다른 점

| 항목 | VoxelMIP | GARF |
|---|---|---|
| 이미지·컨테이너 | `voxelmip-agent:1` · `voxelmip-agent` | `garf-agent:1` · `garf-agent` |
| 베이스 | CUDA 12.6 · Ubuntu 22.04 · Python 3.10 | CUDA 12.8 · Ubuntu 24.04 · Python 3.12 |
| SSH 포트 · 네트워크 · 홈 볼륨 | 8790 · `voxelmip-net` · `voxelmip-agent-home` | 8791 · `garf-net` · `garf-agent-home` |
| 스크립트·키 위치 | `~/voxelmip-docker/` | `~/garf-docker/` |
| 원본 data 연결 | `data/` 전체를 읽기 전용 | `data/`의 최상위 항목(스캔 폴더, `eda_out` 등)을 하나씩 읽기 전용 |
| 캐시 연결 | `VoxelMIP/runs/{surface-v1,contact-flow-v1}` 읽기 전용 | 없음 |
| GPU · CPU · 메모리 · shm | 2,3 · 32 · 256 GiB · 16 GiB | 같음 (GPU 공유, **동시 학습 금지**) |

### 데이터 연결 방식

GARF 코드(`bitedata`, `GARF/make_contact_labels.py`, `GARF/train_bite.py`)는 점 데이터를 `data/points/v1`, 접촉 라벨을 `data/garf/contact_v1`에 쓰고 읽는다. 경로가 코드에 고정되어 있고 연구 코드는 고치지 않는다. 그래서 `run.sh`는 원본 `$REF/data`의 최상위 항목을 `/workspace/biteAssembly/data/<항목>`에 하나씩 읽기 전용으로 연결한다. `data/points`, `data/garf`는 작업 공간에 생기며 `.gitignore`의 `data/*`로 Git에서 제외된다.

- 원본 데이터 폴더에는 아무것도 쓰지 않는다. 연결 지점용 빈 폴더는 작업 공간 `$WS/data/<항목>`에 만든다.
- 원본에 `points`나 `garf`라는 항목이 있으면 `run.sh`가 멈춘다.
- 원본 data에 최상위 항목을 새로 추가하면 컨테이너를 다시 만들어야 보인다.

## 45번 설치 절차 (E002, 사용자 수행)

모든 명령은 10.100.1.45에 hyunbincho로 로그인해서 실행한다. **명령에는 항상 이름(`garf-agent`)을 지정하고, Docker 데몬 설정은 바꾸지 않는다.**

### 1. 빌드 전 확인

```bash
df -h / /data1                                  # 12/22 관측: / 91% 사용, 78 GB 남음
docker info -f '{{.DockerRootDir}}'             # 이미지가 저장되는 디스크 확인
docker ps -a -f name=garf-agent                 # 같은 이름이 없어야 한다
docker images garf-agent
```

- 이미지 크기 목표는 15 GB 이하다. 160번 사전 시험(12/22)에서 레이어 합계는 10.1 GB였다(pip 9.3 GB, apt 0.65 GB, 베이스 0.3 GB). 빌드 캐시도 같은 크기만큼 생긴다. 160번(Docker 29, containerd 저장소)은 압축본까지 더해 15.0 GB로 표시했다. 45번(Docker 24)은 약 10 GB로 보일 것으로 예상하지만 실측해야 한다. 빌드에는 약 13분 걸렸다. 자세한 결과는 [RESULTS](../../tasks/T-022/RESULTS.md)의 E001을 본다.
- 남은 용량이 빠듯하면 빌드 전에 사용자와 확인한다. 팀원 이미지에 영향이 있는 `docker image prune`, `docker system prune`은 쓰지 않는다.

### 2. 파일 배치

```bash
mkdir -p ~/garf-docker/keys
# Host 저장소의 docker/garf/ 파일들을 ~/garf-docker/로 복사한다 (작업 공간이 아니라 Agent가 쓸 수 없는 위치)
chmod 700 ~/garf-docker/keys
```

`keys/authorized_keys`에는 Agent 공개키를 접속 IP 제한과 함께 한 줄로 넣는다. VoxelMIP 키를 다시 써도 되고, 따로 만들어도 된다.

```
from="10.100.16.45",no-port-forwarding,no-agent-forwarding,no-X11-forwarding,no-user-rc ssh-ed25519 AAAA... garf-agent
```

### 3. 빌드

빌드 중 인터넷에서 베이스 이미지와 pip 패키지(약 10 GB)를 받는다.

```bash
cd ~/garf-docker
docker build --build-arg AGENT_UID=$(id -u) --build-arg AGENT_GID=$(id -g) -t garf-agent:1 . > build.log 2>&1
tail -5 build.log                              # 마지막에 "import OK | torch 2.8.0+cu128 ..."가 보여야 한다
docker images garf-agent                       # 크기 기록
docker history garf-agent:1 | head            # 레이어별 크기
```

### 4. 실행과 점검

```bash
bash ~/garf-docker/run.sh                      # garf-net이 없으면 만들고 컨테이너를 실행한다
bash ~/garf-docker/verify.sh                   # 보안·데이터·의존성·GPU별 연산 점검
```

- `run.sh`는 GPU 2·3번에서 돌고 있는 작업이 있으면 경고를 낸다. VoxelMIP와 동시에 학습하지 않는다.
- `verify.sh`의 인터넷 항목은 기본으로 건너뛴다. 컨테이너 인터넷 사용이 승인된 뒤 `CHECK_NET=1 bash ~/garf-docker/verify.sh`로 확인한다.
- flash-attn 검사는 compute capability 8.0 이상에서만 판정한다. A6000(8.6)에서는 SDPA와 결과를 비교한다.

### 5. 보고할 것

`build.log` 마지막 20줄, `docker images garf-agent`의 크기, `verify.sh` 전체 출력, 빌드 전후 `df -h /`.

### 접속

```bash
ssh -i ~/.ssh/<Agent 키> -p 8791 agent@10.100.1.45
```

## 작업 공간 코드 갱신 (미정, E002 착수 시 결정)

45번 작업 공간 `/data1/hyunbincho/CODES/biteAssembly`는 `d1aa08e`라서 GARF 연구 코드와 `bitedata`가 Host보다 오래됐다. 이 폴더는 `voxelmip-agent`와 같이 쓴다.

| 방법 | 장점 | 주의 |
|---|---|---|
| A. 호스트에서 사람이 쓰는 별도 clone을 갱신한 뒤 rsync로 작업 공간에 복사 | 작업 공간의 `.git/config`를 실행하지 않는다 (VoxelMIP README 권장) | 복사 대상 경로를 GARF·bitedata·align·meditmesh로 한정하고, `data/`·`runs/`는 제외한다 |
| B. 컨테이너 안에서 agent가 `git pull` | 간단하다 | 컨테이너 인터넷 사용 승인이 필요하다. `.git/config`에 토큰을 두지 않으므로 공개 저장소가 아니면 인증 방법이 없다 |
| C. Host에서 git bundle을 만들어 전달하고 컨테이너에서 fetch | 인터넷·토큰이 필요 없다 | bundle 전달 경로가 필요하다 |

어느 방법이든 **호스트에서 작업 공간 안의 git 명령을 직접 실행하지 않는다**(VoxelMIP README "Agent 결과 가져오기" 참조). VoxelMIP 실행 중에는 갱신하지 않는다.

GARF upstream(ai4ce/GARF, GPL-3.0)은 commit 8c123c5를 작업 공간 `GARF/upstream/`에 받는다. Git 제외 경로(`*/upstream/`)이고, 이미지에는 넣지 않는다.

## 이후 단계 (각각 승인 필요)

| 단계 | 내용 | 필요한 승인 |
|---|---|---|
| E002 | 45번 빌드·실행·`verify.sh` | 사용자 수행 |
| E003 | 점 데이터·접촉 라벨 재생성과 46번 대조, 공개 가중치(gdown), E006 체크포인트 | 컨테이너 인터넷 사용, 46번 체크포인트 복사 |
| E004 | 설치 스크립트 7단계 검사를 GPU마다, `GARF/check_bite.py`, 2-GPU 학습 기동 | — |
| E005 | E006 체크포인트 val 428건 full/cut 재현, 약 100단계 짧은 학습 | — |
| — | 총괄 읽기 전용 조회에 8791 포트 추가 | 별도 승인 |

E003 명령 예 (컨테이너 안, `/workspace/biteAssembly`):

```bash
python -m bitedata.extract_points --workers 16          # data/points/v1
python GARF/make_contact_labels.py --workers 16         # data/garf/contact_v1
```

test 세트는 쓰지 않는다. 본 학습은 이 업무 범위가 아니다.

## 주의

- 호스트의 `docker` 그룹 구성원은 호스트 root와 같은 권한을 가진다. Agent 키로는 호스트에 로그인할 수 없다.
- Docker가 연 포트는 ufw 규칙을 거치지 않는다. 접근 제한은 `authorized_keys`의 `from=`으로 한다.
- 빌드 캐시 정리는 이 이미지에 한한다. `docker buildx du --verbose`로 생성 시각과 설명을 보고 이번 빌드 것만 확인한 뒤 `docker builder prune -f --filter id=<ID>`로 하나씩 지운다. 공용 서버에서 `docker builder prune -a`는 팀원 캐시도 지우므로 쓰지 않는다.
- 다시 빌드하면 이전 이미지는 `<none>`으로 남는다. 빌드 전에 `old=$(docker images -q garf-agent:1)`로 ID를 기록해 두었다가 `docker image rm "$old"`로 지운다.
- 데이터·가중치·예측·로그는 Git에 넣지 않는다. 컨테이너에서 push하지 않는다.
