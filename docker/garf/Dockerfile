# GARF Agent 학습용 이미지 (T-022). 보안 구조는 docker/voxelmip/Dockerfile과 같다.
# - 컨테이너 사용자는 root가 아닌 agent이며 sudo가 없다. UID/GID는 호스트 계정과 맞춰 빌드한다:
#     docker build --build-arg AGENT_UID=$(id -u) --build-arg AGENT_GID=$(id -g) -t garf-agent:1 .
# - sshd도 agent 권한으로 2222번에서 실행한다.
# - torch, flash-attn, spconv, pytorch3d, torch-scatter 등은 시스템 Python 3.12에 설치되어 agent가 바꿀 수 없다.
#   agent의 pip install은 자동으로 ~/.local(홈 볼륨)에 설치된다.
# - CUDA 런타임은 torch가 받는 nvidia-* wheel에 들어 있다. 베이스는 드라이버 연결만 하는 base 이미지를 쓴다.
FROM nvidia/cuda:12.8.1-base-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    TZ=Asia/Seoul \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# build-essential, python3-dev: triton(torch.compile)이 실행 중에 C 확장을 컴파일한다
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      python3 python3-pip python3-venv python3-dev build-essential \
      openssh-server git tmux htop less nano vim-tiny curl wget ca-certificates \
      rsync procps tzdata unzip \
 && rm -rf /var/lib/apt/lists/* \
 && rm -f /etc/ssh/ssh_host_* \
 && ln -sf /usr/bin/python3 /usr/local/bin/python

# Ubuntu 24.04는 시스템 Python에 pip 설치를 막는다(PEP 668). 빌드할 때만 허용하고,
# 끝나면 표시 파일을 지워 agent의 pip install이 ~/.local로 가게 한다(시스템 폴더는 읽기 전용이라 쓸 수 없음).
COPY requirements.txt /opt/garf/requirements.txt
RUN PIP_BREAK_SYSTEM_PACKAGES=1 python3 -m pip install -r /opt/garf/requirements.txt \
 && PIP_BREAK_SYSTEM_PACKAGES=1 python3 -m pip check \
 && rm -f /usr/lib/python3.12/EXTERNALLY-MANAGED

# GPU 없이 확인할 수 있는 범위: 버전과 import (GPU 연산은 verify.sh에서 확인)
RUN python3 -W ignore -c "import torch, torchvision, torch_scatter, torch_cluster, spconv.pytorch, pytorch3d, flash_attn, lightning, hydra, omegaconf, peft, diffusers, timm, transformers, trimesh, h5py, scipy, pandas, lz4, gdown; \
assert torch.__version__ == '2.8.0+cu128', torch.__version__; \
assert torch.version.cuda == '12.8', torch.version.cuda; \
assert flash_attn.__version__ == '2.8.3', flash_attn.__version__; \
print('import OK | torch', torch.__version__, '| flash_attn', flash_attn.__version__, '| pytorch3d', pytorch3d.__version__)"

# Ubuntu 24.04 이미지에 있는 ubuntu 계정(UID 1000)은 호스트 UID와 겹칠 수 있어 지운다
ARG AGENT_UID=1002
ARG AGENT_GID=1002
RUN (userdel -r ubuntu 2>/dev/null || true) \
 && (getent group ubuntu >/dev/null && groupdel ubuntu || true) \
 && groupadd -g ${AGENT_GID} agent \
 && useradd -m -u ${AGENT_UID} -g ${AGENT_GID} -s /bin/bash agent \
 && usermod -p '*' agent \
 && mkdir -p /workspace /etc/agent \
 && chown agent:agent /workspace \
 && git config --system user.name "garf-agent" \
 && git config --system user.email "garf-agent@localhost" \
 && git config --system init.defaultBranch main

# setuid/setgid 비트 제거 (no-new-privileges와 별도로 한 번 더 차단)
RUN find / -xdev -type f -perm /6000 -exec chmod a-s {} + \
 && test -z "$(find / -xdev -type f -perm /6000)"

COPY sshd_config /etc/ssh/sshd_config
COPY entrypoint.sh /usr/local/bin/entrypoint.sh
COPY profile.sh /etc/profile.d/garf.sh
RUN chmod 644 /etc/ssh/sshd_config /etc/profile.d/garf.sh \
 && chmod 755 /usr/local/bin/entrypoint.sh

USER agent
WORKDIR /workspace
EXPOSE 2222
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
