# VoxelMIP Agent 작업용 이미지
# - 컨테이너 사용자는 root가 아닌 agent이며 sudo가 없다. UID/GID는 호스트 계정과 맞춰 빌드한다:
#     docker build --build-arg AGENT_UID=$(id -u) --build-arg AGENT_GID=$(id -g) -t voxelmip-agent:1 .
# - sshd도 agent 권한으로 2222번에서 실행한다.
# - torch 등 기본 패키지는 시스템 Python에 설치되어 agent가 바꿀 수 없다.
#   agent의 pip install은 자동으로 ~/.local(홈 볼륨)에 설치된다.
FROM nvidia/cuda:12.6.3-base-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    TZ=Asia/Seoul \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      python3 python3-pip python3-venv python3-dev build-essential \
      openssh-server git tmux htop less nano vim-tiny curl wget ca-certificates \
      rsync procps tzdata libturbojpeg unzip \
 && rm -rf /var/lib/apt/lists/* \
 && rm -f /etc/ssh/ssh_host_* \
 && ln -sf /usr/bin/python3 /usr/local/bin/python

COPY requirements.txt /opt/voxelmip/requirements.txt
RUN python3 -m pip install --upgrade pip \
 && python3 -m pip install --extra-index-url https://download.pytorch.org/whl/cu126 \
      -r /opt/voxelmip/requirements.txt

ARG AGENT_UID=1002
ARG AGENT_GID=1002
RUN groupadd -g ${AGENT_GID} agent \
 && useradd -m -u ${AGENT_UID} -g ${AGENT_GID} -s /bin/bash agent \
 && usermod -p '*' agent \
 && mkdir -p /workspace /etc/agent \
 && chown agent:agent /workspace \
 && git config --system user.name "voxelmip-agent" \
 && git config --system user.email "voxelmip-agent@localhost" \
 && git config --system init.defaultBranch main

# setuid/setgid 비트 제거 (no-new-privileges와 별도로 한 번 더 차단)
RUN find / -xdev -type f -perm /6000 -exec chmod a-s {} + \
 && test -z "$(find / -xdev -type f -perm /6000)"

COPY sshd_config /etc/ssh/sshd_config
COPY entrypoint.sh /usr/local/bin/entrypoint.sh
COPY profile.sh /etc/profile.d/voxelmip.sh
RUN chmod 644 /etc/ssh/sshd_config /etc/profile.d/voxelmip.sh \
 && chmod 755 /usr/local/bin/entrypoint.sh

USER agent
WORKDIR /workspace
EXPOSE 2222
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
