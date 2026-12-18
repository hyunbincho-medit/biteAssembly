#!/bin/bash
# 컨테이너 시작: 호스트 키를 홈 볼륨에 한 번만 만들고 sshd를 foreground로 실행한다.
set -euo pipefail
umask 077
keydir=/home/agent/.sshd
mkdir -p "$keydir"
if [ ! -f "$keydir/ssh_host_ed25519_key" ]; then
    ssh-keygen -q -t ed25519 -N '' -f "$keydir/ssh_host_ed25519_key"
fi
if [ ! -r /etc/agent/authorized_keys ]; then
    echo "authorized_keys가 마운트되지 않았습니다: /etc/agent/authorized_keys" >&2
    exit 1
fi
exec /usr/sbin/sshd -D -e -f /etc/ssh/sshd_config
