#!/bin/zsh
set -eu
endpoint=http://127.0.0.1:18765/
volleytag_ready() {
  curl --noproxy '*' -fsS --max-time 4 "$endpoint" 2>/dev/null | grep -q 'Матчи VolleyTag'
}
if ! volleytag_ready; then
  ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=8 \
    -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
    -fNT -L 127.0.0.1:18765:127.0.0.1:18765 "${VOLLEYTAG_HOST:-mini-pc-tail}"
fi
if ! volleytag_ready; then
  echo "Очередь VolleyTag недоступна. Проверь подключение к мини-ПК и его веб-службу." >&2
  exit 1
fi
open "$endpoint"
