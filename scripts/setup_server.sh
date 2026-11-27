#!/usr/bin/env bash
# 시연 서버 설치 (리눅스·맥·코랩 터미널). 레포 맨 위에서:  bash scripts/setup_server.sh
# 가상환경 .venv 를 만들고 기본 + 팀 모듈(PaddleOCR) + TTS 패키지를 설치한 뒤 테스트를 돌린다.
#   PY=python3.12 bash scripts/setup_server.sh   # 파이썬을 골라서
#   NO_VENV=1 bash scripts/setup_server.sh       # 가상환경 없이 지금 파이썬에 (코랩)
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PY:-python3}"
"$PY" -c 'import sys; assert sys.version_info >= (3, 10), "파이썬 3.10 이상이 필요해요"'

if [ -z "${NO_VENV:-}" ]; then
  [ -x .venv/bin/python ] || "$PY" -m venv .venv
  PY=.venv/bin/python
fi

"$PY" -m pip install -q --upgrade pip
"$PY" -m pip install -q -r requirements.txt -r requirements-dev.txt
"$PY" -m pip install -q -r requirements-team.txt   # AI 1 PaddleOCR (시간이 좀 걸린다)
"$PY" -m pip install -q -r requirements-tts.txt     # 서버 음성 edge-tts·gTTS (인터넷 필요). 안 되면 브라우저 음성으로 읽는다

echo
echo "[모듈 확인]"
"$PY" -m packreader.modules
echo
echo "[테스트]"
"$PY" -m pytest -q -p no:cacheprovider
echo
echo "설치 끝. 서버 띄우기:  bash scripts/run_server.sh"
