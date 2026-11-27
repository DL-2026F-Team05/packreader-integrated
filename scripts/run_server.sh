#!/usr/bin/env bash
# 팀 모듈 전체로 시연 서버 띄우기. 레포 맨 위에서:  bash scripts/run_server.sh
#   사진 → 배창현 전처리(ai2) → 이도현 OCR(ai1, PaddleOCR) → 이서영 정보 추출 → 박세준 안내 문장·TTS → 웹 데모
#
# 바꿀 수 있는 것 (환경 변수)
#   PORT=8000  HOST=0.0.0.0
#   PACK_PREPROCESS=ai2|basic   PACK_OCR=ai1|dummy|easyocr|paddle   PACK_OCR_DEVICE=cpu|gpu:0
#   PACK_TTS=edge,gtts (none 이면 브라우저 음성만)
# 다른 창에서 점검:  python scripts/smoke_test.py
set -euo pipefail
cd "$(dirname "$0")/.."

PY=python3
[ -x .venv/bin/python ] && PY=.venv/bin/python

export PACK_PREPROCESS="${PACK_PREPROCESS:-ai2}"
export PACK_OCR="${PACK_OCR:-ai1}"
export PACK_TTS="${PACK_TTS:-edge,gtts}"
export PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK="${PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK:-True}"  # 모델 서버 연결 확인 건너뛰기 (시작이 빨라짐)
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"

if [ "$PACK_OCR" = "ai1" ] && ! "$PY" -c "import paddleocr" 2>/dev/null; then
  echo "PaddleOCR 이 없어요. 먼저: $PY -m pip install -r requirements-team.txt  (또는 bash scripts/setup_server.sh)"
  exit 1
fi

echo "전처리=$PACK_PREPROCESS  OCR=$PACK_OCR  TTS=$PACK_TTS  →  http://$HOST:$PORT"
echo "처음 한 번은 OCR 모델을 내려받고 올리느라 20초쯤 걸려요. 끄려면 Ctrl+C"
exec "$PY" -m uvicorn app.main:app --host "$HOST" --port "$PORT"
