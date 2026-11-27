@echo off
chcp 65001 >nul
cd /d "%~dp0"
title 패키지 읽어주기 데모 (팀 통합)

rem 사용법
rem   run_local.bat         팀 모듈 전체: 배창현 전처리(ai2) + 이도현 OCR(ai1, PaddleOCR) + 이서영 정보 추출 + 안내 문장·TTS
rem   run_local.bat dummy   가짜 OCR: 설치가 빠르고, 합성 샘플 사진만 읽힌다
set "MODE=%~1"
if "%MODE%"=="" set "MODE=team"

rem 파이썬 찾기 (python 또는 py)
set "PY="
python -c "import sys" >nul 2>nul && set "PY=python"
if not defined PY py -3 -c "import sys" >nul 2>nul && set "PY=py -3"
if not defined PY (
  echo [오류] 파이썬이 없어요. https://www.python.org/downloads/ 에서 설치할 때 Add python.exe to PATH 를 체크해 주세요.
  pause
  exit /b 1
)

%PY% -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)"
if errorlevel 1 (
  echo [오류] 파이썬 3.10 이상이 필요해요. 지금 버전:
  %PY% --version
  pause
  exit /b 1
)

rem 이 폴더 안에 가상환경 .venv 를 만든다 (처음 한 번, 몇 분 걸림)
if not exist .venv\Scripts\python.exe (
  echo 처음 실행이라 가상환경을 만들고 패키지를 설치해요. 몇 분 걸려요.
  %PY% -m venv .venv
  if errorlevel 1 goto :fail
)
set "VPY=.venv\Scripts\python.exe"
%VPY% -m pip install -q --disable-pip-version-check -r requirements.txt -r requirements-dev.txt -r requirements-tts.txt
if errorlevel 1 goto :fail

if /i "%MODE%"=="team" (
  echo PaddleOCR 설치 확인 중. 처음엔 몇 분 걸려요.
  %VPY% -m pip install -q --disable-pip-version-check -r requirements-team.txt
  if errorlevel 1 (
    echo [주의] PaddleOCR 설치에 실패해서 가짜 OCR 로 띄워요. 파이썬 3.10~3.13 인지 확인해 주세요.
    set "MODE=dummy"
  )
)

echo.
echo [1/2] 테스트
%VPY% -m pytest -q -p no:cacheprovider

if not defined PACK_TTS set "PACK_TTS=edge,gtts"
if /i "%MODE%"=="team" (
  set "PACK_PREPROCESS=ai2"
  set "PACK_OCR=ai1"
  set "PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True"
)
echo.
echo [2/2] 웹 데모 (%MODE%): 잠시 뒤 브라우저가 열려요. 샘플 사진을 눌러 보세요.
echo       팀 모듈은 처음 한 번 OCR 모델을 내려받느라 20초쯤 걸려요. 끝내려면 이 창을 닫으면 돼요.
start "" /min cmd /c "timeout /t 6 >nul & start http://localhost:8000"
%VPY% -m uvicorn app.main:app --host 127.0.0.1 --port 8000
pause
exit /b 0

:fail
echo.
echo [오류] 설치에 실패했어요. 이 창의 메시지를 Claude 에게 알려 주세요.
pause
exit /b 1
