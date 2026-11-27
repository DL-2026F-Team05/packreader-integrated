@echo off
chcp 65001 >nul
rem 팀원 레포의 최신 main 을 modules\ 로 다시 받는다 (git subtree pull). 더블클릭하거나:
rem   scripts\sync_modules.bat                          (세 레포 모두)
rem   scripts\sync_modules.bat package-info-extraction  (하나만)
rem 받은 뒤에는 꼭 테스트: python -m pytest -q
cd /d "%~dp0\.."

git diff --quiet
if errorlevel 1 goto :dirty
git diff --cached --quiet
if errorlevel 1 goto :dirty

set "NAMES=%*"
if "%NAMES%"=="" set "NAMES=food-package-ocr package-ocr-preprocessing package-info-extraction"

for %%N in (%NAMES%) do (
  echo == modules\%%N
  git subtree pull --prefix=modules/%%N https://github.com/DL-2026F-Team05/%%N.git main -m "modules/%%N: 팀원 레포 최신 반영"
  if errorlevel 1 goto :fail
)
echo.
echo 끝. 테스트: python -m pytest -q
pause
exit /b 0

:dirty
echo 커밋하지 않은 변경이 있어요. 먼저 커밋하거나 git stash 하세요.
pause
exit /b 1

:fail
echo 받다가 실패했어요. 위 메시지를 확인하세요 (충돌이면 해결 후 커밋).
pause
exit /b 1
