#!/usr/bin/env bash
# 팀원 레포의 최신 main 을 modules/ 로 다시 받는다 (git subtree pull). 레포 맨 위에서:
#   bash scripts/sync_modules.sh                          # 세 레포 모두
#   bash scripts/sync_modules.sh package-info-extraction  # 하나만
# 받은 뒤에는 꼭 테스트:  python -m pytest -q  &&  python -m pytest -q modules/package-info-extraction/tests
# modules/ 안의 파일은 여기서 고치지 않는다. 고칠 게 있으면 원래 레포에서 고치고 다시 받는다.
set -euo pipefail
cd "$(dirname "$0")/.."

ORG="https://github.com/DL-2026F-Team05"
ALL=(food-package-ocr package-ocr-preprocessing package-info-extraction)
NAMES=("$@")
[ ${#NAMES[@]} -eq 0 ] && NAMES=("${ALL[@]}")

if ! git diff --quiet || ! git diff --cached --quiet; then
  echo "커밋하지 않은 변경이 있어요. 먼저 커밋하거나 git stash 하세요."
  exit 1
fi

for name in "${NAMES[@]}"; do
  case " ${ALL[*]} " in *" $name "*) ;; *) echo "모르는 모듈: $name (가능: ${ALL[*]})"; exit 1 ;; esac
  echo "== modules/$name ← $ORG/$name (main)"
  git subtree pull --prefix="modules/$name" "$ORG/$name.git" main -m "modules/$name: 팀원 레포 최신 반영"
done

echo
python -m packreader.modules || true
