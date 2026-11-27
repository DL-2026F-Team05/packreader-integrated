"""팀원 레포(modules/)를 packreader 에 연결한다.  담당: 박세준

modules/ 아래 세 폴더는 팀원 레포를 git subtree 로 그대로 넣은 것이다. 통합 레포에서는 고치지 않는다.
팀원 레포가 바뀌면 `bash scripts/sync_modules.sh` 로 다시 받는다 (docs/integration.md).

| 키 | 폴더 | 담당 | packreader 에서 쓰는 것 |
|---|---|---|---|
| ai1 | modules/food-package-ocr/ocr | 이도현 | `ocr_engine.OCREngine` (PaddleOCR PP-OCRv5) → `ocr/ai1_engine.py` |
| ai2 | modules/package-ocr-preprocessing/preprocessing | 배창현 | `preprocess.assess_quality`, `pipeline.run_pipeline` → `preprocess/ai2.py` |
| ai3 | modules/package-info-extraction | 이서영 | `extraction` 패키지 (`extract_fields`, `assess_risk`) → `extract/__init__.py` |

    python -m packreader.modules      # 세 모듈이 제대로 불러와지는지, 어느 커밋이 들어와 있는지
"""

from __future__ import annotations

import importlib
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

from .config import REPO_ROOT

MODULES_DIR = REPO_ROOT / "modules"


@dataclass(frozen=True)
class TeamModule:
    key: str
    repo: str  # 원래 레포 이름 (github.com/DL-2026F-Team05/<repo>)
    owner: str
    role: str
    path: Path  # sys.path 에 넣는 폴더
    entry: str  # 대표 모듈 이름 (불러와지는지 확인할 때 씀)

    @property
    def folder(self) -> Path:
        return MODULES_DIR / self.repo

    @property
    def url(self) -> str:
        return f"https://github.com/DL-2026F-Team05/{self.repo}"


TEAM: dict[str, TeamModule] = {
    "ai1": TeamModule("ai1", "food-package-ocr", "이도현", "OCR", MODULES_DIR / "food-package-ocr" / "ocr", "ocr_engine"),
    "ai2": TeamModule(
        "ai2", "package-ocr-preprocessing", "배창현", "전처리",
        MODULES_DIR / "package-ocr-preprocessing" / "preprocessing", "preprocess",
    ),
    "ai3": TeamModule("ai3", "package-info-extraction", "이서영", "정보 추출", MODULES_DIR / "package-info-extraction", "extraction"),
}


def use(key: str) -> TeamModule:
    """팀원 모듈 폴더를 sys.path 맨 앞에 넣는다 (팀원 문서에 적힌 import 방식을 그대로 쓰려고)."""
    mod = TEAM[key]
    if not mod.path.is_dir():
        raise ModuleNotFoundError(
            f"{mod.repo}({mod.owner}) 폴더가 없어요: {mod.path}. 통합 레포를 다시 받거나 scripts/sync_modules.sh 를 실행하세요."
        )
    p = str(mod.path)
    if p not in sys.path:
        sys.path.insert(0, p)
    return mod


def load(key: str, name: str | None = None) -> ModuleType:
    """use() 한 뒤 모듈을 불러온다. load("ai2", "pipeline") → AI 2 의 pipeline.py"""
    use(key)
    return importlib.import_module(name or TEAM[key].entry)


def subtree_commit(mod: TeamModule) -> str | None:
    """modules/<repo> 에 마지막으로 합친 팀원 레포 커밋 (git subtree 기록). git 이 없으면 None."""
    try:
        out = subprocess.run(
            ["git", "log", "-1", "--format=%B", "--grep", f"git-subtree-dir: modules/{mod.repo}$"],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=5,
        ).stdout
    except Exception:
        return None
    for line in out.splitlines():
        if line.startswith("git-subtree-split:"):
            return line.split(":", 1)[1].strip()[:7]
    return None


def status(check_import: bool = True) -> list[dict]:
    """세 모듈의 상태. 웹 데모 /api/health 와 `python -m packreader.modules` 에서 쓴다."""
    out = []
    for mod in TEAM.values():
        row = {"key": mod.key, "repo": mod.repo, "owner": mod.owner, "role": mod.role, "present": mod.path.is_dir()}
        if check_import and row["present"]:
            try:
                load(mod.key)
                row["import"] = "ok"
            except Exception as exc:  # 예: AI 1 은 paddleocr 를 쓸 때 불러오므로 여기서는 보통 ok
                row["import"] = f"{type(exc).__name__}: {exc}"
        out.append(row)
    return out


def main() -> None:
    print("팀원 모듈 (modules/)")
    for row, mod in zip(status(), TEAM.values()):
        commit = subtree_commit(mod) or "?"
        mark = "ok" if row.get("import") == "ok" else row.get("import", "폴더 없음")
        print(f"  {mod.key}  {mod.repo:<27} 커밋 {commit}  불러오기: {mark}  ({mod.role}, {mod.owner})")
    try:
        import paddleocr  # noqa: F401

        print("PaddleOCR: 설치됨 (PACK_OCR=ai1 사용 가능)")
    except ImportError:
        print("PaddleOCR: 없음 → pip install -r requirements-team.txt (PACK_OCR=ai1 에 필요)")


if __name__ == "__main__":
    main()
