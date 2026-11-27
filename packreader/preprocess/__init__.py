"""품질 체크와 전처리.  담당: 배창현

두 가지 중 고른다 (PACK_PREPROCESS)
- basic (기본): packreader 기준선
  - quality.assess_quality: 선명도(라플라시안 분산), 밝기, 반사광 비율로 다시 찍기 여부 판정
  - enhance.enhance: 어두울 때 CLAHE 로 대비 올리기
- ai2: 배창현 전처리 모듈 (modules/package-ocr-preprocessing). ai2.AI2Preprocessor 가 AI 2 run_pipeline 을 부른다
  (품질 진단 → 명암·노이즈·확대 보정 → OCR → 확신도가 낮으면 회전·뒤집힘 확인 → 재촬영 판단)

두 방식 모두 enhance.join_dots(점 글씨 날짜의 점 이어 붙이기)는 그대로 쓴다.
첫 OCR 이 아무것도 못 읽었을 때 파이프라인이 다시 시도한다.
"""

from __future__ import annotations

from ..config import Config
from .enhance import dot_kernels, enhance, join_dots
from .quality import assess_quality


class BasicPreprocessor:
    """기준선. 파이프라인이 assess_quality·enhance 를 직접 부른다 (이 클래스는 이름표)."""

    name = "basic"


def get_preprocessor(cfg: Config):
    if cfg.preprocess_engine in ("", "basic", "none"):
        return BasicPreprocessor()
    if cfg.preprocess_engine == "ai2":
        from .ai2 import AI2Preprocessor

        return AI2Preprocessor()
    raise ValueError(f"알 수 없는 전처리: {cfg.preprocess_engine!r} (basic, ai2 중 하나)")


__all__ = ["assess_quality", "enhance", "join_dots", "dot_kernels", "get_preprocessor", "BasicPreprocessor"]
