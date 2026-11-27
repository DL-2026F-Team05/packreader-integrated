"""AI 1(이도현) OCR 연결.  원본: modules/food-package-ocr/ocr/ocr_engine.py (통합 레포에서는 고치지 않는다)

모델: PaddleOCR PP-OCRv5 (검출 PP-OCRv5_mobile_det, 인식 korean_PP-OCRv5_mobile_rec)
설정: AI 1 3주차 실험에서 가장 좋았던 기준 설정(A_기준). 설정을 바꾸려면 AI 1 레포의 ocr_engine.py 를 고친다.
설치: pip install -r requirements-team.txt  (paddlepaddle==3.2.0, paddleocr==3.7.0, AI 1 과 같은 버전)

AI 1 출력 {"lines": [{"text", "box", "poly", "confidence"}]} 을 packreader 의 TextBox 목록으로 바꾼다.
"""

from __future__ import annotations

import numpy as np

from ..schema import TextBox
from .base import ReadContext


def _auto_device() -> str:
    """paddlepaddle-gpu 가 깔려 있고 GPU 가 보이면 gpu:0, 아니면 cpu."""
    try:
        import paddle

        if paddle.device.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0:
            return "gpu:0"
    except Exception:
        pass
    return "cpu"


class AI1OCREngine:
    name = "ai1"
    supports_crops = True  # 영역 검출기가 생기면 잘라서 읽어도 된다
    ai2_engine = "paddle"  # AI 2 확신도 기준(preprocess.CONFIDENCE)에서 쓸 이름. AI 1 은 PaddleOCR 이다

    def __init__(self, device: str | None = None, min_confidence: float = 0.0):
        self.device = device  # None 이면 처음 불러올 때 정한다
        self.min_confidence = min_confidence
        self._engine = None

    def load(self):
        if self._engine is None:
            from ..modules import load

            ocr_engine = load("ai1")  # modules/food-package-ocr/ocr/ocr_engine.py
            self.device = self.device or _auto_device()
            self._engine = ocr_engine.OCREngine(device=self.device, min_confidence=self.min_confidence)
        return self._engine

    warmup = load

    def read(self, rgb: np.ndarray, ctx: ReadContext | None = None) -> list[TextBox]:
        engine = self.load()
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])  # AI 1 은 numpy 배열을 OpenCV(BGR)로 본다
        out: list[TextBox] = []
        for line in engine.run(bgr)["lines"]:
            text = str(line.get("text", "")).strip()
            if not text:
                continue
            pts = line.get("poly")
            if pts is None and line.get("box") is not None:
                x1, y1, x2, y2 = line["box"]
                pts = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
            conf = float(line.get("confidence", 0.0))
            out.append(
                TextBox(
                    text=text,
                    conf=min(1.0, max(0.0, conf)),
                    poly=[(float(x), float(y)) for x, y in pts] if pts is not None else None,
                )
            )
        return out
