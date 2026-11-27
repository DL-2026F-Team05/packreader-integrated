"""AI 2(배창현) 전처리 연결.  원본: modules/package-ocr-preprocessing/preprocessing (통합 레포에서는 고치지 않는다)

AI 2 의 run_pipeline 을 그대로 부른다 (AI 2 docs/interface.md 1-3, '실제 서비스에서 쓰는 흐름').
    품질 진단 → 추천 전처리 → OCR → 확신도가 낮으면 회전·뒤집힘 다시 확인 → 그래도 낮으면 재촬영 안내
OCR 은 packreader 에 설정한 엔진(PACK_OCR, 시연에서는 ai1)을 AI 2 가 받는 모양
`ocr(image_bgr) -> [{"text", "box", "score"}]` 으로 감싸서 넘긴다.

여기서 하는 일
- RGB(packreader) ↔ BGR(AI 2) 변환
- AI 2 진단 dict → packreader Quality (issues 는 packreader 이름으로, 원본은 raw_issues·metrics 에)
- AI 2 는 확대·회전으로 사진 크기를 바꿀 수 있어서 박스를 두 벌로 돌려준다
  - upright: OCR 이 실제로 읽은 (똑바로 세운) 사진 좌표. 정보 추출은 이걸로 한다 (줄 묶기가 맞으려면 글자가 가로여야 한다)
  - boxes: 불러온 사진 좌표로 되돌린 것. 결과의 boxes 로 나간다 (웹 데모 개발자 보기, 평가가 이 좌표를 쓴다)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from ..schema import Quality, TextBox

# AI 2 진단 이름 → packreader Quality.issues 이름
ISSUE_MAP = {"blurry": "blur", "dark": "dark", "too_dark": "dark", "too_far": "small"}


class OCRFailed(RuntimeError):
    """AI 2 가 부른 OCR 엔진에서 난 오류. 파이프라인은 'ocr' 단계 오류로 적는다."""


@dataclass
class _Call:
    shape: tuple[int, int]
    boxes: list[TextBox]
    result: list[dict]
    seconds: float
    image: np.ndarray | None = None  # 첫 호출만: AI 2 가 추천 전처리를 마친 사진 (회전 좌표 계산에 씀)


class _OCRBridge:
    """packreader OCR 엔진 → AI 2 가 받는 ocr(image_bgr) 함수.

    `engine` 속성은 AI 2 가 확신도 기준(preprocess.CONFIDENCE)을 고를 때 쓴다 (paddle | easyocr).
    """

    def __init__(self, engine, ctx):
        self.inner = engine
        self.ctx = ctx
        self.engine = ai2_engine_name(engine)
        self.calls: list[_Call] = []

    def __call__(self, bgr: np.ndarray) -> list[dict]:
        t0 = time.perf_counter()
        try:
            boxes = self.inner.read(np.ascontiguousarray(bgr[:, :, ::-1]), self.ctx)
        except Exception as exc:
            raise OCRFailed(f"{type(exc).__name__}: {exc}") from exc
        result = [
            {"text": b.text, "box": [[float(x), float(y)] for x, y in b.poly] if b.poly else None, "score": float(b.conf)}
            for b in boxes
        ]
        first = bgr if not self.calls else None  # 사진을 복사하지 않고 참조만 둔다
        self.calls.append(_Call(tuple(bgr.shape[:2]), boxes, result, time.perf_counter() - t0, first))
        return result

    @property
    def seconds(self) -> float:
        return sum(c.seconds for c in self.calls)


def ai2_engine_name(engine) -> str:
    """AI 2 확신도 기준표에서 쓸 엔진 이름. AI 2 는 PaddleOCR·EasyOCR 기준값만 갖고 있다."""
    named = getattr(engine, "ai2_engine", None)
    if named:
        return named
    return "easyocr" if getattr(engine, "name", "") == "easyocr" else "paddle"


@dataclass
class AI2Run:
    quality: Quality
    upright: list[TextBox]  # OCR 이 읽은 사진(전처리·회전 후) 좌표
    boxes: list[TextBox]  # 불러온 사진 좌표 (못 되돌리면 poly=None)
    ops: list[str]
    info: dict
    ocr_seconds: float
    total_seconds: float
    calls: int = 0
    notes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------- 좌표 되돌리기
def _close(a: np.ndarray, b: np.ndarray, tol: float = 2.0) -> bool:
    return a.shape == b.shape and float(np.mean(cv2.absdiff(a, b))) < tol


def find_offset(big: np.ndarray, small: np.ndarray) -> tuple[int, int] | None:
    """small 이 big 에서 잘라 낸 조각일 때 그 왼쪽 위 위치 (x0, y0). 못 찾으면 None.

    AI 2 의 crop_to_text 는 잘라 낸 위치를 알려 주지 않아서, 무늬가 가장 많은 작은 조각을 골라 큰 사진에서 찾는다.
    """
    H, W = big.shape[:2]
    h, w = small.shape[:2]
    if h > H or w > W:
        return None
    if (h, w) == (H, W):
        return (0, 0) if _close(big, small) else None
    gb = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)
    gs = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    ph, pw = min(96, h), min(96, w)
    best = (-1.0, 0, 0)
    for py in np.linspace(0, h - ph, 6).astype(int):
        for px in np.linspace(0, w - pw, 6).astype(int):
            s = float(gs[py:py + ph, px:px + pw].std())
            if s > best[0]:
                best = (s, int(py), int(px))
    _, py, px = best
    region = gb[py:py + (H - h) + ph, px:px + (W - w) + pw]
    res = cv2.matchTemplate(region, gs[py:py + ph, px:px + pw], cv2.TM_SQDIFF)
    x0, y0 = cv2.minMaxLoc(res)[2]
    if not _close(big[y0:y0 + h, x0:x0 + w], small):
        return None
    return int(x0), int(y0)


def rotation_matrix(w: int, h: int, degree: float) -> np.ndarray:
    """AI 2 preprocess.rotate_image 가 각도를 돌릴 때 쓰는 행렬 (캔버스를 넓혀서 돌림). 좌표 계산용으로 같은 식을 쓴다."""
    m = cv2.getRotationMatrix2D((w / 2, h / 2), -degree, 1)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    m[0, 2] += nw / 2 - w / 2
    m[1, 2] += nh / 2 - h / 2
    return m


def _rot90_back(x: float, y: float, rot: int, w: int, h: int) -> tuple[float, float]:
    """cv2.rotate 로 시계 방향 rot 도 돌린 사진의 점 → 돌리기 전 사진(가로 w, 세로 h)의 점"""
    if rot == 90:
        return y, h - x
    if rot == 180:
        return w - x, h - y
    return w - y, x  # 270


class AI2Preprocessor:
    name = "ai2"

    def __init__(self):
        self._pp = None  # AI 2 preprocess.py
        self._pl = None  # AI 2 pipeline.py

    def load(self):
        if self._pp is None:
            from ..modules import load

            self._pp = load("ai2", "preprocess")
            self._pl = load("ai2", "pipeline")
        return self._pp, self._pl

    warmup = load

    # ------------------------------------------------------------------ 진단
    def assess(self, rgb: np.ndarray) -> dict:
        """AI 2 assess_quality 원본 dict"""
        pp, _ = self.load()
        return pp.assess_quality(np.ascontiguousarray(rgb[:, :, ::-1]))

    def to_quality(self, q: dict, final: dict | None = None) -> Quality:
        """AI 2 진단(assess_quality) 또는 run_pipeline 의 quality → packreader Quality"""
        pp, _ = self.load()
        src = final or q
        metrics = {k: float(v) for k, v in (q.get("metrics") or {}).items() if isinstance(v, (int, float))}
        issues: list[str] = []
        for i in q.get("issues", []):
            if i in ISSUE_MAP and ISSUE_MAP[i] not in issues:
                issues.append(ISSUE_MAP[i])
        advice = src.get("advice") or None
        reason = next((k for k, v in pp.ADVICE.items() if v == advice), None) if advice else None
        brightness = metrics.get("brightness")
        return Quality(
            sharpness=metrics.get("sharpness"),
            brightness=round(brightness * 255, 2) if brightness is not None else None,  # packreader 는 0~255
            glare_ratio=metrics.get("glare_ratio"),
            issues=issues,
            retake=bool(src.get("retake")),
            retake_reason=reason,
            advice=advice,
            raw_issues=list(q.get("issues", [])),
            metrics=metrics,
            ocr_confidence=src.get("ocr_confidence"),
        )

    def recheck(self, quality: Quality, boxes: list[TextBox], engine) -> Quality:
        """OCR 을 다시 해서(점 글씨 이어 붙이기) 글자를 읽었을 때, AI 2 기준으로 '잘 안 읽힘' 재촬영을 다시 판단한다."""
        if quality.retake_reason != "low_confidence":
            return quality
        pp, pl = self.load()
        conf = pl.ocr_confidence([{"score": b.conf} for b in boxes])
        th = pp.CONFIDENCE.get(ai2_engine_name(engine), pp.CONFIDENCE["paddle"])
        update: dict = {"ocr_confidence": round(conf, 3)}
        if conf >= th["retake"]:
            update.update(retake=False, retake_reason=None, advice=None)
        return quality.model_copy(update=update)

    # ------------------------------------------------------------------ 진단 → 전처리 → OCR
    def run(self, rgb: np.ndarray, engine, ctx=None, quality: dict | None = None) -> AI2Run:
        """quality: assess() 결과를 이미 갖고 있으면 넘긴다 (다시 재지 않음)."""
        pp, pl = self.load()
        t0 = time.perf_counter()
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        q = quality if quality is not None else pp.assess_quality(bgr)
        ocr = _OCRBridge(engine, ctx)
        out = pl.run_pipeline(bgr, ocr, quality=q, return_image=True)
        final_img = out.pop("image", None)
        pre = dict(out.get("preprocess") or {})

        final_call = next((c for c in ocr.calls if c.result is out["ocr"]), ocr.calls[-1] if ocr.calls else None)
        upright = list(final_call.boxes) if final_call else []
        notes: list[str] = []
        if getattr(engine, "name", "") == "dummy":
            boxes = upright  # 가짜 OCR 은 사진과 상관없이 불러온 사진 좌표로 정답을 돌려준다
        else:
            boxes, note = self._map_back(upright, rgb.shape[:2], ocr, pre, final_img)
            if note:
                notes.append(note)

        rot = float(pre.get("rotation") or 0)
        ops = list(pre.get("steps") or [])
        if rot:
            ops.append(f"rotate{rot:g}")
        info = {**pre, "elapsed_sec": out.get("elapsed_sec"), "ocr_calls": len(ocr.calls)}
        if notes:
            info["notes"] = notes
        total = time.perf_counter() - t0
        return AI2Run(
            quality=self.to_quality(q, out.get("quality")),
            upright=upright,
            boxes=boxes,
            ops=ops,
            info=info,
            ocr_seconds=ocr.seconds,
            total_seconds=total,
            calls=len(ocr.calls),
            notes=notes,
        )

    def _map_back(self, upright, orig_hw, ocr: _OCRBridge, pre: dict, final_img) -> tuple[list[TextBox], str | None]:
        """OCR 이 읽은 사진 좌표 → 불러온 사진 좌표. 못 되돌리면 poly=None 으로 두고 이유를 돌려준다."""
        h0, w0 = orig_hw
        if not ocr.calls or not upright:
            return upright, None
        hp, wp = ocr.calls[0].shape  # 첫 OCR 은 추천 전처리(확대 등)만 거친 사진
        sx, sy = w0 / wp, h0 / hp
        rot = float(pre.get("rotation") or 0) % 360

        def scale_only(x, y):
            return x * sx, y * sy

        if rot == 0:
            point = scale_only
        elif rot in (90, 180, 270):
            def point(x, y):
                return scale_only(*_rot90_back(x, y, int(rot), wp, hp))
        else:
            pp, _ = self.load()
            processed = ocr.calls[0].image
            if processed is None or final_img is None:
                return [b.model_copy(update={"poly": None}) for b in upright], "좌표를 되돌리지 못함(사진 없음)"
            rotated = pp.rotate_image(processed, rot)  # AI 2 fix_rotation 이 자르기 전 사진
            off = find_offset(rotated, final_img)
            if off is None:
                return [b.model_copy(update={"poly": None}) for b in upright], "좌표를 되돌리지 못함(잘라 낸 위치를 못 찾음)"
            inv = cv2.invertAffineTransform(rotation_matrix(wp, hp, rot))
            x0, y0 = off

            def point(x, y):
                px = inv[0, 0] * (x + x0) + inv[0, 1] * (y + y0) + inv[0, 2]
                py = inv[1, 0] * (x + x0) + inv[1, 1] * (y + y0) + inv[1, 2]
                return scale_only(px, py)

        out = []
        for b in upright:
            if not b.poly:
                out.append(b)
                continue
            pts = [point(float(x), float(y)) for x, y in b.poly]
            pts = [(round(min(max(x, 0.0), w0), 1), round(min(max(y, 0.0), h0), 1)) for x, y in pts]
            out.append(b.model_copy(update={"poly": pts}))
        return out, None
