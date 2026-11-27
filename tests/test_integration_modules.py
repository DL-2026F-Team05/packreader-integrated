"""통합: 팀원 모듈(modules/)이 packreader 에 제대로 붙는지.  담당: 박세준

- 세 모듈이 불러와지고, packreader.extract 가 이서영 extraction 모듈을 쓰는지
- AI 1 OCR 어댑터: AI 1 출력(lines)을 TextBox 로 바꾸는지 (PaddleOCR 없이 가짜 ocr_engine 으로)
- AI 2 전처리 어댑터: 진단 → Quality, 회전·확대한 사진의 박스를 원래 사진 좌표로 되돌리는지
  색 블록을 찾는 가짜 OCR 을 쓴다. 빨강 오른쪽에 파랑이 있으면 '똑바로'라고 보고 신뢰도를 높게 준다
  → AI 2 run_pipeline 이 실제로 방향을 고치고, 어댑터가 좌표를 되돌린다
- 파이프라인: AI 2 + 가짜 OCR 로 끝까지, AI 2·OCR 이 실패해도 멈추지 않는지
"""

import datetime as dt
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from packreader import modules
from packreader.config import Config
from packreader.ocr import get_ocr_engine
from packreader.ocr.ai1_engine import AI1OCREngine
from packreader.pipeline import Pipeline
from packreader.preprocess import get_preprocessor
from packreader.preprocess.ai2 import AI2Preprocessor, find_offset
from packreader.schema import Fields, Quality, Risk, TextBox, UserProfile
from packreader.speech import compose
from packreader.speech.compose import RETAKE_BY_REASON
from packreader.speech.tts import TTSManager

from conftest import SAMPLES, TODAY

AI2_PP = modules.load("ai2", "preprocess")


# ---------------------------------------------------------------------- 도우미
def make_page(w=1000, h=760) -> np.ndarray:
    """글자 줄처럼 보이는 검은 막대 + 빨강(왼쪽)·파랑(오른쪽) 블록이 있는 RGB 사진"""
    img = np.full((h, w, 3), 245, np.uint8)
    for i in range(12):
        y = 120 + i * 45
        cv2.rectangle(img, (150, y), (850, y + 9), (20, 20, 20), -1)
    cv2.rectangle(img, (380, 330), (560, 380), (230, 30, 30), -1)
    cv2.rectangle(img, (575, 330), (625, 380), (30, 30, 230), -1)
    return img


def rotate_rgb(img: np.ndarray, deg: float) -> np.ndarray:
    """시계 방향으로 돌린다. 캔버스를 넓히고 흰색으로 채운다 (폰을 기울여 찍은 사진 흉내)"""
    deg = deg % 360
    if deg == 0:
        return img.copy()
    if deg % 90 == 0:
        return cv2.rotate(img, {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}[int(deg)])
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), -deg, 1)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    m[0, 2] += nw / 2 - w / 2
    m[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(img, m, (nw, nh), flags=cv2.INTER_NEAREST, borderValue=(255, 255, 255))


class BlobOCR:
    """빨강 블록을 '소비기한 2027.03.15까지' 한 줄로 읽는 가짜 OCR. 파랑이 오른쪽에 있을 때만 확신한다."""

    name = "blob"
    ai2_engine = "paddle"
    supports_crops = False

    def read(self, rgb, ctx=None):
        r, g, b = (rgb[..., i].astype(int) for i in range(3))
        red = ((r > 170) & (g < 90) & (b < 90)).astype(np.uint8)
        blue = (b > 170) & (r < 90) & (g < 90)
        contours, _ = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours or not blue.any():
            return []
        c = max(contours, key=cv2.contourArea)
        if cv2.contourArea(c) < 50:
            return []
        rect = cv2.minAreaRect(c)
        v = np.argwhere(blue)[:, ::-1].mean(axis=0) - np.array(rect[0])
        upright = abs(np.degrees(np.arctan2(v[1], v[0]))) < 4
        pts = cv2.boxPoints(rect)
        return [TextBox(text="소비기한 2027.03.15까지", conf=0.95 if upright else 0.3, poly=[(float(x), float(y)) for x, y in pts])]


def corners(poly):
    return np.array(sorted((round(x), round(y)) for x, y in poly), dtype=float)


@pytest.fixture
def ai2_cfg(tmp_path):
    return Config(
        preprocess_engine="ai2", ocr_engine="dummy", tts_engines=(), audio_dir=tmp_path / "audio",
        log_dir=tmp_path / "logs", warmup=False,
    )


# ---------------------------------------------------------------------- 모듈 연결
def test_team_modules_present_and_importable():
    rows = {r["key"]: r for r in modules.status()}
    assert set(rows) == {"ai1", "ai2", "ai3"}
    for key, row in rows.items():
        assert row["present"], key
        assert row["import"] == "ok", (key, row["import"])


def test_extract_uses_ai3_module():
    import extraction

    from packreader.extract import assess_risk, extract_fields
    from packreader.extract.allergens import ALLERGENS

    assert extraction.INTEGRATED  # AI 3 가 packreader 의 Fields 등을 그대로 쓴다
    assert extract_fields.__module__.startswith("extraction")
    assert assess_risk.__module__.startswith("extraction")
    assert len(ALLERGENS) == 19
    fields = extract_fields([TextBox(text="소비기한 2026.11.20까지"), TextBox(text="밀, 우유 함유")], None, TODAY, Config())
    assert isinstance(fields, Fields)  # packreader.schema.Fields 그대로 → 안내 문장에 바로 들어간다


def test_engine_names():
    assert get_preprocessor(Config()).name == "basic"
    assert get_preprocessor(Config(preprocess_engine="ai2")).name == "ai2"
    eng = get_ocr_engine(Config(ocr_engine="ai1", ocr_device="cpu"))
    assert isinstance(eng, AI1OCREngine) and eng.device == "cpu"
    with pytest.raises(ValueError):
        get_preprocessor(Config(preprocess_engine="nope"))


def test_config_from_env(monkeypatch):
    monkeypatch.setenv("PACK_PREPROCESS", "AI2")
    monkeypatch.setenv("PACK_OCR", "ai1")
    monkeypatch.setenv("PACK_OCR_DEVICE", "gpu:0")
    cfg = Config.from_env()
    assert (cfg.preprocess_engine, cfg.ocr_engine, cfg.ocr_device) == ("ai2", "ai1", "gpu:0")


# ---------------------------------------------------------------------- AI 1 어댑터
def test_ai1_adapter_converts_lines(monkeypatch):
    seen = {}

    class FakeEngine:
        def __init__(self, device="cpu", min_confidence=0.0):
            seen["device"] = device

        def run(self, image, image_name=None):
            seen["red_channel_max"] = int(image[..., 2].max())  # BGR 로 받았는지 (빨강 사진 → 마지막 채널)
            return {
                "lines": [
                    {"text": " 소비기한 2027.03.15까지 ", "box": [10, 20, 200, 50],
                     "poly": [[10, 20], [200, 20], [200, 50], [10, 50]], "confidence": 0.97},
                    {"text": "   ", "box": [0, 0, 1, 1], "poly": [[0, 0], [1, 0], [1, 1], [0, 1]], "confidence": 0.9},
                    {"text": "우유 함유", "box": [5, 60, 90, 80], "confidence": 1.2},
                ]
            }

    real_load = modules.load
    monkeypatch.setattr(modules, "load", lambda key, name=None: SimpleNamespace(OCREngine=FakeEngine) if key == "ai1" else real_load(key, name))
    rgb = np.zeros((40, 40, 3), np.uint8)
    rgb[..., 0] = 255
    boxes = AI1OCREngine(device="cpu").read(rgb)
    assert seen == {"device": "cpu", "red_channel_max": 255}
    assert [b.text for b in boxes] == ["소비기한 2027.03.15까지", "우유 함유"]
    assert boxes[0].poly == [(10, 20), (200, 20), (200, 50), (10, 50)]
    assert boxes[1].poly == [(5, 60), (90, 60), (90, 80), (5, 80)]  # poly 가 없으면 box 로
    assert boxes[1].conf == 1.0


# ---------------------------------------------------------------------- AI 2 어댑터
def test_ai2_quality_mapping():
    q = {
        "metrics": {"brightness": 0.2, "sharpness": 12.5, "sharpness_index": 0.03, "glare_ratio": 0.001, "noise": 5.0},
        "issues": ["dark", "noisy", "blurry"],
        "retake": True,
        "advice": AI2_PP.ADVICE["blurry"],
        "steps": ["denoise_auto", "stretch"],
    }
    quality = AI2Preprocessor().to_quality(q)
    assert quality.issues == ["dark", "blur"]
    assert quality.raw_issues == ["dark", "noisy", "blurry"]
    assert quality.brightness == 51.0  # 0~1 → 0~255
    assert quality.retake and quality.retake_reason == "blurry" and quality.advice == AI2_PP.ADVICE["blurry"]
    assert quality.metrics["sharpness_index"] == 0.03


def test_find_offset_exact_crop():
    rng = np.random.default_rng(0)
    big = rng.integers(0, 255, (300, 400, 3), dtype=np.uint8)
    assert find_offset(big, big[37:237, 51:351].copy()) == (51, 37)
    assert find_offset(big, big.copy()) == (0, 0)
    assert find_offset(big, rng.integers(0, 255, (100, 100, 3), dtype=np.uint8)) is None


@pytest.mark.parametrize("deg", [0, 180, 90, 270, 12, -9])
def test_ai2_boxes_come_back_to_original_coordinates(deg):
    img = rotate_rgb(make_page(), deg)
    eng = BlobOCR()
    expect = eng.read(img)[0]  # 입력 사진에서 빨강 블록 위치
    run = AI2Preprocessor().run(img, eng)
    assert run.upright and run.upright[0].conf == 0.95  # AI 2 가 똑바로 세운 사진에서 읽었다
    if deg:
        assert any(op.startswith("rotate") for op in run.ops)
    assert np.abs(corners(run.boxes[0].poly) - corners(expect.poly)).max() <= 2
    assert run.notes == []


def test_pipeline_ai2_with_dummy_matches_basic(cfg, ai2_cfg):
    basic = Pipeline(cfg, tts=TTSManager([], cfg.audio_dir)).analyze(SAMPLES / "S001.jpg", today=TODAY, with_audio=False)
    team = Pipeline(ai2_cfg, tts=TTSManager([], ai2_cfg.audio_dir)).analyze(SAMPLES / "S001.jpg", today=TODAY, with_audio=False)
    assert team.errors == []
    assert team.engines["preprocess"] == "ai2" and team.engines["extract"] == "ai3"
    assert team.preprocess_info is not None and "rotation" in team.preprocess_info
    assert team.quality.metrics  # AI 2 측정값
    assert team.fields == basic.fields
    assert team.speech.summary == basic.speech.summary
    assert {"preprocess", "ocr", "extract", "compose", "total"} <= set(team.timing_ms)


def test_pipeline_ai2_rotated_photo_end_to_end(ai2_cfg):
    pipe = Pipeline(ai2_cfg, ocr=BlobOCR(), tts=TTSManager([], ai2_cfg.audio_dir))
    img = rotate_rgb(make_page(), 180)
    r = pipe.analyze(img, today=TODAY, with_audio=False)
    assert r.errors == []
    assert "rotate180" in r.preprocess_ops
    assert str(r.fields.expiry.date) == "2027-03-15" and r.fields.expiry.status == "ok"
    expect = BlobOCR().read(img)[0]
    assert np.abs(corners(r.boxes[0].poly) - corners(expect.poly)).max() <= 2  # 결과 박스는 원래 사진 좌표
    assert r.speech.summary.startswith("소비기한은 내년 3월 15일까지예요.")


def test_pipeline_ai2_with_region_detector(ai2_cfg):
    from packreader.schema import Region

    class WholeImage:
        name = "whole"

        def detect(self, rgb):
            h, w = rgb.shape[:2]
            return [Region(name="expiry", conf=0.9, bbox=(0, 0, w, h))]

    pipe = Pipeline(ai2_cfg, ocr=BlobOCR(), detector=WholeImage(), tts=TTSManager([], ai2_cfg.audio_dir))
    r = pipe.analyze(rotate_rgb(make_page(), 180), today=TODAY, with_audio=False)
    assert r.errors == [] and r.regions and r.boxes[0].region == "expiry"


def test_pipeline_ai2_failure_falls_back_to_plain_ocr(ai2_cfg, monkeypatch):
    def boom(self, *a, **k):
        raise RuntimeError("일부러 실패")

    monkeypatch.setattr(AI2Preprocessor, "run", boom)
    r = Pipeline(ai2_cfg, tts=TTSManager([], ai2_cfg.audio_dir)).analyze(SAMPLES / "S001.jpg", today=TODAY, with_audio=False)
    assert [e.stage for e in r.errors] == ["preprocess"]
    assert r.fields.product_name.value == "바삭 고소칩"  # 보정 없이 OCR 한 결과로 끝까지 간다
    assert r.speech.summary.startswith("소비기한은 내년 3월 15일까지예요.")


def test_pipeline_ai2_ocr_failure_is_reported_as_ocr(ai2_cfg):
    class Broken:
        name = "broken"

        def read(self, rgb, ctx=None):
            raise RuntimeError("엔진 없음")

    r = Pipeline(ai2_cfg, ocr=Broken(), tts=TTSManager([], ai2_cfg.audio_dir)).analyze(
        SAMPLES / "S004.jpg", today=TODAY, with_audio=False
    )
    assert [(e.stage, e.message) for e in r.errors] == [("ocr", "RuntimeError: 엔진 없음")]
    assert r.quality.raw_issues  # OCR 은 실패해도 AI 2 진단은 남는다
    assert r.speech.summary


def test_dot_print_retry_when_ai2_says_low_confidence(ai2_cfg):
    """S005 실제 결과 재현: PaddleOCR 이 점 글씨를 틀리게(0.86) 읽고 나머지는 흐림 → AI 2 '잘 안 읽힘'
    → 점을 이어 붙이면 제대로 읽힌다 → 그 결과를 쓰고, AI 2 기준으로 재촬영 판단도 다시 한다."""

    class DotOCR:
        name = "dot"
        ai2_engine = "paddle"

        def read(self, rgb, ctx=None):
            if len(np.unique(rgb)) <= 2:  # join_dots 결과는 흑백 두 값
                return [TextBox(text="2026.12.24", conf=0.99, poly=[(10, 10), (300, 10), (300, 60), (10, 60)])]
            return [
                TextBox(text="2020.12.24", conf=0.86, poly=[(10, 10), (300, 10), (300, 60), (10, 60)]),
                TextBox(text="[", conf=0.2, poly=[(10, 80), (20, 80), (20, 90), (10, 90)]),
                TextBox(text="120314", conf=0.67, poly=[(10, 100), (200, 100), (200, 140), (10, 140)]),
            ]

    r = Pipeline(ai2_cfg, ocr=DotOCR(), tts=TTSManager([], ai2_cfg.audio_dir)).analyze(
        SAMPLES / "S005.jpg", today=TODAY, with_audio=False
    )
    assert any(op.startswith("join_dots") for op in r.preprocess_ops)
    assert str(r.fields.expiry.date) == "2026-12-24"
    assert not r.quality.retake and r.quality.ocr_confidence == 0.99
    assert "12월 24일" in r.speech.summary


# ---------------------------------------------------------------------- 안내 문장 (AI 2·AI 3 신호)
def test_compose_uses_ai2_retake_reason():
    for reason, text in RETAKE_BY_REASON.items():
        q = Quality(retake=True, retake_reason=reason, issues=["blur"])
        assert compose(Fields(), Risk(), q, None, TODAY, 0, Config()).summary == text
    unknown = Quality(retake=True, retake_reason=None, advice="AI 2 원문 안내입니다.")
    assert compose(Fields(), Risk(), unknown, None, TODAY, 0, Config()).summary == "AI 2 원문 안내입니다."


def test_compose_retake_beats_confident_name_only():
    """흐린 사진에서 제품명만 높은 신뢰도로 (틀리게) 읽혔으면 다시 찍기를 먼저 말한다 (S004 실제 결과)"""
    f = Fields.model_validate({"product_name": {"value": "바식 고소집", "conf": 0.81}})
    q = Quality(retake=True, retake_reason="blurry", issues=["blur"])
    assert compose(f, Risk(), q, None, TODAY, 1, Config()).summary == RETAKE_BY_REASON["blurry"]
    # 다시 찍을 필요가 없으면 예전처럼 읽은 정보를 말한다
    plain = compose(f, Risk(), Quality(), None, TODAY, 1, Config()).summary
    assert plain == "소비기한은 찾지 못했어요. 날짜가 있는 면도 찍어 주세요. 제품은 바식 고소집이에요."


def test_compose_allergen_uncertain():
    f = Fields.model_validate({"allergens": {"contains": ["밀", "대두"], "conf": 0.4},
                               "expiry": {"date": "2026-12-15", "kind": "use_by", "status": "ok", "days_left": 35, "conf": 0.9}})
    risk = Risk(level="unknown", reasons=["allergen_uncertain"])
    s = compose(f, risk, Quality(), UserProfile(allergens=["우유"]), TODAY, 3, Config())
    assert "등록한 성분이 없는지 확실하지 않아요" in s.summary
    assert "등록한 알레르기 성분은 찾지 못했어요" not in s.summary


def test_compose_no_reassurance_on_retake_photo():
    """AI 2 가 다시 찍기를 권한 사진에서 알레르기 줄 일부만 읽혔으면 '찾지 못했어요'(괜찮다는 말)로 끝내지 않는다 (실제 사진 p01_c1_1)"""
    f = Fields.model_validate({"allergens": {"contains": ["닭고기", "알류"], "conf": 0.91},
                               "expiry": {"date": "2027-04-14", "kind": "use_by", "status": "ok", "days_left": 155, "conf": 0.95}})
    dark = Quality(retake=True, retake_reason="too_dark", issues=["dark"])
    s = compose(f, Risk(level="ok"), dark, UserProfile(allergens=["우유"]), TODAY, 20, Config()).summary
    assert "등록한 성분이 없는지 확실하지 않아요" in s and "찾지 못했어요" not in s
    ok = compose(f, Risk(level="ok"), Quality(), UserProfile(allergens=["우유"]), TODAY, 20, Config()).summary
    assert "등록한 알레르기 성분은 찾지 못했어요" in ok


def test_risk_gets_profile_in_pipeline(pipe):
    """파이프라인은 AI 3 위험 판단에 프로필을 넘긴다 → 등록한 알레르기가 있는데 표시를 못 찾으면 '확인 필요'"""
    r = pipe.analyze_text("소비기한 2027.01.20까지", profile=UserProfile(allergens=["우유"]), today=dt.date(2026, 11, 10), with_audio=False)
    assert "allergen_unknown" in r.risk.reasons and r.risk.level == "unknown"
