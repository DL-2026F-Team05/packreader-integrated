"""팀 엔진 전체(전처리 ai2 + OCR ai1 PaddleOCR + 추출 ai3)로 끝까지.  담당: 박세준

PaddleOCR 이 설치돼 있을 때만 돈다 (pip install -r requirements-team.txt). 처음엔 모델을 내려받는다.
CPU 에서 1분쯤 걸린다. GitHub Actions 에서는 건너뛴다.
"""

import datetime as dt

import pytest

pytest.importorskip("paddleocr")

from packreader.config import REPO_ROOT, Config  # noqa: E402
from packreader.pipeline import Pipeline  # noqa: E402
from packreader.schema import UserProfile  # noqa: E402
from packreader.speech.tts import TTSManager  # noqa: E402

from conftest import SAMPLES  # noqa: E402

TODAY = dt.date(2026, 11, 27)
ME = UserProfile(allergens=["우유", "땅콩"])
RAW = REPO_ROOT / "modules" / "package-ocr-preprocessing" / "data" / "raw"


@pytest.fixture(scope="module")
def team(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("team")
    cfg = Config(preprocess_engine="ai2", ocr_engine="ai1", tts_engines=(), audio_dir=tmp, log_dir=tmp, warmup=False)
    return Pipeline(cfg, tts=TTSManager([], tmp))


def run(team, path):
    r = team.analyze(path, profile=ME, today=TODAY, with_audio=False)
    assert r.errors == [], r.errors
    assert r.engines["preprocess"] == "ai2" and r.engines["ocr"] == "ai1"
    return r


def test_synthetic_samples(team):
    r = run(team, SAMPLES / "S001.jpg")
    assert r.fields.allergens.user_hits == ["우유"] and "땅콩" in r.fields.allergens.user_may_hits
    assert str(r.fields.expiry.date) == "2027-03-15"
    assert r.speech.summary.startswith("주의하세요. 우유가 들어 있어요. 땅콩이 섞였을 수 있어요.")
    assert run(team, SAMPLES / "S002.jpg").risk.level == "danger"  # 소비기한 지남
    assert run(team, SAMPLES / "S003.jpg").fields.expiry.status == "elsewhere"
    s004 = run(team, SAMPLES / "S004.jpg")
    assert s004.quality.retake and s004.speech.items[0].key == "retake"
    s005 = run(team, SAMPLES / "S005.jpg")  # 점 글씨: 점을 이어 붙여 다시 읽는다
    assert str(s005.fields.expiry.date) == "2026-12-24"


def test_real_photo_normal(team):
    r = run(team, RAW / "p01_c0_1.jpg")  # 매운새우깡 정상 사진
    assert str(r.fields.expiry.date) == "2027-04-14"
    assert "우유" in r.fields.allergens.user_hits
    assert r.risk.level == "danger"


def test_real_photo_upside_down(team):
    r = run(team, RAW / "p07_c6_2.jpg")  # 뒤집혀 찍힌 사진 → AI 2 가 180° 돌려서 읽는다
    assert "rotate180" in r.preprocess_ops
    assert str(r.fields.expiry.date) == "2027-01-02"
    h, w = r.image.height, r.image.width
    assert all(0 <= x <= w and 0 <= y <= h for b in r.boxes if b.poly for x, y in b.poly)  # 원래 사진 좌표
