"""전체 연결: 사진 → 품질 체크·전처리 → 영역 검출·OCR → 정보 추출·위험 판단 → 안내 문장 → TTS.  담당: 박세준

각 단계가 실패해도 멈추지 않고 errors 에 적은 뒤 다음 단계로 넘어간다.
시연 중에 한 모듈이 터져도 사용자는 "다시 찍어 주세요" 같은 안내는 듣게 하려는 것.

팀 모듈로 돌릴 때 (PACK_PREPROCESS=ai2, PACK_OCR=ai1)
- 전처리·OCR: 배창현 run_pipeline 이 진단 → 보정 → OCR(이도현 엔진) → 방향 확인을 한 번에 한다 (preprocess/ai2.py)
  AI 2 코드에서 오류가 나면 적어 두고 보정 없이 OCR 만 한다
- 정보 추출·위험 판단: 이서영 extraction 모듈 (extract/__init__.py). 위험 판단에는 사용자 프로필을 같이 넘긴다

    from packreader.pipeline import Pipeline
    result = Pipeline().analyze("data/samples/S001.jpg")
    print(result.speech.summary)
"""

from __future__ import annotations

import datetime as dt
import logging
import time
import uuid
from contextlib import contextmanager

from .config import KST, Config, kst_today
from .extract import assess_risk, extract_fields
from .io import load_image
from .ocr import ReadContext, assign_regions, clean_boxes, get_detector, get_ocr_engine, reading_order, run_ocr
from .preprocess import assess_quality, dot_kernels, enhance, get_preprocessor, join_dots
from .schema import AnalysisResult, Audio, ImageInfo, Speech, SpeechItem, StageError, TextBox, UserProfile
from .speech import compose
from .speech.tts import TTSManager

log = logging.getLogger(__name__)


def _mean_conf(boxes: list[TextBox]) -> float:
    return sum(b.conf for b in boxes) / len(boxes) if boxes else 0.0


class Pipeline:
    DOT_MAX_BOXES = 5  # 글자 줄이 이보다 적고 잘 안 읽혔으면 점 글씨 날짜일 수 있다고 보고 점 이어 붙이기도 해 본다

    def __init__(
        self,
        cfg: Config | None = None,
        *,
        ocr=None,
        detector=None,
        tts: TTSManager | None = None,
        preprocessor=None,
    ):
        self.cfg = cfg or Config.from_env()
        self.preprocessor = preprocessor if preprocessor is not None else get_preprocessor(self.cfg)
        self.ocr = ocr if ocr is not None else get_ocr_engine(self.cfg)
        self.detector = detector if detector is not None else get_detector(self.cfg)
        self.tts = tts if tts is not None else TTSManager.from_names(
            self.cfg.tts_engines, self.cfg.audio_dir, self.cfg.tts_voice
        )

    # ------------------------------------------------------------------ 공개 함수
    def analyze(
        self,
        image,
        *,
        profile: UserProfile | None = None,
        today: dt.date | None = None,
        name: str | None = None,
        with_audio: bool = True,
        speed: float = 1.0,
    ) -> AnalysisResult:
        """image: bytes | 파일 경로 | numpy RGB 배열 | PIL.Image"""
        res = self._new_result(today)
        t_all = time.perf_counter()

        loaded = None
        with self._stage(res, "load"):
            loaded = load_image(image, self.cfg.max_side, name=name)
            w, h = loaded.size
            res.image = ImageInfo(
                name=loaded.name, sha1=loaded.sha1, width=w, height=h,
                orig_width=loaded.orig_size[0], orig_height=loaded.orig_size[1],
            )
        if loaded is None:
            res.speech = Speech(
                summary="사진을 열지 못했어요. 다시 찍어 주세요.",
                items=[SpeechItem(key="load_error", text="사진을 열지 못했어요. 다시 찍어 주세요.")],
            )
            return self._finish(res, t_all, with_audio, speed)

        rgb = loaded.rgb
        ctx = ReadContext(sha1=loaded.sha1, name=loaded.name, scale=loaded.scale)
        upright: list[TextBox] | None = None  # AI 2 가 사진을 돌렸으면, 돌린 사진 좌표의 박스 (정보 추출용)
        if getattr(self.preprocessor, "name", "basic") == "ai2":
            upright = self._read_ai2(res, rgb, ctx)
        else:
            with self._stage(res, "preprocess"):
                res.quality = assess_quality(rgb, self.cfg)
                rgb, res.preprocess_ops = enhance(rgb, res.quality, self.cfg)
            with self._stage(res, "ocr"):
                res.regions, res.boxes = run_ocr(self.ocr, self.detector, rgb, ctx)

        # 사진은 멀쩡한데 글자를 하나도 못 읽었으면 점 글씨(뚜껑·바닥 날짜)일 수 있다 → 점을 이어 붙여 한 번 더
        # AI 2 가 '글자가 잘 읽히지 않음(low_confidence)'으로 재촬영을 권한 경우는 OCR 결과 때문이라 사진은 멀쩡한 것으로 보고,
        # 글자 줄이 몇 개 안 되면(뚜껑·바닥 날짜처럼) 점 이어 붙이기도 해 본다. 이때는 신뢰도가 더 높게 읽혔을 때만 바꾼다
        # (S005: PaddleOCR 이 점 글씨를 '2020.12.24'(0.86)로 잘못 읽음 → 이어 붙이면 '2026.12.24'(1.00))
        ocr_failed = any(e.stage == "ocr" for e in res.errors)  # 엔진이 고장 난 거면 다시 해 봐야 소용없다
        photo_retake = res.quality.retake and res.quality.retake_reason != "low_confidence"
        readable = self._readable(res.boxes)
        weak = res.quality.retake_reason == "low_confidence" and len(res.boxes) <= self.DOT_MAX_BOXES
        if not ocr_failed and not photo_retake and (not readable or weak):
            with self._stage(res, "ocr_retry"):
                for k in dot_kernels(rgb):
                    regions, boxes = run_ocr(self.ocr, self.detector, join_dots(rgb, k), ctx)
                    if self._readable(boxes) and (not readable or _mean_conf(boxes) > _mean_conf(res.boxes)):
                        res.regions, res.boxes, upright = regions, boxes, None
                        res.preprocess_ops.append(f"join_dots{k}")
                        if hasattr(self.preprocessor, "recheck"):
                            res.quality = self.preprocessor.recheck(res.quality, boxes, self.ocr)
                        break

        self._understand(res, profile, upright)
        return self._finish(res, t_all, with_audio, speed)

    def analyze_text(
        self,
        text: str,
        *,
        profile: UserProfile | None = None,
        today: dt.date | None = None,
        with_audio: bool = True,
        speed: float = 1.0,
    ) -> AnalysisResult:
        """OCR 을 건너뛰고 글자만으로 추출·안내를 돌린다. 줄바꿈 = OCR 한 줄."""
        res = self._new_result(today)
        t_all = time.perf_counter()
        res.engines["ocr"] = "text"
        res.boxes = [TextBox(text=line.strip(), conf=1.0) for line in text.splitlines() if line.strip()]
        self._understand(res, profile)
        return self._finish(res, t_all, with_audio, speed)

    def warmup(self) -> None:
        for part in (self.preprocessor, self.ocr, self.detector):
            if hasattr(part, "warmup"):
                try:
                    part.warmup()
                except Exception as exc:  # pragma: no cover - 모델 다운로드 실패 등
                    log.warning("%s 미리 올리기 실패: %s", getattr(part, "name", part), exc)
        self.tts.warmup()

    # ------------------------------------------------------------------ 내부
    def _new_result(self, today: dt.date | None) -> AnalysisResult:
        return AnalysisResult(
            request_id=uuid.uuid4().hex[:12],
            created_at=dt.datetime.now(KST),
            today=today or kst_today(),
            engines={
                "preprocess": getattr(self.preprocessor, "name", "?"),
                "ocr": getattr(self.ocr, "name", "?"),
                "detector": getattr(self.detector, "name", "?"),
                "extract": "ai3",
            },
        )

    def _read_ai2(self, res: AnalysisResult, rgb, ctx: ReadContext) -> list[TextBox] | None:
        """AI 2 run_pipeline 으로 진단 → 보정 → OCR → 방향 확인. 정보 추출에 쓸 (돌린 사진 좌표) 박스를 돌려준다."""
        from .preprocess.ai2 import OCRFailed

        pre = self.preprocessor
        q2 = None
        with self._stage(res, "preprocess"):
            q2 = pre.assess(rgb)  # 진단은 OCR 전에 따로 해 둔다 (OCR 이 실패해도 재촬영 안내는 나가게)
            res.quality = pre.to_quality(q2)

        run = None
        with self._stage(res, "ocr"):
            if q2 is None:  # 진단부터 실패 → 기준선 품질 판정 + 보정 없이 OCR
                res.quality = assess_quality(rgb, self.cfg)
                res.regions, res.boxes = run_ocr(self.ocr, self.detector, rgb, ctx)
            else:
                try:
                    run = pre.run(rgb, self.ocr, ctx, quality=q2)
                except OCRFailed as exc:
                    raise (exc.__cause__ or exc) from None  # OCR 엔진 고장 → 'ocr' 단계 오류 (원래 오류 그대로)
                except Exception as exc:  # AI 2 코드 오류 → 적어 두고 보정 없이 OCR
                    log.exception("AI 2 전처리 실패, 보정 없이 OCR")
                    res.errors.append(StageError(stage="preprocess", message=f"{type(exc).__name__}: {exc}"))
                    res.regions, res.boxes = run_ocr(self.ocr, self.detector, rgb, ctx)

        if run is None:
            return None
        res.quality = run.quality
        res.preprocess_ops = run.ops
        res.preprocess_info = run.info
        # run_pipeline 안에서 쓴 시간을 전처리와 OCR 로 나눠 적는다
        res.timing_ms["preprocess"] = round(res.timing_ms.get("preprocess", 0) + (run.total_seconds - run.ocr_seconds) * 1000, 1)
        res.timing_ms["ocr"] = round(run.ocr_seconds * 1000, 1)

        if getattr(self.detector, "name", "none") != "none":  # 영역 검출기는 불러온 사진에서 돌린다
            with self._stage(res, "detect"):
                res.regions = self.detector.detect(rgb)
        shown = clean_boxes(assign_regions(run.boxes, res.regions))
        upright = clean_boxes(run.upright)
        if res.regions:  # 영역 이름은 불러온 사진 좌표로 붙였으니 돌린 사진 박스에도 옮긴다
            upright = [u.model_copy(update={"region": s.region}) for u, s in zip(upright, shown)]
        order = self._order(upright)  # 읽는 순서는 똑바로 세운 사진 기준으로
        res.boxes = [shown[i] for i in order]
        return [upright[i] for i in order]

    @staticmethod
    def _order(boxes: list[TextBox]) -> list[int]:
        """reading_order 와 같은 순서를 번호로 돌려준다."""
        ids = {id(b): i for i, b in enumerate(boxes)}
        return [ids[id(b)] for b in reading_order(boxes)]

    @contextmanager
    def _stage(self, res: AnalysisResult, stage: str):
        t0 = time.perf_counter()
        try:
            yield
        except Exception as exc:
            log.exception("단계 %s 실패", stage)
            res.errors.append(StageError(stage=stage, message=f"{type(exc).__name__}: {exc}"))
        finally:
            res.timing_ms[stage] = round((time.perf_counter() - t0) * 1000, 1)

    def _readable(self, boxes: list[TextBox]) -> bool:
        return any(b.conf >= self.cfg.min_box_conf and len(b.text.strip()) >= 2 for b in boxes)

    def _understand(self, res: AnalysisResult, profile: UserProfile | None, boxes: list[TextBox] | None = None) -> None:
        boxes = res.boxes if boxes is None else boxes
        with self._stage(res, "extract"):
            res.fields = extract_fields(boxes, profile, res.today, self.cfg)
            res.risk = assess_risk(res.fields, profile)
        with self._stage(res, "compose"):
            # 점 글씨처럼 엉뚱하게 읽힌 박스(신뢰도 아주 낮음, 한 글자짜리)는 빼고 센다
            readable = sum(b.conf >= self.cfg.min_box_conf and len(b.text.strip()) >= 2 for b in boxes)
            res.speech = compose(res.fields, res.risk, res.quality, profile, res.today, readable, self.cfg)
        if res.speech is None:
            msg = "분석 중에 문제가 생겼어요. 다시 찍어 주세요."
            res.speech = Speech(summary=msg, items=[SpeechItem(key="error", text=msg)])

    def _finish(self, res: AnalysisResult, t_all: float, with_audio: bool, speed: float) -> AnalysisResult:
        if with_audio and res.speech:
            with self._stage(res, "tts"):
                clip = self.tts.synthesize(res.speech.summary, speed=speed)
                if clip is not None:
                    url = self.cfg.audio_url_prefix + self.tts.last_path.name if self.tts.last_path else None
                    res.audio = Audio(engine=clip.engine, mime=clip.mime, url=url, seconds=clip.seconds)
        res.engines["tts"] = res.audio.engine if res.audio else "browser"
        res.timing_ms["total"] = round((time.perf_counter() - t_all) * 1000, 1)
        return res
