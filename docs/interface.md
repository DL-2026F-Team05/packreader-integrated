# 모듈끼리의 약속

모든 단계가 `AnalysisResult` 하나(`packreader/schema.py`)를 채워서 넘긴다. 전체 JSON 스키마는 [schema.json](schema.json), 실제 결과 예시는 [example_result.json](example_result.json).

## 단계별 함수

| 단계 | 담당 | 함수 | 입력 | 출력 |
|---|---|---|---|---|
| 읽기 | 공통 | `io.load_image(source, max_side)` | 바이트·경로·배열 | `LoadedImage` (RGB 배열, EXIF 회전 보정) |
| 품질 | 배창현 | `preprocess.assess_quality(rgb, cfg)` | RGB | `Quality` |
| 보정 | 배창현 | `preprocess.enhance(rgb, quality, cfg)` | RGB | (RGB, 적용한 보정 이름들). **크기는 바꾸지 않는다** |
| 품질·보정·OCR (팀 모듈) | 배창현 | `preprocess.ai2.AI2Preprocessor.run(rgb, ocr_engine, ctx)` | RGB | `AI2Run` (Quality, 박스 두 벌, 보정 이름). AI 2 `run_pipeline` 을 부른다. 크기를 바꿔도 결과 박스는 불러온 사진 좌표로 되돌린다 |
| 영역 검출 | 이도현 | `RegionDetector.detect(rgb)` | RGB | `list[Region]` |
| OCR | 이도현 | `OCREngine.read(rgb, ctx)` | RGB | `list[TextBox]` (좌표는 입력 이미지 픽셀) |
| 추출 | 이서영 | `extract.extract_fields(boxes, profile, today, cfg)` | 글자 박스 | `Fields` |
| 위험 판단 | 이서영 | `extract.assess_risk(fields)` | `Fields` | `Risk` |
| 안내 문장 | 박세준 | `speech.compose(fields, risk, quality, profile, today, n_boxes, cfg)` | | `Speech` |
| TTS | 박세준 | `TTSManager.synthesize(text, speed)` | 문장 | `AudioClip` 또는 `None`(브라우저 음성) |

새 엔진은 같은 모양의 클래스를 만들면 된다. OCR 엔진 예:

```python
class MyOCR:
    name = "my_ocr"
    supports_crops = True  # 영역별로 잘라 읽어도 되면 True

    def read(self, rgb, ctx=None) -> list[TextBox]:
        ...
        return [TextBox(text="소비기한 2027.03.15까지", conf=0.93, poly=[(x1, y1), (x2, y1), (x2, y2), (x1, y2)])]
```

`packreader/ocr/__init__.py`의 `get_ocr_engine`에 이름을 추가하면 `PACK_OCR=my_ocr`로 쓸 수 있다.
이도현 OCR 모듈은 이 모양으로 감싼 `ocr/ai1_engine.py` 가 있어서 `PACK_OCR=ai1` 로 쓴다.
AI 2 전처리와 같이 쓸 때 확신도 기준을 고르는 이름은 `ai2_engine` 속성으로 준다 (PaddleOCR 계열은 `"paddle"`).

## 팀 모듈 연결

통합 레포에서는 팀원 레포를 `modules/` 에 그대로 두고 packreader 가 어댑터로 부른다. 자세한 건 [integration.md](integration.md).

| 팀원 모듈 | 팀원 쪽 약속 | packreader 쪽 |
|---|---|---|
| 배창현 `preprocessing` | `assess_quality(BGR) → dict`, `pipeline.run_pipeline(BGR, ocr) → dict` | `preprocess/ai2.py` |
| 이도현 `ocr_engine` | `OCREngine().run(image) → {"lines": [{"text", "box", "poly", "confidence"}]}` | `ocr/ai1_engine.py` |
| 이서영 `extraction` | `extract_fields(boxes, profile, today, cfg) → Fields`, `assess_risk(fields, profile) → Risk` | `extract/__init__.py` |

## 주요 필드

| 필드 | 뜻 |
|---|---|
| `quality.issues` | `blur`, `dark`, `glare`, `small` 중 해당하는 것 |
| `quality.retake` | 다시 찍기를 권할지 |
| `quality.retake_reason`, `advice` | (AI 2) 다시 찍기 이유 `too_dark`, `blurry`, `too_far`, `low_confidence` 와 AI 2 안내 원문 |
| `quality.raw_issues`, `metrics`, `ocr_confidence` | (AI 2) 진단 원본, 측정값, OCR 확신도 |
| `preprocess_ops`, `preprocess_info` | 적용한 보정 이름(`upscale`, `rotate180`, `join_dots13` 등), AI 2 `run_pipeline` 의 preprocess 원본 |
| `regions[].name` | `product_name`, `expiry`, `allergen`, `ingredients`, `nutrition`, `caution`, `other` (검출기 학습 클래스 이름과 같게) |
| `boxes[]` | OCR 한 줄: `text`, `conf`(0~1), `poly`(네 꼭짓점), `region` |
| `fields.expiry.kind` | `use_by`(소비기한), `sell_by`(유통기한), `best_before`(품질유지기한), `unknown` |
| `fields.expiry.status` | `ok`, `soon`(기준 3일 이하), `expired`, `elsewhere`(다른 면에 표기), `unknown`(판단 보류) |
| `fields.allergens.contains` / `may_contain` | 함유 / 같은 제조시설 등 혼입 가능. 이름은 표준 19종(`extract.allergens.ALLERGENS`) |
| `fields.allergens.user_hits` / `user_may_hits` | 사용자가 등록한 성분과 겹친 것 |
| `risk.level` | `danger`, `caution`, `ok`, `unknown` |
| `risk.reasons` | `allergen_contains`, `expired`, `allergen_may`, `expiry_soon`, `expiry_unknown`, `expiry_elsewhere`, 그리고 AI 3 모듈이 더한 `text_unreadable`, `allergen_unknown`, `allergen_uncertain` |
| `speech.summary` / `detail` | 바로 읽는 문장 / '더 듣기' 문장 |
| `speech.items[].key` | `retake`, `no_text`, `no_info`, `allergen_user`, `expiry`, `allergen_may`, `allergen_none`, `product`, `allergen_info` |
| `engines` | 단계별로 실제 쓴 엔진: `preprocess`(basic·ai2), `ocr`(dummy·ai1·easyocr·paddle), `detector`, `extract`(ai3), `tts`(`browser`면 서버 음성 없이 브라우저가 읽음) |
| `timing_ms` | 단계별 처리 시간 |
| `errors` | 실패한 단계와 이유. 실패해도 다음 단계는 계속한다 |

## 바꾸는 규칙
- 필드를 더하는 건 괜찮다. 이름을 바꾸거나 지우면 다른 모듈이 깨지니 먼저 알린다.
- 바꾼 뒤 `python -m tools.export_schema`로 schema.json, example_result.json을 다시 만든다.
- 소비기한 계산 기준 날짜는 한국 시간(`config.kst_today()`). 코랩 서버 시간(UTC)을 그대로 쓰면 아침 9시 전에 하루 틀린다.
