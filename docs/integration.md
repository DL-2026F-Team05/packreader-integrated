# 통합 구조와 찾은 문제

팀원 레포 네 개를 하나로 합친 방법, 어댑터가 하는 일, 통합하면서 찾은 문제를 적는다. (2026-11-27, 박세준)

## 한눈에

```mermaid
flowchart LR
  P[사진] --> L[io.load_image<br/>EXIF 회전, 2000px]
  L --> A2[preprocess/ai2.py<br/>배창현 run_pipeline]
  A2 -- OCR 호출 --> A1[ocr/ai1_engine.py<br/>이도현 OCREngine]
  A2 --> X[extract/__init__.py<br/>이서영 extract_fields·assess_risk]
  X --> S[speech.compose<br/>안내 문장]
  S --> T[TTSManager<br/>edge → gTTS → 브라우저]
  T --> W[app/ 웹 데모]
```

| 단계 | 팀원 모듈 (modules/ 아래, 고치지 않음) | 연결 파일 (packreader/) | 고르기 |
|---|---|---|---|
| 품질 진단·보정·방향 확인 | `package-ocr-preprocessing/preprocessing/` (배창현) | `preprocess/ai2.py` | `PACK_PREPROCESS=ai2` |
| OCR | `food-package-ocr/ocr/ocr_engine.py` (이도현) | `ocr/ai1_engine.py` | `PACK_OCR=ai1` |
| 정보 추출·위험 판단 | `package-info-extraction/extraction/` (이서영) | `extract/__init__.py`, `extract/allergens.py` | 항상 |
| 안내 문장·TTS·웹 | (박세준, AI_tts_web 그대로) | `speech/`, `app/` | `PACK_TTS` |

팀원 모듈 폴더를 sys.path 에 넣는 일은 `packreader/modules.py` 가 한다. 그래서 팀원 문서에 적힌 import(`from preprocess import ...`, `from extraction import extract`) 그대로 쓴다. `python -m packreader.modules` 로 세 모듈이 불러와지는지, 어느 커밋이 들어와 있는지 볼 수 있다.

## 어댑터가 하는 일

### 이도현 OCR → `ocr/ai1_engine.py`
- AI 1 의 `OCREngine(device=...)` 를 그대로 만들고 `run(BGR 배열)` 결과의 `lines` 를 `TextBox(text, conf, poly)` 로 바꾼다. 모델·설정(PP-OCRv5 mobile, `text_det_limit_side_len=1600`)은 AI 1 코드 그대로다.
- `paddlepaddle-gpu` 가 깔려 있고 GPU 가 보이면 `gpu:0`, 아니면 `cpu`. `PACK_OCR_DEVICE` 로 정할 수 있다.
- 버전은 AI 1 과 같게 `requirements-team.txt` 에 고정했다 (paddlepaddle 3.2.0, paddleocr 3.7.0).

### 배창현 전처리 → `preprocess/ai2.py`
- AI 2 문서에 '실제 서비스에서 쓰는 흐름'으로 적힌 `run_pipeline` 을 그대로 부른다. OCR 자리에는 위 OCR 엔진을 AI 2 가 받는 모양(`ocr(BGR) → [{"text", "box", "score"}]`)으로 감싸 넘긴다. 확신도 기준표(`CONFIDENCE`)는 엔진 이름으로 고르는데, ai1 은 PaddleOCR 이라 `paddle` 기준을 쓴다.
- 진단(`assess_quality`)은 OCR 전에 따로 한다. OCR 엔진이 고장 나도 재촬영 안내는 나가게 하려고.
- 진단 결과는 packreader `Quality` 로 옮긴다.

  | AI 2 | packreader |
  |---|---|
  | `issues`: blurry, dark, too_dark, too_far | `issues`: blur, dark, dark, small (나머지 noisy, skewed 는 `raw_issues` 에만) |
  | `metrics` (밝기 0~1 등) | `metrics` 원본 그대로, `brightness` 는 0~255 로 |
  | `retake`, `advice` | `retake`, `advice`, 그리고 advice 로 거꾸로 찾은 `retake_reason` (too_dark, blurry, too_far, low_confidence) |
  | `quality.ocr_confidence` | `ocr_confidence` |
  | `preprocess` (steps, rotation, orientation_checked, rotation_scores) | `preprocess_info` 원본, `preprocess_ops` 에 `upscale`, `rotate180` 같은 이름 |

- **박스 좌표를 두 벌로 쓴다.** AI 2 는 확대·회전·잘라내기로 사진 크기를 바꾼다.
  - 정보 추출은 OCR 이 실제로 읽은(똑바로 세운) 사진 좌표로 한다. 세로로 찍힌 콜라 캔을 90° 돌려 읽었다면 줄 묶기가 맞으려면 돌린 좌표여야 한다.
  - 결과의 `boxes` 는 불러온 사진 좌표로 되돌린다. 웹 데모 개발자 보기가 원래 사진 위에 박스를 그리고, 평가도 이 좌표를 쓴다.
  - 되돌리는 방법: 확대는 비율로, 90°·180°·270° 는 정확한 식으로, 그 밖의 각도는 AI 2 `rotate_image` 와 같은 회전 행렬의 역행렬로 계산한다. AI 2 `crop_to_text` 가 잘라 낸 위치를 알려 주지 않아서, 무늬가 많은 조각을 돌린 사진에서 찾아 위치를 알아낸다. 테스트에서 0·90·180·270·12·-9° 모두 꼭짓점 오차 2픽셀 안이다 (`tests/test_integration_modules.py`).
- AI 2 코드에서 오류가 나면 `errors` 에 `preprocess` 로 적고 보정 없이 OCR 만 한다. OCR 엔진 오류는 `ocr` 로 적는다.
- 점 글씨 다시 읽기(`join_dots`)는 원래 '글자를 하나도 못 읽었을 때'만 했다. AI 2 를 붙이니 점 글씨를 틀린 숫자로 높게 읽는 일이 있어서(S005: PaddleOCR `2020.12.24` 0.86 → 이어 붙이면 `2026.12.24` 1.00), AI 2 가 '글자가 잘 안 읽힘(low_confidence)'으로 재촬영을 권했고 글자 줄이 5개 이하면 점 이어 붙이기도 해 본다. 평균 신뢰도가 더 높을 때만 바꾸고, 바꾸면 AI 2 기준으로 재촬영 판단을 다시 한다.

### 이서영 정보 추출 → `extract/__init__.py`, `extract/allergens.py`
- package-info-extraction README '합칠 때'에 적힌 대로 두 파일만 extraction 모듈을 다시 내보내게 바꿨다. extraction 은 packreader 가 있으면 `Fields` 같은 원본 클래스를 쓴다(`extraction.INTEGRATED == True`). 그래서 결과가 안내 문장에 그대로 들어간다.
- 위험 판단에 사용자 프로필을 같이 넘기게 바꿨다 (`assess_risk(fields, profile)`). 알레르기를 등록했는데 표시를 못 찾으면 `allergen_unknown`, 흐리거나 잘렸으면 `allergen_uncertain` → '확인 필요'.
- 기준선 때 xfail 이던 명세 테스트 6개(두 자리 연도, OCR 오타, 구분자 없는 날짜, 상대 표기, 원재료 속 성분, 다른 혼입 표현)를 AI 3 모듈이 통과해서 xfail 표시를 지웠다.
- `packreader/extract/` 의 `dates.py`, `fields.py`, `risk.py` 는 AI 3 모듈 전 기준선이라 지금은 쓰지 않는다.

### 안내 문장 (박세준) 에서 바꾼 것
- AI 2 가 정한 재촬영 이유별 문장(`speech.compose.RETAKE_BY_REASON`). 내용은 AI 2 `ADVICE` 를 따르고 말투만 해요체로 맞췄다. 흐림은 '흔들렸다'고 단정하지 않는다는 AI 2 3주차 결과도 따랐다. 표에 없는 이유면 AI 2 원문을 읽는다.
- AI 3 `allergen_uncertain` 이거나 AI 2 가 다시 찍기를 권한 사진이면 '등록한 알레르기 성분은 찾지 못했어요' 대신 '알레르기 표시가 잘 안 보여서 등록한 성분이 없는지 확실하지 않아요.'
- 다시 찍기를 권한 사진에서 제품명만 읽혔으면 제품명을 말하지 않고 재촬영을 먼저 말한다. PaddleOCR 은 흐린 사진(S004)에서 틀린 제품명 '바식 고소집'에 0.81 을 줬다.

### 결과 형식에 더한 필드
`Quality.retake_reason`, `advice`, `raw_issues`, `metrics`, `ocr_confidence`, `AnalysisResult.preprocess_info`, `engines.preprocess`, `engines.extract`. 지우거나 이름을 바꾼 필드는 없다. `docs/schema.json`, `docs/example_result.json` 을 다시 만들었다.

## 팀원 레포 최신으로 받기

```bash
bash scripts/sync_modules.sh                          # 세 레포 모두 (윈도우: scripts\sync_modules.bat)
bash scripts/sync_modules.sh package-info-extraction  # 하나만
python -m pytest -q && python -m pytest -q modules/package-info-extraction/tests
```

- `modules/` 안은 여기서 고치지 않는다. 고칠 게 있으면 원래 레포에서 고치고 다시 받는다. 그래야 다음에 받을 때 충돌이 안 난다.
- 팀원이 아래를 바꾸면 통합 쪽도 같이 고쳐야 한다 (테스트가 깨져서 알려 준다).

  | 팀원 쪽 | 같이 고칠 곳 |
  |---|---|
  | AI 2 `ADVICE` 의 키나 문구 | `speech/compose.py` `RETAKE_BY_REASON` |
  | AI 2 `run_pipeline` 결과 키, `rotate_image` 회전 방식 | `preprocess/ai2.py` (`to_quality`, `rotation_matrix`) |
  | AI 1 `run()` 결과 키 (`lines`, `poly`, `confidence`) | `ocr/ai1_engine.py` |
  | AI 3 `extraction` 이 내보내는 이름 | `extract/__init__.py`, `extract/allergens.py` |

## 확인한 것 (2026-11-27)

- 테스트: 기존 150개 + xfail 이던 6개 + 통합 테스트 24개 = 180개 통과. PaddleOCR 이 있으면 팀 엔진 테스트 3개까지 183개. 이서영 모듈 자체 테스트도 통합 상태에서 통과.
- 서버: `scripts/run_server.sh` 로 띄우고 `scripts/smoke_test.py` 로 샘플 6장 + 실제 사진 4장, 음성 파일까지 모두 통과. 이 환경에서는 edge-tts 가 안 돼서 gTTS 로 넘어갔다 (넘어가는 동작 확인).
- 팀 엔진 전체로 합성 샘플 6장:

  | 샘플 | 바로 읽어 주는 말 | 서버 시간 |
  |---|---|---|
  | S001 과자 | 주의하세요. 우유가 들어 있어요. 땅콩이 섞였을 수 있어요. 소비기한은 내년 3월 15일까지예요. 제품은 바삭 고소칩이에요. | 2.3초 |
  | S002 푸딩 | 주의하세요. 우유가 들어 있어요. 소비기한이 지났어요. 10월 30일까지였어요. 제품은 부드러운 우유 푸딩이에요. | 1.7초 |
  | S003 두유 | 땅콩이 섞였을 수 있어요. 소비기한은 다른 곳에 따로 찍혀 있어요. 뚜껑이나 바닥의 날짜를 찍어 주세요. 제품은 든든 두유예요. | 1.6초 |
  | S004 흐린 사진 | 글자가 또렷하게 찍히지 않았어요. 휴대폰을 잠시 멈추고, 글자가 있는 면을 밝은 곳에서 정면으로 찍어 주세요. | 3.9초 |
  | S005 점 글씨 | 표시된 날짜는 12월 24일이에요. 27일 남았어요. 알레르기 표시를 찾지 못했어요. | 2.7초 |
  | S006 우유 | 주의하세요. 우유가 들어 있어요. 유통기한이 지났어요. 11월 25일까지였어요. 제품은 신선 우유예요. | 1.7초 |

  기준일 2026-11-27, 내 알레르기 우유·땅콩, CPU 2코어, 음성(gTTS) 포함.
- 팀 실제 사진 점검표: [integration_check.md](integration_check.md). 이도현 OCR 결과(팀 사진 40장)로 추출·안내, 배창현 실제 사진 30장은 파이프라인 전체로.

## 통합하면서 찾은 문제

점검표 기준(내 알레르기 우유·땅콩). 사진 이름을 누르면 점검표에서 그 줄을 찾을 수 있다.

### 이서영 (정보 추출)
1. **위험 놓침**: 내 성분이 들어 있거나 섞였을 수 있는데 '등록한 알레르기 성분은 찾지 못했어요'라고 한 사진이 팀 사진 40장 중 4장 (`P003` 3장, `P006_20261115_000449`). 혼입 문구가 두 줄로 나뉘었거나 사진에 '함유' 줄만 찍힌 경우다. 혼입 문구가 찍혔는데 놓친 사진(`P005_20261115_001348`, `P010_20261115_133554`)도 있다.
2. **함유·혼입 혼동**: `P004_20261115_001411` 은 우유가 함유인데 혼입으로(약하게) 말했다. 반대로 `P005_20261115_000329`, `P006_20261115_000443`, 배창현 사진 `p07_c0_1`, `p01_c4_2` 는 혼입인 땅콩(·우유)을 함유로 말했다. 함유 줄과 혼입 문장이 한 줄로 이어 읽힐 때 생긴다.
3. **알레르기 줄이 일부만 읽힌 사진**: 반사광 `p01_c2_2`, 구김 `p01_c4_2` 에서 함유 목록 일부만 읽혀 우유를 놓쳤다. 다른 경고는 해서 '위험'이 '주의'로 낮아졌다. 목록이 잘린 걸 알아채는 규칙(쉼표·괄호로 끝남)에는 안 걸렸다.
4. **제품명**: 실제 사진에서 엉뚱한 문장이 제품명으로 나온다 ('원산지:중국', '부정·불량식품신고는 국번', '임산부,모유수유' 등). PaddleOCR 신뢰도가 EasyOCR 보다 높게 나와서 '~로 보여요' 대신 '~이에요'로 단정하는 일이 많다. `Config.product_sure_conf`(0.6)를 PaddleOCR 기준으로 다시 정하는 것도 같이 보면 좋겠다.

### 배창현 (전처리)
1. **방향 확인이 줄 수가 적은 쪽을 고름**: 가로 글자인 흐린 합성 사진(S004)에서 원래 방향과 90° 후보 점수가 같게 나왔고(5.0 대 5.0), 마지막 비교가 평균 확신도라서 90° 쪽(1줄, 0.81)이 원래 방향(3줄, 평균 0.50)을 이겨 채택됐다. 줄이 적게 읽힐수록 평균이 높아지기 쉽다. 마지막 비교도 `ocr_score`(글자 수 × 확신도)로 하거나, 원래 방향에 동점 우선권을 주면 어떨지.
2. **정상 사진도 흐림으로 재촬영**: c0(정상) 사진 `p03_c0_1`, `p04_c0_1` 이 blurry 로 재촬영 판정. 3주차에 적은 '대비가 낮은 포장' 문제와 같은지 확인 부탁.
3. `fix_rotation` 이 `info` 에 잘라 낸 위치(예: `info["crop"]`)를 남겨 주면 통합 쪽의 위치 찾기 코드를 뺄 수 있다.
4. 방향 확인이 들어가면 OCR 을 5~6번 해서 CPU 에서 한 장 6~8초 걸린다. 시연은 GPU(코랩 T4)를 권한다.

### 이도현 (OCR)
1. `P001_20261114_235530` 에서 날짜 `2027.03.21` 을 `2027.01.21` 로 높은 신뢰도로 읽어서, 틀린 날짜를 그대로 말했다 (`표시된 날짜는 내년 1월 21일이에요`). 점·숫자 오인식은 추출에서 막기 어렵다.
2. S005 점 글씨는 `2020.12.24`(0.86)로 읽었다. 통합 쪽에서 점을 이어 붙여 다시 읽게 해서 `2026.12.24` 로 맞췄다.

### 박세준 (안내 문장·통합) 남은 일
- 혼입 문구를 못 찾았을 때 '등록한 알레르기 성분은 찾지 못했어요'는 괜찮다는 말로 들린다. '함유 표시에는 등록한 성분이 없어요. 같은 시설 안내는 못 찾았어요'처럼 나눌지 정하기 (요약이 2~3초 길어짐).
- 실제 서버에서 edge-tts 확인, 코랩 T4 에서 팀 엔진 속도 재기, 폰 리허설.
