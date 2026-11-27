# 패키지 읽어주기 · 통합 레포 (packreader-integrated)

시각장애인을 위한 식품 포장 인식 시스템. 포장 사진에서 글자를 읽고, 소비기한과 알레르기 성분을 골라 **위험한 정보부터** 음성으로 알려 준다.

2026년 2학기 딥러닝 Team05. 팀원 레포 네 개를 한곳에 모아 **사진 한 장 → 음성 안내**까지 실제 모듈로 도는 시연용 레포다.

[![tests](https://github.com/DL-2026F-Team05/packreader-integrated/actions/workflows/tests.yml/badge.svg)](https://github.com/DL-2026F-Team05/packreader-integrated/actions/workflows/tests.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DL-2026F-Team05/packreader-integrated/blob/main/notebooks/00_setup_and_demo.ipynb)

## 흐름

```mermaid
flowchart LR
  A[사진] --> B[품질 진단·보정·방향 확인<br/>배창현 AI 2]
  B --> C[OCR PP-OCRv5<br/>이도현 AI 1]
  C --> D[정보 추출·위험 판단<br/>이서영 AI 3]
  D --> E[안내 문장·TTS·웹 데모<br/>박세준 AI 4]
```

모든 단계는 결과 형식 하나(`packreader/schema.py`의 `AnalysisResult`)를 채워 넘긴다. 단계 하나가 실패해도 멈추지 않고 다음으로 넘어가서, 사용자는 "다시 찍어 주세요" 같은 안내라도 듣는다.

## 레포 구성

| 폴더 | 내용 | 담당 | 원래 레포 |
|---|---|---|---|
| `modules/food-package-ocr/` | OCR 엔진(PaddleOCR PP-OCRv5 기준 설정), 팀 사진 정답표, CER 실험 | 이도현 | [food-package-ocr](https://github.com/DL-2026F-Team05/food-package-ocr) |
| `modules/package-ocr-preprocessing/` | 품질 진단, 명암·노이즈·확대 보정, 회전 확인, 촬영 조건별 실험 | 배창현 | [package-ocr-preprocessing](https://github.com/DL-2026F-Team05/package-ocr-preprocessing) |
| `modules/package-info-extraction/` | 제품명·소비기한·알레르기 추출, 날짜 정규화, 위험 판단 | 이서영 | [package-info-extraction](https://github.com/DL-2026F-Team05/package-info-extraction) |
| `packreader/` | 전체 연결(파이프라인), 팀원 모듈 어댑터, 안내 문장, TTS | 박세준 | [AI_tts_web](https://github.com/DL-2026F-Team05/AI_tts_web) |
| `app/` | 웹 데모 (FastAPI + 접근성 화면) | 박세준 | AI_tts_web |
| `scripts/` | 서버 설치·실행, 시연 점검, 팀원 레포 다시 받기 | 박세준 | |
| `tests/`, `evaluation/`, `tools/`, `docs/`, `notebooks/` | 테스트, 평가, 통합 점검표, 문서, 코랩 | 공통 | AI_tts_web |

`modules/` 아래는 팀원 레포를 **git subtree** 로 그대로 넣은 것이다(커밋 기록과 작성자 그대로). 여기서는 고치지 않고, 팀원이 자기 레포를 고치면 `bash scripts/sync_modules.sh` 로 다시 받는다. 연결 방법과 통합하면서 찾은 문제는 [docs/integration.md](docs/integration.md).

## 시연 서버 띄우기

### 리눅스 서버 / 맥 / 코랩 터미널
```bash
bash scripts/setup_server.sh     # .venv 만들고 기본 + PaddleOCR + TTS 설치, 테스트까지
bash scripts/run_server.sh       # 팀 모듈 전체로 http://0.0.0.0:8000
python scripts/smoke_test.py     # (다른 창) 샘플 6장 + 실제 사진 4장을 서버로 보내 끝까지 도는지 점검
```

### 윈도우
`run_local.bat` 더블클릭: 가상환경 → 설치(PaddleOCR 포함) → 테스트 → 웹 데모를 열고 브라우저를 띄운다. 가짜 OCR 로 빨리 보려면 `run_local.bat dummy`.

### 코랩 (폰으로 시연)
위 배지로 `notebooks/00_setup_and_demo.ipynb` 를 열고 위에서부터 실행한다. 마지막 셀이 cloudflared 주소(`https://xxxx.trycloudflare.com`)를 준다. HTTPS 라서 폰 카메라로 바로 찍을 수 있다. 자세한 건 [docs/colab_guide.md](docs/colab_guide.md).

### 엔진 고르기

| 변수 | 값 | 기본 | 시연(`run_server.sh`) |
|---|---|---|---|
| `PACK_PREPROCESS` | `basic`(기준선), `ai2`(배창현 모듈) | `basic` | `ai2` |
| `PACK_OCR` | `dummy`(합성 샘플 정답), `ai1`(이도현 모듈), `easyocr`, `paddle` | `dummy` | `ai1` |
| `PACK_OCR_DEVICE` | `cpu`, `gpu:0` (ai1) | GPU 가 보이면 `gpu:0` | |
| `PACK_TTS` | 쉼표로 순서: `melo,edge,gtts,mms`, `none` | `melo,edge,gtts` | `edge,gtts` |

정보 추출은 항상 이서영 모듈(`modules/package-info-extraction/extraction`)을 쓴다. 기본값이 가짜 OCR 인 건 테스트·CI 를 모델 없이 돌리려고다.

```python
from packreader.config import Config
from packreader.pipeline import Pipeline
from packreader.schema import UserProfile

pipe = Pipeline(Config(preprocess_engine="ai2", ocr_engine="ai1"))
r = pipe.analyze("modules/package-ocr-preprocessing/data/raw/p01_c0_1.jpg", profile=UserProfile(allergens=["우유"]))
print(r.speech.summary)   # 주의하세요. 우유가 들어 있어요. 소비기한은 내년 4월 14일까지예요. 제품은 매운새우깡이에요.
```

## 테스트

```bash
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest -q                                    # 180개 (팀 엔진 테스트 3개는 PaddleOCR 이 있을 때만)
python -m pytest -q modules/package-info-extraction/tests   # 이서영 모듈 자체 테스트 (통합 상태에서)
python -m packreader.modules                           # 팀원 모듈이 불러와지는지, 어느 커밋이 들어와 있는지
python -m tools.integration_check --photos             # 팀 실제 사진으로 통합 점검표 (docs/integration_check.md)
```

GitHub Actions 가 main 에 올리거나 PR 을 열 때 위 두 테스트를 자동으로 돌린다.

## 지금 상태 (2026-11-27)

- 팀 엔진 전체로 합성 샘플 6장이 모두 기대대로 나오고, 배창현 실제 사진 30장이 CPU 2코어에서 한 장 평균 4초 안팎으로 끝까지 돈다.
- 팀 사진 40장(이도현 OCR 결과)과 실제 사진 30장으로 만든 점검표: [docs/integration_check.md](docs/integration_check.md)
- 통합하면서 찾은 문제와 담당별 요청: [docs/integration.md](docs/integration.md#통합하면서-찾은-문제)

## 문서

- [docs/integration.md](docs/integration.md): 통합 구조, 어댑터가 하는 일, 팀원 레포 다시 받기, 찾은 문제
- [docs/integration_check.md](docs/integration_check.md): 팀 실제 사진 점검표
- [docs/interface.md](docs/interface.md): 모듈끼리 주고받는 형식
- [docs/plan.md](docs/plan.md), [docs/data_guide.md](docs/data_guide.md), [docs/eval_protocol.md](docs/eval_protocol.md)
- [docs/colab_guide.md](docs/colab_guide.md): 코랩에서 개발·시연
- [docs/ai4_tts_web.md](docs/ai4_tts_web.md): 박세준 담당 결과 (안내 문장·TTS·웹 데모 화면)
- [CONTRIBUTING.md](CONTRIBUTING.md): 브랜치·PR 규칙
