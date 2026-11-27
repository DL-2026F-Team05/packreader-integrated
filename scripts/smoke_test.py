"""시연 서버 점검: 떠 있는 웹 데모 서버에 샘플·실제 사진을 보내서 끝까지 도는지 본다.  담당: 박세준

    python scripts/smoke_test.py                              # http://localhost:8000
    python scripts/smoke_test.py --url https://xxxx.trycloudflare.com
    python scripts/smoke_test.py --photos 사진1.jpg 사진2.jpg  # 내 사진 올려 보기

확인하는 것
1. /api/health: 어떤 엔진으로 떠 있는지 (팀 모듈이면 preprocess=ai2, ocr=ai1, extract=ai3)
2. 합성 샘플 6장 (sample_id) + 실제 제품 사진 몇 장 (업로드): 응답, 위험도, 안내 문장, 단계별 시간, 오류
3. 요약 음성 파일이 실제로 내려받아지는지 (서버 TTS 가 되면)
하나라도 실패하면 종료 코드 1. 표준 라이브러리만 쓴다 (서버가 아닌 PC 에서도 그냥 돌아가게).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PHOTOS = [  # 배창현 레포의 실제 제품 사진 (정상, 구김, 뒤집힘, 원거리)
    "modules/package-ocr-preprocessing/data/raw/p01_c0_1.jpg",
    "modules/package-ocr-preprocessing/data/raw/p01_c4_3.jpg",
    "modules/package-ocr-preprocessing/data/raw/p07_c6_2.jpg",
    "modules/package-ocr-preprocessing/data/raw/p05_c0_1.jpg",
]


def _request(url: str, data: bytes | None = None, headers: dict | None = None, timeout: float = 180):
    req = urllib.request.Request(url, data=data, headers=headers or {})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = r.read()
        return r.status, body, time.perf_counter() - t0, r.headers.get("Content-Type", "")


def _multipart(fields: dict[str, str], files: dict[str, tuple[str, bytes, str]]) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    parts: list[bytes] = []
    for k, v in fields.items():
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    for k, (name, data, mime) in files.items():
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"; filename="{name}"\r\n'
            f"Content-Type: {mime}\r\n\r\n".encode() + data + b"\r\n"
        )
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def analyze(base: str, fields: dict, files: dict | None = None) -> tuple[dict, float]:
    body, ctype = _multipart(fields, files or {})
    status, raw, sec, _ = _request(base + "/api/analyze", body, {"Content-Type": ctype})
    if status != 200:
        raise RuntimeError(f"HTTP {status}")
    return json.loads(raw), sec


def show(label: str, d: dict, sec: float) -> bool:
    t = d.get("timing_ms", {})
    stages = ", ".join(f"{k} {v / 1000:.1f}s" for k, v in t.items() if k != "total")
    errors = d.get("errors") or []
    ok = not errors and bool(d.get("speech"))
    mark = "OK " if ok else "!! "
    print(f"{mark}{label}  ({sec:.1f}s 응답 / 서버 {t.get('total', 0) / 1000:.1f}s: {stages})")
    print(f"     위험도 {d['risk']['level']} {d['risk']['reasons']}  보정 {d.get('preprocess_ops') or '-'}  엔진 {d.get('engines')}")
    print(f"     → {d['speech']['summary'] if d.get('speech') else '(안내 문장 없음)'}")
    for e in errors:
        print(f"     오류: {e['stage']}: {e['message']}")
    return ok


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="시연 서버 점검")
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--photos", nargs="*", default=None, help="올려 볼 사진 (기본: 배창현 레포 실제 사진 4장)")
    ap.add_argument("--allergens", nargs="*", default=["우유", "땅콩"])
    ap.add_argument("--today", default=None, help="소비기한 기준 날짜 YYYY-MM-DD (기본: 서버의 한국 날짜)")
    ap.add_argument("--no-samples", action="store_true", help="합성 샘플은 건너뛰기")
    args = ap.parse_args(argv)
    base = args.url.rstrip("/")
    failed = 0

    try:
        _, raw, sec, _ = _request(base + "/api/health", timeout=30)
    except (urllib.error.URLError, TimeoutError) as exc:
        print(f"서버에 연결하지 못했어요: {base} ({exc}). scripts/run_server.sh 로 서버를 먼저 띄우세요.")
        return 1
    h = json.loads(raw)
    print(f"서버 {base}  ({sec:.2f}s)")
    print(f"  전처리 {h.get('preprocess')} / OCR {h.get('ocr')} / 영역 검출 {h.get('detector')} / 정보 추출 {h.get('extract')}")
    print(f"  TTS 설정 {h['tts']['configured']} 사용 가능 {h['tts']['available']} {h['tts']['errors'] or ''}")
    for m in h.get("modules", []):
        print(f"  모듈 {m['key']} {m['repo']} ({m['role']}, {m['owner']}): {'있음' if m['present'] else '없음'}")
    if h.get("ocr") == "dummy":
        print("  ※ OCR 이 가짜(dummy)라 실제 사진은 글자를 못 읽어요. 팀 모듈로 보려면 PACK_OCR=ai1 PACK_PREPROCESS=ai2")

    common = {"allergens": json.dumps(args.allergens, ensure_ascii=False), "audio": "true"}
    if args.today:
        common["today"] = args.today

    results = []
    if not args.no_samples:
        _, raw, _, _ = _request(base + "/api/samples", timeout=30)
        print(f"\n[합성 샘플] 내 알레르기: {', '.join(args.allergens)}")
        for s in json.loads(raw):
            try:
                d, sec = analyze(base, {**common, "sample_id": s["id"]})
                failed += not show(f"{s['id']} {s['title']}", d, sec)
                results.append(d)
            except Exception as exc:
                failed += 1
                print(f"!! {s['id']}: {exc}")

    photos = args.photos if args.photos is not None else [str(ROOT / p) for p in DEFAULT_PHOTOS]
    photos = [p for p in photos if Path(p).exists()]
    if photos:
        print("\n[사진 올리기]")
    for p in photos:
        path = Path(p)
        try:
            d, sec = analyze(base, common, {"image": (path.name, path.read_bytes(), "image/jpeg")})
            failed += not show(path.name, d, sec)
            results.append(d)
        except Exception as exc:
            failed += 1
            print(f"!! {path.name}: {exc}")

    audio = next((d["audio"] for d in results if d.get("audio")), None)
    if audio:
        try:
            _, raw, sec, ctype = _request(base + audio["url"], timeout=30)
            print(f"\n[음성] {audio['engine']} {len(raw) // 1024}KB {ctype} ({sec:.2f}s)")
            failed += len(raw) == 0
        except Exception as exc:
            failed += 1
            print(f"\n!! 음성 파일을 받지 못했어요: {exc}")
    else:
        print("\n[음성] 서버 음성 없음 → 화면에서는 브라우저 음성으로 읽어요 (PACK_TTS 확인)")

    print(f"\n{'모두 통과' if not failed else f'실패 {failed}건'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
