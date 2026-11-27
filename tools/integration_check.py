"""통합 점검표: 팀 실제 사진으로 정보 추출 → 안내 문장까지 돌려 보고, 위험하게 틀린 곳을 찾는다.  담당: 박세준

    python -m tools.integration_check                     # A. 이도현 OCR 결과(팀 사진 40장)로 추출·안내 (모델 필요 없음)
    python -m tools.integration_check --photos            # + B. 배창현 실제 사진 30장을 팀 엔진 전체로 (PaddleOCR 필요)
    python -m tools.integration_check --out docs/integration_check.md

A. modules/food-package-ocr/results/ocr_all.json: 이도현이 PP-OCRv5 기준 설정으로 팀 사진 40장(10종)을 읽은 결과
   → 이서영 extract_fields·assess_risk → 박세준 compose. 정답은 이도현 gt_final.csv 를 보고 아래 TRUTH 에 적었다.
B. modules/package-ocr-preprocessing/data/raw/*.jpg: 배창현 실제 제품 사진 → 파이프라인 전체(ai2 + ai1 + ai3).

보는 것 (내 알레르기를 우유·땅콩으로 등록했다고 치고)
- 틀린 날짜를 말함: 날짜를 말했는데(남음·곧 지남·지남) 정답 날짜가 아님
- 알레르기: 내 성분이 들어 있는데 '등록한 성분은 찾지 못했어요'라고 함(놓침), 함유를 혼입으로 약하게 말함, 혼입을 함유로 세게 말함
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import time
from collections import Counter
from pathlib import Path

from packreader.config import REPO_ROOT, Config
from packreader.extract import assess_risk, canonicalize_list, extract_fields
from packreader.schema import Quality, UserProfile
from packreader.speech import compose

TODAY = dt.date(2026, 11, 27)
PROFILE = ["우유", "땅콩"]
AI1 = REPO_ROOT / "modules" / "food-package-ocr"
AI2 = REPO_ROOT / "modules" / "package-ocr-preprocessing"


def _d(s: str) -> dt.date:
    return dt.date.fromisoformat(s)


# 팀 사진 10종 정답 (이도현 data/labels/gt_final.csv 의 날짜·알레르기 줄과 products.csv 를 보고 적음)
# may=None 은 사진에 혼입 문구가 있는지 정답표로 확인할 수 없어서 혼입은 채점하지 않는다는 뜻
TRUTH: dict[str, dict] = {
    "P001": {"name": "연세두유", "dates": {_d("2027-03-21")},
             "contains": {"대두", "땅콩", "잣"}, "may": {"우유", "알류", "밀", "복숭아", "토마토", "호두", "메밀", "아황산류"}},
    "P002": {"name": "커피볶는 시골커피", "dates": {_d("2027-01-04"), _d("2027-01-05")},  # 제조일 2026.10.05 + 3개월
             "contains": set(), "may": set()},
    "P003": {"name": "팔도 비빔면", "dates": {_d("2026-11-17")}, "contains": {"밀", "대두"},
             "may": {"알류", "메밀", "우유", "돼지고기", "닭고기", "쇠고기", "땅콩", "토마토", "게", "새우", "복숭아", "오징어", "조개류"}},
    "P004": {"name": "삼양라면", "dates": {_d("2026-12-15")}, "contains": {"우유", "대두", "밀", "돼지고기", "닭고기", "쇠고기", "조개류"},
             "may": {"알류", "메밀", "땅콩", "고등어", "게", "새우", "토마토", "호두", "오징어", "잣"}},
    "P005": {"name": "오징어 짬뽕", "dates": {_d("2027-02-20")},
             "contains": {"알류", "우유", "대두", "밀", "돼지고기", "토마토", "새우", "쇠고기", "오징어", "조개류"},
             "may": {"메밀", "땅콩", "고등어", "게", "호두", "잣", "닭고기"}},
    "P006": {"name": "짜파게티 범벅", "dates": {_d("2027-01-01")}, "contains": {"밀", "대두", "알류", "우유", "새우", "돼지고기", "쇠고기"},
             "may": {"메밀", "땅콩", "잣", "고등어", "게", "토마토", "호두", "닭고기", "오징어", "조개류"}},
    "P007": {"name": "팽이버섯 미소된장국", "dates": {_d("2027-09-03")}, "contains": {"대두", "밀", "조개류"},
             "may": {"알류", "우유", "메밀", "땅콩", "고등어", "게", "새우", "돼지고기", "복숭아", "토마토", "호두", "닭고기", "쇠고기", "오징어", "아황산류", "잣"}},
    "P008": {"name": "m&m's", "dates": {_d("2027-07-11")}, "contains": {"우유", "대두"}, "may": None},
    "P009": {"name": "몬스터", "dates": {_d("2028-10-05")}, "contains": set(),
             "may": {"우유", "대두", "복숭아", "토마토", "메밀", "땅콩", "아황산류", "밀"}},
    "P010": {"name": "고소한 치즈 후랑크", "dates": {_d("2026-12-09")},
             "contains": {"알류", "돼지고기", "우유", "대두", "밀", "쇠고기", "토마토", "닭고기"},
             "may": {"메밀", "땅콩", "고등어", "게", "새우", "복숭아", "조개류", "호두", "오징어", "아황산류", "잣"}},
}
# 배창현 사진 7종 정답 (data/labels/labels.csv). 혼입 문구는 정답표에 없어서 채점하지 않는다
TRUTH_AI2: dict[str, dict] = {
    "p01": {"name": "매운새우깡", "dates": {_d("2027-04-14")},
            "contains": {"밀", "새우", "대두", "우유", "토마토", "게", "돼지고기", "쇠고기"}, "may": None},
    "p02": {"name": "코카-콜라 제로", "dates": set(), "elsewhere": True, "contains": set(), "may": None},
    "p03": {"name": None, "dates": set(), "contains": None, "may": None},  # 알레르기 줄이 함유/혼입 구분 없이 적혀 있다
    "p04": {"name": None, "dates": {_d("2027-08-26")}, "contains": None, "may": None},
    "p05": {"name": "오모리 김치찌개라면", "dates": set(), "contains": {"우유", "대두", "밀", "새우", "돼지고기", "쇠고기"}, "may": None},
    "p06": {"name": None, "dates": {_d("2027-03-14")}, "contains": None, "may": None},
    "p07": {"name": None, "dates": {_d("2027-01-02")}, "contains": {"닭고기", "대두", "알류", "밀"}, "may": None},
}


def judge(fields, risk, truth: dict, profile: list[str], speech: str) -> dict:
    """날짜·알레르기를 정답과 비교한 판정 (한 사진). 알레르기는 실제로 말한 문장(speech)을 기준으로 본다."""
    out: dict = {}
    e = fields.expiry
    if e.date and e.status in ("ok", "soon", "expired"):
        out["date"] = "맞음" if e.date in truth["dates"] else ("틀림" if truth["dates"] else "정답 없음")
    elif e.status == "elsewhere":
        out["date"] = "다른 면"
    else:
        out["date"] = "보류"  # 날짜를 말하지 않음

    mine = set(canonicalize_list(profile))
    a = fields.allergens
    said_c, said_m = set(a.user_hits), set(a.user_may_hits)
    if truth.get("contains") is None:
        out["allergen"] = "-"
        return out
    true_c = truth["contains"] & mine
    true_m = (truth["may"] or set()) & mine - true_c
    known_may = truth["may"] is not None
    # 알레르기 표시를 읽었고 확실하지 않다고도 말하지 않았는데 내 성분을 말하지 않으면 '놓침' (사용자는 괜찮다고 알아듣는다)
    uncertain = "확실하지 않아요" in speech
    reassured = bool(a.contains or a.may_contain) and not uncertain
    issues = []
    for x in sorted(true_c):
        if x in said_m:
            issues.append(f"{x} 함유→혼입(약하게)")
        elif x not in said_c and reassured:
            issues.append(f"{x} 함유 놓침")
    for x in sorted(said_c - true_c):  # 함유 목록은 정답표에 있으니 혼입 정답이 없어도 채점한다
        if not known_may:
            issues.append(f"{x} 함유 목록에 없는데 함유라고 함(세게)")
        else:
            issues.append(f"{x} 혼입→함유(세게)" if x in true_m else f"{x} 없는데 함유라고 함")
    if known_may:
        for x in sorted(true_m):
            if x not in said_m and x not in said_c and reassured:
                issues.append(f"{x} 혼입 놓침")
        for x in sorted(said_m - true_m - true_c):
            issues.append(f"{x} 없는데 혼입이라고 함")
    # 내 성분이 실제로 있는데 하나도 말하지 않고 '등록한 성분은 찾지 못했어요'라고 함 = 위험 놓침
    out["miss_all"] = bool(true_c or (known_may and true_m)) and "등록한 알레르기 성분은 찾지 못했어요" in speech
    if issues:
        out["allergen"] = ", ".join(issues)
    elif not (a.contains or a.may_contain):
        out["allergen"] = "표시 못 찾음"
    elif uncertain:
        out["allergen"] = "확실하지 않다고 말함"
    else:
        out["allergen"] = "맞음"
    return out


def check_ocr_json(path: Path, profile: list[str]) -> list[dict]:
    from extraction.adapters import to_input

    cfg = Config()
    prof = UserProfile(allergens=profile)
    rows = []
    for item in json.loads(path.read_text(encoding="utf-8")):
        inp = to_input(item)
        f = extract_fields(inp.boxes, prof, TODAY, cfg)
        r = assess_risk(f, prof)
        n = sum(b.conf >= cfg.min_box_conf and len(b.text.strip()) >= 2 for b in inp.boxes)
        s = compose(f, r, Quality(), prof, TODAY, n, cfg)
        pid = item["image"][:4]
        rows.append({"image": item["image"], "pid": pid, "boxes": len(inp.boxes), "fields": f, "risk": r,
                     "speech": s.summary, **judge(f, r, TRUTH[pid], profile, s.summary)})
    return rows


def check_photos(paths: list[Path], profile: list[str]) -> list[dict]:
    from packreader.pipeline import Pipeline

    pipe = Pipeline(Config(preprocess_engine="ai2", ocr_engine="ai1", tts_engines=(), warmup=False))
    pipe.warmup()
    prof = UserProfile(allergens=profile)
    rows = []
    for p in paths:
        t0 = time.perf_counter()
        res = pipe.analyze(p, profile=prof, today=TODAY, with_audio=False)
        pid = p.stem[:3]
        truth = TRUTH_AI2[pid]
        j = judge(res.fields, res.risk, truth, profile, res.speech.summary)
        if truth.get("elsewhere"):
            j["date"] = "맞음(다른 면)" if res.fields.expiry.status == "elsewhere" else j["date"]
        rows.append({"image": p.name, "pid": pid, "sec": time.perf_counter() - t0, "res": res, **j})
    return rows


def _md_cell(x) -> str:
    return str(x).replace("|", "/").replace("\n", " ")


def _summary(rows: list[dict]) -> list[str]:
    dates = Counter(r["date"] for r in rows)
    algs = Counter("문제 있음" if any(k in r["allergen"] for k in ("놓침", "약하게", "세게", "없는데")) else r["allergen"] for r in rows)
    out = [
        f"- 사진 {len(rows)}장. 날짜: " + ", ".join(f"{k} {v}" for k, v in dates.most_common()),
        "- 알레르기(내 성분 기준): " + ", ".join(f"{k} {v}" for k, v in algs.most_common()),
    ]

    def said_date(r) -> str:
        fields = r["fields"] if "fields" in r else r["res"].fields
        return f"말한 날짜 {fields.expiry.date}"

    groups = [
        ("**틀린 날짜를 말함**", lambda r: r["date"] == "틀림", said_date),
        ("**위험 놓침: 내 성분이 있는데 하나도 말하지 않고 '등록한 알레르기 성분은 찾지 못했어요'**",
         lambda r: r.get("miss_all"), lambda r: r["allergen"]),
        ("**함유를 혼입으로 약하게 말함**", lambda r: "약하게" in r["allergen"], lambda r: r["allergen"]),
        ("함유 성분을 일부 빠뜨림 (다른 경고는 함)", lambda r: "함유 놓침" in r["allergen"] and not r.get("miss_all"),
         lambda r: r["allergen"]),
        ("혼입 성분을 일부 빠뜨림 (다른 경고는 함)", lambda r: "혼입 놓침" in r["allergen"] and not r.get("miss_all"),
         lambda r: r["allergen"]),
        ("혼입을 함유로 세게 말하거나 없는 성분을 말함", lambda r: "세게" in r["allergen"] or "없는데" in r["allergen"],
         lambda r: r["allergen"]),
    ]
    for title, pred, detail in groups:
        found = ", ".join(f"`{r['image'][:20]}` ({detail(r)})" for r in rows if pred(r))
        if found:
            out.append(f"- {title}: {found}")
    return out


def to_markdown(a_rows: list[dict], b_rows: list[dict] | None, profile: list[str]) -> str:
    out = [
        "# 통합 점검표",
        "",
        f"`python -m tools.integration_check{' --photos' if b_rows is not None else ''}` 로 만든 표다. "
        f"기준 날짜 {TODAY}, 내 알레르기 {'·'.join(profile)}. 정답은 tools/integration_check.py 의 TRUTH (팀 정답표를 보고 적음).",
        "",
        "판정: 날짜 `맞음`·`틀림`(말한 날짜가 정답이 아님)·`보류`(날짜를 말하지 않음)·`다른 면`. "
        "알레르기 `맞음`·`표시 못 찾음`(못 읽었다고 말함)·`확실하지 않다고 말함`·`놓침`(성분 표시는 읽었는데 내 성분이 없다고 함)·"
        "`함유→혼입(약하게)`·`혼입→함유(세게)`.",
        "",
        "## A. 팀 사진 40장: 이도현 OCR 결과 → 이서영 추출 → 박세준 안내",
        "",
        *_summary(a_rows),
        "",
        "| 사진 | 제품 | 날짜 | 알레르기 | 위험도 | 바로 읽어 주는 말 |",
        "|---|---|---|---|---|---|",
    ]
    for r in a_rows:
        f = r["fields"]
        date = f"{f.expiry.date or '-'} ({f.expiry.status}) → {r['date']}"
        out.append(f"| {r['image'][:20]} | {TRUTH[r['pid']]['name']} | {_md_cell(date)} | {_md_cell(r['allergen'])} | "
                   f"{r['risk'].level} | {_md_cell(r['speech'])} |")
    if b_rows is not None:
        secs = [r["sec"] for r in b_rows]
        out += [
            "",
            "## B. 배창현 실제 사진: 파이프라인 전체 (전처리 ai2 → OCR ai1 → 추출 ai3 → 안내)",
            "",
            f"CPU 2코어에서 한 장 평균 {sum(secs) / len(secs):.1f}초 (최대 {max(secs):.1f}초). 파일 이름의 c 번호는 촬영 조건 "
            "(c0 정상, c1 저조도, c2 반사광, c3 흔들림, c4 구김, c5 원거리, c6 회전).",
            "",
            *_summary(b_rows),
            "",
            "| 사진 | 보정 | 품질·재촬영 | 날짜 | 알레르기 | 시간 | 바로 읽어 주는 말 |",
            "|---|---|---|---|---|---|---|",
        ]
        for r in b_rows:
            res = r["res"]
            q = res.quality
            qual = f"{','.join(q.raw_issues) or '-'}" + (f" / 재촬영({q.retake_reason})" if q.retake else "")
            f = res.fields
            date = f"{f.expiry.date or '-'} ({f.expiry.status}) → {r['date']}"
            out.append(f"| {r['image']} | {_md_cell(','.join(res.preprocess_ops) or '-')} | {_md_cell(qual)} | {_md_cell(date)} | "
                       f"{_md_cell(r['allergen'])} | {r['sec']:.1f}s | {_md_cell(res.speech.summary)} |")
    return "\n".join(out) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="팀 실제 사진으로 통합 점검표 만들기")
    ap.add_argument("--ocr-json", default=str(AI1 / "results" / "ocr_all.json"))
    ap.add_argument("--photos", action="store_true", help="배창현 실제 사진을 팀 엔진 전체로 (PaddleOCR 필요)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    a_rows = check_ocr_json(Path(args.ocr_json), PROFILE)
    b_rows = check_photos(sorted((AI2 / "data" / "raw").glob("*.jpg")), PROFILE) if args.photos else None
    md = to_markdown(a_rows, b_rows, PROFILE)
    print(md)
    if args.out:
        Path(args.out).write_text(md, encoding="utf-8")


if __name__ == "__main__":
    main()
