"""핵심 정보 추출, 날짜 해석, 알레르겐 매칭, 위험 판단.  담당: 이서영

구현은 이서영의 package-info-extraction 레포에 있고, 통합 레포에서는 modules/package-info-extraction/extraction 을 그대로 부른다.
package-info-extraction README '합칠 때'에 적힌 방법 그대로, 이 파일과 allergens.py 두 파일만 연결용으로 바꿨다.
같은 폴더의 dates.py, fields.py, risk.py 는 AI 3 모듈이 들어오기 전 기준선이라 지금은 쓰지 않는다.

assess_risk(fields, profile) 처럼 사용자 프로필을 같이 넘기면 '알레르기를 등록했는데 표시를 못 찾음(allergen_unknown)',
'표시가 흐리거나 잘려서 확실하지 않음(allergen_uncertain)'도 판단한다. 파이프라인은 항상 같이 넘긴다.
"""

from ..modules import use as _use_module

_use_module("ai3")

from extraction import (  # noqa: E402
    ALLERGENS, assess_risk, canonical, canonicalize_list, extract, extract_fields, find_allergens,
)

__all__ = ["ALLERGENS", "canonical", "canonicalize_list", "find_allergens", "extract_fields", "assess_risk", "extract"]
