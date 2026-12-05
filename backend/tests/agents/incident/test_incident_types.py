"""事故類型設定表和追問流程對得起來：新增類型時漏改一邊，這裡會擋下。"""

from app.agents.incident import flow
from app.agents.incident.incident_types import INCIDENT_TYPES


def test_支援的類型都有下結論的設定() -> None:
    assert set(INCIDENT_TYPES) == set(flow.SUPPORTED_TYPES)


def test_設定的類型代碼和表的鍵一致() -> None:
    for code, kind in INCIDENT_TYPES.items():
        assert kind.code == code


def test_每個類型都有出處查詢字與核對過的險種() -> None:
    for kind in INCIDENT_TYPES.values():
        assert kind.citation_query.strip()
        assert kind.judged_insurance_codes
