"""5 號支援的事故類型：下結論時每個類型各自需要的設定，集中在這裡。

追問流程（要問哪些欄位、順序）在 `flow.py`，判斷規則在 `judge.py`；這裡把兩者和「哪些險種核對過、
出處查什麼」接起來，`agent.py` 只查這張表，不再寫死 `if type_code == ...`。

新增一個事故類型時要改的地方：
1. 平台的事故類型與追問欄位（`incident_catalog.json`，平台資料，動之前先回報）。
2. `flow.py`：類型代碼、`SUPPORTED_TYPES`；欄位要調整順序或補選項時加進 `_ARRANGE_FIELDS`；
   LLM 判斷不出類型時的關鍵字退路 `guess_type`。
3. `judge.py`：依條款寫判斷規則，回傳 `Judgement`。
4. 這個檔案的 `INCIDENT_TYPES`：逐條核對過條款的險種、出處查詢字。
5. 量測劇本（`make eval-incident`）與行為快照（`test_golden_conversations.py`）。
"""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date

from app.agents.incident import flow
from app.agents.incident.judge import (
    ILLNESS,
    ILLNESS_CODE,
    INJURY,
    INJURY_CODE,
    KIND_KEY,
    Judgement,
    judge_baggage_loss,
    judge_flight_delay,
    judge_medical,
)
from app.contracts.common import CoverageRef

# 判斷一個險種的結論：(已知狀況, 保險期間開始, 結束, 險種代碼) → 結論
Judge = Callable[[dict[str, str], date | None, date | None, str], Judgement]
# 依已知狀況收斂要下結論的保障
NarrowCoverages = Callable[[list[CoverageRef], dict[str, str]], list[CoverageRef]]


def _same_for_every_insurer(
    judge: Callable[[dict[str, str], date | None, date | None], Judgement],
) -> Judge:
    """班機延誤、行李的條文各家相同，所有險種共用同一個結論。"""

    def judge_any(
        known: dict[str, str], start: date | None, end: date | None, _code: str
    ) -> Judgement:
        return judge(known, start, end)

    return judge_any


def _medical_matching(
    coverages: list[CoverageRef], known: dict[str, str]
) -> list[CoverageRef]:
    """就醫：生病或受傷已確定時，只留符合的險種（生病 CHUBB04、受傷 CHUBB02），拿掉另一個已核對的就醫險種。

    不符的險種列出來只會多一列紅色的「不在保障範圍」（Demo 的急性腸胃炎事故卡不該出現傷害醫療，#546）。
    保單沒有符合的險種時不拿，照舊列出不符的並寫明原因，免得整張卡變成沒有就醫保障；
    還不知道生病或受傷時兩個都留。其他險種（沒核對的）不動。"""
    match = {ILLNESS: ILLNESS_CODE, INJURY: INJURY_CODE}.get(known.get(KIND_KEY, ""))
    if match is None or not any(c.insurance_code == match for c in coverages):
        return coverages
    other = ({ILLNESS_CODE, INJURY_CODE} - {match}).pop()
    return [c for c in coverages if c.insurance_code != other]


def _keep_all(
    coverages: list[CoverageRef], _known: dict[str, str]
) -> list[CoverageRef]:
    return coverages


@dataclass(frozen=True)
class IncidentType:
    code: str
    # 依條款判斷結論；險種代碼讓就醫可以依險種分開判斷
    judge: Judge
    # 逐條核對過條款的險種：只有這些套用 `judge`，其他險種的門檻與除外可能不同，一律資訊不足
    judged_insurance_codes: frozenset[str]
    # 下結論時檢索出處用的查詢字
    citation_query: str
    # 依已知狀況收斂保障（要在算出處的險種之前做：出處只查列出的險種）
    narrow_coverages: NarrowCoverages = _keep_all
    # 平台給的保障是空的時，從保單的保障挑出已核對的險種（#233 的退路，見 `agent._coverages_of`）
    fallback_to_policy_coverages: bool = False


# judge.py 的規則依各險種的承保範圍與特別不保事項寫成。之後新增的險種要先核對再加進來，沒加的不套用規則。
INCIDENT_TYPES: dict[str, IncidentType] = {
    flow.FLIGHT_DELAY: IncidentType(
        code=flow.FLIGHT_DELAY,
        judge=_same_for_every_insurer(judge_flight_delay),
        # 條文庫裡所有對得到班機延誤的險種都已逐條核對（11/08），這三條只有用字差異
        # （「本保險契約」／「本契約」等）：富邦 FUBON03、TA46（保單代碼建的富邦享樂）、
        # 安達 CHUBB05、臺產 TFMI01 第 21–23 條，華南 HUANAN01 第 27–29 條
        judged_insurance_codes=frozenset(
            {"FUBON03", "TA46", "CHUBB05", "TFMI01", "HUANAN01"}
        ),
        citation_query="班機延誤 承保範圍 理賠文件",
    ),
    flow.BAGGAGE_LOSS: IncidentType(
        code=flow.BAGGAGE_LOSS,
        judge=_same_for_every_insurer(judge_baggage_loss),
        # 行李損失（#231）逐條核對過：FUBON03、TA49、CHUBB05、TFMI01 第 30–35 條，HUANAN01 第 36–41 條
        judged_insurance_codes=frozenset(
            {"FUBON03", "TA49", "CHUBB05", "TFMI01", "HUANAN01"}
        ),
        citation_query="行李損失 承保範圍 理賠文件",
    ),
    flow.MEDICAL: IncidentType(
        code=flow.MEDICAL,
        # 依險種分開判斷（突發疾病 CHUBB04、傷害醫療 CHUBB02）
        judge=judge_medical,
        # 只核對了安達的兩個險種：海外突發疾病健康保險（乙型）CHUBB04 第 4、5、6、8 條（11/14），
        # 傷害醫療保險 CHUBB02 第 1～4 條與主約 CHUBB01 第 2、9 條（#546）；
        # 食物中毒慰問與其他公司的就醫條文還沒核對，對到的一律資訊不足
        judged_insurance_codes=frozenset({"CHUBB04", "CHUBB02"}),
        citation_query="海外突發疾病 承保範圍 理賠文件",
        narrow_coverages=_medical_matching,
        fallback_to_policy_coverages=True,
    ),
}
