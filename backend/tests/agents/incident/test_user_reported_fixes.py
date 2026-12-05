"""使用者回報的 5 號小問題（#595、#428 留言、時數有空白）。

- #595：問完後補充「原本14:00，後面22:00起飛」被回「沒有看懂」。
  第一層：程式取到的時間沒有更正到任何東西時，照常交給模型。
  第二層：班機延誤的事故、句子裡有 HH:MM，守門說無關也不擋，交給條款問答。
  第三層：補原定、實際與改變的線索字眼。
- #428 留言：全形數字「實際１６：００」程式取不到。
- 「延誤 6 小時」數字前後有空白時程式取不到時數，描述給了時數還是追問起飛時間。
"""

import pytest
from app.agents.incident import QAResult
from app.agents.incident.agent import NOT_UNDERSTOOD_MESSAGE
from app.agents.incident.judge import (
    has_clock_time,
    parse_delay_hours,
    stated_clock_times,
)

from tests.agents.incident.test_agent_v1 import (
    SERVICES,
    agent,
    conclusion_of,
    fact,
    make_ctx,
    revising,
)

# 原定 14:00 記下了，實際時間、日期、替代班機答「不知道」：資訊不足
PLANNED_ONLY = {
    "event_type": "flight_delay",
    "date": "2026/11/12",
    "place": "成田機場",
    "dep_plan": "14:00",
    "dep_act": "不知道",
    "dep_act_date": "不知道",
    "reason": "天候",
    "first_alt": "是",
}
QA_REPLY = "依條款回答"


async def answers_qa(*_args, **_kwargs) -> QAResult:
    return QAResult(QA_REPLY)


async def unrelated(_text: str) -> str:
    return "unrelated"


def flight(**facts: str):
    return make_ctx(facts={**PLANNED_ONLY, **facts}, type_code="flight_delay")


# --- #595 第三層：線索字眼 ---


@pytest.mark.parametrize(
    "said",
    [
        "原本14:00，後面22:00起飛",
        "原本14:00，後來22:00才起飛",
        "本來14:00，結果拖到22:00",
        "表定14:00，最後22:00才飛",
        "原先 14:00，等到 22:00 終於起飛",
        "原來14:00，一直到22:00才出發",
    ],
)
def test_595_原定與實際的口語線索都取得到(said: str) -> None:
    assert stated_clock_times(said) == {"dep_plan": "14:00", "dep_act": "22:00"}


@pytest.mark.parametrize(
    "said",
    [
        "延遲到 22:00",
        "順延到22:00",
        "變成22:00起飛",
        "換成 22:00 的班機",
        "22:00 才登機",
    ],
)
def test_595_改變的說法與才起飛記成實際(said: str) -> None:
    assert stated_clock_times(said) == {"dep_act": "22:00"}


@pytest.mark.parametrize(
    "said",
    [
        "航空公司說預計 20:00 起飛",  # #394 不退步
        "後來說預計20:00起飛",
        "後來應該 20:00 會飛",
        "已經登機，22:00 起飛",  # Demo B：程式不取，交給模型
    ],
)
def test_595_推測與沒有線索的說法不取(said: str) -> None:
    assert "dep_act" not in stated_clock_times(said)


async def test_595_補充實際時間_記下並重新判斷() -> None:
    reply = await agent(revise=revising(), gate=unrelated).reply(
        flight(), "原本14:00，後面22:00起飛", "text", SERVICES
    )

    assert fact(reply, "dep_act") == "22:00"
    assert reply.message != NOT_UNDERSTOOD_MESSAGE
    assert conclusion_of(reply) == "applicable"


# --- #595 第一層：程式取到的時間沒更正到東西，照常問模型 ---


async def test_595_程式只取到記過的時間_交給模型() -> None:
    called: list[str] = []

    async def revise(text: str, _fields: list):
        called.append(text)
        return await revising(dep_act="22:00")(text, _fields)

    # 「之前」不是線索：程式只取到記過的原定 14:00
    reply = await agent(revise=revise, gate=unrelated).reply(
        flight(), "原本14:00，之前說的不對，晚上十點才飛", "text", SERVICES
    )

    assert called, "程式沒有更正到東西時要呼叫模型"
    assert fact(reply, "dep_act") == "22:00"
    assert reply.message != NOT_UNDERSTOOD_MESSAGE


# --- #595 第二層：班機延誤、句子有時間，守門說無關也不回沒看懂 ---


async def test_595_班機延誤有時間_守門說無關_交給條款問答() -> None:
    reply = await agent(revise=revising(), gate=unrelated, answer=answers_qa).reply(
        flight(), "已經登機，22:00 起飛", "text", SERVICES
    )

    assert reply.message == QA_REPLY


async def test_595_沒有時間的無關句子_照舊回沒看懂() -> None:
    reply = await agent(revise=revising(), gate=unrelated, answer=answers_qa).reply(
        flight(), "今天天氣很好", "text", SERVICES
    )

    assert reply.message == NOT_UNDERSTOOD_MESSAGE


def test_有沒有時間_全形也算() -> None:
    assert has_clock_time("２２：００ 起飛")
    assert not has_clock_time("晚上十點")


# --- #428 留言：全形數字 ---


@pytest.mark.parametrize(
    ("said", "expected"),
    [
        ("實際１６：００", {"dep_act": "16:00"}),
        ("原定１４：００，實際１６：３０", {"dep_plan": "14:00", "dep_act": "16:30"}),
    ],
)
def test_428_全形數字也取得到(said: str, expected: dict[str, str]) -> None:
    assert stated_clock_times(said) == expected


# --- 時數前後有空白 ---


@pytest.mark.parametrize(
    "said",
    ["延誤 6 小時", "延誤了 6 小時", "延誤6 小時", "延誤 6 個小時", "延誤６小時"],
)
def test_時數前後有空白也取得到(said: str) -> None:
    assert parse_delay_hours(said) == 6


def test_時數有空白_否定仍然不算() -> None:
    assert parse_delay_hours("沒有延誤 4 小時") is None
