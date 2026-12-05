"""「託運的行李沒有出來」對不到「怎麼不見」的選項，回「這題我沒有聽懂」（使用者回報）。"""

import pytest
from app.agents.incident.flow import guess_cause
from app.agents.incident.judge import CHECKED_DAMAGED, CHECKED_LOST, THEFT

from tests.agents.incident.test_agent_v1 import (
    BAGGAGE_ANSWERED,
    SERVICES,
    agent,
    baggage_ctx,
    extractor,
    fact,
)


@pytest.mark.parametrize(
    ("said", "expected"),
    [
        ("託運的行李沒有出來", CHECKED_LOST),
        ("託運行李在轉盤找不到", CHECKED_LOST),
        ("託運的行李箱被摔壞了", CHECKED_DAMAGED),
        ("託運的行李被偷了", THEFT),
        ("託運的行李沒有被偷", None),
        ("我也不知道怎麼不見的", None),  # 沒說託運：不猜
    ],
)
def test_託運行李的說法對到選項(said: str, expected: str | None) -> None:
    assert guess_cause(said) == expected


async def test_回答託運行李沒出來_不回沒聽懂() -> None:
    facts = {k: v for k, v in BAGGAGE_ANSWERED.items() if k != "compensated"}

    reply = await agent(extract=extractor()).reply(
        baggage_ctx(facts=facts), "託運的行李沒有出來", "text", SERVICES
    )

    assert fact(reply, "cause") == CHECKED_LOST
