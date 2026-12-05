"""行為鎖定（golden）測試：用假的服務走完整段對話，把每一輪的 `IncidentReply` 存成快照。

重構 5 號時，這份快照不能變；快照變了就代表行為變了，要確認是刻意的改動。
刻意改行為（修 bug、改說法）時，重新產生快照，並在 PR 說明哪些對話變了、為什麼：

    UPDATE_GOLDEN=1 uv run pytest tests/agents/incident/test_golden_conversations.py

對話紀錄照平台的做法累積：每輪把助手的回覆與旅客的下一句加進 `ctx.messages`，
狀況依 `reply.facts` 合併，回報事故類型後 `ctx.incident_type_code` 跟著更新。
這樣追問次數上限（`_give_up_on_stuck`）與「剛問過同一題」的判斷都和正式環境一樣。
"""

import json
import os
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import pytest
from app.agents.incident import ExtractResult
from app.contracts import AgentServices, IncidentContext, IncidentReply
from app.contracts.common import FactView, MessageView, RuleRef
from app.contracts.incident_agent import InputMode

from tests.agents.incident.test_agent_v1 import (
    agent,
    answers_qa,
    baggage_ctx,
    make_ctx,
)
from tests.agents.incident.test_demo_script import A_SENTENCE, B_SENTENCE, medical_ctx

SNAPSHOT = Path(__file__).parent / "snapshots" / "golden_conversations.json"
START, END = date(2027, 9, 6), date(2027, 9, 11)

RULE = RuleRef(
    insurance_code="FUBON03",
    article_no=21,
    section="第三章 班機延誤保險(定額給付-累進式)",
    title="承保範圍",
    content="班機延誤保險條文原文",
    page_start=10,
    page_end=10,
)


async def one_rule(_query: str, **_options) -> list[RuleRef]:
    return [RULE]


SERVICES = AgentServices(search_rules=one_rule)


@dataclass(frozen=True)
class Turn:
    """旅客的一句話，和這一輪假的 LLM 會回什麼。"""

    said: str
    mode: InputMode = "text"
    extract: dict[str, str] = field(default_factory=dict)  # 假的聽懂取出的欄位
    revise: dict[str, str] | None = None  # 假的判斷更正取出的欄位；None = 沒有更正
    new_situation: bool = False  # 假的判斷更正回報「另一件新的事」
    gate: str = "related"  # 假的 Jev 守門結果


@dataclass(frozen=True)
class Script:
    description: str
    event_type: str | None  # 第一句假的聽懂回報的事故類型
    first: dict[str, str]  # 第一句假的聽懂取出的欄位
    turns: list[Turn]
    medical: bool = False  # 用安達基礎型保單（就醫劇本）
    baggage: bool = False  # 富邦保單加上行李遺失保障（行李劇本）
    first_gate: str = "related"


SCRIPTS: dict[str, Script] = {
    "Demo B 班機延誤：照劇本答完": Script(
        description=B_SENTENCE,
        event_type="flight_delay",
        first={"reason": "天候", "place": "成田機場"},
        turns=[
            Turn("9/7"),
            Turn("14:00", extract={"dep_plan": "14:00"}),
            Turn("22:00", extract={"dep_act": "22:00"}),
            Turn("9/7"),
            Turn("是", "quick_reply"),
        ],
    ),
    "Demo B 問完後：條款問答、更正原定時間、更正時數、新狀況": Script(
        description=B_SENTENCE,
        event_type="flight_delay",
        first={"reason": "天候", "place": "成田機場"},
        turns=[
            Turn("9/7"),
            Turn("14:00", extract={"dep_plan": "14:00"}),
            Turn("22:00", extract={"dep_act": "22:00"}),
            Turn("9/7"),
            Turn("是", "quick_reply"),
            Turn("延誤 8 小時可以賠多少？"),
            Turn("我講錯了，原定是 13:00"),
            Turn("其實只有兩個小時"),
            Turn("另外我的行李也被偷了", new_situation=True),
        ],
    ),
    "Demo A 就醫：照劇本答完": Script(
        description=A_SENTENCE,
        event_type="medical",
        first={"place": "新宿", "kind": "生病"},
        medical=True,
        turns=[
            Turn("9/7"),
            Turn("否", "quick_reply"),
            Turn("是", "quick_reply"),
        ],
    ),
    "班機延誤短句：多題不知道、還不確定": Script(
        description="班機延誤了",
        event_type="flight_delay",
        first={},
        turns=[
            Turn("9/7"),
            Turn("在桃園機場", extract={"place": "桃園機場"}),
            Turn("還不確定"),
            Turn("不知道", "quick_reply"),
            Turn("不清楚"),
            Turn("否", "quick_reply"),
        ],
    ),
    "班機延誤：追問中更正前一題": Script(
        description="班機延誤了，在成田機場，颱風",
        event_type="flight_delay",
        first={"place": "成田機場", "reason": "天候"},
        turns=[
            Turn("9/7"),
            Turn("14:00", extract={"dep_plan": "14:00"}),
            Turn("剛剛打錯了，原定是 13:00", revise={"dep_plan": "13:00"}),
            Turn("23:30", extract={"dep_act": "23:30"}),
            Turn("9/7"),
            Turn("是", "quick_reply"),
        ],
    ),
    "班機延誤：描述直接給延誤時數": Script(
        description="班機在成田機場延誤了 6 小時，因為颱風",
        event_type="flight_delay",
        first={"place": "成田機場", "reason": "天候"},
        turns=[
            Turn("9/7"),
            Turn("是", "quick_reply"),
        ],
    ),
    "班機延誤：點選延誤時數區間": Script(
        description="班機延誤了，在成田機場，颱風",
        event_type="flight_delay",
        first={"place": "成田機場", "reason": "天候"},
        turns=[
            Turn("9/7"),
            Turn("不記得幾點，但延誤 4 小時以上", "quick_reply"),
            Turn("是", "quick_reply"),
        ],
    ),
    "行李被偷：照順序答完": Script(
        description="行李在大阪的飯店被偷了",
        event_type="baggage_loss",
        first={"place": "大阪"},
        baggage=True,
        turns=[
            Turn("9/7"),
            Turn("是", "quick_reply"),
            Turn("沒有", "quick_reply"),
            Turn("相機和衣服", extract={"what": "相機和衣服"}),
            Turn("被偷的東西要附什麼證明？"),
        ],
    ),
    "行李：模型判不出怎麼不見，問到底": Script(
        description="行李不見了",
        event_type="baggage_loss",
        first={},
        baggage=True,
        turns=[
            Turn("9/7"),
            Turn("在大阪", extract={"place": "大阪"}),
            Turn("託運的行李沒有出來", "quick_reply"),
            Turn("不知道", "quick_reply"),
            Turn("不知道", "quick_reply"),
            Turn("不知道", "quick_reply"),
        ],
    ),
    "就醫：受傷短句": Script(
        description="我骨折了",
        event_type=None,
        first={},
        medical=True,
        turns=[
            Turn("9/7"),
            Turn("東京", extract={"place": "東京"}),
            Turn("受傷", "quick_reply"),
            Turn("是", "quick_reply"),
            Turn("否", "quick_reply"),
        ],
    ),
    "不支援的類型：班機取消": Script(
        description="班機被取消了",
        event_type="flight_cancel",
        first={},
        turns=[],
    ),
    "守門：和理賠無關": Script(
        description="推薦我東京好吃的拉麵",
        event_type=None,
        first={},
        turns=[],
        first_gate="unrelated",
    ),
    "守門：不確定": Script(
        description="今天好累",
        event_type=None,
        first={},
        turns=[],
        first_gate="unsure",
    ),
    "同一題一直答不出來：問滿上限記不知道": Script(
        description="班機延誤了，在成田機場，颱風",
        event_type="flight_delay",
        first={"place": "成田機場", "reason": "天候"},
        turns=[Turn("嗯")] * 4 + [Turn("否", "quick_reply")] * 3,
    ),
}


def _gate(verdict: str):
    async def gate(_text: str) -> str:
        return verdict

    return gate


def _extract(event_type: str | None, answers: dict[str, str]):
    async def extract(_text: str, _fields: list) -> ExtractResult:
        return ExtractResult(event_type=event_type, answers=answers)

    return extract


def _revise(turn: Turn):
    async def revise(_text: str, _fields: list) -> ExtractResult:
        if turn.new_situation:
            return ExtractResult(new_situation=True)
        return ExtractResult(answers=turn.revise or {})

    return revise


def _context(
    script: Script,
    facts: dict[str, str],
    messages: list[MessageView],
    type_code: str | None,
) -> IncidentContext:
    if script.medical:
        base = medical_ctx(description=script.description)
    elif script.baggage:
        base = baggage_ctx(description=script.description, start=START, end=END)
    else:
        base = make_ctx(description=script.description, start=START, end=END)
    return base.model_copy(
        update={
            "facts": [FactView(fact_key=k, label=k, value=v) for k, v in facts.items()],
            "messages": messages,
            "incident_type_code": type_code,
        }
    )


def _record(said: str, reply: IncidentReply) -> dict[str, object]:
    return {"said": said, "reply": reply.model_dump(mode="json")}


async def play(script: Script) -> list[dict[str, object]]:
    facts: dict[str, str] = {}
    messages = [MessageView(role="user", content=script.description)]
    type_code: str | None = None

    def absorb(reply: IncidentReply) -> None:
        nonlocal type_code
        facts.update({u.fact_key: u.value for u in reply.facts})
        type_code = reply.incident_type_code or type_code
        messages.append(MessageView(role="assistant", content=reply.message))

    first = await agent(
        gate=_gate(script.first_gate),
        extract=_extract(script.event_type, script.first),
        answer=answers_qa,
    ).start(_context(script, facts, messages, type_code), SERVICES)
    log = [_record(script.description, first)]
    absorb(first)
    for turn in script.turns:
        messages.append(MessageView(role="user", content=turn.said))
        reply = await agent(
            gate=_gate(turn.gate),
            extract=_extract(None, turn.extract),
            answer=answers_qa,
            revise=_revise(turn),
        ).reply(
            # 平台先存旅客這句話再組 ctx（routes/incidents.py），所以 messages 含這句
            _context(script, facts, messages, type_code),
            turn.said,
            turn.mode,
            SERVICES,
        )
        log.append(_record(turn.said, reply))
        absorb(reply)
    return log


def _load() -> dict[str, object]:
    if not SNAPSHOT.exists():
        return {}
    return json.loads(SNAPSHOT.read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", list(SCRIPTS))
async def test_對話行為和快照一致(name: str) -> None:
    got = await play(SCRIPTS[name])
    if os.environ.get("UPDATE_GOLDEN"):
        snapshot = _load()
        snapshot[name] = got
        SNAPSHOT.write_text(
            json.dumps(
                {k: snapshot[k] for k in SCRIPTS if k in snapshot},
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return
    snapshot = _load()
    assert name in snapshot, "沒有這段對話的快照：用 UPDATE_GOLDEN=1 產生"
    assert got == snapshot[name]
