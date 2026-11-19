# LLM_app/langgraph/graph.py

"""
Оркестратор хода: LangGraph-граф над готовыми блоками.

    #1 extract → [#2 retrieve] → #3 stash → #4 generate → #5 grade
                                                     ├─ ok            → END
                                                     ├─ hallucination → END
                                                     └─ incomplete → #7 web_search
                                                                       ├─ пусто → END
                                                                       └─ есть  → #9 generate_web → END

Почему именно так (подход №2):
    блоки пассивны и не вызывают друг друга. Каждый узел читает поля
    состояния, зовёт ОДНУ функцию блока и возвращает изменения. Куда идти
    дальше, решает ребро графа, а не `if` внутри блока. Поэтому схему можно
    прочитать в одном файле, не листая модули блоков.

Что здесь есть и чего нет:
    * есть: `TurnState`, 7 узлов-адаптеров, 3 функции-маршрута, `TURN_GRAPH`;
    * нет: записи терминального ответа (`commit` — в turn.py), стрима (#6/#8/#10
      — в turn.py и ws_lg.py), приёма вопроса (#0 — в intake.py).

Граф ациклический: ни одного ребра назад. Поэтому checkpointer, recursion_limit
и восстановление после падения не нужны.

Важно про #3:
    `stash` — единственный пишущий узел (`put_question`). Он же снимает
    `context(3)` для #4/#5/#9. Снимок должен содержать уже обогащённый вопрос
    (chunks, entities, relation_types), поэтому #1/#2 стоят ДО `stash` и
    входят в граф. `commit` намеренно снаружи: граф не имеет права записать
    терминальный ответ, если ход потом упадёт.
"""

from __future__ import annotations

import asyncio
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from .context import Context
from .generate import generate as _generate
from .generate import generate_web as _generate_web
from .grader import Verdict, grade as _grade
from .message import AssistantMessage, Chunk, UserMessage
from .rag import extract_query as _extract_query
from .rag import retrieve as _retrieve
from .web_search import format_web_for_llm, search_web

# Три исхода хода. `answer` в журнал #3 и `reply` клиенту — разные вещи,
# поэтому исход и текст выбираются отдельно (см. turn.reply_for).
Outcome = Literal["answered", "unverified", "failed"]


class TurnState(TypedDict, total=False):
    """Состояние одного хода. Живёт только внутри `TURN_GRAPH.ainvoke`.

    `session` — живой журнал #3, запись в него делает только узел `stash`.
    `snapshot` — замороженный `context(3)`, его видят #4/#5/#9.
    `answer` — терминальное сообщение для #3, его пишет `run_turn` после графа.
    """

    # Вход.
    question: str
    session: Context

    # #1 / #2.
    entities: list[str]
    relation_types: list[str]
    chunks: list[Chunk]

    # #3 stash.
    message: UserMessage
    turn: int
    snapshot: Context

    # #4 / #5.
    draft: AssistantMessage
    verdict: Verdict

    # #7 / #9 и терминальный исход.
    web_context: str
    answer: AssistantMessage
    outcome: Outcome


# ===========================================================================
# Узлы: тонкие адаптеры. Ни один узел не решает, какой блок вызвать следующим.
# ===========================================================================
async def extract(state: TurnState) -> dict:
    """#1: разобрать вопрос на сущности и типы связей."""
    query = await _extract_query(state["question"])
    return {
        "entities": query.get("entities") or [],
        "relation_types": query.get("relation_types") or [],
    }


async def retrieve_node(state: TurnState) -> dict:
    """#2: найти чанки по вопросу и сущностям."""
    chunks = await _retrieve(
        state["question"],
        state.get("entities") or [],
        state.get("relation_types") or [],
    )
    return {"chunks": chunks}


def stash(state: TurnState) -> dict:
    """#3: открыть ход и снять замороженный снимок для #4/#5/#9."""
    session = state["session"]
    message = UserMessage(
        text=state["question"],
        chunks=state.get("chunks") or [],
        entities=state.get("entities") or [],
        relation_types=state.get("relation_types") or [],
    )
    turn = session.put_question(message)
    print(f">>> #3 STASH: открыт ход {turn} (в журнале {len(session)})")
    # Снимок берёт настроенное окно (по умолчанию `context(3)`): его видят
    # #4/#5/#9, и в него уже входит открытый вопрос с чанками и entities.
    return {
        "message": message,
        "turn": turn,
        "snapshot": session.context(),
    }


async def generate_node(state: TurnState) -> dict:
    """#4: черновик ответа по чанкам. В журнал не пишется."""
    return {"draft": await _generate(state["snapshot"])}


async def grade_node(state: TurnState) -> dict:
    """#5: проверить черновик и, если вердикт терминальный, дать `answer`.

    Узел не выбирает следующий блок: `incomplete` возвращает только вердикт,
    и маршрут `route_after_grade` уводит ход в #7.
    """
    draft = state["draft"]
    verdict = await _grade(state["snapshot"], draft.text or "")

    if verdict.is_ok:
        return {"verdict": verdict, "answer": draft, "outcome": "answered"}
    if verdict.is_hallucination:
        answer = draft.update(hallucinated=True)
        return {"verdict": verdict, "answer": answer, "outcome": "unverified"}
    return {"verdict": verdict}


async def web_search_node(state: TurnState) -> dict:
    """#7: поиск в вебе. Пусто или ошибка — терминальный `failed`.

    `search_web` синхронный и ходит в сеть, поэтому уходит в отдельный поток:
    иначе он заблокировал бы event loop на время запроса к Tavily.
    """
    verdict = state["verdict"]
    query = verdict.search_query or state["question"]

    try:
        results = await asyncio.to_thread(search_web, query)
    except Exception as exc:  # сеть/Tavily: это failed, а не падение хода
        print(f">>> #7 WEB ERROR: {type(exc).__name__}: {exc}")
        results = []

    web_context = format_web_for_llm(results)
    print(f">>> #7 WEB: query={query!r} results={len(results)}")

    if not web_context:
        return {
            "web_context": "",
            "answer": AssistantMessage(text=None, source="web_search"),
            "outcome": "failed",
        }
    return {"web_context": web_context}


async def generate_web_node(state: TurnState) -> dict:
    """#9: ответ по веб-источникам, чанкам и черновику #4."""
    draft = state.get("draft")
    answer = await _generate_web(
        state["snapshot"],
        state["web_context"],
        draft.text if draft is not None else None,
    )
    return {"answer": answer, "outcome": "answered"}


# ===========================================================================
# Рёбра: только здесь решается, какой блок следующий.
# ===========================================================================
def route_after_ner(state: TurnState) -> Literal["retrieve", "stash"]:
    """Нет сущностей — #2 пропускается: искать нечего."""
    return "retrieve" if state.get("entities") else "stash"


def route_after_grade(state: TurnState) -> Literal["answered", "unverified", "web_search"]:
    """Вердикт #5 → имя ребра (см. карту в `_build_graph`)."""
    verdict = state["verdict"]
    if verdict.is_ok:
        return "answered"
    if verdict.is_hallucination:
        return "unverified"
    return "web_search"


def route_after_web(state: TurnState) -> Literal["generate_web", "failed"]:
    """Пустой веб-контекст — сразу END: #9 без источников не вызывается."""
    return "generate_web" if state.get("web_context") else "failed"


# ===========================================================================
# Сборка
# ===========================================================================
def _build_graph():
    """Собрать и скомпилировать граф одного хода.

    `compile()` без checkpointer: состояние живёт только на время `ainvoke`,
    а долгий журнал диалога — это `Context` (#3), а не состояние LangGraph.
    """
    graph = StateGraph(TurnState)

    graph.add_node("extract", extract)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("stash", stash)
    graph.add_node("generate", generate_node)
    graph.add_node("grade", grade_node)
    graph.add_node("web_search", web_search_node)
    graph.add_node("generate_web", generate_web_node)

    graph.add_edge(START, "extract")
    graph.add_conditional_edges(
        "extract",
        route_after_ner,
        {"retrieve": "retrieve", "stash": "stash"},
    )
    graph.add_edge("retrieve", "stash")
    graph.add_edge("stash", "generate")
    graph.add_edge("generate", "grade")
    graph.add_conditional_edges(
        "grade",
        route_after_grade,
        {
            "answered": END,
            "unverified": END,
            "web_search": "web_search",
        },
    )
    graph.add_conditional_edges(
        "web_search",
        route_after_web,
        {"generate_web": "generate_web", "failed": END},
    )
    graph.add_edge("generate_web", END)

    return graph.compile()


# Один скомпилированный граф на процесс. Внутри нет состояния между ходами,
# поэтому его можно вызывать конкурентно: всё, что меняется, лежит в state.
TURN_GRAPH = _build_graph()


__all__ = [
    "Outcome",
    "TurnState",
    "TURN_GRAPH",
    "extract",
    "retrieve_node",
    "stash",
    "generate_node",
    "grade_node",
    "web_search_node",
    "generate_web_node",
    "route_after_ner",
    "route_after_grade",
    "route_after_web",
]
