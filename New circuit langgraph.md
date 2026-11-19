# LangGraph-схема хода

Как блоки из `LLM_app/langgraph/` соединяются в один ход. Стиль — **оркестрация**:
блоки пассивны и только возвращают данные, а переход между ними выбирает
LangGraph по объявленным рёбрам. Ни один блок не вызывает следующий.

`langgraph` — обычная Python-библиотека (`pip install langgraph`), граф
выполняется внутри процесса FastAPI. Отдельного сервиса нет.

Редактируемая версия: `New circuit langgraph.drawio.xml`.

## Роли файлов

| Файл | Что содержит |
| --- | --- |
| `graph.py` | `TurnState`, узлы-адаптеры, `route_*`, собранный `TURN_GRAPH` |
| `turn.py` | `run_turn()`: вызов графа, `commit`, выбор текста для стрима |
| `ws_lg.py` | `reader` / `worker`: сокет, `#0`, вызов `run_turn`, отправка кадров |
| `intake.py` | `#0` приём вопроса и склейка 0,5 с |
| `rag.py` | `#1` `extract_query`, `#2` `retrieve` |
| `context.py` | `#3` журнал сессии: `put_question`, `context(3)`, `commit` |
| `generate.py` | `#4` `generate`, `#9` `generate_web` |
| `grader.py` | `#5` `grade` → `Verdict` |
| `web_search.py` | `#7` `search_web`, `format_web_for_llm` |
| `stream.py` | `#10` `stream_answer`, тексты `#6` / `#8` |

## Граф

```mermaid
flowchart TD
    N0["#0 Get Question · intake.py<br/>QuestionIntake.next_question()"]
    START(["START"])

    N1["#1 Extract NERS · rag.py<br/>extract_query(question)"]
    N2["#2 Retrieve · rag.py<br/>retrieve(question, entities, types)"]
    N3["#3 Dialog Stash · context.py<br/>put_question(msg) + context(3)"]
    N4["#4 Generate · generate.py<br/>generate(snapshot)"]
    N5["#5 Grade · grader.py<br/>grade(snapshot, draft.text)"]
    N7["#7 Web search · web_search.py<br/>search_web(query) → web_context"]
    N9["#9 Generate web · generate.py<br/>generate_web(snapshot, web, draft.text)"]

    E1(["END · answered<br/>answer = draft"])
    E2(["END · unverified<br/>answer = draft + flag"])
    E3(["END · failed<br/>answer = None"])
    E4(["END · answered<br/>answer = web answer"])

    N0 -->|question| START
    START --> N1
    N1 -->|"entities ≠ []"| N2
    N1 -->|"entities = []"| N3
    N2 -->|chunks| N3
    N3 -->|"context(3)"| N4
    N4 -->|draft| N5
    N5 -->|ok| E1
    N5 -->|hallucination| E2
    N5 -->|incomplete| N7
    N7 -->|"пусто / ошибка"| E3
    N7 -->|web_context| N9
    N9 -->|answer| E4
```

Всё между `START` и `END` — это `graph.py`. `#0`, `#6`, `#8`, `#10`
в граф не входят: это вход и выход. Оркестратор собран в `graph.py`,
ход целиком — в `turn.py`, константы #6/#8 — в `stream.py`.

## Узлы

Узел графа — тонкий адаптер: прочитать поля состояния, вызвать функцию блока,
вернуть изменения. Никаких `if` про следующий блок внутри узла.

| Узел | Блок | Модуль · функция | Читает | Пишет в state |
| --- | --- | --- | --- | --- |
| `extract` | #1 | `rag.py` · `extract_query` | `question` | `entities`, `relation_types` |
| `retrieve` | #2 | `rag.py` · `retrieve` | `question`, `entities`, `relation_types` | `chunks` |
| `stash` | #3 | `context.py` · `put_question`, `context(3)` | `question`, `chunks`, `entities`, `relation_types` | `message`, `turn`, `snapshot` |
| `generate` | #4 | `generate.py` · `generate` | `snapshot` | `draft: AssistantMessage` |
| `grade` | #5 | `grader.py` · `grade` | `snapshot`, `draft.text` | `verdict`; при `ok` / `hallucination` — `answer`, `outcome` |
| `web_search` | #7 | `web_search.py` · `search_web`, `format_web_for_llm` | `verdict.search_query`, `question` | `web_context`; при пустом результате — `answer=None`, `outcome=failed` |
| `generate_web` | #9 | `generate.py` · `generate_web` | `snapshot`, `web_context`, `draft.text` | `answer`, `outcome=answered` |

Пример узла — `#5` возвращает данные и **не** решает, куда идти:

```python
async def grade_node(state: TurnState) -> dict:
    verdict = await grade(state["snapshot"], state["draft"].text or "")
    if verdict.is_ok:
        return {"verdict": verdict, "answer": state["draft"], "outcome": "answered"}
    if verdict.is_hallucination:
        answer = state["draft"].update(hallucinated=True)
        return {"verdict": verdict, "answer": answer, "outcome": "unverified"}
    return {"verdict": verdict}          # incomplete: решение примет ребро
```

Инвариант: **каждый терминальный путь пишет `outcome` ровно один раз**.

| Путь | Кто пишет `outcome` | `answer` в #3 |
| --- | --- | --- |
| `grade` → ok | `grade` | `answered`, черновик #4 |
| `grade` → hallucination | `grade` | `unverified`, черновик #4 + `hallucinated=True` |
| `grade` → incomplete → веб ок | `generate_web` | `answered`, веб-ответ |
| `grade` → incomplete → веб пусто | `web_search` | `failed`, `AssistantMessage(text=None, source="web_search")` |
| исключение / отмена | `run_turn` | `failed`, `AssistantMessage(text=None, source="error")` |

`answer` и текст для клиента — **разные поля**. При `unverified` в журнал
идёт черновик с флагом, а пользователю стримится текст #6. При `failed` в
журнал идёт «ответа нет», а пользователю — текст #8.

## Состояние

```python
class TurnState(TypedDict, total=False):
    question: str
    session: Context          # живой журнал #3; пишет только узел stash
    entities: list[str]
    relation_types: list[str]
    chunks: list[Chunk]
    message: UserMessage      # обогащённый вопрос
    turn: int                 # номер открытого хода
    snapshot: Context         # замороженный context(3) для #4/#5/#9
    draft: AssistantMessage   # черновик #4
    verdict: Verdict          # вердикт #5
    web_context: str          # блок источников #7
    answer: AssistantMessage  # терминальный ответ для #3
    outcome: Literal["answered", "unverified", "failed"]
```

## Рёбра

```python
def route_after_ner(state) -> str:
    return "retrieve" if state.get("entities") else "stash"


def route_after_grade(state) -> str:
    return {
        "ok": "answered",
        "incomplete": "web_search",
        "hallucination": "unverified",
    }[state["verdict"].verdict]


def route_after_web(state) -> str:
    return "generate_web" if state.get("web_context") else "failed"
```

## Проводка

```python
from langgraph.graph import StateGraph, START, END

g = StateGraph(TurnState)

g.add_node("extract", extract)
g.add_node("retrieve", retrieve_node)
g.add_node("stash", stash)
g.add_node("generate", generate_node)
g.add_node("grade", grade_node)
g.add_node("web_search", web_search_node)
g.add_node("generate_web", generate_web_node)

g.add_edge(START, "extract")
g.add_conditional_edges("extract", route_after_ner,
                        {"retrieve": "retrieve", "stash": "stash"})
g.add_edge("retrieve", "stash")
g.add_edge("stash", "generate")
g.add_edge("generate", "grade")
g.add_conditional_edges("grade", route_after_grade,
                        {"answered": END, "web_search": "web_search",
                         "unverified": END})
g.add_conditional_edges("web_search", route_after_web,
                        {"generate_web": "generate_web", "failed": END})
g.add_edge("generate_web", END)

TURN_GRAPH = g.compile()
```

Граф ациклический: ни одного ребра назад. Поэтому `recursion_limit`,
checkpointer и восстановление не нужны.

## Storage (#3): что внутри графа, а что снаружи

```
graph.py                          turn.py
─────────────────────────────     ─────────────────────────────
stash:  put_question  (запись 1)  run_turn: commit (запись 2)
        context(3)  (чтение)               stream (#6/#8/#10)
```

`put_question` — единственный пишущий узел. Так сделано потому, что `#4`
получает **замороженный снимок** `context(3)`, а в снимок должен попасть уже
обогащённый вопрос: с чанками, entities и relations. Если бы `#1/#2` стояли
до графа, `stash` пришлось бы вынести наружу — и тогда весь маршрут
`#1 → #2 → #3` перестал бы быть частью графа.

`commit` намеренно снаружи: граф не имеет права записать терминальный ответ.
Если `ainvoke` упал после `stash`, `run_turn` закроет открытый ход
`AssistantMessage(text=None, source="error")`, чтобы next-вопрос не оказался
вторым вопросом подряд.

Плата за это: повторный ручной прогон графа на той же сессии упрётся в
«ход уже открыт». Это громкая ошибка, а не тихая порча журнала. Checkpointer
и ретраи не используются, поэтому в штатном режиме такого нет.

Почему не наоборот: если узел `stash` только читает, а `put_question` делать
в `run_turn` после графа, то снимок для `#4` придётся собирать вручную из
истории и сообщения — это второй способ строить `Context`, и он разойдётся
с `context(3)`.

## run_turn

```python
@dataclass(slots=True, frozen=True)
class TurnResult:
    outcome: Literal["answered", "unverified", "failed"]
    answer: AssistantMessage | None
    reply: str


def _close_open_turn(session: Context) -> None:
    """Закрыть ход, если узел stash успел его открыть, а ход не завершился."""
    if session.is_open:
        session.commit(
            len(session) - 1,
            AssistantMessage(text=None, source="error"),
        )


async def run_turn(session: Context, question: str) -> TurnResult:
    label = question[:8] or "req"
    try:
        async with request_slot(label):
            result = await TURN_GRAPH.ainvoke({
                "question": question,
                "session": session,
            })
    except asyncio.CancelledError:
        _close_open_turn(session)
        raise
    except Exception as exc:
        print(f">>> run_turn: {type(exc).__name__}: {exc}")
        _close_open_turn(session)
        return TurnResult("failed", None, REPLY_NO_ANSWER)

    turn = result.get("turn")
    answer = result.get("answer")
    if turn is not None and session.is_open:
        session.commit(turn, answer)

    return TurnResult(result["outcome"], answer, reply_for(result))
```

`request_slot` оборачивает только вычисления. Отправка кадров — уже без слота:
медленный WebSocket не должен держать очередь остальных запросов.

Выбор текста для стрима:

```python
def reply_for(result) -> str:
    if result["outcome"] == "answered" and result.get("answer"):
        return result["answer"].text or REPLY_NO_ANSWER   # #10
    if result["outcome"] == "unverified":
        return REPLY_HALLUCINATION                         # #6
    return REPLY_NO_ANSWER                                 # #8
```

## Worker

```python
async def worker() -> None:
    while True:
        question = await intake.next_question()      # #0
        result = await run_turn(ctx, question)       # graph + commit
        async for piece in stream_answer(result.reply):
            await ws.send_text(piece)                # #6 / #8 / #10
```

`ctx = Context()` создаётся на соединение: журнал живёт, пока открыт
WebSocket. `#0` и `Context` — по одному объекту на сокет, поэтому блокировок
нет: писатель всегда один.

## Что остаётся снаружи графа

| Схема | Где живёт |
| --- | --- |
| #0 приём вопроса, склейка 0.5 с | `intake.py`, reader |
| #3 `commit` терминального ответа | `turn.py`, `run_turn` |
| #6 / #8 / #10 стримы | `stream.py`, worker |
| #3 `put_question` / `context(3)` | `graph.py`, узел `stash` |

## Замечания

1. **Ветка «нет NER» короче на один узел**: `retrieve` пропускается,
   `stash` получает пустые `chunks`, `#4` отвечает на приветствие.
2. **Веб-ответ не проходит градер** — структурно: от `generate_web` идёт
   только `END`.
3. **`draft` в журнал не пишется**: туда попадает только терминальное
   сообщение (`answer`). Иначе при падении веб-ветки остался бы ответ,
   которого пользователь не видел.
4. **`#9` не перечитывает журнал**: он получает тот же снимок, что `#4`,
   плюс `web_context` и черновик.
