# LangGraph-схема хода

Версия основной схемы (`New circuit.drawio.xml`) в терминах LangGraph.
Отличие только одно: в графе шесть узлов вместо одиннадцати — `#0`, `#3`, `#6`, `#8`, `#10`
остаются снаружи, в `ws_lc.py`.

Редактируемая версия: `New circuit langgraph.drawio.xml`.

## Граф

```mermaid
flowchart TD
    START(["START"])

    NER["#1 extract_ner<br/>вопрос → entities, relations"]
    RAG["#2 retrieve<br/>Qdrant + Neo4j → chunks"]
    GEN["#4 generate<br/>context + chunks → draft"]
    GRADE["#5 grade<br/>draft → verdict, search_query"]
    WEB["#7 web_search<br/>search_query → web_context"]
    WEBGEN["#9 generate_web<br/>context + web → answer"]

    E1(["END · answered"])
    E2(["END · unverified"])
    E3(["END · failed"])
    E4(["END · answered"])

    START --> NER
    NER -->|"entities ≠ []"| RAG
    NER -->|"entities = []"| GEN
    RAG -->|"chunks"| GEN
    GEN -->|"draft"| GRADE
    GRADE -->|"ok"| E1
    GRADE -->|"incomplete"| WEB
    GRADE -->|"hallucination"| E2
    WEB -->|"web_context ≠ ''"| WEBGEN
    WEB -->|"пусто / ошибка"| E3
    WEBGEN -->|"answer"| E4
```

Тот же граф текстом:

```
                 START
                   │ question
                   ▼
          ┌─────────────────┐
          │  extract_ner #1 │
          └────┬───────┬────┘
   entities ≠ []│       │entities = []
               ▼       │
     ┌──────────────┐  │
     │ retrieve #2  │  │
     └──────┬───────┘  │
            └────┬─────┘
                 ▼
        ┌─────────────────┐
        │  generate #4    │
        └────────┬────────┘
                 ▼ draft
        ┌─────────────────┐
        │   grade #5      │
        └──┬────┬─────┬───┘
     ok    │    │     └──────────────► END · unverified
           │    │ incomplete
           │    ▼
           │  ┌───────────────┐
           │  │ web_search #7 │
           │  └──┬─────────┬──┘
           │     │         └──────────► END · failed
           │     │ web_context ≠ ''
           │     ▼
           │  ┌──────────────────┐
           │  │ generate_web #9  │
           │  └────────┬─────────┘
           │           ▼
           │        END · answered
           └──────────────► END · answered
```

## Узлы

| Узел | Читает из state | Пишет в state | Схема |
| --- | --- | --- | --- |
| `extract_ner` | `question` | `entities`, `relations` | #1 |
| `retrieve` | `question`, `entities`, `relations` | `chunks` | #2 |
| `generate` | `context`, `chunks`, `question` | `draft` | #4 |
| `grade` | `context`, `chunks`, `draft`, `question` | `verdict`, `search_query`; при `ok` / `hallucination` — `answer`, `outcome` | #5 |
| `web_search` | `search_query` | `web_context`, либо `outcome=failed` + `fail_reason` | #7 |
| `generate_web` | `context`, `web_context`, `question` | `answer`, `outcome=answered` | #9 |

Инвариант: **каждый терминальный путь пишет `outcome` ровно один раз**.

| Путь | Кто пишет `outcome` | Значение |
| --- | --- | --- |
| `grade` → ok | `grade` | `answered`, `answer = draft` |
| `grade` → hallucination | `grade` | `unverified`, `answer = draft` |
| `grade` → incomplete → веб ок | `generate_web` | `answered` |
| `grade` → incomplete → веб пусто | `web_search` | `failed` + `fail_reason` |

## Условные рёбра

```python
def route_after_ner(state):
    return "retrieve" if state.get("entities") else "generate"

def route_after_grade(state):
    return {"ok": "done",
            "incomplete": "web_search",
            "hallucination": "unverified"}[state["verdict"]]

def route_after_web(state):
    return "generate_web" if state.get("web_context") else "done"
```

## Проводка

```python
from langgraph.graph import StateGraph, START, END

g = StateGraph(TurnState)

g.add_node("extract_ner", extract_ner)
g.add_node("retrieve", retrieve)
g.add_node("generate", generate)
g.add_node("grade", grade)
g.add_node("web_search", web_search)
g.add_node("generate_web", generate_web)

g.add_edge(START, "extract_ner")
g.add_conditional_edges("extract_ner", route_after_ner,
                        {"retrieve": "retrieve", "generate": "generate"})
g.add_edge("retrieve", "generate")
g.add_edge("generate", "grade")
g.add_conditional_edges("grade", route_after_grade,
                        {"done": END, "web_search": "web_search", "unverified": END})
g.add_conditional_edges("web_search", route_after_web,
                        {"generate_web": "generate_web", "done": END})
g.add_edge("generate_web", END)

graph = g.compile()
```

У `END` четыре входа, но три исхода: `ok` и веб-успех оба ведут в `END · answered`.
Различает их не ребро, а поле `outcome` в состоянии.

## Storage (#3): где он есть, если его нет в графе

В графе его нет намеренно: граф чистый — вход `{question, context}`, выход `{outcome, answer, …}`.
Если сделать хранилище узлом, любой повторный прогон (тест, отладка, ретрай) будет писать
в сессию живого пользователя. Поэтому хранилище — внешний объект, а граф получает только снимок.

```
ws_lc.py (сессия, RAM)
┌──────────────────────────────────────────────────────────────────────┐
│  reader ──queue──► worker                                            │
│                     │                                                │
│                     ▼                                                │
│   run_turn(session, text)                                            │
│     ├─ session.put_question(text)      ──── запись 1 ────┐           │
│     ├─ snapshot = session.context(3)   ◄──── чтение ─────┤           │
│     ├─ async with request_slot():                        │           │
│     │      result = await graph.ainvoke({"question", "context"})     │
│     ├─ session.commit(turn, result)    ──── запись 2 ────┤           │
│     └─ stream(reply_for(result))                         ▼           │
│                                        ┌───────────────────────────┐ │
│                                        │ #3 Dialog Stash (RAM)     │ │
│                                        │ 3 хода: вопрос ·          │ │
│                                        │ ответ/флаг · чанки ·      │ │
│                                        │ entities · relations      │ │
│                                        └───────────────────────────┘ │
└──────────────────────────────────────────────────────────────────────┘
```

Что именно записывается во вторую запись:

| `outcome` | `answer` | `state` | след в хранилище |
| --- | --- | --- | --- |
| `answered` (RAG) | черновик | `answered` | текст ответа + чанки + entities/relations |
| `answered` (веб) | веб-ответ | `answered` | текст ответа + `entities` из NER (чанков нет) |
| `unverified` | черновик | `unverified` | текст + флаг «не проверено»; в промпт идёт с пометкой |
| `failed` | `None` | `no_result` | только вопрос; в промпт идёт `[ответа нет — поиск не дал результатов]` |

Важное: **`#9 generate_web` не перечитывает хранилище**. Он получает тот же снимок,
что и `#4`, плюс `web_context`. Иначе веб-ветка могла бы увидеть ход, которого не было
в момент генерации черновика.

## Что остаётся снаружи

```python
async def run_turn(session, text):
    turn = session.put_question(text)            # запись 1
    snapshot = session.context(3)                # снимок, дальше не меняется
    try:
        async with request_slot():
            result = await graph.ainvoke({
                "question": text,
                "context": render(snapshot),
            })
    except Exception as exc:
        result = {"outcome": "failed", "fail_reason": "exception", "answer": None}
    session.commit(turn, result)                 # запись 2
    async for chunk in stream(reply_for(result)):  # #6 / #8 / #10
        await ws.send_text(chunk)
```

Поэтому в графе шесть узлов, а не одиннадцать:

| Схема | Где живёт |
| --- | --- |
| #0 приём вопроса, склейка 0.5 с | `ws_lc.py`, reader |
| #3 put question | `run_turn`, до графа |
| #3 commit answer / flag / no_result | `run_turn`, после графа |
| #6 / #8 / #10 стримы | `run_turn`, после commit |

## Замечания

1. **Граф без циклов.** Ни одного ребра назад → `recursion_limit`, checkpointer и восстановление не нужны.
2. **Ветка «нет NER» короче на один узел**, а не на отдельный путь: `retrieve` пропускается,
   `generate` получает пустой `chunks`.
3. **Веб-ответ не проходит градер** — структурно: от `generate_web` идёт только `END`.
4. **Чанки без `id`.** `rag.retrieve_chunks` отдаёт `{document, section, text, score}`.
   Для контракта `{id, text, score}` id собирается как `document#section`
   либо берётся из Qdrant point id (сейчас он не сохраняется).
