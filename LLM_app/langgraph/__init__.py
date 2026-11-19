# LLM_app/langgraph/__init__.py

"""
Блоки LangGraph. Один блок схемы — один модуль.

Реализовано (блоки #0–#10):
    intake.py     #0: приём вопроса и склейка 0,5 с (включая очередь входа)
    rag.py        #1 + #2: разбор вопроса и обогащение чанками
    context.py    #3: журнал ходов сессии и замороженный снимок context(3)
    generate.py   #4 + #9: генерация ответа (RAG и веб)
    grader.py     #5: проверка черновика (ok / incomplete / hallucination)
    web_search.py #7: поиск в вебе, когда ответа не хватило
    stream.py     #6/#8/#10: фиксированные тексты и псевдо-стрим ответа
    graph.py      оркестратор: StateGraph над блоками (#1…#9)
    turn.py       один ход: граф → commit в #3 → выбор текста для #6/#8/#10
    message.py    модель диалога: Chunk, UserMessage, AssistantMessage
                  + общие текстовые кирпичи промптов #4/#5

Вся архитектура схемы живёт в этой папке.

Почему generate/generate_web НЕ реэкспортируются отсюда: функция с именем
`generate` в этом __init__ перекрыла бы атрибут пакета `generate`, то есть
модуль. Тогда `import LLM_app.langgraph.generate as gen` молча вернул бы
функцию, и `gen.build_prompt` падал бы с AttributeError. Импорт — по модулю:

    from LLM_app.langgraph.generate import generate, generate_web

#1/#2 и оркестратор импортируются так же, по модулю:

    from LLM_app.langgraph.rag import extract_query, retrieve, enrich
    from LLM_app.langgraph.turn import run_turn
"""

from .context import Context
from .grader import Verdict, grade
from .intake import QuestionIntake
from .message import (
    AssistantMessage,
    Chunk,
    Message,
    UserMessage,
    message_from_dict,
    message_to_dict,
    unique_chunks,
)
from .stream import (
    REPLY_HALLUCINATION,
    REPLY_NO_ANSWER,
    split_answer,
    stream_answer,
)

__all__ = [
    "QuestionIntake",
    "Context",
    "Verdict",
    "grade",
    "Chunk",
    "Message",
    "UserMessage",
    "AssistantMessage",
    "unique_chunks",
    "message_to_dict",
    "message_from_dict",
    "split_answer",
    "stream_answer",
    "REPLY_HALLUCINATION",
    "REPLY_NO_ANSWER",
]
