# LLM_app/chain_lc.py

"""
LangChain-версия RAG-конвейера с памятью диалога.

... (docstring оставлен без изменений для краткости) ...
"""

import asyncio
import os
import re

from collections.abc import Iterable
from contextlib import suppress

from dotenv import load_dotenv

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import HumanMessage, AIMessage

from LLM_app.rag import (
    build_context_async,
    format_context_for_llm,
    normalize_relation_types,
)
from LLM_app.graders import grade_answer
from LLM_app.web_search import search_web, format_web_for_llm
from LLM_app.ner import extract_query
from LLM_app.llm import main_llm, llm_slot, request_slot

load_dotenv()

# --- Модель: единая фабрика (LLM_app/llm.py) ---

SYSTEM_PROMPT = """\
Ты — медицинский ассистент по лекарственным препаратам.

Правила:
1. Отвечай фактами из блока "КОНТЕКСТ" (фрагменты инструкций, связи из графа
   знаний или веб-источники). Если в контексте есть общие медицинские сведения
   (например, механизм действия или определение болезни), их можно использовать.
2. Если в контексте нет ответа — прямо скажи: "В предоставленных источниках ответа нет",
   и предложи обратиться к врачу или работнику аптеки. Ничего не додумывай.
3. Не заменяй консультацию специалиста: напоминай сверяться с инструкцией и врачом.
4. При признаках тяжёлой депрессии или суицидальных мыслях — обязательно направь к врачу
   (это правило действует даже при пустом контексте).
5. Если в контексте есть URL-источники — перечисли их в конце ответа.
6. Блок "ИСТОРИЯ ДИАЛОГА" — предыдущие реплики. Используй его только чтобы понять,
   о чём речь в текущем вопросе (местоимения, «а у него…», «а можно ли ещё…»).
   Факты из истории не являются источником: если их нет в контексте — не используй.
   7. Если вопрос касается выписки рецепта или покупки препарата: 
   - Не придумывай названия аптек и адреса, если их нет в контексте.
   - Не путай дозировки и формы выпуска разных препаратов.
   - Четко указывай, что для получения рецепта нужно обратиться к врачу-психиатру или психотерапевту, а не в аптеку.
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "{history}{context}\n\n=== ВОПРОС ===\n{question}\n\n=== ОТВЕТ ==="),
])

chain = prompt | main_llm | StrOutputParser()

HISTORY_MAX_MESSAGES = int(os.getenv("HISTORY_MAX_MESSAGES", "6"))
HISTORY_MESSAGE_MAX_CHARS = int(os.getenv("HISTORY_MESSAGE_MAX_CHARS", "600"))
HISTORY_BLOCK_MAX_CHARS = int(os.getenv("HISTORY_BLOCK_MAX_CHARS", "2500"))

_history_store: dict[str, InMemoryChatMessageHistory] = {}

# --- Маршрутизация: вопросы про медучреждения, врачей и рецепты -> сразу в веб ---
WEB_INTENT_PATTERNS = [
    r"где\s+.*(?:врач|клиник|больниц|поликлиник|центр|диспансер|психиатр|психотерапевт)",
    r"куда\s+.*(?:обратиться|пойти|позвонить|записаться)",
    r"(?:выписать|получить)\s+.*(?:рецепт|направление)",
    r"(?:адрес|телефон|контакт)\s+.*(?:клиник|больниц|врач|центра)",
    r"в\s+(?:минске|москве|городе|районе)\s+.*(?:лечить|помощь|клиник|врач)",
    r"(?:кто|какой врач)\s+.*(?:лечит|выписывает)",
]

def needs_web_search(question: str) -> bool:
    """Эвристика: если вопрос про медучреждения, врачей или рецепты,
    то RAG (инструкции к препаратам) бесполезен — идем сразу в веб."""
    q = question.lower()
    for pattern in WEB_INTENT_PATTERNS:
        if re.search(pattern, q):
            return True
    return False


def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    """Возвращает (или создаёт) историю для сессии."""
    if session_id not in _history_store:
        _history_store[session_id] = InMemoryChatMessageHistory()
    return _history_store[session_id]


def clear_history(session_id: str) -> None:
    """Очищает историю сессии."""
    _history_store.pop(session_id, None)


def _message_text(msg) -> str:
    """Нормализованный текст реплики (пробелы схлопнуты, пустая строка если пусто)."""
    return re.sub(r"\s+", " ", str(msg.content or "")).strip()


def _history_tail_pairs(messages: list, max_messages: int) -> list:
    """
    Максимальный хвост истории из ЦЕЛЫХ пар human→assistant.
    ... (код без изменений) ...
    """
    max_pairs = max(max_messages // 2, 1)
    tail: list = []
    expect_human = False
    for msg in reversed(messages):
        is_human = isinstance(msg, HumanMessage)
        is_ai = isinstance(msg, AIMessage)
        if is_human == is_ai:
            break
        if is_human != expect_human:
            if is_human and not tail:
                continue
            break
        tail.append(msg)
        expect_human = not expect_human
        if not expect_human and len(tail) >= max_pairs * 2:
            break
    tail.reverse()
    while tail and not isinstance(tail[0], HumanMessage):
        tail.pop(0)
    return tail


def format_history_block(session_id: str) -> str:
    """
    Последние реплики сессии как текстовый блок для промпта черновика.
    ... (код без изменений) ...
    """
    if HISTORY_MAX_MESSAGES <= 0:
        return ""
    history = _history_store.get(session_id)
    if history is None or not history.messages:
        return ""
    messages = [msg for msg in history.messages if _message_text(msg)]
    tail = _history_tail_pairs(messages, HISTORY_MAX_MESSAGES)
    if not tail:
        return ""
    lines = ["=== ИСТОРИЯ ДИАЛОГА ==="]
    for msg in tail:
        role = "Пользователь" if isinstance(msg, HumanMessage) else "Ассистент"
        lines.append(f"{role}: {_message_text(msg)[:HISTORY_MESSAGE_MAX_CHARS]}")
    if len(lines) == 1:
        return ""
    return "\n".join(lines)[:HISTORY_BLOCK_MAX_CHARS] + "\n\n"


FALLBACK_MESSAGE = (
    "Не удалось найти достоверный ответ в базе знаний и веб-источниках. "
    "Рекомендую обратиться к врачу или работнику аптеки."
)


async def _generate_full(question: str, context_text: str, history_text: str = "") -> str:
    """
    Буферизованная генерация БЕЗ записи в память (история только читается).
    ... (код без изменений) ...
    """
    chunks: list[str] = []
    async with llm_slot("main"):
        async for token in chain.astream({
            "history": history_text,
            "context": context_text,
            "question": question,
        }):
            chunks.append(token)
    return "".join(chunks)


async def _stream_text(text: str, chunk_size: int = 20):
    """Псевдо-стрим готового текста (чтобы клиент не менял логику)."""
    for i in range(0, len(text), chunk_size):
        yield text[i:i + chunk_size]


def _append_to_history(session_id: str, question: str, answer: str) -> None:
    """Ручная запись финального ответа в память сессии."""
    history = get_session_history(session_id)
    history.add_message(HumanMessage(content=question))
    history.add_message(AIMessage(content=answer))


RELATION_QUERY_HINTS = {
    "CAUSES": "side effects adverse reactions",
    "TREATS": "indications efficacy treatment",
    "INTERACTS_WITH": "drug interactions",
    "CONTAINS": "drug class classification",
}


def build_web_query(
    question: str,
    entities: Iterable[str] | None,
    relation_types: Iterable[str] | str | None,
) -> str:
    """
    Поисковый запрос для веба из результата NER.
    ... (код без изменений) ...
    """
    ents = [e for e in (entities or []) if e]
    if not ents:
        return question
    hints: list[str] = []
    for t in normalize_relation_types(relation_types):
        hint = RELATION_QUERY_HINTS.get(str(t).strip().upper())
        if hint and hint not in hints:
            hints.append(hint)
    return " ".join(ents + hints)


async def _prepare_context(question: str):
    """
    Шаги 1-2 stream_answer: NER + RAG-контекст, параллельно.
    ... (код без изменений) ...
    """
    query_task = asyncio.create_task(extract_query(question))
    ctx_task = asyncio.create_task(
        build_context_async(question, query=query_task)
    )
    try:
        query = await query_task
        entities_for_web = query.get("entities") or []
        print(
            f">>> NER(user): entities={entities_for_web} "
            f"types={query.get('relation_types') or []}"
        )
        try:
            ctx = await ctx_task
            rag_context = format_context_for_llm(ctx)
            print(
                f">>> RAG: chunks={len(ctx['chunks'])}, "
                f"edges={len(ctx['edges'])}"
            )
        except asyncio.CancelledError:
            raise
        except Exception as e:
            print(f">>> RAG ERROR: {e}")
            ctx = {"chunks": [], "edges": [], "entities": entities_for_web}
            rag_context = ""
        return query, ctx, rag_context
    finally:
        for task in (ctx_task, query_task):
            if not task.done():
                task.cancel()
        for task in (ctx_task, query_task):
            with suppress(asyncio.CancelledError, Exception):
                await task


async def _answer_pipeline(question: str, session_id: str) -> str:
    """
    Весь пайплайн до готового текста (шаги 1-8 в схеме модуля).
    ... (код без изменений) ...
    """
    # === 0. МАРШРУТИЗАЦИЯ ===
        # === 0. МАРШРУТИЗАЦИЯ ===
    if needs_web_search(question):
        print(">>> ROUTER: вопрос про медучреждение/врача -> сразу в веб")
        history_text = format_history_block(session_id)
        
        # Если спрашивают про рецепт, уточняем запрос, чтобы поисковик 
        # выдал информацию про врачей, а не про аптеки.
        search_query = question
        if any(w in question.lower() for w in ["рецепт", "выписать", "назначить"]):
            search_query = f"{question} врач психиатр"

        try:
            web_results = await asyncio.to_thread(search_web, search_query)
        except Exception as e:
            print(f">>> WEB SEARCH ERROR: {e}")
            web_results = []

        if not web_results:
            print(">>> WEB SEARCH EMPTY (router): возвращаем fallback.")
            _append_to_history(session_id, question, FALLBACK_MESSAGE)
            return FALLBACK_MESSAGE

        web_context = format_web_for_llm(web_results)
        draft = await _generate_full(question, web_context, history_text)

        # === ВОЗВРАЩАЕМ ГРАДЕР ДЛЯ ВЕБ-ВЕТКИ ===
        # Проверяем, не наврала ли модель (например, придумала название аптеки).
        verdict = await grade_answer(question, web_context, draft)
        print(
            f">>> GRADE(WEB-ROUTER): supported={verdict['supported']} "
            f"reason={verdict['reason']!r}"
        )
        
        if verdict["supported"]:
            _append_to_history(session_id, question, draft)
            return draft
        
        # Градер сломался (не смог проверить) — не отбрасываем ответ, но логируем
        if verdict["reason"].startswith(("grader parse error", "grader error")):
            print(">>> GRADER: не смог проверить (WEB-ROUTER) — возвращаем черновик без подтверждения")
            _append_to_history(session_id, question, draft)
            return draft

        # Если градер поймал галлюцинацию, отдаем честную заглушку
        print(">>> ROUTER FALLBACK: градер отклонил веб-ответ.")
        _append_to_history(session_id, question, FALLBACK_MESSAGE)
        return FALLBACK_MESSAGE

    # === ОБЫЧНЫЙ RAG-ПУТЬ ===
    query, _ctx, rag_context = await _prepare_context(question)
    entities_for_web = query.get("entities") or []

    history_text = format_history_block(session_id)
    if history_text:
        print(f">>> HISTORY: {len(history_text)} chars")

    draft = await _generate_full(question, rag_context, history_text)

    verdict = await grade_answer(question, rag_context, draft)
    print(
        f">>> GRADE(RAG): supported={verdict['supported']} "
        f"reason={verdict['reason']!r}"
    )

    if verdict["supported"]:
        _append_to_history(session_id, question, draft)
        return draft
        
    # Градер сломался (не смог проверить) — не отбрасываем ответ, но логируем
    if verdict["reason"].startswith(("grader parse error", "grader error")):
        print(">>> GRADER: не смог проверить (RAG) — возвращаем черновик без подтверждения")
        _append_to_history(session_id, question, draft)
        return draft

    web_query = build_web_query(
        question,
        entities_for_web,
        query.get("relation_types") or [],
    )
    print(f">>> WEB QUERY: {web_query!r}")

    try:
        web_results = await asyncio.to_thread(search_web, web_query)
    except Exception as e:
        print(f">>> WEB SEARCH ERROR: {e}")
        web_results = []

    if not web_results:
        print(">>> WEB SEARCH EMPTY: возвращаем RAG-черновик, так как веб ничего не дал.")
        _append_to_history(session_id, question, draft if draft else FALLBACK_MESSAGE)
        return draft if draft else FALLBACK_MESSAGE

    web_context = format_web_for_llm(web_results)
    combined_context = f"{rag_context}\n\n{web_context}"
    
    draft2 = await _generate_full(question, combined_context, history_text)

    verdict2 = await grade_answer(question, combined_context, draft2)
    print(
        f">>> GRADE(WEB+COMBINED): supported={verdict2['supported']} "
        f"reason={verdict2['reason']!r}"
    )

    if verdict2["supported"]:
        final_text = draft2
    # Градер сломался (не смог проверить) — не отбрасываем ответ, но логируем
    elif verdict2["reason"].startswith(("grader parse error", "grader error")):
        print(">>> GRADER: не смог проверить (WEB+COMBINED) — возвращаем черновик без подтверждения")
        final_text = draft2
    else:
        print(">>> FALLBACK TO RAG DRAFT")
        final_text = draft if draft else FALLBACK_MESSAGE

    _append_to_history(session_id, question, final_text)
    return final_text


async def stream_answer(question: str, session_id: str = "default"):
    """
    Публичный стрим ответа: пайплайн под request_slot, отправка — уже без него.
    ... (код без изменений) ...
    """
    async with request_slot(session_id[:8] or "req"):
        final_text = await _answer_pipeline(question, session_id)

    async for chunk in _stream_text(final_text):
        yield chunk