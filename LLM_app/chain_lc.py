# LLM_app/chain_lc.py

"""
LangChain-версия RAG-конвейера с памятью диалога.

Память диалога (одна схема, без скрытых зависимостей):
  - история сессии хранится в _history_store (session_id → InMemoryChatMessageHistory);
  - последние HISTORY_MAX_MESSAGES реплик передаются в промпт ЧЕРНОВИКА явным
    текстовым блоком "=== ИСТОРИЯ ДИАЛОГА ===" (см. format_history_block);
    срез всегда выровнен по границам пар human/assistant — блок не начинается
    с ответа без вопроса и не заканчивается вопросом без ответа
    (см. _history_tail_pairs);
  - градер по-прежнему видит только контекст текущего шага (rag_context/web_context),
    поэтому факты, попавшие в черновик из истории, могут быть помечены как
    unsupported → включается веб-ветка. Это осознанный компромисс: ответ
    остаётся проверяемым относительно свежего контекста.

Инструкции для модели (единственный источник правды):
  - SYSTEM_PROMPT в этом модуле задаёт роль и правила один раз;
  - rag.format_context_for_llm и web_search.format_web_for_llm возвращают
    ТОЛЬКО данные (фрагменты инструкций, рёбра графа, веб-источники) без
    собственных инструкций и без блоков ВОПРОС/ОТВЕТ;
  - правила согласованы с graders.ANSWER_GRADER_PROMPT: ответ не должен
    содержать фактов вне контекста, иначе градер ставит supported=false.

Схема stream_answer (Answer Grader):

  question
     ↓
  extract_query(question)                 → entities + relation_types (один вызов LLM)
     ↓
  build_context_async(question, query)    (NER переиспользуется, LLM не вызывается)
     ├─ retrieve_chunks(question)         → chunks   (параллельно с шагом NER)
     └─ get_graph_expansion(entities)     → edges    (после NER)
     ↓
  rag_context = format_context_for_llm(ctx)          # только данные, без инструкций
     ↓
  draft = generate(question, rag_context, history)   # инструкции — единый SYSTEM_PROMPT
     ↓
  grade_answer(question, rag_context, draft)
     ├─ supported=true  → стрим draft → запись в память → END
     └─ supported=false → web_search(build_web_query(...)) → web_context
                            ↓
                         draft2 = generate(question, web_context, history)
                            ↓
                         grade_answer(question, web_context, draft2)
                            ├─ true  → стрим draft2 → запись в память → END
                            └─ false → FALLBACK_MESSAGE → запись в память → END

Очередь LLM-вызовов (LLM_app/llm.py) — два независимых уровня:

 request_slot  «один ЗАПРОС за раз»   (LLM_REQUESTS_CONCURRENT, по умолчанию 1)
               оборачивает весь пайплайн stream_answer: шаги одного вопроса
               (NER → генерация → градер → [веб] → генерация → градер) идут
               подряд, чужой NER/градер между ними не вклинивается;
 llm_slot      «один ВЫЗОВ за раз»    (LLM_MAX_CONCURRENT, по умолчанию 1)
               берётся на каждый отдельный LLM-вызов и удерживается на всё
               время генерации (см. _generate_full).

Почему оба: llm_slot отпускается между шагами, поэтому сам по себе он даёт
только «один LLM-вызов за раз» — при двух пользователях их шаги перемешиваются
и латентность каждого непредсказуема. request_slot возвращает гарантию
«один запрос за раз» (FIFO), а llm_slot остаётся страховкой по памяти/KV-cache
(и единственным ограничителем, если request_slot выключен).

Псевдо-стрим клиенту (_stream_text) идёт УЖЕ вне request_slot: медленный
WebSocket не должен держать очередь остальных запросов.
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
# Модель, num_ctx, num_predict и отключение рассуждений задаются там же через
# .env: NER, градер и основная генерация не должны расходиться по параметрам
# загрузки, иначе Ollama перезагружает модель между шагами пайплайна.

# --- Единственный источник инструкций для модели ---
# Контекст (RAG/веб) форматируется как чистые данные, без собственных инструкций
# (см. rag.format_context_for_llm и web_search.format_web_for_llm).
# Правила заданы здесь один раз и согласованы с graders.ANSWER_GRADER_PROMPT:
# градер штрафует за факты вне контекста, поэтому модель не имеет права
# отвечать из собственных знаний. При этом дисклеймеры, совет обратиться
# к врачу/работнику аптеки и фраза "в источниках ответа нет" (правила 2–4)
# градером фактами не считаются — иначе эти правила конфликтовали бы с оценкой.
SYSTEM_PROMPT = """\
Ты — медицинский ассистент по лекарственным препаратам.

Правила:
1. Отвечай ТОЛЬКО фактами из блока "КОНТЕКСТ" (фрагменты инструкций, связи из графа
   знаний или веб-источники). Собственные знания использовать нельзя.
2. Если в контексте нет ответа — прямо скажи: "В предоставленных источниках ответа нет",
   и предложи обратиться к врачу или работнику аптеки. Ничего не додумывай.
3. Не заменяй консультацию специалиста: напоминай сверяться с инструкцией и врачом.
4. При признаках тяжёлой депрессии или суицидальных мыслях — обязательно направь к врачу
   (это правило действует даже при пустом контексте).
5. Если в контексте есть URL-источники — перечисли их в конце ответа.
6. Блок "ИСТОРИЯ ДИАЛОГА" — предыдущие реплики. Используй его только чтобы понять,
   о чём речь в текущем вопросе (местоимения, «а у него…», «а можно ли ещё…»).
   Факты из истории не являются источником: если их нет в контексте — не используй.
"""

# --- Промпт: история передаётся явным блоком {history}, а не MessagesPlaceholder ---
prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "{history}{context}\n\n=== ВОПРОС ===\n{question}\n\n=== ОТВЕТ ==="),
])

# --- Единственная цепочка: черновики генерируются без автозаписи в память ---
chain = prompt | main_llm | StrOutputParser()

# --- Параметры памяти диалога ---
HISTORY_MAX_MESSAGES = int(os.getenv("HISTORY_MAX_MESSAGES", "6"))
HISTORY_MESSAGE_MAX_CHARS = int(os.getenv("HISTORY_MESSAGE_MAX_CHARS", "600"))
HISTORY_BLOCK_MAX_CHARS = int(os.getenv("HISTORY_BLOCK_MAX_CHARS", "2500"))

# --- Хранилище историй: session_id → InMemoryChatMessageHistory ---
_history_store: dict[str, InMemoryChatMessageHistory] = {}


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

    Лимит задан в репликах, поэтому округляется ВНИЗ до пар (минимум одна пара):
    max_messages=6 → 3 пары, max_messages=5 → 2 пары, max_messages=1 → 1 пара.

    Читаем с конца: первым должен идти ответ ассистента, затем вопрос, и так
    далее. Как только роли перестают чередоваться (или встречается сообщение
    другого типа) — хвост обрывается. Поэтому блок истории никогда не начинается
    с «Ассистент: ...» и никогда не заканчивается вопросом без ответа.
    """
    max_pairs = max(max_messages // 2, 1)   # реплики → пары (не меньше одной)
    tail: list = []
    expect_human = False        # читаем с конца: сначала ждём ответ ассистента
    for msg in reversed(messages):
        is_human = isinstance(msg, HumanMessage)
        is_ai = isinstance(msg, AIMessage)
        if is_human == is_ai:
            break               # постороннее сообщение — дальше пара не собирается
        if is_human != expect_human:
            if is_human and not tail:
                continue        # незакрытый вопрос в конце — просто пропускаем
            break               # порядок ролей нарушен — хвост обрывается
        tail.append(msg)
        expect_human = not expect_human
        if not expect_human and len(tail) >= max_pairs * 2:
            break               # набрали ровно max_pairs целых пар
    tail.reverse()
    while tail and not isinstance(tail[0], HumanMessage):
        tail.pop(0)             # страховка: пара слева осталась неполной
    return tail


def format_history_block(session_id: str) -> str:
    """
    Последние реплики сессии как текстовый блок для промпта черновика.
    Пустая история → пустая строка (в промпте ничего не появится).

    Срез берётся по ПАРАМ human/assistant (см. _history_tail_pairs): блок не
    может начаться с ответа ассистента без вопроса и не может закончиться
    вопросом без ответа.
    """
    if HISTORY_MAX_MESSAGES <= 0:       # память отключена в конфиге
        return ""

    history = _history_store.get(session_id)
    if history is None or not history.messages:
        return ""

    # Пустые реплики отбрасываем ДО нарезки пар, иначе они разрывают пары.
    messages = [msg for msg in history.messages if _message_text(msg)]
    tail = _history_tail_pairs(messages, HISTORY_MAX_MESSAGES)
    if not tail:
        return ""

    lines = ["=== ИСТОРИЯ ДИАЛОГА ==="]
    for msg in tail:
        role = "Пользователь" if isinstance(msg, HumanMessage) else "Ассистент"
        lines.append(f"{role}: {_message_text(msg)[:HISTORY_MESSAGE_MAX_CHARS]}")

    if len(lines) == 1:                 # только заголовок — истории по факту нет
        return ""

    return "\n".join(lines)[:HISTORY_BLOCK_MAX_CHARS] + "\n\n"


FALLBACK_MESSAGE = (
    "Не удалось найти достоверный ответ в базе знаний и веб-источниках. "
    "Рекомендую обратиться к врачу или работнику аптеки."
)


async def _generate_full(question: str, context_text: str, history_text: str = "") -> str:
    """
    Буферизованная генерация БЕЗ записи в память (история только читается).

    llm_slot удерживается на всё время стрима: пока идёт генерация, NER/градер
    ждут, а не конкурируют за CPU и KV-cache. Буферизация обязательна — отдать
    поток клиенту можно только после вердикта градера.

    Границы гарантий (два уровня, см. llm.py):
      - llm_slot  → «один LLM-вызов за раз»; отпускается между шагами пайплайна;
      - request_slot (внешний, в stream_answer) → «один запрос за раз»; именно он
        не даёт чужому NER/градеру вклиниться в зазор между шагами.

    Без request_slot (LLM_REQUESTS_CONCURRENT=0) при двух одновременных
    пользователях шаги их запросов перемешиваются: суммарная работа та же, но
    любой шаг может встать за длинной «чужой» генерацией. На CPU-only это
    ожидаемо — очередь важнее изоляции, — но по умолчанию изоляция включена.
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


# Уточнение к поисковому запросу по типу связи из NER (не по хардкоду).
# Ключи — актуальные типы рёбер графа (Data_making/extract_edges.py).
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

    Уточнение берётся из relation_types (что именно спрашивают), а не из
    жёсткого хвоста. Раньше запрос был `" ".join(entities) + " interaction safety"`,
    и для вопроса «побочки сертралина» он превращался в
    "sertraline interaction safety" — то есть подменял интент пользователя
    (побочки → взаимодействия/безопасность).

    Правила:
      - сущности есть → "<entities> <подсказки по relation_types>";
      - relation_types пуст → только сущности (без выдуманных уточнений);
      - сущностей нет → исходный вопрос пользователя целиком
        (подсказки без сущностей дают бессмысленный запрос).
    """
    ents = [e for e in (entities or []) if e]
    if not ents:
        return question

    # Функция публичная, поэтому нормализуем типы тем же хелпером, что и
    # rag.resolve_relation_types: строка "UNTARGET_ENTAILS" не должна
    # разбираться по символам (иначе подсказка молча теряется).
    hints: list[str] = []
    for t in normalize_relation_types(relation_types):
        hint = RELATION_QUERY_HINTS.get(str(t).strip().upper())
        if hint and hint not in hints:
            hints.append(hint)

    return " ".join(ents + hints)


async def _prepare_context(question: str):
    """
    Шаги 1-2 stream_answer: NER + RAG-контекст, параллельно.

    Обе задачи создаются здесь же и гарантированно снимаются в finally:
    неиспользованная задача отменяется И дожидается (`await`), иначе если
    исключение случится до `await ctx_task`, висящая задача осталась бы в
    событийном цикле и держала слот llm_slot «вхолостую».
    extract_query сейчас ловит всё внутри и возвращает пустой результат, но
    вызывающий код не должен на это рассчитывать.

    Возвращает (query, ctx, rag_context).
    """
    # === 1. Один NER-вызов на вопрос: узлы (+ типы рёбер) для графа и веба ===
    # Задача запускается сразу и передаётся в build_context_async, чтобы
    # Qdrant-поиск шёл параллельно с NER, а LLM повторно не вызывалась.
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

        # === 2. RAG-контекст (NER переиспользован, не пересчитывается) ===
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
            # если сборка контекста упала — хотя бы вернём то, что вытащил NER
            ctx = {"chunks": [], "edges": [], "entities": entities_for_web}
            rag_context = ""

        return query, ctx, rag_context
    finally:
        for task in (ctx_task, query_task):
            if not task.done():
                task.cancel()
        # Дожидаемся фактической остановки задач: без await отмена только
        # планируется, задача остаётся висеть в событийном цикле, а её
        # исключение никто не забирает («Task exception was never retrieved»).
        # Ошибки здесь намеренно глушим: причину сбоя определяет исключение из
        # тела try, оно и уходит наверх как исходное.
        for task in (ctx_task, query_task):
            with suppress(asyncio.CancelledError, Exception):
                await task


async def _answer_pipeline(question: str, session_id: str) -> str:
    """
    Весь пайплайн до готового текста (шаги 1-8 в схеме модуля).

    Возвращает финальный текст; псевдо-стрим клиенту делает вызывающий код.
    Функция не генерирует и не стримит наружу, поэтому её можно целиком
    обернуть в request_slot: пока запрос считается, шаги других запросов не
    вклиниваются, а медленный клиент не держит очередь.
    """
    query, _ctx, rag_context = await _prepare_context(question)
    entities_for_web = query.get("entities") or []

    # === 3. Память диалога: читаем хвост истории для промпта черновика ===
    history_text = format_history_block(session_id)
    if history_text:
        print(f">>> HISTORY: {len(history_text)} chars")

    # === 4. Черновик по RAG (история не пишется, только читается) ===
    draft = await _generate_full(question, rag_context, history_text)

    # === 5. Answer Grader по RAG ===
    verdict = await grade_answer(question, rag_context, draft)
    print(
        f">>> GRADE(RAG): supported={verdict['supported']} "
        f"reason={verdict['reason']!r}"
    )

    if verdict["supported"]:
        _append_to_history(session_id, question, draft)
        return draft

    # === 6. Веб-поиск по NER из вопроса ===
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
        _append_to_history(session_id, question, FALLBACK_MESSAGE)
        return FALLBACK_MESSAGE

    web_context = format_web_for_llm(web_results)

    # === 7. Черновик по вебу (та же история, что и для RAG-черновика) ===
    draft2 = await _generate_full(question, web_context, history_text)

    # === 8. Answer Grader по вебу ===
    verdict2 = await grade_answer(question, web_context, draft2)
    print(
        f">>> GRADE(WEB): supported={verdict2['supported']} "
        f"reason={verdict2['reason']!r}"
    )

    final_text = draft2 if verdict2["supported"] else FALLBACK_MESSAGE
    _append_to_history(session_id, question, final_text)
    return final_text


async def stream_answer(question: str, session_id: str = "default"):
    """
    Публичный стрим ответа: пайплайн под request_slot, отправка — уже без него.

    request_slot (LLM_REQUESTS_CONCURRENT=1) держит запрос целиком: второй
    клиент ждёт в FIFO-очереди и получает свои шаги подряд, а не вперемешку с
    чужими. Отправка готового текста идёт вне слота — скорость чтения у клиента
    не влияет на очередь.
    """
    async with request_slot(session_id[:8] or "req"):
        final_text = await _answer_pipeline(question, session_id)

    async for chunk in _stream_text(final_text):
        yield chunk
