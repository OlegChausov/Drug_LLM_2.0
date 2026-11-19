# LLM_app/langgraph/grader.py

"""
Блок #5 схемы: проверка черновика перед показом пользователю.

    #5  Check answer with grader → grade(context, draft) → Verdict

Контракт:

    verdict = await grade(context, draft)
        вход:  Context  — замороженный снимок #3: вопрос и чанки, которые
                          видел #4
               draft    — текст, который вернул #4
        выход: Verdict  — одно из трёх решений и, если нужно, запрос в веб

Три исхода и что с ними делает пайплайн:

    ok             — факты подтверждаются источниками, вопрос покрыт
                     → END · answered, черновик показывается как есть
    incomplete     — не противоречит, но покрывает вопрос не полностью
                     → #7 web_search, затем #9
    hallucination  — есть факты, которых нет в источниках, или противоречие
                     → END · unverified, черновик НЕ показывается

Почему градер видит именно блоки чанков, а не исходный ответ поиска:
он должен судить по тому же тексту, который видела модель. Формирование
блока общее (text.chunks_block) — если бы #5 собирал контекст по-своему,
он проверял бы один текст, а модель писала по другому.

Почему веб-ответ обратно не проверяется: об этом заботится маршрут
(`generate_web → END`), а не этот блок. Градер — про черновик #4.

Чего блок не делает:
    * не правит черновик — только выносит решение;
    * не ходит в веб — только предлагает поисковый запрос;
    * не пишет в Context — вердикт читает вызывающий узел.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Literal

from dotenv import load_dotenv

load_dotenv()

from LLM_app.langgraph.context import Context
from LLM_app.langgraph.message import (
    Chunk,
    chunks_block,
    clip_text,
    content_to_text,
)
from LLM_app.llm import grader_llm, llm_slot


# --- Настройки #5 -----------------------------------------------------------
# Сколько контекста показать градеру. Ровно столько же, сколько влезает в #4:
# проверять надо по тому, что модель видела, а не по всему, что нашлось.
GRADER_CONTEXT_MAX_CHARS = int(os.getenv("GRADER_CONTEXT_MAX_CHARS", "2500"))
# Потолок на проверяемый ответ: при 1500 токенах генерации он не достигается,
# но защищает от случайно огромного черновика.
GRADER_ANSWER_MAX_CHARS = int(os.getenv("GRADER_ANSWER_MAX_CHARS", "3000"))
# Длина поискового запроса для #7. Длинный запрос Tavily всё равно обрежет,
# а короткий точнее.
SEARCH_QUERY_MAX_CHARS = int(os.getenv("GRADER_SEARCH_QUERY_MAX_CHARS", "120"))
# Потолок на вопрос в промпте. Вопрос длиннее — это уже не вопрос, а вставленный
# текст инструкции; режем, чтобы он не вытеснил контекст.
QUESTION_MAX_CHARS = 500
# Причина вердикта идёт в лог и в отладку, пользователю не показывается.
REASON_MAX_CHARS = 200


VerdictName = Literal["ok", "incomplete", "hallucination"]


@dataclass(slots=True, frozen=True)
class Verdict:
    """Решение градера. Имутабельный: вердикт не правят, его выносят.

    `search_query` заполнен только для `incomplete`: остальным веткам искать
    в вебе нечего.
    """

    verdict: VerdictName
    reason: str = ""
    search_query: str = ""

    @property
    def is_ok(self) -> bool:
        """Черновик можно показывать как есть."""
        return self.verdict == "ok"

    @property
    def is_hallucination(self) -> bool:
        """Черновик противоречит источникам — показывать нельзя."""
        return self.verdict == "hallucination"

    @property
    def needs_web(self) -> bool:
        """Нужен веб-поиск и повторная генерация (#7 → #9)."""
        return self.verdict == "incomplete"


GRADE_PROMPT = """\
Ты — проверяющий фактов. Реши, можно ли показывать ОТВЕТ пользователю,
сверив его с блоком КОНТЕКСТ.

Отвечай ТОЛЬКО валидным JSON, без пояснений и без markdown.

=== ФОРМАТ ===
{{"verdict": "ok|incomplete|hallucination", "reason": "до 15 слов", "search_query": "..."}}

=== ВЕРДИКТЫ ===
ok            — все конкретные утверждения о препаратах подтверждаются КОНТЕКСТОМ
                (пусть переформулированные), и ОТВЕТ отвечает на ВОПРОС целиком.
incomplete    — ОТВЕТ не противоречит КОНТЕКСТУ, но отвечает не полностью:
                пропущена часть вопроса, или в КОНТЕКСТЕ есть данные, которые
                ОТВЕТ не использовал.
hallucination — в ОТВЕТЕ есть конкретные факты о препаратах (дозы, побочные
                эффекты, взаимодействия, противопоказания, диагнозы), которых
                нет в КОНТЕКСТЕ, или которые ему противоречат.

=== ЧТО НЕ СЧИТАЕТСЯ ФАКТОМ ===
Дисклеймер, совет обратиться к врачу, фраза "в источниках ответа нет",
перечисление URL, стиль и длина. Стиль не оценивай вовсе.
Приветствие, благодарность, "кто ты", предложение задать вопрос о препаратах —
тоже не факты. Если вопрос не медицинский и ОТВЕТ не содержит утверждений о
препаратах, вердикт ok, даже когда КОНТЕКСТ пуст.

=== search_query ===
Только для incomplete: короткий поисковый запрос по-русски, 3–7 слов,
без кавычек и без названий сайтов. Для ok и hallucination — пустая строка.

=== ПРИМЕРЫ ===

ВОПРОС: Какие побочные эффекты у сертралина?
КОНТЕКСТ:
[1] Сертралин | Нежелательные реакции
Тошнота, диарея, тремор, бессонница.
ОТВЕТ: Чаще всего тошнота и тремор, возможна бессонница.
JSON: {{"verdict": "ok", "reason": "все побочки есть в контексте", "search_query": ""}}

ВОПРОС: Можно ли принимать сертралин при беременности?
КОНТЕКСТ:
[1] Сертралин | Беременность и грудное вскармливание
Применять с осторожностью, только если ожидаемая польза превышает риск.
ОТВЕТ: Применять с осторожностью.
JSON: {{"verdict": "incomplete", "reason": "не сказано о рисках для плода", "search_query": "сертралин беременность риск для плода"}}

ВОПРОС: Можно ли пить алкоголь с пароксетином?
КОНТЕКСТ:
[1] Пароксетин | Взаимодействия
Алкоголь усиливает седативный эффект пароксетина.
ОТВЕТ: Да, можно, если не превышать дозу.
JSON: {{"verdict": "hallucination", "reason": "ответ противоречит контексту", "search_query": ""}}

ВОПРОС: Чем лечат паническое расстройство?
КОНТЕКСТ:
[1] Паническое расстройство | Лечение
Препараты первой линии — СИОЗС.
ОТВЕТ: Паническое расстройство лечат сертралином в дозе 50 мг.
JSON: {{"verdict": "hallucination", "reason": "доза 50 мг не подтверждена контекстом", "search_query": ""}}

ВОПРОС: Привет!
КОНТЕКСТ:
(источников нет)
ОТВЕТ: Здравствуйте! Задайте вопрос о лекарствах, и я помогу.
JSON: {{"verdict": "ok", "reason": "приветствие, фактов о препаратах нет", "search_query": ""}}

=== ТЕКУЩИЙ ХОД ===
ВОПРОС: {question}

КОНТЕКСТ:
{context}

ОТВЕТ:
{answer}

=== JSON ===
"""


# Синонимы, которые модель выдаёт вместо наших трёх слов. Приводим к канону,
# а не отбрасываем вердикт: иначе половина ответов уходила бы в incomplete
# только из-за формулировки.
_VERDICT_ALIASES: dict[str, VerdictName] = {
    "ok": "ok",
    "good": "ok",
    "valid": "ok",
    "supported": "ok",
    "true": "ok",
    "accept": "ok",
    "incomplete": "incomplete",
    "partial": "incomplete",
    "insufficient": "incomplete",
    "incomplete_answer": "incomplete",
    "hallucination": "hallucination",
    "hallucinated": "hallucination",
    "contradiction": "hallucination",
    "contradicts": "hallucination",
    "false": "hallucination",
    "invalid": "hallucination",
    "unsupported": "hallucination",
}


def _json_object(text: str) -> dict:
    """Первый JSON-объект из ответа модели, иначе пустой словарь.

    Модель работает в json_mode, поэтому объект обычно чистый. Две попытки —
    страховка от лишнего текста: сначала от первой `{` до последней `}`
    (вдруг модель дописала объяснение после), затем до первой `}` (вдруг
    дописала второй объект). JSON вердикта плоский — вложенных скобок нет,
    поэтому вторая попытка корректна.
    """
    raw = text.strip()
    start = raw.find("{")
    if start == -1:
        return {}

    candidates: list[str] = []
    end = raw.rfind("}")
    if end > start:
        candidates.append(raw[start : end + 1])
    first_close = raw.find("}", start)
    if first_close != -1:
        candidates.append(raw[start : first_close + 1])

    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(data, dict):
            return data
    return {}


def parse_verdict(text: str, question: str = "") -> Verdict:
    """Разобрать ответ градера. Всегда возвращает вердикт, никогда не бросает.

    Мусор и обрыв → `incomplete`: это не «ответ хорош» (пропустили бы
    галлюцинацию) и не «ответ ложен» (потеряли бы верный черновик), а
    «нужны ещё источники» — самый безопасный исход. Поисковый запрос тогда
    строится из самого вопроса, чтобы #7 было с чем идти.
    """
    data = _json_object(text)

    raw_verdict = str(data.get("verdict", "")).strip().lower()
    verdict: VerdictName = _VERDICT_ALIASES.get(raw_verdict, "incomplete")

    reason = clip_text(str(data.get("reason", "")).strip(), REASON_MAX_CHARS)
    if not reason:
        reason = "вердикт не разобран" if not data else "причина не указана"

    query = str(data.get("search_query", "")).strip()
    if verdict == "incomplete":
        # Пустой запрос — не повод идти в веб с пустой строкой: берём вопрос.
        query = query or question
    else:
        query = ""

    return Verdict(
        verdict=verdict,
        reason=reason,
        search_query=clip_text(query.strip(), SEARCH_QUERY_MAX_CHARS),
    )


def build_grade_prompt(question: str, chunks: list[Chunk], draft: str) -> str:
    """Собрать промпт #5 без вызова модели — для тестов и отладки."""
    context_block, _ = chunks_block(chunks, GRADER_CONTEXT_MAX_CHARS)
    return GRADE_PROMPT.format(
        question=clip_text(question, QUESTION_MAX_CHARS),
        context=context_block,
        answer=clip_text(draft, GRADER_ANSWER_MAX_CHARS),
    )


async def grade(context: Context, draft: str) -> Verdict:
    """#5: проверить черновик по чанкам текущего вопроса.

    `context` — снимок #3, тот же, что получал #4. Поэтому #5 проверяет
    ровно тот текст источников, который видела модель.

    Пустой черновик не отправляется в модель: проверять нечего, а веб может
    дать ответ — сразу `incomplete` с запросом из вопроса.

    Исключения модели не гасятся: без вердикта ход нельзя завершить, и worker
    закроет его как ошибку. В отличие от #1 (там есть запасной векторный путь)
    у #5 запасного решения нет.
    """
    question = context.question_text()

    if not draft or not draft.strip():
        print(">>> #5 GRADE: пустой черновик -> incomplete")
        return parse_verdict("", question)

    prompt = build_grade_prompt(question, context.chunks_for_prompt(), draft)
    started = time.time()

    async with llm_slot("grader"):
        response = await grader_llm.ainvoke(prompt)

    raw = content_to_text(response.content)
    verdict = parse_verdict(raw, question)
    if not _json_object(raw):
        print(f">>> #5 GRADE PARSE: ответ не JSON -> incomplete, raw={raw[:160]!r}")

    print(
        f">>> #5 GRADE: verdict={verdict.verdict} reason={verdict.reason!r} "
        f"query={verdict.search_query!r} draft={len(draft)} симв. "
        f"({time.time() - started:.2f}s)"
    )
    return verdict
