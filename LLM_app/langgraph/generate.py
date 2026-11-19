# LLM_app/langgraph/generate.py

"""
Блоки #4 и #9 схемы: генерация ответа.

    #4  Generate answer from RAG context   → generate(context)
    #9  Generate answer from web search    → generate_web(context, web_context, draft)

Почему в одном модуле: это один и тот же вызов модели с одним скелетом
промпта. Отличий два — откуда взялись источники и какую метку получит
сообщение (`source`). В двух файлах системный промпт пришлось бы держать
дважды, а два экземпляра одного текста расходятся через месяц правок.

    #4                                   #9
    ┌──────────────────────────┐         ┌──────────────────────────┐
    │ SYSTEM_PROMPT            │         │ SYSTEM_PROMPT            │
    │                          │         │ + WEB_RULES              │
    │ === КОНТЕКСТ ===         │         │ === КОНТЕКСТ ===         │
    │ [1] Сертралин | Побочки  │         │ [1] Сертралин | Побочки  │
    │ <текст чанка>            │         │ === ЧЕРНОВИК ===         │
    │                          │         │ <ответ #4>               │
    │                          │         │ === ВЕБ-ИСТОЧНИКИ ===    │
    │                          │         │ [Источник 1] ... URL ... │
    │ === ИСТОРИЯ ДИАЛОГА ===  │         │ === ИСТОРИЯ ДИАЛОГА ===  │
    │ === ВОПРОС ===           │         │ === ВОПРОС ===           │
    │ === ОТВЕТ ===            │         │ === ОТВЕТ ===            │
    └──────────────────────────┘         └──────────────────────────┘
             source="generate"                   source="generate_web"

Почему #9 видит и чанки тоже: черновик #4 собрал их по графу и векторному
поиску, а градер признал ответ НЕПОЛНЫМ, но не ложным. Значит, найденное
верно — его просто мало. Если на второй генерации выбросить чанки и
отвечать только по вебу, ответ потеряет знания из инструкций, то есть
перестанет быть RAG-ответом. Поэтому у #9 два блока источников: чанки
(сжатые) и веб.

Почему черновик #4 приходит в #9 аргументом, а не из Context: в журнал
попадает только терминальное сообщение. Черновик — промежуточный продукт
маршрута, такой же как вердикт #5 и веб-контекст #7. Записать его в Context
значило бы закрыть ход до проверки: при падении #7/#9 в журнале остался бы
ответ, которого пользователь не видел, и его пришлось бы откатывать. Второй
путь — читать черновик из журнала — тоже не работает: `render()` исключает
текущий ход, поэтому #9 всё равно понадобился бы отдельный аргумент.
Дешевле пронести строку в переменной worker'а ровно на один ход.

Порядок блоков не случаен: вопрос стоит последним, что читает модель.
Перед ним — до шести чанков и три хода истории; если вопрос окажется в
середине, 4B-модель начнёт отвечать на историю. ЧЕРНОВИК стоит сразу после
КОНТЕКСТА: это «источники → что из них уже удалось сказать», а веб идёт
после как добавка.

Чего модуль не делает:
    * не пишет в Context: сообщение возвращается, записывает терминальный
      узел (правило «в журнал попадает только терминальное сообщение»);
    * не ходит в веб: `web_context` приходит готовым текстом из #7;
    * не проверяет ответ: это #5.
"""

from __future__ import annotations

import os
import re
import time

from dotenv import load_dotenv

load_dotenv()

from LLM_app.langgraph.context import Context
from LLM_app.langgraph.message import (
    AssistantMessage,
    chunks_block,
    clip_text,
    content_to_text,
)
from LLM_app.llm import llm_slot, main_llm


# --- Настройки #4/#9 --------------------------------------------------------
# Бюджет блока чанков в #4. Шесть чанков по ~800 символов — это ~1900 токенов
# на русском, и вместе с историей (3000 симв.) и системным промптом они ещё
# влезают в LLM_NUM_CTX. Без этого лимита Ollama обрежет НАЧАЛО промпта,
# то есть правила из SYSTEM_PROMPT.
GENERATE_CONTEXT_MAX_CHARS = int(os.getenv("GENERATE_CONTEXT_MAX_CHARS", "2600"))
# Бюджет веб-блока в #9: три источника по 1500 символов уже не влезают
# вместе с чанками и историей.
WEB_CONTEXT_MAX_CHARS = int(os.getenv("WEB_CONTEXT_MAX_CHARS", "3000"))
# Бюджет чанков в #9 — намеренно меньше, чем в #4: рядом лежит веб.
WEB_CHUNKS_MAX_CHARS = int(os.getenv("WEB_CHUNKS_MAX_CHARS", "1200"))
# Бюджет блока ЧЕРНОВИК в #9. Ответ #4 — 3–6 предложений, обычно 300–700
# символов; 1000 хватает с запасом и не вытесняет веб.
WEB_DRAFT_MAX_CHARS = int(os.getenv("WEB_DRAFT_MAX_CHARS", "1000"))


SYSTEM_PROMPT = """\
Ты — медицинский ассистент по лекарственным препаратам. Отвечай по-русски.

Правила:
1. Источник фактов — блок "КОНТЕКСТ": фрагменты инструкций по применению и
   связи из графа знаний. Общие медицинские сведения (механизм действия,
   определение болезни) использовать можно.
2. Если вопрос не о лекарствах (приветствие, благодарность, "кто ты",
   светская беседа) — ответь коротко и предложи задать вопрос о препаратах.
   Правило 3 к таким репликам НЕ применяется: пустой КОНТЕКСТ здесь нормален.
3. Если вопрос медицинский, а в КОНТЕКСТЕ ответа нет — так и скажи:
   "В предоставленных источниках ответа нет" и предложи обратиться к врачу.
   Не додумывай.
4. Не заменяй консультацию специалиста: напоминай сверяться с инструкцией.
5. При признаках тяжёлой депрессии или суицидальных мыслях — направь к врачу,
   даже если контекст пуст.
6. Блок "ИСТОРИЯ ДИАЛОГА" нужен только чтобы понять, о чём речь в текущем
   вопросе ("а у него…", "а можно ли ещё…"). Факты из истории — не источник:
   если их нет в КОНТЕКСТЕ, не используй.
7. Не выдумывай дозировки, формы выпуска, названия аптек и адреса.
8. Отвечай коротко: 3–6 предложений, списком — если пунктов несколько.
   Не пересказывай вопрос и не начинай с "Конечно".
"""

# Добавка только для #9: правила 9–11 продолжают нумерацию базовых.
WEB_RULES = """\
9. В блоке "ВЕБ-ИСТОЧНИКИ" — результаты поиска в интернете. Используй их там,
   где не хватает КОНТЕКСТА. Если веб противоречит инструкции — верь инструкции.
10. В конце ответа перечисли URL источников, на которые опирался.
11. Блок "ЧЕРНОВИК" — предыдущая попытка ответа, признанная неполной. Сохрани
   из неё всё, что подтверждается КОНТЕКСТОМ, и добавь недостающее из
   ВЕБ-ИСТОЧНИКОВ. Если черновик расходится с КОНТЕКСТОМ — верь КОНТЕКСТУ.
"""


# Модель иногда повторяет маркер из промпта или ставит "Ответ:" перед текстом.
_ECHO_RE = re.compile(r"^(?:={2,}\s*ОТВЕТ\s*={2,}|ОТВЕТ\s*:|Ответ\s*:)\s*", re.IGNORECASE)


def _clean_answer(text: str) -> str:
    """Убрать служебную обвязку, которую модель копирует из промпта.

    Три типовые привычки 4B-модели: повторить "=== ОТВЕТ ===", начать с
    "Ответ:" и дописать в конце ещё один заголовок блока. Всё это портит
    и ответ пользователю, и проверку #5.
    """
    text = text.replace("\r\n", "\n").strip()
    for _ in range(3):
        trimmed = _ECHO_RE.sub("", text).strip()
        if trimmed == text:
            break
        text = trimmed

    lines = text.split("\n")
    while lines and lines[-1].strip().startswith("==="):
        lines.pop()
    return "\n".join(lines).strip()


def _history_block(context: Context) -> str:
    """Блок "=== ИСТОРИЯ ДИАЛОГА ===" — закрытые ходы без текущего вопроса."""
    rendered = context.render(include_current=False).strip()
    return rendered or "(нет предыдущих ходов)"


def _compose(
    context: Context,
    web_context: str | None = None,
    draft: str | None = None,
) -> tuple[str, dict[str, int]]:
    """Собрать промпт и размеры блоков (для лога и тестов).

    `web_context is None` — это #4, иначе #9. Именно `is None`, а не пустая
    строка: пустой веб-контекст — ошибка маршрутизации, её ловит generate_web.

    `draft` учитывается только в #9 и может быть пустым: #4 умеет вернуть
    «ответа нет», и тогда блока ЧЕРНОВИК просто нет.
    """
    question = context.question_text()
    history = _history_block(context)
    chunks = context.chunks_for_prompt()

    chunk_budget = WEB_CHUNKS_MAX_CHARS if web_context is not None else GENERATE_CONTEXT_MAX_CHARS
    context_block, included = chunks_block(chunks, chunk_budget)

    parts = [SYSTEM_PROMPT]
    if web_context is not None:
        parts.append(WEB_RULES)

    parts.append(context_block)

    draft_chars = 0
    if web_context is not None and draft and draft.strip():
        header = "=== ЧЕРНОВИК (неполный) ==="
        # Как и у веба, лимит считается на блок целиком, вместе с заголовком.
        body_budget = max(0, WEB_DRAFT_MAX_CHARS - len(header) - 1)
        draft_block = f"{header}\n{clip_text(draft.strip(), body_budget)}"
        draft_chars = len(draft_block)
        parts.append(draft_block)

    web_chars = 0
    if web_context is not None:
        header = "=== ВЕБ-ИСТОЧНИКИ ==="
        # Лимит считается на весь блок, включая заголовок: иначе бюджет
        # «3000» превращался бы в 3022 и обещание в .env было бы неточным.
        body_budget = max(0, WEB_CONTEXT_MAX_CHARS - len(header) - 1)
        web_block = f"{header}\n{clip_text(web_context.strip(), body_budget)}"
        web_chars = len(web_block)
        parts.append(web_block)

    parts.append(f"=== ИСТОРИЯ ДИАЛОГА ===\n{history}")
    parts.append(f"=== ВОПРОС ===\n{question}")
    parts.append("=== ОТВЕТ ===")

    sizes = {
        "chunks": len(chunks),
        "included": included,
        "context": len(context_block),
        "draft": draft_chars,
        "history": len(history),
        "web": web_chars,
    }
    return "\n\n".join(parts), sizes


def build_prompt(
    context: Context,
    web_context: str | None = None,
    draft: str | None = None,
) -> str:
    """Только промпт — без вызова модели. Нужен тестам и отладке."""
    return _compose(context, web_context, draft)[0]


async def generate(context: Context) -> AssistantMessage:
    """#4: ответ по найденным чанкам.

    `context` — замороженный снимок #3 (`context(3)`): вопрос, история и
    чанки. Писать в него нельзя и не нужно — #4 возвращает черновик, а в
    журнал его кладёт терминальный узел после #5/#9. Исключения не гасятся:
    упавшая модель означает неудавшийся ход, и worker закроет его
    `AssistantMessage(text=None, source="error")`.
    """
    prompt, sizes = _compose(context)
    started = time.time()

    async with llm_slot("main"):
        response = await main_llm.ainvoke(prompt)

    text = _clean_answer(content_to_text(response.content))
    print(
        f">>> #4 GEN: chunks={sizes['included']}/{sizes['chunks']} "
        f"context={sizes['context']} симв. history={sizes['history']} симв. "
        f"prompt={len(prompt)} симв. answer={len(text)} симв. "
        f"({time.time() - started:.2f}s)"
    )
    if not text:
        print(">>> #4 GEN EMPTY: модель вернула пустой ответ")

    return AssistantMessage(text=text or None, source="generate")


async def generate_web(
    context: Context,
    web_context: str,
    draft: str | None = None,
) -> AssistantMessage:
    """#9: ответ по веб-источникам ПЛЮС чанкам и черновику #4.

    Чанки не выбрасываются: градер признал черновик неполным, но не ложным —
    значит, найденное верно, и веб лишь дополняет его.

    `context` — тот же замороженный снимок #3, что получал #4. `draft` —
    текст ответа #4. Проносится аргументом, а не через Context: журнал ещё
    не содержит ответа, ход закрывает терминальный узел. Пустой или
    отсутствующий черновик — норма (#4 вернул None): блока ЧЕРНОВИК не
    будет, останутся чанки и веб.
    """
    if not web_context or not web_context.strip():
        raise ValueError(
            "#9 без веб-контекста: маршрутизация должна была закрыть ход "
            "как failed (route_after_web)"
        )

    prompt, sizes = _compose(context, web_context.strip(), draft)
    started = time.time()

    async with llm_slot("main"):
        response = await main_llm.ainvoke(prompt)

    text = _clean_answer(content_to_text(response.content))
    print(
        f">>> #9 GEN-WEB: chunks={sizes['included']}/{sizes['chunks']} "
        f"context={sizes['context']} симв. draft={sizes['draft']} симв. "
        f"web={sizes['web']} симв. history={sizes['history']} симв. "
        f"prompt={len(prompt)} симв. answer={len(text)} симв. "
        f"({time.time() - started:.2f}s)"
    )
    if not text:
        print(">>> #9 GEN-WEB EMPTY: модель вернула пустой ответ")

    return AssistantMessage(text=text or None, source="generate_web")
