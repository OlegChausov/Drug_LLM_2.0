# LLM_app/graders.py

import os
import json
import re

# Модель градера берётся из единой фабрики (LLM_app/llm.py): по умолчанию это
# та же модель, что и основная, чтобы Ollama не держала в RAM вторую копию.
# num_ctx/num_predict/think настраиваются там же через .env.
from LLM_app.llm import grader_llm, llm_slot, MODEL_GRADER

ANSWER_GRADER_PROMPT = """\
Проверь, подтверждается ли ОТВЕТ контекстом.

ВАЖНО: не рассуждай, не объясняй, не пиши "Хорошо, давай разберусь".
Сразу верни один JSON-объект.

supported=true, если:
- факты о препаратах в ответе есть в контексте (пусть переформулированные), ИЛИ
- в ответе есть общие медицинские сведения, не противоречащие контексту
  (определение болезни, механизм действия, общие рекомендации).

supported=false, если:
- в ответе есть конкретные факты о препаратах (дозы, болезни, побочки),
  которых нет в контексте, и они противоречат контексту или выглядят как
  галлюцинация;
- контекст пустой;
- ответ содержит только дисклеймер и ничего больше.

НЕ считаются фактами вне контекста (не влияют на supported):
дисклеймеры, рекомендации обратиться к врачу, фразы «в источниках ответа нет»,
перечисление URL, служебные связки, ссылки на историю диалога.

Не оценивай стиль, только факты.

Контекст:
{context}

Вопрос: {question}

Ответ:
{answer}

JSON: {{"supported": true|false, "reason": "кратко"}}
"""


def _extract_json(text: str) -> dict:
    """
    Извлекает JSON из ответа модели.
    
    Модели на CPU часто обрывают ответ на середине (лимит токенов),
    оставляя незакрытые кавычки или скобки. Этот парсер пытается
    спасти такие ответы, вырезая или достраивая недостающие части.
    """
    if not text:
        return {}

    text = text.strip()

    # 1. Базовая попытка: вырезать от первой { до последней }
    match = re.search(r'\{.*\}', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    # 2. Попытка спасти обрезанный JSON
    if text.startswith("{") or "{" in text:
        start = text.find("{")
        # Если нет закрывающей скобки, пробуем найти обрезанный reason
        # и принудительно закрыть JSON
        if '"supported"' in text:
            # Ищем значение supported
            supported_match = re.search(r'"supported"\s*:\s*(true|false)', text, re.IGNORECASE)
            if supported_match:
                supported_val = supported_match.group(1).lower() == "true"
                
                # Пытаемся вытащить reason
                reason = ""
                reason_match = re.search(r'"reason"\s*:\s*"(.*)', text, re.DOTALL)
                if reason_match:
                    # Обрезаем до последней кавычки, если она есть
                    raw_reason = reason_match.group(1)
                    if '"' in raw_reason:
                        reason = raw_reason[:raw_reason.rfind('"')]
                    else:
                        reason = raw_reason
                
                return {"supported": supported_val, "reason": reason}

   # 4. Последний шанс: "supported" где угодно в тексте, даже без валидного JSON
    m = re.search(r'"supported"\s*:\s*(true|false)', text, re.IGNORECASE)
    if m:
        return {"supported": m.group(1).lower() == "true", "reason": "salvaged"}

    # 5. Если модель начала рассуждать и не дошла до JSON — считаем, что
    #    градер не смог проверить. Это НЕ supported=false: лучше перестраховаться
    #    и вернуть "unknown", чтобы пайплайн не отбрасывал корректный ответ.
    return {}


async def grade_answer(question: str, context: str, answer: str) -> dict:
    """Возвращает {"supported": bool, "reason": str}."""
    # Увеличил лимиты по умолчанию: 150 токенов для контекста и 200 для ответа
    ctx_max = int(os.getenv("GRADER_CONTEXT_MAX_CHARS", "2500"))
    ans_max = int(os.getenv("GRADER_ANSWER_MAX_CHARS", "3000"))

    prompt = ANSWER_GRADER_PROMPT.format(
        question=question,
        context=(context or "")[:ctx_max],
        answer=(answer or "")[:ans_max],
    )

    try:
        async with llm_slot("grader"):
            resp = await grader_llm.ainvoke(prompt)
        
        content = resp.content
        if isinstance(content, list):
            content = "".join(
                b.get("text", "") if isinstance(b, dict) else str(b)
                for b in content
            )

        # Используем мягкий парсер вместо жесткого json.loads
        data = _extract_json(content)
        
        if not data:
            # Если парсер не смог ничего вытащить
            print(f">>> GRADER PARSE ERROR: raw='{content[:100]}...'")
            return {"supported": False, "reason": f"grader parse error: {content[:100]}"}

        return {
            "supported": bool(data.get("supported", False)),
            "reason": str(data.get("reason", "")),
        }
    except Exception as e:
        print(f">>> GRADER ERROR: {e}")
        return {"supported": False, "reason": f"grader error: {e}"}