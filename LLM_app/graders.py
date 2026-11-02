# LLM_app/graders.py

import os
import json

# Модель градера берётся из единой фабрики (LLM_app/llm.py): по умолчанию это
# та же модель, что и основная, чтобы Ollama не держала в RAM вторую копию.
# num_ctx/num_predict/think настраиваются там же через .env.
from LLM_app.llm import grader_llm, llm_slot, MODEL_GRADER

ANSWER_GRADER_PROMPT = """\
Ты — медицинский редактор. Оцени, подтверждается ли ОТВЕТ контекстом.

Правила:
- ФАКТ — это утверждение о препарате: показания, дозы и схема применения,
  противопоказания, взаимодействия, побочные эффекты, состав, условия хранения,
  особенности применения у групп пациентов и т.п.
- "supported": true — если каждое фактическое утверждение в ответе можно найти
  в контексте (пусть и переформулированное).
- "supported": false — если в ответе есть факты о препарате, которых нет
  в контексте (галлюцинация).
- Не оценивай стиль, только факты.
- НЕ считаются фактами вне контекста (их отсутствие в контексте НЕ делает ответ
  неподтверждённым — иначе правила 2–4 системного промпта конфликтуют с оценкой):
  * дисклеймеры и рекомендации обратиться к врачу или работнику аптеки,
    напоминания свериться с инструкцией;
  * фразы о том, что в предоставленных источниках ответа нет;
  * перечисление URL-источников, взятых из контекста;
  * служебные связки и ссылки на историю диалога («как говорилось выше»,
    «в вашем вопросе речь о…») — они не добавляют новых фактов о препарате.
- Оценивай только содержательные утверждения о препаратах; если после вычета
  дисклеймеров и отказов таких утверждений не осталось — "supported": true.
- Если контекст пустой — "supported": false (даже если в ответе только
  дисклеймер: пустой контекст означает, что проверять нечего).

Контекст:
{context}

Вопрос: {question}

Ответ:
{answer}

JSON: {{"supported": true|false, "reason": "..."}}
"""


async def grade_answer(question: str, context: str, answer: str) -> dict:
    """Возвращает {"supported": bool, "reason": str}."""
    ctx_max = int(os.getenv("GRADER_CONTEXT_MAX_CHARS", "6000"))
    ans_max = int(os.getenv("GRADER_ANSWER_MAX_CHARS", "4000"))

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
        data = json.loads(content)
        return {
            "supported": bool(data.get("supported", False)),
            "reason": str(data.get("reason", "")),
        }
    except Exception as e:
        print(f">>> GRADER ERROR: {e}")
        return {"supported": False, "reason": f"grader error: {e}"}