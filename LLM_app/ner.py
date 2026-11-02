# LLM_app/ner.py
#
# Первый шаг RAG: из вопроса пользователя достаём
#   1) узлы графа (entities) — английские канонические имена;
#   2) типы рёбер (relation_types) — какие связи нужны для ответа.
# По типам потом ограничивается обход графа (см. LLM_app/rag.py).

import json
import re

# Модель NER берётся из единой фабрики (LLM_app/llm.py): по умолчанию это та же
# модель, что и основная, чтобы Ollama не держала в RAM вторую копию.
from LLM_app.llm import ner_llm, llm_slot

# Типы рёбер соответствуют схеме графа (Data_making/extract_edges.py и
# load_graph.py): это настоящие типы Neo4j, а не строки в свойстве r.type.
ALLOWED_RELATION_TYPES = {
    "TREATS",
    "CAUSES",
    "INTERACTS_WITH",
    "CONTAINS",
}

# Модель иногда отвечает именами старой схемы: не отбрасываем ответ, а
# переводим в актуальный тип, иначе вопрос молча останется без графа.
LEGACY_RELATION_ALIASES = {
    "TARGET_ENTAILS": "TREATS",
    "UNTARGET_ENTAILS": "CAUSES",
}

MAX_ENTITIES = 5


QUERY_PROMPT = """\
Ты — экстрактор для медицинского графа знаний по лекарственным препаратам.
Твоя задача: по вопросу пользователя вернуть
  1) УЗЛЫ  — сущности вопроса в виде канонических английских имён из графа;
  2) РЁБРА — какие типы связей между этими узлами нужны, чтобы ответить.

Отвечай ТОЛЬКО валидным JSON, без пояснений и без markdown.

=== ФОРМАТ ОТВЕТА ===
{{"entities": ["...", "..."], "relation_types": ["...", "..."]}}

=== УЗЛЫ (entities) ===
Правила:
- Только английские имена в единственном числе, в нижнем регистре: "sertraline", "depression".
- Русское название, косвенный падеж, бренд или опечатка → всё равно верни каноническое
  английское имя: "сертралина", "Золофт", "sertralin" → "sertraline".
- Разговорное → медицинский термин: "побочки" → это не узел, это тип ребра;
  "болит голова" → "headache"; "плохое настроение" → "depressed mood".
- Если пользователь говорит о КЛАССЕ препаратов, верни имя класса, а не отдельный препарат:
  "СИОЗС", "антидепрессанты", "нейролептики" → "selective serotonin reuptake inhibitors",
  "antidepressant", "antipsychotic drug".
- Не выдумывай сущности, которых нет в вопросе. Контекст и «достройку» не добавляй.
- Максимум 5 сущностей. Если сущностей нет — пустой список.

Что реально есть в графе (примеры настоящих имён, используй именно такой вид):
  препараты:      sertraline, paroxetine, venlafaxine, duloxetine,
                  escitalopram, bupropion, tramadol, warfarin, metoprolol,
                  linezolid, mefloquine
  вещества:       alcohol, st john's wort, tryptophan, activated charcoal
  классы:         selective serotonin reuptake inhibitors,
                  serotonin and norepinephrine reuptake inhibitors,
                  tricyclic antidepressant, monoamine oxidase inhibitor,
                  irreversible monoamine oxidase inhibitor, antidepressant,
                  neuroleptic, nonsteroidal anti-inflammatory drug
  болезни:        depression, major depressive disorder, anxiety disorder,
                  generalized anxiety disorder, panic disorder,
                  obsessive-compulsive disorder, social anxiety disorder,
                  post-traumatic stress disorder, pregnancy,
                  renal impairment, hepatic impairment
  симптомы:       panic attack, sleep disturbance, depressed mood
  побочки:        nausea, vomiting, tremor, headache, serotonin syndrome,
                  hyponatremia, suicidal ideation, sexual dysfunction

=== РЁБРА (relation_types) ===
Четыре типа, можно вернуть несколько:

1. "TREATS" — препарат или класс ЛЕЧИТ болезнь/симптом (показание).
   Нужен, когда спрашивают: чем лечить, помогает ли, показания, эффективность.
2. "CAUSES" — препарат или класс ВЫЗЫВАЕТ побочку, симптом или состояние.
   Нужен, когда спрашивают: побочные эффекты, вред, риски, можно ли при беременности.
3. "INTERACTS_WITH" — взаимодействие двух препаратов/веществ/классов.
   Нужен, когда спрашивают: можно ли вместе, совместимость, одновременный приём.
4. "CONTAINS" — иерархия: класс ⊃ препарат, класс ⊃ класс.
   Нужен, когда спрашивают: к какому классу относится, что входит в группу,
   какие препараты этой группы.

Если вопрос общий («расскажи про варфарин», «что это за препарат») — верни все четыре типа.
Если вопрос вообще не про лекарства — верни пустые списки.

=== ПРИМЕРЫ (реальные пары из графа) ===

Вопрос: Можно ли пить алкоголь с пароксетином?
Ответ: {{"entities": ["alcohol", "paroxetine"], "relation_types": ["INTERACTS_WITH"]}}

Вопрос: Какие побочки у сертралина?
Ответ: {{"entities": ["sertraline"], "relation_types": ["CAUSES"]}}

Вопрос: Чем лечат депрессию?
Ответ: {{"entities": ["depression"], "relation_types": ["TREATS"]}}

Вопрос: Можно ли принимать сертралин при беременности?
Ответ: {{"entities": ["sertraline", "pregnancy"], "relation_types": ["CAUSES"]}}

Вопрос: К какому классу относится венлафаксин?
Ответ: {{"entities": ["venlafaxine"], "relation_types": ["CONTAINS"]}}

Вопрос: Какие препараты входят в группу СИОЗС?
Ответ: {{"entities": ["selective serotonin reuptake inhibitors"], "relation_types": ["CONTAINS"]}}

Вопрос: Какие побочные эффекты у СИОЗС?
Ответ: {{"entities": ["selective serotonin reuptake inhibitors"], "relation_types": ["CAUSES"]}}

Вопрос: Что будет, если вместе принимать зверобой и венлафаксин?
Ответ: {{"entities": ["st john's wort", "venlafaxine"], "relation_types": ["INTERACTS_WITH"]}}

Вопрос: Можно ли совместно принимать дулоксетин и трамадол?
Ответ: {{"entities": ["duloxetine", "tramadol"], "relation_types": ["INTERACTS_WITH"]}}

Вопрос: Чем лечат паническое расстройство?
Ответ: {{"entities": ["panic disorder"], "relation_types": ["TREATS"]}}

Вопрос: Расскажи про эсциталопрам.
Ответ: {{"entities": ["escitalopram"], "relation_types": ["TREATS", "CAUSES", "INTERACTS_WITH", "CONTAINS"]}}

Вопрос: Привет, как дела?
Ответ: {{"entities": [], "relation_types": []}}

=== ВОПРОС ПОЛЬЗОВАТЕЛЯ ===
{question}

=== JSON ===
"""


def _first_json_object(text: str) -> str:
    """
    Достаёт первый ПОЛНЫЙ JSON-объект из ответа модели (на случай лишнего текста).

    Сканируем с балансом фигурных скобок, игнорируя скобки внутри строк и
    экранированные символы. Поэтому два объекта подряд ({"a": 1}{"b": 2})
    дают ровно первый, а не склейку от первой "{" до последней "}" (как было
    с rfind — тогда json.loads падал и возвращался пустой результат).
    """
    if not isinstance(text, str):
        return ""
    start = text.find("{")
    if start == -1:
        return ""

    depth = 0
    in_string = False
    escaped = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]

    # Незакрытый объект — считаем мусором (parse_query_response вернёт empty).
    return ""


def parse_query_response(text: str) -> dict:
    """
    Разбор ответа модели. Всегда возвращает {"entities": [...], "relation_types": [...]}.
    Мусор/ошибки → пустые списки (пайплайн продолжает работу).
    """
    empty = {"entities": [], "relation_types": []}
    raw = _first_json_object(text)
    if not raw:
        return empty

    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return empty
    if not isinstance(data, dict):
        return empty

    entities = []
    for e in data.get("entities") or []:
        if isinstance(e, dict):          # модель иногда возвращает {{"name": ...}}
            e = e.get("name") or e.get("canonical") or ""
        e = re.sub(r"\s+", " ", str(e)).strip().lower()
        if e and len(e) > 2 and e not in entities:
            entities.append(e)
        if len(entities) >= MAX_ENTITIES:
            break

    raw_types = data.get("relation_types") or []
    if isinstance(raw_types, str):          # модель иногда отдаёт строку вместо списка
        raw_types = [raw_types]

    types = []
    for t in raw_types:
        t = str(t).strip().upper()
        t = LEGACY_RELATION_ALIASES.get(t, t)
        if t in ALLOWED_RELATION_TYPES and t not in types:
            types.append(t)

    return {"entities": entities, "relation_types": types}


async def extract_query(question: str) -> dict:
    """
    Узлы + типы рёбер по вопросу.
    Возвращает {"entities": [англ. имена], "relation_types": [типы связей]}.
    """
    prompt = QUERY_PROMPT.format(question=question)
    try:
        async with llm_slot("ner"):
            resp = await ner_llm.ainvoke(prompt)
        result = parse_query_response(resp.content)
        if not result["entities"] and not result["relation_types"]:
            print(f">>> NER EMPTY: {question!r} -> {resp.content[:200]!r}")
        return result
    except Exception as e:
        print(f">>> NER ERROR: {e}")
        return {"entities": [], "relation_types": []}


async def extract_entities(question: str) -> list[str]:
    """Совместимость: только узлы (старые вызовы)."""
    return (await extract_query(question))["entities"]
