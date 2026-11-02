# Data_making/edge_filters.py
"""
Детерминированные фильтры рёбер: TREATS подтверждается только индикационной цитатой.

Проблема. Модель извлекает TREATS из любого фрагмента, где рядом встретились
препарат и болезнь, и получаются ложные факты вида:

  escitalopram -> hepatic impairment  («In patients with ... hepatic impairment,
                                       the initial dose is 5 mg per day»)
  paroxetine   -> epilepsy            («you have epilepsy or have had a seizure»)
  paroxetine   -> renal impairment    («if you have liver or kidney problems,
                                       your doctor will select a lower dose»)
  sertraline   -> post-traumatic stress disorder
                                      («PTSD is a pathological condition that may occur»)

Это не показания, а меры предосторожности, дозирование или просто описание
болезни. Такие TREATS опасны: RAG отвечает «препарат лечит эпилепсию».

Решение. Оставляем TREATS, только если ХОТЯ БЫ ОДНА цитата-доказательство
является индикационной:

  1) чанк из раздела «Показания к применению»; ИЛИ
  2) предложение, внутри которого лежит цитата, содержит маркер показания
     («is used to treat», «indicated for», «for the treatment of», «is a
     medicine for», «used for», «prescribed for», «prevention of» и т.п.).

Проверяется ПРЕДЛОЖЕНИЕ, а не окно ±N символов: показания в листовках идут
одним длинным перечислением («SERTRALIN-LF is used to treat ...; panic
disorder ...; obsessive-compulsive disorder ...»), и цитата может стоять
на 300 символов дальше самого глагола «treat».

Модуль ничего не знает про API и Neo4j: чистые функции над
(chunk_section, english_text, quote) — можно применять и к свежим ответам
модели, и к старым кешам, и к готовому edges.json.
"""

from __future__ import annotations

import re

# Разделы, где TREATS считается доказанным самим разделом.
INDICATION_SECTIONS = {
    "Показания к применению",
}

# СИЛЬНЫЕ маркеры: фраза однозначно называет назначение препарата, даже если
# она стоит внутри предложения про предосторожности. Например:
#   «Do not take SERTRALIN-LF if you take monoamine oxidase inhibitors (MAOIs)
#    used to treat depression or Parkinson's disease» — здесь «used to treat»
#    относится к самому классу MAOI и является верным фактом.
STRONG_MARKERS = [
    r"\bis used to treat\b",
    r"\bused to treat\b",
    r"\bused in the treatment\b",
    r"\bindicat",                    # indicated / indication
    r"\bis a medicine for\b",
    r"\bmedicine for patients\b",
]

# СЛАБЫЕ маркеры: сами по себе недостаточны — в предложении не должно быть
# признаков предостережения/дозирования.
# Сознательно НЕТ слишком общих слов:
#   "therapy"      — ловит «you are receiving electroconvulsive therapy»;
#   "treated with" — ловит «patients with mental disorders treated with
#                    antidepressants» (это описание риска, а не показание).
WEAK_MARKERS = [
    r"\bused for\b",                 # "used for infections", "used for schizophrenia"
    r"\bfor the treatment of\b",
    r"\btreatment of\b",
    r"\btreating\b",
    r"\bprescribed for\b",
    r"\bmanagement of\b",
    r"\brelief of\b",
    r"\bprevent(s|ion|ing)?\b",
    r"\bfor patients (suffering|with)\b",
]

# Признаки НЕ показания: если они есть в предложении, СЛАБЫЙ маркер не
# спасает — это предостережение, дозирование или взаимодействие.
NEGATIVE_MARKERS = [
    r"\bif you\b",
    r"\bdo not\b",
    r"\btell your (doctor|pharmacist|nurse)\b",
    r"\bconsult your doctor\b",
    r"\bbefore (taking|starting|beginning|using)\b",
    r"\bdose adjustment\b",
    r"\btitrat",
    r"\bcoadministration\b",
    r"\bconcomitant",
    r"\bcontraindicat",
    r"\brisk of\b",
    r"\bcaution\b",
    r"\bmonitor",
    r"\bmay (occur|increase|cause|be)\b",
    r"\boverdose\b",
    r"\bwithdrawal\b",
    r"\bshould be used cautiously\b",
    r"\bmaximum dose\b",
]

_STRONG_RE = re.compile("|".join(f"(?:{m})" for m in STRONG_MARKERS))
_WEAK_RE = re.compile("|".join(f"(?:{m})" for m in WEAK_MARKERS))
_NEGATIVE_RE = re.compile("|".join(f"(?:{m})" for m in NEGATIVE_MARKERS))

# Границы предложения: точка/!/? + пробел. Точка внутри «St. John's wort» не
# рвёт предложение, потому что после неё нет пробела с заглавной буквы, но
# проверка ниже всё равно работает на подстроке — риск ложного разрыва
# безвреден: маркер ищется в предложении, содержащем цитату, и при разрыве
# предложение просто станет короче (тогда ребро будет отброшено — безопасная
# сторона для TREATS).
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def sentence_with(text: str, quote: str) -> str:
    """
    Предложение из text, внутри которого встречается quote.

    Если цитата не найдена (например, она была нормализована иначе) —
    возвращается пустая строка: без доказательства TREATS не подтверждаем.
    """
    if not text or not quote:
        return ""
    pos = text.find(quote)
    if pos < 0:
        return ""
    start = 0
    end = len(text)
    for match in _SENTENCE_SPLIT_RE.finditer(text):
        if match.end() <= pos:
            start = match.end()
            continue
        if match.start() >= pos + len(quote):
            end = match.start()
        break
    return text[start:end]


def has_strong_marker(sentence: str) -> bool:
    return bool(_STRONG_RE.search(sentence or ""))


def has_weak_marker(sentence: str) -> bool:
    return bool(_WEAK_RE.search(sentence or ""))


def is_precaution_sentence(sentence: str) -> bool:
    return bool(_NEGATIVE_RE.search(sentence or ""))


def is_indication_evidence(section: str, text_en: str, quote: str) -> bool:
    """
    Является ли (раздел, текст чанка, цитата) доказательством показания.

    section — русское название раздела чанка (как в Qdrant);
    text_en — нормализованный английский текст чанка;
    quote   — нормализованная цитата из ответа модели.

    Правила по убыванию силы:
      1. раздел «Показания к применению» — доказательство целиком;
      2. сильный маркер («is used to treat», «indicated for», «is a medicine
         for») — доказательство даже внутри предложения с предостережением,
         потому что относится к называемому препарату/классу;
      3. слабый маркер («used for», «treatment of», «prevention of») — только
         если в предложении нет признаков предостережения/дозирования.
    Если ничего не сработало — TREATS не подтверждён.
    """
    if (section or "").strip() in INDICATION_SECTIONS:
        return True

    sentence = sentence_with(text_en, quote)
    if not sentence:
        return False
    if has_strong_marker(sentence):
        return True
    if not has_weak_marker(sentence):
        return False
    return not is_precaution_sentence(sentence)


def filter_relations(
    relations: list[dict],
    *,
    section: str,
    text_en: str,
) -> tuple[list[dict], list[dict]]:
    """
    Делит рёбра одного чанка на (принятые, отклонённые).

    Отклоняются только TREATS без индикационной цитаты. Остальные предикаты
    проверяются своими правилами в extract_edges.validate_relation() и здесь
    не трогаются.

    Отклонённые записи сохраняют причину: её печатает отчёт, чтобы удаление
    не выглядело потерей данных.
    """
    kept: list[dict] = []
    rejected: list[dict] = []
    for rel in relations:
        if rel.get("predicate") != "TREATS":
            kept.append(rel)
            continue
        quote = rel.get("quote") or ""
        if is_indication_evidence(section, text_en, quote):
            kept.append(rel)
            continue
        rejected.append({**rel, "reason": "treats_without_indication_quote"})
    return kept, rejected
