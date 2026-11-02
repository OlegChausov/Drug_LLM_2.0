"""
ШАГ 5 ПАЙПЛАЙНА — офлайн-чистка готовых связей (без обращения к LLM/API).

clean_relations.py — убирает явную тавтологию, мусорные узлы и дубли из
relations.json, результат пишет в output/relations_clean.json.

Что делает:
  1. Убирает явную тавтологию и шум:
       - source == target;
       - цель связи — пустое понятие («побочный эффект», «симптом», …);
       - источник — безымянный дженерик («препарат», «психотропный препарат» …);
       - CONTAINS между разными категориями (болезнь ⊃ симптом, препарат ⊃ орган);
       - CONTAINS, где класс — дженерик («препарат ⊃ сертралин»);
       - CONTAINS с лекарственными формами («таблетка ⊃ сертралин»);
  2. Убирает явный мусор:
       - узлы типа Entity / Organ / CYP-ферменты;
       - вспомогательные вещества (опадрай, титана диоксид, макрогол …);
       - производитель («jubilant generics limited»);
       - TARGET/UNTARGET, где препарат стоит не в source;
       - INTERACTS_WITH, где хотя бы один узел — не препарат;
  3. Чинит очевидную ошибку классификации: TARGET_ENTAILS на побочку
     (target типа SideEffect) → переклассифицируется в UNTARGET_ENTAILS;
  4. Дедуплицирует записи (включая симметричные INTERACTS_WITH);
  5. Нормализует синонимы (единственное/множественное число, словарь
     синонимов, canonical_entities.json) — «зверобой» и «зверобой
     продырявленный» считаются одним узлом;
  6. Проверяет CONTAINS между классами и препаратами по whitelist
     ALLOWED_CLASS_MEMBERS (бупропион ∉ антипсихотиков и т. п.);
  7. Детектирует циклы CONTAINS (A ⊃ B и B ⊃ A);
  8. В режиме --strict подозрительные CONTAINS от классов не удаляются,
     а откладываются в relations_manual_review.json для ручной проверки.

Вход:  output/relations.json            (или --input)
Выход: output/relations_final.json      (или --output)
       output/clean_report.txt
       output/relations_manual_review.json  (только при --strict)

Запуск:
    python Data_making/clean_relations.py
    python Data_making/clean_relations.py --dry
    python Data_making/clean_relations.py --strict
    python Data_making/clean_relations.py --input output/relations.json --output output/relations_final.json
"""

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
ENTITIES_FILE = os.path.join(BASE_DIR, "canonical_entities.json")

DRUG_TYPES = {"Drug", "ActiveIngredient"}
COND_TYPES = {"Disease", "Symptom"}

# ---------------------------------------------------------------------------
# ТАВТОЛОГИЯ: пустые цели и безымянные источники
# ---------------------------------------------------------------------------
GENERIC_TARGETS = {
    "побочный эффект", "побочные эффекты", "побочное действие", "побочные действия",
    "нежелательная реакция", "нежелательные реакции", "нежелательное явление",
    "нежелательные явления", "симптом", "симптомы", "заболевание", "заболевания",
    "болезнь", "болезни", "состояние", "состояния", "эффект", "эффекты",
    "реакция", "реакции", "лекарство", "лекарства", "препарат", "препараты",
    "средство", "средства", "вещество", "вещества", "осложнение", "осложнения",
    "терапия", "лечение", "чувство", "чувства",
}

GENERIC_SOURCES = {
    "препарат", "препараты",
    "лекарственный препарат", "лекарственные препараты",
    "лекарственное средство", "лекарственные средства",
    "психотропный препарат", "психотропные препараты",
    "психотропное средство", "психотропные средства",
    "серотонинергический препарат", "серотонинергические препараты",
    "серотонинергический агент", "серотонинергическое средство",
    "лекарство", "лекарства", "средство", "средства", "вещество", "вещества",
    # «терапия → заболевание» — не связь препарата с болезнью
    "терапия", "лечение", "терапии",
}

# совсем общие классы: держать их в CONTAINS бессмысленно
GENERIC_CLASSES_FOR_CONTAINS = {
    "препарат", "препараты", "лекарственный препарат", "лекарственные препараты",
    "лекарственное средство", "лекарственные средства", "лекарство", "лекарства",
    "вещество", "вещества", "средство", "средства",
    "терапия", "лечение", "заболевание", "заболевания",
    "симптом", "симптомы", "состояние", "состояния",
    # размытые классы: «психотропный препарат ⊃ сертралин» ничего не даёт графу
    "психотропный препарат", "психотропные препараты",
    "серотонинергический препарат", "серотонинергические препараты",
}

# ---------------------------------------------------------------------------
# ЯВНЫЙ МУСОР: не-лекарства, которые NER пометил как препараты
# ---------------------------------------------------------------------------
JUNK_NODES = {
    # вода, наполнители, красители, полимеры
    "вода", "глюкоза", "желатин", "индигокармин", "алюминий", "аммония гидроксид",
    "гидроксипропилцеллюлоза", "дибутилсебацинат", "целлюлоза",
    "целлюлоза микрокристаллическая", "натрия хлорид", "натрий", "калий", "кальций",
    "опадрай белый", "опадрай", "титана диоксид", "макрогол",
    "полиэтиленгликоль", "полиэтиленгликоль 400", "сахарные сферы", "сахар",
    "сахароза", "кремния диоксид", "кроскармеллоза натрия", "стеарат магния",
    "лактоза", "крахмал", "тальк", "гипромеллоза",
    "гипромеллозы ацетат сукцинат",
    # производитель / организация
    "jubilant generics limited",
    # метаболиты и лабораторные показатели
    "5-гидроксилметаболит", "гликированный гемоглобин", "щелочная фосфатаза",
    "печеночные ферменты", "печеночный фермент", "серотонин", "норадреналин",
    "метгемоглобин", "холестерин", "креатинин", "аланинаминотрансфераза",
    "аспартатаминотрансфераза",
    # общие слова
    "антидот", "побочный эффект", "побочные эффекты",
}

# Лекарственные формы: не «содержат» препарат и не должны быть узлами графа
DRUG_FORMS = {
    "таблетка", "таблетки", "таблетка, покрытая пленочной оболочкой",
    "таблетки, покрытые пленочной оболочкой",
    "капсула", "капсулы", "капсула пролонгированного действия",
    "раствор", "растворы", "раствор для инъекций",
    "суспензия", "суспензии", "порошок", "порошки",
    "капли", "мазь", "гель", "крем", "спрей", "сироп", "эмульсия",
}

# Cyp-фермент — это НЕ болезнь и не препарат.
CYP_RE = re.compile(r"cyp\s*\d|\bcyp\b|цитохром", re.IGNORECASE)


# ---------------------------------------------------------------------------
# НОРМАЛИЗАЦИЯ СИНОНИМОВ
# ---------------------------------------------------------------------------
# Словарь ручных синонимов. Ключ — нормализованное имя, значение — каноническое
# нормализованное имя. Работает и в одну, и в другую сторону (см. canon()).
SYNONYMS = {
    "зверобой продырявленный": "зверобой",
    "зверобой": "зверобой",
    "норэпинефрин": "норадреналин",
    "норадреналин": "норадреналин",
    "селективные ингибиторы обратного захвата серотонина":
        "селективный ингибитор обратного захвата серотонина",
    "селективный ингибитор обратного захвата серотонина":
        "селективный ингибитор обратного захвата серотонина",
    "ингибиторы обратного захвата серотонина и норадреналина":
        "ингибитор обратного захвата серотонина и норадреналина",
    "ингибитор обратного захвата серотонина и норэпинефрина":
        "ингибитор обратного захвата серотонина и норадреналина",
    "психотропное средство": "психотропный препарат",
    "психотропные средства": "психотропный препарат",
    "неселективный необратимый ингибитор моноаминоксидазы":
        "ингибитор моноаминоксидазы",
    "обратимый неселективный ингибитор моноаминоксидазы":
        "ингибитор моноаминоксидазы",
    "селективный обратимый ингибитор моноаминоксидазы":
        "ингибитор моноаминоксидазы",
    "обратимый селективный ингибитор мао-а": "ингибитор моноаминоксидазы",
    "необратимый ингибитор мао-b": "ингибитор моноаминоксидазы",
}

# ---------------------------------------------------------------------------
# WHITELIST КЛАССОВ — самое важное для медицинской корректности.
# Если source входит в этот словарь, то CONTAINS разрешён только в члены
# соответствующего множества. Остальные CONTAINS от этого класса удаляются
# с пометкой contains_wrong_class_member (или откладываются при --strict).
# ---------------------------------------------------------------------------
ALLOWED_CLASS_MEMBERS = {
    "антидепрессант": {
        "амитриптилин", "венлафаксин", "дулоксетин", "имипрамин",
        "кломипрамин", "моклобемид", "пароксетин", "сертралин",
        "флувоксамин", "флуоксетин", "циталопрам", "эсциталопрам",
        "дезипрамин", "нортриптилин", "бупропион", "атомоксетин",
        "миртазапин", "тразодон",
    },
    "антипсихотический препарат": {
        "галоперидол", "рисперидон", "тиоридазин", "клозапин",
        "оланзапин", "перфеназин", "пимозид", "левомепромазин",
        "амисульприд", "кветиапин", "зипрасидон",
    },
    "трициклический антидепрессант": {
        "амитриптилин", "имипрамин", "кломипрамин",
        "дезипрамин", "нортриптилин",
    },
    "селективные ингибиторы обратного захвата серотонина": {
        "пароксетин", "сертралин", "флувоксамин",
        "флуоксетин", "циталопрам", "эсциталопрам",
    },
    "селективный ингибитор обратного захвата серотонина": {
        "пароксетин", "сертралин", "флувоксамин",
        "флуоксетин", "циталопрам", "эсциталопрам",
    },
    "ингибиторы обратного захвата серотонина и норадреналина": {
        "венлафаксин", "дулоксетин", "десвенлафаксин",
    },
    "ингибитор обратного захвата серотонина и норадреналина": {
        "венлафаксин", "дулоксетин", "десвенлафаксин",
    },
    "антикоагулянт": {
        "варфарин", "фенпрокумон", "эноксапарин", "гепарин",
        "дабигатран", "ривароксабан", "апиксабан",
    },
    "опиоидный анальгетик": {
        "трамадол", "фентанил", "метадон", "бупренорфин",
        "петидин", "пентазоцин", "тапентадол", "морфин",
    },
    "опиоид": {
        "трамадол", "фентанил", "метадон", "бупренорфин",
        "петидин", "пентазоцин", "тапентадол", "морфин",
    },
    "нестероидный противовоспалительный препарат": {
        "ибупрофен", "диклофенак", "мелоксикам", "целекоксиб",
        "этодолак", "ацетилсалициловая кислота", "метамизол натрия",
        "напроксен", "нимесулид",
    },
    "анальгетик": {
        "ибупрофен", "диклофенак", "ацетилсалициловая кислота",
        "метамизол натрия", "суматриптан", "трамадол", "фентанил",
        "парацетамол",
    },
    "ингибитор моноаминоксидазы": {
        "моклобемид", "селегилин", "транилципромин", "фенелзин",
        "изокарбоксазид", "ипрониазид", "ниаламид", "линезолид",
    },
    "антибиотик": {
        "моксифлоксацин", "эритромицин", "кларитромицин",
        "рифампицин", "телитромицин", "спарфлоксацин",
        "ципрофлоксацин", "линезолид", "амоксициллин",
    },
    "антиаритмическое средство": {
        "амиодарон", "дофетилид", "метопролол", "соталол",
        "хинидин", "флекаинид", "пропафенон",
    },
    "бета-блокатор": {"метопролол", "соталол", "бисопролол", "атенолол"},
    "противогрибковый препарат": {
        "кетоконазол", "итраконазол", "флуконазол",
        "вориконазол", "позаконазол",
    },
    "антигистаминный препарат": {
        "астемизол", "мизоластин", "лоратадин", "цетиризин", "дифенгидрамин",
    },
    "бензодиазепин": {
        "диазепам", "лоразепам", "феназепам", "алпразолам",
        "клоназепам", "фенобарбитал",
    },
    "ингибитор протеазы": {"ритонавир", "телапревир", "фосампренавир"},
    "пероральный контрацептив": {"этинилэстрадиол", "левоноргестрел"},
    "диуретик": {"фуросемид", "гидрохлоротиазид", "спиронолактон"},
}

# Классы, которые нельзя путать местами в CONTAINS: {A: приоритет}
# Чем больше число — тем более общий класс.
CLASS_LEVEL = {
    "антидепрессант": 3,
    "антипсихотический препарат": 3,
    "ингибитор моноаминоксидазы": 3,
    "опиоид": 3,
    "анальгетик": 3,
    "нестероидный противовоспалительный препарат": 3,
    "антибиотик": 3,
    "трициклический антидепрессант": 2,
    "селективный ингибитор обратного захвата серотонина": 2,
    "селективные ингибиторы обратного захвата серотонина": 2,
    "ингибитор обратного захвата серотонина и норадреналина": 2,
    "ингибиторы обратного захвата серотонина и норадреналина": 2,
    "антиаритмическое средство": 2,
    "антигистаминный препарат": 2,
    "противогрибковый препарат": 2,
    "бета-блокатор": 2,
    "бензодиазепин": 2,
    "антикоагулянт": 2,
    "ингибитор протеазы": 2,
    "диуретик": 2,
}

# классы из ALLOWED_CLASS_MEMBERS, у которых нет явного уровня,
# получают уровень по умолчанию 2 — иначе is_class_pair не сработает
for _cls in ALLOWED_CLASS_MEMBERS:
    CLASS_LEVEL.setdefault(_cls, 2)


def norm(name: str) -> str:
    if not isinstance(name, str):
        return ""
    return re.sub(r"\s+", " ", name.replace("ё", "е")).strip().lower()


def is_cyp(name: str) -> bool:
    return bool(CYP_RE.search(norm(name)))


def load_json(path, default):
    if not os.path.exists(path):
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Нормализация: использует SYNONYMS, canonical_entities.json (если есть
# canonical_name) и базовую эвристику для singular/plural.
# ---------------------------------------------------------------------------
def build_canon(entities):
    """Возвращает функцию canon(name) -> нормализованное каноническое имя."""
    by_norm = {}

    # из canonical_entities.json
    for name, data in entities.items():
        n = norm(name)
        if not n:
            continue
        target = norm(data.get("canonical_name", name))
        by_norm[n] = target

    # из ручного словаря SYNONYMS
    for k, v in SYNONYMS.items():
        by_norm[norm(k)] = norm(v)

    def _plural(n: str) -> str:
        """Очень мягкая нормализация plurals: только длинные слова на -и/-ы."""
        if len(n) > 5 and (n.endswith("и") or n.endswith("ы")):
            return n[:-1]
        return n

    def canon(name):
        n = norm(name)
        if not n:
            return ""
        if n in by_norm:
            return by_norm[n]
        # эвристика plurals
        p = _plural(n)
        if p in by_norm:
            return by_norm[p]
        return p  # нормализованное имя как каноническое

    return canon


def main():
    ap = argparse.ArgumentParser(description="Офлайн-чистка связей")
    ap.add_argument("--input", default=os.path.join(OUTPUT_DIR, "relations.json"))
    ap.add_argument("--output", default=os.path.join(OUTPUT_DIR, "relations_clean.json"))
    ap.add_argument("--report", default=os.path.join(OUTPUT_DIR, "clean_report.txt"))
    ap.add_argument("--review", default=os.path.join(OUTPUT_DIR, "relations_manual_review.json"))
    ap.add_argument("--dry", action="store_true", help="только показать статистику, файл не писать")
    ap.add_argument("--strict", action="store_true",
                    help="подозрительные CONTAINS от классов откладывать в отдельный файл")
    args = ap.parse_args()

    entities = load_json(ENTITIES_FILE, {})
    relations = load_json(args.input, [])
    if not relations:
        print(f"🛑 Нет входных связей: {args.input}")
        sys.exit(1)

    canon = build_canon(entities)

    # типизация: и по каноническому имени, и по оригинальному
    etype = {}
    for name, data in entities.items():
        tp = data.get("type", "Unknown")
        etype[norm(name)] = tp
        etype[canon(name)] = tp

    def t(name):
        return etype.get(canon(name)) or etype.get(norm(name)) or "Unknown"

    before = Counter(r.get("relation") for r in relations)

    clean = []
    manual_review = []       # только при --strict
    reasons = Counter()
    samples = {}
    reclassified = Counter()
    seen = set()              # (src_canon, rel, tgt_canon)
    seen_sym = set()          # неупорядоченная пара для INTERACTS_WITH

    def drop(reason, r, note=""):
        reasons[reason] += 1
        bucket = samples.setdefault(reason, [])
        if len(bucket) < 8:
            bucket.append(
                f"{r.get('source')} -[{r.get('relation')}]-> {r.get('target')}"
                + (f"   ({note})" if note else "")
            )

    for r in relations:
        src = r.get("source")
        tgt = r.get("target")
        rt = r.get("relation")
        if not rt:
            drop("no_relation_type", r)
            continue

        s_raw, g_raw = norm(src), norm(tgt)
        s = canon(src)
        g = canon(tgt)

        # --- базовая валидность --------------------------------------------
        if not s or not g:
            drop("empty_name", r)
            continue
        if s == g:
            drop("self_loop", r)
            continue

        dup_key = (s, rt, g)
        if dup_key in seen:
            drop("duplicate", r)
            continue

        st, gt = t(src), t(tgt)

        # --- явный мусор по типу и имени -----------------------------------
        if st == "Entity" or gt == "Entity":
            drop("type_entity", r, f"тип {st}/{gt}")
            continue
        if is_cyp(src) or is_cyp(tgt):
            drop("cyp_enzyme", r)
            continue
        if st == "Organ" or gt == "Organ":
            drop("organ_node", r, f"тип {st}/{gt}")
            continue
        if s_raw in JUNK_NODES or g_raw in JUNK_NODES:
            drop("junk_node", r, "наполнитель/метаболит/производитель")
            continue
        if s_raw in DRUG_FORMS or g_raw in DRUG_FORMS:
            drop("drug_form", r, "лекарственная форма не узел графа")
            continue

        # --- тавтология ----------------------------------------------------
        if rt in ("TARGET_ENTAILS", "UNTARGET_ENTAILS"):
            if g_raw in GENERIC_TARGETS or g in GENERIC_TARGETS:
                drop("generic_target", r, "цель — пустое понятие")
                continue
            if s_raw in GENERIC_SOURCES or s in GENERIC_SOURCES:
                drop("generic_source", r, "безымянный препарат")
                continue

        # --- починка классификации: лечение побочки → побочка --------------
        if rt == "TARGET_ENTAILS" and gt == "SideEffect":
            rt = "UNTARGET_ENTAILS"
            reclassified["target_side_effect_to_untarget"] += 1
            # тип связи изменился → ключ дедупликации надо пересчитать,
            # иначе можно сохранить дубль уже существующей UNTARGET-связи
            dup_key = (s, rt, g)
            if dup_key in seen:
                drop("duplicate", r)
                continue

        # --- правила по типу связи -----------------------------------------
        if rt == "CONTAINS":
            # дженерик-класс как источник или как цель
            if (s_raw in GENERIC_CLASSES_FOR_CONTAINS
                    or s in GENERIC_CLASSES_FOR_CONTAINS
                    or g_raw in GENERIC_CLASSES_FOR_CONTAINS
                    or g in GENERIC_CLASSES_FOR_CONTAINS):
                drop("contains_generic_class", r)
                continue

            same_cat = (st == gt)
            both_drug = (st in DRUG_TYPES and gt in DRUG_TYPES)
            if not (same_cat or both_drug):
                drop("contains_wrong_types", r, f"{st} ⊃ {gt}")
                continue

            # ---- whitelist классов ------------------------------------
            class_members = None
            if s_raw in ALLOWED_CLASS_MEMBERS:
                class_members = ALLOWED_CLASS_MEMBERS[s_raw]
            elif s in ALLOWED_CLASS_MEMBERS:
                class_members = ALLOWED_CLASS_MEMBERS[s]

            # класс ⊃ подкласс (антидепрессант ⊃ SSRI) — это законная иерархия,
            # хотя подкласса нет в списке конкретных препаратов. Проверяем по
            # CLASS_LEVEL: от более общего уровня к более специфичному.
            src_level = CLASS_LEVEL.get(s_raw) if CLASS_LEVEL.get(s_raw) is not None else CLASS_LEVEL.get(s)
            tgt_level = CLASS_LEVEL.get(g_raw) if CLASS_LEVEL.get(g_raw) is not None else CLASS_LEVEL.get(g)
            is_class_pair = (src_level is not None and tgt_level is not None
                             and src_level > tgt_level)

            if class_members is not None and not is_class_pair:
                if g_raw not in class_members and g not in class_members:
                    if args.strict:
                        rec = dict(r)
                        manual_review.append(rec)
                        reasons["contains_wrong_class_member_to_review"] += 1
                        bucket = samples.setdefault("contains_wrong_class_member_to_review", [])
                        if len(bucket) < 8:
                            bucket.append(
                                f"{r.get('source')} -[CONTAINS]-> {r.get('target')}"
                                f"   (class={s_raw}, member not in whitelist)"
                            )
                        continue
                    drop("contains_wrong_class_member", r,
                         f"{s_raw} ∌ {g_raw}")
                    continue

            # ---- направление иерархии классов ------------------------
            # если оба — классы, направление должно идти от более общего к
            # более специфичному (уровень A >= уровень B)
            la, lb = CLASS_LEVEL.get(s_raw), CLASS_LEVEL.get(g_raw)
            if la is not None and lb is not None and la < lb:
                drop("contains_inverted_hierarchy", r,
                     f"{s_raw}(L{la}) ⊃ {g_raw}(L{lb})")
                continue

        elif rt == "TARGET_ENTAILS":
            if st not in DRUG_TYPES:
                drop("target_source_not_drug", r, f"source={st}")
                continue
            if gt not in COND_TYPES:
                drop("target_target_not_condition", r, f"target={gt}")
                continue

        elif rt == "UNTARGET_ENTAILS":
            if st not in DRUG_TYPES:
                drop("untarget_source_not_drug", r, f"source={st}")
                continue
            if gt in DRUG_TYPES:
                drop("untarget_target_is_drug", r, f"target={gt}")
                continue
            if gt not in COND_TYPES and gt != "SideEffect":
                drop("untarget_target_bad_type", r, f"target={gt}")
                continue

        elif rt == "INTERACTS_WITH":
            if not (st in DRUG_TYPES and gt in DRUG_TYPES):
                drop("interacts_non_drug", r, f"{st}/{gt}")
                continue
            sym = tuple(sorted((s, g)))
            if sym in seen_sym:
                drop("duplicate_symmetric", r)
                continue
            seen_sym.add(sym)

        else:
            drop("unknown_relation_type", r, str(rt))
            continue

        seen.add(dup_key)
        rec = dict(r)
        rec["relation"] = rt
        # нормализованные имена тоже кладём — пригодится при загрузке
        rec["_source_canon"] = s
        rec["_target_canon"] = g
        clean.append(rec)

    # ---- пост-обработка: убрать оставшиеся циклы CONTAINS ------------
    if clean:
        contains_set = {
            (r["_source_canon"], r["_target_canon"])
            for r in clean if r["relation"] == "CONTAINS"
        }
        cycles = {(a, b) for (a, b) in contains_set if (b, a) in contains_set}
        if cycles:
            kept = []
            for r in clean:
                if r["relation"] == "CONTAINS":
                    key = (r["_source_canon"], r["_target_canon"])
                    if key in cycles or (key[1], key[0]) in cycles:
                        reasons["contains_cycle_post"] += 1
                        bucket = samples.setdefault("contains_cycle_post", [])
                        if len(bucket) < 8:
                            bucket.append(
                                f"{r['source']} -[CONTAINS]-> {r['target']}"
                            )
                        continue
                kept.append(r)
            clean = kept

    # ---- разрешение противоречий TARGET/UNTARGET ----------
    edge_types = defaultdict(set)
    for r in clean:
        if r["relation"] in ("TARGET_ENTAILS", "UNTARGET_ENTAILS"):
            edge_types[(r["_source_canon"], r["_target_canon"])].add(r["relation"])

    conflicts = {pair: types for pair, types in edge_types.items()
                 if len(types) > 1}

    if conflicts:
        # правило: TARGET_ENTAILS приоритетнее (лечение важнее побочки)
        kept = []
        for r in clean:
            if r["relation"] == "UNTARGET_ENTAILS":
                key = (r["_source_canon"], r["_target_canon"])
                if key in conflicts:
                    reasons["contradiction_dropped_untarget"] += 1
                    bucket = samples.setdefault("contradiction_dropped_untarget", [])
                    if len(bucket) < 8:
                        bucket.append(
                            f"{r['source']} -[UNTARGET_ENTAILS]-> {r['target']}"
                            f"   (на эту же пару есть TARGET_ENTAILS)"
                        )
                    continue
            kept.append(r)
        clean = kept

    after = Counter(r["relation"] for r in clean)

    # -----------------------------------------------------------------------
    # ОТЧЁТ
    # -----------------------------------------------------------------------
    lines = []
    P = lines.append
    P("=" * 74)
    P("ЧИСТКА СВЯЗЕЙ")
    P("=" * 74)
    P(f"вход : {args.input}")
    P(f"было связей        : {len(relations)}")
    P(f"удалено            : {len(relations) - len(clean) - len(manual_review)}")
    P(f"переклассифицировано: {sum(reclassified.values())}")
    if args.strict:
        P(f"на ручную проверку : {len(manual_review)}")
    P(f"осталось           : {len(clean)}")

    P("")
    P("ПРИЧИНЫ УДАЛЕНИЯ:")
    for k, v in reasons.most_common():
        P(f"  {k:38s} {v}")
        for ex in samples.get(k, []):
            P(f"       - {ex}")

    if reclassified:
        P("")
        P("ПЕРЕКЛАССИФИКАЦИЯ:")
        for k, v in reclassified.items():
            P(f"  {k:38s} {v}")

    P("")
    P("РАСПРЕДЕЛЕНИЕ ДО:")
    for k, v in before.most_common():
        P(f"  {k:24s}{v:6d}")
    P("РАСПРЕДЕЛЕНИЕ ПОСЛЕ:")
    for k, v in after.most_common():
        P(f"  {k:24s}{v:6d}")

    P("")
    P("ТОП-15 SOURCE ПОСЛЕ ЧИСТКИ:")
    for n, c in Counter(r["source"] for r in clean).most_common(15):
        P(f"  {c:4d}  {n} [{t(n)}]")
    P("ТОП-15 TARGET ПОСЛЕ ЧИСТКИ:")
    for n, c in Counter(r["target"] for r in clean).most_common(15):
        P(f"  {c:4d}  {n} [{t(n)}]")

    # Топ-10 классов по числу детей — полезно для ручной проверки
    P("")
    P("ТОП-10 КЛАССОВ ПО ЧИСЛУ ДОЧЕРНИХ УЗЛОВ (CONTAINS):")
    children = Counter(
        r["source"] for r in clean if r["relation"] == "CONTAINS"
    )
    for n, c in children.most_common(10):
        P(f"  {c:4d}  {n} [{t(n)}]")

    report = "\n".join(lines)
    print(report)

    if args.dry:
        print("\n[--dry] файлы не записаны.")
        return

    tmp = args.output + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(clean, f, ensure_ascii=False, indent=2)
    os.replace(tmp, args.output)

    with open(args.report, "w", encoding="utf-8") as f:
        f.write(report + "\n")

    if manual_review:
        tmp = args.review + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(manual_review, f, ensure_ascii=False, indent=2)
        os.replace(tmp, args.review)
        print(f"\n🕵️  На ручную проверку: {args.review} ({len(manual_review)} записей)")

    print(f"\n✅ Записано: {args.output}  ({len(clean)} связей)")
    print(f"📄 Отчёт:    {args.report}")
    print("\nДальше в Neo4j:  python Data_making/db_tools.py --wipe-relations"
          "  &&  python Data_making/load_to_neo4j.py")


if __name__ == "__main__":
    main()