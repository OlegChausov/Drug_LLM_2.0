"""
ШАГ 4 ПАЙПЛАЙНА — извлечение связей между сущностями через DeepSeek API.

Принимает canonical_entities.json - файл с NER которые содержатся в документе. NER обладают русским и перведенным на английский названиями.
Второе файл, который принимает chunks_export_enriched.json - чанки с текстом документов. Соответствуеет содержанию векторной БД, но без векторов
Отправляет запросы с фиксированными типами связей к модели DeepSeek по API и формирует relations.json - связи для всех NER 


DeepSeek API — relations extraction с поддержкой drug-drug interactions.

Типы связей:
  - CONTAINS          : иерархия (общее ⊃ частное)
  - TARGET_ENTAILS    : препарат ЛЕЧИТ болезнь/симптом
  - UNTARGET_ENTAILS  : препарат ВЫЗЫВАЕТ побочку/противопоказание
  - INTERACTS_WITH    : клинически значимое взаимодействие двух препаратов
  - NONE              : связи нет

Защиты от ошибок:
  - Мусор вместо JSON → NONE, скрипт продолжает работу.
  - Временные ошибки (429, 5xx, timeout) → ретраи с экспоненциальной паузой.
  - Фатальные ошибки (401, 402, 403, 4xx) → сохранение прогресса и выход.
  - Любая неожиданная ошибка на паре → пара пропускается.
"""

import json
import os
import sys
import time
import shutil
import random
from collections import defaultdict, Counter
from datetime import datetime, timedelta, timezone
from tqdm import tqdm
import requests


# Windows-консоль по умолчанию cp1251 — эмодзи в логах ломают print().
# Принудительно переводим вывод в UTF-8 (Python 3.7+).
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


# ===========================================================================
# ИСКЛЮЧЕНИЯ
# ===========================================================================
class FatalAPIError(Exception):
    """Фатальная ошибка API: нет смысла ретраить (401, 402, 403, 4xx)."""
    pass


# ===========================================================================
# НАСТРОЙКИ
# ===========================================================================
# Ключ берётся ТОЛЬКО из переменной окружения DEEPSEEK_API_KEY (её подхватывает
# .env в корне проекта). Захардкоженного fallback здесь больше нет: ключ в
# коде — это утечка при первой же публикации репозитория.
try:
    from dotenv import load_dotenv
    from pathlib import Path
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass

DEEPSEEK_API_KEY = (os.environ.get("DEEPSEEK_API_KEY") or "").strip()
if not DEEPSEEK_API_KEY:
    raise SystemExit(
        "Нет DEEPSEEK_API_KEY: добавьте ключ в .env в корне проекта "
        "(DEEPSEEK_API_KEY=sk-...)"
    )
DEEPSEEK_API_URL = os.environ.get("DEEPSEEK_API_URL",
                                  "https://api.deepseek.com/v1/chat/completions")
MODEL_NAME = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")

ALLOWED_RELATIONS = {
    "CONTAINS",
    "TARGET_ENTAILS",
    "UNTARGET_ENTAILS",
    "INTERACTS_WITH",
}

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = BASE_DIR
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
BACKUP_DIR = os.path.join(OUTPUT_DIR, "checkpoints")

ENTITIES_FILE = os.path.join(INPUT_DIR, "canonical_entities.json")
CHUNKS_FILE = os.path.join(INPUT_DIR, "chunks_export_enriched.json")
RELATIONS_FILE = os.path.join(OUTPUT_DIR, "relations.json")
CHECKED_FILE = os.path.join(OUTPUT_DIR, "checked_pairs.json")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(BACKUP_DIR, exist_ok=True)

SAVE_EVERY = 10
BACKUP_EVERY = 100
VERBOSE_FIRST_N = 40
STATS_EVERY = 10

MAX_PROMPT_TEXT_CHARS = 800
MAX_TOKENS = 96
MAX_RETRIES = 5
SLEEP_BETWEEN_REQUESTS = 0.3

# ===========================================================================
# РЕЖИМ РАБОТЫ
# ===========================================================================
# Запуск: python extract_relations.py              → полный прогон сразу
#         python extract_relations.py --test       → быстрый тест на 40 парах
#         python extract_relations.py --wait=135   → подождать 2 ч 15 мин и стартовать
TEST_MODE = "--test" in sys.argv
TEST_SAMPLE_SIZE = 40

# Пауза перед стартом полного прогона, в минутах.
# 135 мин = 2 ч 15 мин: запуск в 17:15 по Минску → старт в 19:30 по Минску,
# то есть ровно в начало скидочного окна DeepSeek (16:30–00:30 UTC = 19:30–03:30 Минск).
WAIT_BEFORE_START_MIN = 0.0
for _arg in sys.argv[1:]:
    if _arg.startswith("--wait="):
        try:
            WAIT_BEFORE_START_MIN = float(_arg.split("=", 1)[1])
        except ValueError:
            print(f"⚠️ Не понял --wait={_arg}, пауза отключена", flush=True)


# ===========================================================================
# УТИЛИТЫ
# ===========================================================================
def log(msg: str):
    print(msg, flush=True)


def safe_load_json(filename, default):
    if not os.path.exists(filename):
        return default
    try:
        with open(filename, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        log(f"⚠️ Ошибка чтения {filename}: {e}")
        return default


def save_json_file(filename, data):
    tmp = filename + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp, filename)
        return True
    except OSError as e:
        log(f"⚠️ Ошибка сохранения {filename}: {e}")
        return False


def make_backup():
    try:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        for src, name in [(RELATIONS_FILE, "relations"), (CHECKED_FILE, "checked")]:
            if os.path.exists(src):
                shutil.copy(src, os.path.join(BACKUP_DIR, f"{name}_{ts}.json"))
                shutil.copy(src, os.path.join(BACKUP_DIR, f"{name}_latest.json"))
    except OSError as e:
        log(f"⚠️ Ошибка бэкапа: {e}")


def format_time(seconds):
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def wait_before_start(minutes):
    """Спит указанное число минут, печатая обратный отсчёт (шаг 10 мин)."""
    if minutes <= 0:
        return
    remaining = int(minutes * 60)
    eta = datetime.now() + timedelta(seconds=remaining)
    log(f"⏳ Пауза {minutes:.0f} мин до старта. Старт в {eta:%H:%M} (локальное время)")
    while remaining > 0:
        step = min(600, remaining)
        time.sleep(step)
        remaining -= step
        if remaining > 0:
            eta = datetime.now() + timedelta(seconds=remaining)
            log(f"   ... осталось {format_time(remaining)} (старт в {eta:%H:%M})")
    log("▶️  Пауза окончена, стартуем.\n")


def log_run_context():
    """Показывает локальное время и статус скидочного окна DeepSeek."""
    now_utc = datetime.now(timezone.utc)
    mins = now_utc.hour * 60 + now_utc.minute
    start = 16 * 60 + 30          # 16:30 UTC
    end = 0 * 60 + 30             # 00:30 UTC
    is_offpeak = mins >= start or mins <= end
    minsk = now_utc + timedelta(hours=3)
    china = now_utc + timedelta(hours=8)
    log(f"🕒 UTC {now_utc:%H:%M} | Минск {minsk:%H:%M} | Китай {china:%H:%M}")
    if is_offpeak:
        log("💰 Скидочное окно DeepSeek (16:30–00:30 UTC) активно")
    else:
        log("⚠️  Скидочное окно DeepSeek (16:30–00:30 UTC) НЕ активно "
            f"(начнётся в {(minsk + timedelta(minutes=start - mins)):%H:%M} по Минску)")
    masked = DEEPSEEK_API_KEY[:8] + "..." + DEEPSEEK_API_KEY[-4:]
    log(f"🔑 Ключ: {masked} | модель: {MODEL_NAME}")
    if not DEEPSEEK_API_KEY:
        log("🛑 DEEPSEEK_API_KEY не задан (ни в env, ни в .env). Выход.")
        sys.exit(1)


# ===========================================================================
# ЗАГРУЗКА ДАННЫХ
# ===========================================================================
log_run_context()
log("\nЗагрузка canonical_entities.json...")
entities_data = safe_load_json(ENTITIES_FILE, {})
log(f"Загружено {len(entities_data)} сущностей.")

ru_to_en = {name: data.get("english_name", name) for name, data in entities_data.items()}
en_to_ru = {en: ru for ru, en in ru_to_en.items()}
log(f"Построено {len(en_to_ru)} обратных маппингов")

log("\nЗагрузка chunks_export_enriched.json...")
chunks_list = safe_load_json(CHUNKS_FILE, [])
chunks_dict = {item["id"]: item.get("english_text", "") for item in chunks_list}
log(f"Загружено {len(chunks_dict)} чанков с english_text.")


# ===========================================================================
# ПОСТРОЕНИЕ ПАР (С ФИЛЬТРАЦИЕЙ)
# ===========================================================================
def build_unique_pairs(entities_data):
    DRUG_TYPES = {"Drug", "ActiveIngredient"}
    NOISE_TYPES = {"Organ", "Entity"}

    chunk_to_entities = defaultdict(list)
    for name, data in entities_data.items():
        if data.get("type") in NOISE_TYPES:
            continue
        for cid in data.get("chunks", []):
            chunk_to_entities[cid].append(name)

    pair_chunks = defaultdict(list)
    for cid, ents in chunk_to_entities.items():
        if len(ents) < 2:
            continue
        ents_sorted = sorted(ents)
        for i in range(len(ents_sorted)):
            for j in range(i + 1, len(ents_sorted)):
                a, b = ents_sorted[i], ents_sorted[j]
                a_type = entities_data[a].get("type", "Unknown")
                b_type = entities_data[b].get("type", "Unknown")
                a_is_drug = a_type in DRUG_TYPES
                b_is_drug = b_type in DRUG_TYPES

                if not a_is_drug and not b_is_drug:
                    if {a_type, b_type} <= {"Disease", "Symptom"}:
                        pass
                    else:
                        continue

                pair_chunks[(a, b)].append(cid)

    return [
        {"source": a, "target": b, "chunks": sorted(chunks)}
        for (a, b), chunks in pair_chunks.items()
    ]


log("\nПостроение карты УНИКАЛЬНЫХ пар (с фильтрацией)...")
unique_pairs = build_unique_pairs(entities_data)
log(f"Уникальных пар после фильтрации: {len(unique_pairs)}\n")


# ===========================================================================
# ТЕКСТ
# ===========================================================================
def build_pair_text(chunk_ids, chunks_dict, max_chars=MAX_PROMPT_TEXT_CHARS):
    parts = []
    used = 0
    for cid in chunk_ids:
        text = chunks_dict.get(cid, "")
        if not text:
            continue
        remaining = max_chars - used
        if remaining <= 0:
            break
        body = text[:remaining]
        parts.append(body)
        used += len(body)
        if used >= max_chars:
            break
    return " ... ".join(parts)


# ===========================================================================
# ЗАЩИЩЁННЫЙ ПАРСЕР ОТВЕТА МОДЕЛИ
# ===========================================================================
def parse_model_response(response_text):
    """
    Парсит ответ модели. Всегда возвращает (relation, direction).
    При любой ошибке возвращает ("NONE", None).
    """
    # Уровень 1: пустой ответ
    if not response_text or not isinstance(response_text, str):
        return "NONE", None

    # Уровень 2: HTML или мусор в начале
    if "<" in response_text[:20]:
        return "NONE", None

    try:
        # Уровень 3: извлекаем JSON
        start = response_text.find("{")
        end = response_text.rfind("}") + 1
        if start == -1 or end == 0:
            return "NONE", None

        json_str = response_text[start:end]
        if json_str.strip().startswith("<"):
            return "NONE", None

        # Уровень 4: парсим JSON
        content = json.loads(json_str)

        # Уровень 5: модель вернула список — берём первый элемент
        if isinstance(content, list):
            if len(content) > 0 and isinstance(content[0], dict):
                content = content[0]
            else:
                return "NONE", None

        # Уровень 6: должен быть словарь
        if not isinstance(content, dict):
            return "NONE", None

        # Уровень 7: тип связи
        rel = content.get("relation", "NONE")
        direction = content.get("direction")

        if rel not in ALLOWED_RELATIONS:
            return "NONE", None

        # Уровень 8: направление валидно
        if direction not in ("A_to_B", "B_to_A", None):
            return "NONE", None

        return rel, direction

    except (json.JSONDecodeError, KeyError, ValueError, TypeError, AttributeError):
        return "NONE", None
    except Exception:
        return "NONE", None


# ===========================================================================
# ПОСТОБРАБОТКА
# ===========================================================================
TREATING_TYPES = {"Drug", "ActiveIngredient"}
CONDITION_TYPES = {"Disease", "Symptom"}
JUNK_TYPE = "Entity"

PSYCHIATRIC_SYMPTOMS = {
    "суицидальные мысли", "самоповреждение", "враждебность",
    "агрессия", "гнев", "агрессивность", "оппозиционное поведение",
    "суицидальное поведение", "суицидальная попытка", "суицид",
    "враждебное поведение", "плаксивость", "лабильность настроения",
    "эмоциональная лабильность",
}

GENERIC_EN = {
    "disease", "symptom", "side effect", "drug",
    "antidepressant", "neuroleptic", "diuretic", "antibiotic",
    "beta-blocker", "maoi", "ssri", "snri", "tca",
    "antipsychotic", "antiarrhythmic agent", "antihistamine",
}

TAUTOLOGY_SOURCES = {
    "лекарственный препарат", "препарат", "лекарственное средство",
}


def fix_relation(rel, source_ru, target_ru):
    src_type = entities_data.get(source_ru, {}).get("type", "Unknown")
    tgt_type = entities_data.get(target_ru, {}).get("type", "Unknown")

    if src_type == JUNK_TYPE or tgt_type == JUNK_TYPE:
        return "NONE", source_ru, target_ru

    src_low = source_ru.lower()
    tgt_low = target_ru.lower()
    if src_low.startswith("cyp") or tgt_low.startswith("cyp"):
        return "NONE", source_ru, target_ru

    if src_type == "Organ" or tgt_type == "Organ":
        if rel in {"TARGET_ENTAILS", "UNTARGET_ENTAILS"}:
            return "NONE", source_ru, target_ru

    if source_ru in TAUTOLOGY_SOURCES and target_ru == "побочный эффект":
        return "NONE", source_ru, target_ru

    if rel == "NONE":
        return rel, source_ru, target_ru

    src_is_treating = src_type in TREATING_TYPES
    tgt_is_treating = tgt_type in TREATING_TYPES

    # Пара двух препаратов
    if src_is_treating and tgt_is_treating:
        if rel == "TARGET_ENTAILS":
            return "NONE", source_ru, target_ru
        if rel == "UNTARGET_ENTAILS":
            return "INTERACTS_WITH", source_ru, target_ru
        if rel == "CONTAINS":
            return "CONTAINS", source_ru, target_ru
        if rel == "INTERACTS_WITH":
            return "INTERACTS_WITH", source_ru, target_ru
        return rel, source_ru, target_ru

    # target = SideEffect + TARGET → UNTARGET
    if rel == "TARGET_ENTAILS" and tgt_type == "SideEffect":
        return "UNTARGET_ENTAILS", source_ru, target_ru

    # target — психиатрический симптом + TARGET → UNTARGET
    if rel == "TARGET_ENTAILS" and target_ru in PSYCHIATRIC_SYMPTOMS:
        return "UNTARGET_ENTAILS", source_ru, target_ru

    # CONTAINS между препаратом и болезнью → TARGET
    if rel == "CONTAINS":
        if src_is_treating and tgt_type in CONDITION_TYPES:
            return "TARGET_ENTAILS", source_ru, target_ru
        if tgt_is_treating and src_type in CONDITION_TYPES:
            return "TARGET_ENTAILS", target_ru, source_ru

    # CONTAINS: коррекция направления
    if rel == "CONTAINS":
        if src_type == "ActiveIngredient" and tgt_type == "Drug":
            source_ru, target_ru = target_ru, source_ru
        elif src_type == tgt_type:
            src_en = ru_to_en.get(source_ru, "").lower()
            tgt_en = ru_to_en.get(target_ru, "").lower()
            if not (src_en in GENERIC_EN) and (tgt_en in GENERIC_EN):
                source_ru, target_ru = target_ru, source_ru
        if {src_type, tgt_type} == {"Disease", "Symptom"}:
            return "NONE", source_ru, target_ru
        return rel, source_ru, target_ru

    # TARGET: препарат должен быть source
    if rel == "TARGET_ENTAILS":
        if not src_is_treating and tgt_is_treating:
            source_ru, target_ru = target_ru, source_ru
        elif not src_is_treating and not tgt_is_treating:
            return "NONE", source_ru, target_ru
        return rel, source_ru, target_ru

    # UNTARGET: препарат должен быть source
    if rel == "UNTARGET_ENTAILS":
        if not src_is_treating and tgt_is_treating:
            source_ru, target_ru = target_ru, source_ru
        elif not src_is_treating and not tgt_is_treating:
            return "NONE", source_ru, target_ru
        return rel, source_ru, target_ru

    # INTERACTS_WITH: только между препаратами
    if rel == "INTERACTS_WITH":
        if not (src_is_treating and tgt_is_treating):
            return "NONE", source_ru, target_ru
        return rel, source_ru, target_ru

    return rel, source_ru, target_ru


# ===========================================================================
# ПРОМПТ
# ===========================================================================
def build_prompt(source_en, target_en, combined_text):
    return f"""TASK:
Determine the relationship between A and B.

A: {source_en}
B: {target_en}

=== RELATION TYPES ===

1. CONTAINS — hierarchy within the SAME category:
   - drug class ⊃ drug: antidepressant ⊃ venlafaxine
   - disease ⊃ disease: disease ⊃ depression
   - symptom ⊃ symptom: symptom ⊃ headache

2. TARGET_ENTAILS — drug TREATS a disease or psychiatric symptom:
   - venlafaxine → depression
   - SNRI → anxiety disorder
   - sertraline → OCD
   - metoprolol → tremor

3. UNTARGET_ENTAILS — drug CAUSES a side effect or contraindication:
   - venlafaxine → headache
   - venlafaxine → nausea
   - SSRI → sexual dysfunction
   (target is a SYMPTOM, SIDE EFFECT, or DISEASE — NOT another drug)

4. INTERACTS_WITH — TWO DRUGS have a clinically significant interaction
   (serotonin syndrome risk, bleeding, QT prolongation, hypertensive crisis,
   CYP-mediated metabolism interference):
   - venlafaxine ↔ lithium carbonate (serotonin syndrome risk)
   - duloxetine ↔ moclobemide (serotonin syndrome risk)
   - tramadol ↔ SSRI (serotonin syndrome risk)
   - warfarin ↔ aspirin (bleeding risk)
   - isocarboxazid ↔ SSRI (hypertensive crisis)
   Return NONE if there is NO clinically significant interaction.

5. NONE — no meaningful medical relationship.

=== HARD RULES (CRITICAL) ===

- CYP enzymes (CYP2D6, CYP1A2, CYP3A, CYP2C19) are NOT diseases.
  → Return NONE for any drug ↔ CYP enzyme pair.

- ORGANS (brain, heart, liver, kidney, thyroid, skin, eye, ear, blood)
  are NOT treated by drugs directly.
  → Return NONE for any drug ↔ organ pair.

- Side effects (nausea, headache, insomnia, sexual dysfunction, serotonin syndrome,
  suicidal thoughts, aggression, hostility) are CAUSED by drugs, not treated.
  → Return UNTARGET_ENTAILS for drug → side effect.

- If A and B are both drugs:
  - CONTAINS is possible (hierarchy: class ⊃ specific drug).
  - INTERACTS_WITH is possible IF there is a clinically significant interaction.
  - TARGET_ENTAILS is NOT possible (a drug doesn't treat another drug).
  - UNTARGET_ENTAILS is NOT possible between two drugs
    (side effects are symptoms, not other drugs).
  → Return NONE if two drugs do NOT interact.

=== EXAMPLES ===

CONTAINS:
A: antidepressant, B: venlafaxine → {{"relation":"CONTAINS","direction":"A_to_B"}}
A: depression, B: disease → {{"relation":"CONTAINS","direction":"B_to_A"}}
A: amitriptyline, B: tricyclic antidepressant → {{"relation":"CONTAINS","direction":"B_to_A"}}

TARGET_ENTAILS:
A: venlafaxine, B: depression → {{"relation":"TARGET_ENTAILS","direction":"A_to_B"}}
A: sertraline, B: obsessive-compulsive disorder → {{"relation":"TARGET_ENTAILS","direction":"A_to_B"}}
A: metoprolol, B: tremor → {{"relation":"TARGET_ENTAILS","direction":"A_to_B"}}

UNTARGET_ENTAILS:
A: venlafaxine, B: headache → {{"relation":"UNTARGET_ENTAILS","direction":"A_to_B"}}
A: venlafaxine, B: nausea → {{"relation":"UNTARGET_ENTAILS","direction":"A_to_B"}}
A: SSRI, B: sexual dysfunction → {{"relation":"UNTARGET_ENTAILS","direction":"A_to_B"}}
A: venlafaxine, B: serotonin syndrome → {{"relation":"UNTARGET_ENTAILS","direction":"A_to_B"}}

INTERACTS_WITH:
A: venlafaxine, B: lithium carbonate → {{"relation":"INTERACTS_WITH","direction":"A_to_B"}}
A: duloxetine, B: moclobemide → {{"relation":"INTERACTS_WITH","direction":"A_to_B"}}
A: tramadol, B: SSRI → {{"relation":"INTERACTS_WITH","direction":"A_to_B"}}
A: warfarin, B: aspirin → {{"relation":"INTERACTS_WITH","direction":"A_to_B"}}
A: isocarboxazid, B: SSRI → {{"relation":"INTERACTS_WITH","direction":"A_to_B"}}

NONE:
A: venlafaxine, B: aspirin → {{"relation":"NONE","direction":null}}
A: duloxetine, B: CYP2D6 → {{"relation":"NONE","direction":null}}
A: venlafaxine, B: brain → {{"relation":"NONE","direction":null}}
A: sertraline, B: metoprolol → {{"relation":"NONE","direction":null}}

=== CONTEXT (may help) ===
\"{combined_text}\"

=== ANSWER (STRICT JSON) ===
{{"relation":"CONTAINS" | "TARGET_ENTAILS" | "UNTARGET_ENTAILS" | "INTERACTS_WITH" | "NONE", "direction":"A_to_B" | "B_to_A" | null}}
"""


# ===========================================================================
# DEEPSEEK API (с многоуровневой защитой)
# ===========================================================================
def extract_relation(source_ru, target_ru, combined_text, chunk_ids, verbose=True):
    source_en = ru_to_en.get(source_ru, source_ru)
    target_en = ru_to_en.get(target_ru, target_ru)
    prompt = build_prompt(source_en, target_en, combined_text)

    if verbose:
        log(f"   [CALL] '{source_ru}' ({source_en}) <-> '{target_ru}' ({target_en}) ({chunk_ids})")

    headers = {
        "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
        "Content-Type": "application/json",
    }
    body = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": "You are a medical expert. Answer strictly with valid JSON."},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
        "response_format": {"type": "json_object"},
    }

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            r = requests.post(DEEPSEEK_API_URL, headers=headers, json=body, timeout=60)

            if r.status_code == 200:
                # Проверка 1: ответ — валидный JSON
                try:
                    data = r.json()
                except json.JSONDecodeError:
                    log(f"   [JSON ERROR] Ответ не JSON: {r.text[:200]}")
                    time.sleep(SLEEP_BETWEEN_REQUESTS)
                    return "NONE", source_ru, target_ru

                # Проверка 2: структура содержит choices
                try:
                    content = data["choices"][0]["message"]["content"]
                except (KeyError, IndexError, TypeError) as e:
                    log(f"   [API STRUCTURE] Неожиданная структура: {e}")
                    log(f"      data = {str(data)[:300]}")
                    time.sleep(SLEEP_BETWEEN_REQUESTS)
                    return "NONE", source_ru, target_ru

                # Проверка 3: content не пустой
                if not content or not isinstance(content, str):
                    log(f"   [EMPTY CONTENT] Пустой ответ модели")
                    time.sleep(SLEEP_BETWEEN_REQUESTS)
                    return "NONE", source_ru, target_ru

                # Парсинг (защищённый)
                rel, direction = parse_model_response(content)

                if rel == "NONE" or direction is None:
                    if verbose:
                        log(f"   [NO RELATION] '{source_ru}' <-> '{target_ru}'")
                    time.sleep(SLEEP_BETWEEN_REQUESTS)
                    return "NONE", source_ru, target_ru

                if direction == "B_to_A":
                    ordered_source, ordered_target = target_ru, source_ru
                else:
                    ordered_source, ordered_target = source_ru, target_ru

                final_rel, final_source, final_target = fix_relation(
                    rel, ordered_source, ordered_target
                )

                if verbose:
                    if final_rel != "NONE":
                        log(f"   [SUCCESS] {final_source} -[{final_rel}]-> {final_target}")
                    else:
                        log(f"   [NO RELATION] '{source_ru}' <-> '{target_ru}'")

                time.sleep(SLEEP_BETWEEN_REQUESTS)
                return final_rel, final_source, final_target

            # Фатальные ошибки
            elif r.status_code in (401, 402, 403):
                raise FatalAPIError(f"{r.status_code}: {r.text[:200]}")

            elif 400 <= r.status_code < 500:
                log(f"   [HTTP {r.status_code}] {r.text[:200]}")
                raise FatalAPIError(f"Client error {r.status_code}: {r.text[:200]}")

            # Временные ошибки
            elif r.status_code == 429:
                wait = min(60, 2 ** attempt)
                log(f"   [429] Rate limit, ждём {wait}s (попытка {attempt}/{MAX_RETRIES})")
                time.sleep(wait)

            else:
                wait = min(60, 2 ** attempt)
                log(f"   [HTTP {r.status_code}] Server error, ждём {wait}s (попытка {attempt}/{MAX_RETRIES})")
                time.sleep(wait)

        except requests.exceptions.Timeout:
            wait = min(30, 2 ** attempt)
            log(f"   [TIMEOUT] ждём {wait}s (попытка {attempt}/{MAX_RETRIES})")
            time.sleep(wait)

        except requests.exceptions.RequestException as e:
            wait = min(30, 2 ** attempt)
            log(f"   [CONNECTION] {e}, ждём {wait}s (попытка {attempt}/{MAX_RETRIES})")
            time.sleep(wait)

        except FatalAPIError:
            raise

    log(f"   [MAX RETRIES] исчерпаны попытки для '{source_ru}' <-> '{target_ru}'")
    return "NONE", source_ru, target_ru


# ===========================================================================
# ЗАГРУЗКА ПРОГРЕССА
# ===========================================================================
relations_data = safe_load_json(RELATIONS_FILE, [])
log(f"Загружено {len(relations_data)} существующих связей.")

processed_pairs = set()
for item in relations_data:
    src, tgt = item["source"], item["target"]
    processed_pairs.add((src, tgt))
    processed_pairs.add((tgt, src))

checked_list = safe_load_json(CHECKED_FILE, [])
checked_pairs = set(tuple(p) for p in checked_list)
log(f"Загружено {len(checked_pairs)} проверенных пар.")

all_processed = processed_pairs | checked_pairs

pairs_to_process = [
    p for p in unique_pairs
    if (p["source"], p["target"]) not in all_processed
    and (p["target"], p["source"]) not in all_processed
]

log(f"Осталось обработать: {len(pairs_to_process)} пар.\n")


# ===========================================================================
# ТЕСТОВЫЙ РЕЖИМ
# ===========================================================================
def stratified_sample(pairs, n):
    if len(pairs) <= n:
        return pairs
    step = len(pairs) // n
    sampled = []
    for i in range(n):
        idx = i * step + random.randint(0, max(0, step - 1))
        if idx < len(pairs):
            sampled.append(pairs[idx])
    return sampled


if TEST_MODE:
    log(f"=== ТЕСТ: {TEST_SAMPLE_SIZE} пар из разных частей + специфичные drug-drug ===\n")

    SPECIAL_PAIRS = [
        ("венлафаксин", "лития карбонат"),
        ("дулоксетин", "моклобемид"),
        ("дулоксетин", "рисперидон"),
        ("трамадол", "амитриптилин"),
        ("варфарин", "амитриптилин"),
    ]

    sample_special = []
    for src, tgt in SPECIAL_PAIRS:
        for p in unique_pairs:
            if (p["source"] == src and p["target"] == tgt) or \
               (p["source"] == tgt and p["target"] == src):
                sample_special.append(p)
                break

    special_keys = {(p["source"], p["target"]) for p in sample_special}
    special_keys |= {(p["target"], p["source"]) for p in sample_special}

    remaining = [p for p in pairs_to_process if (p["source"], p["target"]) not in special_keys]
    sample_general = stratified_sample(remaining, TEST_SAMPLE_SIZE - len(sample_special))

    sample = sample_special + sample_general

    test_found = Counter()
    test_none = 0
    test_errors = 0
    interactions_found = 0

    try:
        for i, pair in enumerate(sample, 1):
            source = pair["source"]
            target = pair["target"]
            chunk_ids = pair["chunks"]

            text = build_pair_text(chunk_ids, chunks_dict)
            if not text:
                log(f"   [{i}/{len(sample)}] '{source}' <-> '{target}': пустой контекст")
                continue

            log(f"\n[{i}/{len(sample)}] {source} <-> {target}")

            try:
                rel, fs, ft = extract_relation(source, target, text, chunk_ids, verbose=True)
                if rel != "NONE":
                    test_found[rel] += 1
                    if rel == "INTERACTS_WITH":
                        interactions_found += 1
                else:
                    test_none += 1
            except FatalAPIError as e:
                log(f"\n{'='*70}")
                log(f"🛑 ФАТАЛЬНАЯ ОШИБКА API: {e}")
                log(f"   Тест прерван на паре [{i}/{len(sample)}]: '{source}' <-> '{target}'")
                log(f"   Проверь баланс/API-ключ и запусти снова.")
                log(f"{'='*70}\n")
                sys.exit(1)
            except Exception as e:
                test_errors += 1
                log(f"   [ERROR] {type(e).__name__}: {e}")
    except KeyboardInterrupt:
        log("\n🛑 Тест прерван пользователем.")
        sys.exit(0)

    log(f"\n{'='*70}")
    log(f"📊 РЕЗУЛЬТАТ ТЕСТА")
    log(f"{'='*70}")
    log(f"   Всего пар:          {len(sample)}")
    log(f"   Найдено связей:     {sum(test_found.values())} ({sum(test_found.values())/len(sample)*100:.1f}%)")
    log(f"   NONE:               {test_none}")
    log(f"   Ошибок API:         {test_errors}")
    log(f"\n   Распределение:")
    for rel, cnt in test_found.most_common():
        log(f"      {rel}: {cnt}")
    log(f"\n   🔗 Drug-drug interactions найдено: {interactions_found}")
    log(f"{'='*70}\n")
    log("Тестовый режим завершён. TEST_MODE = False для полного прогона.")
    sys.exit(0)


# ===========================================================================
# ОСНОВНОЙ ЦИКЛ (TEST_MODE = False)
# ===========================================================================
wait_before_start(WAIT_BEFORE_START_MIN)

start_time = time.time()
pairs_done = 0

stats_found = Counter()
stats_none = 0

log(f"=== ПОЛНЫЙ ПРОГОН: {len(pairs_to_process)} пар ===\n")

try:
    for i, pair in enumerate(tqdm(pairs_to_process, desc="Обработка пар", unit="пара")):
        source = pair["source"]
        target = pair["target"]
        chunk_ids = pair["chunks"]
        verbose = (i < VERBOSE_FIRST_N)

        try:
            text = build_pair_text(chunk_ids, chunks_dict)
            if not text:
                checked_pairs.add((source, target))
                checked_pairs.add((target, source))
                continue

            # Обёртка над вызовом модели
            try:
                rel, final_src, final_tgt = extract_relation(
                    source, target, text, chunk_ids, verbose=verbose
                )
            except FatalAPIError:
                raise
            except Exception as e:
                log(f"   [UNEXPECTED] {type(e).__name__}: {e}")
                log(f"      Пара '{source}' <-> '{target}' пропущена")
                checked_pairs.add((source, target))
                checked_pairs.add((target, source))
                continue

            checked_pairs.add((source, target))
            checked_pairs.add((target, source))
            pairs_done += 1

            if rel != "NONE":
                relations_data.append({
                    "source": final_src,
                    "target": final_tgt,
                    "relation": rel,
                    "chunk_ids": chunk_ids,
                })
                stats_found[rel] += 1
            else:
                stats_none += 1

            if pairs_done % STATS_EVERY == 0:
                elapsed = time.time() - start_time
                avg = elapsed / pairs_done
                eta = avg * (len(pairs_to_process) - i - 1)
                total_found = sum(stats_found.values())
                pct = total_found / pairs_done * 100
                stats_line = " ".join(f"{k[:5]}={v}" for k, v in stats_found.most_common())
                log(f"⏱  {pairs_done} пар | {avg:.1f} с/п | ETA: {format_time(eta)} | "
                    f"найдено {total_found} ({pct:.1f}%) | NONE {stats_none} | {stats_line}")

            if (i + 1) % SAVE_EVERY == 0:
                save_json_file(RELATIONS_FILE, relations_data)
                save_json_file(CHECKED_FILE, [list(p) for p in checked_pairs])

            if pairs_done % BACKUP_EVERY == 0 and pairs_done > 0:
                make_backup()

        except FatalAPIError as e:
            log(f"\n{'='*70}")
            log(f"🛑 ФАТАЛЬНАЯ ОШИБКА API: {e}")
            log(f"   Обработано пар: {pairs_done}")
            log(f"   Связей найдено: {len(relations_data)}")
            log(f"{'='*70}\n")
            save_json_file(RELATIONS_FILE, relations_data)
            save_json_file(CHECKED_FILE, [list(p) for p in checked_pairs])
            make_backup()
            log("✅ Прогресс сохранён. Исправь проблему и запусти снова.")
            log(f"   Последняя обработанная пара: '{source}' <-> '{target}'")
            sys.exit(1)

        except Exception as e:
            log(f"\n⚠️ Ошибка на '{source}' <-> '{target}': {type(e).__name__}: {e}")
            checked_pairs.add((source, target))
            checked_pairs.add((target, source))
            continue

except KeyboardInterrupt:
    log("\n🛑 Прервано пользователем. Сохраняем...")
    save_json_file(RELATIONS_FILE, relations_data)
    save_json_file(CHECKED_FILE, [list(p) for p in checked_pairs])
    make_backup()
    log("✅ Прогресс сохранён.")
    sys.exit(0)

# Финальное сохранение
save_json_file(RELATIONS_FILE, relations_data)
save_json_file(CHECKED_FILE, [list(p) for p in checked_pairs])
make_backup()

total_time = time.time() - start_time
log(f"\n✅ Обработка завершена за {format_time(total_time)}.")

total_checked = len(checked_pairs) // 2
log(f"\n📊 ИТОГИ:")
log(f"   Обработано пар:  {total_checked}")
log(f"   Найдено связей:  {len(relations_data)} ({len(relations_data)/max(total_checked,1)*100:.1f}%)")
log(f"   NONE:            {total_checked - len(relations_data)}")

if relations_data:
    dist = Counter(r["relation"] for r in relations_data)
    log(f"\n📊 Распределение по типам:")
    for rel, cnt in dist.most_common():
        log(f"   {rel:20s}: {cnt:5d}  ({cnt/len(relations_data)*100:.1f}%)")

    log(f"\n📊 Топ-10 самых частых связей:")
    top_pairs = Counter((r["source"], r["relation"], r["target"]) for r in relations_data)
    for (src, rel, tgt), cnt in top_pairs.most_common(10):
        log(f"   {cnt:3d}×  {src} -[{rel}]-> {tgt}")