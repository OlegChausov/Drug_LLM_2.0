# Data_making/test_extract_nodes.py
"""
Извлечение нод из чанков Qdrant через DeepSeek API (шаг 3 пайплайна).

Что делает:
  1. Читает ВСЕ чанки из коллекции Qdrant (текст + english_text + раздел).
  2. Стратифицированно сэмплирует: по одному случайному чанку из каждого
     документа (чтобы каждый документ попал в выборку), затем добирает
     случайные чанки, пока не наберётся target уникальных нод.
  3. Просит DeepSeek извлечь сущности с нуля (без canonical-справочника)
     по строгой таксономии.
  4. Локально валидирует: тип из разрешённых, имя не дженерик, quote —
     точная подстрока текста чанка.
  5. Кеширует ответы по чанкам (Data_making/node_cache*) с версией промпта.

Два режима промпта (--prompt):

  v1         — исторический: бренд (brand) — отдельный тип ноды. Потом бренды
               всё равно сливаются в препараты (merge_brands.py), но модель
               извлекает их несимметрично: «Алвента» как brand, «венлафаксин»
               как drug в других документах.
  brandless  — бренд НЕ является типом ноды: торговое название сразу
               канонизируется в МНН (Alventa → venlafaxine, Duxet →
               duloxetine, Sertralin-LF → sertraline), тип всегда drug.
               Это убирает брендовую асимметрию на уровне извлечения, а не
               слиянием постфактум.

Кеш раздельный, чтобы brandless-прогон не затирал v1-результаты:
  NODE_CACHE_DIR=node_cache            (v1)
  NODE_CACHE_DIR=node_cache_brandless  (brandless)

Перепрогон 116 чанков в brandless-режиме:
  set NODE_PROMPT=brandless
  .venv\\Scripts\\python.exe Data_making/test_extract_nodes.py --no-cache
  :: дальше в этом же окне (переменная наследуется):
  .venv\\Scripts\\python.exe Data_making/analyze_nodes.py
  .venv\\Scripts\\python.exe Data_making/canonicalize_nodes.py
  .venv\\Scripts\\python.exe Data_making/merge_brands.py

Запуск (v1, как раньше):
  .venv\\Scripts\\python.exe Data_making/test_extract_nodes.py
  .venv\\Scripts\\python.exe Data_making/test_extract_nodes.py --target 50 --workers 4
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv
from qdrant_client import QdrantClient

# Импорт соседнего модуля при запуске скриптом (python Data_making/...).
sys.path.insert(0, str(Path(__file__).resolve().parent))
from deepseek_client import (  # noqa: E402
    DeepSeekError,
    ROOT,
    chat_json,
    usage_report,
)

load_dotenv(ROOT / ".env")

QDRANT_URL = os.getenv("QDRANT_URL", "http://127.0.0.1:6333")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "drugs")
QDRANT_TIMEOUT = float(os.getenv("QDRANT_TIMEOUT", "120"))

# Кеш извлечения по чанкам: повторный запуск не тратит токены и переживает
# сон/падение процесса. --no-cache заставляет перезапросить все чанки.
#
# Каталог кеша привязан к режиму промпта: иначе brandless-прогон перезаписал
# бы v1-кеш, и сравнить два прогона было бы невозможно.
BASE_DIR = Path(__file__).resolve().parent
PROMPT_CACHE_DIRS = {
    "v1": "node_cache",
    "brandless": "node_cache_brandless",
}
# Режим по умолчанию — v1: существующий кеш и все скрипты продолжают работать,
# brandless включается явно (--prompt brandless или NODE_PROMPT=brandless).
ACTIVE_PROMPT = os.getenv("NODE_PROMPT", "v1")
if ACTIVE_PROMPT not in PROMPT_CACHE_DIRS:
    ACTIVE_PROMPT = "v1"
CACHE_DIR = BASE_DIR / os.getenv("NODE_CACHE_DIR", PROMPT_CACHE_DIRS[ACTIVE_PROMPT])

# ---------------------------------------------------------------------------
# Таксономия нод
# ---------------------------------------------------------------------------
ALLOWED_TYPES = {
    "drug",          # МНН / активное вещество
    "brand",         # торговое название
    "drug_class",    # фармакологическая группа
    "condition",     # болезнь / расстройство / состояние
    "symptom",       # проявление у пациента (жалоба)
    "side_effect",   # нежелательная реакция препарата
    "substance",     # алкоголь, еда, травы, добавки
    "enzyme",        # фермент / изофермент
    "measurement",   # показатель/интервал для контроля
}

# Модель иногда пишет тип иначе — приводим к канону, а не отбрасываем.
TYPE_ALIASES = {
    "side effect": "side_effect",
    "side-effect": "side_effect",
    "adverse effect": "side_effect",
    "adverse_effect": "side_effect",
    "adverse reaction": "side_effect",
    "disease": "condition",
    "disorder": "condition",
    "population": "condition",
    "drug class": "drug_class",
    "drugclass": "drug_class",
    "active ingredient": "drug",
    "active_ingredient": "drug",
    "substance": "substance",
    "lab test": "measurement",
    "biomarker": "measurement",
    "indicator": "measurement",
}

# Базовые (неизменяемые) копии: configure_prompt() пересобирает рабочие
# ALLOWED_TYPES/TYPE_ALIASES из них, поэтому повторное переключение режимов
# не накапливает правки.
BASE_ALLOWED_TYPES = frozenset(ALLOWED_TYPES)
BASE_TYPE_ALIASES = dict(TYPE_ALIASES)

# Дженерики и упаковка: имена, которые не должны становиться нодами.
STOPWORDS = {
    "medicine", "medicines", "medicinal product", "medicinal products",
    "drug", "drugs", "medication", "medications", "treatment", "treatments",
    "therapy", "therapies", "patient", "patients", "doctor", "doctors",
    "physician", "pharmacist", "dose", "doses", "dosage", "capsule",
    "capsules", "tablet", "tablets", "hospital", "symptom", "symptoms",
    "adverse reaction", "adverse reactions", "side effect", "side effects",
    "disease", "diseases", "condition", "conditions", "disorder", "disorders",
    "product", "products", "ingredient", "ingredients", "effect", "effects",
    "substance", "substances", "leaflet", "package leaflet", "pack",
    "packaging", "blister", "blisters", "carton", "manufacturer",
    "manufacturers", "excipient", "excipients", "case", "information", "use",
    "adult", "adults", "child", "children", "people", "person", "body",
    "blood", "doctor or pharmacist", "healthcare professional",
}

SYSTEM_PROMPT_V1 = """\
You are a strict medical knowledge-graph entity extractor.
You receive ONE fragment of a drug package leaflet. Extract only entities that
are EXPLICITLY mentioned in the fragment.

Return ONLY JSON in this exact shape:
{"entities":[{"name":"venlafaxine","type":"drug","quote":"contain the active substance venlafaxine"}]}

Allowed "type" values (use exactly these strings):
- drug         — active substance / INN (venlafaxine, sertraline, warfarin, lithium)
- brand        — trade name (Alventa, Zoloft); strip ® and ™
- drug_class   — pharmacological class (selective serotonin reuptake inhibitors,
                 monoamine oxidase inhibitor, nonsteroidal anti-inflammatory drug)
- condition    — disease, disorder, indication or state (depression, panic disorder,
                 pregnancy, renal insufficiency, Parkinson's disease)
- symptom      — manifestation reported by a patient (headache, dizziness)
- side_effect  — adverse reaction caused by the medicine (nausea, serotonin syndrome,
                 hyponatremia)
- substance    — alcohol, food, herb, supplement, charcoal, tryptophan
- enzyme       — enzyme / isoenzyme (cyp2d6, cyp3a4, monoamine oxidase)
- measurement  — monitoring value/interval (inr, blood pressure, qt interval, sodium level)

Rules:
1. Names are English, lowercase, singular, canonical medical form.
2. Brand names → type "brand" (e.g. "Alventa®" → "alventa"). Do not merge a brand
   into an active substance: they are separate nodes.
3. Use FULL class names instead of abbreviations:
   "SSRI" → "selective serotonin reuptake inhibitors".
4. Only what the fragment says. Do not add diagnoses or drugs that are merely
   implied or would be typical for this disease.
5. Skip generic words: medicine, drug, treatment, patient, doctor, dose,
   capsule, tablet, hospital, symptom, adverse reaction, disease, condition,
   product, ingredient, effect.
6. Skip packaging/manufacturing: blister, carton, manufacturer, excipient,
   leaflet, pack.
7. "quote" must be an EXACT substring of the fragment (copy 3–12 words verbatim)
   that mentions the entity. Do not paraphrase the quote.
8. In an adverse-reaction context use "side_effect"; a complaint/indication
   symptom is "symptom".
9. Maximum 25 entities. If nothing relevant → {"entities":[]}.
"""

# Brandless-режим: бренд не является типом ноды. Торговое название сразу
# превращается в МНН, поэтому на уровне извлечения нет асимметрии
# «Алвента = brand, венлафаксин = drug», из-за которой один и тот же факт
# приходил в граф под разными именами.
SYSTEM_PROMPT_BRANDLESS = """\
You are a strict medical knowledge-graph entity extractor.
You receive ONE fragment of a drug package leaflet. Extract only entities that
are EXPLICITLY mentioned in the fragment.

Return ONLY JSON in this exact shape:
{"entities":[{"name":"venlafaxine","type":"drug","quote":"contain the active substance venlafaxine"}]}

Allowed "type" values (use exactly these strings):
- drug         — active substance / INN (venlafaxine, sertraline, warfarin, lithium)
- drug_class   — pharmacological class (selective serotonin reuptake inhibitors,
                 monoamine oxidase inhibitor, nonsteroidal anti-inflammatory drug)
- condition    — disease, disorder, indication or state (depression, panic disorder,
                 pregnancy, renal insufficiency, Parkinson's disease)
- symptom      — manifestation reported by a patient (headache, dizziness)
- side_effect  — adverse reaction caused by the medicine (nausea, serotonin syndrome,
                 hyponatremia)
- substance    — alcohol, food component, herb, supplement, charcoal, tryptophan
- enzyme       — enzyme / isoenzyme (cyp2d6, cyp3a4, monoamine oxidase)
- measurement  — monitoring value/interval (inr, blood pressure, qt interval, sodium level)

Rules:
1. Names are English, lowercase, singular, canonical medical form.
2. THERE IS NO "brand" TYPE. A trade name is not a node: output the active
   substance as type "drug" and put the trade name into the quote.
   Alventa → venlafaxine, Duxet → duloxetine, Sertralin-LF → sertraline,
   Zoloft → sertraline. Never output a trade name as the entity name.
3. Use FULL class names instead of abbreviations:
   "SSRI" → "selective serotonin reuptake inhibitors".
4. Only what the fragment says. Do not add diagnoses or drugs that are merely
   implied or would be typical for this disease.
5. Skip generic words: medicine, drug, treatment, patient, doctor, dose,
   capsule, tablet, hospital, symptom, adverse reaction, disease, condition,
   product, ingredient, effect.
6. Skip packaging/manufacturing: blister, carton, manufacturer, excipient,
   leaflet, pack.
7. Do not extract trial/quality noise: placebo, sucrose, food, excipients,
   and bare neurotransmitters (serotonin, noradrenaline) when they only
   describe the mechanism of action. Keep real interacting substances:
   alcohol, St John's wort, tryptophan, activated charcoal.
8. "quote" must be an EXACT substring of the fragment (copy 3–12 words verbatim)
   that mentions the entity. Do not paraphrase the quote.
9. In an adverse-reaction context use "side_effect"; a complaint/indication
   symptom is "symptom".
10. Maximum 25 entities. If nothing relevant → {"entities":[]}.
"""

PROMPTS = {
    "v1": {
        "prompt_version": "nodes-v1",
        "system": SYSTEM_PROMPT_V1,
    },
    "brandless": {
        "prompt_version": "nodes-v2-brandless",
        "system": SYSTEM_PROMPT_BRANDLESS,
    },
}

# Активный промпт (переопределяется --prompt / NODE_PROMPT). Дальше по коду
# используется SYSTEM_PROMPT и ALLOWED_TYPES/TYPE_ALIASES, поэтому режим
# задаётся один раз в configure_prompt(), а не флагами в каждой функции.
PROMPT_VERSION = PROMPTS[ACTIVE_PROMPT]["prompt_version"]
SYSTEM_PROMPT = PROMPTS[ACTIVE_PROMPT]["system"]

if ACTIVE_PROMPT == "brandless":
    # «brand» больше не тип: если модель всё же ответит brand, приводим к drug.
    ALLOWED_TYPES = ALLOWED_TYPES - {"brand"}
    TYPE_ALIASES = {**TYPE_ALIASES, "brand": "drug", "trade name": "drug"}


def configure_prompt(name: str) -> None:
    """Переключает режим промпта (v1 / brandless) для текущего процесса."""
    global ACTIVE_PROMPT, PROMPT_VERSION, SYSTEM_PROMPT
    global ALLOWED_TYPES, TYPE_ALIASES, CACHE_DIR

    if name not in PROMPTS:
        raise ValueError(f"неизвестный промпт: {name!r} (есть: {sorted(PROMPTS)})")

    ACTIVE_PROMPT = name
    PROMPT_VERSION = PROMPTS[name]["prompt_version"]
    SYSTEM_PROMPT = PROMPTS[name]["system"]

    # Типы пересобираем из базовых значений, чтобы повторное переключение
    # туда-обратно не накапливало изменения в ALLOWED_TYPES/TYPE_ALIASES.
    allowed = set(BASE_ALLOWED_TYPES)
    aliases = dict(BASE_TYPE_ALIASES)
    if name == "brandless":
        allowed.discard("brand")
        aliases.update({"brand": "drug", "trade name": "drug"})
    ALLOWED_TYPES = allowed
    TYPE_ALIASES = aliases

    # Каталог кеша: явный NODE_CACHE_DIR всегда главнее режима.
    CACHE_DIR = BASE_DIR / os.getenv(
        "NODE_CACHE_DIR", PROMPT_CACHE_DIRS[name]
    )


# ---------------------------------------------------------------------------
# Нормализация и валидация
# ---------------------------------------------------------------------------
def norm_space(value: str) -> str:
    """Нижний регистр, NFKC, схлопнутые пробелы."""
    s = unicodedata.normalize("NFKC", str(value or ""))
    s = s.lower().replace("®", "").replace("™", "")
    return re.sub(r"\s+", " ", s).strip()


def clean_name(value: str) -> str:
    """Имя ноды: без брендовых знаков, без хвостовых скобок, один пробел."""
    s = norm_space(value)
    s = re.sub(r"\s*\([^)]*\)\s*$", "", s)   # "sertraline (SSRI)" → "sertraline"
    s = s.strip(" .,;:-")
    return re.sub(r"\s+", " ", s)


def norm_type(value: str) -> str:
    t = norm_space(value).replace("-", " ")
    t = TYPE_ALIASES.get(t, t)
    return t if t in ALLOWED_TYPES else ""


def quote_ok(quote: str, text_en: str) -> bool:
    """Цитата должна быть точной подстрокой английского текста чанка."""
    q = norm_space(quote)
    if len(q) < 3:
        return False
    return q in text_en


def name_in_text(name: str, text_en: str) -> bool:
    """
    Fallback, если модель не дала цитату: все значимые слова имени есть в тексте.
    Слова короче 3 символов игнорируются (артикли, предлоги).
    """
    words = [w for w in re.split(r"[^a-z0-9]+", name) if len(w) >= 3]
    return bool(words) and all(w in text_en for w in words)


def valid_entity(name: str, typ: str) -> bool:
    if not name or len(name) < 3 or len(name) > 80:
        return False
    if not re.search(r"[a-z]", name):
        return False
    if len(name.split()) > 7:
        return False
    if name in STOPWORDS:
        return False
    return bool(typ)


# ---------------------------------------------------------------------------
# Qdrant
# ---------------------------------------------------------------------------
def load_chunks() -> list[dict]:
    client = QdrantClient(url=QDRANT_URL, timeout=QDRANT_TIMEOUT)
    chunks: list[dict] = []
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=QDRANT_COLLECTION,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for p in points:
            payload = p.payload or {}
            chunks.append(
                {
                    "id": int(p.id),
                    "document": payload.get("document", ""),
                    "section": payload.get("section", ""),
                    "text": payload.get("text", ""),
                    "english_text": payload.get("english_text", ""),
                }
            )
        if offset is None:
            break
    return chunks


def stratified_sample(chunks: list[dict], seed: int) -> list[dict]:
    """
    По одному случайному чанку на документ + остальные в случайном порядке.

    Без стратификации бренд «Алвента» (20 из 116 чанков) мог вообще не попасть
    в выборку, и тест не показал бы, что бренд извлекается как отдельная нода.
    """
    rng = random.Random(seed)
    by_doc: dict[str, list[dict]] = defaultdict(list)
    for c in chunks:
        by_doc[c["document"]].append(c)

    first = [rng.choice(group) for group in by_doc.values() if group]
    picked_ids = {c["id"] for c in first}
    rest = [c for c in chunks if c["id"] not in picked_ids]
    shuffled = rest[:]
    rng.shuffle(shuffled)
    return first + shuffled


# ---------------------------------------------------------------------------
# Извлечение
# ---------------------------------------------------------------------------
def _cache_path(chunk_id: int) -> Path:
    return CACHE_DIR / f"{chunk_id}.json"


def extract_chunk(chunk: dict, use_cache: bool = True) -> dict:
    """Один чанк → список валидных сущностей + счётчик отброшенных."""
    cache_path = _cache_path(chunk["id"])
    if use_cache and cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if (
                int(cached.get("chunk_id", -1)) == chunk["id"]
                and cached.get("prompt_version") == PROMPT_VERSION
                and isinstance(cached.get("entities"), list)
            ):
                return {
                    "chunk": chunk,
                    "entities": cached["entities"],
                    "rejected": int(cached.get("rejected") or 0),
                    "error": "",
                    "cached": True,
                }
        except (OSError, ValueError, TypeError):
            # Битый кеш не должен ронять прогон — просто перезапросим чанк.
            pass

    text_en = norm_space(chunk["english_text"])
    if not text_en:
        return {"chunk": chunk, "entities": [], "rejected": 0, "error": "no english_text"}

    user = (
        f"DOCUMENT: {chunk['document']}\n"
        f"SECTION: {chunk['section']}\n\n"
        f"FRAGMENT:\n{chunk['english_text']}\n\n"
        "Return JSON only."
    )

    try:
        data = chat_json(SYSTEM_PROMPT, user, max_tokens=1400)
    except DeepSeekError as exc:
        return {"chunk": chunk, "entities": [], "rejected": 0, "error": str(exc)}

    raw = data.get("entities")
    if not isinstance(raw, list):
        return {"chunk": chunk, "entities": [], "rejected": 1, "error": "entities is not a list"}

    entities, rejected = [], 0
    for item in raw:
        if isinstance(item, str):
            name, typ, quote = item, "", ""
        elif isinstance(item, dict):
            name = item.get("name")
            typ = item.get("type")
            quote = item.get("quote")
        else:
            rejected += 1
            continue

        name = clean_name(name)
        typ = norm_type(typ)
        if not valid_entity(name, typ):
            rejected += 1
            continue
        if not (quote_ok(quote, text_en) or name_in_text(name, text_en)):
            rejected += 1
            continue

        entities.append(
            {
                "name": name,
                "type": typ,
                "quote": str(quote or "")[:200],
            }
        )

    if use_cache:
        try:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            tmp_path = cache_path.with_suffix(".tmp")
            tmp_path.write_text(
                json.dumps(
                    {
                        "chunk_id": chunk["id"],
                        "prompt_version": PROMPT_VERSION,
                        "entities": entities,
                        "rejected": rejected,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            # os.replace атомарен: сон посреди записи не оставит битый файл.
            os.replace(tmp_path, cache_path)
        except OSError as exc:
            print(f">>> CACHE: не удалось сохранить чанк {chunk['id']}: {exc}")

    return {"chunk": chunk, "entities": entities, "rejected": rejected, "error": ""}


# Тип ноды: при равенстве голосов выигрывает более специфичный.
TYPE_PRIORITY = [
    "drug", "brand", "drug_class", "enzyme", "substance",
    "measurement", "condition", "side_effect", "symptom",
]


def merge_entity(nodes: dict, ent: dict, chunk: dict) -> None:
    name = ent["name"]
    node = nodes.get(name)
    if node is None:
        node = nodes[name] = {
            "name": name,
            "types": Counter(),
            "chunks": set(),
            "documents": set(),
            "sections": set(),
            "quotes": [],
        }

    node["types"][ent["type"]] += 1
    node["chunks"].add(chunk["id"])
    node["documents"].add(chunk["document"])
    node["sections"].add(chunk["section"])

    quote = ent.get("quote") or ""
    if quote and quote not in node["quotes"] and len(node["quotes"]) < 3:
        node["quotes"].append(quote)


def pick_type(counter: Counter) -> str:
    """Самый частый тип; при равенстве — по приоритету таксономии."""
    best_count = max(counter.values())
    tied = [t for t, c in counter.items() if c == best_count]
    for t in TYPE_PRIORITY:
        if t in tied:
            return t
    return tied[0]


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=int, default=50, help="сколько нод вывести")
    parser.add_argument("--workers", type=int, default=4, help="параллельных вызовов DeepSeek")
    parser.add_argument("--seed", type=int, default=42, help="seed случайной выборки")
    parser.add_argument("--max-chunks", type=int, default=116, help="не обрабатывать больше N чанков")
    parser.add_argument("--dump", action="store_true", help="дополнительно напечатать JSON нод")
    parser.add_argument("--no-cache", action="store_true", help="игнорировать кеш чанков")
    parser.add_argument(
        "--prompt",
        choices=sorted(PROMPTS),
        default=ACTIVE_PROMPT,
        help="режим промпта: v1 (бренд отдельной нодой) или brandless (бренд → МНН)",
    )
    args = parser.parse_args()

    # Режим промпта должен быть выставлен ДО первого обращения к SYSTEM_PROMPT
    # и CACHE_DIR в extract_chunk().
    configure_prompt(args.prompt)

    chunks = [c for c in load_chunks() if norm_space(c["english_text"])]
    if not chunks:
        print("❌ В Qdrant нет чанков с english_text")
        return 1

    print(f"📦 Чанков в Qdrant: {len(chunks)}")
    print(f"⚙️  target={args.target} workers={args.workers} seed={args.seed}")
    print(f"🧩 prompt={ACTIVE_PROMPT} ({PROMPT_VERSION}), кеш: {CACHE_DIR.name}")
    print()

    order = stratified_sample(chunks, args.seed)[: args.max_chunks]
    total_chunks = len(order)

    nodes: dict[str, dict] = {}
    processed = 0
    failures = 0
    rejected_total = 0
    raw_entities = 0

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        index = 0
        while index < total_chunks and len(nodes) < args.target:
            batch = order[index: index + max(1, args.workers)]
            index += len(batch)

            futures = {
                pool.submit(extract_chunk, c, not args.no_cache): c for c in batch
            }
            for future in as_completed(futures):
                result = future.result()
                chunk = result["chunk"]
                processed += 1

                if result["error"]:
                    failures += 1
                    print(
                        f"[{processed:>3}/{total_chunks}] chunk {chunk['id']:>3} "
                        f"{chunk['document']} / {chunk['section']}: "
                        f"ОШИБКА: {result['error'][:120]}"
                    )
                    continue

                rejected_total += result["rejected"]
                raw_entities += len(result["entities"]) + result["rejected"]
                for ent in result["entities"]:
                    merge_entity(nodes, ent, chunk)

                cache_mark = " (кеш)" if result.get("cached") else ""
                print(
                    f"[{processed:>3}/{total_chunks}] chunk {chunk['id']:>3} "
                    f"{chunk['document']} / {chunk['section']}: "
                    f"+{len(result['entities'])} нод, "
                    f"отброшено {result['rejected']}, "
                    f"всего уникальных {len(nodes)}{cache_mark}"
                )

    print()
    if not nodes:
        print("❌ Не удалось извлечь ни одной ноды")
        print(f"DeepSeek: {usage_report()}")
        return 1

    # Самые «подтверждённые» ноды — первыми: больше чанков = выше доверие.
    selected = sorted(
        nodes.values(),
        key=lambda n: (-len(n["chunks"]), -sum(n["types"].values()), n["name"]),
    )[: args.target]

    print("=" * 110)
    print(f"=== {len(selected)} НОД ИЗ СЛУЧАЙНЫХ ЧАНКОВ (извлечение с нуля, canonical не используется) ===")
    print("=" * 110)

    w_name = max(len("english_name"), max(len(n["name"]) for n in selected))
    w_type = max(len("type"), max(len(pick_type(n["types"])) for n in selected))
    header = f"{'#':>3} | {'english_name':<{w_name}} | {'type':<{w_type}} | {'chunks':>6} | quote"
    print(header)
    print("-" * len(header))

    for i, node in enumerate(selected, 1):
        typ = pick_type(node["types"])
        chunks_str = ",".join(str(c) for c in sorted(node["chunks"])[:6])
        if len(node["chunks"]) > 6:
            chunks_str += "…"
        if len(chunks_str) > 6:
            chunks_str = chunks_str[:6]
        quote = (node["quotes"][0] if node["quotes"] else "")[:70]
        print(
            f"{i:>3} | {node['name']:<{w_name}} | {typ:<{w_type}} | "
            f"{chunks_str:>6} | {quote}"
        )

    print()
    print("--- СВОДКА ---")
    print(f"обработано чанков:        {processed} (ошибок API: {failures})")
    print(f"извлечено упоминаний:     {raw_entities}")
    print(f"отброшено валидацией:     {rejected_total}")
    print(f"уникальных нод:           {len(nodes)} (показано {len(selected)})")
    print(f"покрыто документов:       {len({d for n in nodes.values() for d in n['documents']})}")

    by_type = Counter(pick_type(n["types"]) for n in nodes.values())
    print("по типам (все извлечённые):")
    for typ, count in by_type.most_common():
        print(f"  {typ:<12} {count}")

    print()
    print(f"DeepSeek: {usage_report()}")

    if args.dump:
        payload = [
            {
                "name": n["name"],
                "type": pick_type(n["types"]),
                "chunks": sorted(n["chunks"]),
                "documents": sorted(n["documents"]),
                "quotes": n["quotes"],
            }
            for n in selected
        ]
        print()
        print(json.dumps(payload, ensure_ascii=False, indent=2))

    return 0 if not failures or nodes else 1


if __name__ == "__main__":
    # console в Windows может быть cp1251 — принудительно UTF-8, чтобы
    # русские названия документов не ломали вывод.
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    raise SystemExit(main())
